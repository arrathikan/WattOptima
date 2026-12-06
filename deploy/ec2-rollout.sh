#!/usr/bin/env bash
# Run on the production EC2 instance through AWS Systems Manager.
set -euo pipefail

image=$1
region=$2
service=wattoptima
model_dir=${WATTOPTIMA_MODEL_DIR:-/opt/wattoptima/models}
lock_file=${WATTOPTIMA_DEPLOY_LOCK:-/var/lock/wattoptima-deploy.lock}
label=org.wattoptima.service
listen=127.0.0.1:8501

if [[ ! "$region" =~ ^[a-z]{2}-[a-z]+-[0-9]+$ ]]; then
    echo "Expected a commercial AWS region." >&2
    exit 2
fi
registry_pattern="^[0-9]{12}\.dkr\.ecr\.$region\.amazonaws\.com/[a-z0-9][a-z0-9._/-]*@sha256:[a-f0-9]{64}$"
if [[ ! "$image" =~ $registry_pattern ]]; then
    echo "Expected an ECR image pinned by digest in $region." >&2
    exit 2
fi
if [[ ! -f "$model_dir/runtime_catboost.pkl" ]]; then
    echo "Install the approved model at $model_dir/runtime_catboost.pkl before deploying." >&2
    exit 2
fi

exec 9>"$lock_file"
flock -w 120 9

previous=""
was_running=false
if previous=$(docker container inspect --format '{{.Id}}' "$service" 2>/dev/null); then
    if [[ "$(docker inspect --format "{{index .Config.Labels \"$label\"}}" "$previous")" != "$service" ]]; then
        echo "Container $service is unmanaged. Move it out of the way during the first cutover." >&2
        exit 2
    fi
    was_running=$(docker inspect --format '{{.State.Running}}' "$previous")
fi

registry=${image%%/*}
(
    DOCKER_CONFIG=$(mktemp -d)
    export DOCKER_CONFIG
    trap 'rm -rf -- "$DOCKER_CONFIG"' EXIT
    aws ecr get-login-password --region "$region" | docker login --username AWS --password-stdin "$registry"
    docker pull "$image"
)

mount="type=bind,source=$model_dir,target=/models,readonly"
docker run --rm --mount "$mount" --entrypoint python "$image" \
    -m wattoptima predict-runtime \
    --model-file /models/runtime_catboost.pkl \
    --input-file /app/examples/runtime_prediction.json

candidate=""
moved=false
healthy() {
    for attempt in {1..30}; do
        if curl --fail --silent --max-time 2 "http://$listen/_stcore/health" >/dev/null; then
            return 0
        fi
        sleep 2
    done
    return 1
}
rollback() {
    status=$?
    if ((status != 0)); then
        echo "Deployment failed. Restoring the previous container." >&2
        if [[ -n "$candidate" ]]; then
            docker logs "$candidate" >&2 || true
            docker rm -f "$candidate" >/dev/null || {
                echo "Could not remove the failed candidate. Check Docker on EC2." >&2
                return "$status"
            }
        fi
        if [[ "$moved" == true ]]; then
            if ! docker rename "$previous" "$service"; then
                echo "Could not restore the previous container name. Check Docker on EC2." >&2
            elif [[ "$was_running" == true ]]; then
                if ! docker start "$previous" >/dev/null || ! healthy; then
                    echo "The restored container failed its health check. Check Docker on EC2." >&2
                fi
            fi
        fi
    fi
    return "$status"
}
trap rollback EXIT
trap 'exit 143' TERM

candidate=$(docker create --restart unless-stopped --label "$label=$service" \
    --mount "$mount" --publish "$listen:8501" "$image")
if [[ -n "$previous" ]]; then
    docker rename "$previous" "$service-rollback-$previous"
    moved=true
    if [[ "$was_running" == true ]]; then
        docker stop "$previous" >/dev/null
    fi
fi
docker rename "$candidate" "$service"
docker start "$candidate" >/dev/null
healthy
trap - EXIT

if [[ "$moved" == true ]]; then
    docker rm "$previous" >/dev/null || echo "Previous stopped container retained for manual cleanup." >&2
fi
printf 'Deployed %s successfully.\n' "$image"
