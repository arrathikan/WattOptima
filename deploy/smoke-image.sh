#!/usr/bin/env bash
# Exercise both the CatBoost entry point and the running Streamlit service.
set -euo pipefail

image=$1
model_dir=$2
mount="type=bind,source=$model_dir,target=/models,readonly"
container=""
cleanup() {
    if [[ -n "$container" ]]; then
        docker rm -f "$container" >/dev/null
    fi
}
trap cleanup EXIT

docker run --rm --mount "$mount" --entrypoint python "$image" \
    -m wattoptima predict-runtime \
    --model-file /models/runtime_catboost.pkl \
    --input-file /app/examples/runtime_prediction.json
container=$(docker run --detach --mount "$mount" --publish 127.0.0.1::8501 "$image")
health_url="http://$(docker port "$container" 8501/tcp)/_stcore/health"
for attempt in {1..30}; do
    if curl --fail --silent --max-time 2 "$health_url" >/dev/null; then
        printf 'Streamlit health check passed at %s\n' "$health_url"
        exit 0
    fi
    sleep 2
done
docker logs "$container" >&2
exit 1
