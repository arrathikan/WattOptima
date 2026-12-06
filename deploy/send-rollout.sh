#!/usr/bin/env bash
# Dispatch the pinned image rollout from GitHub Actions and wait for its exit status.
set -euo pipefail

image=$1
region=$2
instance=$3
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
parameters=$(python3 - "$script_dir/ec2-rollout.sh" "$image" "$region" <<'PY'
import json
import shlex
import sys
from pathlib import Path

script = Path(sys.argv[1]).read_text()
args = " ".join(shlex.quote(value) for value in sys.argv[2:])
delimiter = "WATTOPTIMA_EC2_ROLLOUT"
if delimiter in script.splitlines():
    raise SystemExit("The rollout script contains its own delivery delimiter.")
command = f"bash -s -- {args} <<'{delimiter}'\n{script}\n{delimiter}"
print(json.dumps({"commands": [command], "executionTimeout": ["900"]}))
PY
)
command_id=$(aws ssm send-command --region "$region" --instance-ids "$instance" \
    --document-name AWS-RunShellScript --parameters "$parameters" --timeout-seconds 120 \
    --comment "WattOptima production rollout" --query Command.CommandId --output text)
printf 'SSM command %s on %s\n' "$command_id" "$instance"

error_file=$(mktemp)
trap 'rm -f "$error_file"' EXIT
for attempt in {1..204}; do
    if invocation=$(aws ssm get-command-invocation --region "$region" \
        --command-id "$command_id" --instance-id "$instance" --output json 2>"$error_file"); then
        status=$(jq -r '.Status' <<<"$invocation")
        case "$status" in
            Pending|InProgress|Delayed|Cancelling) ;;
            *)
                jq -r '.StandardOutputContent' <<<"$invocation"
                jq -r '.StandardErrorContent' <<<"$invocation" >&2
                printf 'SSM command %s finished with status %s\n' "$command_id" "$status"
                test "$status" = Success
                exit
                ;;
        esac
    elif ! grep -q InvocationDoesNotExist "$error_file"; then
        cat "$error_file" >&2
        exit 1
    fi
    sleep 5
done
printf 'Timed out waiting for SSM command %s. Check the command in AWS Systems Manager.\n' "$command_id" >&2
exit 1
