import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROLLOUT = Path(__file__).resolve().parents[1] / "deploy" / "ec2-rollout.sh"
IMAGE = "123456789012.dkr.ecr.ap-south-1.amazonaws.com/wattoptima@sha256:" + "a" * 64

DOCKER_STUB = """
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
with Path(os.environ["COMMAND_LOG"]).open("a") as log:
    log.write(json.dumps(args) + "\\n")
if args[:2] == ["container", "inspect"]:
    print("previous")
elif args[0] == "inspect":
    print(os.environ["OWNER"] if "Labels" in args[2] else "true")
elif args[0] == "login":
    sys.stdin.read()
elif args[0] == "run" and os.environ["FAIL_PREDICTION"] == "1":
    sys.exit(1)
elif args[0] == "create":
    print("candidate")
elif args[0] == "start":
    Path(os.environ["RUNNING"]).write_text(args[1])
"""


@pytest.mark.parametrize(
    "owner,fail_prediction,fail_health,success,active",
    [
        ("wattoptima", False, False, True, "candidate"),
        ("wattoptima", False, True, False, "previous"),
        ("wattoptima", True, False, False, "previous"),
        ("unmanaged", False, False, False, "previous"),
    ],
)
def test_rollout_preserves_or_restores_production(tmp_path, owner, fail_prediction, fail_health, success, active):
    commands = tmp_path / "bin"
    commands.mkdir()
    models = tmp_path / "models"
    models.mkdir()
    (models / "runtime_catboost.pkl").touch()
    state = tmp_path / "running"
    state.write_text("previous")
    log = tmp_path / "docker.log"
    stubs = {
        "docker": f"#!{sys.executable}\n{DOCKER_STUB}",
        "aws": "#!/bin/sh\nprintf 'test-token\\n'",
        "flock": "#!/bin/sh\nexit 0",
        "sleep": "#!/bin/sh\nexit 0",
        "curl": '#!/bin/sh\ntest "$FAIL_HEALTH" != 1 || test "$(cat "$RUNNING")" != candidate',
    }
    for name, contents in stubs.items():
        executable = commands / name
        executable.write_text(contents)
        executable.chmod(0o755)

    result = subprocess.run(
        ["bash", str(ROLLOUT), IMAGE, "ap-south-1"],
        env={
            **os.environ,
            "PATH": f"{commands}:{os.environ['PATH']}",
            "WATTOPTIMA_MODEL_DIR": str(models),
            "WATTOPTIMA_DEPLOY_LOCK": str(tmp_path / "deploy.lock"),
            "RUNNING": str(state),
            "COMMAND_LOG": str(log),
            "OWNER": owner,
            "FAIL_PREDICTION": str(int(fail_prediction)),
            "FAIL_HEALTH": str(int(fail_health)),
        },
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert (result.returncode == 0) == success, result.stderr
    assert state.read_text() == active
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    if success:
        assert ["pull", IMAGE] in calls
        assert ["rm", "previous"] in calls
        assert calls.index(["start", "candidate"]) < calls.index(["rm", "previous"])
    elif fail_health:
        assert ["rm", "-f", "candidate"] in calls
        assert calls[-2:] == [["rename", "previous", "wattoptima"], ["start", "previous"]]
    else:
        assert not any(args[0] in ("rename", "stop", "rm", "start") for args in calls)
