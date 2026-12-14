"""Wait only for v4 artifacts in this run and attempt. Never poll or retry provisioning."""

import os
import re
import subprocess
import sys
import time


def wait_for(kind):
    assert kind in ("key", "frozen")
    run = os.environ["GITHUB_RUN_ID"]
    attempt = os.environ["GITHUB_RUN_ATTEMPT"]
    repo = os.environ["GITHUB_REPOSITORY"]
    url = f"repos/{repo}/actions/runs/{run}/artifacts?per_page=100"
    pattern = rf"{kind}-{attempt}" + (r"-[1-6]" if kind == "frozen" else "")
    for _ in range(90):
        result = subprocess.run(
            ["gh", "api", url, "--jq", ".artifacts[].name"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode == 0:
            for name in result.stdout.splitlines():
                if re.fullmatch(pattern, name):
                    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
                        print("name=" + name, file=output)
                    return
        time.sleep(8)
    raise RuntimeError("Verified reference exchange unavailable. No compute may start.")


if __name__ == "__main__":
    wait_for(sys.argv[1])
