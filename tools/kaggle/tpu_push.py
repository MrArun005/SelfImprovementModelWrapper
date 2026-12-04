"""Push one TPU GRPO job (tools/kaggle/tpu_grpo.py) to Kaggle, or report on it.

    KAGGLE_API_TOKEN=... KAGGLE_USER=<kaggle username> python3 tools/kaggle/tpu_push.py [--profile rsi-tpu] [--round 1] [--kaggle <cli>]

The job clones this repo at origin/main's commit, mounts the starting model's Kaggle output (profile kaggle.startFrom
for round 1, else the previous TPU round), and runs tools/kaggle/tpu_grpo.py. Kaggle allows one TPU session at a time
and has no cancel: this refuses to push while the job already exists and is queued or running.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "kaggle"))
from driver import sh, status  # noqa: E402


def run_py(repo, commit, env):
    return "\n".join([
        "import os, subprocess, sys",
        f"subprocess.run(['git', 'clone', '-q', {repo!r}, '/tmp/sic-repo'], check=True)",
        f"subprocess.run(['git', '-C', '/tmp/sic-repo', 'checkout', '-q', {commit!r}], check=True)",
        f"env = dict(os.environ, **{env!r})",
        "sys.exit(subprocess.run([sys.executable, '/tmp/sic-repo/tools/kaggle/tpu_grpo.py'], env=env).returncode)",
    ]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="rsi-tpu")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--kaggle", default="kaggle")
    a = ap.parse_args()
    user = os.environ["KAGGLE_USER"]
    cfg = json.loads((ROOT / "config/default.json").read_text())
    kg = {**cfg["kaggle"], **cfg["profiles"][a.profile].get("kaggle", {})}
    name = f"{kg['kernelPrefix']}{a.round}"
    st = status(a.kaggle, f"{user}/{name}")
    if st in ("queued", "running", "complete"):
        print(f"{name}: {st} (not pushing again)")
        return
    source = kg["startFrom"] if a.round == 1 else f"{kg['kernelPrefix']}{a.round - 1}"
    commit = sh("git", "rev-parse", "origin/main").strip()
    env = {"SIC_PROFILE": a.profile, "ROUND": str(a.round), "MODEL_SRC": "/kaggle/input"}
    with tempfile.TemporaryDirectory() as d:
        Path(d, "run.py").write_text(run_py(kg["repoUrl"], commit, env))
        Path(d, "kernel-metadata.json").write_text(json.dumps({
            "id": f"{user}/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": False, "enable_tpu": True, "enable_internet": True, "machine_shape": "Tpu1VmV38",
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [f"{user}/{source}"]}))
        out = subprocess.run([a.kaggle, "kernels", "push", "-p", d], text=True, capture_output=True)
    msg = (out.stdout + out.stderr).strip()
    print(f"{name}: {'NOT started' if 'error' in msg.lower() else 'pushed'} ({msg.splitlines()[-1][:200] if msg else ''})")


if __name__ == "__main__":
    main()
