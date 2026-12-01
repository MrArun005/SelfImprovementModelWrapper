"""Advance a CPU-only self-improvement loop on Kaggle CPU jobs by one step (idempotent; run it as often as you like).

    KAGGLE_API_TOKEN=... KAGGLE_USER=<kaggle username> python3 tools/kaggle/cpu_driver.py [--profile rsi-cpu] [--kaggle <cli>] [--retry]

A round = 5 search jobs (parallel) -> 1 train job -> exam jobs (parallel); in round 1 the starting model also sits the
exam (model round 0) while the search runs. Kaggle allows 5 CPU jobs at once, so jobs are started as slots free up.
Each job clones this repo at origin/main's commit and runs tools/kaggle/cpu_round.sh; jobs mount the outputs they need
(the current model, and for training this round's search outputs). When every job of the round is complete, results
are downloaded (data files only), folded in with `src/rsi/cli.js record`, committed and pushed.
The token comes from the environment and is never written anywhere.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "kaggle"))
from driver import sh, plan, status  # noqa: E402


def run_py(repo, commit, env):
    lines = ["import os, subprocess, sys",
             f"subprocess.run(['git', 'clone', '-q', {repo!r}, '/tmp/sic-repo'], check=True)",
             f"subprocess.run(['git', '-C', '/tmp/sic-repo', 'checkout', '-q', {commit!r}], check=True)",
             f"env = dict(os.environ, **{env!r})",
             "sys.exit(subprocess.run(['bash', '/tmp/sic-repo/tools/kaggle/cpu_round.sh'], env=env).returncode)"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="rsi-cpu")
    ap.add_argument("--kaggle", default="kaggle")
    ap.add_argument("--retry", action="store_true", help="push failed jobs of this round again (after a fix)")
    a = ap.parse_args()
    user = os.environ["KAGGLE_USER"]
    cfg = json.loads((ROOT / "config/default.json").read_text())
    kg = {**cfg["kaggle"], **cfg["profiles"][a.profile].get("kaggle", {})}
    sh("git", "fetch", "-q", "origin", "main")
    sh("git", "merge", "-q", "--no-edit", "origin/main")
    p = plan(a.profile)
    if p.get("stop"):
        print(f"stopped: {p['stop']}")
        return
    r = int(p["round"])
    pre = kg["kernelPrefix"]
    start_src = kg["startFrom"]  # the model round 1 continues from (another loop's job output)
    prev_att = kg.get("trainAttempts", {}).get(str(r - 1), 1)
    model_src = start_src if r == 1 else (f"{pre}{r - 1}-t" if prev_att == 1 else f"{pre}{r - 1}-t{prev_att}")
    n = kg["cpuJobs"]
    # trainAttempt > 1 names a fresh train job and fresh exams for the round (after a broken training run), while the
    # round's search jobs and the starting-model exams are reused
    att = kg.get("trainAttempts", {}).get(str(r), 1)
    tname = f"{pre}{r}-t" if att == 1 else f"{pre}{r}-t{att}"
    ename = (lambda i: f"{pre}{r}-e{i}") if att == 1 else (lambda i: f"{pre}{r}-e{att}x{i}")
    jobs = {}
    for i in range(n):
        jobs[f"{pre}{r}-s{i}"] = {"PHASE": "search", "SHARD": str(i), "needs": [], "sources": [model_src]}
        jobs[ename(i)] = {"PHASE": "exam", "SHARD": str(i), "MODEL_ROUND": str(r), "needs": [tname], "sources": [tname]}
        if r == 1:
            jobs[f"{pre}{r}-b{i}"] = {"PHASE": "exam", "SHARD": str(i), "MODEL_ROUND": "0", "needs": [], "sources": [start_src]}
    jobs[tname] = {"PHASE": "train", "needs": [f"{pre}{r}-s{i}" for i in range(n)],
                           "sources": [model_src] + [f"{pre}{r}-s{i}" for i in range(n)]}
    # a complete job never changes: remember it, so each step only asks Kaggle about unfinished jobs (Kaggle rate-limits
    # status requests)
    done_file = Path(os.environ.get("SIC_KAGGLE_DONE_CACHE", Path.home() / ".cache" / "sic-kaggle-complete.json"))
    done = set(json.loads(done_file.read_text())) if done_file.exists() else set()
    st = {}
    for name in jobs:
        st[name] = "complete" if name in done else status(a.kaggle, f"{user}/{name}")
        time.sleep(0 if name in done else 2)
    done_file.parent.mkdir(parents=True, exist_ok=True)
    done_file.write_text(json.dumps(sorted(done | {k for k, v in st.items() if v == "complete"})))
    failed = [k for k, v in st.items() if v in ("error", "cancel")]
    if failed and not a.retry:
        print(f"round {r}: failed jobs {failed} (fix, then run with --retry)")
        sys.exit(2)
    if all(v == "complete" for v in st.values()):
        record(a, cfg, r, jobs, user)
        return
    commit = sh("git", "rev-parse", "origin/main").strip()
    started = []
    for name, j in jobs.items():
        if not (st[name] == "missing" or (a.retry and st[name] in ("error", "cancel"))):
            continue
        if any(st[d] != "complete" for d in j["needs"]):
            continue
        env = {"SIC_PROFILE": a.profile, "ROUND": str(r), "MODEL_SRC": "/kaggle/input",
               **{k: v for k, v in j.items() if k not in ("needs", "sources")}}
        with tempfile.TemporaryDirectory() as d:
            Path(d, "run.py").write_text(run_py(kg["repoUrl"], commit, env))
            Path(d, "kernel-metadata.json").write_text(json.dumps({
                "id": f"{user}/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script",
                "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
                "dataset_sources": [], "competition_sources": [], "kernel_sources": [f"{user}/{s}" for s in j["sources"]]}))
            out = subprocess.run([a.kaggle, "kernels", "push", "-p", d], text=True, capture_output=True)
        msg = (out.stdout + out.stderr).strip()
        if "error" in msg.lower():
            print(f"{name}: not started ({msg.splitlines()[-1][:160]})")
            break  # e.g. all 5 CPU slots busy: try again next step
        started.append(name)
    summary = {}
    for v in st.values():
        summary[v] = summary.get(v, 0) + 1
    print(f"round {r}: {summary}; started {started}")


def record(a, cfg, r, jobs, user):
    with tempfile.TemporaryDirectory() as d:
        for name, j in jobs.items():
            sh(a.kaggle, "kernels", "output", f"{user}/{name}", "-p", str(Path(d, name)), "--file-pattern", r"\.(jsonl|json|txt)$")
        root = Path(d)
        search, exam, train = root / "_search", root / "_exam", root / "_train"
        for x in (search, exam, train):
            x.mkdir()
        for f in root.rglob("*.jsonl"):
            if "/search/" in str(f):
                f.rename(search / f"{f.parent.parent.parent.name}-{f.name}")
            elif "/exam/" in str(f):
                f.rename(exam / f"{f.parent.parent.parent.name}-{f.name}")
        for f in root.rglob("*.json"):
            if "/train/" in str(f):
                f.rename(train / f.name)
        env = dict(os.environ, SIC_PROFILE=a.profile)
        sh("node", "src/rsi/cli.js", "record", f"--round={r}", f"--run-id=kaggle-cpu:{jobs and list(jobs)[0].rsplit('-', 1)[0]}",
           f"--search-dir={search}", f"--exam-dir={exam}", f"--train-dir={train}", env=env, capture=False)
    prof = cfg["profiles"][a.profile]["rsi"]
    sh("git", "add", "--", prof["stateDir"], prof["reportFile"])
    sh("git", "commit", "-q", "-m", f"{a.profile}: round {r} (Kaggle CPU jobs)")
    for ref in ("main", sh("git", "rev-parse", "--abbrev-ref", "HEAD").strip()):
        for _ in range(4):
            if subprocess.run(["git", "push", "-q", "origin", f"HEAD:{ref}"], cwd=ROOT, capture_output=True).returncode == 0:
                break
            sh("git", "pull", "-q", "--no-rebase", "--no-edit", "origin", "main")
    print(f"round {r}: recorded and pushed")


if __name__ == "__main__":
    main()
