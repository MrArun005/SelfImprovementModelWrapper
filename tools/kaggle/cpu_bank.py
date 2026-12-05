"""Keep all 5 Kaggle CPU slots busy building an "attempt bank": the current best model attempts every practice problem
several times and the judge scores each attempt. The bank is what later training starts from (GRPO problem choice by
pass rate, DPO pass/fail pairs, advantage-weighted samples), so GPU/TPU hours go to training, not to sampling.

    KAGGLE_API_TOKEN=... KAGGLE_USER=<kaggle username> python3 tools/kaggle/cpu_bank.py [--profile rsi-bank] [--kaggle <cli>]

Idempotent; run it every couple of hours. Each step:
  1. asks Kaggle only about bank jobs not yet known to be finished (Kaggle rate-limits status requests),
  2. for each newly finished job, downloads its outputs and appends the per-problem stats to <stateDir>/search.jsonl
     (attempted code stays in the job's Kaggle output, which later jobs mount),
  3. starts the next bank jobs until kaggle.cpuJobsAtOnce are running. Jobs walk over the profile's search shards in
     passes, each pass at a new sampling round (fresh attempts); one job takes rsi.search.shards / kaggle.cpuJobs shards.
State (which jobs exist and which are recorded) lives in <stateDir>/bank.json, committed with the stats.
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
from driver import sh, status  # noqa: E402
from cpu_driver import run_py  # noqa: E402


def push(a, kg, user, commit, name, env, sources):
    """Start one Kaggle CPU job running tools/kaggle/cpu_round.sh with env; False if Kaggle refused it."""
    with tempfile.TemporaryDirectory() as d:
        Path(d, "run.py").write_text(run_py(kg["repoUrl"], commit, env))
        Path(d, "kernel-metadata.json").write_text(json.dumps({
            "id": f"{user}/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [f"{user}/{s}" for s in sources]}))
        out = subprocess.run([a.kaggle, "kernels", "push", "-p", d], text=True, capture_output=True)
    msg = (out.stdout + out.stderr).strip()
    if "error" in msg.lower():
        print(f"{name}: not started ({msg.splitlines()[-1][:160]})")
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="rsi-bank")
    ap.add_argument("--kaggle", default="kaggle")
    a = ap.parse_args()
    user = os.environ["KAGGLE_USER"]
    sh("git", "fetch", "-q", "origin", "main")
    sh("git", "merge", "-q", "--no-edit", "origin/main")
    cfg = json.loads((ROOT / "config/default.json").read_text())
    prof = cfg["profiles"][a.profile]
    kg = {**cfg["kaggle"], **prof.get("kaggle", {})}
    state_dir = ROOT / prof["rsi"]["stateDir"]
    state_dir.mkdir(parents=True, exist_ok=True)
    bank_file = state_dir / "bank.json"
    bank = json.loads(bank_file.read_text()) if bank_file.exists() else {"jobs": {}, "next": 0}
    jobs_per_pass = kg["cpuJobs"]
    pre = kg["kernelPrefix"]

    # 1. status of unfinished jobs only
    for name, j in bank["jobs"].items():
        if j["state"] in ("recorded", "failed"):
            continue
        st = status(a.kaggle, f"{user}/{name}")
        time.sleep(2)
        j["state"] = {"complete": "complete", "error": "failed", "cancel": "failed"}.get(st, j["state"])

    # 2. record finished jobs
    recorded = []
    touched = {state_dir}
    for name, j in bank["jobs"].items():
        if j["state"] != "complete":
            continue
        exam = j.get("kind") == "exam"
        with tempfile.TemporaryDirectory() as d:
            sh(a.kaggle, "kernels", "output", f"{user}/{name}", "-p", d, "--file-pattern",
               r"exam/.*\.jsonl$" if exam else r"search/.*\.jsonl$")
            stats = []
            for f in Path(d).rglob("*.jsonl"):
                for line in f.read_text().splitlines():
                    if line.strip():
                        r = json.loads(line)
                        if exam or r.get("kind") == "stat":
                            stats.append({**r, "job": name})
        out_dir = ROOT / cfg["profiles"][j["profile"]]["rsi"]["stateDir"] if exam else state_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        touched.add(out_dir)
        with open(out_dir / ("exam.jsonl" if exam else "search.jsonl"), "a", encoding="utf-8") as out:
            for r in stats:
                out.write(json.dumps(r) + "\n")
        j["state"], j["problems"] = "recorded", len(stats)
        recorded.append(f"{name} ({len(stats)} problems)")

    # 3. fill the free slots
    running = sum(1 for j in bank["jobs"].values() if j["state"] == "started")
    commit = sh("git", "rev-parse", "origin/main").strip()
    started = []
    # queued one-off jobs (kaggle.priorityJobs, e.g. examining another model) take free slots before bank jobs
    for pj in kg.get("priorityJobs", []):
        if running >= kg["cpuJobsAtOnce"]:
            break
        if pj["name"] in bank["jobs"]:
            continue
        env = {"SIC_PROFILE": pj["profile"], "ROUND": "1",
               **{k: v for k, v in pj.items() if k not in ("name", "profile", "sources")}}
        if not push(a, kg, user, commit, pj["name"], env, pj.get("sources", [])):
            break
        bank["jobs"][pj["name"]] = {"state": "started", "kind": pj["PHASE"], "profile": pj["profile"]}
        running += 1
        started.append(pj["name"])
    while running < kg["cpuJobsAtOnce"]:
        k = bank["next"]
        # a layout change (shards / jobs per pass) starts a fresh pass at a new sampling round, so the new shard
        # mapping never mixes with the old one inside a round
        lay = bank.setdefault("layout", {"start": 0, "round": 1, "jobsPerPass": jobs_per_pass})
        if lay["jobsPerPass"] != jobs_per_pass:
            done_rounds = lay["round"] + (k - lay["start"] + lay["jobsPerPass"] - 1) // lay["jobsPerPass"]
            lay = bank["layout"] = {"start": k, "round": done_rounds, "jobsPerPass": jobs_per_pass}
        sampling_round = lay["round"] + (k - lay["start"]) // jobs_per_pass
        shard = (k - lay["start"]) % jobs_per_pass
        name = f"{pre}{k}"
        # startFrom "ollama" = the profile's published base model as is (e.g. the untrained 7B), no mounted model
        base = kg["startFrom"] == "ollama"
        env = {"SIC_PROFILE": a.profile, "PHASE": "search", "ROUND": str(sampling_round), "SHARD": str(shard),
               "MODEL_SRC": "ollama" if base else "/kaggle/input"}
        if not push(a, kg, user, commit, name, env, [] if base else [kg["startFrom"]]):
            break  # e.g. all CPU slots busy with other work: try again next step
        bank["jobs"][name] = {"state": "started", "round": sampling_round, "shard": shard, "model": kg["startFrom"]}
        bank["next"] = k + 1
        running += 1
        started.append(name)

    bank_file.write_text(json.dumps(bank, indent=1) + "\n")
    if recorded or started:
        sh("git", "add", "--", *sorted(str(t.relative_to(ROOT)) for t in touched))
        sh("git", "commit", "-q", "-m", f"{a.profile}: recorded {len(recorded)}, started {len(started)} (Kaggle CPU)")
        for ref in ("main", sh("git", "rev-parse", "--abbrev-ref", "HEAD").strip()):
            for _ in range(4):
                if subprocess.run(["git", "push", "-q", "origin", f"HEAD:{ref}"], cwd=ROOT, capture_output=True).returncode == 0:
                    break
                sh("git", "pull", "-q", "--no-rebase", "--no-edit", "origin", "main")
    states = {}
    for j in bank["jobs"].values():
        states[j["state"]] = states.get(j["state"], 0) + 1
    total = sum(j.get("problems", 0) for j in bank["jobs"].values() if j.get("kind") != "exam")
    print(f"bank: {states}; recorded {recorded}; started {started}; problems banked so far {total}")


if __name__ == "__main__":
    main()
