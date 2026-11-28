"""Check the APPS test cases we use against APPS's own reference solutions (runs inside a throwaway Kaggle CPU job).

A problem is kept only if at least one of its first `--tries` reference Python solutions prints the expected tokens for
every one of our (capped) cases; problems whose tests disagree with their own reference solutions are dropped, so a
faulty case can never decide an exam result. Reads data/apps-stdio.json (written by `node src/rsi/cli.js prefetch`
with SIC_PROFILE=rsi-7b-hard), writes the verified ids as JSON.
    python3 tools/kaggle/verify_apps.py --raw data/apps-train.jsonl --cases data/apps-stdio.json --out verified.json
"""
import argparse
import json
import os
import subprocess
import tempfile

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--cases", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tries", type=int, default=3)
ap.add_argument("--timeout", type=float, default=10)
a = ap.parse_args()

problems = json.load(open(a.cases))["problems"]
raw = {}
for line in open(a.raw):
    r = json.loads(line)
    raw[f"apps_{r['id']}"] = r


def passes(src, cases, d):
    f = os.path.join(d, "s.py")
    open(f, "w").write(src)
    for c in cases:
        try:
            r = subprocess.run(["python3", "-I", f], input=c["input"], capture_output=True, text=True, timeout=a.timeout, cwd=d, env={"PATH": "/usr/bin:/bin"})
        except subprocess.TimeoutExpired:
            return False
        if r.stdout.split() != c["output"].split():
            return False
    return True


verified, report = [], {"checked": 0, "verified": 0, "noSolution": 0}
with tempfile.TemporaryDirectory() as d:
    for p in problems:
        report["checked"] += 1
        sols = json.loads(raw[p["id"]].get("solutions") or "[]")[: a.tries]
        if not sols:
            report["noSolution"] += 1
            continue
        if any(passes(s, p["cases"], d) for s in sols):
            verified.append(p["id"])
report["verified"] = len(verified)
json.dump({"verified": sorted(verified), "report": report}, open(a.out, "w"), indent=1)
print(json.dumps(report))
