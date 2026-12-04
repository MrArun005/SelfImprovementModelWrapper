"""GRPO round on a Kaggle TPU (8x v5e) with Tunix, built so that no single failure loses the run.

Runs inside a Kaggle TPU job (pushed by tools/kaggle/tpu_push.py) from a checkout of this repo:
    SIC_PROFILE=rsi-tpu MODEL_SRC=/kaggle/input python3 tools/kaggle/tpu_grpo.py

Steps, each isolated (a failed step is logged in out/tpu-result.json and the later steps still run where they can):
  setup      Node.js + npm ci + the problem set (our judge is JavaScript; model-written code only runs in its sandbox)
  prompts    training prompts: attempt-bank problems the starting model solves 1-7 of 8 times (`cli.js prepare`)
  merge      the starting model = base + previous round's LoRA, merged (peft; plain safetensors math as fallback)
  load       actor (LoRA via qwix) + frozen reference on a fsdp=8 mesh (2 KV heads cannot be split 8 ways)
  exam_before  the starting model on the 400-problem exam (10 attempts at temperature 0.2), judged by our judge
  smoke      2 GRPO steps: catches API errors in minutes, not hours
  train      GRPO until the time budget, checkpointing every few steps (a crash keeps what was trained)
  exam_after   the trained model on the same exam: paired with exam_before (same pipeline, same problems)
  save       LoRA weights (numpy) + per-problem results to /kaggle/working/out
Memory errors in generation retry at half the batch. Results are written after every step.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

T0 = time.time()
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = "/kaggle/working/out"
os.makedirs(OUT, exist_ok=True)
R = {"steps": {}, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
S = {}  # objects shared between steps


def save():
    R["elapsedSeconds"] = round(time.time() - T0)
    with open(f"{OUT}/tpu-result.json", "w") as f:
        json.dump(R, f, indent=1, default=str)


def step(name):
    def wrap(fn):
        t = time.time()
        print(f"\n=== {name} (t={time.time() - T0:.0f}s)", flush=True)
        try:
            R["steps"][name] = {"ok": True, "result": fn(), "s": round(time.time() - t)}
        except BaseException as e:  # noqa: BLE001 — one failing step must not end the job
            traceback.print_exc()
            R["steps"][name] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:800]}", "s": round(time.time() - t)}
        print(f"=== {name}: {'ok' if R['steps'][name]['ok'] else 'FAILED'}", flush=True)
        save()
        return R["steps"][name]["ok"]
    return wrap


def ok(name):
    return R["steps"].get(name, {}).get("ok", False)


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=True, cwd=REPO, text=True, capture_output=True, **kw).stdout


CFG = json.load(open(f"{REPO}/config/default.json"))
PROFILE = os.environ.get("SIC_PROFILE", "rsi-tpu")
TP = CFG["profiles"][PROFILE]["rsi"]["tpu"]
NODE_BIN = "/tmp/node/bin"


@step("setup")
def _():
    os.makedirs("/tmp/node", exist_ok=True)
    sh(f"curl -fsSL {CFG['kaggle']['nodeUrl']} | tar -xJ -C /tmp/node --strip-components=1")
    os.environ["PATH"] = f"{NODE_BIN}:{os.environ['PATH']}"
    os.environ["SIC_PROFILE"] = PROFILE
    os.environ["SIC_QUIET"] = "1"
    sh("npm ci --ignore-scripts --no-audit --no-fund")
    sh("node src/rsi/cli.js prefetch")
    subprocess.run("pip install -q peft 2>&1 | tail -1", shell=True)
    import jax
    return {"node": sh("node --version").strip(), "devices": len(jax.devices()), "kind": jax.devices()[0].device_kind}


@step("prompts")
def _():
    empty = tempfile.mkdtemp()
    sh(f"node src/rsi/cli.js prepare --round=1 --search-dir={empty} --out=/tmp/ft --base-dir=/tmp/base")
    rows = [json.loads(line) for line in open(glob.glob("/tmp/ft/*prompts*.jsonl")[0]) if line.strip()]
    sh(f"node src/rsi/cli.js exam-prompts --out=/tmp/exam-prompts.jsonl")
    exam = [json.loads(line) for line in open("/tmp/exam-prompts.jsonl") if line.strip()]
    S["train_rows"], S["exam_rows"] = rows, exam
    return {"trainProblems": len(rows), "examProblems": len(exam)}


@step("merge")
def _():
    from huggingface_hub import snapshot_download
    base = snapshot_download(CFG["finetune"]["baseModel"], revision=CFG["finetune"]["baseRevision"],
                             allow_patterns=["*.json", "*.safetensors", "*.txt"])
    S["merged"] = base
    ad = sorted(glob.glob(f"{os.environ.get('MODEL_SRC', '/kaggle/input')}/**/adapter_config.json", recursive=True))
    if not ad:
        return {"path": base, "how": "no adapter mounted: starting from the base model"}
    adir, dst = os.path.dirname(ad[0]), "/tmp/merged"
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
        PeftModel.from_pretrained(m, adir).merge_and_unload().save_pretrained(dst, safe_serialization=True)
        AutoTokenizer.from_pretrained(base).save_pretrained(dst)
        S["merged"] = dst
        return {"path": dst, "how": "peft", "adapter": adir}
    except Exception as e:  # noqa: BLE001
        print("peft merge failed, manual merge:", repr(e), flush=True)
    import torch
    from safetensors.torch import load_file, save_file
    cfg = json.load(open(f"{adir}/adapter_config.json"))
    scale = cfg["lora_alpha"] / cfg["r"]
    lora = load_file(glob.glob(f"{adir}/*.safetensors")[0])
    shutil.copytree(base, dst, dirs_exist_ok=True)
    n = 0
    for f in glob.glob(f"{dst}/*.safetensors"):
        w = load_file(f)
        for k in list(w):
            if not k.endswith(".weight"):
                continue
            stem = k[: -len(".weight")]
            a = [x for x in lora if x.endswith(stem + ".lora_A.weight")]
            b = [x for x in lora if x.endswith(stem + ".lora_B.weight")]
            if a and b:
                w[k] = (w[k].float() + scale * (lora[b[0]].float() @ lora[a[0]].float())).to(w[k].dtype)
                n += 1
        save_file(w, f, metadata={"format": "pt"})
    if n == 0:
        raise RuntimeError("manual merge matched no LoRA weights")
    S["merged"] = dst
    return {"path": dst, "how": f"manual ({n} matrices)", "adapter": adir}


def load_model():
    from tunix.models.qwen2 import model as Q, params as P
    return P.create_model_from_safe_tensors(S["merged"], Q.ModelConfig.qwen2p5_1p5b(), S["mesh"])


@step("load")
def _():
    import jax
    import qwix
    from tunix.models.qwen2 import model as Q
    from transformers import AutoTokenizer
    S["mesh"] = jax.make_mesh((len(jax.devices()), 1), ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 2)
    S["cfg"] = Q.ModelConfig.qwen2p5_1p5b()
    S["tok"] = AutoTokenizer.from_pretrained(S["merged"])
    S["ref"] = load_model()
    base = load_model()
    out = {}
    for pattern in (".*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj).*", ".*(attn|mlp).*"):
        try:
            provider = qwix.LoraProvider(module_path=pattern, rank=TP["loraRank"], alpha=TP["loraAlpha"])
            S["actor"] = qwix.apply_lora_to_model(base, provider, **base.get_model_input())
            out["loraPattern"] = pattern
            break
        except Exception as e:  # noqa: BLE001
            out[f"lora_failed:{pattern}"] = repr(e)[:300]
    if "actor" not in S:
        raise RuntimeError(f"LoRA could not be applied: {out}")
    from flax import nnx
    out["loraParams"] = int(sum(x.size for x in jax.tree.leaves(nnx.state(S["actor"], nnx.LoRAParam))))
    return out


def chat(system, user):
    return S["tok"].apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                        tokenize=False, add_generation_prompt=True)


def generate(model, prompts, temperature, max_tokens, seed):
    """All completions for prompts; a memory error halves the batch and retries."""
    from tunix.generate import sampler as Smp
    cfg = S["cfg"]
    sampler = Smp.Sampler(transformer=model, tokenizer=S["tok"], cache_config=Smp.CacheConfig(
        cache_size=TP["maxPromptTokens"] + max_tokens + 64, num_layers=cfg.num_layers, num_kv_heads=cfg.num_kv_heads, head_dim=cfg.head_dim))
    out, i, batch = [], 0, TP["samplerBatch"]
    while i < len(prompts):
        chunk = prompts[i:i + batch]
        try:
            res = sampler(chunk + [chunk[-1]] * (batch - len(chunk)), max_generation_steps=max_tokens, max_prompt_length=TP["maxPromptTokens"],
                          temperature=temperature, top_p=0.95, seed=seed + i, echo=False)
            out += res.text[:len(chunk)]
            i += len(chunk)
            if i % (batch * 10) == 0 or i == len(prompts):
                print(f"  generated {i}/{len(prompts)} (t={time.time() - T0:.0f}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            if ("RESOURCE_EXHAUSTED" in str(e) or "memory" in str(e).lower()) and batch > 4:
                batch //= 2
                print(f"  out of memory: batch {batch}", flush=True)
                continue
            raise
    return out


def judge(problem_ids, replies, exam, partial):
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for pid, text in zip(problem_ids, replies):
            f.write(json.dumps({"problemId": pid, "reply": text}) + "\n")
    out = sh(f"node src/rsi/cli.js judge --in={f.name}" + (" --exam" if exam else "") + (" --partial" if partial else ""))
    os.unlink(f.name)
    res = [json.loads(x) for x in out.splitlines() if x.startswith("{")]
    if len(res) != len(replies):
        raise RuntimeError(f"judge returned {len(res)} results for {len(replies)} replies")
    return res


def exam(model, tag):
    rows, k = S["exam_rows"], TP["examSamples"]
    prompts = [chat(r["system"], r["user"]) for r in rows for _ in range(k)]
    ids = [r["problemId"] for r in rows for _ in range(k)]
    replies = generate(model, prompts, TP["examTemperature"], TP["maxCompletionTokens"], seed=1000)
    res = judge(ids, replies, exam=True, partial=False)
    per = {}
    for pid, r in zip(ids, res):
        per.setdefault(pid, [0, 0])
        per[pid][0] += 1
        per[pid][1] += int(r["pass"])
    with open(f"{OUT}/exam-{tag}.jsonl", "w") as f:
        for pid, (n, p) in per.items():
            f.write(json.dumps({"tag": tag, "problemId": pid, "samples": n, "passed": p}) + "\n")
    return {"problems": len(per), "passAt1": round(sum(p / n for n, p in per.values()) / len(per), 4)}


@step("exam_before")
def _():
    return exam(S["ref"], "before")


def make_learner(max_steps, ckpt_dir):
    import optax
    from tunix.rl import rl_cluster as C
    from tunix.rl.grpo.grpo_learner import GRPOConfig, GRPOLearner
    from tunix.rl.rollout import base_rollout
    mesh = S["mesh"]
    eos = [t for t in (S["tok"].convert_tokens_to_ids("<|im_end|>"), S["tok"].eos_token_id) if isinstance(t, int)]
    training = C.RLTrainingConfig(
        actor_optimizer=optax.adamw(TP["learningRate"], weight_decay=0.0), eval_every_n_steps=10 ** 9, max_steps=max_steps,
        mini_batch_size=TP["promptsPerStep"], train_micro_batch_size=1, rollout_micro_batch_size=TP["promptsPerStep"],
        compute_logps_micro_batch_size=TP["promptsPerStep"], checkpoint_root_directory=ckpt_dir)
    try:
        import orbax.checkpoint as ocp
        training.checkpointing_options = ocp.CheckpointManagerOptions(save_interval_steps=TP["checkpointEverySteps"], max_to_keep=2)
    except Exception as e:  # noqa: BLE001
        print("checkpoint options unavailable:", repr(e), flush=True)
    rollout = base_rollout.RolloutConfig(max_tokens_to_generate=TP["trainMaxCompletionTokens"], max_prompt_length=TP["maxPromptTokens"],
                                         kv_cache_size=TP["maxPromptTokens"] + TP["trainMaxCompletionTokens"] + 64, temperature=0.9, top_p=1.0, eos_tokens=eos)
    cluster = C.RLCluster(actor=S["actor"], reference=S["ref"], tokenizer=S["tok"], cluster_config=C.ClusterConfig(
        role_to_mesh={C.Role.ACTOR: mesh, C.Role.REFERENCE: mesh, C.Role.ROLLOUT: mesh}, rollout_engine="vanilla",
        offload_to_cpu=False, training_config=training, rollout_config=rollout))
    return GRPOLearner(rl_cluster=cluster, algo_config=GRPOConfig(num_generations=TP["numGenerations"], num_iterations=1, beta=0.0, epsilon=0.2),
                       reward_fns=[reward])


STATS = {"judged": 0, "passed": 0, "rewardCalls": 0}


def reward(prompts, completions, problemId, **_):
    res = judge(problemId, completions, exam=False, partial=True)
    STATS["judged"] += len(res)
    STATS["passed"] += sum(r["pass"] for r in res)
    STATS["rewardCalls"] += 1
    scale = CFG["profiles"][PROFILE]["rsi"]["grpo"].get("partialScale", 0.5)
    return [1.0 if r["pass"] else scale * r.get("fraction", 0.0) for r in res]


def batches(rows, n_steps):
    per = TP["promptsPerStep"]
    out = []
    for i in range(n_steps):
        chunk = [rows[(i * per + j) % len(rows)] for j in range(per)]
        out.append({"prompts": [chat(r["messages"][0]["content"], r["messages"][1]["content"]) for r in chunk],
                    "problemId": [r["problemId"] for r in chunk]})
    return out


@step("smoke")
def _():
    t = time.time()
    make_learner(TP["smokeSteps"], None).train(batches(S["train_rows"], TP["smokeSteps"]))
    S["step_s"] = (time.time() - t) / TP["smokeSteps"]
    return {"steps": TP["smokeSteps"], "secondsPerStep": round(S["step_s"], 1), **STATS}


@step("train")
def _():
    if not ok("smoke"):
        raise RuntimeError("smoke test failed: not training")
    budget = TP["sessionSeconds"] - (time.time() - T0) - TP["examReserveSeconds"]
    steps = max(1, int(budget / max(S["step_s"], 1.0)))
    R["plannedSteps"] = steps
    save()
    make_learner(steps, f"{OUT}/ckpt").train(batches(S["train_rows"], steps))
    return {"steps": steps, **STATS, "trainPassRate": round(STATS["passed"] / max(STATS["judged"], 1), 4)}


@step("exam_after")
def _():
    if not (ok("smoke") or ok("train")):
        raise RuntimeError("no training happened")
    return exam(S["actor"], "after")


@step("save")
def _():
    import numpy as np
    from flax import nnx
    lora = nnx.state(S["actor"], nnx.LoRAParam)
    flat = {"/".join(map(str, k)): np.asarray(v.value if hasattr(v, "value") else v) for k, v in nnx.to_flat_state(lora)}
    np.savez(f"{OUT}/lora.npz", **flat)
    b = R["steps"].get("exam_before", {}).get("result", {})
    a = R["steps"].get("exam_after", {}).get("result", {})
    return {"loraTensors": len(flat), "examBefore": b.get("passAt1"), "examAfter": a.get("passAt1")}


print("\nSUMMARY", json.dumps({k: v["ok"] for k, v in R["steps"].items()}), flush=True)
sys.exit(0)
