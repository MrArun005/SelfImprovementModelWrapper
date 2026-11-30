"""Reinforcement learning (GRPO) on the system's own attempts: the model samples several answers per training problem,
each answer is judged by the problem's tests (node src/rsi/cli.js judge, the same sandboxed judge as everywhere else),
and the model is pushed toward the answers that passed relative to the ones that failed. Unlike imitation of verified
solutions, failures carry signal too. LoRA on the base model; runs on a GPU (Kaggle T4).

    python tools/finetune/grpo.py --settings <dir>/settings.json

Settings (written by `node src/rsi/cli.js prepare` when rsi.trainer is "grpo"): baseDir, promptsFile ({problemId,
messages} per line), repoDir, adapterDir, metricsFile, outputDir, and the training values from config rsi.grpo.train.
Model-written code is only ever executed by the judge's sandbox, never here.
"""
import argparse
import json
import os
import subprocess
import tempfile
import time

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM
from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", required=True)
    s = json.load(open(ap.parse_args().settings, encoding="utf-8"))
    t0 = time.time()
    rows = [json.loads(line) for line in open(s["promptsFile"], encoding="utf-8") if line.strip()]
    data = Dataset.from_list([{"prompt": r["messages"], "problemId": r["problemId"]} for r in rows])
    stats = {"judged": 0, "passed": 0, "batches": 0}
    per_problem = {}

    def reward(prompts, completions, problemId, **_):
        texts = [c[-1]["content"] if isinstance(c, list) else str(c) for c in completions]
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as f:
            for pid, text in zip(problemId, texts):
                f.write(json.dumps({"problemId": pid, "reply": text}) + "\n")
            name = f.name
        partial = s.get("rewardMode") == "partial"
        cmd = ["node", "src/rsi/cli.js", "judge", f"--in={name}"] + (["--partial"] if partial else [])
        out = subprocess.run(cmd, cwd=s["repoDir"], capture_output=True,
                             text=True, check=True, env={**os.environ, "SIC_QUIET": "1"})
        os.unlink(name)
        res = [json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")]
        if len(res) != len(texts):
            raise RuntimeError(f"judge returned {len(res)} results for {len(texts)} answers: {out.stderr[-500:]}")
        stats["judged"] += len(res)
        stats["passed"] += sum(r["pass"] for r in res)
        stats["batches"] += 1
        for pid, r in zip(problemId, res):  # per-problem pass counts: the next round picks problems from these
            e = per_problem.setdefault(pid, [0, 0])
            e[0] += 1
            e[1] += int(r["pass"])
        if partial:
            # partial credit: a full pass is worth 1; otherwise the share of tests passed, scaled down
            return [1.0 if r["pass"] else s["partialScale"] * r.get("fraction", 0.0) for r in res]
        return [1.0 if r["pass"] else 0.0 for r in res]

    class TimeLimit(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if time.time() - t0 > s["maxTrainSeconds"]:
                control.should_training_stop = True
            return control

    args = GRPOConfig(
        output_dir=s["outputDir"], seed=s["seed"], learning_rate=s["learningRate"], beta=s["beta"],
        per_device_train_batch_size=s["batchSize"], gradient_accumulation_steps=s["gradAccumSteps"],
        num_generations=s["numGenerations"], max_prompt_length=s["maxPromptTokens"], max_completion_length=s["maxCompletionTokens"],
        temperature=s["temperature"], num_train_epochs=s["epochs"], max_steps=s.get("maxSteps", -1),
        fp16=s["dtype"] == "float16", bf16=s["dtype"] == "bfloat16", gradient_checkpointing=s["gradientCheckpointing"],
        logging_steps=s["logEverySteps"], save_strategy="no", report_to=[],
        model_init_kwargs={"dtype": getattr(torch, s["dtype"])},
    )
    lora = LoraConfig(r=s["loraRank"], lora_alpha=s["loraAlpha"], lora_dropout=s["loraDropout"],
                      target_modules=s["targetModules"], task_type="CAUSAL_LM")
    if s.get("initAdapterDir"):
        # a later round continues from the previous round's adapter: the model keeps improving on what it learned
        base = AutoModelForCausalLM.from_pretrained(s["baseDir"], dtype=getattr(torch, s["dtype"]))
        model = PeftModel.from_pretrained(base, s["initAdapterDir"], is_trainable=True)
        trainer = GRPOTrainer(model=model, reward_funcs=reward, args=args, train_dataset=data, callbacks=[TimeLimit()])
    else:
        trainer = GRPOTrainer(model=s["baseDir"], reward_funcs=reward, args=args, train_dataset=data, callbacks=[TimeLimit()],
                              peft_config=lora)
    result = trainer.train()
    trainer.model.save_pretrained(s["adapterDir"])
    history = [h for h in trainer.state.log_history if "reward" in h]
    metrics = {
        "trainer": "grpo", "problems": len(rows), "continuedFrom": bool(s.get("initAdapterDir")), "steps": trainer.state.global_step, "answersJudged": stats["judged"],
        "answersPassed": stats["passed"], "passRateDuringTraining": round(stats["passed"] / max(1, stats["judged"]), 4),
        "rewardFirst": history[0]["reward"] if history else None, "rewardLast": history[-1]["reward"] if history else None,
        "lossFirst": history[0].get("loss") if history else None, "lossLast": history[-1].get("loss") if history else None,
        "stopped": "time-limit" if time.time() - t0 > s["maxTrainSeconds"] else "finished",
        "secondsTotal": round(time.time() - t0, 1), "trainRuntime": result.metrics.get("train_runtime"),
    }
    with open(s["metricsFile"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    if s.get("problemStatsFile"):
        with open(s["problemStatsFile"], "w", encoding="utf-8") as f:
            for pid, (n, k) in sorted(per_problem.items()):
                f.write(json.dumps({"kind": "stat", "problemId": pid, "samples": n, "passed": k, "passFraction": k / n}) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
