"""Preference training (DPO) on the model's own judged attempts: for each practice problem, a passing answer it wrote
is "chosen" and a failing one it wrote is "rejected"; the model is pushed to prefer the passing one. Like GRPO it learns
from failures, but the expensive part (sampling and judging) is done beforehand by the search step, so training runs
on plain CPUs (GitHub runners). LoRA on the base model; the reference model is the same weights with the adapter off.

    python tools/finetune/dpo.py --settings <dir>/settings.json

Settings (written by `node src/rsi/cli.js prepare` when rsi.trainer is "dpo"): baseDir, pairsFile ({problemId,
messages, chosen, rejected} per line), adapterDir, metricsFile, outputDir, plus LoRA / optimiser / time-limit values.
The pairs are model-written code used as text only; nothing from them is executed here.
"""
import argparse
import json
import os
import time

import torch
import datasets
from datasets import Dataset
from datasets import fingerprint as _fp
from datasets.utils import _dill

# `datasets` fingerprints datasets by pickling them with dill, which breaks on Python 3.14 (Pickler signature change).
# Fingerprints only name cache entries; caching is off here, so a plain repr-based hash is enough.
datasets.disable_caching()
_plain = lambda obj: repr(obj).encode("utf-8", "replace")  # noqa: E731
_dill.dumps = _plain
_fp.dumps = _plain
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import DPOConfig, DPOTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", required=True)
    s = json.load(open(ap.parse_args().settings, encoding="utf-8"))
    t0 = time.time()
    torch.manual_seed(s["seed"])
    torch.set_num_threads(s.get("threads") or os.cpu_count())
    tok = AutoTokenizer.from_pretrained(s["baseDir"])
    rows = [json.loads(line) for line in open(s["pairsFile"], encoding="utf-8") if line.strip()]
    data = Dataset.from_list([{
        "prompt": tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True),
        "chosen": r["chosen"] + tok.eos_token, "rejected": r["rejected"] + tok.eos_token,
    } for r in rows])

    class TimeLimit(TrainerCallback):
        # checked after every micro-batch too: one optimiser step is gradAccumSteps pairs, which on a CPU runner can
        # take long enough to overrun the job limit between step ends
        def _check(self, state, control):
            if time.time() - t0 > s["maxTrainSeconds"]:
                control.should_training_stop = True
                control.should_epoch_stop = True
            return control

        def on_step_end(self, args, state, control, **kw):
            print(f"step {state.global_step}/{state.max_steps} at {time.time() - t0:.0f}s", flush=True)
            return self._check(state, control)

        def on_substep_end(self, args, state, control, **kw):
            return self._check(state, control)

    model = AutoModelForCausalLM.from_pretrained(s["baseDir"], dtype=getattr(torch, s["dtype"]))
    args = DPOConfig(
        output_dir=s["outputDir"], seed=s["seed"], learning_rate=s["learningRate"], beta=s["dpoBeta"],
        per_device_train_batch_size=1, gradient_accumulation_steps=s["gradAccumSteps"], num_train_epochs=s["epochs"],
        max_length=s["maxSeqTokens"], gradient_checkpointing=s["gradientCheckpointing"], logging_steps=s["logEverySteps"],
        save_strategy="no", report_to=[], use_cpu=not torch.cuda.is_available(),
    )
    trainer = DPOTrainer(
        model=model, args=args, train_dataset=data, processing_class=tok, callbacks=[TimeLimit()],
        peft_config=LoraConfig(r=s["loraRank"], lora_alpha=s["loraAlpha"], lora_dropout=s["loraDropout"],
                               target_modules=s["targetModules"], task_type="CAUSAL_LM"),
    )
    result = trainer.train()
    trainer.model.save_pretrained(s["adapterDir"])
    hist = [h for h in trainer.state.log_history if "loss" in h]
    metrics = {
        "trainer": "dpo", "pairs": len(rows), "steps": trainer.state.global_step, "pairsSeen": trainer.state.global_step * s["gradAccumSteps"],
        "lossFirst": hist[0]["loss"] if hist else None, "lossLast": hist[-1]["loss"] if hist else None,
        "rewardAccuracyLast": hist[-1].get("rewards/accuracies") if hist else None,
        "stopped": "time-limit" if time.time() - t0 > s["maxTrainSeconds"] else "finished",
        "secondsTotal": round(time.time() - t0, 1), "trainRuntime": result.metrics.get("train_runtime"),
    }
    with open(s["metricsFile"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
