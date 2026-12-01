"""Policy-gradient training on CPU from the model's own judged attempts (the GRPO idea, with sampling done beforehand).

For every practice problem the current model attempted several times, each attempt gets an advantage: how much better
it did than the model's own average on that problem (passing attempts on a problem it usually fails count a lot,
failing attempts on a problem it usually solves count strongly negative). The model is pushed up on the log-likelihood
of attempts with positive advantage and down on those with negative advantage. Continues from an existing LoRA
adapter (the previous round's model). Plain CPU, time-limited, checkpoint-free (one Kaggle CPU job per round).

    python tools/finetune/awr.py --settings <dir>/settings.json

Settings (written by `node src/rsi/cli.js prepare` when rsi.trainer is "awr"): baseDir, initAdapterDir, samplesFile
({problemId, messages, completion, advantage} per line), adapterDir, metricsFile, and the training values.
The samples are model-written code used as text only; nothing from them is executed here.
"""
import argparse
import json
import os
import random
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", required=True)
    s = json.load(open(ap.parse_args().settings, encoding="utf-8"))
    t0 = time.time()
    random.seed(s["seed"])
    torch.manual_seed(s["seed"])
    torch.set_num_threads(s.get("threads") or os.cpu_count())
    tok = AutoTokenizer.from_pretrained(s["baseDir"])
    base = AutoModelForCausalLM.from_pretrained(s["baseDir"], dtype=getattr(torch, s["dtype"]))
    if s.get("gradientCheckpointing"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, s["initAdapterDir"], is_trainable=True)
    rows = [json.loads(line) for line in open(s["samplesFile"], encoding="utf-8") if line.strip()]
    random.shuffle(rows)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=s["learningRate"], weight_decay=0.0)
    model.train()
    seen, steps, skipped, run_loss, losses = 0, 0, 0, 0.0, []
    stopped = "finished"
    for r in rows:
        if time.time() - t0 > s["maxTrainSeconds"]:
            stopped = "time-limit"
            break
        prompt = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        c_ids = tok(r["completion"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(c_ids) > s["maxSeqTokens"]:
            skipped += 1
            continue
        ids = torch.tensor([p_ids + c_ids])
        logits = model(input_ids=ids).logits[0, len(p_ids) - 1:-1].float()
        logp = torch.log_softmax(logits, dim=-1).gather(1, torch.tensor(c_ids).unsqueeze(1)).squeeze(1)
        # advantage-weighted mean token log-likelihood (negated: gradient ascent on good attempts, descent on bad)
        loss = -float(r["advantage"]) * logp.mean() / s["gradAccumSteps"]
        loss.backward()
        run_loss += loss.item()
        seen += 1
        if seen % s["gradAccumSteps"] == 0:
            torch.nn.utils.clip_grad_norm_(params, s["maxGradNorm"])
            opt.step()
            opt.zero_grad()
            steps += 1
            losses.append(round(run_loss, 5))
            run_loss = 0.0
            if steps % s["logEverySteps"] == 0:
                print(f"step {steps} samples {seen} loss {losses[-1]} {(time.time() - t0) / seen:.1f}s/sample", flush=True)
    model.save_pretrained(s["adapterDir"])
    metrics = {"trainer": "awr", "samples": len(rows), "samplesSeen": seen, "skippedTooLong": skipped, "steps": steps,
               "lossFirst": losses[0] if losses else None, "lossLast": losses[-1] if losses else None,
               "stopped": stopped, "secondsTotal": round(time.time() - t0, 1)}
    with open(s["metricsFile"], "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
