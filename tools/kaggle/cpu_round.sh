#!/usr/bin/env bash
# One step of a CPU-only self-improvement round in a Kaggle CPU job (no GPU quota used). The driver
# (tools/kaggle/cpu_driver.py) runs, per round: 5 "search" jobs in parallel, then 1 "train" job, then the "exam" jobs.
#   env: SIC_PROFILE, PHASE (search|train|exam), ROUND, SHARD (search/exam), MODEL_ROUND (exam: which model sits it),
#        MODEL_SRC (Kaggle input dir holding the model this step uses: out/model.gguf and out/adapter; "ollama" = the
#        profile's base model as published, untrained)
# Writes /kaggle/working/out: search/*.jsonl | train/{manifest,train-metrics}.json + model.gguf + adapter | exam/*.jsonl.
# Model-written code only runs in src/judge's sandbox.
set -euo pipefail
OUT=/kaggle/working/out
T=/tmp/sic
mkdir -p "$OUT/search" "$OUT/exam" "$OUT/train" "$OUT/logs" "$T"
trap 'rc=$?; [ $rc -ne 0 ] && for f in "$OUT"/logs/*.log; do echo "--- $f"; tail -n 25 "$f"; done; exit $rc' EXIT
cd "$(dirname "$0")/../.."
cfgv() { python3 -c "import json,sys; c=json.load(open('config/default.json')); print(c['kaggle'][sys.argv[1]])" "$1"; }
stamp() { echo "== $(date -u +%H:%M:%S) $*"; }
load() { while IFS= read -r line; do printf -v "$1${line%%=*}" '%s' "${line#*=}"; done; }

stamp "node ($PHASE, round $ROUND)"
curl -fsSL "$(cfgv nodeUrl)" -o "$T/node.tar.xz"
mkdir -p "$T/node" && tar -xJf "$T/node.tar.xz" -C "$T/node" --strip-components=1
export PATH="$T/node/bin:$PATH"
npm ci --ignore-scripts --no-audit --no-fund > /dev/null
read -ra PY_PKGS <<< "$(python3 -c "import json; print(' '.join(json.load(open('config/default.json'))['kaggle']['pythonPackages']))")"
pip install -q "${PY_PKGS[@]}"
node src/rsi/cli.js prefetch
load C_ < <(node src/ci/config-out.js)
find_one() { find "$1" -name "$2" 2>/dev/null | head -1; }

if [ "$PHASE" = "search" ] || [ "$PHASE" = "exam" ]; then
  stamp "ollama (CPU)"
  mkdir -p "$T/ollama"
  curl -fsSL "$C_ollama_url" -o "$T/ollama.tar.zst"
  python3 -c "import zstandard,sys; zstandard.ZstdDecompressor().copy_stream(open(sys.argv[1],'rb'), open(sys.argv[2],'wb'))" "$T/ollama.tar.zst" "$T/ollama.tar"
  tar -xf "$T/ollama.tar" -C "$T/ollama"
  OLLAMA="$T/ollama/bin/ollama"
  OLLAMA_NUM_PARALLEL="$(cfgv cpuParallel)" OLLAMA_CONTEXT_LENGTH="$C_ollama_context_length" nohup "$OLLAMA" serve > "$OUT/logs/ollama.log" 2>&1 &
  for _ in $(seq 90); do curl -fs 127.0.0.1:11434/api/version > /dev/null && break; sleep 2; done
  "$OLLAMA" pull "$C_model" > "$OUT/logs/pull.log" 2>&1
  if [ "$MODEL_SRC" = "ollama" ]; then
    NAME="$C_model"  # the untrained base model as published (e.g. to examine another model size)
  else
    gguf="$(find_one "$MODEL_SRC" "$C_ft_model_gguf")"
    [ -n "$gguf" ] || { echo "no $C_ft_model_gguf under $MODEL_SRC"; exit 1; }
    NAME="sic-cpu-m"
    { echo "FROM $gguf"; "$OLLAMA" show --modelfile "$C_model" | grep -v '^FROM '; } > "$T/Modelfile"
    "$OLLAMA" create "$NAME" -f "$T/Modelfile" > /dev/null
  fi
  # this job's share of the round: config shards split evenly over kaggle.cpuJobs jobs, one client each
  PER="$(SIC_PHASE="$PHASE" node -e 'import("./src/config.js").then(({loadConfig})=>{const c=loadConfig();const n=process.env.SIC_PHASE==="search"?c.rsi.search.shards:c.rsi.eval.shards;console.log(n/c.kaggle.cpuJobs)})')"
  pids=()
  for k in $(seq 0 $(( PER - 1 ))); do
    sub=$(( SHARD * PER + k ))
    if [ "$PHASE" = "search" ]; then
      node src/rsi/cli.js search "--round=$ROUND" "--shard=$sub" "--model=$NAME" "--out=$OUT/search/search-$sub.jsonl" > "$OUT/logs/search-$sub.log" 2>&1 &
    else
      node src/rsi/cli.js exam "--model-round=$MODEL_ROUND" "--shard=$sub" "--model=$NAME" "--out=$OUT/exam/exam-$MODEL_ROUND-$sub.jsonl" > "$OUT/logs/exam-$sub.log" 2>&1 &
    fi
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  tail -q -n 1 "$OUT"/logs/search-*.log "$OUT"/logs/exam-*.log 2>/dev/null || true
  stamp "done"
  exit 0
fi

# PHASE=train: collect this round's search outputs, train from the previous adapter, export the new model
stamp "base model files"
DEST="$T/hf/$C_ft_base_revision" BASE_REVISION="$C_ft_base_revision" FILES="$C_ft_base_files" MIRRORS="$C_ft_base_mirrors" \
  RETRIES="$C_ft_download_retries" MAX_SECONDS="$C_ft_download_max_seconds" bash tools/finetune/fetch-base.sh
mkdir -p "$T/search"
# this round's search outputs, wherever Kaggle mounts them (the layout under /kaggle/input varies); each file is unique
n=0
while IFS= read -r f; do n=$((n + 1)); cp "$f" "$T/search/$n-$(basename "$f")"; done < <(find /kaggle/input -path '*/search/search-*.jsonl')
echo "search files: $n"
[ "$n" -gt 0 ] || { echo "no search outputs found under /kaggle/input"; find /kaggle/input -maxdepth 4 | head -50; exit 1; }
prev_adapter="$(dirname "$(find_one "$MODEL_SRC" adapter_config.json)")"
[ -f "$prev_adapter/adapter_config.json" ] || { echo "no adapter under $MODEL_SRC"; exit 1; }
stamp "samples + policy-gradient training (CPU)"
node src/rsi/cli.js prepare "--round=$ROUND" "--search-dir=$T/search" "--out=$T/ft" "--base-dir=$T/hf/$C_ft_base_revision" "--init-adapter=$prev_adapter"
python3 -c "import json,sys; m=json.load(open(sys.argv[1])); sys.exit(0 if m['examples'] > 0 else 'no training samples: refusing to export an untrained model')" "$T/ft/$C_ft_manifest_file"
python3 tools/finetune/awr.py --settings "$T/ft/$C_ft_settings_file" 2>&1 | grep -v -i 'warn'
cp "$T/ft/$C_ft_manifest_file" "$T/ft/$C_ft_metrics_file" "$OUT/train/"
cp -R "$T/ft/$C_ft_adapter_dir" "$OUT/adapter"
stamp "merge"
python3 tools/finetune/merge.py --settings "$T/ft/$C_ft_settings_file" 2>&1 | grep -v -i 'warn'
stamp "converter + quantizer (pinned commit)"
L="$T/llama"
git init -q "$L/src" && git -C "$L/src" remote add origin "$C_ft_llama_repo"
git -C "$L/src" fetch -q --depth=1 origin "$C_ft_llama_commit" && git -C "$L/src" checkout -q FETCH_HEAD
command -v cmake > /dev/null || pip install -q cmake
cmake -S "$L/src" -B "$L/build" -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF > /dev/null
cmake --build "$L/build" --target "$C_ft_quantize_tool" -j "$(nproc)" > /dev/null
PYTHONPATH="$L/src/gguf-py" python3 "$L/src/convert_hf_to_gguf.py" --outtype "$C_ft_out_type" --outfile "$T/full.gguf" "$T/ft/$C_ft_merged_dir"
"$L/build/bin/$C_ft_quantize_tool" "$T/full.gguf" "$OUT/$C_ft_model_gguf" "$C_ft_quantize"
stamp "done"
