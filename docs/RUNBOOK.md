# Runbook: running Whetstone on free GPUs (Colab and Kaggle)

Claude Code never runs GPU jobs. The maintainer runs every GPU step from this runbook and brings
back only small files (metrics JSON, logs, PNG figures). Task-specific commands (baselines,
training, evaluation) are added to the "Run" sections by the tasks that create them (T06, T08, ...).

## Free-tier limits (verified 2026-12-16)

| | Google Colab (free) | Kaggle Notebooks |
|---|---|---|
| GPU | Varies over time, not published (usually a T4, 16 GB) | T4 x2 or P100 (per Kaggle docs) |
| Max session | At most 12 h, "depending on availability and your usage patterns" | 12 h for CPU/GPU, 9 h for TPU |
| Idle timeout | Exists, duration not published | 20 min idle while editing; use "Save & Run All" for long jobs |
| GPU quota | Not published; can be cut off after heavy use | 30 h/week or more depending on demand; resets weekly |
| Persistent disk | None: the VM is deleted; save to Drive or the Hub | 20 GB auto-saved in `/kaggle/working` |

Sources: [Colab FAQ](https://research.google.com/colaboratory/faq.html),
[Kaggle Notebooks docs](https://www.kaggle.com/docs/notebooks),
[Kaggle efficient GPU usage](https://www.kaggle.com/docs/efficient-gpu-usage). Limits change:
re-check before a long run, and check your Kaggle quota in account settings.

Planning rule: a training run must fit in **under 3 h** and save a checkpoint at least every
30 min, so a disconnect loses little and a run can always resume in a new session.

## 1. Secrets (never in the notebook or the repo)

- Colab: add `HF_TOKEN` in the key icon (Secrets) panel, then
  `from google.colab import userdata; os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")`.
- Kaggle: Add-ons > Secrets > add `HF_TOKEN`, then
  `from kaggle_secrets import UserSecretsClient;`
  `os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")`.
- Use a token with write access only to your own model repos. Clear notebook outputs before
  committing them.

## 2. Clone and install

Colab: Runtime > Change runtime type > T4 GPU. Kaggle: Settings > Accelerator > GPU, and turn
Internet on (Kaggle may ask for phone verification first).

```bash
%env MPLBACKEND=Agg                   # Colab's inline backend is not in the project venv
!git clone https://github.com/GAgustinFranco/Whetstone-Fine-tuning-small-LLMs-for-text-to-SQL.git whetstone
%cd whetstone
!git checkout <branch-or-commit>      # pin the exact code you are running
!pip install -q uv
!uv sync --locked
!uv run pytest -q                    # sanity check before spending GPU time
!nvidia-smi
!uv run python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

The lockfile pins PyPI's default Linux torch wheel, built for CUDA 13 (it needs an NVIDIA driver
>= 580; `nvidia-smi` shows the driver). If the check above fails with `no CUDA`, install the
CUDA 12.6 build of the same torch version into the environment and stop `uv run` from
re-syncing it:

```bash
!uv pip install --reinstall torch==2.15.0 --index-url https://download.pytorch.org/whl/cu126   # = uv.lock version
%env UV_NO_SYNC=1
```

## 3. Run

Every stage reads a YAML config from `configs/` (validated by `whetstone.config.RunConfig`;
unknown keys fail) and seeds Python/NumPy/PyTorch from its `seed`. Write outputs under
`outputs/<run_name>/`. Stage-specific commands are added here by later tasks.

### 3.1 Baselines: zero-shot and few-shot (T06)

Base model `Qwen/Qwen2.5-Coder-0.5B-Instruct`, greedy decoding. Zero-shot is one run (seed 42 =
the config seed; greedy, so a seed changes nothing). Few-shot uses 3 demonstrations drawn from
the **training** files with seeds 1, 2, 3 (the seed only changes which demonstrations are used).
Quarry's eval sets need PostgreSQL, so the cells install one on the VM and rebuild Quarry's demo
DB and the T04 domain data exactly as locally (deterministic generators). Run each cell in
order; `%%bash` cells work on Colab and Kaggle.

Shortcut (Colab): `notebooks/colab_baselines_lora.ipynb` runs sections 2, 3.1 and 3.2 with
"Run all" without Drive access. Each stage (base model, LoRA, QLoRA) downloads
`whetstone_<stage>.zip` (its `results/` files) and, for training, `adapter_<run>.zip` (keep it
outside the repo for 3.5). After a disconnect, upload the `whetstone_*.zip` files to `/content`
and Run all again: finished stages are restored and skipped.

```bash
%%bash
# PostgreSQL on the VM (port 5432), seeded with Quarry's data; then T04 domain data (few-shot pool).
apt-get -qq update > /dev/null && apt-get -qq install -y postgresql > /dev/null
service postgresql start
su postgres -c "psql -q -c \"CREATE ROLE whetstone LOGIN PASSWORD 'whetstone'\" -c \"CREATE DATABASE ecommerce OWNER whetstone\""
DB=postgresql://whetstone:whetstone@localhost:5432/ecommerce
uv run python -m whetstone.quarry_db --db-url $DB
uv run python -m whetstone.quarry_domain --db-url $DB      # -> data/processed/quarry/
```

```bash
%%bash
# Spider (CC BY-SA 4.0): download, then the T03 training files (few-shot pool for Spider dev).
uv run python -m whetstone.download spider
uv run python -m whetstone.data_prep --config configs/base.yaml   # -> data/processed/spider/
```

```bash
%%bash
# Predictions (JSONL {"id", "sql"} + .meta.json with settings, demonstrations and raw replies).
DB=postgresql://whetstone:whetstone@localhost:5432/ecommerce
SP=data/raw/spider/spider_data
O=outputs/baselines
P="uv run python -m whetstone.predict --config configs/base.yaml"
for SET in gold adapted; do
  EVAL=data/external/quarry/text_to_sql_$SET.json
  $P --engine postgres --db-url $DB --eval-file $EVAL --out $O/quarry_${SET}_zero_shot.jsonl
  for S in 1 2 3; do
    $P --engine postgres --db-url $DB --eval-file $EVAL --shots 3 --seed $S \
      --shot-file data/processed/quarry/quarry_domain.jsonl --out $O/quarry_${SET}_few_shot_seed$S.jsonl
  done
done
$P --engine sqlite --database-dir $SP/database --eval-file $SP/dev.json --out $O/spider_dev_zero_shot.jsonl
for S in 1 2 3; do
  $P --engine sqlite --database-dir $SP/database --eval-file $SP/dev.json --shots 3 --seed $S \
    --shot-file data/processed/spider/train.jsonl --out $O/spider_dev_few_shot_seed$S.jsonl
done
```

```bash
%%bash
# Execution accuracy with bootstrap CIs (T05): one metrics JSON per eval set and prompt type.
DB=postgresql://whetstone:whetstone@localhost:5432/ecommerce
SP=data/raw/spider/spider_data
O=outputs/baselines
R=results/baselines
E="uv run python -m whetstone.evaluate"
for SET in gold adapted; do
  EVAL=data/external/quarry/text_to_sql_$SET.json
  $E --engine postgres --db-url $DB --eval-file $EVAL \
    --run 42 $O/quarry_${SET}_zero_shot.jsonl --out $R/quarry_${SET}_zero_shot.json
  $E --engine postgres --db-url $DB --eval-file $EVAL \
    --run 1 $O/quarry_${SET}_few_shot_seed1.jsonl --run 2 $O/quarry_${SET}_few_shot_seed2.jsonl \
    --run 3 $O/quarry_${SET}_few_shot_seed3.jsonl --out $R/quarry_${SET}_few_shot.json
done
$E --engine sqlite --database-dir $SP/database --eval-file $SP/dev.json \
  --run 42 $O/spider_dev_zero_shot.jsonl --out $R/spider_dev_zero_shot.json
$E --engine sqlite --database-dir $SP/database --eval-file $SP/dev.json \
  --run 1 $O/spider_dev_few_shot_seed1.jsonl --run 2 $O/spider_dev_few_shot_seed2.jsonl \
  --run 3 $O/spider_dev_few_shot_seed3.jsonl --out $R/spider_dev_few_shot.json
cp $O/*.meta.json $R/
ls -l $R
```

Bring back the whole `results/baselines/` folder (6 metrics JSON + 12 `.meta.json`) into the
repo at the same path; the predictions JSONL in `outputs/` stay out of git (the metrics JSON
already holds every predicted SQL). Generation time per run is recorded in each `.meta.json`.
If a run runs out of GPU memory, lower `--batch-size` (default 8) and re-run that run only.

### 3.2 LoRA / QLoRA training and adapter evaluation (T08)

Prerequisites: the PostgreSQL + T04 cell and the Spider + T03 cell of section 3.1 have run in
this session (they create `data/processed/quarry/quarry_domain.jsonl` and
`data/processed/spider/{train,val}.jsonl`). Configs: `configs/lora.yaml` (fp16 base weights) and
`configs/qlora.yaml` (4-bit NF4 base via bitsandbytes, gradient checkpointing). Both use fp16
(T4 has no bf16), seed 42, and train on the training files only; Spider `val.jsonl` (held-out
training databases) gives the eval-loss curve. Run LoRA first; QLoRA is the same command with
the other config.

**Colab only, before training:** keep checkpoints on Drive so a disconnect loses at most
`save_steps` steps (Kaggle keeps `/kaggle/working` with the saved version instead).

```python
from google.colab import drive; drive.mount("/content/drive")
!mkdir -p /content/drive/MyDrive/whetstone/outputs && rm -rf outputs && ln -s /content/drive/MyDrive/whetstone/outputs outputs
```

```bash
%%bash
# Train. Kaggle "T4 x2": pin one GPU so runs are comparable (the Trainer would use both).
export CUDA_VISIBLE_DEVICES=0
uv run python -m whetstone.train --config configs/lora.yaml
```

Watch the progress bar's ETA during the first minutes: if the run would not finish well inside
the session (planning rule: under 3 h), stop it, set `train.max_steps` in the config to fit,
and start again with `--no-resume` (a changed config is a different run; never mix
checkpoints of two configs). After a disconnect, re-run the **same** command with the same
commit and config: it resumes from the newest `outputs/<run_name>/checkpoints/checkpoint-<step>`
(optimizer, scheduler, fp16 scaler, RNG and data position included).

```bash
%%bash
# Evaluate the saved adapter with the T06 prompts (zero-shot format = the training format) and
# the T05 harness. RUN=lora-qwen05b or qlora-qwen05b.
RUN=lora-qwen05b
DB=postgresql://whetstone:whetstone@localhost:5432/ecommerce
SP=data/raw/spider/spider_data
O=outputs/$RUN/predictions
R=results/train/$RUN
P="uv run python -m whetstone.predict --config configs/base.yaml --model outputs/$RUN/adapter"
E="uv run python -m whetstone.evaluate"
for SET in gold adapted; do
  EVAL=data/external/quarry/text_to_sql_$SET.json
  $P --engine postgres --db-url $DB --eval-file $EVAL --out $O/quarry_$SET.jsonl
  $E --engine postgres --db-url $DB --eval-file $EVAL --run 42 $O/quarry_$SET.jsonl --out $R/quarry_$SET.json
done
$P --engine sqlite --database-dir $SP/database --eval-file $SP/dev.json --out $O/spider_dev.jsonl
$E --engine sqlite --database-dir $SP/database --eval-file $SP/dev.json --run 42 $O/spider_dev.jsonl --out $R/spider_dev.json
cp outputs/$RUN/train_metrics.json outputs/$RUN/train_log.jsonl $O/*.meta.json $R/
ls -l $R
```

Bring back the whole `results/train/<run_name>/` folder (`train_metrics.json`,
`train_log.jsonl`, 3 metrics JSON, 3 `.meta.json`) into the repo at the same path. Never bring
back `outputs/<run_name>/checkpoints/` or `adapter/` (weights go to the Hub, section 5).
`train_metrics.json` records the runtime, peak GPU memory and GPU name, so whether the run fits
a free session is read from it, not estimated. If training runs out of memory, halve
`train.batch_size` and double `train.grad_accum_steps` (same effective batch), or set
`train.gradient_checkpointing: true`, then restart with `--no-resume`.

### 3.3 Hyperparameter sweeps (T10)

`configs/sweep.yaml` varies one factor at a time around the defaults (rank 16, LR 2e-4, mixed
data, 4000 records): LoRA rank {8, 16, 32}, learning rate {1e-4, 2e-4, 4e-4}, data mix
{benchmark, domain, mixed} and dataset size {1000, 2000, 4000}. That makes 9 distinct points x seeds 1, 2, 3 =
27 runs. Every run uses the same budget (`max_steps: 250`, effective batch 16) and the rest of
`configs/lora.yaml`. Every run is scored on `spider_val`: 400 seeded items of the Spider
validation split (held-out **training** databases), which is the set that compares rank, LR and
size. The data-mix runs are also scored on `quarry_gold`, as an ablation only. No test set is
used to choose hyperparameters. Runs are ordered seed-major: after the first 9, every point has
one seed.

**Planning calculation (not a measurement)** from the committed 3.2 LoRA run on a T4
(`results/train/lora-qwen05b/`): 1256 s for 497 steps, of which 161 s are 5 evaluations, so about
2.2 s per step; 250 steps + 3 evaluations + 400 `spider_val` answers at that run's Spider dev
speed (499 s for 1034) is about 14 min per run, plus 1 min for the data-mix runs. That is about
2.2 h per seed (9 runs) and 6.5 h for all 27, without setup, model loading and SQL execution.
Runs with longer prompts (domain only) will differ. So: one seed per session, three sessions.

**Measured** (the 27 committed runs, T4): training took 10.4 to 11.2 min per run (4.8 h in total),
`spider_val` generation 2.6 to 3.6 min, `quarry_gold` generation 0.9 to 1.4 min, peak GPU memory 6.0
to 8.1 GB. The notebook delivered a new zip about every 15 min. It took four sessions, not three
(9, 7, 7 and 4 runs): Colab's free GPU quota ended two of them early. Only the unfinished run was
lost each time; the next session continued from the newest zip.

Shortcut (Colab): `notebooks/colab_sweeps.ipynb` runs section 2, the 3.1 data cells and 9 runs
(one seed) per session, without Drive access. After every run it downloads
`whetstone_sweeps_NNof27.zip` (cumulative, metrics only). For the next session, upload the newest
zip to `/content` first: finished runs are skipped and the same commit is checked out. When the
27 runs are done (or you stop earlier), unzip the newest one at the repo root. The manual steps
below do the same with Drive or Kaggle.

Prerequisites: sections 2 and 3.1's PostgreSQL + T04 and Spider + T03 cells have run in this
session (same commit). Keep the sweep's folders across sessions:

```python
# Colab only: outputs (checkpoints, adapters, predictions) and results on Drive.
from google.colab import drive; drive.mount("/content/drive")
!mkdir -p /content/drive/MyDrive/whetstone/outputs /content/drive/MyDrive/whetstone/results/sweeps
!rm -rf outputs && ln -s /content/drive/MyDrive/whetstone/outputs outputs
!mkdir -p results && rm -rf results/sweeps && ln -s /content/drive/MyDrive/whetstone/results/sweeps results/sweeps
```

On Kaggle, run with "Save & Run All". In the next session, add the previous version's output
as an input and copy back `outputs/sweeps/` and `results/sweeps/` before running.

```bash
%%bash
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # one GPU
uv run python -m whetstone.sweep --config configs/sweep.yaml --dry-run   # status of all 27 runs
uv run python -m whetstone.sweep --config configs/sweep.yaml --max-runs 1
```

After the first run, read its real cost before planning the rest: `train_runtime_seconds` in
`results/sweeps/t10/<run>/train_metrics.json`, plus `generation_seconds` in each
`<eval>.meta.json`. Then pick `--max-runs N` so that N runs fit well inside one session
(planning rule: under 3 h), and repeat the same command in each new session until `--dry-run`
shows 27 complete. Completed runs are skipped. An interrupted run resumes from its newest
checkpoint (saved every `save_steps`; checkpoints are deleted once its training ends).
Evaluation steps whose output already exists are skipped too. Never change `configs/sweep.yaml`
or `configs/lora.yaml` in the middle of a sweep: a changed config is a new sweep, so give it a
new `name` (a changed `sweep.yaml` is refused; `lora.yaml` is not checked). If quarry_gold fails because PostgreSQL is not running, re-run the 3.1 PostgreSQL
cell and the same sweep command.

Bring back the whole `results/sweeps/t10/` folder (`sweep.json`, and per run
`train_metrics.json`, `spider_val.json`, `spider_val.meta.json`, plus `quarry_gold.json` and
`quarry_gold.meta.json` for the data-mix runs) into the repo at the same path. Partial sweeps
are fine: the report summarizes the runs that exist. Never bring back `outputs/sweeps/`
(adapters and predictions).

### 3.4 Error analysis and checks (T11)

Taxonomy, overfitting diagnosis and leakage audit run on CPU from files already in the repo
plus the eval/training data; only the forgetting check loads models. Run on the GPU VM after
3.1 and 3.2 (the data cells of 3.1 must have run in this session, and `results/` must hold the
metrics files brought back or produced in this session).

Shortcut (Colab): `notebooks/colab_analysis.ipynb` runs sections 2, the 3.1 data cells and 3.4
without Drive access. Upload `adapter_lora-qwen05b.zip` and `adapter_qlora-qwen05b.zip` (from
3.2) to `/content` first; the last cell downloads `whetstone_analysis.zip`.

```bash
%%bash
A="uv run python -m whetstone.analysis"
SP=data/raw/spider/spider_data
# Failure taxonomy of every metrics file in results/baselines/ and results/train/<run>/.
$A taxonomy --eval-file quarry_gold=data/external/quarry/text_to_sql_gold.json \
  --eval-file quarry_adapted=data/external/quarry/text_to_sql_adapted.json \
  --eval-file spider_dev=$SP/dev.json
# Overfitting diagnosis of every train_metrics.json (T08 runs and T10 sweep runs).
$A overfitting
# Leakage audits: Spider training splits vs Spider dev, and Quarry-domain data vs Quarry's eval
# sets (same database by design, so it is declared expected).
$A leakage --name spider --train data/processed/spider/train.jsonl data/processed/spider/val.jsonl \
  --eval $SP/dev.json
$A leakage --name quarry --train data/processed/quarry/quarry_domain.jsonl \
  --eval data/external/quarry/text_to_sql_gold.json data/external/quarry/text_to_sql_adapted.json \
  --expected-shared-db quarry_ecommerce
# Catastrophic forgetting: base model first, then each adapter (40 short general questions,
# greedy, 64 new tokens; a few minutes on a T4). RUN as in 3.2.
export CUDA_VISIBLE_DEVICES=0
$A forgetting --model Qwen/Qwen2.5-Coder-0.5B-Instruct \
  --model outputs/lora-qwen05b/adapter --model outputs/qlora-qwen05b/adapter
ls -l results/analysis
```

Bring back `results/analysis/` (`taxonomy.json`, `overfitting.json`, `leakage_spider.json`,
`leakage_quarry.json`, `forgetting.json`) into the repo at the same path, then run
`uv run python -m whetstone.report` locally. If an adapter is missing (e.g. QLoRA not trained),
drop its `--model`. If the taxonomy skips a file, the message names the eval file to pass.
Read `forgetting.json` replies by hand before trusting a drop: matching is lenient (the answer
anywhere as a whole phrase), so a verbose but right reply counts, a wrong number never does.

### 3.5 Export, GGUF, Ollama, parity and the Hub (T12)

Publishes the T08 run `lora-qwen05b` (set `RUN` to publish another). Prerequisites: sections 2
and 3.1's Spider + T03 cell have run in this session (parity uses Spider dev on SQLite, no
PostgreSQL needed), and `outputs/$RUN/adapter/` exists (Colab: on Drive since 3.2; Kaggle: add
the 3.2 notebook version's output as an input and copy `outputs/$RUN/` back). Tools: llama.cpp
`v1.2.0` and Ollama, both MIT (docs/DATA.md); neither is a project dependency.

Shortcut (Colab): `notebooks/colab_export.ipynb` runs section 2, the 3.1 Spider cell and steps
1 to 7 without Drive access. Add the `HF_TOKEN` secret (section 1) and upload
`adapter_lora-qwen05b.zip` (from 3.2) to `/content` first; the last cell downloads
`whetstone_export.zip` (the parity files). Steps 8–9 then run on your machine.

```bash
%%bash
# 1. Merge the adapter into the base model (fp32 merge, fp16 weights saved, ~1 GB).
RUN=lora-qwen05b
uv run python -m whetstone.export merge --adapter outputs/$RUN/adapter --out outputs/$RUN/merged
```

```bash
%%bash
# 2. llama.cpp at a pinned tag: the converter in its own venv (it pins its own torch), and
# llama-quantize built for CPU only (a few minutes).
git clone -q --depth 1 --branch v1.2.0 https://github.com/ggml-org/llama.cpp ../llama.cpp
uv venv -q ../llama-venv
uv pip install -q --python ../llama-venv -r ../llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
cmake -S ../llama.cpp -B ../llama.cpp/build -DGGML_CUDA=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_APP=OFF > /dev/null
cmake --build ../llama.cpp/build --target llama-quantize -j "$(nproc)" > /dev/null
ls ../llama.cpp/build/bin/llama-quantize
```

```bash
%%bash
# 3. Convert to GGUF f16, quantize to Q8_0 and Q4_K_M, one Ollama Modelfile per file.
RUN=lora-qwen05b
G=outputs/$RUN/gguf
mkdir -p $G
# The converter's transformers 4.x reads `extra_special_tokens` as a dict; transformers 5 saves
# a list. Rename it to `additional_special_tokens` for the conversion only, then restore.
M=outputs/$RUN/merged
cp $M/tokenizer_config.json /tmp/tokenizer_config.orig.json
trap 'cp /tmp/tokenizer_config.orig.json $M/tokenizer_config.json' EXIT
python3 -c "import json,sys; p=sys.argv[1]; c=json.load(open(p)); x=c.pop('extra_special_tokens',None)
if isinstance(x,list): c.setdefault('additional_special_tokens',x)
elif x is not None: c['extra_special_tokens']=x
json.dump(c,open(p,'w'),indent=2)" $M/tokenizer_config.json
../llama-venv/bin/python ../llama.cpp/convert_hf_to_gguf.py outputs/$RUN/merged \
  --outtype f16 --outfile $G/whetstone-sql-f16.gguf
for Q in q8_0 q4_k_m; do
  ../llama.cpp/build/bin/llama-quantize $G/whetstone-sql-f16.gguf $G/whetstone-sql-$Q.gguf ${Q^^}
  uv run python -m whetstone.export modelfile --gguf whetstone-sql-$Q.gguf --out $G/Modelfile.$Q
done
ls -lh $G
```

```bash
%%bash
# 4. Install Ollama on the VM (official script).
apt-get -qq install -y zstd pciutils > /dev/null
curl -fsSL https://ollama.com/install.sh | sh > /dev/null
```

```python
# 5. Start the Ollama server in the background (a Python cell keeps it alive between cells).
import subprocess
import time

log = open("ollama.log", "w")
ollama = subprocess.Popen(["ollama", "serve"], stdout=log, stderr=subprocess.STDOUT)
time.sleep(5)
```

```bash
%%bash
# 6. Load both GGUF files into Ollama, then the parity check: merged HF model (fp16, greedy) vs
# GGUF (temperature 0) on the same 100 seeded Spider dev prompts. raw = same rendered prompt
# (conversion + quantization only); chat = through the Modelfile template (how Quarry calls it).
RUN=lora-qwen05b
G=outputs/$RUN/gguf
SP=data/raw/spider/spider_data
R=results/export/$RUN
for Q in q8_0 q4_k_m; do ollama create whetstone-sql:$Q -f $G/Modelfile.$Q; done
ollama list
X="uv run python -m whetstone.export parity --hf-model outputs/$RUN/merged --engine sqlite \
  --database-dir $SP/database --eval-file $SP/dev.json --sample 100 --seed 0"
for Q in q8_0 q4_k_m; do
  $X --ollama-model whetstone-sql:$Q --gguf $G/whetstone-sql-$Q.gguf --out $R/parity_${Q}_raw.json
done
$X --ollama-model whetstone-sql:q4_k_m --gguf $G/whetstone-sql-q4_k_m.gguf --mode chat \
  --out $R/parity_q4_k_m_chat.json
ls -l $R
```

```bash
# 7. Publish to the Hub (secrets as in section 1). The adapter first (PEFT writes a placeholder
# README.md; the real card replaces it in step 9), then the GGUF files, their Modelfiles and the
# base model's Apache-2.0 license (the GGUF files contain the base weights).
!uv run hf auth login --token $HF_TOKEN
!uv run hf upload GAgustinFranco/whetstone-sql-qwen05b outputs/lora-qwen05b/adapter . --repo-type model
!uv run hf upload GAgustinFranco/whetstone-sql-qwen05b outputs/lora-qwen05b/gguf gguf --repo-type model --include "whetstone-sql-q*.gguf"
!uv run hf upload GAgustinFranco/whetstone-sql-qwen05b ollama/Modelfile gguf/Modelfile --repo-type model
!uv run hf upload GAgustinFranco/whetstone-sql-qwen05b outputs/lora-qwen05b/gguf/Modelfile.q8_0 gguf/Modelfile.q8_0 --repo-type model
!uv run hf download Qwen/Qwen2.5-Coder-0.5B-Instruct LICENSE --local-dir outputs/qwen-license
!uv run hf upload GAgustinFranco/whetstone-sql-qwen05b outputs/qwen-license/LICENSE gguf/LICENSE-Qwen2.5-Coder-0.5B-Instruct --repo-type model
```

Bring back `results/export/lora-qwen05b/` (`parity_q8_0_raw.json`, `parity_q4_k_m_raw.json`,
`parity_q4_k_m_chat.json`) into the repo at the same path. Never bring back `merged/`, `gguf/`
or `ollama.log`. Before trusting a parity gap, read a few `items` where `same_result` is false:
greedy decoding on quantized weights can pick another token at a near tie, and the gap that
matters is `ex_diff` (whether its CI includes 0). If `chat` agrees much less than `raw` on the
same file, the Modelfile template differs from the HF chat template: fix
`whetstone.export.OLLAMA_TEMPLATE`, not the results.

**8–9. Back on your machine** (PowerShell; no model runs here): regenerate tables and
figures, write the card with `--strict` (it refuses placeholders: training metrics, main table,
at least 2 figures and parity results must exist), review `outputs/model_card/README.md`, then
upload it (log in with a write token when asked).

```powershell
uv run python -m whetstone.report
uv run python -m whetstone.model_card --repo-id GAgustinFranco/whetstone-sql-qwen05b --run lora-qwen05b --strict
uv run hf auth login
uv run hf upload GAgustinFranco/whetstone-sql-qwen05b outputs/model_card . --repo-type model --commit-message "Add model card"
```

After T15 (section 3.7), re-run the last two commands with
`--space-url https://huggingface.co/spaces/GAgustinFranco/whetstone-sql-demo` added to `model_card`.

**10. Optional: run the GGUF in Ollama locally**. This runs the model on your own CPU, which the
cloud-only rule (3.6) avoids; skip it unless you want to try the model by hand. Every measured
run of the model in Quarry happens on the GPU VM in 3.6.

```powershell
uv run hf download GAgustinFranco/whetstone-sql-qwen05b gguf/whetstone-sql-q4_k_m.gguf gguf/Modelfile --local-dir outputs/whetstone-sql
ollama create whetstone-sql -f outputs/whetstone-sql/gguf/Modelfile
ollama run whetstone-sql "Database schema: CREATE TABLE singer (name TEXT, age INT); Question: How many singers are there?"
```

**11. Optional: use it in a local Quarry** (same caveat as step 10): in Quarry's `.env` (from its `.env.example`) set
`LLM_PROVIDER=ollama`, `LLM_MODEL=whetstone-sql` and `OLLAMA_BASE_URL=http://localhost:11434`,
then start Quarry's API as its README says. Quarry sends its own prompts (its system prompt and
retrieved schema), not Whetstone's training format, so accuracy there must be measured, not
assumed: Quarry's own harness does that in T13.

### 3.6 Quarry's harness and Assay (T13)

**Cloud-only inference (T19).** Like Quarry and Assay, Whetstone runs no model on your machine.
Steps 1 to 3 (every model call) run on a Colab or Kaggle GPU VM. Steps 4 to 6 run on your
machine, but they only convert files and compute statistics: no model is loaded.

**Official numbers for the model inside Quarry come only from Quarry's harness**
(`quarry_api.evals.harness` / `ablations`); Whetstone only converts and explains them
(docs/EVALUATION.md, "Quarry harness and Assay"). Both models are served identically by Ollama
on the VM: same Whetstone Modelfile (template, greedy), same quantization type (Q4_K_M) and same
context, so only the weights differ. The base GGUF is Qwen's own (Apache-2.0, docs/DATA.md),
quantized by Qwen, not by our llama.cpp pin: a known confound.

Schema retrieval uses Quarry's deterministic hash embedder (`EMBEDDING_PROVIDER=fake`,
`fake-hash-v1`), the same one as Quarry's published cloud runs, so no embedding model runs
anywhere and Quarry's Groq and Gemini runs are valid reference rows
([results/quarry/REFERENCE.md](../results/quarry/REFERENCE.md)). The cost: only the BM25 half of
Quarry's hybrid retriever ranks tables, for every model alike.

Prerequisites: a **fresh** GPU session (no PostgreSQL from 3.1 on this VM) with section 2 done
on a checkout that has the committed T06 and T08 metrics files (3.1, 3.2); the fine-tuned GGUF
on the Hub (3.5 step 7); `HF_TOKEN` set (section 1). No Docker on Colab or Kaggle: PostgreSQL 17
and pgvector come from the official PostgreSQL apt repository instead of Quarry's compose file.

Shortcut (Colab): `notebooks/colab_quarry.ipynb` runs section 2 and steps 1 to 5 on the VM
without Drive access or `HF_TOKEN` (both GGUF files are public). Steps 4 and 5 load no model, so
running them there needs no local Quarry or Assay environment: the Whetstone exports of step 4
run first, on the clean checkout (later result files would mark them `git_dirty`), and step 5
applies the `assay_compare.py` change from docs/EVALUATION.md to a copy on the VM only. It also
records Assay's commit in `results/assay/assay_commit.txt`. The last cell downloads
`whetstone_quarry.zip` (`results/quarry/`, `results/assay/`): extract it at the repo root, then
run step 6 on your machine. A `partial_<model>.zip` is also downloaded after each model of step 3:
after a disconnect, upload it to `/content` to skip that model.

```bash
%%bash
# 1. PostgreSQL 17 + pgvector (Quarry's images: pgvector/pgvector:pg17 and postgres:17), one
# server on port 5432 with Quarry's two databases. Throwaway VM: both owners are superusers so
# Quarry's migrations (CREATE EXTENSION vector) and seed (read-only role) can run.
apt-get -qq update > /dev/null
apt-get -qq install -y postgresql-common > /dev/null
/usr/share/postgresql-common/pgdg/apt.postgresql.org.sh -y > /dev/null
apt-get -qq install -y postgresql-17 postgresql-17-pgvector > /dev/null
service postgresql start
su postgres -c "psql -q \
  -c \"CREATE ROLE quarry LOGIN SUPERUSER PASSWORD 'quarry'\" \
  -c \"CREATE DATABASE quarry_app OWNER quarry\" \
  -c \"CREATE ROLE analytics_admin LOGIN SUPERUSER PASSWORD 'analytics_admin'\" \
  -c \"CREATE DATABASE quarry_analytics OWNER analytics_admin\""
su postgres -c "psql -tAc 'SHOW server_version'"
```

Then run **3.5 steps 4 and 5** (install Ollama, start its server; the log goes to `ollama.log`).

```python
# 2a. Environment for Quarry (cells below inherit it). Environment variables override Quarry's
# .env (pydantic-settings). Quarry is cloned next to Whetstone.
import os

os.environ.update(
    {
        "W": os.getcwd(),
        "Q": os.path.abspath("../quarry"),
        "APP_DB_PORT": "5432",
        "ANALYTICS_DB_PORT": "5432",
        "LLM_PROVIDER": "ollama",
        "OLLAMA_BASE_URL": "http://localhost:11434",
        "EMBEDDING_PROVIDER": "fake",
    }
)
```

```bash
%%bash
# 2b. The two models in Ollama. Quarry's prompts (JSON schema + retrieved schema + rules) are
# longer than Whetstone's: derive both models with an 8k context so Ollama does not truncate them.
cd $W
uv run hf download GAgustinFranco/whetstone-sql-qwen05b gguf/whetstone-sql-q4_k_m.gguf gguf/Modelfile --local-dir outputs/whetstone-sql
uv run hf download Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --local-dir outputs/qwen-base
uv run python -m whetstone.export modelfile --gguf qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --out outputs/qwen-base/Modelfile
ollama create whetstone-sql -f outputs/whetstone-sql/gguf/Modelfile
ollama create qwen05b-base -f outputs/qwen-base/Modelfile
# In their own folder: Ollama reads FROM as a path next to the Modelfile first, and the folder
# outputs/whetstone-sql/ would shadow the model of the same name.
mkdir -p outputs/quarry-modelfiles
for m in whetstone-sql qwen05b-base; do
  printf 'FROM %s\nPARAMETER num_ctx 8192\n' $m > outputs/quarry-modelfiles/Modelfile.$m
  ollama create $m-quarry -f outputs/quarry-modelfiles/Modelfile.$m
done
ollama list
```

```bash
%%bash
# 2c. Quarry: clone (record the commit), install, migrate, seed the demo data, build the schema
# catalog with the hash embedder, then the harness sanity check (oracle LLM, expect 100%).
# The clone needs Quarry's repo to be public (or a GitHub token in the URL, never committed).
git clone -q https://github.com/GAgustinFranco/Quarry-Safe-text-to-SQL-analytics-agent.git $Q
mkdir -p $W/results/quarry && git -C $Q rev-parse HEAD > $W/results/quarry/quarry_commit.txt
cd $Q/apps/api
uv sync -q
uv run alembic upgrade head
uv run python -m quarry_api.analytics.seed
uv run python -m quarry_api.catalog.refresh
uv run python -m quarry_api.evals.harness --oracle --out $W/results/quarry/oracle
```

```bash
%%bash
# 3. The models x prompts grid inside Quarry: each model through Quarry's agent variants on all
# 113 items (text_to_sql_gold + text_to_sql_adapted). baseline = production agent (retrieval +
# up to 3 repairs); no_repair = one shot; no_retrieval = full schema in every prompt (T14: what
# retrieval adds); few_shot = Quarry's 3 demo examples. One repetition each (temperature 0). If
# the session ends, redo steps 1-2c in a new session and re-run this cell with --resume added.
cd $Q/apps/api
for m in whetstone-sql qwen05b-base; do
  LLM_MODEL=$m-quarry uv run python -m quarry_api.evals.ablations --variant baseline \
    --variant no_repair --variant no_retrieval --variant few_shot --out $W/results/quarry/$m
done
grep -i "truncat" $W/ollama.log | tail -5
```

The last line must print nothing: a "truncating input prompt" line means a prompt exceeded 8192
tokens; then raise `num_ctx` for both models and re-run step 3 (not `--resume`).

Save `results/quarry/` before the session ends (section 4: Kaggle keeps `/kaggle/working`; on
Colab copy it to Drive or download it as a zip) and put it in your local checkout at the same
path. Never bring back `outputs/` (GGUF files). Latency in these reports is measured on the VM's
GPU, not on a laptop CPU, and not comparable with the reference rows (provider APIs).

Steps 4 to 6 run on your machine (PowerShell). They load no model: file conversion and
statistics only. Set the paths first (the three repos side by side; adjust if not):

```powershell
$W = (Resolve-Path ".").Path
$Q = (Resolve-Path "..\..\Quarry\Quarry-Safe-text-to-SQL-analytics-agent").Path
$A = (Resolve-Path "..\..\Assay\Assay-Evaluation-and-regression-testing-for-LLM-apps").Path
```

```powershell
# 4. Assay format. Quarry runs: Quarry's own exporter. Whetstone runs (its prompts, its harness,
# same 113 item ids): whetstone.assay_export. Then the stage breakdown of each Quarry run.
cd "$Q\apps\api"
foreach ($m in "whetstone-sql", "qwen05b-base") {
  foreach ($v in "baseline", "no_repair", "no_retrieval", "few_shot") {
    uv run python -m quarry_api.evals.assay results "$W\results\quarry\$m\$v\execution_accuracy.json" --label "quarry-$v-$m" --out "$W\results\assay"
  }
}
cd $W
uv run python -m whetstone.assay_export results results/baselines/quarry_gold_zero_shot.json results/baselines/quarry_adapted_zero_shot.json --label whetstone-zero_shot-base --model Qwen/Qwen2.5-Coder-0.5B-Instruct --prompt zero_shot
uv run python -m whetstone.assay_export results results/baselines/quarry_gold_few_shot.json results/baselines/quarry_adapted_few_shot.json --label whetstone-few_shot-base --model Qwen/Qwen2.5-Coder-0.5B-Instruct --prompt few_shot
uv run python -m whetstone.assay_export results results/train/lora-qwen05b/quarry_gold.json results/train/lora-qwen05b/quarry_adapted.json --label whetstone-zero_shot-lora-qwen05b --model Qwen/Qwen2.5-Coder-0.5B-Instruct+lora-qwen05b --prompt zero_shot
foreach ($m in "whetstone-sql", "qwen05b-base") {
  foreach ($v in "baseline", "no_repair", "no_retrieval", "few_shot") {
    uv run python -m whetstone.assay_export breakdown "results/quarry/$m/$v/execution_accuracy.json" --label "$m-$v"
  }
}
```

```powershell
# 5. Paired comparisons with Assay's own statistics engine (Quarry's assay_compare.py, run in
# Assay's environment). Whetstone exports have null latency/cost (not measured): apply the 3-line
# change to assay_compare.py from docs/EVALUATION.md first, or the Whetstone pairs fail.
cd "$A\apps\api"
$C = "$Q\apps\api\evals\assay_compare.py"; $R = "$W\results\assay"
$pairs = @(
  @("quarry-baseline-qwen05b-base", "quarry-baseline-whetstone-sql"),    # fine-tuning, inside Quarry
  @("quarry-no_repair-qwen05b-base", "quarry-no_repair-whetstone-sql"),
  @("quarry-few_shot-qwen05b-base", "quarry-few_shot-whetstone-sql"),
  @("quarry-no_repair-whetstone-sql", "quarry-baseline-whetstone-sql"),  # what the repair loop adds
  @("whetstone-zero_shot-lora-qwen05b", "quarry-baseline-whetstone-sql"),# bare model vs agent
  @("whetstone-zero_shot-base", "whetstone-zero_shot-lora-qwen05b"),     # Whetstone's own harness
  @("groq-gpt-oss-120b", "quarry-baseline-whetstone-sql"),             # gap to hosted models
  @("gemini-3.5-flash-lite", "quarry-baseline-whetstone-sql")           # (results/quarry/REFERENCE.md)
)
foreach ($p in $pairs) {
  uv run python $C "$R\assay_results_$($p[0]).json" "$R\assay_results_$($p[1]).json" --out "$R\compare_$($p[0])__vs__$($p[1]).md"
}
cd $W
```

```powershell
# 6. The main comparison (T14): table, paired differences, findings, Quarry grid and
# docs/figures/comparison.png, written into docs/REPORT.md and README.md from the files above.
uv run python -m whetstone.report
```

Then write the answer in docs/REPORT.md ("Fine-tuning vs RAG vs prompting") from the generated
"Findings" only, following the rules in that section.

Bring back nothing: everything was written into this repo. Commit `results/quarry/` (harness
reports with every item's SQL and miss reason, `ablations.json`, `breakdown.json`) and
`results/assay/` (exports and `compare_*.md`); never `outputs/` (GGUF files). Before quoting a
number, read `breakdown.json`: if `understand_json` or `sql_json` dominate the misses, the model
failed Quarry's JSON protocol, not the SQL; say so instead of calling it an accuracy gap. The same
holds for `needs_clarification`: the triage step rejected the question and no SQL was written. A
difference whose CI includes 0 (`Significant: no`) is not a difference. The import of these runs
into Assay's database and UI needs the Assay change described in docs/EVALUATION.md.

### 3.7 Demo on Hugging Face Spaces (T15)

Builds and deploys from your machine without running any model (cloud-only rule, 3.6): the
live tab runs only on the Space's ZeroGPU. Prerequisites: the base zero-shot and fine-tuned metrics
files exist (`results/baselines/quarry_gold_zero_shot.json` from 3.1,
`results/train/lora-qwen05b/quarry_gold.json` from 3.2) and the adapter is on the Hub (3.5).
Without them `build` stops and lists the missing files: the demo never shows invented outputs.

**Free Spaces limits** (verified 2026-12-23 in the official docs:
[overview](https://huggingface.co/docs/hub/spaces-overview),
[hardware](https://huggingface.co/docs/hub/spaces-gpus),
[ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu),
[storage](https://huggingface.co/docs/hub/spaces-storage),
[config](https://huggingface.co/docs/hub/spaces-config-reference)):

| | Free account |
|---|---|
| Creating a Gradio Space | CPU Basic (2 vCPU, 16 GB RAM, 50 GB non-persistent disk) is free hardware, but creating a new Gradio/Docker Space on it needs a paid plan; free accounts in good standing (verified email, account > 30 days) can host **up to 2 Gradio Spaces on ZeroGPU** |
| ZeroGPU | NVIDIA RTX Pro 6000 Blackwell (48 GB slice by default), attached per call (`@spaces.GPU`, 60 s default); Gradio SDK only; Python 3.12.12 or 3.10.13; PyTorch 2.8.0 to 2.13.0 listed, so `space/requirements.txt` pins 2.13.0 |
| Visitor GPU quota (daily) | unauthenticated 2 min, free account 5 min, PRO 40 min |
| Sleep | free hardware sleeps after 48 h without use; a visit restarts it (cold start: model download + load) |
| Storage | Space disk is ephemeral (lost on restart); old persistent-storage add-on no longer available (Storage Buckets recommended, not needed here) |
| Startup timeout | `startup_duration_timeout` defaults to 30 min; every push rebuilds the Space |

So the demo runs on **ZeroGPU** (zero spend). The precomputed tab needs no GPU, so it still works
when a visitor's quota is used up or the Space is waking up. Re-check these limits before deploy.

**When:** the maintainer's HF account was created on 2026-12-18, so it passes the 30-day rule from
2027-01-18 (the email must be verified too). Steps 1-3 work before that date; steps 4-7 do not.

```powershell
# 1. Quarry's schema for the live tab (introspected like the training data).
docker compose up -d
uv run python -m whetstone.quarry_db --db-url postgresql://whetstone:whetstone@localhost:5433/ecommerce
# 2. Stage the Space: examples.json (seeded sample per outcome, real counts and CIs) + app files.
uv run python -m whetstone.demo build --db-url postgresql://whetstone:whetstone@localhost:5433/ecommerce --adapter-repo GAgustinFranco/whetstone-sql-qwen05b --out outputs/space
# 3. Try the precomputed tab locally (no model is loaded with --no-live).
uv run python -m whetstone.demo serve --examples outputs/space/examples.json --no-live
```

4. Create the Space in the browser at <https://huggingface.co/new-space>: owner `GAgustinFranco`, name
   `whetstone-sql-demo`, license `cc-by-sa-4.0`, SDK **Gradio**, hardware **ZeroGPU**, public.
   If ZeroGPU is not offered for free, the account does not qualify yet: stop, do not pick paid
   hardware.
5. Upload the staged folder and wait for the build in the Space's logs. `auth whoami` shows whether
   you are logged in; if not, run `uv run hf auth login` (the token needs write access to Spaces):

```powershell
uv run hf auth whoami
uv run hf upload GAgustinFranco/whetstone-sql-demo outputs/space . --repo-type space --commit-message "Deploy Whetstone demo"
```

6. Check <https://huggingface.co/spaces/GAgustinFranco/whetstone-sql-demo>: the precomputed tab
   matches `outputs/space/examples.json`, and one live question returns two SQL queries. Live
   generation can be switched off with the Space variable `WHETSTONE_LIVE=0` (Settings ->
   Variables); `WHETSTONE_ADAPTER` overrides the adapter repo.
7. Link it: re-run 3.5 steps 8–9 with `--space-url https://huggingface.co/spaces/GAgustinFranco/whetstone-sql-demo`
   (model card), and add the link to README.md (it says the Space is not deployed yet).

Commit nothing from `outputs/space/` (it is rebuilt from `results/` and `space/`). If results
change, re-run steps 2 and 5.

### 3.8 Preference tuning with execution feedback: DPO vs SFT (T16, optional)

`whetstone.preference` (config `configs/dpo.yaml`) runs in two GPU steps, then the usual
evaluation:

1. `pairs`: the SFT adapter from 3.2 samples 4 candidates (temperature 0.8, top-p 0.95) for each
   of 2000 seeded **training** prompts (Spider train split + T04 Quarry-domain data) and 200
   prompts of the held-out Spider training DBs (`val`). Every candidate and the gold SQL run on
   the record's own training database. A prompt yields one pair when it has a candidate with the
   gold result (chosen) and one with a wrong result or an error (rejected). Before sampling, every
   prompt is checked against Spider dev/test and Quarry's eval sets (questions and databases),
   and the run stops on any hit.
2. `train`: TRL `DPOTrainer` (sigmoid loss, beta 0.1, LR 1e-5, effective batch 16 pairs, 1 epoch)
   continues the SFT adapter; the reference policy is a frozen copy of the SFT adapter, so only
   one 0.5B model is in memory. Checkpoints every 25 steps; re-running resumes.

Prerequisites: sections 2 and 3.1's PostgreSQL + T04 and Spider + T03 cells have run in this
session (same commit), and the SFT adapter is in `outputs/lora-qwen05b/adapter` (from Drive or
the Kaggle input, or from the Hub as below).

```python
# Colab only: keep checkpoints AND sampled candidates on Drive (both resume across sessions).
from google.colab import drive; drive.mount("/content/drive")
!mkdir -p /content/drive/MyDrive/whetstone/outputs /content/drive/MyDrive/whetstone/preference
!rm -rf outputs && ln -s /content/drive/MyDrive/whetstone/outputs outputs
!mkdir -p data/processed && rm -rf data/processed/preference && ln -s /content/drive/MyDrive/whetstone/preference data/processed/preference
```

```bash
%%bash
export CUDA_VISIBLE_DEVICES=0                                   # Kaggle T4 x2: one GPU
DB=postgresql://whetstone:whetstone@localhost:5432/ecommerce
# Only if the adapter is not already there (Hub repo from section 5 / 3.5):
[ -f outputs/lora-qwen05b/adapter/adapter_config.json ] || \
  uv run hf download GAgustinFranco/whetstone-sql-qwen05b --local-dir outputs/lora-qwen05b/adapter --exclude "gguf/*"
# Measure first: one chunk of 64 prompts, then read the printed "chunk 0: 64 prompts in Ns".
uv run python -m whetstone.preference pairs --config configs/dpo.yaml --split train --db-url $DB --max-chunks 1
```

**Budget check before going on** (planning rule: every step under 3 h, saved progress at least
every 30 min). The train split has 32 chunks and val 4, so the sampling time is about 36 times
the first chunk's time. A chunk is appended to `<split>_candidates.jsonl` as soon as it ends, so
a disconnect loses at most one chunk. Sampling may span several sessions. If the projected time
does not fit your quota, lower `pairs.max_train_prompts` in `configs/dpo.yaml`, delete
`data/processed/preference/`, and start again: a changed config refuses to mix with old
candidates. If it cannot fit at all, stop here and record T16 as dropped (see below).

```bash
%%bash
export CUDA_VISIBLE_DEVICES=0
DB=postgresql://whetstone:whetstone@localhost:5432/ecommerce
# Same commands in every session until both print their pair counts (done chunks are skipped).
uv run python -m whetstone.preference pairs --config configs/dpo.yaml --split train --db-url $DB
uv run python -m whetstone.preference pairs --config configs/dpo.yaml --split val --db-url $DB
cat data/processed/preference/train_stats.json | head -40
# DPO. Watch the progress bar's ETA during the first minutes (under 3 h, as in 3.2).
uv run python -m whetstone.preference train --config configs/dpo.yaml
```

`train_stats.json` reports how many prompts gave a pair and why the others did not
(`none_correct`: every candidate wrong; `no_incorrect`: no wrong candidate; `gold_error`). If
there are very few training pairs (for example under 300), DPO has too little signal for this
budget: record T16 as dropped with that file instead of training. If `train` would not finish
within the session, set `dpo.max_steps` to fit and restart with `--no-resume`. After a
disconnect, re-run the same command: it resumes from the newest checkpoint. If it runs out of
memory, halve `dpo.batch_size` and double `dpo.grad_accum_steps`, or set
`dpo.gradient_checkpointing: true`, then `--no-resume`.

Evaluate the DPO adapter exactly like the SFT one (same prompts, same harness, seed label 42),
so the report can pair the items:

```bash
%%bash
RUN=dpo-qwen05b
DB=postgresql://whetstone:whetstone@localhost:5432/ecommerce
SP=data/raw/spider/spider_data
O=outputs/$RUN/predictions
R=results/train/$RUN
P="uv run python -m whetstone.predict --config configs/base.yaml --model outputs/$RUN/adapter"
E="uv run python -m whetstone.evaluate"
for SET in gold adapted; do
  EVAL=data/external/quarry/text_to_sql_$SET.json
  $P --engine postgres --db-url $DB --eval-file $EVAL --out $O/quarry_$SET.jsonl
  $E --engine postgres --db-url $DB --eval-file $EVAL --run 42 $O/quarry_$SET.jsonl --out $R/quarry_$SET.json
done
$P --engine sqlite --database-dir $SP/database --eval-file $SP/dev.json --out $O/spider_dev.jsonl
$E --engine sqlite --database-dir $SP/database --eval-file $SP/dev.json --run 42 $O/spider_dev.jsonl --out $R/spider_dev.json
cp outputs/$RUN/train_metrics.json outputs/$RUN/train_log.jsonl $O/*.meta.json $R/
cp data/processed/preference/train_stats.json $R/pairs_train_stats.json
cp data/processed/preference/val_stats.json $R/pairs_val_stats.json
ls -l $R
```

Bring back the whole `results/train/dpo-qwen05b/` folder (`train_metrics.json`,
`train_log.jsonl`, 3 metrics JSON, 3 `.meta.json`, 2 `pairs_*_stats.json`) into the repo at the
same path. `results/train/lora-qwen05b/` (3.2) must be there too. Then, on your machine,
`uv run python -m whetstone.report` adds the "DPO vs SFT" table: the paired EX difference per
eval set with its CI, from those files only. Never bring back `outputs/dpo-qwen05b/`
(checkpoints, adapter) or the candidate/pair JSONL files. Upload the DPO adapter to the Hub
(section 5, e.g. `GAgustinFranco/whetstone-sql-qwen05b-dpo`) only if you want to publish it.

**Dropped instead?** If the budget check or the pair counts say it does not fit, bring back only
`data/processed/preference/train_stats.json` (if it exists) and the first chunk's printed time,
and say so: the next session documents T16 as dropped in docs/REPORT.md with that reason.

## 4. Save outputs

Every result JSON is written by `whetstone.metadata.write_result`, which embeds the git SHA,
dirty flag, config hash, seed, Python/platform and library versions. Do not edit result files
by hand.

- Kaggle: anything in `/kaggle/working` (max 20 GB) is kept with the saved notebook version.
- Colab: copy to Drive before the session ends:
  ```python
  from google.colab import drive; drive.mount("/content/drive")
  !mkdir -p /content/drive/MyDrive/whetstone && cp -r outputs /content/drive/MyDrive/whetstone/
  ```
- Bring back to the repo only metrics JSON, logs and PNG figures; never weights or checkpoints.

Back on your machine (CPU, no GPU needed), regenerate the tables and figures from whatever is
in `results/` (T09): `uv run python -m whetstone.report`. It writes `docs/figures/*.png` and
`docs/figures/results.md` and refreshes the generated blocks of `README.md` and
`docs/REPORT.md`; commit those together with the `results/` files.

## 5. Push the adapter to the Hugging Face Hub

```bash
!uv run hf auth login --token $HF_TOKEN
!uv run hf upload GAgustinFranco/<repo-name> outputs/<run_name>/adapter . --repo-type model
```

(`hf` ships with `huggingface_hub`, which the training dependencies install.) Upload only the
LoRA adapter, its config and the tokenizer files, never the base model.

The full T12 publication (GGUF files, Modelfiles, base license and the model card) is section
3.5, steps 7 to 9.

## 6. Resuming after a disconnect

1. Start a new session and repeat steps 1–2 with the **same commit**.
2. Restore the last checkpoint: on Kaggle add the previous notebook version's output as an
   input; on Colab copy `outputs/<run_name>/` back from Drive.
3. Re-run the same command with the same config; training resumes from the latest checkpoint
   (`whetstone.train` resumes by default; `--no-resume` starts over). The config hash in the
   metadata must match the original run. `train_log.jsonl` may repeat the steps between the
   last checkpoint and the disconnect; `train_metrics.json`'s `log_history` (restored from the
   checkpoint) is the authoritative curve.
