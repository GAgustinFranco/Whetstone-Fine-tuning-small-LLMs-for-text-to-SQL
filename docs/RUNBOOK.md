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
!git clone https://github.com/GAgustinFranco/Whetstone-Fine-tuning-small-LLMs-for-text-to-SQL.git whetstone
%cd whetstone
!git checkout <branch-or-commit>      # pin the exact code you are running
!pip install -q uv
!uv sync --locked
!uv run pytest -q                    # sanity check before spending GPU time
!nvidia-smi
```

## 3. Run

Every stage reads a YAML config from `configs/` (validated by `whetstone.config.RunConfig`;
unknown keys fail) and seeds Python/NumPy/PyTorch from its `seed`. Write outputs under
`outputs/<run_name>/`. Stage-specific commands are added here by later tasks.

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

## 5. Push the adapter to the Hugging Face Hub

```bash
!uv run hf auth login --token $HF_TOKEN
!uv run hf upload <hf-user>/<repo-name> outputs/<run_name>/adapter . --repo-type model
```

(`hf` ships with `huggingface_hub`, which the training dependencies install.) Upload only the
LoRA adapter, its config and the tokenizer files, never the base model.

## 6. Resuming after a disconnect

1. Start a new session and repeat steps 1–2 with the **same commit**.
2. Restore the last checkpoint: on Kaggle add the previous notebook version's output as an
   input; on Colab copy `outputs/<run_name>/` back from Drive.
3. Re-run the same command with the same config; training resumes from the latest checkpoint
   (resume flags are documented by T08). The config hash in the metadata must match the
   original run.
