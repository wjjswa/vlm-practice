# Mini ForgeryVCR: a one-GPU reproduction on Artemis

A scaled-down reproduction of **ForgeryVCR** (visual-centric tool use for image forgery detection and
localisation): probe models, gain-driven tool selection, trajectories, LoRA SFT, GRPO, evaluation.

| | Paper | This repo |
|---|---|---|
| Model | Qwen3-VL-4B | Qwen2.5-VL-3B-Instruct (`MODEL_ID` in config.sh) |
| Train data | CASIA v2 (5,123 + 5,123), RL adds IMD2020 + FantasticReality | CASIA v2 subset: 1,000 real + 1,000 fake |
| Tools | ELA, FFT, Noiseprint++, Zoom-In | ELA, FFT, Zoom-In |
| Probes | ViT + aligner fully trained, LLM frozen | LoRA on ViT + merger, LLM frozen |
| SFT | LoRA r32 on ViT + aligner + LLM | same idea, LoRA r32 |
| RL | GRPO, LLM only, 776 steps | GRPO, LLM only, 150 steps, G=4 |
| Rewards | 1.0 cls + 2.0 IoU + 0.5 tool | same |

Three deliberate changes from the paper:
1. The no-tool trajectory is only added when the no-tool probe actually solved the image, so SFT never
   teaches "answer precisely without evidence" (`--paper_mode` restores the paper's behaviour).
2. The Zoom-In region comes from a probe's detection (something a model could see), not from the label.
3. The localisation reward divides matched IoU by max(#pred, #gt). The paper averages over matched pairs
   only, which never penalises extra wrong boxes, so RL could learn to spam boxes (`common.hungarian_iou`).

## Pipeline

```
CASIA v2 ──► prep_data.py ──► make_tool_maps.py        (CPU)   manifests + ELA/FFT maps
         ──► probes.py ×3 (none / ela / fft)          (GPU)   per-image scores
         ──► build_trajectories.py                    (CPU)   ISR + gain-driven selection + MTS
         ──► sft.py                                   (GPU)   LoRA SFT, then merge
         ──► grpo.py                                  (GPU)   GRPO on the LLM's LoRA
         ──► evaluate.py (base / sft / grpo) ──► compare.py
```

## Rough cost on one A100 (estimates; slower GPUs take ~1.5–2×)
| Stage | Time |
|---|---|
| prep + tool maps (CPU) | 10–20 min |
| probes (3 jobs in parallel) | ~1–1.5 h each (training ~20 min, scoring 2,000 images ~1 h) |
| SFT (2 epochs, ~5–7k trajectories) | ~1.5–3 h |
| GRPO (150 steps × 4 images × G=4) | ~2–4 h (rollout generation dominates) |
| eval (300 test images, per model) | ~15–30 min |

## Fast path: drive everything from WSL with `./fvcr`

**One-time setup**
1. Make a GitHub repo from this folder (in WSL):
   ```bash
   git clone https://github.com/wjjswa/vlm-practice.git && cd vlm-practice
   ```
   The repo is public, so Artemis can clone it without keys.
2. Add an `artemis` alias to `~/.ssh/config` in WSL. Use the same host name and username you already log in with.
   The Control* lines keep one connection open, so you type your password or passphrase once per 4 hours:
   ```
   Host artemis
       HostName <the Artemis login host you already use>
       User <your Sussex username>
       IdentityFile ~/.ssh/id_ed25519
       ControlMaster auto
       ControlPath ~/.ssh/cm-%r@%h:%p
       ControlPersist 4h
   ```
3. `./fvcr setup` clones the repo to `~/vlm-practice` on Artemis and opens a shell there. Edit `config.sh`, then run `bash setup_env.sh`.

**Everyday loop** (connect to the Sussex VPN first if you're off campus)
```bash
./fvcr deploy "fix reward"   # commit + push locally, git pull on Artemis
./fvcr smoke                 # 16-image end-to-end test as a GPU job (~20-30 min)
./fvcr status                # queue + recent jobs
./fvcr logs smoke            # tail of the newest smoke log
./fvcr run                   # full pipeline, all stages chained
./fvcr results               # base / SFT / GRPO table, copied to ./artemis_results
```

## Step by step (manual)

**1. GPU partition**: GPU jobs use `--partition=gpu` (3-day limit), the same as your carABL project.
CPU-only stages go to the default `general` partition (8 h). Check which GPU types it has:
```bash
sinfo -p gpu -o "%P %a %l %G"
```
24 GB is the minimum for this project; 40–80 GB is comfortable.

**2. Put the code on Artemis**, e.g. upload the folder via Open OnDemand → Files, or `git clone` your copy,
to `~/vlm-practice`. Then edit the `EDIT` lines in `config.sh` (Lustre path, CASIA paths).

**3. Get CASIA v2 + masks** into `$WORK/raw/`:
- Images (`Au/`, `Tp/`): the revised CASIA 2.0 dataset linked from https://github.com/namtpham/casia2groundtruth
- Masks: the same repository (`CASIA 2 Groundtruth/`, files named `<tampered_stem>_gt.png`)
Point `CASIA_AU`, `CASIA_TP`, `CASIA_GT` in `config.sh` at those folders.

**4. Build the environment** (login node, needs internet; ~15 min). This uses the same toolchain as carABL:
`CUDA/12.4.0` + `Miniconda3/4.12.0` modules and a conda env called `fvcr` (`artemis_env.sh` activates it in every job):
```bash
bash setup_env.sh                   # conda env + torch (cu124) + requirements + model download
sbatch slurm/00_check_gpu.sbatch    # confirms torch sees the GPU, prints memory
```

**5. Smoke test first (strongly recommended)**: the whole pipeline on 16 images, about 20–30 minutes:
```bash
srun -p gpu --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=01:00:00 --pty bash
bash smoke_test.sh                  # must end with: SMOKE TEST PASSED
```

**6. Full run**: one command submits everything with dependencies:
```bash
bash run_all.sh
squeue -u $USER                     # watch progress; logs are in logs/
```
Or step by step from the repo root: `sbatch slurm/01_prep.sbatch`, then `sbatch slurm/02_probes.sbatch`, etc.

**7. Results**
```bash
python compare.py base sft grpo     # before/after table
cat $RUNS/grpo/train_log.jsonl      # reward, tool calls, zoom rate, KL per GRPO step
```

## What to look at (and talk about)
- `build_trajectories.py` output: how many images ISR removed, and which tool paths were chosen for real vs fake.
- `sft.py` prints the **trained-on tokens** of one example: they must be only `<tool_call>...` + `<answer>...` + `<|im_end|>`.
- `compare.py`: base (no idea of the protocol) → SFT (format and tool use) → GRPO (selectivity and box quality).
- GRPO log: `reward` should rise; `groups_skipped` shows how often all G answers scored the same (no signal);
  `tool_calls` / `zoom_rate` show how tool use changes; `kl` should stay small.
- Ablation worth running: `TRAJ_FLAGS=--paper_mode` (always add the no-tool path) vs the default, then compare SFT
  box IoU. That tests the "evidence must support the answer" idea directly.

## Troubleshooting
- **CUDA out of memory**: lower `FVCR_MAX_PIXELS` in config.sh (e.g. `$((384*384))`), lower `--r`, or use a bigger GPU.
- **No bf16 support** (V100/T4): the code falls back to fp32, which needs ~2× memory; ask for an A100/L40/H100 with `--gres=gpu:<type>:1` if the partition has several types.
- **`OSError` loading the model on a compute node**: the model must be downloaded on the login node first
  (`setup_env.sh` does this); jobs run with `HF_HUB_OFFLINE=1`.
- **`conda: command not found` or the wrong Python in a job**: `artemis_env.sh` loads the modules and switches
  via `base` before activating `fvcr` (the same fix carABL needed). Run `source artemis_env.sh` on a login shell to test.
- **transformers errors about Qwen2.5-VL**: stay within the version range in `requirements.txt`.
- **No trajectories**: probes were too weak; check `probe_scores_*.jsonl` mean scores, train probes for 2 epochs,
  or lower `--tau`.

## Files
| File | What it does |
|---|---|
| `common.py` | prompt and tool schemas, conversation rendering, answer parsing, IoU / Hungarian IoU, reward, loss-mask logic |
| `tools.py` | ELA, FFT high-frequency map, Zoom-In crop, `run_tool()` dispatcher |
| `vlm.py` | model loading, LoRA targets (vision vs LLM), encoding, assistant mask, generation, log-probs, agent loop |
| `prep_data.py`, `make_tool_maps.py` | Stage 0 |
| `probes.py` | Stage 1 |
| `build_trajectories.py` | Stage 2 |
| `sft.py` | Stage 3 |
| `grpo.py` | Stage 4 |
| `evaluate.py`, `compare.py` | Stage 5 |
