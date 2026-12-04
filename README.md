# Detecting AI-Generated Video: Classical vs Modern

SMAI course project. We detect AI-generated video, including **partially** generated video, and localise the
generated segments in time. The same core idea is implemented twice:

| Folder | What it is |
|---|---|
| `d3/` | Reproduction of **D3** (training-free, second-order temporal volatility of X-CLIP features) on GenVideo. It showed that GenVideo reals and fakes differ in fps, duration and resolution: metadata alone reaches AUROC ≈ 1.0. Every later experiment is designed around these shortcuts. |
| `classical/` | Purely classical pipeline: about 55 handcrafted features over 2 s windows (second-order descriptor dynamics, optical flow, spatial spectrum, noise residuals), classified with RF / RBF-SVM. No neural networks are used in the feature path. |
| `modern/` | Frozen image encoder (DINOv2-small or CLIP ViT-B/16) per frame, with a temporal head (TCN / transformer / linear probe) trained on top. It reuses the classical manifests, splits, splice recipes and metrics, so the two pipelines are compared on identical clips. |

**Data.** [GenVideo](https://github.com/chenhaoxing/DeMamba) (10 generators, fully generated) and
[FakePartsBench](https://huggingface.co/datasets/hi-paris/FakeParts) (edits such as face swap, inpainting and
interpolation, plus Cosmos real→generated extrapolations). Frames are sampled by timestamp at a common rate (5 fps for
FakeParts, 3 fps for GenVideo) so that fps cannot act as a shortcut.

**Evaluation.** The headline split is leave-one-generator/method-out (10 folds on GenVideo, 22 on FakeParts),
with thresholds set on validation reals. Localisation is measured on spliced clips (S1 paired, S2 unpaired,
S3 real–real control, S4 fake–fake) and on the natural Cosmos partial fakes.

## Headline results (clip-level AUROC, mean over held-out folds)

| Model | GenVideo | FakeParts |
|---|---|---|
| Classical SVM, 55 features | 0.943 | 0.870 |
| Classical RF, 55 features | 0.916 | — |
| Modern TCN, DINOv2-small | 0.955 | 0.845 |
| Modern TCN, CLIP ViT-B/16 | 0.978 | **0.914** |
| Modern transformer + classical SVM (late fusion) | **0.984** | 0.905 |

Source: `modern/results/tables/summary.csv`, which also has 95 % CIs and recall/precision at 1 % and 5 % FPR.
The localisation comparison is in `modern/results/tables/localisation_comparison.csv`.

## Replicating

Requirements: Python ≥ 3.11 and ffmpeg. The classical pipeline runs on CPU. Embedding extraction for the modern
pipeline was run on Kaggle/Colab GPUs. Raw videos are streamed, processed and deleted, so they never all sit on disk.
Hugging Face and Kaggle tokens are read from environment variables only.

```bash
python3 -m venv .venv            # scripts expect .venv at the repo root
.venv/bin/pip install -r classical/requirements.txt -r modern/requirements.txt
.venv/bin/pip install -e classical -e modern
.venv/bin/pip install -r d3/requirements.txt && .venv/bin/pip install -e d3   # only for D3
```

Run each pipeline's unit tests with `cd <pipeline> && ../.venv/bin/python -m pytest -q`.

### 1. D3 reproduction (`cd d3`)

```bash
python scripts/build_manifest.py
python scripts/make_subset.py --reals 500 --per-gen 100 --out data/dryrun_ids.txt
python scripts/run_shard.py --shard 0 --num-shards 1 --ids-file data/dryrun_ids.txt --out results/dryrun/features
python scripts/evaluate.py --features results/dryrun/features/xclip-b16 --out results/dryrun
```

### 2. Classical pipeline (`cd classical`; all settings in `configs/classical.yaml`)

```bash
python scripts/run_audit.py                       # T1: ffprobe audit, decides the sampling rate f*
python scripts/build_manifest.py                  # T2: unified manifest + splits
python scripts/run_shard.py --shard i --num-shards N   # T5: fetch → frames → primitives → delete (resumable)
python scripts/build_table.py --prims data/primitives/main --out data/features/windows_main.parquet
python scripts/build_splices.py --recipes && python scripts/build_splices.py --materialise   # T6
python scripts/run_controls.py                    # T7: metadata / dup-frame / dataset-identity shortcut controls
python scripts/run_experiments.py --dataset fakeparts --splits standard heldout --methods gnb maha rf svm  # T8
python scripts/run_experiments.py --dataset genvideo  --splits standard heldout --methods gnb maha rf svm
python scripts/run_t9.py ablation && python scripts/run_t9.py importance   # T9: feature analysis
python scripts/run_t10.py                         # T10: clip-level eval at fixed FPR, saves final models
python scripts/run_t11.py                         # T11: localisation (threshold vs PELT)
python scripts/make_report.py                     # T14: report generated from saved CSVs
```

### 3. Modern pipeline (run from the repo root; settings in `modern/configs/modern.yaml`)

```bash
# Embeddings (GPU recommended; Kaggle/Colab job templates are in modern/kaggle/)
python modern/scripts/run_embed.py --ids-file IDS --out modern/data/embeddings/t4/<job> \
    --encoders facebook/dinov2-small openai/clip-vit-base-patch16
bash modern/scripts/link_all.sh                   # merge complete shards into embeddings/t4/all

# Training: each stage trains all held-out folds in two parallel lanes and is resumable
bash modern/scripts/overnight.sh std              # TCN, transformer, probe on DINOv2
bash modern/scripts/overnight.sh cf               # early fusion with classical features
bash modern/scripts/overnight.sh qeq              # compression-equalised variant
bash modern/scripts/overnight.sh clip             # CLIP encoder
bash modern/scripts/overnight.sh loc              # standard-split models + localisation

python modern/scripts/late_fusion.py --run-root modern/results/runs/<dataset>/facebook__dinov2-small/std/tcn \
    --dataset <dataset> --classical svm43
python modern/scripts/localise.py classical       # classical SVM on the same localisation protocol
python modern/scripts/make_tables.py              # summary / per-fold / paired-vs-classical tables
python modern/scripts/localisation_compare.py
```

Everything is seeded and resumable, and every output records the hash of its config. `data/`, embeddings and
model weights are gitignored, so rerun the steps above to regenerate them.
