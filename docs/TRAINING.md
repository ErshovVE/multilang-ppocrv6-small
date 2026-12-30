# Training & Data Reproduction Guide

<p align="center">
  <strong>Language:</strong>
  <b>English</b> |
  <a href="ru/TRAINING.md">🇷🇺 Русский</a>
</p>

Step-by-step guide for preparing data, running training (locally or on Kaggle), cleaning real labels with a VLM, and
running tests on top of PaddleOCR 3.7 with `patches/paddleocr-v3.7.0.patch`.

For quick start, weights, ONNX export/speed benchmarks, and Triton deployment see [README.md](../README.md); for
experiment rationale, dataset balance, and evaluation analysis see [RU_EXPERIMENT.md](RU_EXPERIMENT.md) (RU),
[KA_EXPERIMENT.md](KA_EXPERIMENT.md) (KA), and [SR_EXPERIMENT.md](SR_EXPERIMENT.md) (SR).

## Training parameters (`configs/*_PP-OCRv6_small_rec.yml` + notebooks)

| | |
|---|---|
| Model | PP-OCRv6 small: PPLCNetV4 backbone, `train_seq_len: -1`; CTC head with LightSVTR neck (dims 120, depth 2); NRTR head (dim 384, training only) |
| Loss | CTC + NRTR (`MultiLoss`) |
| Dictionary | `dict/ru_dict.txt` (164), `dict/ka_dict.txt` (133), or `dict/sr_dict.txt` (170) + space; `max_text_length` 250 |
| Optimizer | Adam (β 0.9 / 0.999), L2 3e-5, cosine LR |
| Batch | 32 per card, 2 cards; fp16 AMP (`scale_loss` 1024, dynamic) |
| Input | height 32 / 48 / 64 (multi-scale) in training, 48 in validation; width by the line's aspect ratio, batch up to 2 400 px |
| Sampler | `MultiScaleSampler`: 80 % of batches sorted by aspect ratio, 20 % shuffled; batch width = its widest line |
| Concatenation | `RecConAug` p 0.7: another line glued after a 16–80 px background gap with a space in the label, never wider than the batch or longer than its CTC steps (~6 % of samples end up concatenated) |
| Augmentations | TIA with vertical shift ≤ 0.25 of the line height; crop 0.1, noise 0.1, color jitter 0.1, blur 0.1, HSV 0.1, reverse 0.01; scan: rotation 0.2 (up to 3° for words, 0.6° at w/h 30), low DPI 0.15, JPEG 0.15, stroke width 0.1, table rules at the edges 0.1 |
| Validation | `all_val_clean` (42 510, RU) / `all_val` (37 685, KA; 37 706, SR), native width per line, exact match, spaces kept, accuracy by length 0–15 / 16–40 / 41–60 / 61+ |

All three YAML configs (`ru`, `ka`, `sr`) already set `epoch_num: 5`, `sorted_batch_ratio: 0.8`,
`eval_batch_step: [0, 5000]`, and `num_workers: 8` (train) / `4` (eval). The Kaggle notebooks and
`scripts/run_train.py` additionally enable fp16 AMP (`scale_loss: 1024`, dynamic), `save_batch_step: 2000`,
`save_on_signal: true`, validation every `10 000` steps, and 2 loader workers per GPU (details under Training below).

## Contents

### Configs & dictionaries

| Path | What |
|---|---|
| `configs/ru_PP-OCRv6_small_rec.yml` | RU+EN model (Russian Cyrillic + English): 5 epochs, `ru_dict.txt` (164 chars + space) |
| `configs/ka_PP-OCRv6_small_rec.yml` | KA+EN model (Georgian Mkhedruli + English): 5 epochs, `ka_dict.txt` (133 chars + space) |
| `configs/sr_PP-OCRv6_small_rec.yml` | SR+EN model (Serbian Cyrillic+Latin + English): 5 epochs, `sr_dict.txt` (170 chars + space) |
| `dict/ru_dict.txt` | RU+EN dictionary: 164 characters (the space is added by the code) |
| `dict/ka_dict.txt` | KA+EN dictionary: 133 characters (Mkhedruli, Latin, digits, punctuation, `₾`, `€`) |
| `dict/sr_dict.txt` | SR+EN dictionary: 170 characters (Serbian Cyrillic, Latin, digits, punctuation, `€`, `§`) |

### Dataset generation & preparation

| Path | What |
|---|---|
| `kaggle/synth_gen_cpu.ipynb` | shared `doc-generator` synthetic shard generator on Kaggle CPU (0 GPU quota, `ru` / `ka` / `sr`) + tarpack upload |
| `tools/add_wh.py` | `path\ttext` → `path\ttext\tw\th` (needed by `MultiScaleDataSet` with `ds_width: true`) + train/val split |
| `tools/merge_labels.py` | merges the label files of several crop folders under one root, filters text-layer labels, val by whole folders |
| `tools/pack_dataset.py` | packs the crops the labels reference into a few archives (`--format tar` → `*.tarpack`), repacks zips (`--from-zip`) |

### Training — Kaggle (2× T4)

| Path | What |
|---|---|
| `kaggle/ru_train_2xT4.ipynb` | RU training on Kaggle 2× T4 in 12 h sessions with checkpoint upload and resume |
| `kaggle/ka_train_2xT4.ipynb` | KA training on Kaggle 2× T4 with auto-resume |
| `kaggle/sr_train_2xT4.ipynb` | SR training (Adam baseline) on Kaggle 2× T4 with auto-resume |
| `kaggle/sr_train_muon_2xT4.ipynb` | SR training (Muon + C++ AdamW) on Kaggle 2× T4 with auto-resume |

### Training — native Paddle / Linux GPU

| Path | What |
|---|---|
| `scripts/setup_env.sh` | training environment on a Linux GPU machine: paddlepaddle-gpu, requirements, pretrained weights |
| `scripts/run_train.py` | training without notebooks: native `tools/train.py` under `paddle.distributed.launch` with the run's settings, auto-resume |

### Export & evaluation

| Path | What |
|---|---|
| `kaggle/ru_export_eval.ipynb` | RU export (Paddle + ONNX), parity check & full-val 42 510 evaluation (auto GPU/CPU) |
| `kaggle/ka_export_eval.ipynb` | KA export (Paddle + ONNX), parity check & full-val 37 685 evaluation (auto GPU/CPU) |
| `kaggle/sr_export_eval.ipynb` | SR export (Paddle + ONNX), parity check & full-val 37 706 evaluation (auto GPU/CPU) |
| `tools/validate_models.py` | checks exported models through `TextRecognition`: accuracy and edit distance by length and by group |

### Optional tools (benchmarks, checkpoints, VLM cleaning, tests)

| Path | What |
|---|---|
| `scripts/benchmark.py` | speed of an exported model: Paddle GPU / CPU, ONNX Runtime, OpenVINO; hardware header, batches with and without width sorting |
| `kaggle/ru_benchmark.ipynb` | export from a checkpoint and `scripts/benchmark.py` on Kaggle (input `ru-ocr-val5k-tar`) |
| `benchmarks/` | CPU speed benchmark results (`kaggle-cpu-4cores/`) |
| `kaggle/multilang_ocr_infer_demo.ipynb` | quick interactive inference demo notebook (`ru` / `ka` / `sr`) |
| `tools/ckpt_uploader.py` | uploads checkpoints / result files to a Kaggle dataset while a run is going |
| `tools/ru_predict_for_vlm.ipynb` | batch predictions on real lines for VLM label cleaning (`RUN_PREDICTIONS = True`) |
| `tools/build_review.py` | predictions + labels → `preds_all.tsv.gz`, `review.tsv`, `review_spaces.tsv` (disagreements) |
| `kaggle/ru_vlm_check_stroyinf.ipynb` | VLM (PaddleOCR-VL via vLLM) reading of the disputed lines |
| `tools/vlm_review.py` | review tables + VLM readings → `review_vlm.tsv` with a verdict per line |
| `tools/clean_labels_vlm.py` | writes `*_clean` label files: keeps or replaces disputed labels by the VLM verdict, drops the rest |
| `tests/` | tests of the tools and configs, an end-to-end smoke training run (`resource_intensive`) |

## Installation

```bash
pip install paddlepaddle==3.3.1 -r requirements.txt          # or paddlepaddle-gpu for training
pip install "paddlex[ocr-core]>=3.7,<3.8"                      # export check, validate_models.py, inference
```

Pretrained PP-OCRv6 small weights go to `./pretrain/PP-OCRv6_small_rec_pretrained.pdparams`
(link in `docs/version3.x/module_usage/text_recognition.en.md`).

For training on a Linux machine with NVIDIA GPUs, one script installs paddlepaddle-gpu 3.3.1 (cu126, install retried),
the requirements and the pretrained weights, then checks Paddle on the GPUs (`PADDLE_PKG`, `PADDLE_INDEX`, `PYTHON`
override it):

```bash
bash ru_ocr/scripts/setup_env.sh
```

**What `patches/paddleocr-v3.7.0.patch` changes** (all new config keys are **off by default** so stock PaddleOCR behavior is unchanged; also documented in `docs/version3.x/module_usage/text_recognition.en.md` §4.2.1):

| Key | Effect |
|---|---|
| `Backbone.train_seq_len: -1` | PPLCNetV3/V4, PPHGNetV2, PPHGNet_small: during training T = width / 8, as at inference (default 40) |
| `MultiScaleSampler.sorted_batch_ratio`, `pad_to_longest` | a share of batches sorted by aspect ratio (little padding) mixed with shuffled ones; batch width follows its widest image |
| `Eval.sampler` | validation like inference: every line resized by its own aspect ratio, no width cap at 320 |
| `RecMetric.length_buckets: [15, 40, 60]` | accuracy and normalized edit distance by label length, in training logs and eval |
| `RecConAug.add_space`, `fit_batch_width`, `ctc_stride`, `skip_unfit`, `ext_aug` | concatenation augmentation inserts a background gap and a space into the label, never makes a sample wider than its batch or longer than its CTC steps |
| `RecAug.tia_max_vertical_ratio` | TIA distortion no longer moves points vertically by more than a share of the line height |
| `RecAug.rotate_prob`, `downscale_prob`, `jpeg_prob`, `stroke_prob`, `edge_lines_prob` | scan augmentations: rotation limited by line length, low DPI, JPEG artifacts, stroke width, table rules at the edges |
| `Global.save_on_signal` | on SIGTERM / SIGINT finish the step and save `latest` with its position in the epoch (12 h Kaggle sessions) |
| fixes | `MultiScaleDataSet.ratio_list` random subset fix; `RecResizeImg` preserved on export; vectorized `WarpMLS` / TIA (6–11× faster); RecConAug candidates filtered before reading |

## Data

`MultiScaleDataSet` with `ds_width: true` reads 4 columns: `path<TAB>text<TAB>width<TAB>height`. All three languages
use the same two companion repositories (`../doc-generator` for synthetic lines, `../ocr_markup` for real PDF lines)
and pack crop archives as `*.tarpack` via `tools/pack_dataset.py --format tar`.

### Russian (`ru`) data (`3 995 865` train / `42 510` val after VLM cleaning)

Full source breakdown, filtering, and label cleaning are in [RU_EXPERIMENT.md §5](RU_EXPERIMENT.md#5-data):

1. **Synthetic lines (`doc-generator`, 2 483 707 train lines):** 4 clean shards (`part1–4`, ~500k lines each,
   `1 985 902` total) + 1 Augraphy-degraded shard (`part5`, `497 805` lines).
2. **Real scans (`ocr_markup` / `stroyinf`):** Soviet era `v2` (≤ 1991: `580 800` train / `28 913` val) and modern
   standards (≥ 1992: `1 060 968` train / `21 652` val) extracted from PDF text layers with
   `alphabet_file: ru_dict.txt`.
3. **Assembly & cleaning:** merged with `tools/merge_labels.py` into `data/ru_root/` and
   `data/ru_labels/{all_train_w_h.txt,all_val_w_h.txt}` (`4 125 475` / `50 565` raw), then VLM-cleaned into
   `*_clean_w_h.txt` (`3 995 865` / `42 510`; see below).

```bash
# synthetic (doc-generator)
cd ../doc-generator
docker compose --profile balancer run -d balancer --config config.yaml --n-lines 500000 --append-crop-size --parallel 4 \
    --seed 1 --out out/synth_2m/part1            # part2..4: --seed 2000000 / 3000000 / 4000000

# real (ocr_markup) + pack to Kaggle tarpack
cd ../ocr_markup
python scripts/scrape/stroyinf.py --out data/stroyinf --limit 2250
python scripts/scrape/stroyinf.py --out data/stroyinf_modern --min-year 1992 --max-year 2100 --limit 1000 \
    --group ГОСТ --group "ГОСТ Р" --group СП --group СНиП --group РД
python ru_ocr/tools/pack_dataset.py --root data/ru_root --labels data/ru_labels/stroyinf_modern_train_w_h.txt \
    data/ru_labels/stroyinf_modern_val_w_h.txt --format tar --out data/kaggle_full/ru-ocr-stroyinf-modern-tar
```

- Filters (`--drop-*`, `--min-cpu/--max-cpu`) are for text layers of external OCR; do not apply them to synthetic lines.
- If a crop generator writes only 2 columns, `tools/add_wh.py` appends width/height and splits off the tail as val.

### Georgian (`ka`) data (`3 318 751` train / `37 685` val)

Full source breakdown and Unicode/PDF normalization rules are in [KA_EXPERIMENT.md §3](KA_EXPERIMENT.md#3-dataset-3-318-751-train--37-685-val):

1. **Synthetic lines (`doc-generator`, 1 472 114 train lines):** 3 balanced shards (`part1` 496 505 clean, `part2`
   485 074 clean, `part3` 490 535 100% Augraphy) generated from 157 171 clean Georgian words across 16 open fonts
   (also runnable on Kaggle CPU sessions via `kaggle/synth_gen_cpu.ipynb`).
2. **Real PDFs (1 798 documents → 1 846 637 train / 37 685 val):** crawled from 7 open Georgian sites
   (`matsne.gov.ge`, `dspace.nplg.gov.ge`, `openscience.ge`, `dspace.tsu.ge`, `gau.edu.ge`, `eprints.iliauni.edu.ge`,
   `gtu.ge`), extracted via `ocr_markup` with `merge_blocks` for fragmented born-digital lines, Mtavruli
   `U+1C90–U+1CB0` → Mkhedruli `U+10D0–U+10F0` normalization, removal of `lat_only` / `AcadNusx` / `LitNusx` lines,
   and 20% Augraphy page degradation.
3. **Assembly:** `data/ka_root/` and `data/ka_labels/{all_train_w_h.txt,all_val_w_h.txt}`, packed into `.tarpack`
   shards via `tools/pack_dataset.py --format tar`.

### Serbian (`sr`) data (`~3.68M` train / `37 706` val)

Full source breakdown, script/Unicode normalization, and homoglyph notes are in [SR_EXPERIMENT.md §3](SR_EXPERIMENT.md#3-dataset):

1. **Synthetic lines (`doc-generator`, `config.sr.yaml`):** 4 balanced shards × 500k target lines (`part1–3` clean,
   `part4` 100% Augraphy), runnable on Kaggle CPU via `kaggle/synth_gen_cpu.ipynb`.
2. **Real PDFs (1 280 documents → 1 834 070 train / 37 706 val, ~22% Augraphy):** collected from open Serbian Cyrillic
   (`dri.rs`, `tehnis.privreda.gov.rs`, `skupstina.novisad.rs`, `parlament.gov.rs`) and Latin (`ftn.uns.ac.rs`,
   `subotica.ls.gov.rs`, `valjevo.rs` & regional portals) sources, with NFC / `Ð → Đ` / digraph ligature
   normalization (`Dž`, `Lj`, `Nj`).
3. **Assembly:** `data/sr_root/` and `data/sr_labels/{all_train_w_h.txt,all_val_w_h.txt}`, packed into `.tarpack`
   shards via `tools/pack_dataset.py --format tar`.

## Training

```bash
python -m paddle.distributed.launch --gpus 0,1 tools/train.py -c ru_ocr/configs/ru_PP-OCRv6_small_rec.yml \
    -o Train.dataset.data_dir=<crops> "Train.dataset.label_file_list=[data/mydata_train_w_h.txt]" \
       Eval.dataset.data_dir=<crops> "Eval.dataset.label_file_list=[data/mydata_val_w_h.txt]"
```

`scripts/run_train.py` starts the same `tools/train.py` with the settings of the published run (fp16 AMP, batch 32 per
card, `sorted_batch_ratio` 0.8, `latest` every 2000 steps, validation every 10000, save on SIGINT/SIGTERM) and picks the
start itself:

```bash
# a new stage from the weights of the previous one (new optimizer and LR schedule), as ft3 -> ft4
python ru_ocr/scripts/run_train.py --gpus 0,1 --out output/ft4 --init output/ft3/best_accuracy \
    --data-dir data/ru_root --train-labels data/ru_labels/all_train_clean_w_h.txt \
    --val-labels data/ru_labels/all_val_clean_w_h.txt

# Georgian+English (ka) warm-started from RU (5 epochs, cosine LR 0.0005 -> 0)
python ru_ocr/scripts/run_train.py --gpus 0,1 -c ru_ocr/configs/ka_PP-OCRv6_small_rec.yml \
    --out output/ka --init output/ru/best_accuracy --epochs 5 \
    --data-dir data/ka_root --train-labels data/ka_labels/all_train_w_h.txt \
    --val-labels data/ka_labels/all_val_w_h.txt
```

- Run the same command again after a stop (Ctrl+C saves `latest` with its place in the epoch): it resumes from
  `<out>/latest`. `--resume <prefix>` resumes another checkpoint, `--no-auto-resume` ignores `latest`.
- A checkpoint that has finished all epochs is refused instead of "resuming" with no step: use another `--out` with
  `--init`, or raise `--epochs`.
- Without `--init` a run starts from `Global.pretrained_model` of the config (the official weights in `./pretrain/`).
- `--epochs`, `--lr`, `--warmup-epochs`, `--batch`, `--workers`, `--save-steps`, `--eval-steps`, `--no-amp` change
  the usual settings; anything else goes through `-o` as in `tools/train.py`. `--dry-run` prints the command;
  logs of each card are in `<out>/dist_log/`.

Notes for both ways:

- The CTC and NRTR output layers are trained from scratch: the official v6 dictionary has no Cyrillic.
  From random weights: `-o Global.pretrained_model=`; from a checkpoint's weights only: `Global.pretrained_model=<prefix>`.
- Wide batches need memory: lower `Train.sampler.first_bs` if a card runs out.
- In the log: `acc_len_0_15 … acc_len_61_inf` — accuracy by label length;
  `RecConAug: …% of … samples concatenated` — share of concatenated samples.

### On Kaggle (2× T4)

`kaggle/ru_train_2xT4.ipynb` trains in 12 h sessions. Set `KAGGLE_USER`, `REPO`, `BRANCH` and the run parameters
in its first cell, attach the crop archives (`*.tarpack`, from `pack_dataset.py --format tar`; they are unpacked
into `/tmp/ru_root` in parallel), the label files and the initial weights, add the `KAGGLE_API_TOKEN` secret and
Save & Run All. Checkpoints are uploaded to `CKPT_DATASET` every `SAVE_STEPS`; the next session resumes from the
newest one when that dataset is attached. Upload crops as `.tarpack`, not `.zip`: Kaggle unpacks a zip into single
files and a session then fetches a million crops one by one for hours.

### Smoke test

Each notebook has a commented smoke setting in its first cell for a small dataset (a few hundred crops in one
`.tarpack` with label files and review tables of the same names): training — `RUN_NAME, CKPT_DATASET, INIT_DATASET =
"smoke", None, <weights dataset>` and a short `TIME_LIMIT`; export/eval — defaults, `RUN_PREDICTIONS = True` to cover
the predictions too; VLM — `OUT_DATASET = None`. With the upload datasets set to `None` no secret is needed and nothing
is written to the real datasets. Do not attach the full label datasets together with the small one: the notebooks find
their files by name.

## Cleaning the labels of real lines

> The `KAGGLE_USER` and the dataset names in the notebooks are examples from the original run and are private;
> other users build their own datasets and set their own values. The notebooks clone the training branch
> `feat/ru-ppocrv6-small-training` of the fork, which stays until the notebooks move to a public repository.

The pipeline of [RU_EXPERIMENT.md, section 7](RU_EXPERIMENT.md#7-label-cleaning): a trained model reads every real
crop, the disagreements go to a VLM, and the verdicts decide which labels are kept, replaced or dropped.

```bash
# 1. predictions: tools/ru_predict_for_vlm.ipynb with RUN_PREDICTIONS = True writes preds_partial.tsv,
#    then (also done by the notebook):
python ru_ocr/tools/build_review.py --preds preds_partial.tsv \
    --labels data/ru_labels/stroyinf_modern_train_w_h.txt data/ru_labels/stroyinf_modern_val_w_h.txt --out preds_modern
# 2. VLM: kaggle/ru_vlm_check_stroyinf.ipynb on review.tsv + review_spaces.tsv writes vlm_part*.tsv, then:
python ru_ocr/tools/vlm_review.py --reviews preds_modern/review.tsv preds_modern/review_spaces.tsv \
    --parts vlm_part0.tsv vlm_part1.tsv --out preds_modern/review_vlm.tsv
# 3. cleaned label files next to the originals (*_clean_w_h.txt, never overwritten)
python ru_ocr/tools/clean_labels_vlm.py --preds preds_v2/preds_all.tsv.gz preds_modern/preds_all.tsv.gz \
    --vlm preds_v2/review_vlm.tsv preds_modern/review_vlm.tsv \
    --labels data/ru_labels/all_train_w_h.txt data/ru_labels/all_val_w_h.txt
```

The VLM notebook installs vLLM into its own virtual environment, so the Kaggle image (its torch) stays untouched.

## Export, inference & speed

Export commands (`tools/export_model.py`, `paddlex --paddle2onnx`), `validate_models.py`, and CPU speed benchmarks
(`ru_ocr/scripts/benchmark.py`) are in [README.md](../README.md#onnx-conversion--inference-speed). Note: on Kaggle
(Python 3.13) `ru_export_eval.ipynb` / `ka_export_eval.ipynb` create a separate CPU Python 3.12 venv (`/tmp/py312`) for
export, because `paddle2onnx==2.0.2rc3` has no Python 3.13 wheels and `export_model.py` must run on CPU `paddlepaddle`
rather than `paddlepaddle-gpu`.

## Tests

```bash
python -m pytest tests/ppocr ru_ocr/tests -q
python -m pytest -m resource_intensive ru_ocr/tests -q   # smoke training
```
