# KA OCR: Georgian + English Document Text Recognition with PP-OCRv6 small

<p align="center">
  <strong>Language:</strong>
  <b>English</b> |
  <a href="ru/KA_EXPERIMENT.md">🇷🇺 Русский</a>
</p>

This document describes the dataset collection, Unicode/PDF normalization, training, and full-dataset validation of
`ka_PP-OCRv6_small_rec` — a line recognition model for **Georgian (Mkhedruli) and English** documents built on top of
the same long-line PaddleOCR 3.7 core as [RU_EXPERIMENT.md](RU_EXPERIMENT.md).

## 1. Georgian Script & Unicode Specifics

- **Mkhedruli (`U+10D0–U+10F0`):** 33 letters (`ა–ჰ`), the standard modern Georgian script, unicameral (no upper/lower
  case distinction).
- **Mtavruli (`U+1C90–U+1CB0`):** "all-caps" variant of the same 33 letters (`Ა–Ჰ`) added in Unicode 11.0 (2018), used
  for headings and signage.
  - **PDF trap:** older Georgian fonts (e.g., *BPG Nino Mtavruli*) visually render all-caps glyphs while storing
    **Mkhedruli** code points in the PDF text layer, whereas newer PDFs store **Mtavruli** code points. To avoid
    contradictory labels for identical glyphs, the dictionary keeps **only the 33 Mkhedruli letters**, and label
    preparation normalizes `U+1C90–U+1CB0` → `U+10D0–U+10F0` without touching English letter case.
- **Legacy encodings (`AcadNusx` / `LitNusx`):** older Georgian PDFs often have a text layer encoded with Latin ASCII
  letters (`saqarTvelo`) mapped to Georgian glyphs via custom font encoding. Any `lat_only` or mixed
  `AcadNusx/LitNusx` lines are filtered out so they never poison Georgian ground-truth labels.
- **Homoglyphs with English:** none (unlike Cyrillic, Georgian letters share no code points or visual twins with Latin).

## 2. Configuration & Dictionary

- **Config:** [`ru_ocr/configs/ka_PP-OCRv6_small_rec.yml`](../ru_ocr/configs/ka_PP-OCRv6_small_rec.yml)
- **Dictionary:** [`ru_ocr/dict/ka_dict.txt`](../ru_ocr/dict/ka_dict.txt) — **133 characters** + space (135 output
  classes including CTC blank):
  - 33 Mkhedruli letters (`ა–ჰ`);
  - 52 Latin letters (`a–z`, `A–Z`);
  - 10 digits (`0–9`);
  - 38 punctuation and currency marks including `₾` (Georgian lari) and `€`.
- **Architecture:** `PPLCNetV4 small` (`Backbone.train_seq_len: -1`) + `MultiHead` (`CTCHead` with `lightsvtr` dims
  120, depth 2 + `NRTRHead` dim 384), `max_text_length: 250`, `max_w: 2400`.
- **Augmentations:** same scan/document pipeline as RU (`RecConAug` p 0.7 with space and batch-width fit, capped TIA
  vertical shift ≤ 0.25, `reverse_prob: 0.0` since Georgian/English text is strictly left-to-right).

## 3. Dataset (`3 318 751` train / `37 685` val)

### 3.1 Real PDFs (`1 798` documents, ~`89 600` pages → `1 846 637` train / `37 685` val)

Collected via `ka/bulk_download.py` from 7 open Georgian sources:

| Source | Site | Type | PDFs |
|---|---|---|---:|
| **Matsne** (Legislative Herald of Georgia) | `matsne.gov.ge` | Laws, decrees, municipal acts, technical regulations | 658 |
| **Iverieli** (National Parliamentary Library) | `dspace.nplg.gov.ge` | Dissertations & abstracts (OAI-PMH) | 361 |
| **OpenScience.ge** | `openscience.ge` | Research papers, monographs, theses (DSpace-CRIS, OAI-PMH) | 261 |
| **TSU Digital Library** | `dspace.tsu.ge` | Academic publications, theses (OAI-PMH) | 193 |
| **GAU** (Georgian American University) | `gau.edu.ge` | University regulations & publications | 137 |
| **Ilia State University** | `eprints.iliauni.edu.ge` | Theses, papers, study materials (OAI-PMH) | 120 |
| **GTU** (Georgian Technical University) | `gtu.ge` | University & technical documents | 72 |

**Born-digital PDF cleanup:**
- All `lat_only` and mixed `AcadNusx/LitNusx` lines were removed to eliminate legacy Latin-encoded Georgian poisoning.
- **20%** of real PDF pages were degraded with **Augraphy** (~`357k` train lines, ~19.3% of real lines).

### 3.2 Synthetic data (`doc-generator`, `1 472 114` train lines)

Generated with [ErshovVE/doc-generator](https://github.com/ErshovVE/doc-generator):
- **Vocabulary & fonts:** 157 171 clean Georgian words across **16 open fonts** (including BPG, FiraGO, Noto Sans/Serif
  Georgian) + English text, balanced by font, size, style, and line length (1–250 chars).
- **Currency & punctuation:** fixed generation of `₾` and `€` in `doc-generator/docgen/balance/punctuation.py`.
- **3 balanced shards:**
  - `part1`: **496 505** clean lines;
  - `part2`: **485 074** clean lines;
  - `part3`: **490 535** degraded lines (**100% Augraphy**, with `₾ = 7 895` and `€ = 14 590`).

### 3.3 Assembly & split

| Source | Train lines | Val lines | Augraphy share | Kaggle dataset |
|---|---:|---:|---:|---|
| Real PDFs (batch 1 + batch 2) | `1 846 637` | `37 685` | ~19.3% | `ka-ocr-real-batch1-tar`, `ka-ocr-real-b2-clean-tar`, `ka-ocr-real-b2-deg-tar` |
| Synth `part1` (clean) | `496 505` | — | 0% | `ka-ocr-synth-part1-tar` |
| Synth `part2` (clean) | `485 074` | — | 0% | `ka-ocr-synth-part2-tar` |
| Synth `part3` (Augraphy) | `490 535` | — | 100% | *(not preserved on Kaggle)* |
| **Total (`all_train_w_h.txt` / `all_val_w_h.txt`)** | **`3 318 751`** | **`37 685`** | **~25.5%** | `ka-ocr-labels` |

Total training mix: **55.6% real / 44.4% synthetic**.

## 4. Training

- **Initialization:** backbone (`PPLCNetV4 small`) and neck (`lightsvtr`) warm-started from **RU `ft5`**
  (`best_accuracy.pdparams`); CTC and NRTR classification heads initialized from scratch for `ka_dict.txt`.
- **Schedule:** **5 epochs** (`~360k` steps), `Adam` (`β 0.9 / 0.999`, L2 `3e-5`), `Cosine` LR `0.0005 → 0`,
  `warmup_epoch: 1`, `fp16` AMP (`scale_loss: 1024`, dynamic), `batch_size_per_card: 32` on 2× NVIDIA T4,
  `sorted_batch_ratio: 0.8`.
- **Notebook:** [`ru_ocr/kaggle/ka_train_2xT4.ipynb`](../ru_ocr/kaggle/ka_train_2xT4.ipynb) with auto-resume via
  checkpoints.

![KA PP-OCRv6 small training history (epochs 1–5)](images/ka_training_history.png)

## 5. Validation Results (`best_accuracy`, 5/5 epochs)

Evaluated on the exported inference model (`PaddleX create_model`, `paddle gpu:0`, `batch_size=32`, sorted by `w/h`)
via [`ru_ocr/kaggle/ka_export_eval.ipynb`](../ru_ocr/kaggle/ka_export_eval.ipynb). Validation uses the PDF text-layer
labels directly (no VLM cleaning).

| Split | Lines | Exact Acc | Exact (`rstrip`) | NED (≈ 1 − CER) | Errors | Speed (T4) |
|---|---:|---:|---:|---:|---:|---:|
| **`all_val_w_h.txt` (full)** | **`37 685`** | **`94.79%`** | **`95.04%`** | **`0.99061`** | `1 962` | `184.3 lines/s` (`204.5 s`) |

### Breakdown by label length on full `all_val` (37 685 lines)

| Label length | Lines | Exact Acc | NED |
|---|---:|---:|---:|
| `0–15` chars | `8 188` | `97.25%` | `0.98863` |
| `16–40` chars | `3 852` | `95.33%` | `0.99277` |
| `41–60` chars | `9 646` | `94.79%` | `0.99739` |
| `61+` chars | `15 999` | `93.41%` | `0.98702` |

### External baseline comparison (KA, full `all_val_w_h.txt` 37 685 lines)

Tesseract 5.3.4 (`-l kat+eng --psm 6 --oem 1 + pad=10px`, 4 CPU cores on Kaggle, `4 127.5 s`, `9.1 l/s`):

| Model | Engine | `n` | Exact Acc | `norm WS` | NED | 0–15 | 16–40 | 41–60 | 61+ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ka_PP-OCRv6_small_rec`** | paddle gpu:0 | 37 685 | **`94.79%`** *(rstrip `95.04%`)* | — | **`0.99061`** | **`97.25%`** | **`95.33%`** | **`94.79%`** | **`93.41%`** |
| Tesseract 5.3.4 (`kat+eng`) | tesseract cpu | 37 685 | `77.71%` | `77.71%` | `0.97388` | `89.99%` | `76.14%` | `73.61%` | `74.27%` |

`ka_PP-OCRv6_small_rec` outperforms Tesseract 5 by **+17.1 pp** overall (**+19.1 pp** on long lines `61+`).

### Export & backend parity

- **Released weights:** `weights/ka/inference/` (`inference.pdiparams`, `12.08 MB`) and `weights/ka/onnx/`
  (`inference.onnx`, `12.17 MB`, converted via `paddlex --paddle2onnx` on Python 3.12).
- **Parity check:** `paddle gpu:0` == `onnxruntime cpu` == `openvino cpu` — 10/10 exact match.
- **Inference tip:** call `.rstrip()` on predictions (+0.22–0.25 p.p. exact match due to rare trailing spaces from batch
  padding).
