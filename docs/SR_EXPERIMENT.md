# SR OCR: Serbian + English Document Text Recognition with PP-OCRv6 small

<p align="center">
  <strong>Language:</strong>
  <b>English</b> |
  <a href="ru/SR_EXPERIMENT.md">🇷🇺 Русский</a>
</p>

This document describes the script normalization, dataset collection, and training (`sr`: Cyrillic + Latin + EN)
for **Serbian + English** document text recognition built on the same long-line PaddleOCR 3.7 core as
[RU_EXPERIMENT.md](RU_EXPERIMENT.md) and [KA_EXPERIMENT.md](KA_EXPERIMENT.md).

## 1. Serbian Script & Unicode Specifics

Serbian uses **two scripts** simultaneously (government portals are predominantly Cyrillic; academic and municipal
documents use both Cyrillic and Latin):

- **Serbian Cyrillic (30 letters):** 24 letters shared with Russian (`U+0410–U+044F`, excluding `Ё, Й, Щ, Ъ, Ы, Ь, Э,
  Ю, Я`) + 6 Serbian-specific letters: `Ђ/ђ`, `Ј/ј`, `Љ/љ`, `Њ/њ`, `Ћ/ћ`, `Џ/џ`.
- **Serbian Latin (27 letters):** 22 ASCII letters + 5 diacritic letters: `Č/č`, `Ć/ć`, `Đ/đ`, `Š/š`, `Ž/ž`.
- **Mandatory PDF text-layer normalization:**
  1. `unicodedata.normalize("NFC", text)` — compose decomposed diacritics (`c + U+030C` → `č`).
  2. Replace Icelandic eth `Ð` (`U+00D0`) → `Đ` (`U+0110`) (visually identical in uppercase, a common Serbian PDF bug).
  3. Decompose single-codepoint digraph ligatures `Ǆ/ǅ/ǆ`, `Ǉ/ǈ/ǉ`, `Ǌ/ǋ/ǌ` into two letters (`Dž`, `Lj`, `Nj`).
- **Cyrillic ↔ Latin homoglyphs:**
  - Uppercase (12): `А/A, В/B, Е/E, Ј/J, К/K, М/M, Н/H, О/O, Р/P, С/C, Т/T, Х/X`.
  - Lowercase (8–9): `а/a, е/e, ј/j, о/o, р/p, с/c, у/y, х/x` (sometimes `к/k`).
  - Mixed-script typos within a word are normalized by the word's dominant script, and training on full lines (up to
    250 chars) gives context for short homoglyph-only words (`је/je`, `се/se`, `само/samo`, `око/oko`).

## 2. Configuration & Dictionary

We trained two models on the same unified `sr` alphabet (Cyrillic + Latin + EN) to compare optimizers (**Adam** baseline vs **Muon**):

| Config | Dictionary | Output classes (incl. space + blank) |
|---|---|---|
| [`ru_ocr/configs/sr_PP-OCRv6_small_rec.yml`](../ru_ocr/configs/sr_PP-OCRv6_small_rec.yml) | [`ru_ocr/dict/sr_dict.txt`](../ru_ocr/dict/sr_dict.txt) (170 chars) | **172** |

Both runs use `PPLCNetV4 small` (`Backbone.train_seq_len: -1`) + `MultiHead` (`CTCHead` with `lightsvtr` dims 120, depth 2 +
`NRTRHead` dim 384), `max_text_length: 250`, `max_w: 2400`, `RecConAug` p 0.7, `sorted_batch_ratio: 0.8`.

## 3. Dataset

### 3.1 Real PDFs (`1 280` documents → `1 834 070` train / `37 706` val)

Free national standards (`iss.rs`, SRPS) are paywalled, so we collected born-digital legislative, audit, municipal,
and university PDFs with clean Unicode text layers (`sr/bulk_download.py` and `sr/` downloaders):

- **Cyrillic sources:**
  - `dri.rs` (State Audit Institution) — 255 PDFs;
  - `tehnis.privreda.gov.rs` (Technical regulations & SRPS lists) — 120 PDFs;
  - `skupstina.novisad.rs` (Official Gazette of Novi Sad) — 118 PDFs;
  - `parlament.gov.rs` (National Assembly laws) — 7 PDFs.
- **Latin sources:**
  - `ftn.uns.ac.rs` (Faculty of Technical Sciences, Novi Sad) — 500 PDFs;
  - `subotica.ls.gov.rs` (City of Subotica) — 139 PDFs;
  - `valjevo.rs` + regional municipal portals — 141 PDFs.

| Split | Clean lines | Augraphy-degraded lines (~22%) | Total |
|---|---:|---:|---:|
| **Real train** | `1 431 290` | `402 780` | **`1 834 070`** |
| **Real val** | `29 295` | `8 411` | **`37 706`** |

### 3.2 Synthetic data (`doc-generator`)

Generated with [ErshovVE/doc-generator](https://github.com/ErshovVE/doc-generator) using `config.sr.yaml` and
[`ru_ocr/kaggle/synth_gen_cpu.ipynb`](../ru_ocr/kaggle/synth_gen_cpu.ipynb): 4 balanced parts × 500k target lines
(`part1–part3` clean, `part4` 100% Augraphy page degradation).

## 4. Training, Muon vs Adam A/B & Deployment

- **Training notebooks:**
  - **Muon + C++ AdamW:** [`ru_ocr/kaggle/sr_train_muon_2xT4.ipynb`](../ru_ocr/kaggle/sr_train_muon_2xT4.ipynb) — 105 matrix
    tensors (2D Linear + flattened 4D Conv2d, 98.3% of params) in 34 `paddle.bmm` Newton-Schulz groups + 200 non-matrix
    tensors in native C++ `AdamW` (`54–55 samples/s`, 0 NaN). Finished 5/5 epochs (`all_val5k`: `0.9750`, step ~54 600).
  - **Adam baseline:** [`ru_ocr/kaggle/sr_train_2xT4.ipynb`](../ru_ocr/kaggle/sr_train_2xT4.ipynb) (`63.0 samples/s`).
    Finished 5/5 epochs (`all_val5k`: `0.9734`, `NED 0.9969`, step ~73 200).

![SR PP-OCRv6 small training history: Adam vs Muon (epochs 1–5)](images/sr_training_history.png)
- **Full validation (`all_val_w_h.txt`, 37 706 lines, raw PDF text-layer labels, Paddle CPU `bs=8`, sorted by `w/h`):**

| Model | Split | `n` | Exact Acc | `rstrip` | `norm WS` | NED | NED norm | 0–15 | 16–40 | 41–60 | 61+ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Muon** | `all_val_w_h.txt` | 37 706 | **`97.76%`** | **`97.76%`** | **`97.77%`** | **`0.99627`** | 0.99628 | **`98.25%`** | **`97.70%`** | **`98.11%`** | **`97.25%`** |
| Adam | `all_val_w_h.txt` | 37 706 | 94.84% | 97.54% | 97.55% | 0.99204 | **`0.99752`** | 88.49% | 97.53% | 97.30% | 96.68% |
| **Muon** | `sr_real_clean_val` | 29 295 | **`97.77%`** | **`97.77%`** | **`97.79%`** | **`0.99618`** | 0.99619 | **`98.34%`** | **`97.63%`** | **`98.74%`** | **`96.96%`** |
| Adam | `sr_real_clean_val` | 29 295 | 95.20% | 97.66% | 97.68% | 0.99217 | **`0.99751`** | 89.90% | 97.38% | 98.08% | 96.64% |
| **Muon** | `sr_real_deg_val` | 8 411 | **`97.72%`** | **`97.72%`** | **`97.72%`** | **`0.99659`** | 0.99659 | **`97.88%`** | 97.96% | **`96.69%`** | **`98.24%`** |
| Adam | `sr_real_deg_val` | 8 411 | 93.60% | 97.11% | 97.11% | 0.99157 | **`0.99754`** | 82.22% | **`98.09%`** | 95.53% | 96.81% |

- **Key takeaways:**
  1. **Zero trailing-space gap for Muon:** Adam's lower Exact Acc (`94.84%` vs `97.54%` `rstrip`) is almost entirely
     trailing spaces (especially on `0–15` degraded: `82.22%`), while Muon has `Exact == rstrip == 97.76%`.
  2. **Stronger on degraded and long lines:** after `norm WS`, Muon beats Adam by **+0.61 pp** on `sr_real_deg_val`
     (`97.72%` vs `97.11%`) and **+1.43 pp** on degraded `61+` (`98.24%` vs `96.81%`).
  3. **NED norm:** Adam is slightly higher (`0.99752` vs `0.99628`).
- **Export & parity:** [`ru_ocr/kaggle/sr_export_eval.ipynb`](../ru_ocr/kaggle/sr_export_eval.ipynb) exported Muon
  `best_accuracy` to `weights/sr/inference/` (`12.10 MB`) and `weights/sr/onnx/` (`12.19 MB`) via a clean CPU Python
  3.12 venv; **20/20 lines identical** across `paddle cpu` / `onnxruntime cpu` / `openvino cpu`.
- **Triton:** `triton/model_repository/sr_ocr_rec/` (`172` classes) is ready with `weights/sr/onnx/inference.onnx` and
  `ocr_rec_client.py --lang sr` ([docs/TRITON.md](TRITON.md)).

### External baseline comparisons (SR, full `all_val_w_h.txt` 37 706 lines)

All baselines run on Kaggle CPU (4 cores). Tesseract 5.3.4 uses `-l srp+srp_latn+eng --psm 6 --oem 1 + pad=10px`
(`5 693.3 s`, `6.6 l/s`); `paddle_cyrillic_PP-OCRv5_mobile_rec` ran in `6 606.5 s` (`5.7 l/s`):

| Model | Split | `n` | Exact Acc | `norm WS` | NED | NED norm | 0–15 | 16–40 | 41–60 | 61+ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`sr_muon`** | `all_val` | 37 706 | **`97.76%`** | **`97.77%`** | **`0.99627`** | `0.99628` | **`98.25%`** | **`97.70%`** | **`98.11%`** | **`97.25%`** |
| Tesseract 5.3.4 (`srp+srp_latn+eng`) | `all_val` | 37 706 | `66.34%` | `66.35%` | `0.95034` | `0.95035` | `83.15%` | `66.91%` | `46.70%` | `63.97%` |
| `paddle_cyrillic_PP-OCRv5_mobile_rec` | `all_val` | 37 706 | `63.23%` | `63.63%` | `0.97797` | `0.97816` | `84.00%` | `64.46%` | `43.36%` | `57.67%` |
| **`sr_muon`** | `clean` | 29 295 | **`97.77%`** | **`97.79%`** | **`0.99618`** | `0.99619` | **`98.34%`** | **`97.63%`** | **`98.74%`** | **`96.96%`** |
| Tesseract 5.3.4 (`srp+srp_latn+eng`) | `clean` | 29 295 | `69.96%` | `69.97%` | `0.95815` | `0.95817` | `86.44%` | `69.73%` | `52.85%` | `65.37%` |
| `paddle_cyrillic_PP-OCRv5_mobile_rec` | `clean` | 29 295 | `64.59%` | `65.06%` | `0.97852` | `0.97874` | `84.85%` | `65.30%` | `46.43%` | `57.02%` |
| **`sr_muon`** | `deg` | 8 411 | **`97.72%`** | **`97.72%`** | **`0.99659`** | `0.99659` | **`97.88%`** | **`97.96%`** | **`96.69%`** | **`98.24%`** |
| Tesseract 5.3.4 (`srp+srp_latn+eng`) | `deg` | 8 411 | `53.74%` | `53.74%` | `0.92313` | `0.92313` | `68.51%` | `55.58%` | `32.81%` | `59.04%` |
| `paddle_cyrillic_PP-OCRv5_mobile_rec` | `deg` | 8 411 | `58.49%` | `58.66%` | `0.97607` | `0.97616` | `80.21%` | `61.10%` | `36.44%` | `59.99%` |

> **Important caveat on `paddle_cyrillic_PP-OCRv5_mobile_rec`:** despite its lower Exact Acc (`63.23%`), its `NED` is
> very high (`0.97797`). It reads most Cyrillic characters correctly, and the exact-match gap is largely caused by
> Serbian Latin / diacritic characters and mixed-script tokens that are absent from the official Cyrillic PP-OCRv5
> dictionary.
