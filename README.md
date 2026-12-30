# multilang-ppocrv6-small

<p align="center">
  <strong>Language:</strong>
  <b>English</b> |
  <a href="docs/ru/README.md">🇷🇺 Русский</a>
</p>

**Russian + English (`ru`)**, **Georgian + English (`ka`)**, and **Serbian + English (`sr`)** document text line recognition fine-tuned from **PP-OCRv6 small** (PaddleOCR 3.7), including long lines (60–125+ characters): exported weights (Paddle + ONNX), training & data pipeline, core PaddleOCR patches, CPU inference benchmarks, and Triton Inference Server deployment.

### Full-dataset validation results

| Model | Languages | Train dataset (synth / real) | Full validation split | Exact Acc | Exact (`rstrip`) | NED (≈ 1 − CER) |
|---|---|---|---:|---:|---:|---:|
| **RU PP-OCRv6 small** | `ru + en` | **4.00M** (2.48M / 1.51M) | `all_val_clean` (**42 510**) | **`96.23%`** | **`96.26%`** | **`0.9923`** |
| **KA PP-OCRv6 small** | `ka + en` | **3.32M** (1.47M / 1.85M) | `all_val` (**37 685**) | **`94.79%`** | **`95.04%`** | **`0.9906`** |
| **SR PP-OCRv6 small (Adam)** | `sr (cyr+lat) + en` | **3.68M** (1.84M / 1.83M) | `all_val` (**37 706**) | `94.84%` | `97.54%` | `0.9920` *(norm `0.9975`)* |
| **SR PP-OCRv6 small (Muon)** | `sr (cyr+lat) + en` | **3.68M** (1.84M / 1.83M) | `all_val` (**37 706**) | **`97.76%`** | **`97.76%`** | **`0.9963`** |

#### External baselines (Exact Acc / NED on our full validation sets)

| Language & split | Our model | Tesseract 5.3.4 (`psm 6 oem 1 + pad 10px`) | Official PP-OCRv5 | Metrika `PP-OCRv6_small_rec_cyrillic` |
|---|---|---:|---:|---:|
| **RU** `all_val_clean` (`42 510`) | **`96.23%`** / `0.9923` | `79.68%` / `0.9668` (`rus+eng`) | `75.61%` (cyrillic) / `73.63%` (eslav) | `81.99%` / `0.9724` *(on `val5k_clean`)* |
| **KA** `all_val` (`37 685`) | **`94.79%`** / `0.9906` | `77.71%` / `0.9739` (`kat+eng`) | — | — |
| **SR** `all_val` (`37 706`) | **`97.76%`** / `0.9963` | `66.34%` / `0.9503` (`srp+srp_latn+eng`) | `63.23%` / `0.9780` (cyrillic)* | — |

*\*`paddle_cyrillic_PP-OCRv5_mobile_rec` has high `NED` (`0.9780`) on SR; Exact Acc drops mainly on Serbian Latin/diacritics absent from its Cyrillic dict. Full breakdowns (including RU on `metrika-labs/ru-ocr-benchmark-hard`) are in [docs/RU_EXPERIMENT.md](docs/RU_EXPERIMENT.md), [docs/KA_EXPERIMENT.md](docs/KA_EXPERIMENT.md), and [docs/SR_EXPERIMENT.md](docs/SR_EXPERIMENT.md).*

## Quick start & weights

```bash
pip install "paddlex[ocr-core]>=3.7,<3.8"
```

```python
from paddlex import create_model

model = create_model(
    model_name="PP-OCRv6_small_rec",
    model_dir="weights/ru/onnx",        # or "weights/ka/onnx" for Georgian + English
    device="cpu",
    engine="onnxruntime",
    engine_config={"providers": ["CPUExecutionProvider"]},
)
for res in model.predict(["line.png"], batch_size=1):
    print(res["rec_text"].strip(), res["rec_score"])
```

Run from the repository root (switch `engine="openvino"` for the fastest x86 CPU inference, or open
[infer.ipynb](infer.ipynb) for an interactive notebook supporting `ru`/`ka` and Paddle/ONNX/OpenVINO).

- **`weights/ru/inference/` & `weights/ru/onnx/`** — exported **RU** model (Paddle Inference & ONNX, ~12 MB each).
- **`weights/ka/inference/` & `weights/ka/onnx/`** — exported **KA** model (Paddle Inference & ONNX, ~12 MB each).
- **`weights/sr/inference/` & `weights/sr/onnx/`** — exported **SR (Muon)** model (Paddle Inference & ONNX, ~12 MB each). The **SR (Adam)** baseline model (checkpoints + exported ONNX) is also published on Kaggle in [sr-ocr-checkpoints](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-checkpoints).
- **`ru_ocr/dict/ru_dict.txt`** (164 chars + space), **`ru_ocr/dict/ka_dict.txt`** (133 chars + space), and
  **`ru_ocr/dict/sr_dict.txt`** (170 chars + space) — character dictionaries for standalone CTC decoding.
- Details: [docs/WEIGHTS.md](docs/WEIGHTS.md) (русская версия: [docs/ru/WEIGHTS.md](docs/ru/WEIGHTS.md)).

## What is here

| Path | What |
|---|---|
| `weights/` | released Paddle Inference & ONNX models for RU (`weights/ru/`), KA (`weights/ka/`), and SR Muon (`weights/sr/`) |
| `infer.ipynb` | local inference notebook (`ru` / `ka` / `sr`, Paddle / ONNX / OpenVINO) |
| `docs/` | experiment reports (`RU_EXPERIMENT.md`, `KA_EXPERIMENT.md`, `SR_EXPERIMENT.md`), reproduction commands (`TRAINING.md`), Triton (`TRITON.md`) & weights (`WEIGHTS.md`) guides, training plots (EN + `docs/ru/` RU) |
| `ru_ocr/` | configs, dictionaries, data pipeline, training scripts, benchmarks, Kaggle notebooks, tools, tests |
| `patches/paddleocr-v3.7.0.patch` | the core changes to PaddleOCR the training relies on (config keys, off by default) |
| `triton/` | Triton model repository for deploying the ONNX model, with a client example |

## How the models were trained

All models share the same long-line PaddleOCR core fixes (`Backbone.train_seq_len: -1`, `max_w: 2400`,
`max_text_length: 250`, see [patches/paddleocr-v3.7.0.patch](patches/paddleocr-v3.7.0.patch)) and two companion
data-preparation repositories:
- [ErshovVE/doc-generator](https://github.com/ErshovVE/doc-generator) — balanced synthetic document lines (clean pages
  and page degradation via [Augraphy](https://github.com/sparkfish/augraphy));
- [ErshovVE/ocr_markup](https://github.com/ErshovVE/ocr_markup) — scraping and cutting real text lines from PDF text
  layers.

### 1. Russian + English (`ru_PP-OCRv6_small_rec`)

We started from the official English/Latin pretrained **PP-OCRv6 small** weights (re-initializing the CTC and NRTR
output layers for `ru_dict.txt`) and fine-tuned on a mix of synthetic and real document lines:

- **Synthetic clean** (`doc-generator`, parts 1–4): **1 985 902** train lines — 40 open-license fonts, balanced by
  font, size (8–24 pt), style, length (1–250 chars), and language (47.5 % RU / 47.5 % EN / 5 % no letters).
- **Synthetic degraded** (`doc-generator`, part 5 with Augraphy): **497 805** train lines.
- **Real scans, Soviet era** (`stroyinf v2`, ≤ 1991): **580 800** train / **28 913** val lines.
- **Real standards, modern** (`stroyinf modern`, ≥ 1992): **1 060 968** train / **21 652** val lines.
- **After VLM label cleaning (`*_clean`):** **3 995 865** train / **42 510** val.

Because modern real data, Augraphy degradations, and VLM-cleaned labels (PaddleOCR-VL consensus) were introduced stage
by stage (`pretrain` → `ft3` → `ft4` → low-LR tail `ft5`), the training curve shows clear jumps in accuracy:

![RU PP-OCRv6 small training history: pretrain → ft3 → ft4 → ft5](docs/images/ru_training_history.png)

- `ft3`: added `stroyinf modern` + Augraphy-degraded synthetic data;
- `ft4`: fine-tuning on VLM-cleaned labels (`all_train_clean`, cosine LR `5e-4 → 0`);
- **`ft5`**: low-LR cosine tail (`1e-4 → 0`, 2 epochs) → **`96.23%`** exact (`96.26%` `rstrip`), **NED `0.9923`** on
  full `all_val_clean` (**42 510** lines; stage-by-stage breakdown in [docs/RU_EXPERIMENT.md](docs/RU_EXPERIMENT.md)).

### 2. Georgian + English (`ka_PP-OCRv6_small_rec`)

Warm-started backbone and neck from the **RU** model (`best_accuracy`), with fresh CTC/NRTR heads for `ka_dict.txt` (133
characters + space: 33 Mkhedruli letters, Latin, digits, 38 punctuation & currency marks including `₾` and `€`; Mtavruli
`U+1C90–U+1CB0` normalized to Mkhedruli). Trained for **5 epochs** (~360k steps, cosine LR `0.0005 → 0`, 2× T4).

- **Real PDFs (1 798 documents, ~89 600 pages → `1 846 637` train / `37 685` val):** crawled from 7 open Georgian
  websites (`ka/bulk_download.py`):
  - `matsne.gov.ge` (Legislative Herald of Georgia) — 658 PDFs
  - `nplg.gov.ge` (National Parliamentary Library, OAI-PMH) — 361 PDFs
  - `openscience.ge` (DSpace-CRIS, OAI-PMH) — 261 PDFs
  - `tsu.ge` (Tbilisi State University, OAI-PMH) — 193 PDFs
  - `gau.edu.ge` (Georgian American University) — 137 PDFs
  - `iliauni.edu.ge` (Ilia State University) — 120 PDFs
  - `gtu.ge` (Georgian Technical University) — 72 PDFs
- **Born-digital PDF cleanup:** Georgian Word/InDesign PDFs split lines into individual words/glyphs, so
  `ocr_markup/backend/pdf_extract.py` merges adjacent text objects into complete visual lines (`merge_blocks`). All
  `lat_only` and mixed `AcadNusx/LitNusx` lines were removed to prevent legacy Latin-encoded Georgian poisoning; 20 % of
  real PDF pages were degraded with **Augraphy**.
- **Synthetic data (`doc-generator`, `1 472 114` lines):** 3 balanced shards built from 157 171 clean Georgian words
  across 16 fonts (BPG, FiraGO, Noto Sans/Serif Georgian, etc.): `part1` (`496 505`, clean), `part2` (`485 074`,
  clean), and `part3` (`490 535`, 100 % Augraphy, with `₾ = 7 895` and `€ = 14 590`).
- **Total KA dataset:** **3 318 751** train lines (**55.6 % real / 44.4 % synthetic**, ~25.5 % Augraphy) / **37 685**
  val lines.
- **Full validation (`all_val_w_h.txt`, 37 685 lines):**
  **Exact Acc `94.79%`** (`rstrip`: **`95.04%`**), **NED `0.9906`** (`0–15`: `97.25%`, `16–40`: `95.33%`, `41–60`:
  `94.79%`, `61+`: `93.41%` across 15 999 long lines). Verified 100 % parity across Paddle / ONNX Runtime / OpenVINO.

![KA PP-OCRv6 small training history (epochs 1–5)](docs/images/ka_training_history.png)

### 3. Serbian + English (`sr_PP-OCRv6_small_rec`, Muon winner)

To compare optimizers on the same dataset and architecture, we trained two SR models — with **Muon** (batched
Newton–Schulz `bmm` + AdamW via a custom optimizer patch `ppocr/optimizer/muon.py` in PaddleOCR) and standard **Adam**
(baseline) — and evaluated both on the full validation set ([docs/SR_EXPERIMENT.md](SR_EXPERIMENT.md)):
- **`sr`** (`sr_dict.txt`, 170 chars + space = 172 classes): Serbian Cyrillic + Serbian Latin + English;
- **Real PDFs (`1 280` documents → `1 834 070` train / `37 706` val, ~22% Augraphy):** collected from open Serbian
  Cyrillic (`dri.rs` 255, `tehnis.privreda.gov.rs` 120, `skupstina.novisad.rs` 118, `parlament.gov.rs` 7) and Latin
  (`ftn.uns.ac.rs` 500, `subotica.ls.gov.rs` 139, `valjevo.rs` & regional portals 141) sources, with NFC / `Ð → Đ` /
  digraph ligature normalization (`Dž`, `Lj`, `Nj`).
- **Synthetic data (`doc-generator`, `synth_gen_cpu.ipynb`):** 4 shards × 500k target lines (`part1–3` clean, `part4`
  100% Augraphy).
- **Status & A/B result (Muon vs Adam, 5 epochs each, full `all_val_w_h.txt` 37 706 lines):**
  - **Muon (`weights/sr/`, winner):** **Exact Acc `97.76%`** (`rstrip`: **`97.76%`**, `norm WS`: **`97.77%`**, `NED`:
    **`0.99627`**, degraded `61+`: **`98.24%`**). Zero trailing-space gap.
  - **Adam (baseline):** Exact Acc `94.84%` (`rstrip`: `97.54%`, `norm WS`: `97.55%`, `NED`: `0.99204`, `NED norm`:
    **`0.99752`**).
  - Exported Paddle (`12.10 MB`) + ONNX (`12.19 MB`) via `ru_ocr/kaggle/sr_export_eval.ipynb`, verified **20/20 parity**
    across Paddle / ONNX Runtime / OpenVINO. Triton `sr_ocr_rec` ready.

![SR PP-OCRv6 small training history: Adam vs Muon (epochs 1–5)](docs/images/sr_training_history.png)

## Public Kaggle Datasets

All 24 public OCR datasets (training crop archives `*.tarpack`, label files, and source PDFs) on Kaggle:

- **Serbian (`sr`):**
  [sr-ocr-labels](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-labels),
  [sr-ocr-real-clean-tar](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-real-clean-tar),
  [sr-ocr-real-deg-tar](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-real-deg-tar),
  [sr-ocr-synth-part1-tar](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-synth-part1-tar),
  [sr-ocr-synth-part2-tar](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-synth-part2-tar),
  [sr-ocr-synth-part3-tar](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-synth-part3-tar),
  [sr-ocr-synth-part4-tar](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-synth-part4-tar),
  [sr-ocr-pdfs-tar](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-pdfs-tar) *(1 280 source PDFs + manifests)*
- **Georgian (`ka`):**
  [ka-ocr-labels](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-labels),
  [ka-ocr-real-batch1-tar](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-real-batch1-tar),
  [ka-ocr-real-b2-clean-tar](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-real-b2-clean-tar),
  [ka-ocr-real-b2-deg-tar](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-real-b2-deg-tar),
  [ka-ocr-synth-part1-tar](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-synth-part1-tar),
  [ka-ocr-synth-part2-tar](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-synth-part2-tar),
  [ka-ocr-pdfs-tar](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-pdfs-tar) *(1 798 source PDFs + manifest; note: the 100% Augraphy synthetic shard `part3` was not preserved on Kaggle)*
- **Russian (`ru`):**
  [ru-ocr-labels](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-labels),
  [ru-ocr-stroyinf-tar](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-stroyinf-tar),
  [ru-ocr-stroyinf-modern-tar](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-stroyinf-modern-tar),
  [ru-ocr-val5k-tar](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-val5k-tar),
  [ru-ocr-synth-part1-tar](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-synth-part1-tar),
  [ru-ocr-synth-part2-tar](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-synth-part2-tar),
  [ru-ocr-synth-part3-tar](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-synth-part3-tar),
  [ru-ocr-synth-part4-tar](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-synth-part4-tar),
  [ru-ocr-synth-part5-tar](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-synth-part5-tar)
- **Explorer notebooks:**
  [RU / KA / SR Datasets Preview](https://www.kaggle.com/code/vladislavershov/ru-ka-sr-ocr-datasets-quick-preview-stats),
  [KA / SR Source PDFs Preview (`pypdfium2`)](https://www.kaggle.com/code/vladislavershov/ka-sr-ocr-source-pdfs-preview-pypdfium2)
- **Model checkpoints + pre-exported `onnx/`:**
  [ru-ocr-checkpoints](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-checkpoints),
  [ka-ocr-checkpoints](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-checkpoints),
  [sr-ocr-muon-checkpoints](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-muon-checkpoints) *(Muon winner)*,
  [sr-ocr-checkpoints](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-checkpoints) *(Adam baseline)*

## Reproducing

Full experiment reports: [docs/RU_EXPERIMENT.md](docs/RU_EXPERIMENT.md) (RU), [docs/KA_EXPERIMENT.md](docs/KA_EXPERIMENT.md)
(KA), and [docs/SR_EXPERIMENT.md](docs/SR_EXPERIMENT.md) (SR; русские версии:
[docs/ru/RU_EXPERIMENT.md](docs/ru/RU_EXPERIMENT.md), [docs/ru/KA_EXPERIMENT.md](docs/ru/KA_EXPERIMENT.md),
[docs/ru/SR_EXPERIMENT.md](docs/ru/SR_EXPERIMENT.md)). Step-by-step data and training commands are in
[docs/TRAINING.md](docs/TRAINING.md).

To build a working PaddleOCR tree with the core patches applied:

```bash
git clone --branch v3.7.0 https://github.com/PaddlePaddle/PaddleOCR.git
cd PaddleOCR
git apply ../multilang-ppocrv6-small/patches/paddleocr-v3.7.0.patch
cp -r ../multilang-ppocrv6-small/ru_ocr .    # or symlink it into place
```

Everything further (environment setup, training, export, tests) runs from the root of that checkout. Parts of the core
changes were proposed upstream as PaddlePaddle/PaddleOCR#18420, #18421, #18422.

## ONNX conversion & inference speed

Export from a training checkpoint (always export with **CPU** Paddle on **Python ≤ 3.12**, e.g. in a separate
`uv venv --python 3.12`: `paddle2onnx` has no Python 3.13 wheels yet, and `paddlepaddle-gpu` exports GPU-only ops that
`paddle2onnx` rejects):

```bash
python tools/export_model.py -c ru_ocr/configs/ru_PP-OCRv6_small_rec.yml \
    -o Global.pretrained_model=./output/ru/best_accuracy \
       Global.save_inference_dir=./output/ru/inference
paddlex --paddle2onnx --paddle_model_dir ./output/ru/inference \
    --onnx_model_dir ./output/ru/onnx
```

Backend parity is verified with `ru_ocr/tools/validate_models.py` (and `ru_ocr/kaggle/ru_export_eval.ipynb`,
`ru_ocr/kaggle/ka_export_eval.ipynb`): Paddle, ONNX Runtime, and OpenVINO produce identical texts.

We also ran a separate CPU inference benchmark across backends and batch sizes using
[`ru_ocr/scripts/benchmark.py`](ru_ocr/scripts/benchmark.py) (and `ru_ocr/kaggle/ru_benchmark.ipynb`) on 4 CPU cores
(Kaggle AMD EPYC 7B12, 4 241 lines, lines/s):

| Backend | batch 1 | batch 4 | batch 4, sorted | batch 8 | batch 8, sorted |
|---|---|---|---|---|---|
| Paddle | 6.9 | 8.0 | 12.3 | 7.9 | 13.6 |
| ONNX Runtime | 18.4 | 13.0 | 20.5 | 11.3 | 18.1 |
| OpenVINO | 18.5 | 13.7 | 21.3 | 12.3 | **21.4** |

- **ONNX Runtime and OpenVINO are ~2.7× faster than Paddle** at batch 1 (54 ms vs 146 ms per line).
- On CPU, sort line crops by width/height before batching so wide lines do not pad narrow ones (**21.4 lines/s** with
  OpenVINO, sorted batch 8).
- Full tables & hardware header: [ru_ocr/benchmarks/kaggle-cpu-4cores/](ru_ocr/benchmarks/kaggle-cpu-4cores/benchmark.md)
  and [docs/RU_EXPERIMENT.md §9](docs/RU_EXPERIMENT.md#inference-speed-on-cpu).

## Deploying with Triton

`triton/` hosts all three exported ONNX models in Triton Inference Server: `ru_ocr_rec` + `ru_ocr_rec_postproc` (RU, 166
classes), `ka_ocr_rec` + `ka_ocr_rec_postproc` (KA, 135 classes), and `sr_ocr_rec` + `sr_ocr_rec_postproc` (SR Muon, 172
classes), with dynamic batching on CPU and a minimal client example. Full description and caveats: [docs/TRITON.md](docs/TRITON.md) (русская версия:
[docs/ru/TRITON.md](docs/ru/TRITON.md)).

From the repository root:

```bash
mkdir -p triton/model_repository/ru_ocr_rec/1 triton/model_repository/ka_ocr_rec/1 triton/model_repository/sr_ocr_rec/1
cp weights/ru/onnx/inference.onnx triton/model_repository/ru_ocr_rec/1/model.onnx
cp weights/ka/onnx/inference.onnx triton/model_repository/ka_ocr_rec/1/model.onnx
cp weights/sr/onnx/inference.onnx triton/model_repository/sr_ocr_rec/1/model.onnx
docker run --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v "$(pwd)/triton/model_repository:/models" \
  nvcr.io/nvidia/tritonserver:24.08-py3 \
  tritonserver --model-repository=/models
```

`config.pbtxt` enables the OpenVINO CPU accelerator (`optimization` block); ONNX Runtime builds without the OpenVINO
execution provider need that block removed ([docs/TRITON.md](docs/TRITON.md)).

The deployment was verified end-to-end on `nvcr.io/nvidia/tritonserver:24.08-py3`.

Then send a line image through the example client (gRPC on port 8001, HTTP on 8000):

```bash
pip install numpy pillow "tritonclient[grpc]"
python triton/client/ocr_rec_client.py line.png              # RU+EN
python triton/client/ocr_rec_client.py --lang ka line.png    # KA+EN
python triton/client/ocr_rec_client.py --lang sr line.png    # SR+EN (Muon)
```

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
