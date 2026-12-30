# multilang-ppocrv6-small

<p align="center">
  <strong>Язык:</strong>
  <a href="../../README.md">en English</a> |
  <b>Русский</b>
</p>

Распознавание текстовых строк **русско-английских (`ru`)**, **грузинско-английских (`ka`)** и
**сербско-английских (`sr`)** документов, дообученное из **PP-OCRv6 small**
(PaddleOCR 3.7), включая длинные строки (60–125+ символов): готовые веса (Paddle + ONNX), конвейер данных и
обучения, патчи ядра PaddleOCR, бенчмарки скорости на CPU и деплой через Triton Inference Server.

### Валидация на полных датасетах

| Модель | Языки | Train-датасет (синтетика / реал) | Полная валидация | Exact Acc | Exact (`rstrip`) | NED (≈ 1 − CER) |
|---|---|---|---:|---:|---:|---:|
| **RU PP-OCRv6 small** | `ru + en` | **4.00M** (2.48M / 1.51M) | `all_val_clean` (**42 510**) | **`96.23%`** | **`96.26%`** | **`0.9923`** |
| **KA PP-OCRv6 small** | `ka + en` | **3.32M** (1.47M / 1.85M) | `all_val` (**37 685**) | **`94.79%`** | **`95.04%`** | **`0.9906`** |
| **SR PP-OCRv6 small (Adam)** | `sr (cyr+lat) + en` | **3.68M** (1.84M / 1.83M) | `all_val` (**37 706**) | `94.84%` | `97.54%` | `0.9920` *(norm `0.9975`)* |
| **SR PP-OCRv6 small (Muon)** | `sr (cyr+lat) + en` | **3.68M** (1.84M / 1.83M) | `all_val` (**37 706**) | **`97.76%`** | **`97.76%`** | **`0.9963`** |

#### Внешние бейзлайны (Exact Acc / NED на наших полных валидациях)

| Язык и сплит | Наша модель | Tesseract 5.3.4 (`psm 6 oem 1 + pad 10px`) | Офиц. PP-OCRv5 | Metrika `PP-OCRv6_small_rec_cyrillic` |
|---|---|---:|---:|---:|
| **RU** `all_val_clean` (`42 510`) | **`96.23%`** / `0.9923` | `79.68%` / `0.9668` (`rus+eng`) | `75.61%` (cyrillic) / `73.63%` (eslav) | `81.99%` / `0.9724` *(на `val5k_clean`)* |
| **KA** `all_val` (`37 685`) | **`94.79%`** / `0.9906` | `77.71%` / `0.9739` (`kat+eng`) | — | — |
| **SR** `all_val` (`37 706`) | **`97.76%`** / `0.9963` | `66.34%` / `0.9503` (`srp+srp_latn+eng`) | `63.23%` / `0.9780` (cyrillic)* | — |

*\*У `paddle_cyrillic_PP-OCRv5_mobile_rec` на SR высокий `NED` (`0.9780`); потеря Exact Acc в основном на сербской латинице/диакритике вне кириллического словаря. Подробные таблицы (включая RU на `metrika-labs/ru-ocr-benchmark-hard`) — в [docs/ru/RU_EXPERIMENT.md](RU_EXPERIMENT.md), [docs/ru/KA_EXPERIMENT.md](KA_EXPERIMENT.md) и [docs/ru/SR_EXPERIMENT.md](SR_EXPERIMENT.md).*

## Быстрый старт и веса

```bash
pip install "paddlex[ocr-core]>=3.7,<3.8"
```

```python
from paddlex import create_model

model = create_model(
    model_name="PP-OCRv6_small_rec",
    model_dir="weights/ru/onnx",        # или "weights/ka/onnx" для грузинского + английского
    device="cpu",
    engine="onnxruntime",
    engine_config={"providers": ["CPUExecutionProvider"]},
)
for res in model.predict(["line.png"], batch_size=1):
    print(res["rec_text"].strip(), res["rec_score"])
```

Запускать из корня репозитория (для максимальной скорости на x86 CPU переключите `engine="openvino"`, либо откройте
готовый ноутбук [infer.ipynb](../../infer.ipynb) с выбором `ru`/`ka` и Paddle/ONNX/OpenVINO).

- **`weights/ru/inference/` и `weights/ru/onnx/`** — экспортированная модель **RU** (Paddle Inference и ONNX, по ~12 МБ).
- **`weights/ka/inference/` и `weights/ka/onnx/`** — экспортированная модель **KA** (Paddle Inference и ONNX, по ~12 МБ).
- **`weights/sr/inference/` и `weights/sr/onnx/`** — экспортированная модель **SR (Muon)** (Paddle Inference и ONNX, по ~12 МБ). Бейзлайн-модель **SR (Adam)** (чекпойнты + готовый ONNX) также выложена на Kaggle в [sr-ocr-checkpoints](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-checkpoints).
- **`ru_ocr/dict/ru_dict.txt`** (164 символа + пробел), **`ru_ocr/dict/ka_dict.txt`** (133 символа + пробел) и
  **`ru_ocr/dict/sr_dict.txt`** (170 символов + пробел) — словари для собственного CTC-декодирования.
- Подробности: [docs/ru/WEIGHTS.md](WEIGHTS.md) (English: [docs/WEIGHTS.md](../WEIGHTS.md)).

## Что внутри

| Путь | Что |
|---|---|
| `weights/` | релизные модели Paddle Inference и ONNX для RU (`weights/ru/`), KA (`weights/ka/`) и SR Muon (`weights/sr/`) |
| `infer.ipynb` | ноутбук для локального инференса (`ru` / `ka` / `sr`, Paddle / ONNX / OpenVINO) |
| `docs/` | отчёты об экспериментах (`RU_EXPERIMENT.md`, `KA_EXPERIMENT.md`, `SR_EXPERIMENT.md`), команды воспроизведения (`TRAINING.md`), гайды по Triton (`TRITON.md`) и весам (`WEIGHTS.md`), графики (EN + `docs/ru/` RU) |
| `ru_ocr/` | конфиги, словари, конвейер данных, скрипты обучения, бенчмарки, Kaggle-ноутбуки, тулзы, тесты |
| `patches/paddleocr-v3.7.0.patch` | изменения ядра PaddleOCR, на которых держится обучение (конфиг-ключи, по умолчанию выключены) |
| `triton/` | репозиторий моделей Triton для деплоя ONNX-модели, с примером клиента |

## Как обучали модели

Все модели используют одни и те же правки ядра PaddleOCR для длинных строк (`Backbone.train_seq_len: -1`, `max_w: 2400`,
`max_text_length: 250`, см. [patches/paddleocr-v3.7.0.patch](../../patches/paddleocr-v3.7.0.patch)) и два отдельных
репозитория подготовки данных:
- [ErshovVE/doc-generator](https://github.com/ErshovVE/doc-generator) — генерация сбалансированной синтетики
  документных строк (чистые страницы и деградация страниц через [Augraphy](https://github.com/sparkfish/augraphy));
- [ErshovVE/ocr_markup](https://github.com/ErshovVE/ocr_markup) — сбор и нарезка реальных строк по текстовому слою PDF.

### 1. Русский + английский (`ru_PP-OCRv6_small_rec`)

За основу взяты готовые предобученные веса **PP-OCRv6 small** на английском/латинице (выходные слои CTC и NRTR
обучались с нуля под `ru_dict.txt`) и дообучались на смеси синтетических и реальных документных строк:

- **Чистая синтетика** (`doc-generator`, части 1–4): **1 985 902** train-строк — 40 открытых шрифтов, баланс по
  шрифтам, кеглю (8–24 pt), начертаниям, длине (1–250 символов) и языку (47.5 % RU / 47.5 % EN / 5 % без букв).
- **Деградированная синтетика** (`doc-generator`, часть 5 с Augraphy): **497 805** train-строк.
- **Реальные советские сканы** (`stroyinf v2`, до 1991 года): **580 800** train / **28 913** val строк.
- **Реальные современные стандарты** (`stroyinf modern`, с 1992 года): **1 060 968** train / **21 652** val строк.
- **После чистки разметки через VLM (`*_clean`):** **3 995 865** train / **42 510** val.

Из-за поэтапного добавления современных реальных данных, деградаций Augraphy и VLM-чистки текстового слоя (консенсус
модели и PaddleOCR-VL) обучение получилось ступенчатым, со скачками метрик (`pretrain` → `ft3` → `ft4` → `ft5`):

![История обучения RU PP-OCRv6 small: pretrain → ft3 → ft4 → ft5](../images/ru_training_history.png)

- `ft3`: добавлены `stroyinf modern` и деградированная синтетика (Augraphy);
- `ft4`: дообучение на VLM-очищенной разметке (`all_train_clean`, cosine LR `5e-4 → 0`);
- **`ft5`**: доведение с низким LR (`1e-4 → 0`, 2 эпохи) → **`96.23%`** exact (`96.26%` `rstrip`), **NED `0.9923`**
  на полной `all_val_clean` (**42 510** строк; поэтапные метрики — в [docs/ru/RU_EXPERIMENT.md](RU_EXPERIMENT.md)).

### 2. Грузинский + английский (`ka_PP-OCRv6_small_rec`)

Тёплый старт бэкбона и neck с **RU**-модели (`best_accuracy`), новые выходные головы CTC/NRTR под `ka_dict.txt` (133
символа + пробел: 33 буквы мхедрули, латиница, цифры, 38 знаков препинания и валют включая `₾` и `€`; мтаврули
`U+1C90–U+1CB0` нормализуется в мхедрули). Обучение: **5 эпох** (~360k шагов, cosine LR `0.0005 → 0`, 2× T4).

- **Реальные PDF (1 798 документов, ~89 600 страниц → `1 846 637` train / `37 685` val):** собраны с 7 открытых
  грузинских сайтов (`ka/bulk_download.py`):
  - `matsne.gov.ge` (Законодательный вестник Грузии) — 658 PDF
  - `nplg.gov.ge` (Национальная парламентская библиотека, OAI-PMH) — 361 PDF
  - `openscience.ge` (DSpace-CRIS, OAI-PMH) — 261 PDF
  - `tsu.ge` (Тбилисский государственный университет, OAI-PMH) — 193 PDF
  - `gau.edu.ge` (Грузино-американский университет) — 137 PDF
  - `iliauni.edu.ge` (Университет Илии) — 120 PDF
  - `gtu.ge` (Грузинский технический университет) — 72 PDF
- **Очистка born-digital PDF:** грузинские PDF из Word/InDesign дробят строки на отдельные слова/буквы, поэтому
  `ocr_markup/backend/pdf_extract.py` склеивает смежные текстовые объекты в целые визуальные строки (`merge_blocks`).
  Удалены все `lat_only` и смешанные `AcadNusx/LitNusx` строки, чтобы исключить утечку старой латинской кодировки
  грузинского; 20 % страниц реальных PDF пропущены через **Augraphy**.
- **Синтетика (`doc-generator`, `1 472 114` строк):** 3 сбалансированных шарда на 157 171 очищенном грузинском слове и
  16 шрифтах (BPG, FiraGO, Noto Sans/Serif Georgian и др.): `part1` (`496 505`, clean), `part2` (`485 074`, clean) и
  `part3` (`490 535`, 100 % Augraphy, с `₾ = 7 895` и `€ = 14 590`).
- **Итого KA-датасет:** **3 318 751** train-строк (**55.6 % реальных / 44.4 % синтетики**, ~25.5 % Augraphy) /
  **37 685** val-строк.
- **Полная валидация (`all_val_w_h.txt`, 37 685 строк):**
  **Exact Acc `94.79%`** (`rstrip`: **`95.04%`**), **NED `0.9906`** (`0–15`: `97.25%`, `16–40`: `95.33%`, `41–60`:
  `94.79%`, `61+`: `93.41%` на 15 999 длинных строках). Проверено 100 % совпадение Paddle / ONNX Runtime / OpenVINO.

![История обучения KA PP-OCRv6 small (эпохи 1–5)](../images/ka_training_history.png)

### 3. Сербский + английский (`sr_PP-OCRv6_small_rec`, победитель Muon)

Чтобы сравнить оптимайзеры на одном датасете и архитектуре, мы обучили две SR-модели — с **Muon** (батчевый
Ньютон–Шульц `bmm` + AdamW через патч оптимайзера `ppocr/optimizer/muon.py` в библиотеке PaddleOCR) и стандартным
**Adam** (бейзлайн) — и проверили качество обеих на полной валидации ([docs/ru/SR_EXPERIMENT.md](SR_EXPERIMENT.md)):
- **`sr`** (`sr_dict.txt`, 170 символов + пробел = 172 класса): сербская кириллица + сербская латиница + английский;
- **Реальные PDF (`1 280` документов → `1 834 070` train / `37 706` val, ~22% Augraphy):** собраны с открытых
  сербских кириллических (`dri.rs` 255, `tehnis.privreda.gov.rs` 120, `skupstina.novisad.rs` 118, `parlament.gov.rs` 7)
  и латиничных (`ftn.uns.ac.rs` 500, `subotica.ls.gov.rs` 139, `valjevo.rs` и региональные порталы 141) источников, с
  нормализацией NFC / `Ð → Đ` / лигатур диграфов (`Dž`, `Lj`, `Nj`).
- **Синтетика (`doc-generator`, `synth_gen_cpu.ipynb`):** 4 шарда по 500k строк (`part1–3` чистые, `part4` — 100%
  Augraphy).
- **Статус и итоги A/B (Muon vs Adam, по 5 эпох, полный `all_val_w_h.txt` 37 706 строк):**
  - **Muon (`weights/sr/`, победитель):** **Exact Acc `97.76%`** (`rstrip`: **`97.76%`**, `norm WS`: **`97.77%`**,
    `NED`: **`0.99627`**, degraded `61+`: **`98.24%`**). Без хвостовых пробелов.
  - **Adam (бейзлайн):** Exact Acc `94.84%` (`rstrip`: `97.54%`, `norm WS`: `97.55%`, `NED`: `0.99204`, `NED norm`:
    **`0.99752`**).
  - Экспорт Paddle (`12.10 МБ`) + ONNX (`12.19 МБ`) через `ru_ocr/kaggle/sr_export_eval.ipynb`, проверен паритет
    **`20/20`** на Paddle / ONNX Runtime / OpenVINO. Triton `sr_ocr_rec` готов.

![История обучения SR PP-OCRv6 small: Adam vs Muon (эпохи 1–5)](../images/sr_training_history.png)

## Открытые датасеты на Kaggle

Все 24 публичных OCR-датасета (архивы кропов `*.tarpack`, файлы разметки и исходные PDF) на Kaggle:

- **Сербский (`sr`):**
  [sr-ocr-labels](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-labels),
  [sr-ocr-real-clean-tar](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-real-clean-tar),
  [sr-ocr-real-deg-tar](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-real-deg-tar),
  [sr-ocr-synth-part1-tar](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-synth-part1-tar),
  [sr-ocr-synth-part2-tar](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-synth-part2-tar),
  [sr-ocr-synth-part3-tar](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-synth-part3-tar),
  [sr-ocr-synth-part4-tar](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-synth-part4-tar),
  [sr-ocr-pdfs-tar](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-pdfs-tar) *(1 280 исходных PDF + манифесты)*
- **Грузинский (`ka`):**
  [ka-ocr-labels](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-labels),
  [ka-ocr-real-batch1-tar](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-real-batch1-tar),
  [ka-ocr-real-b2-clean-tar](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-real-b2-clean-tar),
  [ka-ocr-real-b2-deg-tar](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-real-b2-deg-tar),
  [ka-ocr-synth-part1-tar](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-synth-part1-tar),
  [ka-ocr-synth-part2-tar](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-synth-part2-tar),
  [ka-ocr-pdfs-tar](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-pdfs-tar) *(1 798 исходных PDF + манифест; примечание: шард синтетики `part3` со 100% Augraphy на Kaggle не сохранился)*
- **Русский (`ru`):**
  [ru-ocr-labels](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-labels),
  [ru-ocr-stroyinf-tar](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-stroyinf-tar),
  [ru-ocr-stroyinf-modern-tar](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-stroyinf-modern-tar),
  [ru-ocr-val5k-tar](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-val5k-tar),
  [ru-ocr-synth-part1-tar](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-synth-part1-tar),
  [ru-ocr-synth-part2-tar](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-synth-part2-tar),
  [ru-ocr-synth-part3-tar](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-synth-part3-tar),
  [ru-ocr-synth-part4-tar](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-synth-part4-tar),
  [ru-ocr-synth-part5-tar](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-synth-part5-tar)
- **Превью-ноутбуки:**
  [RU / KA / SR Datasets Preview](https://www.kaggle.com/code/vladislavershov/ru-ka-sr-ocr-datasets-quick-preview-stats),
  [KA / SR Source PDFs Preview (`pypdfium2`)](https://www.kaggle.com/code/vladislavershov/ka-sr-ocr-source-pdfs-preview-pypdfium2)
- **Чекпойнты моделей + готовый `onnx/`:**
  [ru-ocr-checkpoints](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-checkpoints),
  [ka-ocr-checkpoints](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-checkpoints),
  [sr-ocr-muon-checkpoints](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-muon-checkpoints) *(победитель Muon)*,
  [sr-ocr-checkpoints](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-checkpoints) *(бейзлайн Adam)*

## Как воспроизвести

Полные отчёты по экспериментам: [docs/ru/RU_EXPERIMENT.md](RU_EXPERIMENT.md) (RU), [docs/ru/KA_EXPERIMENT.md](KA_EXPERIMENT.md)
(KA) и [docs/ru/SR_EXPERIMENT.md](SR_EXPERIMENT.md) (SR; English: [docs/RU_EXPERIMENT.md](../RU_EXPERIMENT.md),
[docs/KA_EXPERIMENT.md](../KA_EXPERIMENT.md), [docs/SR_EXPERIMENT.md](../SR_EXPERIMENT.md)). Пошаговые команды
подготовки данных и запуска обучения — в [docs/ru/TRAINING.md](TRAINING.md).

Сборка рабочего дерева PaddleOCR с патчем ядра:

```bash
git clone --branch v3.7.0 https://github.com/PaddlePaddle/PaddleOCR.git
cd PaddleOCR
git apply ../multilang-ppocrv6-small/patches/paddleocr-v3.7.0.patch
cp -r ../multilang-ppocrv6-small/ru_ocr .    # или символическая ссылка
```

Всё остальное (подготовка окружения, обучение, экспорт, тесты) запускается из корня этого checkout. Часть изменений
ядра предложена в upstream как PaddlePaddle/PaddleOCR#18420, #18421, #18422.

## Конвертация в ONNX и скорость инференса

Экспорт из чекпоинта обучения (экспортировать нужно на **CPU**-версии Paddle и **Python ≤ 3.12**, например в
отдельном `uv venv --python 3.12`: у `paddle2onnx` нет колёс под Python 3.13, а `paddlepaddle-gpu` сохраняет в граф
GPU-операторы, которые `paddle2onnx` не поддерживает):

```bash
python tools/export_model.py -c ru_ocr/configs/ru_PP-OCRv6_small_rec.yml \
    -o Global.pretrained_model=./output/ru/best_accuracy \
       Global.save_inference_dir=./output/ru/inference
paddlex --paddle2onnx --paddle_model_dir ./output/ru/inference \
    --onnx_model_dir ./output/ru/onnx
```

Совпадение выходов между бэкендами проверяется через `ru_ocr/tools/validate_models.py` (а также
`ru_ocr/kaggle/ru_export_eval.ipynb` и `ru_ocr/kaggle/ka_export_eval.ipynb`): Paddle, ONNX Runtime и OpenVINO выдают
идентичные тексты.

Отдельно мы замерили скорость инференса на CPU через [`ru_ocr/scripts/benchmark.py`](../../ru_ocr/scripts/benchmark.py)
(и `ru_ocr/kaggle/ru_benchmark.ipynb`) для Paddle, ONNX Runtime и OpenVINO с разными размерами батча (4 ядра CPU Kaggle
AMD EPYC 7B12, 4 241 строка, строк/с):

| Бэкенд | батч 1 | батч 4 | батч 4, сорт. | батч 8 | батч 8, сорт. |
|---|---|---|---|---|---|
| Paddle | 6.9 | 8.0 | 12.3 | 7.9 | 13.6 |
| ONNX Runtime | 18.4 | 13.0 | 20.5 | 11.3 | 18.1 |
| OpenVINO | 18.5 | 13.7 | 21.3 | 12.3 | **21.4** |

- **ONNX Runtime и OpenVINO в ~2.7 раза быстрее Paddle** при батче 1 (54 мс против 146 мс на строку).
- На CPU перед нарезкой на батчи стоит сортировать строки по отношению ширины к высоте, чтобы длинные строки не
  добавляли лишний паддинг коротким (**21.4 строки/с** на OpenVINO с сортированным батчем 8).
- Полные таблицы и железо: [ru_ocr/benchmarks/kaggle-cpu-4cores/](../../ru_ocr/benchmarks/kaggle-cpu-4cores/benchmark.md)
  и [docs/ru/RU_EXPERIMENT.md, раздел 9](RU_EXPERIMENT.md#скорость-инференса-на-cpu).

## Деплой через Triton

`triton/` хостит все три готовые ONNX-модели в Triton Inference Server: `ru_ocr_rec` + `ru_ocr_rec_postproc` (RU, 166
классов), `ka_ocr_rec` + `ka_ocr_rec_postproc` (KA, 135 классов) и `sr_ocr_rec` + `sr_ocr_rec_postproc` (SR Muon, 172
класса), с динамическим батчингом на CPU и минимальным примером клиента. Подробное описание и нюансы: [docs/ru/TRITON.md](TRITON.md)
(English: [docs/TRITON.md](../TRITON.md)).

Из корня репозитория:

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

`config.pbtxt` включает OpenVINO-ускоритель на CPU (блок `optimization`); сборкам ONNX Runtime без OpenVINO execution
provider этот блок нужно убрать ([docs/ru/TRITON.md](TRITON.md)).

Деплой проверен end-to-end на официальном образе `nvcr.io/nvidia/tritonserver:24.08-py3`.

Затем отправьте изображение строки через пример клиента (gRPC на порту 8001, HTTP на 8000):

```bash
pip install numpy pillow "tritonclient[grpc]"
python triton/client/ocr_rec_client.py line.png              # RU+EN
python triton/client/ocr_rec_client.py --lang ka line.png    # KA+EN
python triton/client/ocr_rec_client.py --lang sr line.png    # SR+EN (Muon)
```

## Лицензия

Apache License 2.0 — см. [LICENSE](../../LICENSE) и [NOTICE](../../NOTICE).
