# Руководство по подготовке данных и обучению

<p align="center">
  <strong>Язык:</strong>
  <a href="../TRAINING.md">en English</a> |
  <b>🇷🇺 Русский</b>
</p>

Пошаговые команды для подготовки данных, запуска обучения (локально и на Kaggle), чистки разметки реальных строк
через VLM и прогона тестов поверх PaddleOCR 3.7 с патчем `patches/paddleocr-v3.7.0.patch`.

Быстрый старт, веса, экспорт в ONNX, бенчмарк скорости и деплой в Triton — в [README.md](README.md); методология
эксперимента, баланс данных и разбор результатов — в [RU_EXPERIMENT.md](RU_EXPERIMENT.md) (RU),
[KA_EXPERIMENT.md](KA_EXPERIMENT.md) (KA) и [SR_EXPERIMENT.md](SR_EXPERIMENT.md) (SR).

## Параметры обучения (`configs/*_PP-OCRv6_small_rec.yml` + ноутбуки)

| | |
|---|---|
| Модель | PP-OCRv6 small: бэкбон PPLCNetV4, `train_seq_len: -1`; CTC-голова с neck LightSVTR (dims 120, depth 2); NRTR-голова (dim 384, только при обучении) |
| Loss | CTC + NRTR (`MultiLoss`) |
| Словарь | `dict/ru_dict.txt` (164), `dict/ka_dict.txt` (133) или `dict/sr_dict.txt` (170) + пробел; `max_text_length` 250 |
| Оптимизатор | Adam (β 0.9 / 0.999), L2 3e-5, cosine LR |
| Батч | 32 на карту, 2 карты; fp16 AMP (`scale_loss` 1024, динамический) |
| Вход | высота 32 / 48 / 64 (multi-scale) при обучении, 48 при валидации; ширина по пропорциям строки, батч до 2 400 px |
| Сэмплер | `MultiScaleSampler`: 80 % батчей отсортированы по пропорциям, 20 % перемешаны; ширина батча — по самой широкой строке |
| Склейки | `RecConAug` p 0.7: к строке подклеивается другая через промежуток фона 16–80 px с пробелом в метке, не шире батча и не длиннее его шагов CTC (склеенными оказываются ~6 % примеров) |
| Аугментации | TIA с вертикальным сдвигом ≤ 0.25 высоты строки; crop 0.1, шум 0.1, цветовой jitter 0.1, blur 0.1, HSV 0.1, reverse 0.01; сканы: поворот 0.2 (до 3° у слов, 0.6° при w/h 30), низкое разрешение 0.15, JPEG 0.15, толщина штрихов 0.1, линии таблицы по краям 0.1 |
| Валидация | `all_val_clean` (42 510, RU) / `all_val` (37 685, KA; 37 706, SR), каждая строка своей шириной, точное совпадение, пробелы учитываются, точность по длине 0–15 / 16–40 / 41–60 / 61+ |

Во всех трёх YAML-конфигах (`ru`, `ka`, `sr`) уже выставлены `epoch_num: 5`, `sorted_batch_ratio: 0.8`,
`eval_batch_step: [0, 5000]` и `num_workers: 8` (train) / `4` (eval). В Kaggle-ноутбуках и `scripts/run_train.py`
поверх конфигов включаются fp16 AMP (`scale_loss: 1024`, динамический), `save_batch_step: 2000`,
`save_on_signal: true`, валидация каждые `10 000` шагов и по 2 воркера загрузчика на карту (подробнее ниже в разделе
«Обучение»).

## Состав

Пути ниже — от папки `ru_ocr/`.

### Конфиги и словари

| Путь | Что |
|---|---|
| `configs/ru_PP-OCRv6_small_rec.yml` | модель RU+EN (русская кириллица + английский): 5 эпох, `ru_dict.txt` (164 символа + пробел) |
| `configs/ka_PP-OCRv6_small_rec.yml` | модель KA+EN (грузинский мхедрули + английский): 5 эпох, `ka_dict.txt` (133 символа + пробел) |
| `configs/sr_PP-OCRv6_small_rec.yml` | модель SR+EN (сербская кириллица+латиница + английский): 5 эпох, `sr_dict.txt` (170 символов + пробел) |
| `dict/ru_dict.txt` | словарь RU+EN: 164 символа (пробел добавляется кодом) |
| `dict/ka_dict.txt` | словарь KA+EN: 133 символа (мхедрули, латиница, цифры, пунктуация, `₾`, `€`) |
| `dict/sr_dict.txt` | словарь SR+EN: 170 символов (сербская кириллица, латиница, цифры, пунктуация, `€`, `§`) |

### Генерация и подготовка датасета

| Путь | Что |
|---|---|
| `kaggle/synth_gen_cpu.ipynb` | общий генератор синтетики `doc-generator` на CPU-сессии Kaggle (без расхода GPU-квоты, `ru` / `ka` / `sr`) + упаковка и заливка в датасет |
| `tools/add_wh.py` | `путь\tтекст` → `путь\tтекст\tw\th` (нужно `MultiScaleDataSet` с `ds_width: true`) + деление train/val |
| `tools/merge_labels.py` | сводит разметку нескольких папок кропов к одному корню, фильтрует разметку текстового слоя, val — целыми папками |
| `tools/pack_dataset.py` | упаковывает кропы, на которые ссылается разметка, в несколько архивов (`--format tar` → `*.tarpack`), перепаковывает zip (`--from-zip`) |

### Обучение — Kaggle (2× T4)

| Путь | Что |
|---|---|
| `kaggle/ru_train_2xT4.ipynb` | обучение RU на Kaggle 2× T4 в 12-часовых сессиях с выгрузкой чекпоинтов и продолжением |
| `kaggle/ka_train_2xT4.ipynb` | обучение KA на Kaggle 2× T4 с автопродолжением |
| `kaggle/sr_train_2xT4.ipynb` | обучение SR (бейзлайн Adam) на Kaggle 2× T4 с автопродолжением |
| `kaggle/sr_train_muon_2xT4.ipynb` | обучение SR (Muon + C++ AdamW) на Kaggle 2× T4 с автопродолжением |

### Обучение — нативный Paddle / Linux GPU

| Путь | Что |
|---|---|
| `scripts/setup_env.sh` | среда обучения на Linux-машине с GPU: paddlepaddle-gpu, зависимости, предобученные веса |
| `scripts/run_train.py` | обучение без ноутбуков: родной `tools/train.py` под `paddle.distributed.launch` с настройками прогона, автопродолжение |

### Экспорт и эвалы

| Путь | Что |
|---|---|
| `kaggle/ru_export_eval.ipynb` | экспорт RU (Paddle + ONNX), проверка паритета и полный eval на 42 510 строках (авто GPU/CPU) |
| `kaggle/ka_export_eval.ipynb` | экспорт KA (Paddle + ONNX), проверка паритета и полный eval на 37 685 строках (авто GPU/CPU) |
| `kaggle/sr_export_eval.ipynb` | экспорт SR (Paddle + ONNX), проверка паритета и полный eval на 37 706 строках (авто GPU/CPU) |
| `tools/validate_models.py` | проверка экспортированных моделей через `TextRecognition`: точность и редакционное расстояние по длине и группам |

### Необязательные инструменты (бенчмарки, чекпойнты, чистка через VLM, тесты)

| Путь | Что |
|---|---|
| `scripts/benchmark.py` | скорость экспортированной модели: Paddle GPU / CPU, ONNX Runtime, OpenVINO; шапка о железе, батчи с сортировкой по ширине и без |
| `kaggle/ru_benchmark.ipynb` | экспорт из чекпоинта и `scripts/benchmark.py` на Kaggle (вход `ru-ocr-val5k-tar`) |
| `benchmarks/` | результаты CPU-бенчмарка скорости (`kaggle-cpu-4cores/`) |
| `kaggle/multilang_ocr_infer_demo.ipynb` | демо-ноутбук для быстрого инференса (`ru` / `ka` / `sr`) |
| `tools/ckpt_uploader.py` | выгружает чекпоинты и файлы результатов в датасет Kaggle по ходу прогона |
| `tools/ru_predict_for_vlm.ipynb` | предсказания на реальных строках для VLM-чистки разметки (`RUN_PREDICTIONS = True`) |
| `tools/build_review.py` | предсказания + разметка → `preds_all.tsv.gz`, `review.tsv`, `review_spaces.tsv` (расхождения) |
| `kaggle/ru_vlm_check_stroyinf.ipynb` | чтение спорных строк VLM (PaddleOCR-VL через vLLM) |
| `tools/vlm_review.py` | таблицы расхождений + ответы VLM → `review_vlm.tsv` с вердиктом по каждой строке |
| `tools/clean_labels_vlm.py` | пишет файлы `*_clean`: спорные метки оставляет или заменяет по вердикту VLM, остальные выкидывает |
| `tests/` | тесты инструментов и конфигов, сквозное smoke-обучение (`resource_intensive`) |

## Установка

```bash
pip install paddlepaddle==3.3.1 -r requirements.txt          # или paddlepaddle-gpu для обучения
pip install "paddlex[ocr-core]>=3.7,<3.8"                      # проверка экспорта, validate_models.py, инференс
```

Предобученные веса PP-OCRv6 small кладутся в `./pretrain/PP-OCRv6_small_rec_pretrained.pdparams`
(ссылка в `docs/version3.x/module_usage/text_recognition.en.md` — файл в дереве PaddleOCR после применения патча).

Для обучения на Linux-машине с NVIDIA GPU один скрипт ставит paddlepaddle-gpu 3.3.1 (cu126, установка с повторами),
зависимости и предобученные веса, затем проверяет Paddle на GPU (переопределяется через `PADDLE_PKG`, `PADDLE_INDEX`,
`PYTHON`):

```bash
bash ru_ocr/scripts/setup_env.sh
```

**Что меняет `patches/paddleocr-v3.7.0.patch`** (все новые ключи конфига **по умолчанию выключены**, базовое поведение PaddleOCR не меняется; также описано в `docs/version3.x/module_usage/text_recognition.en.md` §4.2.1):

| Ключ | Что делает |
|---|---|
| `Backbone.train_seq_len: -1` | PPLCNetV3/V4, PPHGNetV2, PPHGNet_small: при обучении T = ширина / 8, как на инференсе (по умолчанию 40) |
| `MultiScaleSampler.sorted_batch_ratio`, `pad_to_longest` | доля батчей, отсортированных по пропорциям (мало паддинга), вперемешку с обычными; ширина батча — по самой широкой картинке |
| `Eval.sampler` | валидация как инференс: каждая строка в своих пропорциях, без потолка ширины 320 |
| `RecMetric.length_buckets: [15, 40, 60]` | точность и нормированное редакционное расстояние по длине метки — в логах обучения и eval |
| `RecConAug.add_space`, `fit_batch_width`, `ctc_stride`, `skip_unfit`, `ext_aug` | склейка вставляет промежуток цвета фона и пробел в метку, не бывает шире батча и длиннее шагов CTC |
| `RecAug.tia_max_vertical_ratio` | TIA больше не сдвигает точки по вертикали дальше доли высоты строки |
| `RecAug.rotate_prob`, `downscale_prob`, `jpeg_prob`, `stroke_prob`, `edge_lines_prob` | аугментации сканов: поворот с пределом по длине строки, низкое разрешение, артефакты JPEG, толщина штрихов, линии таблицы по краям |
| `Global.save_on_signal` | по SIGTERM / SIGINT доделать шаг и сохранить `latest` с позицией в эпохе (12-часовые сессии Kaggle) |
| исправления | случайная подвыборка в `MultiScaleDataSet.ratio_list`; сохранение `RecResizeImg` при экспорте; векторизация `WarpMLS` / TIA (в 6–11 раз быстрее); отсев кандидатов RecConAug до чтения |

## Данные

`MultiScaleDataSet` с `ds_width: true` читает 4 колонки: `путь<TAB>текст<TAB>ширина<TAB>высота`. Для всех трёх языков
используются два общих репозитория подготовки данных (`../doc-generator` для синтетики, `../ocr_markup` для реальных
PDF) и упаковка кропов в `*.tarpack` через `tools/pack_dataset.py --format tar`.

### Русские (`ru`) данные (`3 995 865` train / `42 510` val после VLM-чистки)

Полный разбор источников, фильтрации и чистки разметки — в [RU_EXPERIMENT.md, раздел 5](RU_EXPERIMENT.md#5-данные):

1. **Синтетика (`doc-generator`, 2 483 707 train-строк):** 4 чистых шарда (`part1–4`, по ~500k строк, итого
   `1 985 902`) + 1 шард с деградациями Augraphy (`part5`, `497 805` строк).
2. **Реальные сканы (`ocr_markup` / `stroyinf`):** советские стандарты `v2` (≤ 1991: `580 800` train / `28 913` val)
   и современные стандарты (≥ 1992: `1 060 968` train / `21 652` val), нарезанные по текстовому слою PDF с
   `alphabet_file: ru_dict.txt`.
3. **Сборка и чистка:** сведены через `tools/merge_labels.py` в `data/ru_root/` и
   `data/ru_labels/{all_train_w_h.txt,all_val_w_h.txt}` (`4 125 475` / `50 565` до чистки), затем очищены через VLM в
   `*_clean_w_h.txt` (`3 995 865` / `42 510`; см. ниже).

```bash
# синтетика (doc-generator)
cd ../doc-generator
docker compose --profile balancer run -d balancer --config config.yaml --n-lines 500000 --append-crop-size --parallel 4 \
    --seed 1 --out out/synth_2m/part1            # part2..4: --seed 2000000 / 3000000 / 4000000

# реальные строки (ocr_markup) + упаковка в tarpack для Kaggle
cd ../ocr_markup
python scripts/scrape/stroyinf.py --out data/stroyinf --limit 2250
python scripts/scrape/stroyinf.py --out data/stroyinf_modern --min-year 1992 --max-year 2100 --limit 1000 \
    --group ГОСТ --group "ГОСТ Р" --group СП --group СНиП --group РД
python ru_ocr/tools/pack_dataset.py --root data/ru_root --labels data/ru_labels/stroyinf_modern_train_w_h.txt \
    data/ru_labels/stroyinf_modern_val_w_h.txt --format tar --out data/kaggle_full/ru-ocr-stroyinf-modern-tar
```

- Фильтры (`--drop-*`, `--min-cpu/--max-cpu`) нужны для текстового слоя чужого OCR; синтетику ими не трогать.
- Если генератор кропов пишет только 2 колонки, `tools/add_wh.py` дописывает ширину/высоту и отделяет хвост под val.

### Грузинские (`ka`) данные (`3 318 751` train / `37 685` val)

Полный разбор источников и нормализации Unicode/PDF — в [KA_EXPERIMENT.md, раздел 3](KA_EXPERIMENT.md#3-датасет-3-318-751-train--37-685-val):

1. **Синтетика (`doc-generator`, 1 472 114 строк в train):** 3 сбалансированных шарда (`part1` 496 505 clean, `part2`
   485 074 clean, `part3` 490 535 100% Augraphy) из 157 171 очищенного грузинского слова и 16 открытых шрифтов
   (генерация на CPU-сессиях Kaggle — `kaggle/synth_gen_cpu.ipynb`).
2. **Реальные PDF (1 798 документов → 1 846 637 train / 37 685 val):** собраны с 7 открытых грузинских сайтов
   (`matsne.gov.ge`, `dspace.nplg.gov.ge`, `openscience.ge`, `dspace.tsu.ge`, `gau.edu.ge`, `eprints.iliauni.edu.ge`,
   `gtu.ge`), извлечены через `ocr_markup` со склейкой фрагментированных строк (`merge_blocks`), нормализацией
   мтаврули `U+1C90–U+1CB0` → мхедрули `U+10D0–U+10F0`, удалением `lat_only` / `AcadNusx` / `LitNusx` и
   деградацией 20% страниц через Augraphy.
3. **Сборка:** `data/ka_root/` и `data/ka_labels/{all_train_w_h.txt,all_val_w_h.txt}`, упаковка в `.tarpack` через
   `tools/pack_dataset.py --format tar`.

### Сербские (`sr`) данные (`~3.68M` train / `37 706` val)

Полный разбор источников, нормализации скриптов/Unicode и гомоглифов — в [SR_EXPERIMENT.md, раздел 3](SR_EXPERIMENT.md#3-датасет):

1. **Синтетика (`doc-generator`, `config.sr.yaml`):** 4 сбалансированных шарда по 500k строк (`part1–3` чистые,
   `part4` — 100% Augraphy), запуск на CPU-сессиях Kaggle через `kaggle/synth_gen_cpu.ipynb`.
2. **Реальные PDF (1 280 документов → 1 834 070 train / 37 706 val, ~22% Augraphy):** собраны с открытых сербских
   кириллических (`dri.rs`, `tehnis.privreda.gov.rs`, `skupstina.novisad.rs`, `parlament.gov.rs`) и латиничных
   (`ftn.uns.ac.rs`, `subotica.ls.gov.rs`, `valjevo.rs` и региональные порталы) источников, с нормализацией NFC /
   `Ð → Đ` / лигатур диграфов (`Dž`, `Lj`, `Nj`).
3. **Сборка:** `data/sr_root/` и `data/sr_labels/{all_train_w_h.txt,all_val_w_h.txt}`, упаковка в `.tarpack` через
   `tools/pack_dataset.py --format tar`.

## Обучение

```bash
python -m paddle.distributed.launch --gpus 0,1 tools/train.py -c ru_ocr/configs/ru_PP-OCRv6_small_rec.yml \
    -o Train.dataset.data_dir=<кропы> "Train.dataset.label_file_list=[data/mydata_train_w_h.txt]" \
       Eval.dataset.data_dir=<кропы> "Eval.dataset.label_file_list=[data/mydata_val_w_h.txt]"
```

`scripts/run_train.py` запускает тот же `tools/train.py` с настройками опубликованного прогона (fp16 AMP, батч 32 на
карту, `sorted_batch_ratio` 0.8, `latest` каждые 2000 шагов, валидация каждые 10000, сохранение по SIGINT/SIGTERM) и
сам выбирает, откуда стартовать:

```bash
# новый этап с весов предыдущего (новые оптимизатор и расписание LR), как ft3 -> ft4
python ru_ocr/scripts/run_train.py --gpus 0,1 --out output/ft4 --init output/ft3/best_accuracy \
    --data-dir data/ru_root --train-labels data/ru_labels/all_train_clean_w_h.txt \
    --val-labels data/ru_labels/all_val_clean_w_h.txt

# грузинский+английский (ka) — тёплый старт с RU (5 эпох, cosine LR 0.0005 -> 0)
python ru_ocr/scripts/run_train.py --gpus 0,1 -c ru_ocr/configs/ka_PP-OCRv6_small_rec.yml \
    --out output/ka --init output/ru/best_accuracy --epochs 5 \
    --data-dir data/ka_root --train-labels data/ka_labels/all_train_w_h.txt \
    --val-labels data/ka_labels/all_val_w_h.txt
```

- После остановки (Ctrl+C сохраняет `latest` с местом в эпохе) та же команда продолжает с `<out>/latest`.
  `--resume <префикс>` — продолжить другой чекпоинт, `--no-auto-resume` — не брать `latest`.
- Чекпоинт, прошедший все эпохи, не принимается, вместо «продолжения» без единого шага: нужен другой `--out` с
  `--init` или больше `--epochs`.
- Без `--init` старт с `Global.pretrained_model` из конфига (официальные веса в `./pretrain/`).
- `--epochs`, `--lr`, `--warmup-epochs`, `--batch`, `--workers`, `--save-steps`, `--eval-steps`, `--no-amp` меняют
  обычные настройки; остальное — через `-o`, как в `tools/train.py`. `--dry-run` печатает команду; логи каждой карты
  в `<out>/dist_log/`.

Общее для обоих способов:

- Выходные слои CTC и NRTR учатся с нуля: в официальном словаре v6 нет кириллицы. Со случайных весов —
  `-o Global.pretrained_model=`; только с весов чекпоинта — `Global.pretrained_model=<префикс>`.
- Широкие батчи требуют памяти: при нехватке уменьшить `Train.sampler.first_bs`.
- В логе: `acc_len_0_15 … acc_len_61_inf` — точность по длине метки; `RecConAug: …% of … samples concatenated` —
  доля склеек.

### На Kaggle (2× T4)

`kaggle/ru_train_2xT4.ipynb` обучает в 12-часовых сессиях. В первой ячейке задаются `KAGGLE_USER`, `REPO`, `BRANCH`
и параметры прогона; к ноутбуку подключаются архивы кропов (`*.tarpack` из `pack_dataset.py --format tar`, они
распаковываются в `/tmp/ru_root` параллельно), разметка и начальные веса, добавляется секрет `KAGGLE_API_TOKEN`,
дальше Save & Run All. Чекпоинты выгружаются в `CKPT_DATASET` каждые `SAVE_STEPS`; следующая сессия продолжает с
самого нового, если этот датасет подключён. Кропы загружайте как `.tarpack`, а не `.zip`: zip Kaggle распаковывает в
отдельные файлы, и сессия потом часами качает миллион кропов по одному.

### Smoke-проверка

В первой ячейке каждого ноутбука есть закомментированная настройка для маленького набора (несколько сотен кропов в
одном `.tarpack` плюс файлы разметки и таблицы расхождений с теми же именами): обучение — `RUN_NAME, CKPT_DATASET,
INIT_DATASET = "smoke", None, <датасет с весами>` и короткий `TIME_LIMIT`; экспорт и тест — по умолчанию,
`RUN_PREDICTIONS = True`, чтобы проверить и предсказания; VLM — `OUT_DATASET = None`. Когда датасеты выгрузки равны
`None`, секрет не нужен и в настоящие датасеты ничего не пишется. Не подключайте полные датасеты разметки вместе с
маленьким: ноутбуки находят файлы по именам.

## Чистка разметки реальных строк

> `KAGGLE_USER` и имена датасетов в ноутбуках — примеры авторского прогона и приватны; другие пользователи
> собирают свои датасеты и подставляют свои значения. Ноутбуки клонируют ветку обучения
> `feat/ru-ppocrv6-small-training` форка; она остаётся, пока ноутбуки не переведены на публичный репозиторий.

Конвейер из [RU_EXPERIMENT.md, раздел 7](RU_EXPERIMENT.md#7-чистка-разметки): обученная модель читает каждый реальный кроп,
расхождения уходят в VLM, а вердикты решают, какие метки оставить, заменить или выкинуть.

```bash
# 1. предсказания: tools/ru_predict_for_vlm.ipynb с RUN_PREDICTIONS = True пишет preds_partial.tsv,
#    затем (ноутбук делает это сам):
python ru_ocr/tools/build_review.py --preds preds_partial.tsv \
    --labels data/ru_labels/stroyinf_modern_train_w_h.txt data/ru_labels/stroyinf_modern_val_w_h.txt --out preds_modern
# 2. VLM: kaggle/ru_vlm_check_stroyinf.ipynb на review.tsv + review_spaces.tsv пишет vlm_part*.tsv, затем:
python ru_ocr/tools/vlm_review.py --reviews preds_modern/review.tsv preds_modern/review_spaces.tsv \
    --parts vlm_part0.tsv vlm_part1.tsv --out preds_modern/review_vlm.tsv
# 3. очищенная разметка рядом с исходной (*_clean_w_h.txt, никогда не перезаписывается)
python ru_ocr/tools/clean_labels_vlm.py --preds preds_v2/preds_all.tsv.gz preds_modern/preds_all.tsv.gz \
    --vlm preds_v2/review_vlm.tsv preds_modern/review_vlm.tsv \
    --labels data/ru_labels/all_train_w_h.txt data/ru_labels/all_val_w_h.txt
```

VLM-ноутбук ставит vLLM в отдельное виртуальное окружение, поэтому образ Kaggle (его torch) остаётся нетронутым.

## Экспорт, инференс и скорость

Команды экспорта (`tools/export_model.py`, `paddlex --paddle2onnx`), проверка через `validate_models.py` и замеры
скорости на CPU (`ru_ocr/scripts/benchmark.py`) — в [README.md](README.md#конвертация-в-onnx-и-скорость-инференса).
Примечание: в Kaggle (Python 3.13) ноутбуки `ru_export_eval.ipynb` и `ka_export_eval.ipynb` поднимают отдельное
CPU-окружение Python 3.12 (`/tmp/py312`) для экспорта, так как у `paddle2onnx==2.0.2rc3` нет колёс под Python 3.13, а
`export_model.py` должен запускаться на CPU `paddlepaddle` (экспорт на `paddlepaddle-gpu` содержит операторы, которые
`paddle2onnx` не принимает).

## Тесты

```bash
python -m pytest tests/ppocr ru_ocr/tests -q
python -m pytest -m resource_intensive ru_ocr/tests -q   # smoke-обучение
```
