# Деплой через Triton Inference Server

<p align="center">
  <strong>Язык:</strong>
  <a href="../TRITON.md">en English</a> |
  <b>🇷🇺 Русский</b>
</p>

Репозиторий моделей Triton для деплоя моделей распознавания — русской (`ru`), грузинской (`ka`) и сербской
(`sr`, подходит любая — Muon или Adam, интерфейс и словарь у них одинаковые) — с динамическим батчингом на CPU.

## Состав

| Путь | Что |
|---|---|
| `model_repository/ru_ocr_rec/` | модель RU+EN на бэкенде ONNX Runtime: вход `x` FP32 `[N, 3, 48, W]`, выход `fetch_name_0` FP32 `[N, T, 166]`, dynamic batching, OpenVINO CPU execution accelerator |
| `model_repository/ru_ocr_rec_postproc/` | постпроцессор RU+EN на python-бэкенде: CTC-декодирование в текст + средняя уверенность, со своей копией `ru_dict.txt` (держать в синхроне с `ru_ocr/dict/ru_dict.txt`) |
| `model_repository/ka_ocr_rec/` | модель KA+EN на бэкенде ONNX Runtime: вход `x` FP32 `[N, 3, 48, W]`, выход `fetch_name_0` FP32 `[N, T, 135]`, dynamic batching, OpenVINO CPU execution accelerator |
| `model_repository/ka_ocr_rec_postproc/` | постпроцессор KA+EN на python-бэкенде: CTC-декодирование в текст + средняя уверенность, со своей копией `ka_dict.txt` (держать в синхроне с `ru_ocr/dict/ka_dict.txt`) |
| `model_repository/sr_ocr_rec/` | модель SR+EN (кириллица+латиница, Muon или Adam) на бэкенде ONNX Runtime: вход `x` FP32 `[N, 3, 48, W]`, выход `fetch_name_0` FP32 `[N, T, 172]` |
| `model_repository/sr_ocr_rec_postproc/` | постпроцессор SR+EN на python-бэкенде: CTC-декодирование по `sr_dict.txt` |
| `client/` | минимальный автономный пример gRPC/HTTP-клиента (`ocr_rec_client.py`, `--lang ru\|ka\|sr`) |
| `local_check.py` | проверка цепочки без Docker: картинка → ONNX (onnxruntime) → CTC-декод (`--lang ru\|ka\|sr`) |

## Интерфейс модели

- **Вход:** `x` FP32 `[N, 3, 48, W]` (BGR-изображение строки, ресайз к высоте 48, нормализация: масштаб `1/255`, mean/std `0.5`).
- **Выход:** `fetch_name_0` FP32:
  - **RU (`ru_ocr_rec`):** `[N, T, 166]` (164 символа в `ru_dict.txt` + пробел + CTC blank);
  - **KA (`ka_ocr_rec`):** `[N, T, 135]` (133 символа в `ka_dict.txt` + пробел + CTC blank);
  - **SR (`sr_ocr_rec`):** `[N, T, 172]` (170 символов в `sr_dict.txt` + пробел + CTC blank).
- **Постобработка:** модели `*_postproc` декодируют CTC-логиты и возвращают текст и среднюю уверенность.
- Предобработка (ресайз к высоте 48, нормализация) выполняется на стороне клиента.

## Запуск

Скачайте релизные ONNX-модели из папки `onnx/` соответствующих датасетов чекпойнтов на Kaggle (см.
[README.md](README.md#открытые-датасеты-на-kaggle)) или скопируйте из локальной папки `weights/` в каталоги версий
(в Git они не дублируются):

```bash
mkdir -p triton/model_repository/ru_ocr_rec/1 triton/model_repository/ka_ocr_rec/1 triton/model_repository/sr_ocr_rec/1
cp weights/ru/onnx/inference.onnx triton/model_repository/ru_ocr_rec/1/model.onnx
cp weights/ka/onnx/inference.onnx triton/model_repository/ka_ocr_rec/1/model.onnx
cp weights/sr/onnx/inference.onnx triton/model_repository/sr_ocr_rec/1/model.onnx
```

Запустите Triton на официальном образе (проверено end-to-end на `nvcr.io/nvidia/tritonserver:24.08-py3`):

```bash
docker run --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v "$(pwd)/triton/model_repository:/models" \
  nvcr.io/nvidia/tritonserver:24.08-py3 \
  tritonserver --model-repository=/models
```

Без Docker вся цепочка (картинка → ONNX → CTC-декод, с принтами на каждом шаге)
запускается через `local_check.py`:

```bash
pip install numpy pillow onnxruntime
python triton/local_check.py line.png              # RU+EN
python triton/local_check.py --lang ka line.png    # KA+EN
python triton/local_check.py --lang sr line.png    # SR+EN (Muon или Adam)
```

OpenVINO execution accelerator в `ru_ocr_rec/config.pbtxt` и `ka_ocr_rec/config.pbtxt` требует сборки ONNX Runtime с
OpenVINO execution provider; на образе Triton без него уберите блок `optimization`, чтобы откатиться на обычный
CPU-провайдер.

## Пример клиента

`client/ocr_rec_client.py` — минимальный автономный клиент (по умолчанию gRPC, `--http` для
HTTP). Он выполняет клиентскую предобработку (ресайз к высоте 48 — операция `RecResizeImg`
из `inference.yml` модели; нормализация — дефолты rec-даталоадера PaddleOCR: масштаб `1/255`,
mean/std `0.5`), вызывает `ru_ocr_rec` / `ka_ocr_rec`, затем `ru_ocr_rec_postproc` / `ka_ocr_rec_postproc`
и печатает текст и уверенность по каждому изображению:

```bash
pip install numpy pillow "tritonclient[grpc]"
python triton/client/ocr_rec_client.py line.png              # RU+EN, gRPC localhost:8001
python triton/client/ocr_rec_client.py --lang ka line.png    # KA+EN, gRPC localhost:8001
python triton/client/ocr_rec_client.py --lang sr line.png    # SR+EN (Muon или Adam), gRPC localhost:8001
python triton/client/ocr_rec_client.py line.png --http       # HTTP, localhost:8000
```
