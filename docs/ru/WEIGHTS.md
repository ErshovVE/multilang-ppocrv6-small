# Веса

<p align="center">
  <strong>Язык:</strong>
  <a href="../WEIGHTS.md">en English</a> |
  <b>🇷🇺 Русский</b>
</p>

Экспортированные веса **PP-OCRv6 small** для распознавания строк документного текста (~23 МБ на модель, закоммичены
прямо в Git — обычного `git clone` достаточно).

| Модель | Языки | Путь | Формат |
|---|---|---|---|
| **RU** | `ru + en` | `weights/ru/inference/` | Paddle Inference (`inference.pdiparams`, `inference.json`, `inference.yml`) |
| **RU** | `ru + en` | `weights/ru/onnx/` | ONNX (`inference.onnx`, `inference.yml`) |
| **KA** | `ka + en` | `weights/ka/inference/` | Paddle Inference (`inference.pdiparams`, `inference.json`, `inference.yml`) |
| **KA** | `ka + en` | `weights/ka/onnx/` | ONNX (`inference.onnx`, `inference.yml`) |
| **SR (Muon)** | `sr (cyr+lat) + en` | `weights/sr/inference/` | Paddle Inference (`inference.pdiparams`, `inference.json`, `inference.yml`, `12.10 МБ`) |
| **SR (Muon)** | `sr (cyr+lat) + en` | `weights/sr/onnx/` | ONNX (`inference.onnx`, `inference.yml`, `12.19 МБ`) |

- **Быстрый старт, экспорт в ONNX и скорость на CPU:** [README.md](README.md)
- **Русский эксперимент, чистка разметки и метрики:** [RU_EXPERIMENT.md](RU_EXPERIMENT.md)
- **Грузинский эксперимент, источники и метрики:** [KA_EXPERIMENT.md](KA_EXPERIMENT.md)
- **Сербский эксперимент, Muon vs Adam и метрики:** [SR_EXPERIMENT.md](SR_EXPERIMENT.md)
- **Словари (для собственного CTC-декодирования):** [`ru_ocr/dict/ru_dict.txt`](../../ru_ocr/dict/ru_dict.txt), [`ru_ocr/dict/ka_dict.txt`](../../ru_ocr/dict/ka_dict.txt), [`ru_ocr/dict/sr_dict.txt`](../../ru_ocr/dict/sr_dict.txt)
- **Датасеты чекпойнтов на Kaggle (+ готовый `onnx/`):**
  - RU: [vladislavershov/ru-ocr-checkpoints](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-checkpoints)
  - KA: [vladislavershov/ka-ocr-checkpoints](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-checkpoints)
  - SR (победитель Muon): [vladislavershov/sr-ocr-muon-checkpoints](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-muon-checkpoints)
  - SR (бейзлайн Adam): [vladislavershov/sr-ocr-checkpoints](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-checkpoints)
- **Лицензия:** Apache 2.0 ([LICENSE](../../LICENSE), атрибуция в [NOTICE](../../NOTICE))
