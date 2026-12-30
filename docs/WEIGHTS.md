# Weights

<p align="center">
  <strong>Language:</strong>
  <b>English</b> |
  <a href="ru/WEIGHTS.md">🇷🇺 Русский</a>
</p>

Exported **PP-OCRv6 small** weights for document text line recognition (~23 MB per model, committed directly in Git so
a plain clone is enough).

| Model | Languages | Path | Format |
|---|---|---|---|
| **RU** | `ru + en` | `weights/ru/inference/` | Paddle Inference (`inference.pdiparams`, `inference.json`, `inference.yml`) |
| **RU** | `ru + en` | `weights/ru/onnx/` | ONNX (`inference.onnx`, `inference.yml`) |
| **KA** | `ka + en` | `weights/ka/inference/` | Paddle Inference (`inference.pdiparams`, `inference.json`, `inference.yml`) |
| **KA** | `ka + en` | `weights/ka/onnx/` | ONNX (`inference.onnx`, `inference.yml`) |
| **SR (Muon)** | `sr (cyr+lat) + en` | `weights/sr/inference/` | Paddle Inference (`inference.pdiparams`, `inference.json`, `inference.yml`, `12.10 MB`) |
| **SR (Muon)** | `sr (cyr+lat) + en` | `weights/sr/onnx/` | ONNX (`inference.onnx`, `inference.yml`, `12.19 MB`) |

- **Quick start, ONNX export & CPU speed:** [README.md](../README.md)
- **Russian experiment, label cleaning & metrics:** [RU_EXPERIMENT.md](RU_EXPERIMENT.md)
- **Georgian experiment, sources & metrics:** [KA_EXPERIMENT.md](KA_EXPERIMENT.md)
- **Serbian experiment, Muon vs Adam & metrics:** [SR_EXPERIMENT.md](SR_EXPERIMENT.md)
- **Dictionaries (for standalone CTC decoding):** [`ru_ocr/dict/ru_dict.txt`](../ru_ocr/dict/ru_dict.txt), [`ru_ocr/dict/ka_dict.txt`](../ru_ocr/dict/ka_dict.txt), [`ru_ocr/dict/sr_dict.txt`](../ru_ocr/dict/sr_dict.txt)
- **Kaggle checkpoint datasets (+ pre-exported `onnx/`):**
  - RU: [vladislavershov/ru-ocr-checkpoints](https://www.kaggle.com/datasets/vladislavershov/ru-ocr-checkpoints)
  - KA: [vladislavershov/ka-ocr-checkpoints](https://www.kaggle.com/datasets/vladislavershov/ka-ocr-checkpoints)
  - SR (Muon winner): [vladislavershov/sr-ocr-muon-checkpoints](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-muon-checkpoints)
  - SR (Adam baseline): [vladislavershov/sr-ocr-checkpoints](https://www.kaggle.com/datasets/vladislavershov/sr-ocr-checkpoints)
- **License:** Apache 2.0 ([LICENSE](../LICENSE), attribution in [NOTICE](../NOTICE))
