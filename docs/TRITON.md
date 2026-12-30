# Triton Inference Server deployment

<p align="center">
  <strong>Language:</strong>
  <b>English</b> |
  <a href="ru/TRITON.md">🇷🇺 Русский</a>
</p>

A Triton model repository for deploying the Russian+English (`ru`), Georgian+English (`ka`), and Serbian+English
(`sr`, either Muon or Adam — both models have the same interface and dictionary) recognition models with dynamic
batching on CPU.

## Layout

| Path | What |
|---|---|
| `model_repository/ru_ocr_rec/` | RU+EN ONNX Runtime backend model: input `x` FP32 `[N, 3, 48, W]`, output `fetch_name_0` FP32 `[N, T, 166]`, dynamic batching, OpenVINO CPU execution accelerator |
| `model_repository/ru_ocr_rec_postproc/` | RU+EN Python backend model: CTC decode to text + mean confidence, with its own copy of `ru_dict.txt` (keep in sync with `ru_ocr/dict/ru_dict.txt`) |
| `model_repository/ka_ocr_rec/` | KA+EN ONNX Runtime backend model: input `x` FP32 `[N, 3, 48, W]`, output `fetch_name_0` FP32 `[N, T, 135]`, dynamic batching, OpenVINO CPU execution accelerator |
| `model_repository/ka_ocr_rec_postproc/` | KA+EN Python backend model: CTC decode to text + mean confidence, with its own copy of `ka_dict.txt` (keep in sync with `ru_ocr/dict/ka_dict.txt`) |
| `model_repository/sr_ocr_rec/` | SR+EN (Cyrillic+Latin, Muon or Adam) ONNX Runtime backend model: input `x` FP32 `[N, 3, 48, W]`, output `fetch_name_0` FP32 `[N, T, 172]` |
| `model_repository/sr_ocr_rec_postproc/` | SR+EN Python backend model: CTC decode with `sr_dict.txt` |
| `client/` | minimal standalone gRPC/HTTP client example (`ocr_rec_client.py`, `--lang ru\|ka\|sr`) |
| `local_check.py` | Docker-free chain check: image → ONNX (onnxruntime) → CTC decode (`--lang ru\|ka\|sr`) |

## Model interface

- **Input:** `x` FP32 `[N, 3, 48, W]` (BGR line image resized to height 48, normalized with scale `1/255`, mean/std `0.5`).
- **Output:** `fetch_name_0` FP32:
  - **RU (`ru_ocr_rec`):** `[N, T, 166]` (164 characters in `ru_dict.txt` + space + CTC blank);
  - **KA (`ka_ocr_rec`):** `[N, T, 135]` (133 characters in `ka_dict.txt` + space + CTC blank);
  - **SR (`sr_ocr_rec`):** `[N, T, 172]` (170 characters in `sr_dict.txt` + space + CTC blank).
- **Post-processing:** `*_postproc` models decode CTC logits and return text and mean confidence.
- Pre-processing (resize to height 48, normalize) runs on the client.

## Running

Download the released ONNX models from the `onnx/` folder of the corresponding Kaggle checkpoint datasets (see
[README.md](../README.md#public-kaggle-datasets)) or copy from local `weights/` into their version directories (they
are not duplicated in Git):

```bash
mkdir -p triton/model_repository/ru_ocr_rec/1 triton/model_repository/ka_ocr_rec/1 triton/model_repository/sr_ocr_rec/1
cp weights/ru/onnx/inference.onnx triton/model_repository/ru_ocr_rec/1/model.onnx
cp weights/ka/onnx/inference.onnx triton/model_repository/ka_ocr_rec/1/model.onnx
cp weights/sr/onnx/inference.onnx triton/model_repository/sr_ocr_rec/1/model.onnx
```

Start Triton using the official image (verified end-to-end on `nvcr.io/nvidia/tritonserver:24.08-py3`):

```bash
docker run --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v "$(pwd)/triton/model_repository:/models" \
  nvcr.io/nvidia/tritonserver:24.08-py3 \
  tritonserver --model-repository=/models
```

Without Docker, the whole chain (image → ONNX → CTC decode, with prints at every step)
runs via `local_check.py`:

```bash
pip install numpy pillow onnxruntime
python triton/local_check.py line.png              # RU+EN
python triton/local_check.py --lang ka line.png    # KA+EN
python triton/local_check.py --lang sr line.png    # SR+EN (Muon or Adam)
```

The OpenVINO execution accelerator in `ru_ocr_rec/config.pbtxt` and `ka_ocr_rec/config.pbtxt` requires an ONNX Runtime
build with the OpenVINO execution provider; on a Triton image without it, remove the `optimization` block to fall back
to the plain CPU provider.

## Client example

`client/ocr_rec_client.py` is a minimal standalone client (gRPC by default, `--http` for HTTP).
It handles client-side pre-processing (resize to height 48 — the `RecResizeImg` op from the model's
`inference.yml`; normalization with PaddleOCR's rec-dataloader defaults: scale `1/255`, mean/std `0.5`),
calls `ru_ocr_rec` / `ka_ocr_rec`, then `ru_ocr_rec_postproc` / `ka_ocr_rec_postproc`, and prints text and confidence per image:

```bash
pip install numpy pillow "tritonclient[grpc]"
python triton/client/ocr_rec_client.py line.png              # RU+EN, gRPC localhost:8001
python triton/client/ocr_rec_client.py --lang ka line.png    # KA+EN, gRPC localhost:8001
python triton/client/ocr_rec_client.py --lang sr line.png    # SR+EN (Muon or Adam), gRPC localhost:8001
python triton/client/ocr_rec_client.py line.png --http       # HTTP, localhost:8000
```
