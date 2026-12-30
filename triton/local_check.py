"""Local chain WITHOUT Triton/docker: image -> ONNX (onnxruntime) -> CTC decode.

Prints shapes and text at every step so errors are visible. Uses the repo's own
weights and dictionary (ru or ka).

    pip install numpy pillow onnxruntime
    python triton/local_check.py line.png [more.png ...]
    python triton/local_check.py --lang ka line.png [more.png ...]
"""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
MODELS = {
    "ru": (
        REPO / "weights" / "ru" / "onnx" / "inference.onnx",
        REPO / "triton" / "model_repository" / "ru_ocr_rec_postproc" / "1" / "ru_dict.txt",
    ),
    "ka": (
        REPO / "weights" / "ka" / "onnx" / "inference.onnx",
        REPO / "triton" / "model_repository" / "ka_ocr_rec_postproc" / "1" / "ka_dict.txt",
    ),
    "sr": (
        REPO / "weights" / "sr" / "onnx" / "inference.onnx",
        REPO / "triton" / "model_repository" / "sr_ocr_rec_postproc" / "1" / "sr_dict.txt",
    ),
}


def load_dict(dict_path):
    with open(dict_path, encoding="utf-8") as f:
        chars = [line.rstrip("\r\n") for line in f]
    return ["blank"] + chars + [" "]  # 166 classes (ru) or 135 classes (ka), blank first


def preprocess(image):
    h, w = image.shape[:2]
    if h != 48:
        new_w = max(1, round(w * 48 / h))
        image = np.array(Image.fromarray(image).resize((new_w, 48), Image.LANCZOS))
    img = image.astype(np.float32)
    img = (img / 255.0 - 0.5) / 0.5
    return img.transpose(2, 0, 1)[np.newaxis]  # [1, 3, 48, W]


def ctc_decode(logits, model_dict):
    idx = logits.argmax(axis=2)
    prob = logits.max(axis=2)
    out = []
    for b in range(idx.shape[0]):
        sel = np.ones(idx.shape[1], dtype=bool)
        sel[1:] = idx[b][1:] != idx[b][:-1]
        sel &= idx[b] != 0
        text = "".join(model_dict[i] for i in idx[b][sel])
        conf = float(prob[b][sel].mean()) if sel.any() else 0.0
        out.append((text, conf))
    return out


def main(paths, lang):
    onnx_path, dict_path = MODELS[lang]
    model_dict = load_dict(dict_path)
    print(f"[dict] lang={lang} classes={len(model_dict)} (blank + {len(model_dict)-2} chars + space)")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    print(f"[onnx] input={inp_name} output={out_name} shape={sess.get_inputs()[0].shape}")

    for path in paths:
        image = np.array(Image.open(path).convert("RGB"))[:, :, ::-1]  # RGB->BGR
        print(f"\n[image] {path}: {image.shape}")
        x = preprocess(image)
        print(f"[pre]   input tensor shape={x.shape} dtype={x.dtype}")
        logits = sess.run([out_name], {inp_name: x})[0]
        print(f"[model] output shape={logits.shape}")
        for text, conf in ctc_decode(logits, model_dict):
            print(f"[text]  conf={conf:.4f}  {text!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local ONNX + CTC check without Triton/Docker.")
    parser.add_argument("images", nargs="+", help="image file(s) with one text line each")
    parser.add_argument("--lang", choices=sorted(MODELS), default="ru", help="model language: ru, ka, or sr")
    args = parser.parse_args()
    main(args.images, args.lang)