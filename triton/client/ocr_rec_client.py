"""Minimal client for the triton/ model repository: ru_ocr_rec / ka_ocr_rec + postproc.

What the client does (the part the Triton models do not): read the image with PIL (any path
works, including non-ASCII ones on Windows), convert to BGR, resize to height 48 keeping the
aspect ratio, normalize (x / 255 - 0.5) / 0.5 (PaddleOCR rec defaults), transpose to CHW —
resize is the RecResizeImg op from the model's inference.yml. Then it calls the ONNX model
(input x, output fetch_name_0), feeds the raw output to the postproc model and prints text +
confidence.

    pip install numpy pillow "tritonclient[grpc]"
    python ocr_rec_client.py line.png                 # RU+EN, gRPC localhost:8001
    python ocr_rec_client.py --lang ka line.png       # KA+EN (ka_ocr_rec + ka_ocr_rec_postproc)
    python ocr_rec_client.py --lang sr line.png       # SR+EN (sr_ocr_rec + sr_ocr_rec_postproc)
    python ocr_rec_client.py line.png --http          # HTTP instead of gRPC (localhost:8000)
    python ocr_rec_client.py line.png --url host:port
"""

import argparse

import numpy as np
from PIL import Image

MODELS = {
    "ru": ("ru_ocr_rec", "ru_ocr_rec_postproc"),
    "ka": ("ka_ocr_rec", "ka_ocr_rec_postproc"),
    "sr": ("sr_ocr_rec", "sr_ocr_rec_postproc"),
}
REC_INPUT = "x"                              # FP32 [N, 3, 48, W]
REC_OUTPUT = "fetch_name_0"                  # FP32 [N, T, C] (166 ru, 135 ka, 172 sr)
POSTPROC_INPUT = "rec_postprocessing_input"  # FP32: the raw rec output
POSTPROC_OUTPUTS = ["rec_postprocessing_text", "rec_postprocessing_conf"]


def preprocess(image):
    """BGR image -> FP32 [1, 3, 48, W]: resize to height 48, normalize, CHW."""
    h, w = image.shape[:2]
    if h != 48:
        new_w = max(1, round(w * 48 / h))
        image = np.array(Image.fromarray(image).resize((new_w, 48), Image.LANCZOS))
    img = image.astype(np.float32)
    img = (img / 255.0 - 0.5) / 0.5
    return img.transpose(2, 0, 1)[np.newaxis]


def make_client(url, http):
    if http:
        import tritonclient.http as trt
    else:
        import tritonclient.grpc as trt
    return trt, trt.InferenceServerClient(url=url)


def _output_array(post, name):
    """as_numpy, tolerating an empty STRING tensor: Triton serializes an empty
    string as zero raw bytes, which as_numpy cannot reshape."""
    try:
        return np.asarray(post.as_numpy(name))
    except ValueError:
        return np.empty(0, dtype=object)


def recognize(trt, client, image, rec_model="ru_ocr_rec", postproc_model="ru_ocr_rec_postproc"):
    x = preprocess(image)
    rec_in = trt.InferInput(REC_INPUT, x.shape, "FP32")
    rec_in.set_data_from_numpy(x)
    rec = client.infer(rec_model, [rec_in], outputs=[trt.InferRequestedOutput(REC_OUTPUT)])
    raw = rec.as_numpy(REC_OUTPUT)  # [1, T, C]

    post_in = trt.InferInput(POSTPROC_INPUT, raw.shape, "FP32")
    post_in.set_data_from_numpy(raw)
    post = client.infer(
        postproc_model, [post_in],
        outputs=[trt.InferRequestedOutput(name) for name in POSTPROC_OUTPUTS],
    )
    text_arr = _output_array(post, POSTPROC_OUTPUTS[0]).ravel()
    conf_arr = _output_array(post, POSTPROC_OUTPUTS[1]).ravel()
    text = text_arr[0] if text_arr.size else ""
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    conf = float(conf_arr[0]) if conf_arr.size else 0.0
    return text, conf


def read_image(path):
    """PIL reads any path, including non-ASCII ones on Windows (cv2.imread does not)."""
    try:
        image = np.array(Image.open(path).convert("RGB"))
    except OSError as e:
        raise SystemExit(f"cannot read image: {path}: {e}")
    return image[:, :, ::-1]  # RGB -> BGR, matching PaddleOCR's DecodeImage


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", help="image file(s) with one text line each")
    parser.add_argument("--lang", choices=sorted(MODELS), default="ru",
                        help="model language: ru, ka, or sr (default: ru)")
    parser.add_argument("--url", default=None,
                        help="Triton server address (default: localhost:8001 for gRPC, "
                             "localhost:8000 with --http)")
    parser.add_argument("--http", action="store_true", help="use HTTP instead of gRPC")
    args = parser.parse_args()

    rec_model, postproc_model = MODELS[args.lang]
    url = args.url or ("localhost:8000" if args.http else "localhost:8001")
    trt, client = make_client(url, args.http)
    for path in args.images:
        image = read_image(path)
        text, conf = recognize(trt, client, image, rec_model, postproc_model)
        print(f"{path}\t{conf:.4f}\t{text}")


if __name__ == "__main__":
    main()
