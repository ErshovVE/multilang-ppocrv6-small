"""The training character dictionaries and the Triton CTC decoders must stay identical."""
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("dict_name", "triton_model"),
    [
        ("ru_dict.txt", "ru_ocr_rec_postproc"),
        ("ka_dict.txt", "ka_ocr_rec_postproc"),
        ("sr_dict.txt", "sr_ocr_rec_postproc"),
    ],
)
def test_dict_copies_in_sync(dict_name, triton_model):
    train_dict = REPO_ROOT / "dict" / dict_name
    triton_dict = REPO_ROOT.parent / "triton" / "model_repository" / triton_model / "1" / dict_name
    assert train_dict.is_file(), f"missing {train_dict}"
    assert triton_dict.is_file(), f"missing {triton_dict}"
    train_bytes = train_dict.read_bytes()
    triton_bytes = triton_dict.read_bytes()
    if train_bytes != triton_bytes:
        raise AssertionError(
            f"ru_ocr/dict/{dict_name} and the Triton {triton_model} copy differ; "
            "update both together (the trainer and the online CTC decoder share one alphabet)"
        )
