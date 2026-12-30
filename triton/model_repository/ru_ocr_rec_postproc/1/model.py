# Triton python backend: CTC decode for the multilang-ppocrv6-small (ft4) ONNX export.
# Structure follows the production deployment (ml/models/ocr_rec_postproc/1/model.py):
# the CTCLabelDecode lives in the sibling module rec_postprocess.py (standalone copy:
# the ml-app config/Fernet imports removed). Character set: "blank" + ru_dict.txt
# lines (164 characters) + " " = 166 classes.

import json

import numpy as np
import triton_python_backend_utils as pb_utils

from rec_postprocess import CTCLabelDecode


class TritonPythonModel:
    """Triton Python backend model: CTC-decodes the ru_ocr_rec output."""

    def initialize(self, args):
        model_config = json.loads(args["model_config"])

        output1_config = pb_utils.get_output_config_by_name(
            model_config, "rec_postprocessing_conf"
        )
        self.output1_dtype = pb_utils.triton_string_to_numpy(
            output1_config["data_type"]
        )

        self.postprocess_op = CTCLabelDecode(
            "/models/ru_ocr_rec_postproc/1/ru_dict.txt"
        )

    def execute(self, requests):
        output1_dtype = self.output1_dtype
        responses = []

        for request in requests:
            preds = pb_utils.get_input_tensor_by_name(
                request, "rec_postprocessing_input"
            ).as_numpy()

            rec_result = self.postprocess_op(preds)
            text_result = [x[0].encode() for x in rec_result]
            conf_result = [x[1] for x in rec_result]

            out_tensor_0 = pb_utils.Tensor(
                "rec_postprocessing_text", np.array(text_result)
            )
            out_tensor_1 = pb_utils.Tensor(
                "rec_postprocessing_conf", np.array(conf_result).astype(output1_dtype)
            )

            inference_response = pb_utils.InferenceResponse(
                output_tensors=[out_tensor_0, out_tensor_1]
            )
            responses.append(inference_response)

        return responses