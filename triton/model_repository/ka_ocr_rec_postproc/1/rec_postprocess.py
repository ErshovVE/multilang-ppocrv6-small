# copyright (c) 2020 PaddlePaddle Authors. All Rights Reserve.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Original PaddleOCR CTCLabelDecode (as used by the production deployment's
# src/nn/interfaces/onnx/rec_postprocess.py), made standalone: the ml-app
# imports (src.core.config, encrypted dictionary via cryptography.Fernet) are
# removed because they do not exist inside a Triton container; the character
# dictionary is a plain UTF-8 text file passed explicitly.

import numpy as np


class BaseRecLabelDecode:
    """Convert between text-label and text-index."""

    def __init__(self, character_dict_path, add_special_char=True):
        self.beg_str = "sos"
        self.end_str = "eos"
        self.character_str = []
        with open(character_dict_path, "rb") as fin:
            lines = fin.readlines()
            for line in lines:
                line = line.decode("utf-8").strip("\n").strip("\r\n")
                self.character_str.append(line)
        if add_special_char:
            self.character_str.append(" ")
        dict_character = self.add_special_char(self.character_str)
        self.dict = {char: i for i, char in enumerate(dict_character)}
        self.character = dict_character

    def add_special_char(self, dict_character):
        return ["blank"] + dict_character

    def get_labels(self):
        return self.character

    def encode(self, text):
        list_char_idx = []
        for char in text:
            if char not in self.dict:
                from logging import warning

                warning("{} is not in dictionary, ignore it".format(char))
                continue
            list_char_idx.append(self.dict[char])
        return list_char_idx

    def decode(self, text_index, text_prob=None, is_remove_duplicate=False):
        """Convert text-index sequence to text with mean confidence."""
        result_list = []
        for batch_idx in range(len(text_index)):
            selection = np.ones(len(text_index[batch_idx]), dtype=bool)
            selection[1:] = text_index[batch_idx][1:] != text_index[batch_idx][:-1]
            selection &= text_index[batch_idx][:] != 0  # ctc blank
            char_list = [
                self.character[text_id] for text_id in text_index[batch_idx][selection]
            ]
            if text_prob is not None:
                conf_list = text_prob[batch_idx][selection]
            else:
                conf_list = [1] * len(selection)
            if len(conf_list) == 0:
                conf_list = [0]
            result_list.append(["".join(char_list), np.mean(conf_list).tolist()])
        return result_list


class CTCLabelDecode(BaseRecLabelDecode):
    """Convert between text-index and text for CTC models."""

    def __call__(self, preds):
        preds_idx = preds.argmax(axis=2)
        preds_prob = preds.max(axis=2)
        return self.decode(preds_idx, preds_prob, is_remove_duplicate=False)