# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
import openvino as ov
import pytest
from openvino_tokenizers import convert_tokenizer
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast


VOCAB = {
    "[UNK]": 0,
    "[CLS]": 1,
    "[SEP]": 2,
    "a": 3,
    "b": 4,
    "x": 5,
    "y": 6,
    " ": 7,
    "_": 8,
    ".": 9,
}


def make_hf_tokenizer(normalizer) -> PreTrainedTokenizerFast:
    tokenizer = Tokenizer(models.WordPiece(VOCAB, unk_token="[UNK]"))
    tokenizer.normalizer = normalizer
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.BertProcessing(("[SEP]", 2), ("[CLS]", 1))
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]")


def convert(hf_tokenizer) -> ov.CompiledModel:
    return ov.Core().compile_model(convert_tokenizer(hf_tokenizer), "CPU")


@pytest.mark.parametrize("pattern", ["a.", r"\s+", "a|b"])
def test_replace_string_pattern_is_literal(pattern):
    # tokenizers matches `String` patterns literally: the metacharacters of `pattern` must not
    # be interpreted as a regular expression by the converted normalizer.
    hf_tokenizer = make_hf_tokenizer(normalizers.Replace(pattern, "_"))
    ov_tokenizer = convert(hf_tokenizer)
    for text in ["a.", "ax", "a  b", "a|b", "a b x"]:
        expected = hf_tokenizer(text)["input_ids"]
        actual = ov_tokenizer([text])["input_ids"][0].tolist()
        assert actual == expected, (pattern, text)


def test_replace_regex_pattern_is_regex():
    hf_tokenizer = make_hf_tokenizer(normalizers.Replace(Regex(r"\s+"), "_"))
    ov_tokenizer = convert(hf_tokenizer)
    for text in ["a  b", "a\tb", "ax"]:
        expected = hf_tokenizer(text)["input_ids"]
        actual = ov_tokenizer([text])["input_ids"][0].tolist()
        assert actual == expected, text
