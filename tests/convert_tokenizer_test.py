# -*- coding: utf-8 -*-
# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from argparse import ArgumentParser, ArgumentTypeError

import pytest
from openvino_tokenizers.cli_tools import check_tokenizer, convert_tokenizer


@pytest.mark.parametrize("raw,expected", [("1", 1), ("128", 128)])
def test_check_positive_int_accepts_positive_values(raw, expected):
    assert convert_tokenizer.check_positive_int(raw) == expected


@pytest.mark.parametrize("raw", ["0", "-1", "-42"])
def test_check_positive_int_raises_argument_type_error(raw):
    with pytest.raises(ArgumentTypeError, match=f"Value must be positive integer, got: {raw}"):
        convert_tokenizer.check_positive_int(raw)


def test_check_positive_int_raises_value_error_for_non_integer():
    with pytest.raises(ValueError):
        convert_tokenizer.check_positive_int("abc")


@pytest.mark.parametrize("raw", ["0", "-1"])
def test_convert_parser_reports_clear_max_length_error(capsys, raw):
    parser = convert_tokenizer.get_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["bert-base-uncased", "--max-length", raw])
    assert exc_info.value.code == 2
    assert f"Value must be positive integer, got: {raw}" in capsys.readouterr().err


@pytest.mark.parametrize("raw", ["0", "-1"])
def test_check_parser_reports_clear_max_length_error(capsys, raw):
    parser = ArgumentParser(prog="openvino_tokenizers check")
    check_tokenizer._configure_parser(parser)
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["bert-base-uncased", "--max-length", raw])
    assert exc_info.value.code == 2
    assert f"Value must be positive integer, got: {raw}" in capsys.readouterr().err


def test_parsers_accept_positive_max_length():
    convert_args = convert_tokenizer.get_parser().parse_args(["bert-base-uncased", "--max-length", "16"])
    assert convert_args.max_length == 16

    check_parser = ArgumentParser(prog="openvino_tokenizers check")
    check_tokenizer._configure_parser(check_parser)
    check_args = check_parser.parse_args(["bert-base-uncased", "--max-length", "32"])
    assert check_args.max_length == 32
