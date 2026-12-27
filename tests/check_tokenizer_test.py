import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import openvino
import openvino_tokenizers
import pytest
from openvino_tokenizers.cli_tools import check_tokenizer


def _make_check_args():
    return SimpleNamespace(
        repo_id="dummy/model",
        use_fast_false=False,
        trust_remote_code=False,
        subfolder="",
        no_detokenizer=False,
        use_sentencepiece_backend=False,
        use_max_padding=False,
        max_length=None,
        truncation=False,
        no_special_tokens=False,
        skip_special_tokens=True,
        skip_missing_outputs=False,
    )


def test_genai_checker_forwards_runtime_options(monkeypatch):
    encode_calls = []

    class FakeGenAITokenizer:
        def __init__(self, *_args):
            pass

        def encode(self, value, **kwargs):
            encode_calls.append(kwargs)
            size = len(value) if isinstance(value, list) else 1
            return SimpleNamespace(input_ids=SimpleNamespace(data=np.ones((size, 1), dtype=np.int64)))

        def decode(self, *_args, **_kwargs):
            return ["decoded"]

    class FakeHFTokenizer:
        def __call__(self, value, **_kwargs):
            return {"input_ids": np.ones((len(value), 1), dtype=np.int64)}

        def decode(self, *_args, **_kwargs):
            return "decoded"

    monkeypatch.setitem(sys.modules, "openvino_genai", SimpleNamespace(Tokenizer=FakeGenAITokenizer))
    monkeypatch.setattr(check_tokenizer, "ALL_TEST_STRINGS", ["sample"])

    assert check_tokenizer.step_test_genai(FakeHFTokenizer(), "unused", False, True, 32, True) == 0
    assert encode_calls == [
        {"pad_to_max_length": True, "truncation": True, "max_length": 32, "add_special_tokens": True},
        {"pad_to_max_length": True, "truncation": True, "max_length": 32, "add_special_tokens": False},
    ]


def test_run_cleans_up_temp_dir_on_conversion_failure(monkeypatch):
    created = []
    orig_mkdtemp = tempfile.mkdtemp

    def spy_mkdtemp(*args, **kwargs):
        path = orig_mkdtemp(*args, **kwargs)
        created.append(path)
        return path

    def fail_convert(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(check_tokenizer, "_has_openvino_genai", lambda: True)
    monkeypatch.setattr(check_tokenizer, "step_load_tokenizer", lambda **_kwargs: object())
    monkeypatch.setattr(check_tokenizer, "step_convert", lambda **_kwargs: (object(), object()))
    monkeypatch.setattr(tempfile, "mkdtemp", spy_mkdtemp)
    monkeypatch.setattr(openvino_tokenizers, "convert_tokenizer", fail_convert)

    with pytest.raises(SystemExit) as exc_info:
        check_tokenizer.run(_make_check_args())

    assert exc_info.value.code == 1
    assert len(created) == 1
    assert not os.path.exists(created[0])


def test_run_cleans_up_temp_dir_on_success(monkeypatch):
    created = []
    orig_mkdtemp = tempfile.mkdtemp

    def spy_mkdtemp(*args, **kwargs):
        path = orig_mkdtemp(*args, **kwargs)
        created.append(path)
        return path

    monkeypatch.setattr(check_tokenizer, "_has_openvino_genai", lambda: True)
    monkeypatch.setattr(check_tokenizer, "step_load_tokenizer", lambda **_kwargs: object())
    monkeypatch.setattr(check_tokenizer, "step_convert", lambda **_kwargs: (object(), object()))
    monkeypatch.setattr(check_tokenizer, "step_test_tokenizer", lambda **_kwargs: 0)
    monkeypatch.setattr(check_tokenizer, "step_test_genai", lambda **_kwargs: 0)
    monkeypatch.setattr(check_tokenizer, "step_test_genai_chat_history", lambda **_kwargs: 0)
    monkeypatch.setattr(check_tokenizer, "step_test_genai_advanced", lambda **_kwargs: 0)
    monkeypatch.setattr(check_tokenizer, "_is_tokenizers_backend", lambda _tok: False)
    monkeypatch.setattr(tempfile, "mkdtemp", spy_mkdtemp)
    monkeypatch.setattr(openvino_tokenizers, "convert_tokenizer", lambda *_args, **_kwargs: (object(), object()))
    monkeypatch.setattr(openvino, "save_model", lambda *_args, **_kwargs: None)

    with pytest.raises(SystemExit) as exc_info:
        check_tokenizer.run(_make_check_args())

    assert exc_info.value.code == 0
    assert len(created) == 1
    assert not os.path.exists(created[0])
