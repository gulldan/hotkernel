"""Validate LFM corpus handling offline without model packages or a GPU."""

import json
import runpy
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

_ADAPTER = Path(__file__).resolve().parents[1] / "examples/lfm_generate.py"


@pytest.fixture
def adapter(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setitem(sys.modules, "torch", Mock())
    monkeypatch.setitem(sys.modules, "transformers", Mock())
    return runpy.run_path(str(_ADAPTER))


@pytest.mark.parametrize("texts", [[], ["good", " "], ["a", 42], {"text": "a"}])
def test_reject_invalid_texts(adapter: dict[str, Any], texts: object, tmp_path: Path) -> None:
    path = tmp_path / "texts.json"
    path.write_text(json.dumps(texts))
    tokenizer = Mock()
    with pytest.raises(ValueError, match="nonempty"):
        adapter["_examples"](path, tokenizer, 2)
    tokenizer.assert_not_called()


def test_split_uses_token_prefix_and_requires_a_label(
    adapter: dict[str, Any], tmp_path: Path
) -> None:
    path = tmp_path / "texts.json"
    texts = ["same prefix left", "same prefix right"]
    path.write_text(json.dumps(texts))
    tokenizer = Mock(return_value={"input_ids": [[1, 2, 3, 4], [1, 2, 5, 6]]})
    with pytest.raises(ValueError, match="distinct tokenized prompts"):
        adapter["_examples"](path, tokenizer, 2)
    with pytest.raises(ValueError, match="next token"):
        adapter["_examples"](path, tokenizer, 4)
    rows = adapter["_examples"](path, tokenizer, 3)
    tokenizer.assert_called_with(texts)
    assert [row[3] for row in rows] == [4, 6]
