"""Exercise private chat preparation without downloading a tokenizer."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from unittest.mock import Mock

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_serving.py"


def test_local_chat_budget_and_references(tmp_path: Path) -> None:
    source = tmp_path / "chat.json"
    output = tmp_path / "workload.json"
    chat = [{"role": "user", "content": "Where is my order?"}]
    tools = [{"type": "function", "function": {"name": "track"}}]
    row = {
        "category": "Support",
        "id": "support",
        "tools": tools,
        "messages": chat,
        "limit": 32,
        "reference": "not for inference",
    }
    warm = {"id": "warm", "messages": [{"role": "user", "content": "Hi"}], "limit": 5}
    source.write_text(json.dumps({"warm": [warm], "queries": [row]}), encoding="utf-8")
    tokenizer = Mock(eos_token_id=7)
    tokenizer.apply_chat_template.return_value = "with template"
    tokenizer.encode.side_effect = [[1], [2] * 96] * 3
    prepare = runpy.run_path(str(_SCRIPT))["prepare"]
    with pytest.raises(ValueError, match="prompt"):
        prepare(source, output, tokenizer, 127)
    assert not output.exists()
    prepare(source, output, tokenizer, 128, eos=9)
    tokenizer.apply_chat_template.assert_called_with(
        chat, tools=tools, add_generation_prompt=True, tokenize=False
    )
    tokenizer.encode.assert_called_with("with template", add_special_tokens=False, truncation=False)
    data = json.loads(output.read_bytes())
    assert data["eos"] == 9
    assert data["queries"] == [
        {"id": "support", "category": "Support", "prompt": [2] * 96, "limit": 32}
    ]
    with pytest.raises(FileExistsError):
        prepare(source, output, tokenizer, 128)
