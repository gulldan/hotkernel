"""Load the local XLM-R checkpoint supported by the E5 inference paths."""

from pathlib import Path

import torch
from transformers import AutoModel

_WIDTH = 768
_LAYERS = 12
_HEADS = 12


def load_model(path: Path) -> torch.nn.Module:
    """Check the encoder structure before using the E5-specific attention and pooling."""
    model = AutoModel.from_pretrained(path, local_files_only=True, dtype=torch.float32).eval()
    config = model.config
    if (
        config.model_type,
        config.hidden_size,
        config.num_hidden_layers,
        config.num_attention_heads,
        config.hidden_act,
        config.pad_token_id,
    ) != ("xlm-roberta", _WIDTH, _LAYERS, _HEADS, "gelu", 1):
        msg = "Use the multilingual-e5-base checkpoint"
        raise ValueError(msg)
    return model
