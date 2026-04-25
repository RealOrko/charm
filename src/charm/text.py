from __future__ import annotations

import torch

_MODEL_CACHE: dict[str, object] = {}


def _load(name: str):
    from sentence_transformers import SentenceTransformer

    if name not in _MODEL_CACHE:
        m = SentenceTransformer(name)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        _MODEL_CACHE[name] = m
    return _MODEL_CACHE[name]


@torch.no_grad()
def encode_channel_descriptions(
    descriptions: list[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    enc = _load(model_name).to(device)
    emb = enc.encode(descriptions, convert_to_tensor=True, normalize_embeddings=True)
    # Sentence-transformers encodes under inference_mode; clone to a regular tensor
    # so downstream modules can use it in autograd graphs (hypernet kernels etc.).
    return emb.detach().clone().to(device)
