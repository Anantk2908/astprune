"""SweRankEmbed-Small as a node scorer (third-party baseline, added after the test runs).

SweRank (Reddy et al., ICLR 2026, arXiv 2505.07849) trains a bi-encoder to
rank the functions of a repository for an issue, with the same label rule we
use: a function the fix changed is a positive. Its small model is released as
``Salesforce/SweRankEmbed-Small`` (137M parameters, licence CC-BY-NC-4.0).

Here it replaces our trained ranker inside the same pipeline: same units, same
selector, same budgets. It is run the way the authors run it in their
evaluation script (``src/eval_beir_sbert_canonical.py`` in gangiswag/SweRank):

- query: ``"Represent this query for searching relevant code: "`` + issue text
- document: the raw code of the unit, no path or name added
- both truncated to 1,024 tokens, CLS embedding, bf16 on the GPU
- score: dot product of the raw embeddings (their sentence-transformers config
  has no normalisation layer)

The model's code comes from ``Snowflake/snowflake-arctic-embed-m-long`` and
was written for transformers 4.x. Two things are needed under transformers 5:
``safe_serialization=True`` so it finds ``model.safetensors``, and the
``get_extended_attention_mask`` helper that transformers 5 removed, put back
with the 4.x behaviour (an additive mask of shape [batch, 1, 1, length]).
It also needs ``einops``.
"""

from __future__ import annotations

import hashlib
import types

import numpy as np
import torch

from ..parse import ParsedFile

MODEL = "Salesforce/SweRankEmbed-Small"
REVISION = "745d2a06103a66d3cfa600aa52fc0d3523010daa"
# The modeling code lives in another repository. Pinned so a new upload there cannot change results.
CODE_REVISION = "92d97331f1f4b6a366c1f161354b9f3390cc219f"
QUERY_PREFIX = "Represent this query for searching relevant code: "
MAX_TOKENS = 1024


def _extended_attention_mask(self, attention_mask: torch.Tensor, input_shape=None, dtype=None) -> torch.Tensor:
    """transformers 4.x ``ModuleUtilsMixin.get_extended_attention_mask`` for a 2D padding mask."""
    dtype = dtype or next(self.parameters()).dtype
    mask = attention_mask[:, None, None, :].to(dtype)
    return (1.0 - mask) * torch.finfo(dtype).min


class SweRankNodeScorer:
    def __init__(self, model_name: str = MODEL, revision: str | None = REVISION, device: str | None = None,
                 max_tokens: int = MAX_TOKENS, batch_tokens: int = 32_000, name: str = "swerank"):
        from transformers import AutoModel, AutoTokenizer

        self.name = name
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        model = AutoModel.from_pretrained(model_name, revision=revision, trust_remote_code=True,
                                          code_revision=CODE_REVISION, add_pooling_layer=False,
                                          safe_serialization=True)
        if not hasattr(model, "get_extended_attention_mask"):
            model.get_extended_attention_mask = types.MethodType(_extended_attention_mask, model)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = model.to(self.device, dtype=dtype).eval()
        self.n_parameters = sum(p.numel() for p in self.model.parameters())
        self.max_tokens = max_tokens
        self.batch_tokens = batch_tokens
        self._cache: dict[bytes, np.ndarray] = {}
        self._cache_limit = 300_000

    @torch.no_grad()
    def embed(self, texts: list[str]) -> np.ndarray:
        """CLS embeddings, not normalised. Cached by content."""
        dim = self.model.config.n_embd if hasattr(self.model.config, "n_embd") else self.model.config.hidden_size
        out = np.zeros((len(texts), dim), dtype=np.float32)
        keys = [hashlib.blake2b(t.encode("utf-8", "replace"), digest_size=12).digest() for t in texts]
        todo: dict[bytes, list[int]] = {}
        for i, key in enumerate(keys):
            hit = self._cache.get(key)
            if hit is not None:
                out[i] = hit
            else:
                todo.setdefault(key, []).append(i)
        if not todo:
            return out
        todo_keys = list(todo)
        enc = self.tokenizer([texts[todo[k][0]] for k in todo_keys], truncation=True, max_length=self.max_tokens)
        pending = sorted(zip(todo_keys, enc["input_ids"]), key=lambda kv: len(kv[1]), reverse=True)
        if len(self._cache) + len(pending) > self._cache_limit:
            self._cache.clear()
        pad = self.tokenizer.pad_token_id or 0
        start = 0
        while start < len(pending):
            width = len(pending[start][1])
            size = max(1, min(len(pending) - start, self.batch_tokens // max(width, 1)))
            chunk = pending[start : start + size]
            ids = torch.full((len(chunk), width), pad, dtype=torch.long)
            mask = torch.zeros((len(chunk), width), dtype=torch.long)
            for row, (_, x) in enumerate(chunk):
                ids[row, : len(x)] = torch.as_tensor(x, dtype=torch.long)
                mask[row, : len(x)] = 1
            hidden = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device))[0]
            vecs = hidden[:, 0].float().cpu().numpy()
            for (key, _), vec in zip(chunk, vecs):
                self._cache[key] = vec
                for row in todo[key]:
                    out[row] = vec
            start += size
        return out

    def score(self, issue: str, files: list[ParsedFile]) -> dict[str, np.ndarray]:
        texts = [pf.text(node) for pf in files for node in pf.nodes]
        out: dict[str, np.ndarray] = {}
        if not texts:
            return {pf.path: np.zeros(0, dtype=np.float32) for pf in files}
        query = self.embed([QUERY_PREFIX + issue.strip()])[0]
        flat = self.embed(texts) @ query
        offset = 0
        for pf in files:
            out[pf.path] = flat[offset : offset + len(pf.nodes)]
            offset += len(pf.nodes)
        return out
