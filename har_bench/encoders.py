"""Embedding encoders: local ONNX models (no API key) and any OpenAI-compatible /embeddings API."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class OnnxSpec:
    repo: str
    pooling: str  # "mean" | "cls"
    files: tuple[str, ...] = ("onnx/model.onnx",)
    query_prefix: str = ""
    passage_prefix: str = ""
    max_len: int = 512
    params_m: int = 0  # parameter count, millions (for the report)
    # Optional sentence-transformers Dense head applied after pooling: (repo, file).
    dense: tuple[str, str] | None = None


ONNX_MODELS: dict[str, OnnxSpec] = {
    "minilm-l12": OnnxSpec(
        "Xenova/paraphrase-multilingual-MiniLM-L12-v2", "mean", max_len=128, params_m=118
    ),
    "labse": OnnxSpec(
        "Xenova/LaBSE",
        "cls",
        params_m=471,
        dense=("sentence-transformers/LaBSE", "2_Dense/model.safetensors"),
    ),
    "e5-small": OnnxSpec(
        "Xenova/multilingual-e5-small",
        "mean",
        query_prefix="query: ",
        passage_prefix="passage: ",
        params_m=118,
    ),
    "e5-base": OnnxSpec(
        "Xenova/multilingual-e5-base",
        "mean",
        query_prefix="query: ",
        passage_prefix="passage: ",
        params_m=278,
    ),
    "e5-large": OnnxSpec(
        "Xenova/multilingual-e5-large",
        "mean",
        files=("onnx/model.onnx", "onnx/model.onnx_data"),
        query_prefix="query: ",
        passage_prefix="passage: ",
        params_m=560,
    ),
    "bge-m3": OnnxSpec(
        "Xenova/bge-m3", "cls", files=("onnx/model.onnx", "onnx/model.onnx_data"), params_m=568
    ),
}


def load_safetensors(path: str) -> dict[str, np.ndarray]:
    """Minimal float32 safetensors reader (avoids a torch/safetensors dependency)."""
    import struct

    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        blob = f.read()
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if meta["dtype"] != "F32":
            raise ValueError(f"unsupported dtype {meta['dtype']}")
        a, b = meta["data_offsets"]
        out[name] = np.frombuffer(blob[a:b], dtype=np.float32).reshape(meta["shape"])
    return out


def _l2(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


@dataclass
class OnnxEncoder:
    """Tokenizer + ONNX Runtime on CPU. Same math as sentence-transformers for these models."""

    spec: OnnxSpec
    batch_size: int = 16
    _session: object = field(default=None, init=False, repr=False)

    def load(self) -> OnnxEncoder:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        paths = [hf_hub_download(self.spec.repo, f) for f in self.spec.files]
        tok_path = hf_hub_download(self.spec.repo, "tokenizer.json")
        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_truncation(self.spec.max_len)
        self.tokenizer.enable_padding()
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self._session = ort.InferenceSession(paths[0], opts, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._session.get_inputs()}
        self._dense = None
        if self.spec.dense:
            w = load_safetensors(hf_hub_download(*self.spec.dense))
            self._dense = (w["linear.weight"], w["linear.bias"])
        return self

    def _run(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = self._session.run(None, feed)[0]  # last_hidden_state
        if self.spec.pooling == "cls":
            pooled = hidden[:, 0]
        else:
            m = mask[..., None].astype(hidden.dtype)
            pooled = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
        if self._dense is not None:
            weight, bias = self._dense
            pooled = np.tanh(pooled @ weight.T + bias)
        return _l2(pooled)

    def encode(self, texts: list[str], kind: str) -> np.ndarray:
        if self._session is None:
            self.load()
        prefix = self.spec.query_prefix if kind == "query" else self.spec.passage_prefix
        texts = [prefix + t for t in texts]
        out = [
            self._run(texts[i : i + self.batch_size]) for i in range(0, len(texts), self.batch_size)
        ]
        return np.vstack(out)


@dataclass(frozen=True)
class ApiSpec:
    model: str
    base_url_env: str = "EMBED_BASE_URL"
    default_base_url: str = "https://api.openai.com/v1"
    key_env: str = "EMBED_API_KEY"


API_MODELS: dict[str, ApiSpec] = {
    "openai-3-small": ApiSpec("text-embedding-3-small"),
    "openai-3-large": ApiSpec("text-embedding-3-large"),
    "gemini-embedding": ApiSpec(
        "gemini-embedding-001",
        base_url_env="GEMINI_BASE_URL",
        default_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        key_env="GEMINI_API_KEY",
    ),
}


@dataclass
class ApiEncoder:
    """OpenAI-compatible /embeddings. Skipped by the runner when its key is not set."""

    spec: ApiSpec
    batch_size: int = 64

    @property
    def available(self) -> bool:
        return bool(os.environ.get(self.spec.key_env))

    def encode(self, texts: list[str], kind: str) -> np.ndarray:
        base = os.environ.get(self.spec.base_url_env, self.spec.default_base_url).rstrip("/")
        key = os.environ[self.spec.key_env]
        out = []
        for i in range(0, len(texts), self.batch_size):
            body = json.dumps({"model": self.spec.model, "input": texts[i : i + self.batch_size]})
            req = urllib.request.Request(
                f"{base}/embeddings",
                data=body.encode(),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            )
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        data = json.load(r)["data"]
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
            out.append(np.array([d["embedding"] for d in sorted(data, key=lambda d: d["index"])]))
        return _l2(np.vstack(out))
