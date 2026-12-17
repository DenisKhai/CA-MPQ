"""Llama 2 7B loading and an offline miniature transformer for engineering tests."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


LLAMA2_MODEL = "meta-llama/Llama-2-7b-hf"


class TinyTokenizer:
    """Lossy byte-to-ID encoder for engineering tests only; not a Llama tokenizer."""

    name_or_path = "offline-demo-byte-modulo-v1"
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    model_max_length = 1_000_000

    def __init__(self, vocab_size: int = 64):
        if vocab_size < 8:
            raise ValueError("Demo vocabulary must contain at least 8 tokens")
        self.vocab_size = int(vocab_size)

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False, **_: Any) -> list[int]:
        result = [3 + value % (self.vocab_size - 3) for value in text.encode("utf-8")]
        return [self.bos_token_id] + result + [self.eos_token_id] if add_special_tokens else result

    def __call__(
        self, text: str, add_special_tokens: bool = False, return_tensors: str | None = None, **_: Any
    ) -> dict:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors is not None and return_tensors != "pt":
            raise ValueError("Demo tokenizer supports only return_tensors='pt'")
        if return_tensors == "pt":
            values = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": values, "attention_mask": torch.ones_like(values)}
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def decode(self, tokens: Any, **_: Any) -> str:
        return " ".join(f"<tok_{int(token)}>" for token in tokens)


class TinyAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        if width % heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        self.heads = heads
        self.head_dim = width // heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, length, width = hidden.shape
        query, key, value = [
            projection(hidden).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
            for projection in (self.q_proj, self.k_proj, self.v_proj)
        ]
        attention = F.scaled_dot_product_attention(query, key, value, is_causal=True, dropout_p=0.0)
        return self.o_proj(attention.transpose(1, 2).contiguous().view(batch, length, width))


class TinyMLP(nn.Module):
    def __init__(self, width: int, intermediate: int):
        super().__init__()
        self.gate_proj = nn.Linear(width, intermediate, bias=False)
        self.up_proj = nn.Linear(width, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, width, bias=False)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class TinyBlock(nn.Module):
    def __init__(self, width: int, intermediate: int, heads: int):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(width)
        self.self_attn = TinyAttention(width, heads)
        self.post_attention_layernorm = nn.LayerNorm(width)
        self.mlp = TinyMLP(width, intermediate)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.self_attn(self.input_layernorm(hidden))
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class TinyBackbone(nn.Module):
    def __init__(
        self, vocab_size: int, width: int, intermediate: int, layers: int, heads: int, max_length: int
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, width)
        self.embed_positions = nn.Embedding(max_length, width)
        self.layers = nn.ModuleList([TinyBlock(width, intermediate, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        hidden = self.embed_tokens(input_ids) + self.embed_positions(positions)[None, :, :]
        for layer in self.layers:
            hidden = layer(hidden)
        return self.norm(hidden)


class TinyCausalLM(nn.Module):
    """Two-block default toy model with Llama-like quantizable module names.

    This is an engineering fixture, not a pretrained language model. It exercises
    every algorithm stage on CPU without network or multi-gigabyte weights.
    """

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 32,
        intermediate_size: int = 64,
        num_hidden_layers: int = 2,
        num_attention_heads: int = 4,
        max_length: int = 2048,
    ):
        super().__init__()
        if (
            min(
                vocab_size, hidden_size, intermediate_size, num_hidden_layers, num_attention_heads, max_length
            )
            < 1
        ):
            raise ValueError("All model dimensions must be positive")
        self.config = SimpleNamespace(
            model_type="offline_demo",
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            max_position_embeddings=max_length,
            use_cache=False,
        )
        self.model = TinyBackbone(
            vocab_size, hidden_size, intermediate_size, num_hidden_layers, num_attention_heads, max_length
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        **_: Any,
    ) -> SimpleNamespace:
        if input_ids.ndim != 2 or input_ids.shape[1] > self.config.max_position_embeddings:
            raise ValueError("input_ids must have shape [batch, length] within max_position_embeddings")
        if attention_mask is not None and not bool(torch.all(attention_mask == 1)):
            raise ValueError("Offline demo expects unpadded sequences; attention_mask must contain only ones")
        logits = self.lm_head(self.model(input_ids))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1))
        return SimpleNamespace(logits=logits, loss=loss)


def train_demo(
    model: TinyCausalLM,
    steps: int,
    *,
    seed: int = 42,
    seq_len: int = 32,
    batch_size: int = 16,
    learning_rate: float = 0.003,
) -> dict:
    """Train only on fresh synthetic sequences, never evaluation split tensors."""
    from .data import synthetic_tokens

    if steps < 0 or batch_size < 1 or seq_len < 1 or learning_rate <= 0:
        raise ValueError("Invalid demo training configuration")
    if seq_len > model.config.max_position_embeddings:
        raise ValueError("Training sequence length exceeds model context")
    losses = []
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.train()
    for step in range(steps):
        batch = synthetic_tokens(
            batch_size, seq_len + 1, model.config.vocab_size, seed + 1000000007 + step
        ).to(model.device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=batch[:, :-1]).logits
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    return {
        "steps": steps,
        "source": "independent synthetic counting grammar; no benchmark fine-tuning",
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "seed": seed,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
    }


def _state_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_model(config: dict) -> tuple[nn.Module, Any, dict]:
    """Load a demo or HF causal LM, with exact dtype and revision metadata.

    A top-level ``model`` mapping is accepted as well as a model-only mapping.
    HF imports are lazy, so the demo only needs PyTorch and NumPy.
    """
    settings = config.get("model", config)
    if isinstance(settings, str):
        settings = {"kind": "demo"} if settings in {"demo", "tiny", "synthetic"} else {"name": settings}
    settings = dict(settings)
    kind = str(settings.get("kind", settings.get("type", settings.get("backend", "hf")))).lower()
    if settings.get("name") in {"demo", "tiny", "synthetic"}:
        kind = "demo"
    seed = int(settings.get("seed", config.get("seed", 42)))
    requested_device = str(settings.get("device", config.get("device", "auto")))
    device = "cuda" if requested_device == "auto" and torch.cuda.is_available() else requested_device
    if device == "auto":
        device = "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; set model.device='cpu'")
    if kind in {"demo", "tiny", "synthetic", "offline"}:
        max_length = int(settings.get("max_length", settings.get("max_position_embeddings", 2048)))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = TinyCausalLM(
                vocab_size=int(settings.get("vocab_size", 64)),
                hidden_size=int(settings.get("hidden_size", 32)),
                intermediate_size=int(settings.get("intermediate_size", 64)),
                num_hidden_layers=int(settings.get("num_hidden_layers", settings.get("layers", 2))),
                num_attention_heads=int(settings.get("num_attention_heads", 4)),
                max_length=max_length,
            ).to(device=device, dtype=torch.float32)
        training = train_demo(
            model,
            int(settings.get("train_steps", 0)),
            seed=seed,
            seq_len=int(settings.get("train_seq_len", min(32, max_length))),
            batch_size=int(settings.get("train_batch_size", 16)),
            learning_rate=float(settings.get("learning_rate", 0.003)),
        )
        tokenizer = TinyTokenizer(model.config.vocab_size)
        metadata = {
            "kind": "demo",
            "name": "engineering-test-miniature-transformer",
            "pretrained": False,
            "seed": seed,
            "training": training,
            "source_revision": "offline-demo-v1",
            "state_sha256": _state_hash(model),
            "warning": "Synthetic model for unit tests only.",
        }
    elif kind in {"hf", "huggingface", "llama2", "transformers"}:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("Install the Llama 2 dependencies with pip install -e .") from error
        model_name = str(settings.get("name", settings.get("model_id", LLAMA2_MODEL)))
        revision = settings.get("revision", "main")
        dtype_name = str(settings.get("dtype", "float16" if device.startswith("cuda") else "float32"))
        dtype_names = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        if dtype_name not in dtype_names:
            raise ValueError(f"Unsupported model dtype {dtype_name!r}")
        dtype = dtype_names[dtype_name]
        # Explicit FP16 on CPU is allowed for controlled comparisons; the
        # default is FP32, which is generally the practical CPU baseline.
        cache_dir = str(Path(settings.get("cache_dir", config.get("cache_dir", ".cache/huggingface"))))
        common = {
            "revision": revision,
            "cache_dir": cache_dir,
            "local_files_only": bool(settings.get("local_files_only", False)),
            "trust_remote_code": False,
        }
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            attn_implementation=settings.get("attn_implementation", "eager"),
            **common,
        ).to(device)
        # Pin tokenizer to the same resolved repository commit when available.
        resolved_revision = getattr(model.config, "_commit_hash", None)
        tokenizer_args = dict(common)
        if resolved_revision:
            tokenizer_args["revision"] = resolved_revision
        tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_args)
        model.config.use_cache = False
        model.eval()
        metadata = {
            "kind": "hf",
            "name": model_name,
            "pretrained": True,
            "requested_revision": revision,
            "source_revision": resolved_revision or revision,
            "revision_is_immutable": bool(resolved_revision),
            "local_files_only": common["local_files_only"],
            "tokenizer_name": tokenizer.name_or_path,
            "attention_implementation": settings.get("attn_implementation", "eager"),
        }
        provenance = Path(model_name) / "download_provenance.json"
        if provenance.is_file():
            import json

            recorded = json.loads(provenance.read_text())
            metadata["download_provenance"] = recorded
            metadata["source_revision"] = recorded["revision"]
            metadata["revision_is_immutable"] = True
    else:
        raise ValueError(f"Unknown model kind {kind!r}; use demo or hf")
    metadata.update(
        device=str(next(model.parameters()).device),
        dtype=str(next(model.parameters()).dtype),
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        vocabulary_size=int(model.config.vocab_size),
        max_position_embeddings=int(model.config.max_position_embeddings),
    )
    return model, tokenizer, metadata
