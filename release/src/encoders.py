"""Frozen encoder backbones (SBERT, E5, Pythia-410M) with differentiable attention masks."""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb

ALIASES = {"sbert": "sbert", "e5": "e5", "pythia": "pythia", "llm": "pythia"}

DEFAULT_MODELS = {
    "sbert": "sentence-transformers/all-MiniLM-L6-v2",
    "e5": "intfloat/e5-base-v2",
    "pythia": "EleutherAI/pythia-410m",
}

DEFAULT_POOLING = {"sbert": "mean", "e5": "mean", "pythia": "last"}


def canonical_family(family: str) -> str:
    return ALIASES[family.lower()]


def resolve_pooling(family: str, pooling: str | None) -> str:
    return pooling or DEFAULT_POOLING[canonical_family(family)]


def resolve_tokenizer(family: str) -> AutoTokenizer:
    fam = canonical_family(family)
    name = "bert-base-uncased" if fam in ("sbert", "e5") else DEFAULT_MODELS["pythia"]
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.bos_token or tok.unk_token
    tok.padding_side = "right"
    return tok


def _sdpa_context(device: torch.device):
    """Use reference MATH SDPA kernel when differentiating through a broadcast attention bias on CUDA."""
    if device.type == "cuda" and torch.is_grad_enabled():
        return sdpa_kernel([SDPBackend.MATH])
    return contextlib.nullcontext()


def bert_token_embeddings(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    start_layer: int = 0,
    end_layer: int | None = None,
    hidden_states: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable BERT-stack forward supporting fractional attention_mask weights via log(mask)."""
    if hidden_states is None:
        hidden_states = model.embeddings(input_ids)
    key_bias = torch.log(attention_mask[:, None, None, :].type_as(hidden_states).clamp(min=1e-9))

    for layer in model.encoder.layer[start_layer:end_layer]:
        attn = layer.attention.self
        bsz, seq_len, _ = hidden_states.shape
        q = attn.query(hidden_states).view(bsz, seq_len, attn.num_attention_heads, attn.attention_head_size).transpose(1, 2)
        k = attn.key(hidden_states).view(bsz, seq_len, attn.num_attention_heads, attn.attention_head_size).transpose(1, 2)
        v = attn.value(hidden_states).view(bsz, seq_len, attn.num_attention_heads, attn.attention_head_size).transpose(1, 2)
        with _sdpa_context(hidden_states.device):
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=key_bias)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, attn.all_head_size)
        attn_out = layer.attention.output(ctx, hidden_states)
        hidden_states = layer.output(layer.intermediate(attn_out), attn_out)

    return hidden_states


def gpt_neox_layers(
    model: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
    layers,
) -> torch.Tensor:
    """Differentiable GPT-NeoX layers with causal + log(attention_mask) bias."""
    bsz, seq_len, _ = hidden_states.shape
    cos, sin = model.rotary_emb(hidden_states, position_ids)
    causal = torch.full((seq_len, seq_len), float("-inf"), device=hidden_states.device, dtype=hidden_states.dtype).triu(1)
    key_bias = torch.log(attention_mask.clamp(1e-9, 1.0)).type_as(hidden_states)
    attn_bias = causal[None, None] + key_bias[:, None, None, :]

    for layer in layers:
        attn = layer.attention
        residual = hidden_states
        qkv = attn.query_key_value(layer.input_layernorm(hidden_states))
        qkv = qkv.view(bsz, seq_len, -1, 3 * attn.head_size).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        with _sdpa_context(hidden_states.device):
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, scale=attn.scaling)
        attn_out = layer.post_attention_dropout(attn.dense(ctx.transpose(1, 2).reshape(bsz, seq_len, -1)))
        if layer.use_parallel_residual:
            mlp_out = layer.post_mlp_dropout(layer.mlp(layer.post_attention_layernorm(residual)))
            hidden_states = mlp_out + attn_out + residual
        else:
            attn_out = attn_out + residual
            hidden_states = layer.post_mlp_dropout(layer.mlp(layer.post_attention_layernorm(attn_out))) + attn_out

    return hidden_states


def gpt_token_embeddings(model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    hidden = model.emb_dropout(model.embed_in(input_ids))
    pos = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
    return model.final_layer_norm(gpt_neox_layers(model, hidden, attention_mask, pos, model.layers))


def masked_pool(
    token_emb: torch.Tensor,
    pool_mask: torch.Tensor,
    strategy: str,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pool [B, L, D] token representations into [B, D] sentence embeddings."""
    if strategy == "mean":
        mask = pool_mask.unsqueeze(-1).type_as(token_emb)
        return (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
    if strategy == "last":
        real = (valid_mask if valid_mask is not None else pool_mask) > 0
        positions = torch.arange(token_emb.shape[1], device=token_emb.device)
        last_idx = (real.long() * (positions + 1)).max(dim=1).values - 1
        pooled = token_emb[torch.arange(token_emb.shape[0], device=token_emb.device), last_idx.clamp(min=0)]
        return torch.where(real.any(dim=1, keepdim=True), pooled, torch.zeros_like(pooled))
    raise ValueError(f"Unsupported pooling strategy: {strategy!r}")


class SentenceEncoder(nn.Module):
    def __init__(self, family: str, model_name: str, pooling: str) -> None:
        super().__init__()
        self.family = family
        self.model_name = model_name
        self.pooling = pooling

        if family == "sbert":
            self.st_model = SentenceTransformer(model_name)
            self.backbone = self.st_model[0].auto_model
        else:
            self.backbone = AutoModel.from_pretrained(model_name)

        self.backbone.eval().requires_grad_(False)
        self.hidden_size = int(self.backbone.config.hidden_size)

    def token_embeddings(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.family == "pythia":
            return gpt_token_embeddings(self.backbone, input_ids, attention_mask)
        return bert_token_embeddings(self.backbone, input_ids, attention_mask)

    def pool(self, token_emb: torch.Tensor, pool_mask: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        return masked_pool(token_emb, pool_mask, self.pooling, valid_mask)

    def pool_full(self, token_emb: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        return self.pool(token_emb, attn_mask, valid_mask=attn_mask)

    def embed(self, input_ids: torch.Tensor, attn_mask: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """L2-normalized sentence embedding under optional mask."""
        m = attn_mask if mask is None else mask
        return F.normalize(self.pool(self.token_embeddings(input_ids, m), m, valid_mask=attn_mask), dim=-1)

    def next_token_logits(self, state: torch.Tensor) -> torch.Tensor:
        """Frozen Pythia LM head (loaded lazily and kept unregistered so it never enters checkpoints)."""
        head = self.__dict__.get("_lm_head")
        if head is None:
            head = AutoModelForCausalLM.from_pretrained(self.model_name).embed_out.eval()
            head.requires_grad_(False)
            self.__dict__["_lm_head"] = head
        if next(head.parameters()).device != state.device:
            head.to(state.device)
        return head(state)


def build_encoder(
    family: str,
    model_name: str | None = None,
    pooling: str | None = None,
    device: str = "cuda",
) -> tuple[SentenceEncoder, AutoTokenizer]:
    fam = canonical_family(family)
    name = model_name or DEFAULT_MODELS[fam]
    pool = resolve_pooling(fam, pooling)
    enc = SentenceEncoder(fam, name, pool).to(device).eval()
    return enc, resolve_tokenizer(fam)
