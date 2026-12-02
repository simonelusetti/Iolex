"""PyTorch models and tensorized primitives: word ops, frozen encoders, selector, and NER tagger."""
from __future__ import annotations

import contextlib
from collections.abc import Sequence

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
ENCODER_DISPLAY = {"sbert": "SBERT", "e5": "E5", "pythia": "Pythia-410M"}


def canonical_family(family: str) -> str:
    return ALIASES[family.lower()]


def resolve_tokenizer(family: str) -> AutoTokenizer:
    fam = canonical_family(family)
    name = "bert-base-uncased" if fam in ("sbert", "e5") else DEFAULT_MODELS["pythia"]
    tok = AutoTokenizer.from_pretrained(name, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.bos_token or tok.unk_token
    tok.padding_side = "right"
    return tok


# ---------------------------------------------------------------------------
# Tensorized word-level primitives
# ---------------------------------------------------------------------------

def first_subword_mask(word_ids: torch.Tensor) -> torch.Tensor:
    """[B, L] bool: True at the first subword of each word (word_ids == -1 for non-words)."""
    prev = torch.cat([torch.full_like(word_ids[:, :1], -1), word_ids[:, :-1]], dim=1)
    return (word_ids >= 0) & (word_ids != prev)


def word_slots(word_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Return (slot [B, L], is_word [B, L], n_words [B], max_words W)."""
    first = first_subword_mask(word_ids)
    n_words = first.sum(dim=1)
    w = int(n_words.max().item()) if n_words.numel() else 0
    return (first.cumsum(dim=1) - 1).clamp(min=0), word_ids >= 0, n_words, w


def word_valid(word_ids: torch.Tensor) -> torch.Tensor:
    """[B, W] float: 1.0 for valid word slots, 0.0 for padding."""
    _, _, n_words, w = word_slots(word_ids)
    return (torch.arange(max(w, 1), device=word_ids.device)[None] < n_words[:, None]).float()


def gather_word_mean(x: torch.Tensor, word_ids: torch.Tensor) -> torch.Tensor:
    """[B, L, D] subword states -> [B, W, D] mean over each word's subwords."""
    b, l, d = x.shape
    slot, is_word, _, w = word_slots(word_ids)
    w = max(w, 1)
    keep = is_word.unsqueeze(-1).to(x.dtype)
    total = x.new_zeros(b, w, d).scatter_add_(1, slot.unsqueeze(-1).expand(b, l, d), x * keep)
    count = x.new_zeros(b, w, 1).scatter_add_(1, slot.unsqueeze(-1), keep)
    return total / count.clamp(min=1.0)


def scatter_words_to_tokens(word_vals: torch.Tensor, word_ids: torch.Tensor) -> torch.Tensor:
    """[..., B, W] word values -> [..., B, L] broadcast across subwords (0 on non-words)."""
    slot, is_word, _, _ = word_slots(word_ids)
    if word_vals.ndim == 2:
        return word_vals.gather(1, slot) * is_word.to(word_vals.dtype)
    r = word_vals.shape[0]
    return word_vals.gather(2, slot[None].expand(r, -1, -1)) * is_word[None].to(word_vals.dtype)


def protect_last_word(word_ids: torch.Tensor) -> torch.Tensor:
    """Mark every piece of each sequence's last word as non-word (-1) so it stays unmasked."""
    is_word = word_ids >= 0
    if not is_word.any():
        return word_ids
    pos = torch.arange(word_ids.shape[1], device=word_ids.device).expand_as(word_ids)
    last_pos = torch.where(is_word, pos, -1).max(dim=1).values
    last_wid = word_ids.gather(1, last_pos.clamp(min=0)[:, None])
    return torch.where((last_pos >= 0)[:, None] & is_word & (word_ids == last_wid), -1, word_ids)


# ---------------------------------------------------------------------------
# Frozen encoder backbones with differentiable attention masks
# ---------------------------------------------------------------------------

def _sdpa_ctx(device: torch.device):
    return sdpa_kernel([SDPBackend.MATH]) if (device.type == "cuda" and torch.is_grad_enabled()) else contextlib.nullcontext()


def bert_layers(
    model: nn.Module,
    input_ids: torch.Tensor | None,
    attention_mask: torch.Tensor,
    start: int = 0,
    end: int | None = None,
    hidden: torch.Tensor | None = None,
) -> torch.Tensor:
    h = model.embeddings(input_ids) if hidden is None else hidden
    bias = torch.log(attention_mask[:, None, None, :].type_as(h).clamp(min=1e-9))
    for layer in model.encoder.layer[start:end]:
        a = layer.attention.self
        b, t, _ = h.shape
        q, k, v = (f(h).view(b, t, a.num_attention_heads, a.attention_head_size).transpose(1, 2) for f in (a.query, a.key, a.value))
        with _sdpa_ctx(h.device):
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        attn_out = layer.attention.output(ctx.transpose(1, 2).contiguous().view(b, t, a.all_head_size), h)
        h = layer.output(layer.intermediate(attn_out), attn_out)
    return h


def gpt_neox_layers(model: nn.Module, h: torch.Tensor, attention_mask: torch.Tensor, pos: torch.Tensor, layers) -> torch.Tensor:
    b, t, _ = h.shape
    cos, sin = model.rotary_emb(h, pos)
    causal = torch.full((t, t), float("-inf"), device=h.device, dtype=h.dtype).triu(1)
    bias = causal[None, None] + torch.log(attention_mask.clamp(1e-9, 1.0)).type_as(h)[:, None, None, :]
    for layer in layers:
        a = layer.attention
        qkv = a.query_key_value(layer.input_layernorm(h)).view(b, t, -1, 3 * a.head_size).transpose(1, 2)
        q, k, v = qkv.chunk(3, dim=-1)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        with _sdpa_ctx(h.device):
            ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=a.scaling)
        attn_out = layer.post_attention_dropout(a.dense(ctx.transpose(1, 2).reshape(b, t, -1)))
        if layer.use_parallel_residual:
            h = layer.post_mlp_dropout(layer.mlp(layer.post_attention_layernorm(h))) + attn_out + h
        else:
            attn_out = attn_out + h
            h = layer.post_mlp_dropout(layer.mlp(layer.post_attention_layernorm(attn_out))) + attn_out
    return h


def masked_pool(token_emb: torch.Tensor, pool_mask: torch.Tensor, strategy: str, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
    if strategy == "mean":
        m = pool_mask.unsqueeze(-1).type_as(token_emb)
        return (token_emb * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
    if strategy == "last":
        real = (valid_mask if valid_mask is not None else pool_mask) > 0
        pos = torch.arange(token_emb.shape[1], device=token_emb.device)
        idx = (real.long() * (pos + 1)).max(dim=1).values - 1
        pooled = token_emb[torch.arange(token_emb.shape[0], device=token_emb.device), idx.clamp(min=0)]
        return torch.where(real.any(dim=1, keepdim=True), pooled, torch.zeros_like(pooled))
    raise ValueError(f"Unsupported pooling: {strategy!r}")


class SentenceEncoder(nn.Module):
    def __init__(self, family: str, model_name: str, pooling: str) -> None:
        super().__init__()
        self.family, self.model_name, self.pooling = family, model_name, pooling
        if family == "sbert":
            self.backbone = SentenceTransformer(model_name)[0].auto_model
        else:
            self.backbone = AutoModel.from_pretrained(model_name)
        self.backbone.eval().requires_grad_(False)
        self.hidden_size = int(self.backbone.config.hidden_size)

    def token_embeddings(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.family == "pythia":
            h = self.backbone.emb_dropout(self.backbone.embed_in(input_ids))
            pos = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
            return self.backbone.final_layer_norm(gpt_neox_layers(self.backbone, h, attention_mask, pos, self.backbone.layers))
        return bert_layers(self.backbone, input_ids, attention_mask)

    def pool(self, token_emb: torch.Tensor, pool_mask: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        return masked_pool(token_emb, pool_mask, self.pooling, valid_mask)

    def embed(self, input_ids: torch.Tensor, attn_mask: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        m = attn_mask if mask is None else mask
        return F.normalize(self.pool(self.token_embeddings(input_ids, m), m, valid_mask=attn_mask), dim=-1)

    def next_token_logits(self, state: torch.Tensor) -> torch.Tensor:
        head = self.__dict__.get("_lm_head")
        if head is None:
            head = AutoModelForCausalLM.from_pretrained(self.model_name).embed_out.eval().requires_grad_(False)
            self.__dict__["_lm_head"] = head
        if next(head.parameters()).device != state.device:
            head.to(state.device)
        return head(state)


def build_encoder(family: str, model_name: str | None = None, pooling: str | None = None, device: str = "cuda") -> tuple[SentenceEncoder, AutoTokenizer]:
    fam = canonical_family(family)
    enc = SentenceEncoder(fam, model_name or DEFAULT_MODELS[fam], pooling or DEFAULT_POOLING[fam]).to(device).eval()
    return enc, resolve_tokenizer(fam)


# ---------------------------------------------------------------------------
# Differentiable Selector & Downstream NER Tagger
# ---------------------------------------------------------------------------

class SelectorMLP(nn.Module):
    def __init__(self, d_model: int, hidden: int, dropout: float = 0.1, condition_on_rho: bool = True) -> None:
        super().__init__()
        self.condition_on_rho = condition_on_rho
        in_dim = d_model + 1 if condition_on_rho else d_model
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, emb: torch.Tensor, rho: torch.Tensor | None = None) -> torch.Tensor:
        x = torch.cat([emb, rho[:, None, None].to(emb).expand(emb.shape[0], emb.shape[1], 1)], dim=-1) if self.condition_on_rho else emb
        return self.net(x).squeeze(-1)


def soft_rank(scores: torch.Tensor, mask: torch.Tensor, tau: float) -> torch.Tensor:
    """r_t = 1 + sum_{i != t} sigma((s_hat_i - s_hat_t) / tau) with per-sentence standardized scores."""
    mask = mask.float()
    scores = scores.masked_fill(mask == 0, 0.0)
    denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean = (scores * mask).sum(dim=1, keepdim=True) / denom
    s_hat = (scores - mean) / torch.sqrt((((scores - mean) ** 2) * mask).sum(dim=1, keepdim=True) / denom + 1e-6)
    p = torch.sigmoid((s_hat.unsqueeze(1) - s_hat.unsqueeze(2)) / tau) * (mask.unsqueeze(1) * mask.unsqueeze(2))
    return (1.0 + p.sum(dim=2) - 0.5).masked_fill(mask == 0, 1e9)


class RationaleSelectorModel(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        sent_encoder: SentenceEncoder,
        *,
        hidden: int | None = None,
        dropout: float = 0.1,
        condition_on_rho: bool = True,
        tau_rank: float = 0.05,
        tau_gate: float = 0.2,
        objective: str = "cosine",
        keep_nonword: bool = False,
        keep_last: bool = False,
    ) -> None:
        super().__init__()
        self.selector = SelectorMLP(embedding_dim, hidden or (4 * embedding_dim // 3), dropout, condition_on_rho)
        self.sent_encoder = sent_encoder
        self.condition_on_rho = condition_on_rho
        self.tau_rank, self.tau_gate = tau_rank, tau_gate
        self.objective = objective
        self.keep_nonword, self.keep_last = keep_nonword, keep_last
        self.keep_special = False

    def selectable_word_ids(self, word_ids: torch.Tensor) -> torch.Tensor:
        return protect_last_word(word_ids) if self.keep_last else word_ids

    def word_gates(self, embeddings: torch.Tensor, word_ids: torch.Tensor, rhos: Sequence[float]) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (soft_word_mask z [R, B, W], hard_word_mask g [R, B, W]) over selectable words."""
        wids = self.selectable_word_ids(word_ids)
        valid = word_valid(wids)
        emb = gather_word_mean(embeddings.float(), wids) * valid.unsqueeze(-1)
        r, (b, w) = len(rhos), valid.shape
        rhos_t = torch.tensor(list(rhos), device=embeddings.device, dtype=torch.float32)

        if self.condition_on_rho:
            scores = self.selector(
                emb[None].expand(r, b, w, -1).reshape(r * b, w, -1),
                rhos_t[:, None].expand(r, b).reshape(r * b),
            )
            ranks = soft_rank(scores, valid[None].expand(r, b, w).reshape(r * b, w), self.tau_rank).view(r, b, w)
        else:
            ranks = soft_rank(self.selector(emb), valid, self.tau_rank).unsqueeze(0).expand(r, -1, -1)

        n = valid.sum(dim=1).float()
        k = torch.where(n[None] > 0, (rhos_t[:, None] * n[None]).round().long().clamp(min=1), 0)

        raw = torch.sigmoid((k.float()[:, :, None] - ranks) / self.tau_gate) * valid[None]
        z_word = raw / raw.sum(dim=-1, keepdim=True).clamp(min=1e-8) * k.float()[:, :, None]

        order = ranks.masked_fill(valid[None] == 0, float("inf")).argsort(dim=2)
        keep = (torch.arange(w, device=ranks.device)[None, None] < k[:, :, None]).float()
        g_word = torch.zeros(r, b, w, device=ranks.device).scatter_(2, order, keep)
        return z_word, g_word

    @torch.no_grad()
    def select_words(self, embeddings: torch.Tensor, word_ids: torch.Tensor, rhos: Sequence[float], mask: str = "hard") -> torch.Tensor:
        z_w, g_w = self.word_gates(embeddings, word_ids, rhos)
        return z_w if mask == "soft" else g_w

    def to_token_mask(self, word_mask: torch.Tensor, word_ids: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        wids = self.selectable_word_ids(word_ids)
        tok = scatter_words_to_tokens(word_mask, wids)
        if self.keep_nonword or self.keep_last:
            tok = tok.masked_fill(((attn > 0) & (wids < 0))[None], 1.0)
        return tok * attn.float()[None]

    def forward(self, ids: torch.Tensor, embeddings: torch.Tensor, attn: torch.Tensor, word_ids: torch.Tensor, rhos: Sequence[float]) -> torch.Tensor:
        attn_f = attn.float()
        with torch.no_grad():
            full_rep = self.sent_encoder.pool(embeddings, attn_f, valid_mask=attn_f)

        z_word, _ = self.word_gates(embeddings, word_ids, rhos)
        z = self.to_token_mask(z_word, word_ids, attn_f)
        r, b, l = z.shape
        z_rep = z.reshape(r * b, l)
        tok = self.sent_encoder.token_embeddings(ids[None].expand(r, b, l).reshape(r * b, l), z_rep)
        pred_rep = self.sent_encoder.pool(tok, z_rep, valid_mask=attn_f[None].expand(r, b, l).reshape(r * b, l)).view(r, b, -1)

        if self.objective == "next_token_kl":
            lp_full = torch.log_softmax(self.sent_encoder.next_token_logits(full_rep).float(), dim=-1)
            lp_pred = torch.log_softmax(self.sent_encoder.next_token_logits(pred_rep).float(), dim=-1)
            return (lp_full.exp()[None] * (lp_full[None] - lp_pred)).sum(dim=-1).mean()
        return (1.0 - F.cosine_similarity(pred_rep, full_rep[None].expand(r, b, -1), dim=-1)).mean()


def build_selector(cfg, encoder: SentenceEncoder, device: str) -> RationaleSelectorModel:
    fam = encoder.family
    m = RationaleSelectorModel(
        encoder.hidden_size,
        encoder,
        hidden=cfg.selector.hidden,
        dropout=float(cfg.selector.dropout),
        condition_on_rho=bool(cfg.selector.condition_on_rho),
        tau_rank=float(cfg.selector.tau_rank),
        tau_gate=float(cfg.selector.tau_gate),
        objective=str(cfg.train.objective),
        keep_nonword=bool(cfg.selector.keep_nonword if cfg.selector.keep_nonword is not None else fam == "e5"),
        keep_last=bool(cfg.selector.keep_last if cfg.selector.keep_last is not None else fam == "pythia"),
    ).to(device)
    m.keep_special = bool(cfg.selector.keep_special)
    return m


class MLPTagger(nn.Module):
    def __init__(self, d_model: int, num_tags: int, hidden: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, num_tags))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
