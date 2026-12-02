"""Label-free budget-conditioned token selector with differentiable soft ranking."""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoders import SentenceEncoder
from .words import gather_word_mean, protect_last_word, scatter_word_to_tokens, word_valid


class SelectorMLP(nn.Module):
    def __init__(self, d_model: int, hidden: int, dropout: float = 0.1, condition_on_rho: bool = True) -> None:
        super().__init__()
        self.condition_on_rho = condition_on_rho
        in_dim = d_model + 1 if condition_on_rho else d_model
        self.ln = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, emb: torch.Tensor, rho: torch.Tensor | None = None) -> torch.Tensor:
        if self.condition_on_rho:
            rho_feat = rho[:, None, None].to(emb).expand(emb.shape[0], emb.shape[1], 1)
            x = torch.cat([emb, rho_feat], dim=-1)
        else:
            x = emb
        return self.fc2(self.drop(F.gelu(self.fc1(self.ln(x))))).squeeze(-1)


def soft_rank(scores: torch.Tensor, mask: torch.Tensor, tau: float) -> torch.Tensor:
    """Differentiable rank r_t = 1 + sum_{i != t} sigma((s_hat_i - s_hat_t) / tau)."""
    mask = mask.float()
    scores = scores.masked_fill(mask == 0, 0.0)
    denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean = (scores * mask).sum(dim=1, keepdim=True) / denom
    var = (((scores - mean) ** 2) * mask).sum(dim=1, keepdim=True) / denom
    s_hat = (scores - mean) / torch.sqrt(var + 1e-6)

    diff = s_hat.unsqueeze(2) - s_hat.unsqueeze(1)
    p = torch.sigmoid((-diff) / tau) * (mask.unsqueeze(1) * mask.unsqueeze(2))
    r = 1.0 + p.sum(dim=2) - 0.5  # cancels self-term sigma(0) = 0.5
    return r.masked_fill(mask == 0, 1e9)


def _budget_k(rhos: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    n = valid.sum(dim=1).float()
    k = (rhos[:, None] * n[None]).round().long()
    return torch.where(n[None] > 0, k.clamp(min=1), 0)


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
        self.selector = SelectorMLP(
            embedding_dim,
            hidden or (4 * embedding_dim // 3),
            dropout=dropout,
            condition_on_rho=condition_on_rho,
        )
        self.sent_encoder = sent_encoder
        self.condition_on_rho = condition_on_rho
        self.tau_rank = tau_rank
        self.tau_gate = tau_gate
        self.objective = objective
        self.keep_nonword = keep_nonword
        self.keep_last = keep_last

    def selectable_word_ids(self, word_ids: torch.Tensor) -> torch.Tensor:
        return protect_last_word(word_ids) if self.keep_last else word_ids

    def word_ranks(self, embeddings: torch.Tensor, word_ids: torch.Tensor, rhos: Sequence[float]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute soft ranks [R, B, W], valid mask [B, W], and budgets k [R, B]."""
        wids = self.selectable_word_ids(word_ids)
        word_emb = gather_word_mean(embeddings.float(), wids)
        valid = word_valid(wids)
        b, w = valid.shape
        r = len(rhos)
        rhos_t = torch.tensor(list(rhos), device=embeddings.device, dtype=torch.float32)

        emb = word_emb * valid.unsqueeze(-1)
        if self.condition_on_rho:
            emb_rep = emb[None].expand(r, b, w, -1).reshape(r * b, w, -1)
            valid_rep = valid[None].expand(r, b, w).reshape(r * b, w)
            rho_rep = rhos_t[:, None].expand(r, b).reshape(r * b)
            scores = self.selector(emb_rep, rho_rep).masked_fill(valid_rep == 0, 0.0)
            ranks = soft_rank(scores, valid_rep, self.tau_rank).view(r, b, w)
        else:
            scores = self.selector(emb).masked_fill(valid == 0, 0.0)
            ranks = soft_rank(scores, valid, self.tau_rank).unsqueeze(0).expand(r, -1, -1)

        return ranks, valid, _budget_k(rhos_t, valid)

    def _soft_gate(self, ranks: torch.Tensor, valid: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        raw = torch.sigmoid((k.float()[:, :, None] - ranks) / self.tau_gate) * valid[None]
        return raw / raw.sum(dim=-1, keepdim=True).clamp(min=1e-8) * k.float()[:, :, None]

    def _hard_topk(self, ranks: torch.Tensor, valid: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        r, b, w = ranks.shape
        order = ranks.masked_fill(valid[None] == 0, float("inf")).argsort(dim=2)
        keep = (torch.arange(w, device=ranks.device)[None, None] < k[:, :, None]).float()
        return torch.zeros(r, b, w, device=ranks.device).scatter_(2, order, keep)

    @torch.no_grad()
    def select_words(self, embeddings: torch.Tensor, word_ids: torch.Tensor, rhos: Sequence[float], mask: str = "hard") -> torch.Tensor:
        """Return [R, B, W] word mask (hard top-k or soft gate z)."""
        ranks, valid, k = self.word_ranks(embeddings, word_ids, rhos)
        return self._soft_gate(ranks, valid, k) if mask == "soft" else self._hard_topk(ranks, valid, k)

    def to_token_mask(self, word_mask: torch.Tensor, word_ids: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        """Broadcast [R, B, W] word decisions to [R, B, L] attention masks, preserving non-words if configured."""
        wids = self.selectable_word_ids(word_ids)
        tok_mask = torch.stack([scatter_word_to_tokens(word_mask[r], wids) for r in range(word_mask.shape[0])])
        if self.keep_nonword or self.keep_last:
            nonword = (attn > 0) & (wids < 0)
            tok_mask = tok_mask.masked_fill(nonword[None], 1.0)
        return tok_mask * attn.float()[None]

    def forward(
        self,
        ids: torch.Tensor,
        embeddings: torch.Tensor,
        attn: torch.Tensor,
        word_ids: torch.Tensor,
        rhos: Sequence[float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_f = attn.float()
        with torch.no_grad():
            full_rep = self.sent_encoder.pool_full(embeddings, attn_f)

        ranks, valid, k = self.word_ranks(embeddings, word_ids, rhos)
        z = self.to_token_mask(self._soft_gate(ranks, valid, k), word_ids, attn_f)
        g = self.to_token_mask(self._hard_topk(ranks, valid, k), word_ids, attn_f)

        r, b, l = z.shape
        ids_rep = ids[None].expand(r, b, l).reshape(r * b, l)
        valid_rep = attn_f[None].expand(r, b, l).reshape(r * b, l)
        z_rep = z.reshape(r * b, l)

        tok = self.sent_encoder.token_embeddings(ids_rep, z_rep)
        pred_rep = self.sent_encoder.pool(tok, z_rep, valid_mask=valid_rep).view(r, b, -1)

        if self.objective == "next_token_kl":
            lp_full = torch.log_softmax(self.sent_encoder.next_token_logits(full_rep).float(), dim=-1)
            lp_pred = torch.log_softmax(self.sent_encoder.next_token_logits(pred_rep).float(), dim=-1)
            loss = (lp_full.exp()[None] * (lp_full[None] - lp_pred)).sum(dim=-1).mean()
        else:
            loss = (1.0 - F.cosine_similarity(pred_rep, full_rep[None].expand(r, b, -1), dim=-1)).mean()

        return z, g, loss


def build_selector(cfg, encoder: SentenceEncoder, device: str) -> RationaleSelectorModel:
    fam = encoder.family
    keep_nonword = cfg.selector.keep_nonword if cfg.selector.keep_nonword is not None else (fam == "e5")
    keep_last = cfg.selector.keep_last if cfg.selector.keep_last is not None else (fam == "pythia")
    return RationaleSelectorModel(
        encoder.hidden_size,
        encoder,
        hidden=cfg.selector.hidden,
        dropout=float(cfg.selector.dropout),
        condition_on_rho=bool(cfg.selector.condition_on_rho),
        tau_rank=float(cfg.selector.tau_rank),
        tau_gate=float(cfg.selector.tau_gate),
        objective=str(cfg.train.objective),
        keep_nonword=bool(keep_nonword),
        keep_last=bool(keep_last),
    ).to(device)
