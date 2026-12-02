"""Tensorized word-level primitives bridging subword tokens and whole words."""
from __future__ import annotations

import torch


def first_subword_mask(word_ids: torch.Tensor) -> torch.Tensor:
    """[B, L] bool: True at the first subword of each word (word_ids == -1 for non-words)."""
    valid = word_ids >= 0
    prev = torch.cat([torch.full_like(word_ids[:, :1], -1), word_ids[:, :-1]], dim=1)
    return valid & (word_ids != prev)


def word_slots(word_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Map each token position to a contiguous word slot index in [0, W)."""
    first = first_subword_mask(word_ids)
    is_word = word_ids >= 0
    slot = (first.cumsum(dim=1) - 1).clamp(min=0)
    w = int(first.sum(dim=1).max().item()) if first.numel() else 0
    return slot, is_word, w


def gather_word_mean(x: torch.Tensor, word_ids: torch.Tensor) -> torch.Tensor:
    """[B, L, D] subword states -> [B, W, D] mean over each word's subwords."""
    b, l, d = x.shape
    slot, is_word, w = word_slots(word_ids)
    w = max(w, 1)
    keep = is_word.unsqueeze(-1).to(x.dtype)
    total = x.new_zeros(b, w, d).scatter_add_(1, slot.unsqueeze(-1).expand(b, l, d), x * keep)
    count = x.new_zeros(b, w, 1).scatter_add_(1, slot.unsqueeze(-1), keep)
    return total / count.clamp(min=1.0)


def word_valid(word_ids: torch.Tensor) -> torch.Tensor:
    """[B, W] float: 1.0 for real word slots, 0.0 for padding."""
    slot, is_word, w = word_slots(word_ids)
    count = torch.zeros(word_ids.shape[0], max(w, 1), device=word_ids.device)
    count.scatter_add_(1, slot, is_word.float())
    return (count > 0).float()


def scatter_word_to_tokens(word_vals: torch.Tensor, word_ids: torch.Tensor) -> torch.Tensor:
    """[B, W] word values -> [B, L] broadcast across each word's subwords (0 on non-words)."""
    slot, is_word, _ = word_slots(word_ids)
    return word_vals.gather(1, slot) * is_word.to(word_vals.dtype)


def protect_last_word(word_ids: torch.Tensor) -> torch.Tensor:
    """Mark every piece of each sequence's last word as non-word (-1) so it stays unmasked."""
    is_word = word_ids >= 0
    if not is_word.any():
        return word_ids
    pos = torch.arange(word_ids.shape[1], device=word_ids.device).expand_as(word_ids)
    last_pos = torch.where(is_word, pos, -1).max(dim=1).values
    last_wid = word_ids.gather(1, last_pos.clamp(min=0)[:, None])
    hit = (last_pos >= 0)[:, None] & is_word & (word_ids == last_wid)
    return torch.where(hit, -1, word_ids)
