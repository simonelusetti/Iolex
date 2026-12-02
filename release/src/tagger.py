"""2-layer MLP NER tagger saving config, weights, and raw per-epoch test predictions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from tqdm import tqdm

from .data import PAD_TAG, TAG_ORDER, load_tokenized_dataset, make_dataloaders
from .encoders import build_encoder, canonical_family
from .words import first_subword_mask


def tagger_dir(cfg, dataset: str | None = None, family: str | None = None, seed: int | None = None) -> Path:
    ds = dataset or str(cfg.tagger.dataset)
    fam = canonical_family(family or str(cfg.encoder.family))
    s = int(cfg.runtime.seed if seed is None else seed)
    return Path(cfg.paths.output_dir) / "taggers" / ds / fam / f"seed_{s}"


def per_tag_f1(gold: np.ndarray, pred: np.ndarray, tags: list[str]) -> dict[str, float]:
    """Exact per-class token-level F1 from integer tag arrays."""
    n = len(tags)
    tp = np.bincount(gold[gold == pred], minlength=n)
    denom = np.bincount(pred, minlength=n) + np.bincount(gold, minlength=n)
    f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)
    return {tags[i]: float(f1[i]) for i in range(n)}


def gather_first_subword(
    token_emb: torch.Tensor,
    word_ids: torch.Tensor,
    label_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract first-subword embeddings and labels per word -> ([B, W, D], [B, W], [B, W])."""
    b, _, d = token_emb.shape
    mask = first_subword_mask(word_ids)
    slot = mask.cumsum(dim=1) - 1
    w = max(1, int(mask.sum(dim=1).max().item())) if mask.any() else 1

    word_emb = token_emb.new_zeros(b, w, d)
    word_mask = torch.zeros(b, w, dtype=torch.bool, device=token_emb.device)
    word_labels = label_ids.new_full((b, w), -1)

    bi, li = mask.nonzero(as_tuple=True)
    si = slot[bi, li]
    word_emb[bi, si] = token_emb[bi, li]
    word_mask[bi, si] = True
    word_labels[bi, si] = label_ids[bi, li]
    return word_emb, word_mask, word_labels


class MLPTagger(nn.Module):
    def __init__(self, d_model: int, num_tags: int, hidden: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_tags),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _batch_step(encoder, model, batch, label_to_idx: dict[str, int], device: str):
    ids = batch["ids"].to(device, non_blocking=True)
    attn = batch["attn_mask"].to(device, non_blocking=True)
    wids = batch["word_ids"].to(device, non_blocking=True)
    lids = torch.tensor(
        [[-1 if v == PAD_TAG else label_to_idx[v] for v in seq] for seq in batch["labels"]],
        dtype=torch.long,
        device=device,
    )
    with torch.no_grad():
        emb = encoder.token_embeddings(ids, attn)
    w_emb, w_mask, w_lbl = gather_first_subword(emb, wids, lids)
    logits = model(w_emb)
    targets = w_lbl.masked_fill(~w_mask, -1)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-1)
    return logits, w_mask, w_lbl, loss


@torch.no_grad()
def _predict(encoder, model, loader, label_to_idx: dict[str, int], device: str) -> tuple[list[int], list[int]]:
    model.eval()
    golds, preds = [], []
    for batch in loader:
        logits, w_mask, w_lbl, _ = _batch_step(encoder, model, batch, label_to_idx, device)
        golds.extend(w_lbl[w_mask].cpu().tolist())
        preds.extend(logits.argmax(dim=-1)[w_mask].cpu().tolist())
    return golds, preds


def train_tagger(cfg) -> Path:
    device = str(cfg.runtime.device)
    torch.manual_seed(int(cfg.runtime.seed))

    dataset = str(cfg.tagger.dataset)
    tags = TAG_ORDER[dataset]
    label_to_idx = {t: i for i, t in enumerate(tags)}

    encoder, tokenizer = build_encoder(cfg.encoder.family, cfg.encoder.name, pooling="mean", device=device)
    ds = load_tokenized_dataset(
        dataset, encoder.family, tokenizer, cfg.paths.cache_dir,
        max_length=int(cfg.data.max_length), keep_special=bool(cfg.selector.keep_special), rebuild=bool(cfg.data.rebuild),
    )
    train_dl, test_dl = make_dataloaders(ds, int(cfg.tagger.batch_size), int(cfg.train.num_workers), False, device)

    model = MLPTagger(encoder.hidden_size, len(tags), int(cfg.tagger.hidden), float(cfg.tagger.dropout)).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=float(cfg.tagger.lr), weight_decay=float(cfg.tagger.weight_decay), betas=tuple(cfg.tagger.betas),
    )

    epochs = int(cfg.tagger.epochs)
    gold_ids: list[int] = []
    epoch_preds: list[list[int]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in tqdm(train_dl, desc=f"Tagger epoch {epoch}/{epochs}", leave=False):
            opt.zero_grad(set_to_none=True)
            *_, loss = _batch_step(encoder, model, batch, label_to_idx, device)
            loss.backward()
            opt.step()

        gold_ids, pred_ids = _predict(encoder, model, test_dl, label_to_idx, device)
        epoch_preds.append(pred_ids)
        f1s = per_tag_f1(np.asarray(gold_ids), np.asarray(pred_ids), tags)
        macro = float(np.mean(list(f1s.values())))
        print(f"[tagger {dataset}/{encoder.family}/seed_{cfg.runtime.seed}] epoch {epoch}/{epochs} | macro_f1={macro:.4f}", flush=True)

    out_dir = tagger_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "config.yaml")
    torch.save(model.state_dict(), out_dir / "model.pth")
    payload = {"tags": tags, "gold": gold_ids, "epochs": list(range(1, epochs + 1)), "preds": epoch_preds}
    (out_dir / "predictions.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Saved tagger weights and predictions to {out_dir}", flush=True)
    return out_dir
