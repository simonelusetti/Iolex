"""Selector training loop saving only config, best weights, and raw word selections (hard & soft)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from .data import PAD_TAG, load_tokenized_dataset, make_dataloaders
from .encoders import SentenceEncoder, build_encoder, canonical_family
from .selector import RationaleSelectorModel, build_selector
from .words import first_subword_mask


def selector_dir(cfg, dataset: str | None = None, family: str | None = None, seed: int | None = None, tag: str | None = None) -> Path:
    ds = dataset or str(cfg.data.dataset)
    fam = canonical_family(family or str(cfg.encoder.family))
    s = int(cfg.runtime.seed if seed is None else seed)
    t = str(cfg.train.tag if tag is None else tag)
    return Path(cfg.paths.output_dir) / "selectors" / ds / fam / t / f"seed_{s}"


def load_trained_selector(run_dir: Path, encoder: SentenceEncoder, device: str) -> RationaleSelectorModel:
    ckpt = run_dir / "selector.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"No selector checkpoint found at {ckpt}")
    cfg = OmegaConf.load(run_dir / "config.yaml")
    model = build_selector(cfg, encoder, device)
    model.keep_special = bool(cfg.selector.keep_special)
    model.selector.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)["selector"])
    return model.eval()


@torch.no_grad()
def _eval_loss(model: RationaleSelectorModel, loader, rhos: list[float], device: str) -> float:
    model.eval()
    total, n = 0.0, 0
    for batch in loader:
        ids = batch["ids"].to(device, non_blocking=True)
        attn = batch["attn_mask"].to(device, non_blocking=True)
        wids = batch["word_ids"].to(device, non_blocking=True)
        emb = model.sent_encoder.token_embeddings(ids, attn)
        _, _, loss = model(ids, emb, attn, wids, rhos)
        total += loss.item() * ids.size(0)
        n += ids.size(0)
    return total / max(1, n)


@torch.no_grad()
def _collect_selections(model: RationaleSelectorModel, loader, rhos: list[float], device: str, has_labels: bool) -> dict[str, np.ndarray]:
    """Record hard and soft word-level selections on selectable words over the test split."""
    model.eval()
    label_to_idx: dict[str, int] = {}
    all_labels, all_sids = [], []
    all_hard = [[] for _ in rhos]
    all_soft = [[] for _ in rhos]
    next_sid = 0

    for batch in tqdm(loader, desc="Saving selections", leave=False):
        ids = batch["ids"].to(device, non_blocking=True)
        attn = batch["attn_mask"].to(device, non_blocking=True)
        wids = batch["word_ids"].to(device, non_blocking=True)
        emb = model.sent_encoder.token_embeddings(ids, attn)

        ranks, valid, k = model.word_ranks(emb, wids, rhos)
        z_tok = model.to_token_mask(model._soft_gate(ranks, valid, k), wids, attn.float()).cpu().numpy()
        g_tok = (model.to_token_mask(model._hard_topk(ranks, valid, k), wids, attn.float()).cpu().numpy() > 0.5)

        # Selectable words only (first subword per word; excludes padding, specials,
        # E5 "query: " prefix, and Pythia's protected last word).
        sel_wids = model.selectable_word_ids(wids)
        valid_tok = (attn.bool() & first_subword_mask(sel_wids)).cpu().numpy()
        batch_labels = batch.get("labels")

        for b in range(ids.size(0)):
            cols = np.flatnonzero(valid_tok[b])
            if has_labels:
                seq_lbl = batch_labels[b]
                cols = [c for c in cols if seq_lbl[c] != PAD_TAG]
            if len(cols) == 0:
                continue
            if has_labels:
                all_labels.append(np.array([label_to_idx.setdefault(seq_lbl[c], len(label_to_idx)) for c in cols], dtype=np.int16))
            all_sids.append(np.full(len(cols), next_sid, dtype=np.int32))
            for r in range(len(rhos)):
                all_hard[r].append(g_tok[r, b, cols].astype(np.uint8))
                all_soft[r].append(z_tok[r, b, cols].astype(np.float16))
            next_sid += 1

    payload: dict[str, np.ndarray] = {
        "rhos": np.asarray(rhos, dtype=np.float32),
        "sentence_id": np.concatenate(all_sids),
        "hard": np.stack([np.concatenate(h) for h in all_hard]),
        "soft": np.stack([np.concatenate(s) for s in all_soft]),
    }
    if has_labels:
        names = [lbl for lbl, _ in sorted(label_to_idx.items(), key=lambda kv: kv[1])]
        payload["label"] = np.concatenate(all_labels)
        payload["label_names"] = np.asarray(names, dtype="U")
    return payload


def train_selector(cfg) -> Path:
    device = str(cfg.runtime.device)
    torch.manual_seed(int(cfg.runtime.seed))

    encoder, tokenizer = build_encoder(cfg.encoder.family, cfg.encoder.name, cfg.encoder.pooling, device=device)
    ds = load_tokenized_dataset(
        str(cfg.data.dataset),
        encoder.family,
        tokenizer,
        cfg.paths.cache_dir,
        max_length=int(cfg.data.max_length),
        keep_special=bool(cfg.selector.keep_special),
        rebuild=bool(cfg.data.rebuild),
    )
    train_dl, test_dl = make_dataloaders(
        ds, int(cfg.train.batch_size), int(cfg.train.num_workers), bool(cfg.data.shuffle), device,
    )

    model = build_selector(cfg, encoder, device)
    opt = torch.optim.AdamW(
        model.selector.parameters(),
        lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.weight_decay),
        betas=tuple(cfg.train.betas),
    )

    lo, hi, steps = cfg.train.sweep_range
    rhos = [round(float(x), 4) for x in np.linspace(lo, hi, int(steps))]
    rhos_per_step = min(int(cfg.train.rhos_per_step), len(rhos))

    out_dir = selector_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "config.yaml")

    best_loss = float("inf")
    epochs = int(cfg.train.epochs)

    for epoch in range(1, epochs + 1):
        model.selector.train()
        encoder.eval()
        train_loss, seen = 0.0, 0

        for batch in tqdm(train_dl, desc=f"Epoch {epoch}/{epochs}", leave=False):
            ids = batch["ids"].to(device, non_blocking=True)
            attn = batch["attn_mask"].to(device, non_blocking=True)
            wids = batch["word_ids"].to(device, non_blocking=True)

            with torch.no_grad():
                emb = encoder.token_embeddings(ids, attn)

            idx = torch.randperm(len(rhos))[:rhos_per_step].tolist() if rhos_per_step < len(rhos) else range(len(rhos))
            step_rhos = [rhos[i] for i in idx]

            opt.zero_grad(set_to_none=True)
            _, _, loss = model(ids, emb, attn, wids, step_rhos)
            loss.backward()
            if cfg.train.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.selector.parameters(), float(cfg.train.grad_clip))
            opt.step()

            train_loss += loss.item() * ids.size(0)
            seen += ids.size(0)

        train_loss /= max(1, seen)
        eval_loss = _eval_loss(model, test_dl, rhos, device)
        print(f"[{cfg.data.dataset}/{encoder.family}/seed_{cfg.runtime.seed}] epoch {epoch}/{epochs} | train={train_loss:.4f} | eval={eval_loss:.4f}", flush=True)

        if math.isfinite(eval_loss) and eval_loss < best_loss:
            best_loss = eval_loss
            torch.save({"selector": model.selector.state_dict(), "epoch": epoch, "eval_loss": eval_loss}, out_dir / "selector.pt")

    if not (out_dir / "selector.pt").exists():
        torch.save({"selector": model.selector.state_dict(), "epoch": epochs}, out_dir / "selector.pt")
    else:
        model.selector.load_state_dict(torch.load(out_dir / "selector.pt", map_location=device, weights_only=True)["selector"])

    eval_rhos = [r for r in rhos if r < 1.0]
    has_labels = "labels" in ds["test"].column_names
    payload = _collect_selections(model, test_dl, eval_rhos, device, has_labels)
    np.savez_compressed(out_dir / "selections.npz", **payload)
    print(f"Saved model and selections to {out_dir}", flush=True)
    return out_dir
