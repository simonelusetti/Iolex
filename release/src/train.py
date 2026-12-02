"""Training loops for the selector and downstream NER tagger (saving weights and raw outputs only)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from tqdm import tqdm

from .data import PAD_TAG, TAG_ORDER, load_tokenized_dataset, make_dataloaders
from .models import (
    MLPTagger,
    RationaleSelectorModel,
    SentenceEncoder,
    build_encoder,
    build_selector,
    canonical_family,
    first_subword_mask,
)


def selector_dir(cfg, dataset: str | None = None, family: str | None = None, seed: int | None = None, tag: str | None = None) -> Path:
    ds = dataset or str(cfg.data.dataset)
    fam = canonical_family(family or str(cfg.encoder.family))
    s = int(cfg.runtime.seed if seed is None else seed)
    t = str(cfg.train.tag if tag is None else tag)
    return Path(cfg.paths.output_dir) / "selectors" / ds / fam / t / f"seed_{s}"


def tagger_dir(cfg, dataset: str | None = None, family: str | None = None, seed: int | None = None) -> Path:
    ds = dataset or str(cfg.tagger.dataset)
    fam = canonical_family(family or str(cfg.encoder.family))
    s = int(cfg.runtime.seed if seed is None else seed)
    return Path(cfg.paths.output_dir) / "taggers" / ds / fam / f"seed_{s}"


def load_trained_selector(run_dir: Path, encoder: SentenceEncoder, device: str) -> RationaleSelectorModel:
    ckpt = run_dir / "selector.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"No selector checkpoint found at {ckpt}")
    model = build_selector(OmegaConf.load(run_dir / "config.yaml"), encoder, device)
    model.selector.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)["selector"])
    return model.eval()


def per_tag_f1(gold: np.ndarray, pred: np.ndarray, tags: list[str]) -> dict[str, float]:
    n = len(tags)
    tp = np.bincount(gold[gold == pred], minlength=n)
    denom = np.bincount(pred, minlength=n) + np.bincount(gold, minlength=n)
    f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1), 0.0)
    return {tags[i]: float(f1[i]) for i in range(n)}


# ---------------------------------------------------------------------------
# Selector training + raw selection dump
# ---------------------------------------------------------------------------

@torch.no_grad()
def _eval_selector_loss(model: RationaleSelectorModel, loader, rhos: list[float], device: str) -> float:
    model.eval()
    total, n = 0.0, 0
    for b in loader:
        ids, attn, wids = b["ids"].to(device, non_blocking=True), b["attn_mask"].to(device, non_blocking=True), b["word_ids"].to(device, non_blocking=True)
        loss = model(ids, model.sent_encoder.token_embeddings(ids, attn), attn, wids, rhos)
        total += loss.item() * ids.size(0)
        n += ids.size(0)
    return total / max(1, n)


@torch.no_grad()
def _collect_selections(model: RationaleSelectorModel, loader, rhos: list[float], device: str, has_labels: bool) -> dict[str, np.ndarray]:
    """Save hard & soft word-level selections directly over selectable words on the test split."""
    model.eval()
    label_to_idx: dict[str, int] = {}
    all_labels, all_sids = [], []
    all_hard, all_soft = [[] for _ in rhos], [[] for _ in rhos]
    next_sid = 0

    for batch in tqdm(loader, desc="Saving selections", leave=False):
        ids, attn, wids = batch["ids"].to(device, non_blocking=True), batch["attn_mask"].to(device, non_blocking=True), batch["word_ids"].to(device, non_blocking=True)
        emb = model.sent_encoder.token_embeddings(ids, attn)
        z_word, g_word = model.word_gates(emb, wids, rhos)  # [R, B, W]
        z_np, g_np = z_word.cpu().numpy(), g_word.cpu().numpy() > 0.5

        sel_wids = model.selectable_word_ids(wids)
        first_tok = (attn.bool() & first_subword_mask(sel_wids)).cpu().numpy()
        batch_labels = batch.get("labels")

        for b in range(ids.size(0)):
            cols = np.flatnonzero(first_tok[b])
            if len(cols) == 0:
                continue
            if has_labels:
                seq_lbl = batch_labels[b]
                keep = [i for i, c in enumerate(cols) if seq_lbl[c] != PAD_TAG]
                if not keep:
                    continue
                all_labels.append(np.array([label_to_idx.setdefault(seq_lbl[cols[i]], len(label_to_idx)) for i in keep], dtype=np.int16))
            else:
                keep = list(range(len(cols)))
            all_sids.append(np.full(len(keep), next_sid, dtype=np.int32))
            for r in range(len(rhos)):
                all_hard[r].append(g_np[r, b, keep].astype(np.uint8))
                all_soft[r].append(z_np[r, b, keep].astype(np.float16))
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
        str(cfg.data.dataset), encoder.family, tokenizer, cfg.paths.cache_dir,
        max_length=int(cfg.data.max_length), keep_special=bool(cfg.selector.keep_special), rebuild=bool(cfg.data.rebuild),
    )
    train_dl, test_dl = make_dataloaders(ds, int(cfg.train.batch_size), int(cfg.train.num_workers), bool(cfg.data.shuffle), device)

    model = build_selector(cfg, encoder, device)
    opt = torch.optim.AdamW(model.selector.parameters(), lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay), betas=tuple(cfg.train.betas))

    lo, hi, steps = cfg.train.sweep_range
    rhos = [round(float(x), 4) for x in np.linspace(lo, hi, int(steps))]
    rhos_per_step = min(int(cfg.train.rhos_per_step), len(rhos))

    out_dir = selector_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "config.yaml")

    best_loss, epochs = float("inf"), int(cfg.train.epochs)
    for epoch in range(1, epochs + 1):
        model.selector.train()
        encoder.eval()
        train_loss, seen = 0.0, 0

        for batch in tqdm(train_dl, desc=f"Epoch {epoch}/{epochs}", leave=False):
            ids, attn, wids = batch["ids"].to(device, non_blocking=True), batch["attn_mask"].to(device, non_blocking=True), batch["word_ids"].to(device, non_blocking=True)
            with torch.no_grad():
                emb = encoder.token_embeddings(ids, attn)
            step_rhos = [rhos[i] for i in (torch.randperm(len(rhos))[:rhos_per_step].tolist() if rhos_per_step < len(rhos) else range(len(rhos)))]

            opt.zero_grad(set_to_none=True)
            loss = model(ids, emb, attn, wids, step_rhos)
            loss.backward()
            if cfg.train.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.selector.parameters(), float(cfg.train.grad_clip))
            opt.step()
            train_loss += loss.item() * ids.size(0)
            seen += ids.size(0)

        eval_loss = _eval_selector_loss(model, test_dl, rhos, device)
        print(f"[{cfg.data.dataset}/{encoder.family}/seed_{cfg.runtime.seed}] epoch {epoch}/{epochs} | train={train_loss / max(1, seen):.4f} | eval={eval_loss:.4f}", flush=True)
        if math.isfinite(eval_loss) and eval_loss < best_loss:
            best_loss = eval_loss
            torch.save({"selector": model.selector.state_dict(), "epoch": epoch, "eval_loss": eval_loss}, out_dir / "selector.pt")

    if (out_dir / "selector.pt").exists():
        model.selector.load_state_dict(torch.load(out_dir / "selector.pt", map_location=device, weights_only=True)["selector"])
    else:
        torch.save({"selector": model.selector.state_dict(), "epoch": epochs}, out_dir / "selector.pt")

    payload = _collect_selections(model, test_dl, [r for r in rhos if r < 1.0], device, "labels" in ds["test"].column_names)
    np.savez_compressed(out_dir / "selections.npz", **payload)
    print(f"Saved model and selections to {out_dir}", flush=True)
    return out_dir


# ---------------------------------------------------------------------------
# Downstream NER tagger training + raw per-epoch predictions
# ---------------------------------------------------------------------------

def _tagger_batch(encoder: SentenceEncoder, model: MLPTagger, batch: dict, label_to_idx: dict[str, int], device: str):
    ids, attn, wids = batch["ids"].to(device, non_blocking=True), batch["attn_mask"].to(device, non_blocking=True), batch["word_ids"].to(device, non_blocking=True)
    lids = torch.tensor([[-1 if v == PAD_TAG else label_to_idx[v] for v in seq] for seq in batch["labels"]], dtype=torch.long, device=device)
    with torch.no_grad():
        emb = encoder.token_embeddings(ids, attn)
    mask = first_subword_mask(wids) & (lids >= 0)
    logits = model(emb[mask])
    targets = lids[mask]
    return logits, targets, F.cross_entropy(logits, targets)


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
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.tagger.lr), weight_decay=float(cfg.tagger.weight_decay), betas=tuple(cfg.tagger.betas))

    epochs = int(cfg.tagger.epochs)
    gold_ids: list[int] = []
    epoch_preds: list[list[int]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in tqdm(train_dl, desc=f"Tagger epoch {epoch}/{epochs}", leave=False):
            opt.zero_grad(set_to_none=True)
            _, _, loss = _tagger_batch(encoder, model, batch, label_to_idx, device)
            loss.backward()
            opt.step()

        model.eval()
        golds, preds = [], []
        with torch.no_grad():
            for batch in test_dl:
                logits, targets, _ = _tagger_batch(encoder, model, batch, label_to_idx, device)
                golds.extend(targets.cpu().tolist())
                preds.extend(logits.argmax(dim=-1).cpu().tolist())
        gold_ids = golds
        epoch_preds.append(preds)
        macro = float(np.mean(list(per_tag_f1(np.asarray(golds), np.asarray(preds), tags).values())))
        print(f"[tagger {dataset}/{encoder.family}/seed_{cfg.runtime.seed}] epoch {epoch}/{epochs} | macro_f1={macro:.4f}", flush=True)

    out_dir = tagger_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "config.yaml")
    torch.save(model.state_dict(), out_dir / "model.pth")
    (out_dir / "predictions.json").write_text(
        json.dumps({"tags": tags, "gold": gold_ids, "epochs": list(range(1, epochs + 1)), "preds": epoch_preds}, separators=(",", ":")),
        encoding="utf-8",
    )
    print(f"Saved tagger weights and predictions to {out_dir}", flush=True)
    return out_dir
