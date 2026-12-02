"""Baselines: Random, Stopwords, Entities-first, POS, TF-IDF, and PrunePert."""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from transformers import AutoModelForTokenClassification, AutoTokenizer

from .data import build_beir_queries, collate_batch, encode_word_batch, load_tokenized_dataset
from .encoders import bert_token_embeddings, build_encoder, gpt_neox_layers
from .words import gather_word_mean, protect_last_word

NER_TAGGER = "dslim/bert-base-NER"
POS_TAGGER = "vblagoje/bert-english-uncased-finetuned-pos"
POS_TIER = {"NOUN": 3.0, "PROPN": 3.0, "VERB": 2.0, "ADJ": 1.0, "ADV": 1.0, "NUM": 1.0}

PRUNEPERT_HP = {
    "sbert": dict(lr=1e-3, epochs=10, bs=64, clip=None),
    "e5": dict(lr=1e-3, epochs=10, bs=16, clip=None),
    "pythia": dict(lr=3e-4, epochs=15, bs=8, clip=1.0),
}


def budget_k(rho: float, n: int) -> int:
    return max(1, int(np.round(rho * n))) if n else 0


def topk_masks(scores: np.ndarray, valid: np.ndarray, rhos: list[float]) -> np.ndarray:
    """scores, valid [B, W] -> binary keep masks [R, B, W] keeping top-k valid words."""
    b, w = valid.shape
    g = np.zeros((len(rhos), b, w), dtype=np.float32)
    for i in range(b):
        slots = np.flatnonzero(valid[i])
        order = slots[np.argsort(-scores[i, slots], kind="stable")]
        for r, rho in enumerate(rhos):
            g[r, i, order[: budget_k(rho, len(slots))]] = 1.0
    return g


def random_masks(valid: np.ndarray, rhos: list[float], rng: np.random.Generator) -> np.ndarray:
    return topk_masks(rng.random(valid.shape), valid, rhos)


def slot_words(wids_row: torch.Tensor) -> list[int]:
    """Return word index corresponding to each contiguous word slot in a single row."""
    out, prev = [], None
    for w in wids_row.tolist():
        if w >= 0 and w != prev:
            out.append(w)
        prev = w
    return out


# ---------------------------------------------------------------------------
# Lexical & tagger baselines (Stopwords, TF-IDF, Entities-first, POS)
# ---------------------------------------------------------------------------

def _norm(word: str) -> str:
    return re.sub(r"^\W+|\W+$", "", word.strip().lower())


class TFIDF:
    def __init__(self, docs: list[list[str]]) -> None:
        self.n = len(docs)
        self.df = Counter(w for d in docs for w in {_norm(x) for x in d} if w)

    def tfidf(self, words: list[str]) -> list[float]:
        normed = [_norm(w) for w in words]
        tf = Counter(normed)
        inv_n = 1.0 / max(1, len(words))
        return [
            tf[w] * inv_n * (math.log((self.n + 1) / (self.df.get(w, 0) + 1)) + 1.0) if w else 0.0
            for w in normed
        ]

    @staticmethod
    def is_content(word: str) -> bool:
        w = _norm(word)
        return bool(w) and w not in ENGLISH_STOP_WORDS


class WordTagger:
    """First-subword labeling with a pretrained HF token-classification model."""

    def __init__(self, model_name: str, device: str) -> None:
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForTokenClassification.from_pretrained(model_name).to(device).eval()
        self.device = device

    @torch.no_grad()
    def tags(self, word_lists: list[list[str]], bs: int = 64) -> list[list[str]]:
        out = []
        for i in range(0, len(word_lists), bs):
            chunk = [[w.strip() or "." for w in ws] for ws in word_lists[i : i + bs]]
            enc = self.tok(chunk, is_split_into_words=True, truncation=True, max_length=512, padding=True, return_tensors="pt")
            preds = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits.argmax(-1).cpu()
            for b, ws in enumerate(chunk):
                first: dict[int, str] = {}
                for t, w in enumerate(enc.word_ids(b)):
                    if w is not None and w not in first:
                        first[w] = self.model.config.id2label[int(preds[b, t])]
                out.append([first.get(j, "O") for j in range(len(ws))])
        return out


# ---------------------------------------------------------------------------
# PrunePert baseline (Italiani et al. 2025, adapted to frozen encoders)
# ---------------------------------------------------------------------------

class PerturbedTopK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, k: torch.Tensor, sigma: float, num_samples: int):
        b, n = x.shape
        kmax = int(k.max().item())
        noise = torch.randn(b, num_samples, n, device=x.device)
        idx = torch.topk(x[:, None, :] + noise * sigma, kmax, dim=-1, sorted=True).indices
        idx = torch.where(torch.arange(kmax, device=x.device) < k[:, None, None], idx, n)
        idx = torch.sort(idx, dim=-1).values
        onehot = F.one_hot(idx, n + 1)[..., :n].float()
        ctx.save_for_backward(onehot, noise)
        ctx.sigma, ctx.num_samples = sigma, num_samples
        return onehot.mean(dim=1)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        onehot, noise = ctx.saved_tensors
        expected = torch.einsum("bskn,bsn->bkn", onehot, noise) / (ctx.num_samples * ctx.sigma)
        return torch.einsum("bkn,bkn->bn", grad_output, expected), None, None, None


class PrunePertBackbone:
    """Frozen encoder split at intermediate layer L = round(depth_frac * num_layers)."""

    def __init__(self, task: str, device: str, depth_frac: float = 0.625) -> None:
        self.task = task
        self.enc, self.tok = build_encoder(task, pooling="last" if task == "pythia" else "mean", device=device)
        self.model = self.enc.backbone
        n_layers = len(self.model.layers) if task == "pythia" else len(self.model.encoder.layer)
        self.layer = int(round(depth_frac * n_layers))
        self.dim = self.enc.hidden_size

    def prefix(self, ids: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        a = attn.float()
        if self.task != "pythia":
            return bert_token_embeddings(self.model, ids, a, end_layer=self.layer)
        h = self.model.emb_dropout(self.model.embed_in(ids))
        pos = torch.arange(ids.shape[1], device=ids.device)[None].expand(ids.size(0), -1)
        return gpt_neox_layers(self.model, h, a, pos, self.model.layers[: self.layer])

    def suffix_output(self, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        v = valid.float()
        if self.task != "pythia":
            h = bert_token_embeddings(self.model, None, v, start_layer=self.layer, hidden_states=h)
            return F.normalize(self.enc.pool(h, v, valid_mask=v), dim=-1)
        pos = (v.cumsum(1) - 1).clamp(min=0).long()
        h = self.model.final_layer_norm(gpt_neox_layers(self.model, h, v, pos, self.model.layers[self.layer :]))
        last = (v * torch.arange(v.shape[1], device=v.device)).argmax(dim=1)
        return torch.log_softmax(self.enc.next_token_logits(h[torch.arange(h.size(0), device=h.device), last]).float(), dim=-1)

    def full_target(self, ids: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        a = attn.float()
        h = self.enc.token_embeddings(ids, a)
        if self.task != "pythia":
            return F.normalize(self.enc.pool(h, a, valid_mask=a), dim=-1)
        return torch.log_softmax(self.enc.next_token_logits(h[:, -1]).float(), dim=-1)

    def loss(self, out: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if self.task != "pythia":
            return (1.0 - (out * ref).sum(dim=-1)).mean()
        return (ref.exp() * (ref - out)).sum(dim=-1).mean()


class PrunePertScorer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(dim, 1, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.score(h.float()).squeeze(-1)

    @torch.no_grad()
    def word_scores(self, bb: PrunePertBackbone, ids: torch.Tensor, attn: torch.Tensor, wids: torch.Tensor) -> torch.Tensor:
        return gather_word_mean(self(bb.prefix(ids, attn))[..., None], wids).squeeze(-1)


def _prunepert_gather(h: torch.Tensor, scores: torch.Tensor, cand: torch.Tensor, keep: torch.Tensor, rho: float, sigma: float, n_samples: int):
    k = torch.clamp(torch.round(rho * cand.sum(dim=1).float()), min=1).long()
    ind = PerturbedTopK.apply(scores.masked_fill(~cand, float("-inf")), k, sigma, n_samples)
    sel = torch.einsum("bkn,bnd->bkd", ind, h)
    sel_valid = torch.arange(ind.shape[1], device=h.device)[None] < k[:, None]
    m = keep.sum(dim=1)
    mmax = int(m.max().item())
    if mmax == 0:
        return sel, sel_valid
    order = torch.sort((~keep).long(), dim=1, stable=True).indices[:, :mmax]
    kept = h.gather(1, order[..., None].expand(-1, -1, h.shape[-1]))
    kept_valid = torch.arange(mmax, device=h.device)[None] < m[:, None]
    return torch.cat([sel, kept], dim=1), torch.cat([sel_valid, kept_valid], dim=1)


def prunepert_path(cfg, task: str, seed: int) -> Path:
    return Path(cfg.paths.output_dir) / "preservation" / "prunepert" / task / f"seed_{seed}.pt"


def train_prunepert(cfg, task: str, seed: int, bb: PrunePertBackbone | None = None) -> Path:
    device = str(cfg.runtime.device)
    torch.manual_seed(seed)
    np.random.seed(seed)

    hp = PRUNEPERT_HP[task]
    epochs = int(cfg.prunepert.epochs or hp["epochs"])
    bs = int(cfg.prunepert.batch_size or hp["bs"])
    lr = float(cfg.prunepert.lr or hp["lr"])
    clip = cfg.prunepert.grad_clip if cfg.prunepert.grad_clip is not None else hp["clip"]

    bb = bb or PrunePertBackbone(task, device, float(cfg.prunepert.depth_frac))
    scorer = PrunePertScorer(bb.dim).to(device)
    opt = torch.optim.AdamW(scorer.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.999))

    if task == "sbert":
        tr = load_dataset("sentence-transformers/stsb", split="train")
        items = list(tr["sentence1"]) + list(tr["sentence2"])
        enc_batch = lambda b: encode_word_batch(bb.tok, b, "sbert", device, keep_special=False, max_length=510)
    elif task == "e5":
        items = [" ".join(t) for t in build_beir_queries()["train"]["tokens"]]
        enc_batch = lambda b: encode_word_batch(bb.tok, b, "e5", device, keep_special=True, max_length=500)
    else:
        ds = load_tokenized_dataset("pile_causal", "pythia", bb.tok, cfg.paths.cache_dir, max_length=128, keep_special=True)
        items = list(ds["train"])
        enc_batch = lambda rows: (
            (c := collate_batch(rows))["ids"].to(device),
            c["attn_mask"].to(device),
            c["word_ids"].to(device),
        )

    grid = [round(0.1 * k, 1) for k in range(1, 11)]
    steps = math.ceil(len(items) / bs)
    total_steps = epochs * steps
    rng = np.random.default_rng(seed)
    step = 0

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(items))
        losses = []
        for i in range(0, len(order), bs):
            ids, attn, wids = enc_batch([items[j] for j in order[i : i + bs]])
            a = attn.bool()
            w_eff = protect_last_word(wids) if task == "pythia" else wids
            cand = (w_eff >= 0) & a
            keep = torch.zeros_like(a) if task == "sbert" else ((w_eff < 0) & a)
            sigma = float(cfg.prunepert.sigma) * (1.0 - step / max(1, total_steps))

            with torch.no_grad():
                h = bb.prefix(ids, attn)
                ref = bb.full_target(ids, attn)

            s = scorer(h)
            step_rhos = [grid[k] for k in torch.randperm(len(grid))[:3].tolist()]
            loss = sum(
                bb.loss(bb.suffix_output(*_prunepert_gather(h, s, cand, keep, r, sigma, int(cfg.prunepert.num_samples))), ref)
                for r in step_rhos
            ) / len(step_rhos)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if clip is not None:
                torch.nn.utils.clip_grad_norm_(scorer.parameters(), float(clip))
            opt.step()
            step += 1
            losses.append(loss.item())

        print(f"[prunepert {task}/seed_{seed}] epoch {ep}/{epochs} | loss={np.mean(losses):.4f}", flush=True)

    out = prunepert_path(cfg, task, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"scorer": scorer.state_dict(), "layer": bb.layer, "task": task, "seed": seed}, out)
    print(f"Saved PrunePert scorer to {out}", flush=True)
    return out


def ensure_prunepert(cfg, task: str, seeds: list[int], device: str, encoder=None, tokenizer=None) -> tuple[PrunePertBackbone, list[PrunePertScorer]]:
    """Load cached PrunePert scorers under outputs/preservation/prunepert/, training any missing seeds."""
    bb = PrunePertBackbone.__new__(PrunePertBackbone)
    if encoder is not None and tokenizer is not None:
        bb.task, bb.enc, bb.tok, bb.model = task, encoder, tokenizer, encoder.backbone
        n_layers = len(bb.model.layers) if task == "pythia" else len(bb.model.encoder.layer)
        bb.layer = int(round(float(cfg.prunepert.depth_frac) * n_layers))
        bb.dim = encoder.hidden_size
    else:
        bb = PrunePertBackbone(task, device, float(cfg.prunepert.depth_frac))

    scorers = []
    for s in seeds:
        ckpt = prunepert_path(cfg, task, s)
        if not ckpt.exists():
            train_prunepert(cfg, task, s, bb=bb)
        m = PrunePertScorer(bb.dim).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)["scorer"])
        scorers.append(m.eval())
    return bb, scorers
