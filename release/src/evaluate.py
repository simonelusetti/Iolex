"""Representation preservation (Fig. 2a-c, fidelity, length terciles, stability) and flexible transfer (Fig. 2d)."""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from .baselines import (
    NER_TAGGER,
    POS_TAGGER,
    POS_TIER,
    TFIDF,
    WordTagger,
    ensure_prunepert,
    is_content,
    random_masks,
    slot_words,
    topk_masks,
)
from .data import build_beir_queries, collate_batch, encode_word_batch, load_beir, load_pile_test, load_tokenized_dataset
from .models import (
    ENCODER_DISPLAY,
    SentenceEncoder,
    build_encoder,
    canonical_family,
    protect_last_word,
    scatter_words_to_tokens,
    word_valid,
)
from .train import load_trained_selector, selector_dir

HOME_DATASET = {"sbert": "stsb", "e5": "beir_queries", "pythia": "pile_causal"}
HOME_TARGET = {"sbert": "stsb", "e5": "beir", "pythia": "pile"}


def _preservation_dir(cfg) -> Path:
    d = Path(cfg.paths.output_dir) / "preservation"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_selectors(cfg, dataset: str, family: str, encoder: SentenceEncoder, device: str) -> list:
    tag = str(cfg.eval.selector_tag)
    models = [
        load_trained_selector(d, encoder, device)
        for seed in cfg.eval.seeds
        if (d := selector_dir(cfg, dataset=dataset, family=family, seed=int(seed), tag=tag)).exists()
    ]
    if not models:
        raise FileNotFoundError(f"No selectors found for {dataset}/{family}/{tag} under {cfg.paths.output_dir}/selectors")
    return models


def _ndcg10(scores: torch.Tensor, doc_ids: list[str], qids: list[str], qrels: dict) -> float:
    top = torch.topk(scores, 10, dim=1).indices.cpu().numpy()
    disc = 1.0 / np.log2(np.arange(2, 12))
    vals = []
    for i, q in enumerate(qids):
        rel = qrels[q]
        gains = np.array([rel.get(doc_ids[j], 0) for j in top[i]], dtype=float)
        ideal = np.sort(np.array(list(rel.values()), dtype=float))[::-1][:10]
        vals.append((gains * disc).sum() / (ideal * disc[: len(ideal)]).sum())
    return float(np.mean(vals))


@torch.no_grad()
def _embed_beir_docs(encoder: SentenceEncoder, tok, docs: list[str], device: str, bs: int) -> torch.Tensor:
    is_e5 = encoder.family == "e5"
    max_len = 512 if is_e5 else 256
    out = []
    for i in range(0, len(docs), bs):
        batch = ["passage: " + d for d in docs[i : i + bs]] if is_e5 else docs[i : i + bs]
        enc = tok(batch, add_special_tokens=is_e5, truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
        out.append(encoder.embed(enc["input_ids"], enc["attention_mask"]))
    return torch.cat(out, dim=0)


@torch.no_grad()
def _next_log_probs(encoder: SentenceEncoder, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(encoder.next_token_logits(encoder.token_embeddings(ids, mask)[:, -1]).float(), dim=-1)


def _token_mask(g_word: torch.Tensor, wids: torch.Tensor, attn: torch.Tensor, keep_nonword: bool) -> torch.Tensor:
    tok = scatter_words_to_tokens(g_word, wids)
    if keep_nonword:
        tok = torch.where(wids >= 0, tok, ((wids < 0) & attn.bool()).float())
    return tok * attn.float()


class _StabilityTracker:
    """Nesting across [0.1..1.0] and inter-seed Jaccard overlap from hard selector masks."""

    def __init__(self, n_seeds: int, rhos: list[float]) -> None:
        self.rhos = list(rhos) + ([] if any(abs(r - 1.0) < 1e-6 for r in rhos) else [1.0])
        self.s, self.r = n_seeds, len(self.rhos)
        self.pairs = list(combinations(range(n_seeds), 2))
        self.kept_i, self.kept_both = np.zeros((n_seeds, self.r - 1)), np.zeros((n_seeds, self.r - 1))
        self.fully_nested, self.n_inputs = np.zeros(n_seeds), 0
        self.inter, self.union = np.zeros(self.r), np.zeros(self.r)
        self.r_inter, self.r_union = np.zeros(self.r), np.zeros(self.r)

    def update(self, emb: torch.Tensor, raw_wids: torch.Tensor, valid: np.ndarray, selectors: list) -> None:
        if not selectors:
            return
        gs = [m.select_words(emb, raw_wids, self.rhos, mask="hard").cpu().numpy().astype(bool) for m in selectors]
        self.n_inputs += len(valid)
        for s, g in enumerate(gs):
            self.kept_i[s] += g[:-1].sum((1, 2))
            self.kept_both[s] += (g[:-1] & g[1:]).sum((1, 2))
            self.fully_nested[s] += ((g[:-1] & ~g[1:]).sum((0, 2)) == 0).sum()
        for a, b in self.pairs:
            self.inter += (gs[a] & gs[b]).sum((1, 2))
            self.union += (gs[a] | gs[b]).sum((1, 2))
        n, k = valid.sum(1).astype(float), gs[0].sum(2).astype(float)
        e_int = np.where(n > 0, (k**2) / np.maximum(n, 1.0), 0.0)
        self.r_inter += len(self.pairs) * e_int.sum(1)
        self.r_union += len(self.pairs) * (2.0 * k - e_int).sum(1)

    def summarize(self) -> dict | None:
        if self.n_inputs == 0:
            return None
        nest = self.kept_both.sum(1) / np.maximum(self.kept_i.sum(1), 1.0)
        return {
            "inputs": int(self.n_inputs),
            "nesting_mean": float(nest.mean()),
            "nesting_std": float(nest.std(ddof=1)) if self.s > 1 else 0.0,
            "inputs_fully_nested": float((self.fully_nested / self.n_inputs).mean()),
            "rhos": self.rhos[:-1],
            "seed_jaccard": [float(self.inter[i] / max(1.0, self.union[i])) for i in range(self.r - 1)] if self.pairs else [],
            "random_jaccard": [float(self.r_inter[i] / max(1.0, self.r_union[i])) for i in range(self.r - 1)] if self.pairs else [],
        }


def _summarize_terciles(lengths: list[int], disc: dict[tuple[str, int], list[list[float]]], rhos: list[float], corpus: str, spans: dict[str, tuple[int, int]] | None = None) -> list[dict]:
    sel_keys = [k for k in disc if k[0] == "selector"]
    rnd_keys = [k for k in disc if k[0] == "random"]
    if not sel_keys or not rnd_keys or not lengths:
        return []
    rows = []
    for gname, sl in [(corpus, slice(None))] + [(n, slice(lo, hi)) for n, (lo, hi) in (spans or {}).items()]:
        n_arr = np.asarray(lengths[sl], dtype=float)
        if n_arr.size == 0:
            continue
        c1, c2 = np.quantile(n_arr, [1 / 3, 2 / 3])
        masks = {"short": n_arr <= c1, "medium": (n_arr > c1) & (n_arr <= c2), "long": n_arr > c2}
        for target_rho in (0.3, 0.5, 0.7):
            idx = [i for i, r in enumerate(rhos) if abs(r - target_rho) < 1e-6]
            if not idx:
                continue
            r_idx = idx[0]
            rnd_d = np.mean([np.asarray(disc[k][r_idx][sl]) for k in rnd_keys], axis=0)
            sel_ds = [np.asarray(disc[k][r_idx][sl]) for k in sel_keys]
            for name, m in masks.items():
                if not m.any():
                    continue
                d_rnd = float(rnd_d[m].mean())
                per_seed = [100.0 * (float(sd[m].mean()) / d_rnd - 1.0) for sd in sel_ds]
                rows.append({
                    "corpus": gname, "rho": target_rho, "tercile": name, "cut_low": float(c1), "cut_high": float(c2),
                    "D_random": d_rnd, "D_selector": float(np.mean([sd[m].mean() for sd in sel_ds])),
                    "change_pct_mean": float(np.mean(per_seed)),
                    "change_pct_std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
                })
    return rows


def _jitter_topk(score_lists: list[list[float]], valid: np.ndarray, rhos: list[float], rngs: list[np.random.Generator]) -> list[np.ndarray]:
    out = []
    for rng in rngs:
        sc = np.full(valid.shape, -np.inf)
        for b, vals in enumerate(score_lists):
            sc[b, : len(vals)] = [v + 0.5 * rng.random() for v in vals]
        out.append(topk_masks(sc, valid, rhos))
    return out


# ---------------------------------------------------------------------------
# Shared task evaluators (used by both preservation and transfer)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_stsb(encoder, tok, fam: str, keep_special: bool, rhos: list[float], bs: int, device: str, mask_fn, track_disc: bool = False):
    ds = load_dataset("sentence-transformers/stsb", split="validation")
    s1, s2, y = list(ds["sentence1"]), list(ds["sentence2"]), np.array(ds["score"])
    keep_nw = fam != "sbert"
    cos, disc, full_cos, lengths = {}, {}, [], []

    for i in range(0, len(s1), bs):
        b1, b2 = s1[i : i + bs], s2[i : i + bs]
        ids1, a1, w1 = encode_word_batch(tok, b1, fam, device, keep_special=keep_special, max_length=500)
        ids2, a2, _ = encode_word_batch(tok, b2, fam, device, keep_special=keep_special, max_length=500)
        w_eff = protect_last_word(w1) if fam == "pythia" else w1
        valid = word_valid(w_eff).bool().cpu().numpy()
        lengths.extend(valid.sum(1).astype(int).tolist())

        emb1 = encoder.token_embeddings(ids1, a1)
        e1_full = F.normalize(encoder.pool(emb1, a1, valid_mask=a1), dim=-1)
        e2 = encoder.embed(ids2, a2)
        full_cos.extend((e1_full * e2).sum(-1).cpu().tolist())

        slot_text = [[t.split()[j] for j in slot_words(w_eff[b])] for b, t in enumerate(b1)]
        for key, g in mask_fn(ids1, a1, w_eff, w1, valid, emb1, slot_text).items():
            gt = torch.as_tensor(g, device=device)
            cbuf = cos.setdefault(key, [[] for _ in rhos])
            dbuf = disc.setdefault(key, [[] for _ in rhos]) if (track_disc and key[0] in ("selector", "random")) else None
            for r in range(len(rhos)):
                ec = encoder.embed(ids1, a1, _token_mask(gt[r], w_eff, a1, keep_nw))
                cbuf[r].extend((ec * e2).sum(-1).cpu().tolist())
                if dbuf is not None:
                    dbuf[r].extend((1.0 - (ec * e1_full).sum(-1)).cpu().tolist())

    full_score = float(spearmanr(full_cos, y)[0])
    task_curves, fid_curves = {}, {}
    for (mname, _), vals in sorted(cos.items()):
        task_curves.setdefault(mname, []).append([float(spearmanr(vals[r], y)[0]) for r in range(len(rhos))])
        fid_curves.setdefault(mname, []).append([float(spearmanr(vals[r], full_cos)[0]) for r in range(len(rhos))])
    return full_score, task_curves, fid_curves, lengths, disc, {}


@torch.no_grad()
def _run_beir(encoder, tok, fam: str, keep_special: bool, beir_datasets, rhos: list[float], bs: int, doc_bs: int, device: str, mask_fn, track_disc: bool = False):
    keep_nw = fam != "sbert"
    per_set_ndcg, per_set_ov, fulls, disc, lengths, spans = {}, {}, [], {}, [], {}

    for bname in beir_datasets:
        span_lo = len(lengths)
        doc_ids, docs, qids, qtexts, qrels = load_beir(str(bname))
        D = _embed_beir_docs(encoder, tok, docs, device, doc_bs)
        Q_full, Q_by_key = [], {}

        for i in range(0, len(qtexts), bs):
            bt = qtexts[i : i + bs]
            ids, attn, wids = encode_word_batch(tok, bt, fam, device, keep_special=keep_special, max_length=500)
            w_eff = protect_last_word(wids) if fam == "pythia" else wids
            valid = word_valid(w_eff).bool().cpu().numpy()
            lengths.extend(valid.sum(1).astype(int).tolist())

            emb = encoder.token_embeddings(ids, attn)
            q_f = F.normalize(encoder.pool(emb, attn, valid_mask=attn), dim=-1)
            Q_full.append(q_f)

            slot_text = [[t.split()[j] for j in slot_words(w_eff[b])] for b, t in enumerate(bt)]
            for key, g in mask_fn(ids, attn, w_eff, wids, valid, emb, slot_text).items():
                gt = torch.as_tensor(g, device=device)
                qbuf = Q_by_key.setdefault(key, [[] for _ in rhos])
                dbuf = disc.setdefault(key, [[] for _ in rhos]) if (track_disc and key[0] in ("selector", "random")) else None
                for r in range(len(rhos)):
                    qc = encoder.embed(ids, attn, _token_mask(gt[r], w_eff, attn, keep_nw))
                    qbuf[r].append(qc)
                    if dbuf is not None:
                        dbuf[r].extend((1.0 - (qc * q_f).sum(-1)).cpu().tolist())

        full_scores = torch.cat(Q_full, dim=0) @ D.T
        fulls.append(_ndcg10(full_scores, doc_ids, qids, qrels))
        top_full = full_scores.topk(10, dim=-1).indices

        grouped, grouped_ov = {}, {}
        for (mname, _), parts in sorted(Q_by_key.items()):
            ndcgs, ovs = [], []
            for r in range(len(rhos)):
                sc = torch.cat(parts[r], dim=0) @ D.T
                ndcgs.append(_ndcg10(sc, doc_ids, qids, qrels))
                top = sc.topk(10, dim=-1).indices
                ovs.append(float(((top[:, :, None] == top_full[:, None, :]).any(-1).float().sum(-1) / 10.0).mean()))
            grouped.setdefault(mname, []).append(ndcgs)
            grouped_ov.setdefault(mname, []).append(ovs)
        for mname in grouped:
            per_set_ndcg.setdefault(mname, []).append(np.array(grouped[mname]))
            per_set_ov.setdefault(mname, []).append(np.array(grouped_ov[mname]))
        spans[str(bname)] = (span_lo, len(lengths))

    return (
        float(np.mean(fulls)),
        {m: np.mean(v, axis=0).tolist() for m, v in per_set_ndcg.items()},
        {m: np.mean(v, axis=0).tolist() for m, v in per_set_ov.items()},
        lengths,
        disc,
        spans,
    )


def _pile_frags(tok, ids_row: list[int], wid_row: list[int]) -> dict[int, str]:
    groups: dict[int, list[str]] = {}
    for t, w in zip(tok.convert_ids_to_tokens(ids_row), wid_row):
        if w is not None and w >= 0:
            groups.setdefault(int(w), []).append(t)
    return {k: tok.convert_tokens_to_string(v) for k, v in groups.items()}


@torch.no_grad()
def _run_pile(encoder, tok, cache_dir, rhos: list[float], bs: int, device: str, mask_fn, track_disc: bool = False):
    loader = DataLoader(load_pile_test(tok, cache_dir), batch_size=min(bs, 8), shuffle=False, collate_fn=collate_batch)
    acc_by_key, top1_by_key, disc, full_acc, lengths = {}, {}, {}, [], []

    for batch in loader:
        ids, attn, w_raw, tgt = batch["ids"].to(device), batch["attn_mask"].to(device), batch["word_ids"].to(device), batch["target_id"].to(device)
        wp = protect_last_word(w_raw)
        valid = word_valid(wp).bool().cpu().numpy()
        lengths.extend(valid.sum(1).astype(int).tolist())

        emb = encoder.token_embeddings(ids, attn.float())
        ref = torch.log_softmax(encoder.next_token_logits(emb[:, -1]).float(), dim=-1)
        full_acc.extend((ref.argmax(-1) == tgt).float().cpu().tolist())

        slot_text = [[(fr := _pile_frags(tok, ids[b].tolist(), batch["word_ids"][b].tolist()))[j] for j in slot_words(wp[b])] for b in range(ids.size(0))]
        for key, g in mask_fn(ids, attn, wp, w_raw, valid, emb, slot_text).items():
            gt = torch.as_tensor(g, device=device)
            abuf = acc_by_key.setdefault(key, [[] for _ in rhos])
            tbuf = top1_by_key.setdefault(key, [[] for _ in rhos])
            dbuf = disc.setdefault(key, [[] for _ in rhos]) if (track_disc and key[0] in ("selector", "random")) else None
            for r in range(len(rhos)):
                lp = _next_log_probs(encoder, ids, _token_mask(gt[r], wp, attn, keep_nonword=True))
                abuf[r].extend((lp.argmax(-1) == tgt).float().cpu().tolist())
                tbuf[r].extend((lp.argmax(-1) == ref.argmax(-1)).float().cpu().tolist())
                if dbuf is not None:
                    dbuf[r].extend((ref.exp() * (ref - lp)).sum(-1).cpu().tolist())

    task_curves, fid_curves = {}, {}
    for (mname, run_idx), vals in sorted(acc_by_key.items()):
        task_curves.setdefault(mname, []).append([float(np.mean(vals[r])) for r in range(len(rhos))])
        fid_curves.setdefault(mname, []).append([float(np.mean(top1_by_key[(mname, run_idx)][r])) for r in range(len(rhos))])
    return float(np.mean(full_acc)), task_curves, fid_curves, lengths, disc, {}


# ---------------------------------------------------------------------------
# Stages: preservation & transfer
# ---------------------------------------------------------------------------

def eval_preservation(cfg) -> Path:
    task = str(cfg.eval.task)
    target = HOME_TARGET[task]
    device = str(cfg.runtime.device)
    rhos = [float(r) for r in cfg.eval.rhos]
    methods = set(cfg.eval.methods)
    mask_mode = str(cfg.eval.mask)
    bs = int(cfg.eval.batch_size)
    rngs = [np.random.default_rng(int(cfg.eval.random_seed) + r) for r in range(int(cfg.eval.random_draws))]
    taggers: dict[str, WordTagger] = {}

    encoder, tok = build_encoder(task, device=device)
    selectors = _load_selectors(cfg, HOME_DATASET[task], task, encoder, device) if "selector" in methods else []
    prunepert = ensure_prunepert(cfg, task, [int(s) for s in cfg.eval.seeds], device, encoder, tok) if "prunepert" in methods else None

    tfidf = None
    if "tfidf" in methods:
        if task == "sbert":
            tr = load_dataset("sentence-transformers/stsb", split="train")
            tfidf = TFIDF([s.split() for s in list(tr["sentence1"]) + list(tr["sentence2"])])
        elif task == "e5":
            tfidf = TFIDF(list(build_beir_queries()["train"]["tokens"]))
        else:
            tr_ds = load_tokenized_dataset("pile_causal", "pythia", tok, cfg.paths.cache_dir, max_length=128, keep_special=True)["train"]
            tfidf = TFIDF([list(_pile_frags(tok, r["ids"], r["word_ids"]).values()) for r in tr_ds])

    stab = _StabilityTracker(len(selectors), rhos)

    def mask_fn(ids, attn, w_eff, raw_wids, valid, emb, slot_text):
        stab.update(emb, raw_wids, valid, selectors)
        out = {}
        if "selector" in methods:
            for s, m in enumerate(selectors):
                out[("selector", s)] = m.select_words(emb, raw_wids, rhos, mask=mask_mode).cpu().numpy()
        if prunepert is not None:
            bb, scorers = prunepert
            for s, sc in enumerate(scorers):
                out[("prunepert", s)] = topk_masks(np.where(valid, sc.word_scores(bb, ids, attn, w_eff).cpu().numpy(), -np.inf), valid, rhos)
        if "random" in methods:
            for r, rng in enumerate(rngs):
                out[("random", r)] = random_masks(valid, rhos, rng)
        if "stopwords" in methods:
            for r, m in enumerate(_jitter_topk([[float(is_content(w)) for w in ws] for ws in slot_text], valid, rhos, rngs)):
                out[("stopwords", r)] = m
        if tfidf is not None:
            sc = np.full(valid.shape, -np.inf)
            for b, ws in enumerate(slot_text):
                sc[b, : len(ws)] = tfidf.score(ws)
            out[("tfidf", 0)] = topk_masks(sc, valid, rhos)
        for name, model_id, fn in (("entities", NER_TAGGER, lambda t: float(t != "O")), ("pos", POS_TAGGER, lambda t: POS_TIER.get(t, 0.0))):
            if name not in methods:
                continue
            taggers.setdefault(name, WordTagger(model_id, device))
            score_lists = [[fn(x) for x in tg] for tg in taggers[name].tags(slot_text)]
            for r, m in enumerate(_jitter_topk(score_lists, valid, rhos, rngs)):
                out[(name, r)] = m
        return out

    if target == "stsb":
        full_score, task_curves, fid_curves, lengths, disc, spans = _run_stsb(encoder, tok, task, False, rhos, bs, device, mask_fn, track_disc=True)
        meta = {"encoder": "SBERT", "dataset": "STS-B", "metric": "Spearman", "fidelity_metric": "Spearman vs full"}
    elif target == "beir":
        full_score, task_curves, fid_curves, lengths, disc, spans = _run_beir(encoder, tok, task, True, cfg.eval.beir_datasets, rhos, bs, int(cfg.eval.doc_batch_size), device, mask_fn, track_disc=True)
        meta = {"encoder": "E5", "dataset": "BEIR", "metric": "nDCG@10", "fidelity_metric": "Top-10 overlap"}
    else:
        full_score, task_curves, fid_curves, lengths, disc, spans = _run_pile(encoder, tok, cfg.paths.cache_dir, rhos, bs, device, mask_fn, track_disc=True)
        meta = {"encoder": "Pythia-410M", "dataset": "The Pile", "metric": "next-token accuracy", "fidelity_metric": "Top-1 agreement"}

    payload = {
        **meta, "mask": mask_mode, "rhos": rhos, "full": full_score,
        "methods": task_curves, "fidelity": fid_curves,
        "length_terciles": _summarize_terciles(lengths, disc, rhos, corpus=meta["dataset"], spans=spans),
        "stability": stab.summarize(),
    }
    suffix = "" if str(cfg.eval.selector_tag) == "default" else f"_{cfg.eval.selector_tag}"
    out = _preservation_dir(cfg) / f"{task}{suffix}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}", flush=True)
    return out


def eval_transfer(cfg) -> Path:
    fam = canonical_family(str(cfg.encoder.family))
    target = str(cfg.eval.transfer_target)
    sources = [str(s) for s in cfg.eval.transfer_sources]
    device = str(cfg.runtime.device)
    rhos = [float(r) for r in cfg.eval.rhos]
    mask_mode = str(cfg.eval.mask)
    bs = int(cfg.eval.batch_size)

    encoder, tok = build_encoder(fam, cfg.encoder.name, cfg.encoder.pooling, device=device)
    sels = {ds: _load_selectors(cfg, ds, fam, encoder, device) for ds in sources}
    groups: dict[bool, list[str]] = {}
    for ds, ms in sels.items():
        groups.setdefault(bool(ms[0].keep_special), []).append(ds)

    results: dict[str, list] = {}
    full_score = 0.0
    metric = {"stsb": "Spearman", "beir": "nDCG@10", "pile": "next-token accuracy"}[target]

    for g_idx, (keep_sp, ds_group) in enumerate(groups.items()):
        rngs = [np.random.default_rng(int(cfg.eval.random_seed) + r) for r in range(int(cfg.eval.random_draws))]

        def mask_fn(ids, attn, w_eff, raw_wids, valid, emb, slot_text, ds_group=ds_group, rngs=rngs, do_rnd=(g_idx == 0)):
            out = {}
            for ds in ds_group:
                for s, m in enumerate(sels[ds]):
                    out[(ds, s)] = m.select_words(emb, raw_wids, rhos, mask=mask_mode).cpu().numpy()
            if do_rnd:
                for r, rng in enumerate(rngs):
                    out[("random", r)] = random_masks(valid, rhos, rng)
            return out

        if target == "stsb":
            full_score, curves, *_ = _run_stsb(encoder, tok, fam, keep_sp, rhos, bs, device, mask_fn)
        elif target == "beir":
            full_score, curves, *_ = _run_beir(encoder, tok, fam, keep_sp, cfg.eval.beir_datasets, rhos, bs, int(cfg.eval.doc_batch_size), device, mask_fn)
        else:
            full_score, curves, *_ = _run_pile(encoder, tok, cfg.paths.cache_dir, rhos, bs, device, mask_fn)
        results.update(curves)

    payload = {
        "encoder": fam, "target": target, "selector_tag": str(cfg.eval.selector_tag),
        "metric": metric, "mask": mask_mode, "rhos": rhos, "full": full_score, "sources": results,
    }
    suffix = "" if str(cfg.eval.selector_tag) == "default" else f"_{cfg.eval.selector_tag}"
    out = _preservation_dir(cfg) / f"transfer_{fam}_on_{target}{suffix}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}", flush=True)
    return out
