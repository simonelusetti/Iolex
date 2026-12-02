"""Representation preservation (Fig. 2a-c, fidelity, length terciles, stability) and flexible transfer (Fig. 2d)."""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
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
    random_masks,
    slot_words,
    topk_masks,
)
from .data import (
    build_beir_queries,
    collate_batch,
    encode_word_batch,
    load_beir,
    load_pile_test,
    load_tokenized_dataset,
)
from .encoders import SentenceEncoder, build_encoder, canonical_family
from .train import load_trained_selector, selector_dir
from .words import protect_last_word, scatter_word_to_tokens, word_valid
from omegaconf import OmegaConf

ENCODER_DISPLAY = {"sbert": "SBERT", "e5": "E5", "pythia": "Pythia-410M"}
HOME_DATASET = {"sbert": "stsb", "e5": "beir_queries", "pythia": "pile_causal"}


def _preservation_dir(cfg) -> Path:
    d = Path(cfg.paths.output_dir) / "preservation"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load_selectors(cfg, dataset: str, family: str, encoder: SentenceEncoder, device: str) -> list:
    tag = str(cfg.eval.selector_tag)
    models = []
    for seed in cfg.eval.seeds:
        d = selector_dir(cfg, dataset=dataset, family=family, seed=int(seed), tag=tag)
        if d.exists():
            models.append(load_trained_selector(d, encoder, device))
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
def _embed_beir_docs(encoder: SentenceEncoder, tokenizer, docs: list[str], device: str, bs: int) -> torch.Tensor:
    is_e5 = encoder.family == "e5"
    max_len = 512 if is_e5 else 256
    out = []
    for i in range(0, len(docs), bs):
        batch = ["passage: " + d for d in docs[i : i + bs]] if is_e5 else docs[i : i + bs]
        enc = tokenizer(batch, add_special_tokens=is_e5, truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
        out.append(encoder.embed(enc["input_ids"], enc["attention_mask"]))
    return torch.cat(out, dim=0)


@torch.no_grad()
def _next_log_probs(encoder: SentenceEncoder, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    states = encoder.token_embeddings(ids, mask)
    return torch.log_softmax(encoder.next_token_logits(states[:, -1]).float(), dim=-1)


def _token_mask(g_word: torch.Tensor, wids: torch.Tensor, attn: torch.Tensor, keep_nonword: bool) -> torch.Tensor:
    tok = scatter_word_to_tokens(g_word, wids)
    if keep_nonword:
        tok = torch.where(wids >= 0, tok, ((wids < 0) & attn.bool()).float())
    return tok * attn.float()


class _StabilityTracker:
    """Accumulates nesting across [0.1..1.0] and inter-seed Jaccard overlap from hard selector masks."""

    def __init__(self, n_seeds: int, rhos: list[float]) -> None:
        self.rhos = list(rhos) + ([] if any(abs(r - 1.0) < 1e-6 for r in rhos) else [1.0])
        self.s = n_seeds
        self.r = len(self.rhos)
        self.pairs = list(combinations(range(n_seeds), 2))
        self.kept_i = np.zeros((n_seeds, self.r - 1))
        self.kept_both = np.zeros((n_seeds, self.r - 1))
        self.fully_nested = np.zeros(n_seeds)
        self.n_inputs = 0
        self.inter = np.zeros(self.r)
        self.union = np.zeros(self.r)
        self.r_inter = np.zeros(self.r)
        self.r_union = np.zeros(self.r)

    def update(self, emb: torch.Tensor, raw_wids: torch.Tensor, valid: np.ndarray, selectors: list) -> None:
        if not selectors:
            return
        with torch.no_grad():
            gs = [m.select_words(emb, raw_wids, self.rhos, mask="hard").cpu().numpy().astype(bool) for m in selectors]
        self.n_inputs += len(valid)
        for s, g in enumerate(gs):
            self.kept_i[s] += g[:-1].sum((1, 2))
            self.kept_both[s] += (g[:-1] & g[1:]).sum((1, 2))
            self.fully_nested[s] += ((g[:-1] & ~g[1:]).sum((0, 2)) == 0).sum()
        for a, b in self.pairs:
            self.inter += (gs[a] & gs[b]).sum((1, 2))
            self.union += (gs[a] | gs[b]).sum((1, 2))
        n = valid.sum(1).astype(float)
        k = gs[0].sum(2).astype(float)
        e_int = np.where(n > 0, (k**2) / np.maximum(n, 1.0), 0.0)
        self.r_inter += len(self.pairs) * e_int.sum(1)
        self.r_union += len(self.pairs) * (2.0 * k - e_int).sum(1)

    def summarize(self) -> dict | None:
        if self.n_inputs == 0:
            return None
        nest = self.kept_both.sum(1) / np.maximum(self.kept_i.sum(1), 1.0)
        out = {
            "inputs": int(self.n_inputs),
            "nesting_mean": float(nest.mean()),
            "nesting_std": float(nest.std(ddof=1)) if self.s > 1 else 0.0,
            "inputs_fully_nested": float((self.fully_nested / self.n_inputs).mean()),
            "rhos": self.rhos[:-1],
            "seed_jaccard": [float(self.inter[i] / max(1.0, self.union[i])) for i in range(self.r - 1)] if self.pairs else [],
            "random_jaccard": [float(self.r_inter[i] / max(1.0, self.r_union[i])) for i in range(self.r - 1)] if self.pairs else [],
        }
        return out


def _summarize_terciles(
    lengths: list[int],
    disc: dict[tuple[str, int], list[list[float]]],
    rhos: list[float],
    corpus: str,
    spans: dict[str, tuple[int, int]] | None = None,
) -> list[dict]:
    """Compute discrepancy % change (selector vs random) across short/medium/long input terciles."""
    sel_keys = [k for k in disc if k[0] == "selector"]
    rnd_keys = [k for k in disc if k[0] == "random"]
    if not sel_keys or not rnd_keys or not lengths:
        return []
    groups = [(corpus, slice(None))] + [(name, slice(lo, hi)) for name, (lo, hi) in (spans or {}).items()]
    rows = []
    for gname, sl in groups:
        n_arr = np.asarray(lengths[sl], dtype=float)
        if n_arr.size == 0:
            continue
        c1, c2 = np.quantile(n_arr, [1 / 3, 2 / 3])
        masks = {"short": n_arr <= c1, "medium": (n_arr > c1) & (n_arr <= c2), "long": n_arr > c2}
        for target_rho in (0.3, 0.5, 0.7):
            matches = [i for i, r in enumerate(rhos) if abs(r - target_rho) < 1e-6]
            if not matches:
                continue
            r_idx = matches[0]
            rnd_d = np.mean([np.asarray(disc[k][r_idx][sl]) for k in rnd_keys], axis=0)
            sel_ds = [np.asarray(disc[k][r_idx][sl]) for k in sel_keys]
            for name, m in masks.items():
                if not m.any():
                    continue
                d_rnd = float(rnd_d[m].mean())
                per_seed = [100.0 * (float(sd[m].mean()) / d_rnd - 1.0) for sd in sel_ds]
                rows.append({
                    "corpus": gname,
                    "rho": target_rho,
                    "tercile": name,
                    "cut_low": float(c1),
                    "cut_high": float(c2),
                    "D_random": d_rnd,
                    "D_selector": float(np.mean([sd[m].mean() for sd in sel_ds])),
                    "change_pct_mean": float(np.mean(per_seed)),
                    "change_pct_std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
                })
    return rows


def _batch_masks(
    methods: set[str],
    ids: torch.Tensor,
    attn: torch.Tensor,
    wids: torch.Tensor,
    raw_wids: torch.Tensor,
    valid: np.ndarray,
    slot_text: list[list[str]],
    rhos: list[float],
    mask_mode: str,
    emb: torch.Tensor | None,
    selectors: list,
    prunepert,
    tfidf: TFIDF | None,
    taggers: dict[str, WordTagger],
    rngs: list[np.random.Generator],
    device: str,
) -> dict[tuple[str, int], np.ndarray]:
    out: dict[tuple[str, int], np.ndarray] = {}
    if "selector" in methods:
        for s, m in enumerate(selectors):
            out[("selector", s)] = m.select_words(emb, raw_wids, rhos, mask=mask_mode).cpu().numpy()

    if "prunepert" in methods and prunepert is not None:
        bb, scorers = prunepert
        for s, sc_model in enumerate(scorers):
            ws = sc_model.word_scores(bb, ids, attn, wids).cpu().numpy()
            out[("prunepert", s)] = topk_masks(np.where(valid, ws, -np.inf), valid, rhos)

    if "random" in methods:
        for r, rng in enumerate(rngs):
            out[("random", r)] = random_masks(valid, rhos, rng)

    if "stopwords" in methods and tfidf is not None:
        for r, rng in enumerate(rngs):
            sc = np.full(valid.shape, -np.inf)
            for b, ws in enumerate(slot_text):
                sc[b, : len(ws)] = [float(tfidf.is_content(w)) + 0.5 * rng.random() for w in ws]
            out[("stopwords", r)] = topk_masks(sc, valid, rhos)

    if "tfidf" in methods and tfidf is not None:
        sc = np.full(valid.shape, -np.inf)
        for b, ws in enumerate(slot_text):
            sc[b, : len(ws)] = tfidf.tfidf(ws)
        out[("tfidf", 0)] = topk_masks(sc, valid, rhos)

    for name, model_id, score_fn in (
        ("entities", NER_TAGGER, lambda t: float(t != "O")),
        ("pos", POS_TAGGER, lambda t: POS_TIER.get(t, 0.0)),
    ):
        if name not in methods:
            continue
        if name not in taggers:
            taggers[name] = WordTagger(model_id, device)
        tags = taggers[name].tags(slot_text)
        for r, rng in enumerate(rngs):
            sc = np.full(valid.shape, -np.inf)
            for b, tg in enumerate(tags):
                sc[b, : len(tg)] = [score_fn(x) + 0.5 * rng.random() for x in tg]
            out[(name, r)] = topk_masks(sc, valid, rhos)

    return out


# ---------------------------------------------------------------------------
# Stage: preservation (Fig. 2a-c + fidelity + length terciles + stability)
# ---------------------------------------------------------------------------

def eval_preservation(cfg) -> Path:
    task = str(cfg.eval.task)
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

    stab = _StabilityTracker(len(selectors), rhos)
    lengths: list[int] = []
    disc: dict[tuple[str, int], list[list[float]]] = {}
    tercile_spans: dict[str, tuple[int, int]] = {}

    if task == "sbert":
        tr = load_dataset("sentence-transformers/stsb", split="train")
        tfidf = TFIDF([s.split() for s in list(tr["sentence1"]) + list(tr["sentence2"])]) if methods & {"tfidf", "stopwords"} else None
        ds = load_dataset("sentence-transformers/stsb", split="validation")
        s1, s2, y = list(ds["sentence1"]), list(ds["sentence2"]), np.array(ds["score"])

        cos: dict[tuple[str, int], list[list[float]]] = {}
        full_cos: list[float] = []
        for i in range(0, len(s1), bs):
            b1, b2 = s1[i : i + bs], s2[i : i + bs]
            ids, attn, wids = encode_word_batch(tok, b1, "sbert", device, keep_special=False, max_length=510)
            ids2, attn2, _ = encode_word_batch(tok, b2, "sbert", device, keep_special=False, max_length=510)
            valid = word_valid(wids).bool().cpu().numpy()
            lengths.extend(valid.sum(1).astype(int).tolist())
            with torch.no_grad():
                emb1 = encoder.token_embeddings(ids, attn)
                e1_full = torch.nn.functional.normalize(encoder.pool_full(emb1, attn), dim=-1)
                e2 = encoder.embed(ids2, attn2)
                full_cos.extend((e1_full * e2).sum(-1).cpu().tolist())
            stab.update(emb1, wids, valid, selectors)
            slot_text = [[t.split()[j] for j in slot_words(wids[b])] for b, t in enumerate(b1)]
            g_all = _batch_masks(methods, ids, attn, wids, wids, valid, slot_text, rhos, mask_mode, emb1, selectors, prunepert, tfidf, taggers, rngs, device)
            with torch.no_grad():
                for key, g in g_all.items():
                    gt = torch.as_tensor(g, device=device)
                    cbuf = cos.setdefault(key, [[] for _ in rhos])
                    dbuf = disc.setdefault(key, [[] for _ in rhos]) if key[0] in ("selector", "random") else None
                    for r in range(len(rhos)):
                        ec = encoder.embed(ids, attn, _token_mask(gt[r], wids, attn, keep_nonword=False))
                        cbuf[r].extend((ec * e2).sum(-1).cpu().tolist())
                        if dbuf is not None:
                            dbuf[r].extend((1.0 - (ec * e1_full).sum(-1)).cpu().tolist())

        full_score = float(spearmanr(full_cos, y)[0])
        task_curves, fid_curves = {}, {}
        for (mname, _), vals in sorted(cos.items()):
            task_curves.setdefault(mname, []).append([float(spearmanr(vals[r], y)[0]) for r in range(len(rhos))])
            fid_curves.setdefault(mname, []).append([float(spearmanr(vals[r], full_cos)[0]) for r in range(len(rhos))])
        meta = {"encoder": "SBERT", "dataset": "STS-B", "metric": "Spearman", "fidelity_metric": "Spearman vs full"}

    elif task == "e5":
        tfidf = TFIDF(list(build_beir_queries()["train"]["tokens"])) if methods & {"tfidf", "stopwords"} else None
        per_set_ndcg: dict[str, list[np.ndarray]] = {}
        per_set_ov: dict[str, list[np.ndarray]] = {}
        fulls = []
        for bname in cfg.eval.beir_datasets:
            span_lo = len(lengths)
            doc_ids, docs, qids, qtexts, qrels = load_beir(str(bname))
            D = _embed_beir_docs(encoder, tok, docs, device, int(cfg.eval.doc_batch_size))
            Q_full, Q_by_key = [], {}
            for i in range(0, len(qtexts), bs):
                bt = qtexts[i : i + bs]
                ids, attn, wids = encode_word_batch(tok, bt, "e5", device, keep_special=True, max_length=500)
                valid = word_valid(wids).bool().cpu().numpy()
                lengths.extend(valid.sum(1).astype(int).tolist())
                with torch.no_grad():
                    emb = encoder.token_embeddings(ids, attn)
                    q_f = torch.nn.functional.normalize(encoder.pool_full(emb, attn), dim=-1)
                    Q_full.append(q_f)
                stab.update(emb, wids, valid, selectors)
                slot_text = [[t.split()[j] for j in slot_words(wids[b])] for b, t in enumerate(bt)]
                g_all = _batch_masks(methods, ids, attn, wids, wids, valid, slot_text, rhos, mask_mode, emb, selectors, prunepert, tfidf, taggers, rngs, device)
                with torch.no_grad():
                    for key, g in g_all.items():
                        gt = torch.as_tensor(g, device=device)
                        qbuf = Q_by_key.setdefault(key, [[] for _ in rhos])
                        dbuf = disc.setdefault(key, [[] for _ in rhos]) if key[0] in ("selector", "random") else None
                        for r in range(len(rhos)):
                            qc = encoder.embed(ids, attn, _token_mask(gt[r], wids, attn, keep_nonword=True))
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
            tercile_spans[str(bname)] = (span_lo, len(lengths))

        full_score = float(np.mean(fulls))
        task_curves = {m: np.mean(v, axis=0).tolist() for m, v in per_set_ndcg.items()}
        fid_curves = {m: np.mean(v, axis=0).tolist() for m, v in per_set_ov.items()}
        meta = {"encoder": "E5", "dataset": "BEIR", "metric": "nDCG@10", "fidelity_metric": "Top-10 overlap"}

    else:  # pythia
        def _frags(ids_row: list[int], wid_row: list[int]) -> dict[int, str]:
            toks = tok.convert_ids_to_tokens(ids_row)
            groups: dict[int, list[str]] = {}
            for t, w in zip(toks, wid_row):
                if w is not None and w >= 0:
                    groups.setdefault(int(w), []).append(t)
            return {k: tok.convert_tokens_to_string(v) for k, v in groups.items()}

        tfidf = None
        if methods & {"tfidf", "stopwords"}:
            tr_ds = load_tokenized_dataset("pile_causal", "pythia", tok, cfg.paths.cache_dir, max_length=128, keep_special=True)["train"]
            tfidf = TFIDF([list(_frags(r["ids"], r["word_ids"]).values()) for r in tr_ds])

        loader = DataLoader(load_pile_test(tok, cfg.paths.cache_dir), batch_size=bs, shuffle=False, collate_fn=collate_batch)
        acc_by_key: dict[tuple[str, int], list[list[float]]] = {}
        top1_by_key: dict[tuple[str, int], list[list[float]]] = {}
        full_acc: list[float] = []

        for batch in loader:
            ids = batch["ids"].to(device)
            attn = batch["attn_mask"].to(device)
            w_raw = batch["word_ids"].to(device)
            target = batch["target_id"].to(device)
            wp = protect_last_word(w_raw)
            valid = word_valid(wp).bool().cpu().numpy()
            lengths.extend(valid.sum(1).astype(int).tolist())

            with torch.no_grad():
                emb = encoder.token_embeddings(ids, attn.float())
                ref = torch.log_softmax(encoder.next_token_logits(emb[:, -1]).float(), dim=-1)
                full_acc.extend((ref.argmax(-1) == target).float().cpu().tolist())
            stab.update(emb, w_raw, valid, selectors)
            slot_text = [[(fr := _frags(ids[b].tolist(), batch["word_ids"][b].tolist()))[j] for j in slot_words(wp[b])] for b in range(ids.size(0))]
            g_all = _batch_masks(methods, ids, attn, wp, w_raw, valid, slot_text, rhos, mask_mode, emb, selectors, prunepert, tfidf, taggers, rngs, device)
            with torch.no_grad():
                for key, g in g_all.items():
                    gt = torch.as_tensor(g, device=device)
                    abuf = acc_by_key.setdefault(key, [[] for _ in rhos])
                    tbuf = top1_by_key.setdefault(key, [[] for _ in rhos])
                    dbuf = disc.setdefault(key, [[] for _ in rhos]) if key[0] in ("selector", "random") else None
                    for r in range(len(rhos)):
                        lp = _next_log_probs(encoder, ids, _token_mask(gt[r], wp, attn, keep_nonword=True))
                        abuf[r].extend((lp.argmax(-1) == target).float().cpu().tolist())
                        tbuf[r].extend((lp.argmax(-1) == ref.argmax(-1)).float().cpu().tolist())
                        if dbuf is not None:
                            dbuf[r].extend((ref.exp() * (ref - lp)).sum(-1).cpu().tolist())

        full_score = float(np.mean(full_acc))
        task_curves, fid_curves = {}, {}
        for (mname, run_idx), vals in sorted(acc_by_key.items()):
            task_curves.setdefault(mname, []).append([float(np.mean(vals[r])) for r in range(len(rhos))])
            fid_curves.setdefault(mname, []).append([float(np.mean(top1_by_key[(mname, run_idx)][r])) for r in range(len(rhos))])
        meta = {"encoder": "Pythia-410M", "dataset": "The Pile", "metric": "next-token accuracy", "fidelity_metric": "Top-1 agreement"}

    payload = {
        **meta,
        "mask": mask_mode,
        "rhos": rhos,
        "full": full_score,
        "methods": task_curves,
        "fidelity": fid_curves,
        "length_terciles": _summarize_terciles(lengths, disc, rhos, corpus=meta["dataset"], spans=tercile_spans),
        "stability": stab.summarize(),
    }
    suffix = "" if str(cfg.eval.selector_tag) == "default" else f"_{cfg.eval.selector_tag}"
    out = _preservation_dir(cfg) / f"{task}{suffix}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Stage: transfer (flexible cross-corpus / cross-task transfer: any encoder,
# source training datasets, and target task in {beir, stsb, pile})
# ---------------------------------------------------------------------------

def _source_keep_special(cfg, dataset: str, family: str) -> bool:
    tag = str(cfg.eval.selector_tag)
    for seed in cfg.eval.seeds:
        p = selector_dir(cfg, dataset=dataset, family=family, seed=int(seed), tag=tag) / "config.yaml"
        if p.exists():
            return bool(OmegaConf.load(p).selector.keep_special)
    return family == "e5"


def eval_transfer(cfg) -> Path:
    fam = canonical_family(str(cfg.encoder.family))
    target = str(cfg.eval.transfer_target)
    sources = [str(s) for s in cfg.eval.transfer_sources]
    device = str(cfg.runtime.device)
    rhos = [float(r) for r in cfg.eval.rhos]
    mask_mode = str(cfg.eval.mask)
    bs = int(cfg.eval.batch_size)
    keep_nonword = fam != "sbert"

    encoder, tok = build_encoder(fam, cfg.encoder.name, cfg.encoder.pooling, device=device)
    sels = {ds: _load_selectors(cfg, ds, fam, encoder, device) for ds in sources}
    src_special = {ds: _source_keep_special(cfg, ds, fam) for ds in sources}
    default_special = any(src_special.values()) if fam != "sbert" else False

    results: dict[str, list[list[float]]] = {}

    if target == "stsb":
        ds = load_dataset("sentence-transformers/stsb", split="validation")
        s1, s2, y = list(ds["sentence1"]), list(ds["sentence2"]), np.array(ds["score"])

        @torch.no_grad()
        def _eval_stsb(select_fn, keep_sp: bool) -> tuple[float, list[float]]:
            full_c, comp_c = [], [[] for _ in rhos]
            for i in range(0, len(s1), bs):
                ids1, a1, w1 = encode_word_batch(tok, s1[i : i + bs], fam, device, keep_special=keep_sp, max_length=500)
                ids2, a2, _ = encode_word_batch(tok, s2[i : i + bs], fam, device, keep_special=keep_sp, max_length=500)
                e2 = encoder.embed(ids2, a2)
                full_c.extend((encoder.embed(ids1, a1) * e2).sum(-1).cpu().tolist())
                w_eff = protect_last_word(w1) if fam == "pythia" else w1
                g = select_fn(ids1, a1, w1, w_eff)
                for r in range(len(rhos)):
                    m = _token_mask(g[r], w_eff, a1, keep_nonword=keep_nonword)
                    comp_c[r].extend((encoder.embed(ids1, a1, m) * e2).sum(-1).cpu().tolist())
            return float(spearmanr(full_c, y)[0]), [float(spearmanr(comp_c[r], y)[0]) for r in range(len(rhos))]

        full_score = 0.0
        for name, models in sels.items():
            curves = []
            for m in models:
                full_score, curve = _eval_stsb(lambda i, a, w, _we, m=m: m.select_words(encoder.token_embeddings(i, a), w, rhos, mask=mask_mode), src_special[name])
                curves.append(curve)
            results[name] = curves

        results["random"] = []
        for draw in range(int(cfg.eval.random_draws)):
            rng = np.random.default_rng(int(cfg.eval.random_seed) + draw)
            _, curve = _eval_stsb(lambda i, a, w, we, rng=rng: torch.as_tensor(random_masks(word_valid(we).bool().cpu().numpy(), rhos, rng), device=device), default_special)
            results["random"].append(curve)
        metric = "Spearman"

    elif target == "beir":
        per_set: dict[str, list[np.ndarray]] = {}
        fulls = []
        for bname in cfg.eval.beir_datasets:
            doc_ids, docs, qids, qtexts, qrels = load_beir(str(bname))
            D = _embed_beir_docs(encoder, tok, docs, device, int(cfg.eval.doc_batch_size))

            @torch.no_grad()
            def _eval_beir(select_fn, keep_sp: bool) -> list[float]:
                qs = [[] for _ in rhos]
                for i in range(0, len(qtexts), bs):
                    ids, a, w = encode_word_batch(tok, qtexts[i : i + bs], fam, device, keep_special=keep_sp, max_length=500)
                    w_eff = protect_last_word(w) if fam == "pythia" else w
                    g = select_fn(ids, a, w, w_eff)
                    for r in range(len(rhos)):
                        qs[r].append(encoder.embed(ids, a, _token_mask(g[r], w_eff, a, keep_nonword=keep_nonword)))
                return [_ndcg10(torch.cat(qs[r], dim=0) @ D.T, doc_ids, qids, qrels) for r in range(len(rhos))]

            q_full = []
            with torch.no_grad():
                for i in range(0, len(qtexts), bs):
                    ids, a, _ = encode_word_batch(tok, qtexts[i : i + bs], fam, device, keep_special=default_special, max_length=500)
                    q_full.append(encoder.embed(ids, a))
            fulls.append(_ndcg10(torch.cat(q_full, dim=0) @ D.T, doc_ids, qids, qrels))

            for name, models in sels.items():
                curves = [_eval_beir(lambda i, a, w, _we, m=m: m.select_words(encoder.token_embeddings(i, a), w, rhos, mask=mask_mode), src_special[name]) for m in models]
                per_set.setdefault(name, []).append(np.array(curves))

            rand_curves = []
            for draw in range(int(cfg.eval.random_draws)):
                rng = np.random.default_rng(int(cfg.eval.random_seed) + draw)
                rand_curves.append(_eval_beir(lambda i, a, w, we, rng=rng: torch.as_tensor(random_masks(word_valid(we).bool().cpu().numpy(), rhos, rng), device=device), default_special))
            per_set.setdefault("random", []).append(np.array(rand_curves))

        full_score = float(np.mean(fulls))
        results = {name: np.mean(vals, axis=0).tolist() for name, vals in per_set.items()}
        metric = "nDCG@10"

    elif target == "pile":
        loader = DataLoader(load_pile_test(tok, cfg.paths.cache_dir), batch_size=min(bs, 8), shuffle=False, collate_fn=collate_batch)

        @torch.no_grad()
        def _eval_pile(select_fn) -> tuple[float, list[float]]:
            full_a, comp_a = [], [[] for _ in rhos]
            for batch in loader:
                ids, a, w_raw, tgt = batch["ids"].to(device), batch["attn_mask"].to(device), batch["word_ids"].to(device), batch["target_id"].to(device)
                wp = protect_last_word(w_raw)
                ref = _next_log_probs(encoder, ids, a.float())
                full_a.extend((ref.argmax(-1) == tgt).float().cpu().tolist())
                g = select_fn(ids, a, w_raw, wp)
                for r in range(len(rhos)):
                    lp = _next_log_probs(encoder, ids, _token_mask(g[r], wp, a, keep_nonword=True))
                    comp_a[r].extend((lp.argmax(-1) == tgt).float().cpu().tolist())
            return float(np.mean(full_a)), [float(np.mean(comp_a[r])) for r in range(len(rhos))]

        full_score = 0.0
        for name, models in sels.items():
            curves = []
            for m in models:
                full_score, curve = _eval_pile(lambda i, a, w, _wp, m=m: m.select_words(encoder.token_embeddings(i, a.float()), w, rhos, mask=mask_mode))
                curves.append(curve)
            results[name] = curves

        results["random"] = []
        for draw in range(int(cfg.eval.random_draws)):
            rng = np.random.default_rng(int(cfg.eval.random_seed) + draw)
            _, curve = _eval_pile(lambda i, a, w, wp, rng=rng: torch.as_tensor(random_masks(word_valid(wp).bool().cpu().numpy(), rhos, rng), device=device))
            results["random"].append(curve)
        metric = "next-token accuracy"
    else:
        raise ValueError(f"Unknown transfer_target: {target!r} (expected beir, stsb, or pile)")

    payload = {
        "encoder": fam,
        "target": target,
        "selector_tag": str(cfg.eval.selector_tag),
        "metric": metric,
        "mask": mask_mode,
        "rhos": rhos,
        "full": full_score,
        "sources": results,
    }
    suffix = "" if str(cfg.eval.selector_tag) == "default" else f"_{cfg.eval.selector_tag}"
    out = _preservation_dir(cfg) / f"transfer_{fam}_on_{target}{suffix}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}", flush=True)
    return out
