"""On-the-fly exact CMH preference tests, grounding CIs, supplementary tables, and Figs. 2-5 + Fidelity."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import FuncNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.signal import fftconvolve
from scipy.stats import hypergeom

from .data import ENTITY_TAGS_CONLL2003
from .models import ENCODER_DISPLAY
from .train import per_tag_f1, selector_dir, tagger_dir

EXCLUDE_TAGS = {"O", "not rationale", "-100"}
ENCODER_COLOR = {"SBERT": "#0072B2", "E5": "#E69F00", "Pythia-410M": "#009E73"}
ENCODER_MARKER = {"SBERT": "o", "E5": "s", "Pythia-410M": "^"}
CORPUS_DISPLAY = {
    "stsb": "STS-B", "wikiann": "WikiANN", "conll2003": "CoNLL-2003",
    "conll2000": "CoNLL-2000", "movie_rationales": "Movie Reviews",
    "beir_queries": "BEIR", "pile_causal": "The Pile",
}
CORPUS_COLOR = {
    "stsb": "#0072B2", "wikiann": "#E69F00", "conll2003": "#009E73",
    "conll2000": "#BCBD22", "movie_rationales": "#E377C2",
    "beir_queries": "#D55E00", "pile_causal": "#6A3D9A",
}
BASELINES = [
    ("prunepert", "PrunePert", "#6A3D9A", "v"),
    ("pos", "POS", "#CC79A7", "D"),
    ("tfidf", "TF-IDF", "#8C564B", "s"),
    ("stopwords", "Stopwords", "#56B4E9", "^"),
    ("entities", "Entities first", "#D55E00", "P"),
]


# ---------------------------------------------------------------------------
# Exact Cochran-Mantel-Haenszel preference test (hypergeometric convolution)
# ---------------------------------------------------------------------------

def _norm_conv(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    c = np.clip(fftconvolve(a, b) if a.size * b.size > 4096 else np.convolve(a, b), 0.0, None)
    return c / c.sum()


def _conv_power(pmf: np.ndarray, m: int) -> np.ndarray:
    res, base = None, pmf
    while m:
        if m & 1:
            res = base if res is None else _norm_conv(res, base)
        m >>= 1
        if m:
            base = _norm_conv(base, base)
    return res


def _exact_null(n_vals, c_vals, k_vals) -> np.ndarray:
    groups = Counter((int(n), int(c), int(k)) for n, c, k in zip(n_vals, c_vals, k_vals) if c > 0 and k > 0)
    if not groups:
        return np.array([1.0])
    pmfs = []
    for (n, c, k), mult in groups.items():
        lo, hi = max(0, k - n + c), min(c, k)
        sup = hypergeom.pmf(np.arange(lo, hi + 1), n, c, k)
        base = np.zeros(hi + 1)
        base[lo : hi + 1] = sup / sup.sum()
        pmfs.append(_conv_power(base, mult))
    while len(pmfs) > 1:
        pmfs = [_norm_conv(pmfs[i], pmfs[i + 1]) for i in range(0, len(pmfs) - 1, 2)] + ([pmfs[-1]] if len(pmfs) % 2 else [])
    return pmfs[0]


def run_exact_preference_test(labels: np.ndarray, sids: np.ndarray, selected: np.ndarray, rhos: list[float], label_names: list[str], alpha: float = 0.05) -> dict:
    """Exact CMH test per (tag, rho) over selectable words with Bonferroni correction."""
    n_sent = int(sids.max()) + 1 if sids.size else 0
    n_all = np.bincount(sids, minlength=n_sent)
    valid_labels = sorted(set(label_names) - {"-100"})
    name_to_idx = {n: i for i, n in enumerate(label_names)}
    thresh = alpha / (len(valid_labels) * len(rhos)) if valid_labels and rhos else 0.0

    rows = []
    for r_idx, rho in enumerate(rhos):
        k_all = np.where(n_all > 0, np.maximum(np.round(rho * n_all).astype(np.int64), 1), 0)
        sel_r = selected[r_idx].astype(bool)
        cells = {}
        for tag in valid_labels:
            is_t = labels == name_to_idx[tag]
            total = int(is_t.sum())
            if total == 0:
                continue
            c_all = np.bincount(sids[is_t], minlength=n_sent)
            nz = c_all > 0
            pmf = _exact_null(n_all[nz], c_all[nz], k_all[nz])
            obs = int(sel_r[is_t].sum())
            e0 = float(np.dot(np.arange(pmf.size), pmf))
            p_obs = float(pmf[obs]) if 0 <= obs < pmf.size else 0.0
            p_val = min(1.0, max(float(pmf[pmf <= p_obs + 1e-15].sum()), float(np.finfo(float).tiny)))
            cells[tag] = {"net_effect": (obs - e0) / total, "significant": p_val < thresh}
        rows.append(cells)
    return {"rhos": [round(float(r), 1) for r in rhos], "rows": rows}


# ---------------------------------------------------------------------------
# Shared plotting & table helpers
# ---------------------------------------------------------------------------

def _band(ax, x, curves, label, color, ls="-", marker="o"):
    arr = np.asarray(curves, dtype=float)
    m, s = arr.mean(0), arr.std(0)
    ax.plot(x, m, marker=marker, ms=4, lw=2.0, ls=ls, color=color, label=label)
    ax.fill_between(x, m - s, m + s, alpha=0.18, color=color, lw=0)


def _style_axis(ax, xlabel: str = "ρ"):
    ax.grid(True, color="#DDDDDD", lw=0.8, zorder=0)
    for sp in ax.spines.values():
        sp.set_color("#BBBBBB")
    if xlabel:
        ax.set_xlabel(xlabel)


def _draw_method_curves(ax, rhos, curves_dict: dict, enc_color: str, full: float | None = None):
    if "selector" in curves_dict:
        _band(ax, rhos, curves_dict["selector"], "selector", enc_color)
    for m, lab, mcol, mk in BASELINES:
        if m in curves_dict:
            ax.plot(rhos, np.mean(curves_dict[m], axis=0), marker=mk, ms=4, lw=1.4, color=mcol, label=lab)
    if "random" in curves_dict:
        _band(ax, rhos, curves_dict["random"], "random", "#999999", ls="--", marker="x")
    if full is not None:
        ax.axhline(full, color=enc_color, ls=":", lw=2.0, label="full input")


def _method_legend(fig, include_full: bool):
    handles = [Line2D([], [], color="#555555", marker="o", ms=4, lw=2, label="selector")]
    handles += [Line2D([], [], color=c, marker=mk, ms=4, lw=1.4, label=lab) for _, lab, c, mk in BASELINES]
    handles += [Line2D([], [], color="#999999", ls="--", marker="x", ms=4, lw=2, label="random")]
    if include_full:
        handles.append(Line2D([], [], color="#555555", ls=":", lw=2, label="full input"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=10)


def _flat_grey_cmap_norm(vmax: float, grey_half: float = 0.05):
    cmap = LinearSegmentedColormap.from_list(
        "RdGreyBu_flat",
        [(0.0, "#b2182b"), (0.5 - grey_half, "#d9d9d9"), (0.5 + grey_half, "#d9d9d9"), (1.0, "#2166ac")],
    )
    thresh, safe_v = 1e-6, max(vmax - 1e-6, 1e-8)

    def fwd(x):
        x = np.asarray(x, dtype=float)
        out = np.full_like(x, 0.5)
        pm, nm = x > thresh, x < -thresh
        out[pm] = (0.5 + grey_half) + (0.5 - grey_half) * np.clip((x[pm] - thresh) / safe_v, 0.0, 1.0)
        out[nm] = (0.5 - grey_half) - (0.5 - grey_half) * np.clip((-x[nm] - thresh) / safe_v, 0.0, 1.0)
        return np.clip(out, 0.0, 1.0)

    def inv(y):
        y = np.asarray(y, dtype=float)
        out = np.zeros_like(y)
        hi, lo = 0.5 + grey_half, 0.5 - grey_half
        pm, nm = y > hi, y < lo
        out[pm] = thresh + safe_v * np.clip((y[pm] - hi) / (1.0 - hi), 0.0, 1.0)
        out[nm] = -(thresh + safe_v * np.clip((lo - y[nm]) / lo, 0.0, 1.0))
        return out

    return cmap, FuncNorm((fwd, inv), vmin=-vmax, vmax=vmax)


def _fmt_row(label: str, curves) -> str:
    arr = np.asarray(curves, dtype=float)
    means, stds = arr.mean(0), (arr.std(0, ddof=1) if len(arr) > 1 else np.zeros(arr.shape[1]))
    cells = "  ".join(f"{m:.3f}±{s:.2f}" if len(arr) > 1 else f"{m:.3f}     " for m, s in zip(means, stds))
    return f"  {label:18s} {cells}"


# ---------------------------------------------------------------------------
# Supplementary tables + Fig. 2 & Supplementary Fidelity
# ---------------------------------------------------------------------------

def _print_supplementary_tables(pres_dir: Path, loaded: dict[str, dict]) -> None:
    for task, d in loaded.items():
        print(f"\n=== {d.get('encoder', task)} · {d.get('dataset', '')} ({d.get('metric', '')}, full={d['full']:.3f}, mask={d.get('mask', '?')}) ===")
        print("  " + " " * 19 + "  ".join(f"  ρ={r:.1f}   " for r in d["rhos"]))
        for m, curves in d.get("methods", {}).items():
            print(_fmt_row(m, curves))
        if d.get("fidelity"):
            print(f"--- Direct fidelity ({d.get('fidelity_metric', '')}) ---")
            for m, curves in d["fidelity"].items():
                print(_fmt_row(m, curves))
        if d.get("stability"):
            st = d["stability"]
            pts = [
                f"ρ={r:.1f}: {st['seed_jaccard'][i]:.2f} (rnd {st['random_jaccard'][i]:.2f})"
                for r in (0.3, 0.5, 0.7)
                for i in [j for j, x in enumerate(st.get("rhos", [])) if abs(x - r) < 1e-6][:1]
                if st.get("seed_jaccard")
            ]
            jac = (" | Jaccard " + ", ".join(pts)) if pts else ""
            print(f"--- Stability: nesting={st['nesting_mean']:.4f}±{st['nesting_std']:.4f}, fully_nested={st['inputs_fully_nested']:.3f}{jac}")
        if d.get("length_terciles"):
            print("--- Input-length terciles (% change in discrepancy vs random) ---")
            for corp in dict.fromkeys(r.get("corpus", d.get("dataset", task)) for r in d["length_terciles"]):
                sub = [r for r in d["length_terciles"] if r.get("corpus", d.get("dataset", task)) == corp]
                c_lo, c_hi = sub[0].get("cut_low", 0), sub[0].get("cut_high", 0)
                for rho in (0.3, 0.5, 0.7):
                    rr = [r for r in sub if abs(r["rho"] - rho) < 1e-6]
                    if rr:
                        print(f"  {corp:12s} (≤{c_lo:.0f}, ≤{c_hi:.0f}w) ρ={rho:.1f}: " + ", ".join(f"{r['tercile']} {r['change_pct_mean']:+.1f}±{r.get('change_pct_std', 0):.1f}%" for r in rr))

    ablations = sorted(p for p in pres_dir.glob("*.json") if p.name not in {"sbert.json", "e5.json", "pythia.json"} and not p.name.startswith("transfer_"))
    if ablations:
        print("\n=== Tagged ablations (temperature / rho-conditioning) ===")
        for p in ablations:
            d = json.loads(p.read_text(encoding="utf-8"))
            if "selector" in d.get("methods", {}):
                print(_fmt_row(p.stem, d["methods"]["selector"]))

    for p in sorted(pres_dir.glob("transfer_*.json")):
        tr = json.loads(p.read_text(encoding="utf-8"))
        print(f"\n=== Transfer: {tr['encoder']} on {tr['target']} ({tr['metric']}, full={tr['full']:.3f}, mask={tr.get('mask', '?')}) ===")
        for src_name, curves in tr.get("sources", {}).items():
            print(_fmt_row(CORPUS_DISPLAY.get(src_name, src_name), curves))


def _plot_preservation_and_fidelity(pres_dir: Path, fig_dir: Path) -> None:
    specs = [
        ("sbert", "SBERT", "(a) SBERT · STS-B", "Spearman", "Spearman vs full"),
        ("e5", "E5", "(b) E5 · BEIR", "nDCG@10", "Top-10 overlap"),
        ("pythia", "Pythia-410M", "(c) Pythia-410M · Pile", "next-token accuracy", "Top-1 agreement"),
    ]
    loaded = {t: json.loads(p.read_text(encoding="utf-8")) for t, *_ in specs if (p := pres_dir / f"{t}.json").exists()}
    _print_supplementary_tables(pres_dir, loaded)

    transfer_path = pres_dir / "transfer_sbert_on_beir.json"
    if len(loaded) == 3 and transfer_path.exists():
        tr = json.loads(transfer_path.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 4, figsize=(21, 5.4))
        for ax, (task, enc, title, ylab, _) in zip(axes[:3], specs):
            d = loaded[task]
            _style_axis(ax)
            ax.set_title(title)
            ax.set_ylabel(ylab)
            _draw_method_curves(ax, np.asarray(d["rhos"], float), d["methods"], ENCODER_COLOR[enc], full=d["full"])

        ax, rhos = axes[3], np.asarray(tr["rhos"], float)
        _style_axis(ax)
        ax.set_title("(d) Cross-corpus · BEIR")
        ax.set_ylabel(tr["metric"])
        for ds_key, curves in tr["sources"].items():
            if ds_key != "random":
                _band(ax, rhos, curves, CORPUS_DISPLAY.get(ds_key, ds_key), CORPUS_COLOR.get(ds_key, "#333333"))
        if "random" in tr["sources"]:
            _band(ax, rhos, tr["sources"]["random"], "random", "#999999", ls="--", marker="x")
        ax.axhline(tr["full"], color=ENCODER_COLOR["SBERT"], ls=":", lw=2.0)
        ax.legend(frameon=False, fontsize=8, ncol=2, title="SBERT selector trained on", title_fontsize=8)
        _method_legend(fig, include_full=True)
        fig.tight_layout(rect=[0, 0.08, 1, 1])
        fig.savefig(fig_dir / "fig2_preservation_transfer.pdf")
        plt.close(fig)
        print(f"Wrote {fig_dir / 'fig2_preservation_transfer.pdf'}")
    else:
        print("Skipping Fig. 2 (requires preservation/{sbert,e5,pythia,transfer_sbert_on_beir}.json)")

    if len(loaded) == 3:
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
        for ax, (task, enc, _, _, flab) in zip(axes, specs):
            d = loaded[task]
            _style_axis(ax)
            ax.set_title(enc)
            ax.set_ylabel(flab)
            ax.set_ylim(0, 1.02)
            _draw_method_curves(ax, np.asarray(d["rhos"], float), d["fidelity"], ENCODER_COLOR[enc])
        _method_legend(fig, include_full=False)
        fig.tight_layout(rect=[0, 0.08, 1, 1])
        fig.savefig(fig_dir / "fig_supp_fidelity.pdf")
        plt.close(fig)
        print(f"Wrote {fig_dir / 'fig_supp_fidelity.pdf'}")


# ---------------------------------------------------------------------------
# Figs. 3 & 5: Exact CMH preferences from selections.npz
# ---------------------------------------------------------------------------

def _panel_preferences(cfg, dataset: str, family: str):
    tag = str(cfg.eval.selector_tag)
    per_seed = []
    for seed in cfg.eval.seeds:
        p = selector_dir(cfg, dataset=dataset, family=family, seed=int(seed), tag=tag) / "selections.npz"
        if p.exists():
            z = np.load(p, allow_pickle=False)
            per_seed.append(run_exact_preference_test(z["label"], z["sentence_id"], z["hard"], z["rhos"].tolist(), z["label_names"].tolist()))
    if not per_seed:
        return None
    rhos = per_seed[0]["rhos"]
    tags = sorted(t for t in per_seed[0]["rows"][0] if t not in EXCLUDE_TAGS)
    net = {t: np.mean([[ex["rows"][r][t]["net_effect"] for r in range(len(rhos))] for ex in per_seed], axis=0) for t in tags}
    sig = {t: np.all([[ex["rows"][r][t]["significant"] for r in range(len(rhos))] for ex in per_seed], axis=0) for t in tags}
    return rhos, net, sig


def _plot_preferences(cfg, fig_dir: Path) -> None:
    enc_panels = [(ENCODER_DISPLAY[f], res, ENTITY_TAGS_CONLL2003) for f in ("sbert", "e5", "pythia") if (res := _panel_preferences(cfg, "conll2003", f)) is not None]
    sb_panels = [
        (title, res, sorted(res[1].keys()))
        for ds, title in (("wikiann", "WikiANN (NER)"), ("conll2000", "CoNLL-2000 (Chunking)"), ("movie_rationales", "Movie Reviews (Rationale)"))
        if (res := _panel_preferences(cfg, ds, "sbert")) is not None
    ]
    if not enc_panels and not sb_panels:
        print("Skipping Figs. 3 & 5 (no labeled selections.npz found)")
        return

    all_sig = [abs(v) for _, (_, net, sig), tags in enc_panels + sb_panels for t in tags for v, ok in zip(net[t], sig[t]) if ok]
    cmap, norm = _flat_grey_cmap_norm(max(all_sig) if all_sig else 0.5)

    def _draw(panels, out: Path, height: float):
        fig = plt.figure(figsize=(6.4, height))
        gs = fig.add_gridspec(len(panels), 1, height_ratios=[len(t) for _, _, t in panels], hspace=0.42)
        im = None
        for idx, (title, (rhos, net, sig), tags) in enumerate(panels):
            ax = fig.add_subplot(gs[idx, 0])
            mat = np.array([[net[t][r] if sig[t][r] else 0.0 for r in range(len(rhos))] for t in tags])
            im = ax.imshow(mat, aspect="auto", cmap=cmap, norm=norm, origin="upper")
            ax.set_yticks(range(len(tags)))
            ax.set_yticklabels(tags, fontsize=8)
            ax.set_xticks(range(len(rhos)))
            ax.set_xticklabels([f"{r:.1f}" for r in rhos], fontsize=7, rotation=45, ha="right")
            ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=fig.get_axes(), shrink=0.85, pad=0.02).set_label("Observed − expected retention", fontsize=9)
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {out}")

    if enc_panels:
        _draw(enc_panels, fig_dir / "fig3_preferences_encoders.pdf", height=2.4 * len(enc_panels))
    if sb_panels:
        _draw(sb_panels, fig_dir / "fig5_preferences_sbert.pdf", height=12.0)


# ---------------------------------------------------------------------------
# Fig. 4: Grounding from selections.npz + tagger predictions.json
# ---------------------------------------------------------------------------

def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    x, y = x - x.mean(), y - y.mean()
    d = np.sqrt((x**2).sum() * (y**2).sum())
    return float((x * y).sum() / d) if d > 0 else float("nan")


def _plot_grounding(cfg, fig_dir: Path) -> None:
    tags, rho_target, sel_tag = ENTITY_TAGS_CONLL2003, float(cfg.eval.grounding_rho), str(cfg.eval.selector_tag)
    fams = ("sbert", "e5", "pythia")
    X, Y, conv = {}, {}, {}

    for fam in fams:
        xs, ys, b_hist, i_hist, epochs = [], [], [], [], None
        for seed in cfg.eval.seeds:
            sp = selector_dir(cfg, dataset="conll2003", family=fam, seed=int(seed), tag=sel_tag) / "selections.npz"
            if sp.exists():
                z = np.load(sp, allow_pickle=False)
                rhos = z["rhos"].astype(float)
                r_idx = int(np.argmin(np.abs(rhos - rho_target)))
                sel, labels = z["hard"][r_idx].astype(bool), z["label"]
                n2i = {n: i for i, n in enumerate(z["label_names"].tolist())}
                xs.append([float(sel[labels == n2i[t]].mean() - rhos[r_idx]) for t in tags])

            tp = tagger_dir(cfg, dataset="conll2003", family=fam, seed=int(seed)) / "predictions.json"
            if tp.exists():
                pd_ = json.loads(tp.read_text(encoding="utf-8"))
                gold, all_tags, epochs = np.asarray(pd_["gold"], np.int32), pd_["tags"], pd_["epochs"]
                ep_f1s = [per_tag_f1(gold, np.asarray(pr, np.int32), all_tags) for pr in pd_["preds"]]
                ys.append([ep_f1s[-1][t] for t in tags])
                b_hist.append([np.mean([f[k] for k in f if k.startswith("B-")]) for f in ep_f1s])
                i_hist.append([np.mean([f[k] for k in f if k.startswith("I-")]) for f in ep_f1s])

        if not xs or not ys:
            print(f"Skipping Fig. 4 (missing CoNLL-2003 selections.npz or tagger predictions.json for {fam})")
            return
        X[fam], Y[fam] = np.asarray(xs, float), np.asarray(ys, float)
        conv[fam] = (epochs, np.mean(b_hist, axis=0), np.mean(i_hist, axis=0))

    mx, my = np.stack([X[f].mean(0) for f in fams]), np.stack([Y[f].mean(0) for f in fams])
    stats = {
        "overall": lambda a, b: _pearson(a.ravel(), b.ravel()),
        "within_encoder": lambda a, b: _pearson((a - a.mean(1, keepdims=True)).ravel(), (b - b.mean(1, keepdims=True)).ravel()),
        **{ENCODER_DISPLAY[f]: (lambda a, b, j=j: _pearson(a[j], b[j])) for j, f in enumerate(fams)},
    }
    rng = np.random.default_rng(int(cfg.eval.bootstrap_seed))
    boots = {k: [] for k in stats}
    t_count = len(tags)
    for _ in range(int(cfg.eval.bootstrap_reps)):
        idx = rng.integers(t_count, size=t_count)
        a = np.stack([X[f][rng.integers(len(X[f]), size=len(X[f]))].mean(0)[idx] for f in fams])
        b = np.stack([Y[f][rng.integers(len(Y[f]), size=len(Y[f]))].mean(0)[idx] for f in fams])
        for k, fn in stats.items():
            boots[k].append(fn(a, b))
    print("\n=== Grounding Pearson r (95% cluster-bootstrap CI) ===")
    for k, fn in stats.items():
        lo, hi = np.nanpercentile(boots[k], [2.5, 97.5])
        print(f"  {k:16s}: r={fn(mx, my):.3f} [{lo:.3f}, {hi:.3f}]")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13, 5.2))
    _style_axis(ax_l, "Over/under-selection rate")
    _style_axis(ax_r, "epoch")
    ax_l.set_ylabel("NER token-level F1")
    ax_r.set_ylabel("token-level macro F1")

    for fam in fams:
        enc = ENCODER_DISPLAY[fam]
        xm, xs = X[fam].mean(0), X[fam].std(0, ddof=1) if len(X[fam]) > 1 else np.zeros(t_count)
        ym, ys = Y[fam].mean(0), Y[fam].std(0, ddof=1) if len(Y[fam]) > 1 else np.zeros(t_count)
        ax_l.errorbar(xm, ym, xerr=xs, yerr=ys, fmt="none", ecolor=ENCODER_COLOR[enc], elinewidth=0.8, alpha=0.6, zorder=2)
        ax_l.scatter(xm, ym, color=ENCODER_COLOR[enc], marker=ENCODER_MARKER[enc], s=70, edgecolors="white", linewidths=0.8, label=enc, zorder=3)
        for t, xv, yv in zip(tags, xm, ym):
            ax_l.annotate(t, (xv, yv), textcoords="offset points", xytext=(6, 4), fontsize=7.5, color="#555555")
        ep, b_f1, i_f1 = conv[fam]
        ax_r.plot(ep, b_f1, color=ENCODER_COLOR[enc], ls="-", marker=ENCODER_MARKER[enc], ms=5, lw=1.6)
        ax_r.plot(ep, i_f1, color=ENCODER_COLOR[enc], ls="--", marker=ENCODER_MARKER[enc], ms=5, lw=1.6)

    ax_l.legend(title="encoder", frameon=False, loc="lower right")
    enc_h = [Line2D([0], [0], color=ENCODER_COLOR[e], marker=ENCODER_MARKER[e], lw=1.6, label=e) for e in ("SBERT", "E5", "Pythia-410M")]
    bio_h = [Line2D([0], [0], color="#555555", ls="-", lw=1.6, label="B-*"), Line2D([0], [0], color="#555555", ls="--", lw=1.6, label="I-*")]
    ax_r.add_artist(ax_r.legend(handles=enc_h, title="encoder", frameon=False, loc="lower right"))
    ax_r.legend(handles=bio_h, title="tag type", frameon=False, loc="lower center")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_grounding.pdf")
    plt.close(fig)
    print(f"Wrote {fig_dir / 'fig4_grounding.pdf'}")


def generate_figures(cfg) -> None:
    out_root = Path(cfg.paths.output_dir)
    fig_dir = out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _plot_preservation_and_fidelity(out_root / "preservation", fig_dir)
    _plot_preferences(cfg, fig_dir)
    _plot_grounding(cfg, fig_dir)
