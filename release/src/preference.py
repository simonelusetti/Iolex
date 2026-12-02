"""Exact Cochran-Mantel-Haenszel preference test over selectable words."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import hypergeom

EXCLUDE_TAGS = {"O", "not rationale", "-100"}


def _norm_conv(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    conv = fftconvolve(a, b) if a.size * b.size > 4096 else np.convolve(a, b)
    conv = np.clip(conv, 0.0, None)
    return conv / conv.sum()


def _conv_power(pmf: np.ndarray, m: int) -> np.ndarray:
    result, base = None, pmf
    while m:
        if m & 1:
            result = base if result is None else _norm_conv(result, base)
        m >>= 1
        if m:
            base = _norm_conv(base, base)
    return result


def exact_null_distribution(n_values: Sequence[int], c_values: Sequence[int], k_values: Sequence[int]) -> np.ndarray:
    """Exact null PMF for corpus-wide retained class tokens via grouped hypergeometric convolution."""
    groups = Counter((int(n), int(c), int(k)) for n, c, k in zip(n_values, c_values, k_values) if c > 0 and k > 0)
    if not groups:
        return np.array([1.0])

    pmfs = []
    for (n, c, k), mult in groups.items():
        lo, hi = max(0, k - n + c), min(c, k)
        xs = np.arange(lo, hi + 1)
        support = hypergeom.pmf(xs, n, c, k)
        base = np.zeros(hi + 1)
        base[lo : hi + 1] = support / support.sum()
        pmfs.append(_conv_power(base, mult))

    while len(pmfs) > 1:
        merged = [_norm_conv(pmfs[i], pmfs[i + 1]) for i in range(0, len(pmfs) - 1, 2)]
        if len(pmfs) % 2:
            merged.append(pmfs[-1])
        pmfs = merged
    return pmfs[0]


def exact_pvalue_and_stats(observed: int, null_pmf: np.ndarray) -> tuple[float, float, float]:
    """Two-sided minimum-likelihood exact p-value, null mean E0[T], and z-score."""
    idx = np.arange(null_pmf.size)
    mean = float(np.dot(idx, null_pmf))
    std = float(np.dot((idx - mean) ** 2, null_pmf)) ** 0.5
    z = (observed - mean) / std if std > 1e-9 else 0.0
    p_obs = float(null_pmf[observed]) if 0 <= observed < null_pmf.size else 0.0
    p_val = float(null_pmf[null_pmf <= p_obs + 1e-15].sum())
    p_val = min(1.0, max(p_val, float(np.finfo(float).tiny)))
    return p_val, mean, z


def budget_k_np(rho: float, n: np.ndarray) -> np.ndarray:
    k = np.round(rho * n).astype(np.int64)
    return np.where(n > 0, np.maximum(k, 1), 0)


def run_exact_preference_test(
    labels: np.ndarray,
    sentence_ids: np.ndarray,
    selected: np.ndarray,
    rhos: Sequence[float],
    label_names: list[str],
    alpha: float = 0.05,
) -> dict:
    """Exact CMH test per (label, rho) over selectable words only (non-words excluded beforehand)."""
    n_sent = int(sentence_ids.max()) + 1 if sentence_ids.size else 0
    n_all = np.bincount(sentence_ids, minlength=n_sent)
    rhos_eval = [round(float(r), 4) for r in rhos]
    # Keep all non-padding labels in the Bonferroni family m = num_labels * num_rhos
    valid_labels = sorted(set(label_names) - {"-100"})
    name_to_idx = {name: i for i, name in enumerate(label_names)}
    m = len(valid_labels) * len(rhos_eval)
    threshold = alpha / m if m > 0 else 0.0

    rows = []
    for r_idx, rho in enumerate(rhos_eval):
        k_all = budget_k_np(rho, n_all)
        sel_r = selected[r_idx].astype(bool)
        cells = []
        for tag in valid_labels:
            is_tag = labels == name_to_idx[tag]
            total = int(is_tag.sum())
            if total == 0:
                continue
            c_all = np.bincount(sentence_ids[is_tag], minlength=n_sent)
            nz = c_all > 0
            pmf = exact_null_distribution(n_all[nz].tolist(), c_all[nz].tolist(), k_all[nz].tolist())
            observed = int(sel_r[is_tag].sum())
            p_val, e0, z = exact_pvalue_and_stats(observed, pmf)
            cells.append({
                "tag": tag,
                "observed": observed,
                "total": total,
                "selection_rate": observed / total,
                "null_mean": e0,
                "net_effect": (observed - e0) / total,
                "p_value": p_val,
                "z": z,
                "significant": p_val < threshold,
            })
        rows.append({"rho": rho, "cells": cells})

    return {"alpha": alpha, "m": m, "threshold": threshold, "rhos": rhos_eval, "labels": valid_labels, "rows": rows}
