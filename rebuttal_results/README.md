# Rebuttal results: AAAI-27 "No Checked Baggage"

Results for the rebuttal prompt (items 1–9, the regression check and questions a–i). The CSVs are in this folder and the figures in `figures/`. Everything is produced by the code listed below; no method was changed to match a number.

## Read first

1. **Seeds are 0, 1, 2, not 42/43/44.** No home-task selector exists at 42–44. The numbers quoted in the replies come from seeds 0–2, so nothing was retrained.
   - Exception: Movie Reviews (`figures/sbert.pdf`) has only one run, seed 42.
   - Std is the sample std (ddof=1) over seeds, or over the 3 random draws for random, stopwords, POS and entities. TF-IDF is deterministic: one run, no std.
2. **Fig. 2 (`figures/stsb.pdf`) and the fidelity figure score the selector with its training-time soft mask.** The author chose this, and it matches the submitted paper and the replies' SBERT numbers (.80/.82/.83).
   - Every baseline is a hard top-k selection.
   - The soft mask does not enforce the budget. At ρ=.1 the nominal budget is 12% of words, but 56% of words still have z > .01, and only 32% of the mask's mass falls on the top-k (STS-B, seed 0).
   - With hard top-k, SBERT scores .28 / .55 / .75 / .83 at ρ = .1 / .3 / .5 / .7. At ρ=.1 that is below TF-IDF (.38), PrunePert (.34) and POS (.33).
   - The author uses the soft mask throughout. The figures label the curve just "selector", so the paper text must say it is scored with the soft mask.
   - `figures/stsb_hard.pdf` (hard-mask version) is kept for reference only.
   - Items 4 and 5 (temperature, ρ ablation) were computed with hard top-k. Their CSVs are not figures in the paper.
   - For E5 and Pythia, soft and hard agree to within ~.01.
3. **Fig. 3's stored null is wrong for Pythia and E5 (see d).** `figures/encoders.pdf` uses the corrected null, as the author decided. The stored-null version is `imgs/encoders_stored_null.pdf` (not part of this folder). The submitted figure's B-*/I-* trend is not reproduced by any run (see the addendum); the author decided to use the best runs available, word-level with the corrected null.
4. **Settings.** The submitted paper's experiments ran on CPU, in the author's original setting. Post-submission runs used one NVIDIA RTX 5000 Ada GPU (32 GB): every result here, and the "121 s" training time in the replies.
5. **The ranking formula in the paper has an extra inner σ that no version of the code ever had (see e).** The method text needs fixing.
6. **Pythia's home-task selector used a different recipe.** It trained for 15 epochs at lr 3e-4 on next-token KL (signature `4980a41d`), not with the 10-epoch default. The CoNLL Pythia selectors (heatmap, grounding) used 10 epochs with the cosine objective and `keep_last`.

## Files

Common CSV columns:
- `rho`: grid .1–.9
- `mean`, `std`: as described above
- `n_runs`: number of seeds or draws
- `per_run`: the individual values, separated by `;`

| Item | File(s) | Content |
|---|---|---|
| 1 | `item1_baselines.csv`, `figures/stsb.pdf` (+ `stsb_hard.pdf`) | SBERT/STS-B Spearman, E5/BEIR nDCG@10 (mean of 3 sets), Pythia/Pile next-token accuracy. Methods: `selector_soft`, `selector_hard`, `prunepert`, `pos`, `tfidf`, `stopwords`, `entities`, `random`; `full` = uncompressed score |
| 2 | `item2_cross_task.csv` | STS-B-trained SBERT selector compressing BEIR queries: selector vs random, per set and the mean of 3, plus the full-query score |
| 3 | `item3_fidelity.csv`, `item3_fidelity_baselines.csv`, `figures/fidelity.pdf` | Compressed vs full output, no labels. The first CSV has the selector vs random (hard top-k). The second has every method: selector hard and soft, PrunePert, POS, TF-IDF, stopwords, entities first, random. Its hard-selector rows equal item 3 exactly |
| 4 | `item4_temperature.csv` | SBERT; τ_rank and τ_gate each ×¼ and ×4, one at a time (hard top-k) |
| 5 | `item5_rho_ablation.csv` | Selector with vs without ρ in its input, all 3 encoders (hard top-k) |
| 6 | `item6_length_terciles.csv` | `change_pct` = 100·(D_selector/D_random − 1), per seed, then mean and std; length terciles and cut-offs (in words) within each corpus. E5 is given per BEIR set and pooled |
| 7 | `item7_nesting.csv`, `item7_seed_agreement.csv` | Nesting per seed; seed Jaccard pooled and per seed pair, vs a random baseline of the same size |
| 8 | `item8_heatmaps.csv`, `item8_null_corrected.csv`, `figures/encoders.pdf`, `figures/sbert.pdf` | Net effect (T − E₀[T])/Σc per tag × ρ, coloured only when p < the stored Bonferroni threshold in every seed. The second CSV compares the stored and corrected nulls |
| 9 | `item9_grounding_points.csv`, `item9_grounding_correlations.csv`, `figures/grounding.pdf` | CoNLL-2003, ρ=.8. Points are means with seed-sd error bars; Pearson r with a 95% cluster-bootstrap CI |
| 10 | `item10_cross_corpus.csv` | Fig. 2(d): SBERT selectors trained on STS-B, WikiANN, CoNLL-2003, CoNLL-2000 and Movie Reviews, all scored on STS-B validation (Spearman), soft and hard. Seeds 0–2; Movie Reviews has only seed 42. Random = item 1's SBERT draws |
| 11 | `item11_cross_corpus_beir.csv` | **Current Fig. 2(d)** (replaces item 10 in the figure): SBERT selectors trained on STS-B, WikiANN, CoNLL-2003, CoNLL-2000 and Movie Reviews compress BEIR test queries (SciFact, NFCorpus, FiQA), nDCG@10, soft and hard. Rows with `eval` = `BEIR mean of 3 sets` (per run, the mean over the 3 sets) and per set. Seeds 0–2; Movie Reviews only seed 42. Random = 3 draws. Same pipeline as item 2: the STS-B hard rows equal item 2 exactly. Code: `analysis/scripts/rebuttal_cross_corpus_beir.py` |
| 9 | `item9_convergence.csv` | Fig. 4(b): B-* and I-* macro F1 of the NER model per epoch, per encoder (mean over 3 tagger seeds) |
| — | `regression_check.csv` | Reply numbers vs code |

## Figures (`figures/`, vector PDF)

These supersede the older versions in `../imgs/`. They use the submitted paper's plotting code (`utils/plot_stsb_sufficiency.py` `band`/`style`, `utils/_common` flat-grey heatmap colormap), so they match the original figures' style. The selector is drawn in the encoder's colour (SBERT blue, E5 orange, Pythia-410M green) with a ±1 std band, random is grey dashed, and the full input is a dotted line in the encoder colour. Sizes are the PDFs' native sizes; scale them to column width in LaTeX.

| File | Size (in) | Panels |
|---|---|---|
| `stsb.pdf` (Fig. 2) | 21 × 5.6 | (a) SBERT/STS-B Spearman, (b) E5/BEIR nDCG@10 (mean of 3 sets), (c) Pythia-410M/Pile next-token accuracy, (d) cross-corpus on BEIR (item 11): SBERT selectors from 5 corpora compress BEIR queries, nDCG@10, mean of 3 sets. Panels a–c: selector (soft mask, labelled "selector"), PrunePert, POS, TF-IDF, stopwords, entities first, random, full input; ±1 std band on the selector. Panel d: soft mask, one curve per training corpus, plus random. One shared legend for a–c; panel d has its own corpus key |
| `stsb_hard.pdf` (reference only) | 16 × 5.6 | (a)–(c) as above, selector hard top-k only |
| `fidelity.pdf` (supp.) | 16 × 5.6 | (a) SBERT Spearman of pair similarities vs full, (b) E5 top-10 overlap with full query, (c) Pythia-410M top-1 agreement with full context. The selector is scored with its **soft mask** but labelled only "selector" (the text explains the mask). Also shown: PrunePert, POS, TF-IDF, stopwords, entities first, random; ±1 std. Original plotting style |
| `encoders.pdf` (Fig. 3) | 5.8 × 6.4 | SBERT, E5, Pythia-410M on CoNLL-2003, top to bottom; net effect under the corrected null; grey = fails Bonferroni in any seed; symmetric scale ±0.511, shared with sbert.pdf |
| `sbert.pdf` (Fig. 5) | 6.1 × 10.7 | WikiANN, CoNLL-2000, Movie Reviews (SBERT), top to bottom; same style and scale |
| `grounding.pdf` (Fig. 4) | 13 × 5.2 | (a) selection rate − ρ at ρ=.8 vs NER token F1, seed-std error bars on both axes; (b) B-* (solid) and I-* (dashed) macro F1 per epoch |

**Cross-corpus mask:** the submitted paper's cross-corpus panel used the soft mask, so panel (d) plots soft; the hard scores are in `item10_cross_corpus.csv`. Evidence: at the last pre-release commit (`225aa4c~1`), `src/conf/default.yaml:49` sets `runtime.eval.hard: false`, and `src/retrival_fun.py:330` passes that flag to the STS-B sweep each training run evaluated. The runs themselves predate the current experiment store, so the flag can't be read from them directly.

**Hard-mask contrast in panel (d), ρ=.1:**

| Training corpus | Soft | Hard |
|---|---|---|
| STS-B | .78 | .28 |
| WikiANN | .62 | .25 |
| CoNLL-2003 | .49 | .30 |
| CoNLL-2000 | .37 | .27 |
| Movie Reviews | .31 | .24 |

From ρ=.5 up, soft and hard are within .08.

Code: `analysis/scripts/rebuttal_cross_corpus.py` (item 10) and `analysis/scripts/rebuttal_figures.py` (all figures).

The figures are minimal and vector. `encoders.pdf` covers CoNLL-2003 (SBERT, E5, Pythia-410M). `sbert.pdf` covers WikiAnn, Movie Reviews and CoNLL-2000. Both were chosen from the repo's scripts; the paper source wasn't available to confirm.

## Regression check

17 of 20 checks match at the replies' rounding. One-seed SBERT training time also matches: 121.449 s on the RTX 5000 Ada (seed 1). Mismatches:

| Check | Reply | Code |
|---|---|---|
| BEIR-QA selector, ρ=.3 | .19 | .18 (.1847) |
| SBERT without ρ, ρ=.7 | .83 | .82 (.8250, a rounding edge) |
| E5 hard selector, ρ=.5 | .44 | .45 (.4452; the soft score is .4448, so `.44` holds for the soft curve) |

## Key numbers (ρ = .3 / .5 / .7)

**Item 1**

| | SBERT (full .85) | E5 (full .49) | Pythia-410M (full .51) |
|---|---|---|---|
| Selector, soft | .80 / .82 / .83 | .38 / .44 / .48 | .32 / .40 / .46 |
| Selector, hard | .55 / .75 / .83 | .38 / .45 / .48 | .32 / .40 / .46 |
| PrunePert | .48 / .56 / .63 | .33 / .43 / .46 | .22 / .32 / .40 |
| POS | .54 / .62 / .68 | .30 / .41 / .46 | .21 / .29 / .41 |
| TF-IDF | .54 / .62 / .69 | .34 / .43 / .47 | .23 / .33 / .39 |
| Stopwords | .52 / .61 / .67 | .28 / .40 / .45 | .22 / .30 / .41 |
| Entities first | .43 / .56 / .66 | .25 / .33 / .40 | .22 / .32 / .40 |
| Random | .40 / .53 / .66 | .20 / .31 / .39 | .22 / .33 / .40 |

For Pythia, every baseline is at random level; only the selector beats chance.

**Items 2–5**
- **2. Cross-task:** selector .18 / .31 / .36, random .08 / .16 / .25, full query .39.
- **3. Fidelity:**
  - SBERT: selector .61 / .87 / .98, random .44 / .58 / .75
  - E5 (top-10 overlap): selector .50 / .65 / .78, random .28 / .40 / .56
  - Pythia (top-1 agreement): selector .47 / .65 / .80, random .28 / .47 / .60
- **4. Temperature:** default .55 / .75 / .83.
  - τ_rank ×¼: .66 / .78 / .84
  - τ_rank ×4: .50 / .71 / .83
  - τ_gate ×¼: .65 / .78 / .84
  - τ_gate ×4: .50 / .68 / .83
- **5. ρ ablation:**
  - SBERT: with ρ .55 / .75 / .83, without .51 / .68 / .83. At ρ=.1 the without-ρ selector is better (.36 vs .28).
  - E5 and Pythia: no effect (differences ≤ .005).

**Item 6: change vs random at ρ=.5** (cut-offs in words)

| Corpus | Cut-offs | Short | Medium | Long |
|---|---|---|---|---|
| STS-B | ≤8, ≤13 | −53% | −69% | −75% |
| Pile | ≤84, ≤96 | −42% | −59% | −58% |
| SciFact | ≤10, ≤14 | −51% | −57% | −61% |
| NFCorpus | ≤2, ≤4 | −16% | −46% | −52% |
| FiQA | ≤9, ≤13 | −48% | −56% | −60% |
| BEIR pooled | ≤7, ≤11 | −42% | −55% | −58% |

- NFCorpus short queries have 1–2 words, so k=1 at every ρ and the value is constant across budgets.
- Inputs are at most 119 words (Pile) and 31 (BEIR). This says nothing about document-length text.

**Item 7**
- **Nesting:** SBERT .997, E5 1.000, Pythia 1.000. A scorer that ignores ρ gives 1 by construction, which is consistent with item 5's null effect for E5 and Pythia.
- **Seed Jaccard:**
  - SBERT .47 / .81 / .96 (random .18 / .34 / .54)
  - E5 .74 / .84 / .91 (random .19 / .34 / .55)
  - Pythia .53 / .65 / .79 (random .18 / .33 / .54)

**Item 8:** under the corrected null, the significance decision flips in 22 of 72 Pythia cells and 4 of 72 E5 cells. Example: Pythia B-LOC at ρ=.1 drops from +.157 to +.084. SBERT is unaffected.

**Item 9: Pearson r [95% CI]**

| Scope | r | 95% CI |
|---|---|---|
| Overall | .69 | .26 to .85 |
| Overall, within encoder | .73 | .29 to .92 |
| SBERT | .73 | −.24 to .94 |
| E5 | .82 | .31 to .98 |
| Pythia-410M | .40 | −.62 to .97 |

- Only E5's per-encoder interval excludes zero.
- Pythia's r depends on the x definition: .40 with rate − ρ, .16 with the stored net effect, .26 with the corrected net effect. For E5 the same three definitions give .82, .85 and .73.
- Bootstrap: the 8 tags are the clusters; inside each, selector seeds and tagger seeds are resampled; 10,000 replicates. Three encoders are too few to resample, so the CI is conditional on them.

## Answers a–i

**a. Why SBERT is .80/.82/.83 in item 1 but .55/.75/.83 in items 4–5.** Metric and data are the same in both: Spearman between cos(compressed sentence 1, whole sentence 2) and the gold score, on the 1,500 STS-B validation pairs. Only the mask differs.
- Item 1 uses the soft mask z: `analysis/scripts/home_task_baselines.py:94`, `src/selector.py:232-258`.
- Items 4–5 use hard top-k: `analysis/scripts/home_task_sbert.py:82, 94`.
- z enters attention as log(z) (`src/sentence.py:159`), so low-weight words are attenuated, not removed.

**b. Metrics and data sizes.**
- **E5/BEIR:** nDCG@10, the mean over SciFact, NFCorpus and FiQA (`home_task_e5.py:92`).
  - Test: 300 + 323 + 648 = 1,271 queries, against each set's full corpus.
  - Training: 8,010 queries plus 889 held out, from those sets' train-qrels queries (`src/datasets_builders.py:171-182, 158-165`).
- **Pythia/Pile:** top-1 next-token accuracy against the gold next token, on 128-token windows (`home_task_pythia_pile.py:215`). The task is causal next-token prediction.
  - Training: 6,000 windows from the official Pile validation split.
  - Test: 1,000 windows from the Pile test split (`src/pythia_pile.py:24-26`, `src/datasets_builders.py:217`).
- **BEIR-QA:** SBERT nDCG@10 on the same three sets (`home_task_sbert_beir.py:84`). The selector is trained on 11,498 STS-B training sentences, both sides of each pair.
  - Naming: only FiQA is QA. SciFact is claim verification and NFCorpus is nutrition retrieval.

**c. Definitions.**
- **Direct fidelity** (`home_task_fidelity.py`):
  - SBERT: Spearman between pair similarities with compressed vs full sentence 1 (line 92).
  - E5: top-10 overlap with the full query's results (line 123).
  - Pythia: top-1 agreement with the full context (`home_task_pythia_pile.py:142`).
- **Discrepancy:** per input, 1 − cos(compressed, full) for SBERT and E5; KL(p_full‖p_compressed) for Pythia (`efficiency_regression.py:114`).
- **Nesting:** of the words kept at ρᵢ, the share still kept at ρᵢ₊₁. It is pooled over inputs and consecutive budgets, then averaged over seeds (`home_task_stability.py:106, 126`).

**d. KL direction and the always-kept last token.**
- KL is forward, KL(p_full‖p_compressed) (`src/selector.py:369`).
- **The always-kept last word is NOT excluded from the preference test.** It counts in N_i and c_i (`src/train.py:371`, `src/eval.py:82`), and the null draws k = round(ρN_i) from N_i (`src/eval.py:97`).
  - The word is selected 100% of the time, even at ρ=.1.
  - The actual count equals the null's k in only 54% of sentences at ρ=.6.
- E5 has the same flaw: its two "query:" prefix positions per sentence count in N_i. Only 20% of sentences match at ρ=.6.
- SBERT matches in 100% of sentences.
- The corrected test (`analysis/scripts/rebuttal_heatmaps.py`, `corrected()`) drops those positions. It reaches a 99.96% or better match; the small residue is float32-vs-float64 rounding at .5 boundaries.

**e. Ranking and the hard mask.**
- **No inner σ.** The code is p_it = σ((ŝ_i − ŝ_t)/τ_rank), with ŝ the scores standardised within the sentence: (s − mean)/√(var + 1e-6) (`src/selector.py:61-68`). The paper's σ((σ(ŝ_i) − σ(ŝ_j))/τ) never existed in the code, including at the paper-release commit `225aa4c`, so it is a typo in the text.
- **r_t = 1 + Σ_{i≠t} p_it: yes.** The self term σ(0) = .5 cancels against the −0.5 (line 73).
- **Exact top-k: yes,** with k = max(1, round(ρn)), round half to even, and the k smallest soft ranks kept (lines 221-228).

**f. Labels to subtokens.** A word's label is copied to all its subtokens (`src/data.py:292-294`). Selection is constant within a word. The test counts each word once, at its first subtoken; non-word positions count once each (`src/train.py:371`).

**g. Net effect and grounding x-axis.**
- The item 8 figures plot (T − E₀[T])/Σc. The previous heatmap plotted the z-score (`utils/plot_bias_heatmaps.py:85`).
- The grounding x-axis is the selection rate minus ρ, T/Σc − ρ, at ρ=.8 (`utils/_common.py:169, 185`). This is not the net effect; see the item 9 sensitivity.

**h. Baselines.**
- **TF-IDF:** TF within the input × (log((N+1)/(df+1)) + 1), no stoplist (`compressors.py:80-85`). IDF is fitted on the selector's training text: STS-B train, BEIR train queries, or Pile train windows (`home_task_baselines.py:213, 261, 330`).
- **POS:** `vblagoje/bert-english-uncased-finetuned-pos`. Tiers: NOUN/PROPN > VERB > ADJ/ADV/NUM > others.
- **Entities:** `dslim/bert-base-NER`; any non-O tag counts as an entity. Both taggers label each word by its first subtoken, in context.
- **Stopwords:** sklearn's `ENGLISH_STOP_WORDS` (318 words).
- **Tie-breaking:**
  - Stopwords, POS and entities: score + 0.5·U(0,1), so ties are random, with 3 draws (`home_task_baselines.py:116, 138`).
  - TF-IDF: ties go to the earlier position (`compressors.py:58-68`).
- **PrunePert** (`analysis/scripts/prunepert.py`):
  - Linear scorer with no bias, on the states of layer L = round(⅝·depth): 4/6 SBERT, 8/12 E5, 15/24 Pythia.
  - Perturbed top-k: σ = .1 decreasing linearly to 0, 100 samples. Soft gather, kept positions renumbered.
  - Adaptations: frozen encoder, our label-free objective and data, one scorer for all budgets (3 ρ per step), and the selectors' lr, epochs and batch size.
  - Evaluated at input level: word score = mean of its tokens' scores.

**i. CPU vs GPU.**
- The submitted paper's experiments ran on CPU, per the author.
- Every post-submission run reported here was trained on the GPU, according to each run's recorded `runtime.device`: all home-task selectors, the τ and no-ρ variants, the CoNLL/WikiAnn/CoNLL-2000 selectors, and the 121 s timing.
- The evaluation scripts default to GPU but don't log their device. PrunePert's training device wasn't verified.
- If the replies cite a GPU timing, state that the post-submission runs used a GPU.

## Code
- `analysis/scripts/rebuttal_tables.py`: items 1–7, the regression check, `stsb.pdf`, `stsb_hard.pdf`, `fidelity.pdf`.
- `analysis/scripts/rebuttal_efficiency.py`: per-seed discrepancies for item 6.
- `home_task_stability.py`: gained per-seed and per-pair outputs; nothing else changed. Its rerun reproduced the stored values exactly.
- `analysis/scripts/rebuttal_heatmaps.py`: item 8.
- `analysis/scripts/rebuttal_grounding.py`: item 9.
- `scripts/run_rebuttal.sh`: the GPU reruns for items 6–7 (log: `outputs/rebuttal.log`).

## Not done
- Seeds 42/43/44 (see above).
- No check against the paper source or its figure numbering, since the paper wasn't available.

## Addendum: heatmap trend and the piece-level reruns

The author wanted Fig. 3 to show the submitted trend: Pythia B-* under-selected and I-PER over-selected, E5 I-* under-selected. To test whether piece-level counting (`unit=token`, the pre-2026-09-09 code) caused that trend, CoNLL-2003 was retrained at piece level (seeds 0–2; runs `sbert/mean/tokens`, `e5/mean/prefix-masked/tokens`, `llm/last/tokens`).

**Result: no variant reproduces it.** Mean net effect over ρ, stored null:

| run | B-LOC | B-MISC | B-ORG | B-PER | I-LOC | I-MISC | I-ORG | I-PER |
|---|---|---|---|---|---|---|---|---|
| e5/mean | .067 | .084 | .203 | .180 | .033 | −.074 | .058 | .137 |
| e5/mean/prefix-masked | −.234 | −.177 | −.124 | −.079 | −.196 | −.144 | −.139 | −.152 |
| e5/mean/prefix-masked/tokens | −.191 | −.169 | −.043 | −.040 | −.178 | −.155 | −.056 | −.090 |
| llm/last | .142 | .188 | .310 | .288 | .063 | .004 | .118 | .168 |
| llm/last/keep-last | .184 | .131 | .263 | .218 | .109 | .057 | .101 | .099 |
| llm/last/tokens | .068 | .057 | .081 | .134 | −.005 | −.059 | .026 | .004 |

Pythia's B-* are positive in every run. Piece-level shrinks them but doesn't flip them. Every E5 run either over-selects both B-* and I-* or under-selects both. `encoders.pdf` is unchanged: word level, corrected null.

## Addendum: Fig. 2(d) is now cross-corpus on BEIR (item 11)

Panel (d) of `figures/stsb.pdf` now uses the BEIR target instead of STS-B. The SBERT selectors trained on STS-B, WikiANN, CoNLL-2003, CoNLL-2000 and Movie Reviews compress BEIR queries, scored with the soft mask. Item 10 (STS-B target) is kept as a CSV but is no longer plotted.

nDCG@10, mean of SciFact, NFCorpus and FiQA (full query .390):

| Trained on | ρ=.1 soft | ρ=.3 soft | ρ=.5 soft | ρ=.7 soft | ρ=.1 hard | ρ=.5 hard |
|---|---|---|---|---|---|---|
| STS-B | .324 | .335 | .357 | .370 | .045 | .310 |
| WikiANN | .255 | .268 | .342 | .367 | .043 | .288 |
| CoNLL-2003 | .153 | .258 | .327 | .364 | .063 | .319 |
| CoNLL-2000 | .085 | .231 | .318 | .361 | .065 | .319 |
| Movie Reviews | .074 | .191 | .274 | .335 | .063 | .278 |
| Random | .037 | .078 | .159 | .251 | | |

Every selector beats random at every ρ. At low ρ the soft mask inflates STS-B and WikiANN the most, because it doesn't enforce the budget: STS-B at ρ=.1 is .324 soft vs .045 hard. From ρ=.5 up, soft and hard are within .05.
