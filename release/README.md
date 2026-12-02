# No Checked Baggage: Forcing Sentence Encoders to Keep Only Essential Tokens

Minimal PyTorch + Hydra implementation for reproducing the paper's experiments and figures.

## Setup

```bash
pip install -r requirements.txt
```

Everything is configured through [`config.yaml`](config.yaml) and executed through [`run.py`](run.py) (`runtime.device=cuda` or `cpu`; `-m runtime.seed=0,1,2` for multi-seed sweeps).

## Output Layout

Only raw artifacts are stored; preference tests, grounding metrics/CIs, and plots are computed on the fly from these folders:

```text
outputs/
├── selectors/<dataset>/<encoder>/<tag>/seed_<seed>/
│   ├── config.yaml
│   ├── selector.pt          # best-eval selector MLP weights
│   └── selections.npz       # hard & soft word masks over the test split (+ labels on NLU corpora)
├── taggers/<dataset>/<encoder>/seed_<seed>/
│   ├── config.yaml
│   ├── model.pth            # trained 2-layer MLP NER tagger weights
│   └── predictions.json     # gold & per-epoch predicted tag IDs over the test split
├── preservation/
│   ├── prunepert/<task>/seed_<seed>.pt
│   ├── <task>[_<tag>].json                      # selector + all baselines (incl. PrunePert): task, fidelity, length terciles, stability
│   └── transfer_<encoder>_on_<target>[_<tag>].json  # any encoder's selectors evaluated on any target task (beir, stsb, pile)
└── figures/                 # Figs. 2, 3, 4, 5 & Supplementary Fidelity
```

## Reproducing the Paper

### 1. Train Selectors

**Home-task selectors (Fig. 2a–c):**
```bash
# SBERT on STS-B
python run.py -m stage=train_selector data.dataset=stsb encoder.family=sbert runtime.seed=0,1,2

# E5 on BEIR training queries (special tokens + "query: " prefix kept)
python run.py -m stage=train_selector data.dataset=beir_queries encoder.family=e5 \
  selector.keep_special=true runtime.seed=0,1,2

# Pythia-410M on The Pile (128-token windows, forward KL next-token objective)
python run.py -m stage=train_selector data.dataset=pile_causal encoder.family=pythia \
  data.max_length=128 data.shuffle=true selector.keep_special=true \
  train.objective=next_token_kl train.epochs=15 train.lr=3e-4 train.grad_clip=1.0 \
  train.batch_size=8 runtime.seed=0,1,2
```

**NLU corpus selectors (Figs. 2d, 3, 4, 5):**
```bash
# CoNLL-2003 across all three encoders (Figs. 3 & 4)
python run.py -m stage=train_selector data.dataset=conll2003 encoder.family=sbert,e5 runtime.seed=0,1,2
python run.py -m stage=train_selector data.dataset=conll2003 encoder.family=pythia train.batch_size=8 runtime.seed=0,1,2

# SBERT across WikiANN, CoNLL-2000, and Movie Reviews (Figs. 2d & 5)
python run.py -m stage=train_selector data.dataset=wikiann,conll2000,movie_rationales encoder.family=sbert runtime.seed=0,1,2
```

### 2. Train Downstream NER Taggers (Fig. 4)

```bash
python run.py -m stage=train_tagger tagger.dataset=conll2003 encoder.family=sbert,e5,pythia runtime.seed=0,1,2
```

### 3. Run Preservation & Transfer Evaluations (Fig. 2 & Supplementary)

`eval.mask` defaults to `hard` (hard top-$k$ binary mask); pass `eval.mask=soft` to evaluate with the training-time soft mask $z(\rho)$. Missing PrunePert scorers are trained and cached under `outputs/preservation/prunepert/` automatically.

```bash
# Home-task preservation + direct fidelity + length terciles + stability (Fig. 2a–c)
python run.py stage=preservation eval.task=sbert
python run.py stage=preservation eval.task=e5
python run.py stage=preservation eval.task=pythia eval.batch_size=8

# Cross-corpus & cross-task transfer (Fig. 2d defaults: SBERT selectors from 5 corpora on BEIR)
python run.py stage=transfer

# Any other transfer combo works identically, e.g. E5 selector trained on BEIR scored on STS-B:
# python run.py stage=transfer encoder.family=e5 eval.transfer_target=stsb eval.transfer_sources=[beir_queries]
```

### 4. Generate Figures & Print Summary Tables

Computes exact CMH preference tests, grounding Pearson $r$ + 95% cluster-bootstrap CIs, prints supplementary tables, and saves all PDFs to `outputs/figures/`:

```bash
python run.py stage=figures
```

### 5. Supplementary Ablations

```bash
# Temperature sensitivity (tau_rank / tau_gate x1/4, x4)
python run.py -m stage=train_selector data.dataset=stsb encoder.family=sbert \
  selector.tau_rank=0.0125 train.tag=tau_rank_0.0125 runtime.seed=0,1,2
python run.py stage=preservation eval.task=sbert eval.selector_tag=tau_rank_0.0125 eval.methods=[selector]

# Rho-conditioning ablation
python run.py -m stage=train_selector data.dataset=stsb encoder.family=sbert \
  selector.condition_on_rho=false train.tag=no_rho runtime.seed=0,1,2
python run.py stage=preservation eval.task=sbert eval.selector_tag=no_rho eval.methods=[selector]
```
