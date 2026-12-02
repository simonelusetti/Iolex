#!/usr/bin/env bash
# Rebuttal: CoNLL-2003 selectors in the submission's setting -- subword pieces as the
# selection unit (+model.selector.unit=token, the pre-2026-09-09 behaviour), Pythia
# without keep_last, E5 without keep_nonword (prefix masked) -- to test whether the
# submitted Fig. 3 pattern comes from piece-level selection. Otherwise identical to
# the stored conll2003 runs (lr 1e-3, 10 epochs, 3 rhos per step), seeds 0-2.
set -u
cd /home/simonelusetti/Iolex
F=".venv/bin/forge --config-dir old/conf --config-name config -M train grid"
C="data.dataset=conll2003 +model.selector.unit=token runtime.device=cuda runtime.grid=true train.continue=true runtime.eval.stsb=false"
$F $C data.encoder.family=sbert data.encoder.pooling=mean runtime.data.batch_size=16 --sweep runtime.seed=0,1,2
$F $C data.encoder.family=e5 data.encoder.pooling=mean runtime.data.batch_size=16 --sweep runtime.seed=0,1,2
$F $C data.encoder.family=llm data.encoder.pooling=last runtime.data.batch_size=8 --sweep runtime.seed=0,1,2
echo "[$(date -Is)] CONLL_TOKENS_DONE"
