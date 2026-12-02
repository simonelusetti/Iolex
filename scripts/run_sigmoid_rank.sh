#!/usr/bin/env bash
# Does the rank standardisation matter? Every selector behind the 4-panel Fig. 2 retrained with
# the submitted paper's formula p_ij = sigma((sigma(s_i) - sigma(s_j)) / tau_rank), no
# standardisation (+model.selector.rank_input=sigmoid, label suffix /sigmoid-rank), otherwise
# the identical configs; then the home tasks (selectors only), the BEIR cross-corpus panel, and
# rebuttal_results/figures/stsb_sigmoid_rank.pdf.
#
#   tmux new-session -d -s sigrank "scripts/run_sigmoid_rank.sh 2>&1 | tee -a outputs/sigmoid_rank.log"
set -u
cd /home/simonelusetti/Iolex
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
F=".venv/bin/forge --config-dir old/conf --config-name config -M train grid"
C="runtime.grid=true train.continue=true runtime.device=cuda +model.selector.rank_input=sigmoid"
PY=".venv/bin/python -W ignore"
step () { echo "[$(date -Is)] $*"; }

step "train sbert stsb";        $F $C data.dataset=stsb data.encoder.family=sbert data.encoder.pooling=mean runtime.data.batch_size=16 --sweep runtime.seed=0,1,2
step "train sbert wikiann";     $F $C data.dataset=wikiann data.encoder.family=sbert data.encoder.pooling=mean runtime.data.batch_size=16 --sweep runtime.seed=0,1,2
step "train sbert conll2003";   $F $C data.dataset=conll2003 data.encoder.family=sbert data.encoder.pooling=mean runtime.data.batch_size=16 --sweep runtime.seed=0,1,2
step "train sbert conll2000";   $F $C data.dataset=conll2000 data.encoder.family=sbert data.encoder.pooling=mean runtime.data.batch_size=8 --sweep runtime.seed=0,1,2
step "train sbert movie";       $F $C data.dataset=movie_rationales data.encoder.family=sbert data.encoder.pooling=mean runtime.data.batch_size=8 runtime.seed=42
step "train e5 beir_queries";   $F $C runtime.eval.stsb=false data.dataset=beir_queries data.encoder.family=e5 \
    data.encoder.pooling=mean model.keep_special=true +model.selector.keep_nonword=true \
    runtime.data.batch_size=16 --sweep runtime.seed=0,1,2
step "train pythia pile";       $F $C runtime.eval.stsb=false data.dataset=pile_causal data.encoder.family=llm \
    data.encoder.pooling=last data.max_length=128 data.shuffle=true model.keep_special=true \
    +model.selector.keep_last=true +model.loss.objective=next_token_kl \
    model.optim.lr=3e-4 train.epochs=15 +train.gradient_clip=1.0 +train.selector_only_checkpoint=true \
    runtime.data.batch_size=8 --sweep runtime.seed=0,1,2

for t in sbert e5 pythia; do
    step "eval home task $t"
    $PY analysis/scripts/home_task_baselines.py --task $t --variant /sigmoid-rank --only selector,selector_soft --out-suffix _sigmoid-rank
done
step "eval cross-corpus BEIR"; $PY analysis/scripts/rebuttal_cross_corpus_beir.py /sigmoid-rank
step "figure";                 $PY analysis/scripts/rebuttal_figures.py _sigmoid-rank
step "SIGMOID_RANK_DONE"
