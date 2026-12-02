#!/usr/bin/env bash
# Rebuttal: direct fidelity of every home-task baseline (selector soft/hard, PrunePert, lexical, random).
set -u
cd /home/simonelusetti/Iolex
M=selector,selector_soft,prunepert,pos,tfidf,stopwords,entities,random
for t in sbert e5 pythia; do
    .venv/bin/python -W ignore analysis/scripts/home_task_baselines.py --task $t --only $M --out-suffix _fidelity
done
echo "[$(date -Is)] FIDELITY_DONE"
