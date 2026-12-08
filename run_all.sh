#!/bin/sh
# Reproduce everything: ~2 min on a laptop. Data are already in data/ (see REPORT.md for sources).
for m in d18O joint; do for k in naive robust; do python3 fit.py $m $k 8 > results/log_${k}_${m}.txt & done; done; wait
python3 published_sets.py
python3 analyze.py
