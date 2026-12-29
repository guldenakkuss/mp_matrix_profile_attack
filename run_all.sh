#!/usr/bin/env bash
# Main experiment: 60 random IHEPC days, n=200, m=10, dE and dZ, 100 s budget per series, 4 workers.
set -e
DATA=${DATA:-data/household_power_consumption.txt}
W=${WORKERS:-4}
for DIST in E Z; do
  for ((w=0; w<W; w++)); do
    python3 src/run_reconstruction.py --data "$DATA" --out results --num 60 --dist $DIST --worker $w --workers $W > logs/main_${DIST}_$w.log 2>&1 &
  done
  wait
done
# Auxiliary knowledge (Table 5, A_sparse: 1 point / 30 min) on the first 20 days
for DIST in E Z; do
  for ((w=0; w<W; w++)); do
    python3 src/run_reconstruction.py --data "$DATA" --out results --num 60 --dist $DIST --aux sparse30 --limit 20 --worker $w --workers $W > logs/aux_${DIST}_$w.log 2>&1 &
  done
  wait
done
# Budget sensitivity: first 8 days, dE, 400 s instead of 100 s
for ((w=0; w<W; w++)); do
  python3 src/run_reconstruction.py --data "$DATA" --out results --num 60 --dist E --budget 400 --label b400 --limit 8 --worker $w --workers $W > logs/b400_$w.log 2>&1 &
done
wait
