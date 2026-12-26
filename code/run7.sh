#!/bin/sh
# run7.sh SCRIPT THREADS "PAIR PAIR" ... : two years at a time
S=$1; T=$2; shift 2
for p in "$@"; do for y in $p; do .venv/bin/python -W ignore code/$S.py $y $T > logs/s7/${S}_$y.log 2>&1 & done; wait; done
