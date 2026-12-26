#!/bin/sh
# trees on the repaired file, all years, two at a time (Enterprise results kept)
for p in "2018 2019" "2020 2021" "2022 2023" "2024 2025"; do for y in $p; do .venv/bin/python -W ignore code/63_adaptive.py $y 3 boost > logs/s7/63b_$y.log 2>&1 & done; wait; done
