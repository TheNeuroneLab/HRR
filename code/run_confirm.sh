#!/bin/sh
cd "$(dirname "$0")/.." || exit 1
for pair in "2023 2018" "2024 2022" "2025 2019" "2020 2021"; do for y in $pair; do .venv/bin/python code/03_confirm.py $y 4 & done; wait; done; echo ALLDONE
