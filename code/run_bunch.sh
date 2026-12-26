#!/bin/sh
cd "$(dirname "$0")/.." || exit 1
echo 2018 2019 2020 2021 2022 2023 2024 2025 | tr ' ' '\n' | xargs -P 2 -I{} .venv/bin/python -W ignore code/04_bunching.py {} 3; echo ALLDONE
