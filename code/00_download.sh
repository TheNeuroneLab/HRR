#!/bin/sh
# Official CFPB/FFIEC bulk snapshot files, one at a time. Usage: 00_download.sh 2023 2018 ...
cd "$(dirname "$0")/../data/raw" || exit 1
for y in "$@"; do
  curl -sSf -C - --retry 5 -o ${y}_lar.zip https://files.ffiec.cfpb.gov/static-data/snapshot/$y/${y}_public_lar_csv.zip && shasum -a 256 ${y}_lar.zip >> sha256.txt && echo done $y
done
