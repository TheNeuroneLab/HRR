# Hidden in the Ratio

Code, protocol and aggregate results for the paper *Hidden in the Ratio: Reconstruction and Record Matching Attacks on Binned Mortgage Records*.

Since 2018 the public file of United States mortgages (HMDA) gives each loan amount and home value as the midpoint of a $10,000 bin, but prints their ratio and the fees as the lender reported them. This repository measures how much of the hidden amounts the ratio gives back, checks the answers against exact amounts published elsewhere, and tests which fields must be rounded together to stop the leak.

## What is here

| Path | Content |
|---|---|
| `code/` | Analysis scripts, numbered in the order in which they were written |
| `results/` | Aggregate output of every script (JSON), the source of all tables and figures |
| `DESIGN.md` | Protocol: all 30 predictions with thresholds, their outcomes, misses, corrections and withdrawn claims |
| `logs/` | Time-stamped log of the first holdout test, its output, and checksums |

**Not here, on purpose:** raw data, recovered amounts, matched records, and the fitted habit files (`theta_*.npz`). No output identifies a loan, a borrower or a lender.

## Responsible use

The data are public and contain no names, but the code recovers amounts that the publisher chose to hide. Please use it to test and improve data releases. Do not use it to identify people, do not link its output to deeds or other records of persons, and do not publish loan-level output.

## Tables, figures and numbers without the data

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python code/29_exhibits.py   # writes LaTeX tables/figures and numbers.json to exhibits/
.venv/bin/python code/verify_log.py    # checks DESIGN.md against the recorded checksums
```

The output reproduces every data table and every plotted series of the paper. `exhibits/` holds more tables and figures than the paper shows, and wording and layout can differ from the published version.

## Full run

Tested with Python 3.15 on 8 cores and 8 GB of memory; run at most two scripts at a time. Create the folders first:

```sh
mkdir -p data/raw data/parquet data/limits data/pudb/ama data/pudb/ent data/util data/uk logs/s7
```

| Data | Source | Place |
|---|---|---|
| HMDA snapshot files, 2018-2025 (7.7 GB) | `code/00_download.sh 2018 ... 2025` | `data/raw` |
| Conforming loan limits | https://www.fhfa.gov/data/conforming-loan-limit | `data/limits` (file names in `02_limits.py`) |
| FHLBank and Enterprise public use files | https://www.fhfa.gov/data/pudb | `data/pudb/ama/YEAR.csv`, `data/pudb/ent/YEAR.zip` |
| Higher level learners in England, 2024/25 | https://explore-education-statistics.service.gov.uk/find-statistics/higher-level-learners-in-england/2024-25 | `data/uk` (CSV files, names in `54_uk.py`) |

Usage is in the first line of most scripts, typically `SCRIPT.py YEAR THREADS`. `03_confirm.py` fits the habits that later scripts read, so run it first.

| Step | Script |
|---|---|
| Model and learning | `core.py`; shared functions in `lib2.py`, `lib4.py`, `lib7.py`, `lib8.py` |
| Extract, loan limits | `01`, `02` |
| Frozen tests and summary | `03` (`run_confirm.sh`), `03b` |
| Amounts around the legal limit | `04` (`run_bunch.sh`) |
| Shuffled ratios, entropy, publication rules | `05`, `05b` |
| Ratio with points and flag; exposure by tract | `06`, `07` |
| Counting law, worked example, lender-clustered intervals | `08`, `11`, `10` |
| FHLBank match, external truth | `30`, `31`, `32` |
| Record matching, placebo, attacker without the ratio | `33`, `33b`, `38`, `39` |
| Baselines, defences, cost | `34`, `35`, `36`, `37` |
| Enterprise file | `40`, `41` |
| Learned habits, all 39 million loans | `43`, `44` |
| Fee routes, missing loans, bins, synthetic data, groups, trees, matching after repair | `45`-`51` |
| Stronger adversaries, second loans, second publisher | `52`, `53`, `54` |
| Five-field repair, adaptive attackers | `55`, `63` |
| Precision and coverage, boosted trees, weighting | `56`, `57`, `58` |
| Income ratio, usefulness for research | `60`, `61`, `62` |
| Tables and figures | `20`, `22`, `23`, `26`, `29` |

## Protocol and checksums

The method was developed on the 2023 file. Sample, method and the first predictions were then written down before the other years were analysed; later rounds state what had been seen. `DESIGN.md` only grows, and `verify_log.py` shows that it still matches the checksum recorded at each stage. The log is our own record and was not stamped by a third party. `logs/design.sha256` also lists earlier versions of some scripts that were extended later, as `DESIGN.md` explains; checksums of manuscript files were left out.

`DESIGN.md` mentions a few files of the manuscript (such as `tex/`, `archive_*` and `24_claims.py`) that are not part of this repository.
