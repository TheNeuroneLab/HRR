<h1 align="center">Hidden in the Ratio</h1>

<p align="center"><em>Reconstruction and Record Matching Attacks on Binned Mortgage Records</em></p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#repository-guide">Repository guide</a> ·
  <a href="#full-reproduction">Full reproduction</a> ·
  <a href="#research-protocol">Research protocol</a>
</p>

---

Since 2018, public U.S. mortgage records released under the Home Mortgage Disclosure Act (HMDA) have reported loan amounts and property values as midpoints of $10,000 bins. The combined loan-to-value ratio and dollar fees retain the precision reported by lenders.

This repository contains the code, research protocol, and aggregate results for *Hidden in the Ratio*. The study measures how much information the published fields reveal about the underlying amounts, checks the estimates against exact amounts available in other public datasets, and evaluates how rounding related fields together affects privacy and research utility.

> [!IMPORTANT]
> Use this code to evaluate and improve public data releases. Keep analysis outputs at the aggregate level and avoid using the code to identify people or linking records to deeds or other personal records.

## Quick start

Recreate the data tables and plotted series from the [committed aggregate results](results/) using Python 3.15. Set up the environment and run the exhibit generator from the repository root.

```bash
python3.15 -m venv .venv
.venv/bin/python -m pip install numpy==2.5.5
.venv/bin/python code/29_exhibits.py
```

[The exhibit generator](code/29_exhibits.py) writes LaTeX tables and figures and a `numbers.json` file to `exhibits/`. The directory includes additional exhibits, and wording and layout may differ from the paper.

> [!TIP]
> The quick start uses only NumPy and the aggregate JSON files already in the repository. You can run it without downloading the source datasets.

## Repository guide

| Path | Contents |
| --- | --- |
| [`code/`](code/) | Data preparation, analysis, validation, and exhibit generation scripts |
| [`results/`](results/) | Aggregate JSON outputs used in the paper’s tables and figures |
| [`DESIGN.md`](DESIGN.md) | Research protocol and outcomes for all 30 predictions, including misses, corrections, and withdrawn claims |
| [`logs/`](logs/) | Timeline, first holdout run and summary, and recorded checksums |
| [`requirements.txt`](requirements.txt) | Pinned Python dependencies for the full analysis |

The repository shares aggregate outputs only. Raw datasets, recovered amounts, matched records, and fitted model files (`theta_*.npz`) are excluded.

## Full reproduction

The full analysis was tested with Python 3.15 on an eight-core machine with 8 GB of memory. Run at most two analysis scripts at a time. From the repository root, create the environment from the quick start if needed, then install the full dependencies and create the input directories.

```bash
.venv/bin/python -m pip install -r requirements.txt
mkdir -p data/raw data/parquet data/limits data/pudb/ama data/pudb/ent data/util data/uk logs/s7
```

| Input | Source | Local path |
| --- | --- | --- |
| HMDA snapshot files, 2018–2025 (7.7 GB) | [HMDA download script](code/00_download.sh), which accepts a list of years | `data/raw/` |
| Conforming loan limits | [FHFA conforming loan limit data](https://www.fhfa.gov/data/conforming-loan-limit) | `data/limits/` (see [the limits script](code/02_limits.py) for filenames) |
| FHLBank Acquired Member Assets and Enterprise public use files | [FHFA Public Use Databases](https://www.fhfa.gov/data/pudb) | `data/pudb/ama/YEAR.csv` and `data/pudb/ent/YEAR.zip` |
| Higher Level Learners in England, 2024/25 | [Department for Education release](https://explore-education-statistics.service.gov.uk/find-statistics/higher-level-learners-in-england/2024-25) | `data/uk/` (see [the UK analysis script](code/54_uk.py) for filenames) |

Prepare the HMDA extracts and conforming loan limits with [`01_extract.py`](code/01_extract.py) and [`02_limits.py`](code/02_limits.py). Run [`03_confirm.py`](code/03_confirm.py) before analyses that use its fitted models. Most scripts document usage in their opening docstring, commonly in the form `SCRIPT.py YEAR THREADS`.

<details>
<summary>Analysis script index</summary>

Script numbers refer to files in [`code/`](code/).

| Analysis | Scripts |
| --- | --- |
| Model and shared utilities | `core.py`, `lib2.py`, `lib4.py`, `lib7.py`, `lib8.py` |
| Data extraction and loan limits | `01`, `02` |
| Frozen tests and summary | `03`, `03b`, `run_confirm.sh` |
| Concentration around conforming loan limits | `04`, `run_bunch.sh` |
| Shuffled ratios, entropy, and publication rules | `05`, `05b` |
| Ratio, points, and conforming flag, plus exposure by tract | `06`, `07` |
| Counting law, lender-clustered intervals, and worked example | `08`, `10`, `11` |
| FHLBank matching and external validation | `30`–`32` |
| Record matching, placebo tests, and baselines without the ratio | `33`, `33b`, `38`, `39` |
| Baselines, defences, and cost | `34`–`37` |
| Enterprise data | `40`, `41` |
| Learned amount patterns and population-wide estimates | `43`, `44` |
| Fee fields, absent records, bin widths, synthetic data, group exposure, tree models, and matching after repair | `45`–`51` |
| Stronger adversaries, second liens, and a second publisher | `52`–`54` |
| Five-field repair and adaptive evaluation | `55`, `63` |
| Precision and coverage, boosted trees, and weighting | `56`–`58` |
| Income ratios and research utility | `60`–`62` |
| Tables and figures | `20`, `22`, `23`, `26`, `29` |

</details>

## Research protocol

The method was developed using the 2023 HMDA file. The sample, method, and initial predictions were recorded before analysis of the other years. [The protocol](DESIGN.md) records what had already been seen at each later stage. [The timeline](logs/timeline.md) and [first holdout summary](logs/confirm_summary.txt) document the sequence of runs and their outcomes.

Check that each recorded protocol checksum matches the corresponding prefix of the current `DESIGN.md`.

```bash
.venv/bin/python code/verify_log.py
```

The study authors maintain the log and its timestamps. [The checksum manifest](logs/design.sha256) also records earlier versions of scripts that were extended during the study. The protocol references some files from the separate manuscript workspace, including `tex/`, `archive_*`, and `24_claims.py`.
