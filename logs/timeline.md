# Order of the first holdout test (UTC, 2026-12-24)
Source: time stamps that the tool used for the analysis attached to each command. They are our own record; no third party stamped them.

| Time | Step |
|---|---|
| 07:29:01 | Download of all eight yearly files starts (`00_download.sh`) |
| 07:30:55 - 07:39:16 | Development, on `data/parquet/2023.parquet` only |
| 07:36:32 | The other years are converted to parquet; the script prints the number of rows and no result |
| 07:41:47 | `DESIGN.md` written: sample, method, H1-H7 with thresholds |
| 07:42:18 | `03_confirm.py` written; checksums of protocol and code in `design.sha256` |
| 07:42 - 07:47 | `run_confirm.sh`: first analysis of 2018-2022, 2024 and 2025 (`confirm.log`) |

All files were therefore on disk before the protocol was frozen. Later rounds are logged with dates in `DESIGN.md`.
