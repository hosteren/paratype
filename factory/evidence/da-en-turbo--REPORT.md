# Factory report: da-en-turbo

Word error rate in percent, 2026-12-13.

## Held-out (test split)

| model | all | da | en | loops |
|---|---:|---:|---:|---:|
| large-v3-turbo | 10.51 | 14.37 | 5.15 | 0 |
| edda-v0.2 | 29.27 | 7.51 | 59.52 | 10 |
| dare_ties-enc60-dec15 | 7.67 | 8.55 | 6.43 | 0 |
| della-enc60-dec15 | 7.62 | 8.40 | 6.55 | 0 |
| slerp-enc60-dec15 | 7.61 | 8.28 | 6.67 | 0 |
| dare_ties-enc75-dec45 | 12.95 | 7.49 | 20.54 | 4 |

## Gate

- **dare_ties-enc60-dec15**: refused: da error 8.55% is over the limit of 8.51%; en error 6.43% is over the limit of 6.15%
- **della-enc60-dec15**: refused: en error 6.55% is over the limit of 6.15%
- **slerp-enc60-dec15**: refused: en error 6.67% is over the limit of 6.15%
- **dare_ties-enc75-dec45**: refused: 4 clips came out as repetition loops; combined error 12.95% does not beat the best parent's 10.51%; en error 20.54% is over the limit of 6.15%

**No model passed. Nothing to publish.**

## Tuning (dev split, used to choose)

| model | all | da | en | loops |
|---|---:|---:|---:|---:|
| dare_ties-enc60-dec15 | 7.74 | 8.34 | 7.16 | 0 |
| della-enc60-dec15 | 7.82 | 8.37 | 7.29 | 0 |
| slerp-enc60-dec15 | 7.91 | 8.14 | 7.69 | 0 |
| dare_ties-enc50-dec15 | 7.92 | 8.94 | 6.93 | 0 |
| dare_ties-enc70-dec15 | 8.01 | 8.24 | 7.79 | 0 |
| dare_ties-enc60-dec25 | 8.19 | 8.08 | 8.30 | 0 |
| dare_ties-enc50-dec25 | 8.23 | 8.67 | 7.81 | 0 |
| dare_ties-enc70-dec25 | 8.38 | 7.96 | 8.78 | 0 |
| dare_ties-enc50-dec35 | 9.83 | 8.18 | 11.43 | 1 |
| large-v3-turbo | 10.00 | 14.60 | 5.52 | 0 |
| dare_ties-enc60-dec35 | 10.05 | 7.87 | 12.17 | 0 |
| dare_ties-enc70-dec35 | 10.56 | 7.67 | 13.38 | 0 |
| edda-v0.2 | 33.66 | 7.02 | 59.56 | 3 |
