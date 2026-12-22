# Multiscale Goodness-of-Fit Diagnostics via the Fisher Divergence Spectrum

Replication code and data for:

> **Multiscale Goodness-of-Fit Diagnostics via the Fisher Divergence Spectrum**  
> Qinming Zhang (School of Statistics, University of International Business and Economics)

## Setup

All paths are relative to the repository root. Install Python dependencies (tested on Python 3.12):

```bash
pip install -r requirements.txt
```

On Windows, set `PYTHONUTF8=1` before running scripts. Main replication scripts live in `03_code/`; run them with `03_code/` as the working directory.

## Directory Layout

- `03_code/`: Multiscale test (`T_S`), aggregated KSD benchmarks, leverage-model analysis, figure/table builders, and stored block/summary outputs.
- `03_code/fix_2026-12-22/`: Exact far-tail score evaluation for the AR(1) generalized two-piece $t$ leverage row (`fs_exact_two.py`, `fs_numbers.py`), converged Value+Normal GARCH refit and Figure 1 rebuild (`fs_hml_refit.py`, `fs_fig1.py`), $M=5$ smoothed KL averages (`fs_kl_reps_m5.py`, `fs_b3.py`, `fs_spike_kl.py`), and resplitting check (`fs_c1_resplit.py`).
- `first_round/`: First-round simulation scripts (`simulation/`), empirical GARCH factor-return scripts (`empirical/`), and daily Fama-French three-factor data (`data/`).

## Reproducing Results

From `03_code/`:

| Step | Command | Main Seed |
|---|---|---|
| Environment self-checks | `python duet_stein_agg/selftest.py` and `python duet_stein_app/selftest.py` | — |
| Spike alternatives (1,000 replications/cell) | `python spike_worker.py` | `2026122019` |
| Multiscale test $T_S$ (heavy tails, skewness, bimodality) | `python stein_worker.py s1` and `python stein_worker.py p2` | `2026122052` |
| Aggregated KSD on matched samples | `python duet_stein_agg/agg_worker.py` | same seeds |
| Fama-French factors (22 GARCH-type models, 200 bootstrap samples) | `python duet_stein_app/app_worker.py PART PARTS` | `2026122071` |
| Asymmetric variance (leverage) models for Market | `python lev_worker.py` and `python lev_worker2.py` | `2026122021-23`, `2026122031` |
| Summaries and tables | `python stein_aggregate.py`, `python steinapp_summary.py`, `python merge_numbers.py` | — |
| Paper figures | `python figure/fig_merge.py ../first_round` | — |
| Exact far-tail & KL averages | `python fix_2026-12-22/fs_numbers.py 100` and `python fix_2026-12-22/fs_spike_kl.py` | — |

Stored block outputs (`blocks/`, `stein_blocks/`, `lev_blocks/`, `duet_stein_app/out/`, `results/`) are included so summary and figure scripts run immediately; worker scripts skip blocks that already exist.

## License

Code is released under the MIT License. Fama-French daily factor returns are obtained from Kenneth French's Data Library.
