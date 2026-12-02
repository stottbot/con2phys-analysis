# CON²PHYS analysis code (Jeff Stott)

This is the code behind my submission to the CON²PHYS many-analysts study (https://mchini.github.io/con2phys/).
The dataset and the instructions are on the organisers' page. The data are not in this repository.

`answers_and_main_figures.pdf` shows, for each question, the answer I gave and the main figure I looked at.

## How the code is organized

| Folder | What is in it |
|---|---|
| `common/` | Data loader, statistics, strict configs, LFP cleaning (mains notch), results and receipts, figure style, checkpoints |
| `data_checks/` | Unpacking, the per-mouse inventory, the time-alignment check, the duplicate-unit check |
| `q01_firing_rate/` to `q15_complexity/` | One folder per question (table below) |
| `fieldtrip_check/` | Check of the Q5 and Q6 connectivity measures against FieldTrip (MATLAB) |
| `review_pages/` | Builds the review PDFs (raw data first, then per mouse, then sensitivity) |
| `run_tools/` | Runs the parameter sweeps and the alternative runs a few at a time |
| `questionnaire/` | Lays out the answer notes to fit the form |
| `tests/` | Tests of the config class |

Inside a question folder:
- `qNN_<name>.py` is the main analysis.
- `qNN_alt_*.py` and other `qNN_*.py` files are sensitivity analyses and checks.
- `fig_qNN_*.py` draws figures from saved run tables. It does not recompute.
- `qNN_answer_table.py` builds the table and the method note for the form from the saved run tables.

## The questions

| Q | Folder | Main analysis | Measure in the answer table |
|---|---|---|---|
| 1 | `q01_firing_rate` | `q01_firing_rate.py` | Mean firing rate over units (Hz) |
| 2 | `q02_lfp_power` | `q02_lfp_power.py` | Welch power, 1-100 Hz |
| 3 | `q03_ripples` | `q03_ripples.py` | Ripple-band events per minute |
| 4 | `q04_pairwise_interactions` | `q04_alt_crosscorr.py` | Spike-train cross-correlation within 100 ms |
| 5 | `q05_undirected_connectivity` | `q05_lfp_wpli.py` | Weighted phase-lag index between region LFPs |
| 6 | `q06_directed_connectivity` | `q06_lfp_psi.py` | Phase-slope index |
| 7 | `q07_fast_spiking_density` | `q07_fast_spiking_density.py` | Percent of narrow-spiking units |
| 8 | `q08_phase_locking` | `q08_phase_locking.py` | Pairwise phase consistency, 4-10 Hz |
| 9 | `q09_ei_ratio` | `q09_ei_ratio.py` | Aperiodic exponent of the LFP spectrum |
| 10 | `q10_intrinsic_timescale` | `q10_intrinsic_timescale.py` | Decay time of the spike autocorrelation (ms) |
| 11 | `q11_info_variable_a` | `q11_info_variable_a.py` | Mutual information about variable A (bits) |
| 12 | `q12_segment_variable_c` | `q12_segment_variable_c.py` | Mutual information about variable C per trial segment (bits) |
| 13 | `q13_dimensionality` | `q13_dimensionality.py` | Participation ratio of spike-count covariance |
| 14 | `q14_modularity` | `q14_modularity.py` | Not answered |
| 15 | `q15_complexity` | `q15_complexity.py` | Normalised permutation entropy |

## Conventions used throughout

- The mouse is the unit of analysis. Confidence intervals are percentile bootstraps over mice (10,000 resamples).
- Regions are compared within mouse. Differences are given as percentages from the geometric mean of per-mouse ratios.
- Every analysis choice is a field of the config block at the top of its script. Unknown or misspelled fields are rejected.
- Each headline result has sensitivity runs over the choices that could change it, and a second, independent computation in the same script.
- A missing or excluded value is NaN with a logged warning, never a silent zero.
- Every run writes its tables, figures and a `receipt.json` (config, code version, warnings) to a new timestamped folder. Nothing is overwritten.
- The regions are used only as Region 1, 2 and 3, as provided.

## Running it

Python 3.12 with numpy, scipy, pandas, matplotlib, scikit-learn, statsmodels, networkx and neurodsp. FieldTrip is needed only for `fieldtrip_check/`.

The folder paths are the ones on my workstation. Set the data and output folders in `common/con2phys_paths.py`.
Some figure and answer-table scripts name a specific saved run folder, so they need that run to exist first.

    python q01_firing_rate/q01_firing_rate.py

## How this was made

I used Claude Code (Anthropic) to write this code. I chose the analyses, the measures and the settings, reviewed the results and the figures, and answered the questionnaire myself.
