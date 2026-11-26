# Fault-detection models on the Tennessee Eastman Process, compared on one honest scorecard

## What this is

A hands-on comparison of the main fault-detection models (PCA, dynamic PCA, Isolation Forest, an autoencoder, gradient boosting) on the public Tennessee Eastman Process (TEP) simulation data. Every model is scored the same way: alarm limits set on held-back normal runs, detection rate per fault, detection delay, false-alarm rate. It also tests which readings a contribution plot blames and whether a Claude assistant with plant-history tools can name the faulted plant area. The full write-up is [results/report/report.md](results/report/report.md).

## Limits

Read these before the numbers.

- **Simulated data.** TEP is a simulation of a chemical plant, not a real plant. No real plant was tested.
- **One seed-42 split.** One partition of the run numbers, one fit per model, no repeats over splits. Differences of a few points between models are not findings.
- **No confidence intervals on the detection numbers.** (Only the assistant scores carry 95% intervals.)
- **Rieth et al. (2017) data, not the Braatz files** most papers use. Same 20 faults, different noise and run counts, so compare patterns, not exact percentages.
- **Faults 3, 9 and 15 are not detected by any model** (highest rate on any of them: 0.021, against false-alarm rates near 0.01). The "without 3, 9, 15" columns below leave them out, as the literature often does.
- **The assistant is scored on 36 fault cases**, out of 70 frozen cases, with faults 3, 9, 15 and 16-20 excluded from that headline (as in `report.md`). With 36 cases the intervals are wide. The second version adds a trained classifier, so its gain shows that a classifier helps, not better reasoning. Claude may also remember the published TEP papers.

## Headline results

Testing runs (500 per fault, 500 fault-free), alarm limit set so each model false-alarms on about 1% of normal samples. FDR is the share of post-onset samples a model flags. Source: [results/scorecard.csv](results/scorecard.csv), also tabulated in [report.md](results/report/report.md). The two tracks are never ranked against each other.

**Unsupervised track** (learns from normal runs only; 4 of 8 models shown, all in the scorecard):

| Model | FAR | Mean FDR, all 20 faults | Mean FDR without faults 3, 9, 15 |
|---|---|---|---|
| PCA SPE (the reference) | 0.010 | 0.628 | 0.737 |
| DPCA SPE (2 lags) | 0.009 | 0.646 | 0.758 |
| Autoencoder (2 lags) | 0.010 | 0.655 | 0.769 |
| Isolation Forest (no lags) | 0.011 | 0.375 | 0.439 |

The top four unsupervised models sit within 0.032 of each other, so no winner is called among them.

**Supervised track** (also learns from labelled faults):

| Model | FAR | Mean FDR, all 20 faults | Mean FDR without faults 3, 9, 15 |
|---|---|---|---|
| Gradient boosting (2 lags) | 0.011 | 0.811 | 0.951 |

**Faults the supervised model never saw.** Retrained without faults 1, 8, 13, 14 and 16, it flags 0.863 of samples on those five, against 0.953 when it saw them and 0.806 for PCA SPE (no labels). Fault 16 carries 90% of the gap to PCA SPE. Source: [results/phase-3/unseen_fault.csv](results/phase-3/unseen_fault.csv).

**Assistant, right plant area on 36 fault cases:** 27 of 36 with PCA tools only (95% interval 0.59 to 0.86); 36 of 36 after adding a trained classifier (0.90 to 1.00). Source: [results/phase-3/assistant_v1_vs_v1.1.csv](results/phase-3/assistant_v1_vs_v1.1.csv).

## How it was built

A process engineer directed Claude Code agents through a fixed loop: write a spec with acceptance criteria, have a builder agent implement it test-first, then pass a review gate (a PASS/FAIL review against the spec, plus a data-leakage check) before the next phase. Decisions that were expensive to undo were recorded as decision records in [docs/adr/](docs/adr/), and the project terms (run, onset, FDR, FAR, alarm limit) are defined in [CONTEXT.md](CONTEXT.md). Specs for each phase are in [.scratch/](.scratch/). The agent and skill definitions are in [.claude/](.claude/).

## Reproduce

Python 3.11. The pinned [requirements.txt](requirements.txt) includes `pywin32`, so it installs on Windows only; the project was built and run on Windows 11 (laptop, Intel i5-1135G7, 7.7 GB RAM, CPU only). On Linux or macOS remove that line first. Commands use Windows venv paths; use `.venv/bin/python` elsewhere.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/prepare_data.py          # downloads the four Rieth files from Harvard Dataverse and converts them to parquet
.venv/Scripts/python -m src.split                     # the seed-42 run groups
.venv/Scripts/python scripts/mspc_dev.py              # PCA / DPCA on development runs (lag choice)
.venv/Scripts/python scripts/mspc_final.py            # PCA / DPCA on the testing files, scorecard rows
.venv/Scripts/python scripts/ml_dev.py                # Isolation Forest, autoencoder, gradient boosting tuning
.venv/Scripts/python scripts/ml_final.py              # the same on the testing files, unseen-fault test
.venv/Scripts/python scripts/diagnose_final.py        # blame and hidden-fault tables
.venv/Scripts/python scripts/make_report.py           # rebuild the report and charts from saved results
.venv/Scripts/python -m pytest -q                     # the tests
```

Notes:

- The download is about 1.4 GB of `.RData` in total (kept in `data/`, which is git-ignored); the parquet files are larger. Each file is converted to parquet in a child process that is stopped if it passes 6 GB of RAM.
- The saved results are in `results/`, so you can read the report without rerunning anything. `make_report.py` only reads saved results files, except for one fault 6 testing run.
- The assistant scripts (`assistant_build.py`, `assistant_eval.py`, `assistant_score.py`) need the Claude CLI, cost money, and their session transcripts are not in git. `diagnose_dev.py` (permutation importance) took about 8 hours on the laptop. The full order of commands is in the "Reproduce it" section of [report.md](results/report/report.md).
- Training times on the laptop: PCA and DPCA about 1 s, autoencoder 342 s, gradient boosting 904 s (one fit).

## Repo map

| Path | What is there |
|---|---|
| `src/` | Library code: data loading, split, PCA/DPCA, models, evaluation, contributions, diagnosis, report builders, and the assistant (`src/assistant/`, an MCP server over a replayed plant history) |
| `scripts/` | One entry point per step (see Reproduce) plus the process-flow-diagram checks |
| `tests/` | pytest suite |
| `results/` | Saved metrics and charts per phase; `results/scorecard.csv` is the one scorecard; `results/report/` is the written report |
| `docs/adr/` | Decision records |
| `CONTEXT.md` | Project glossary |
| `plant-notes/` | Plant notes from public sources (process description, variable list, disturbance list) used by the assistant |
| `research/` | Literature and benchmark notes |
| `docs/figures/` | The process flow diagram |
| `.scratch/` | The per-phase specs |
| `.claude/` | Agent, skill and review-gate definitions |
| `tools/` | A helper prompt used to draw the flow diagram |
| `data/` | Downloaded and converted data (not in git) |

## Data and credits

- **Data:** Rieth, Amsel, Tran and Cook (2017), "Additional Tennessee Eastman Process Simulation Data for Anomaly Detection Evaluation", Harvard Dataverse, [doi:10.7910/DVN/6C3JR1](https://doi.org/10.7910/DVN/6C3JR1).
- **Process:** J. J. Downs and E. F. Vogel (1993), "A plant-wide industrial process control problem", Computers & Chemical Engineering 17(3), 245-255.
- **Benchmark compared against:** Rato and Reis (2013), Chemometrics and Intelligent Laboratory Systems 125:101-108 (PCA and DPCA detection rates per fault, in [results/phase-2/vs_literature.csv](results/phase-2/vs_literature.csv)).
- **Lag choice:** the rule of Ku et al. (1995).
- Inspired by Scott Duncan's TEP posts.

## License

MIT, see [LICENSE](LICENSE). The data is not included: it is downloaded from Harvard Dataverse under its own terms (Rieth et al. 2017).
