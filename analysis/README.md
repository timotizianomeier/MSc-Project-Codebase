# Analysis scripts

## Appendix generator

Generates the thesis appendix fragments (tables + pgfplots charts) from the
Qualtrics CSV exports into `analysis/output/`.

### Regenerate (the usual round)

1. Export all three surveys from Qualtrics ("Use numeric values") and drop
   the CSVs into the Box folder
   `MSc-Project-Storage-Timo/study-data/qualtrics/` — no renaming needed,
   the newest `pre-session-*` / `control-session-*` / `post-session-*` file
   of each kind is used automatically.
2. New participant since last time? Add the PID to `INCLUDE_PIDS` in
   `generate_appendix.py`.
3. ```bash
   cd ~/Projects/MSc-Project-Codebase/analysis
   .venv/bin/python compute_asrs.py        # rescore ASRS -> participant_groups.txt
   .venv/bin/python generate_appendix.py
   ```

The fragments are written to `analysis/output/` only (gitignored — they
contain verbatim participant answers). The thesis repo
(`MSc-Project-Final-Report`) is frozen as submitted and is never synced, so
`generate_appendix.py` has no `--sync`; `generate_results.py --sync` pushes
to the HRI paper repo only.

### Where things are configured

All knobs sit at the top of `generate_appendix.py`: data/output paths,
chart layout (`LIKERT_ROWS_PER_PAGE`, `LIKERT_CHART_HEIGHT`), open-ended
subheaders (`OE_HEADERS`), participant whitelist (`INCLUDE_PIDS`), grouping
mode + ASRS scoring knobs, and `PID_DISPLAY` (display-only renumbering
P11->P1 etc. — filenames and raw data always keep true PIDs; authoritative
mapping: `Participant_Linking_File.xlsx` on Box).

`compute_asrs.py` overwrites `participant_groups.txt` (next to the CSVs on
Box) on every run — re-apply manual group overrides afterwards, or edit the
file by hand and skip rerunning the scorer. `--dry-run` prints without
writing. The scorer also flags participants whose ASRS group contradicts
their self-reported diagnosis.

### Session-log parser

`parse_app_log.py <app log>` — stdlib-only; parses one robot/control app log
into `analysis/logs/<name>_csv/` (engagement.csv, emotion.csv, speech.csv,
events.csv, session.json). Run per session during study days; the CSV dirs
are synced to Box `study-data/analysis-csv/` by the end-of-day rsync.

### Environment

`analysis/.venv` (pandas + numpy + scipy; statsmodels for the mixed models
in `glmm_comparison.py`, Table 2 in `generate_results.py` and
`sensitivity_checks.py`; pingouin + bambi/PyMC only for `bayes_comparison.py`, the
paper-facing Bayesian exploration — Bayes factors + hierarchical
models; openpyxl for the second-coder `kappa.py`), separate from the study app's frozen venv:

```bash
python3 -m venv .venv && .venv/bin/pip install pandas numpy scipy statsmodels pingouin bambi openpyxl
```

One-off helper scripts (all run as `.venv/bin/python <script>` from this
directory): `bayes_comparison.py` (writes output/bayesdoc.tex),
`bayes_followup.py` (ROPE, prior sensitivity, poll-level models, Bayesian
TLX; writes output/bayes_followup.tex, ~13 min of sampling),
`glmm_verify.py` (hand-checks the LMM against delta tests),
`reeng_trace.py` (per-cue trace of the re-engagement analysis),
`build_data_package.py` (supervisor data package into ~/Downloads).

## Results generator

`generate_results.py` builds the results-chapter and HRI-paper fragments
(tables + charts) from the same Qualtrics exports and session logs:

```bash
.venv/bin/python generate_results.py          # write fragments only
.venv/bin/python generate_results.py --sync   # also push to the HRI paper repo
```

- `output/results-charts/` gets the report wording ("No-Robot");
  `output/results-charts-hri/` gets a paper-worded copy ("Control") of every
  fragment, and that copy is what `--sync` sends to the HRI repo.
- `--sync` works in a dedicated clone of the paper repo (set in
  `SYNC_TARGETS`), not your working copy. It refuses to run if that clone has uncommitted changes, runs
  `git pull --ff-only` before copying (and stops if the clone has diverged,
  which you then fix by hand), and commits only `results-charts/`. If the
  charts are unchanged it pushes nothing. A refused sync (missing clone,
  uncommitted changes, diverged) still writes the fragments, prints a
  `--sync: FAILED for …` line and exits with status 1.
- Every fragment starts with an `% AUTO-GENERATED … on <timestamp>` line, so
  a rerun touches all files. When copying by hand, leave out fragments whose
  only change is that line.
- Table 2 (`glmm_comparison.tex`) needs `tikz`, `siunitx` and the `ApxADHD`
  colour in the host document. Its in-cell CI bars carry screen-reader text
  (`actualtext`) only in a tagged build (`\DocumentMetadata` with tagging on);
  elsewhere the key is a no-op.

## Sensitivity checks

`sensitivity_checks/sensitivity_checks.py [items]` runs the read-only
robustness checks for the HRI paper (aggregate output only):

```bash
.venv/bin/python sensitivity_checks/sensitivity_checks.py          # items 1-6 and 8
.venv/bin/python sensitivity_checks/sensitivity_checks.py 9 10 12  # 9-12 only when named
```

Items 9, 10 and 12 first check that they reproduce the generated Table 2
(`output/results-charts-hri/glmm_comparison.tex`), so run
`generate_results.py` before them. Item 12 writes
`sensitivity_checks/out_effect_sizes.csv` (LMM estimates with 95% CIs for
Table 2 and for TLX frustration and mental demand, plus the TLX Wilcoxon and
adjusted p-values). All `out_*` files are gitignored.
