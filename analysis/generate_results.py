#!/usr/bin/env python3
"""
generate_results.py
===================
Generates the RESULTS-section chart fragments (pgfplots) for the thesis.

Contract with the thesis (decided 25.08): each chart is emitted as a bare
tikzpicture fragment in OUTPUT_DIR/results-charts/<name>.tex — no figure
environment, no caption, no label. The thesis wraps each fragment in its own
\\begin{figure} ... \\caption{} ... \\label{} block and \\input{}s the
fragment, so regenerations update every figure in place without touching
authored captions. A results_preview.tex gallery (all charts under their
filenames) is emitted alongside for browsing; it is not meant to be \\input.

Run:  .venv/bin/python generate_results.py [--sync]
--sync copies the paper-worded fragments into the HRI paper repo's
results-charts/ folder, commits, and pushes (the repo is PRIVATE and must
stay private). It uses a dedicated clone of that repo (SYNC_TARGETS): it
refuses to run if the clone has uncommitted changes, fast-forwards it
first (and stops if it has diverged), and commits only results-charts/.
A refused sync (missing clone, uncommitted changes, diverged) still writes
the fragments but makes the script exit with status 1.
The thesis repo is frozen and is never synced.

Shares loaders, grouping, scale maps and the participant whitelist with
generate_appendix.py — the two scripts can never disagree about the data.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from datetime import datetime

import pandas as pd
from scipy import stats as sps

from generate_appendix import (
    FILE_PATTERNS, GROUP_ADHD, GROUP_CONTROL, GROUPS_FILE,  # noqa: F401
    assign_groups, clean, esc, load_qualtrics, newest_file, strip_stem,
    to_rank,
    _ROBOT_METRICS, _fmt_p, _metric_series, _mwu_cells, _wilcoxon_cells,
    _read_rows as _log_rows,
    session_dirs, session_metrics,
    EPISODE_CENSOR_GAP_S, SESSION_MAX_MIN, episode_records,
    extract_episodes, gated_signals, signal_polls,
    quiet_signal_mean, quiet_within_pct, speech_exclusions,
)

# ============================================================================
# CONFIG
# ============================================================================

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "output", "results-charts")
OUTPUT_DIR_PAPER = os.path.join(os.path.dirname(OUTPUT_DIR),
                                "results-charts-hri")
# --sync pushes the fragments into each of these repos (all PRIVATE — the
# charts render participant-derived data). Same \input contract everywhere.
# The HRI paper says "control condition" where the report says "no-robot".
# Renderers emit the REPORT's wording; main() additionally writes a
# paper-worded copy of every fragment to OUTPUT_DIR_PAPER, and that copy is
# what the HRI repo receives — the report's fragments stay byte-identical.
PAPER_WORDING = (("No-Robot", "Control"), ("No-robot", "Control"),
                 ("No-rob.", "Control"))
# The thesis repo (MSc-Project-Final-Report) is frozen as submitted
# (09.2026) and must never be synced again; don't add it back here.
SYNC_TARGETS = [
    os.path.expanduser("~/Projects/HRI-submission-Timo/results-charts"),
]

ADHD_COLOR = "ApxADHD"        # colors already defined in the thesis preamble
CTRL_COLOR = "ApxControl"

# The post-robot feature instruments, in questionnaire order (titles match
# the appendix section headings).
FEATURE_BLOCKS = [
    ("Body doubling", "POST_FEAT_PRESENCE_", 3),
    ("Inattention detection", "POST_FEAT_INATT_", 5),
    ("Task-aware support", "POST_FEAT_CONTEXT_", 4),
    ("Overall experience", "POST_FEAT_OVERALL_", 3),
]

# Verbal anchors only under 1/3/5 — all five collide at this axis width.
LIKERT_TICKS = [
    (1, "Strongly disagree"), (2, None), (3, "Neutral"),
    (4, None), (5, "Strongly agree"),
]

# One-line display labels for the results figure (full question text lives in
# the appendix). Keys are CSV columns; fallback is the full question.
SHORT_LABELS = {
    "POST_FEAT_PRESENCE_1": "Easier to start working",
    "POST_FEAT_PRESENCE_2": "Helped me stay on task",
    "POST_FEAT_PRESENCE_3": "Felt like working alongside someone",
    "POST_FEAT_INATT_1": "Disengagement accurately detected",
    "POST_FEAT_INATT_2": "Re-engagement prompts well-timed",
    "POST_FEAT_INATT_3": "Re-engagement prompts helped re-focus",
    "POST_FEAT_INATT_4": "Negative emotions accurately detected",
    "POST_FEAT_INATT_5": "Emotional responses appropriate",
    "POST_FEAT_CONTEXT_1": "Task guidance relevant",
    "POST_FEAT_CONTEXT_2": "Useful hints when stuck",
    "POST_FEAT_CONTEXT_3": "Similar to a teaching assistant",
    "POST_FEAT_CONTEXT_4": "Comfortable asking for help",
    "POST_FEAT_OVERALL_1": "Satisfied with experience",
    "POST_FEAT_OVERALL_2": "Would use again",
    "POST_FEAT_OVERALL_3": "Would recommend to others",
}


# ============================================================================
# Chart builders — each returns (filename_stem, tex_fragment)
# ============================================================================

def _feature_data(post, qtext, groups):
    """Shared data pass for the feature charts: rows, means, block spans."""
    all_keys, all_texts, data_rows, block_spans = [], [], [], []
    for title, prefix, n_items in FEATURE_BLOCKS:
        first_key = last_key = None
        for i in range(1, n_items + 1):
            col = f"{prefix}{i}"
            if col not in post.columns:
                print(f"  WARNING: column {col} missing — skipped.")
                continue
            means = {}
            for g in (GROUP_ADHD, GROUP_CONTROL):
                pids = [p for p, gg in groups.items() if gg == g]
                vals = to_rank(post[post["PID"].isin(pids)][col],
                               "LIKERT5").dropna()
                means[g] = vals.mean() if len(vals) else float("nan")
            key = f"r{len(all_keys)}"
            all_keys.append(key)
            all_texts.append(esc(SHORT_LABELS.get(
                col, strip_stem(qtext.get(col, col)))))
            data_rows.append((key, means[GROUP_ADHD], means[GROUP_CONTROL]))
            first_key = first_key or key
            last_key = key
        if first_key:
            block_spans.append((title, first_key, last_key))
    return all_keys, all_texts, data_rows, block_spans


def _render_feature_chart(data, *, axis_w, label_w, pitch, bar_pt,
                          label_font, title_font, tick_anchors, value_labels,
                          value_font="\\scriptsize", xmax=5.6,
                          span_ext="0.3cm", value_extra_pt=0.0,
                          adhd_only=False, legend=("No-ADHD", "ADHD")):
    """Render the grouped-bar feature chart at a given size. See
    chart_feature_means / chart_feature_means_col for the two variants."""
    all_keys, all_texts, data_rows, block_spans = data
    sym = ",".join(all_keys)
    yticklabels = ",".join("{" + t + "}" for t in all_texts)
    coords_a = " ".join(f"({a:.2f},{k})" for k, a, c in data_rows)
    coords_c = " ".join(f"({c:.2f},{k})" for k, a, c in data_rows)
    off = bar_pt / 2

    # nodes near coords ignores the bar shift on a reversed symbolic xbar
    # axis -> explicit value nodes at each bar's own offset (ADHD on top:
    # Control plots first / lower).
    value_nodes = ""
    if value_labels and adhd_only:
        # single-bar variant (restored 04.09): labels sit on the bar end,
        # no pair offset needed
        value_nodes = "\n    ".join(
            f"\\node[font={value_font}, inner sep=1pt, anchor=west,"
            f" xshift=2pt] "
            f"at (axis cs:{a:.2f},{k}) {{{a:.2f}}};"
            for k, a, c in data_rows)
    elif value_labels:
        # value_extra_pt pushes the labels slightly beyond the bar centres —
        # needed in the compact variant where half a bar width is less than
        # the label text's half-height.
        v_off = off + value_extra_pt
        value_nodes = "\n    ".join(
            f"\\node[font={value_font}, inner sep=1pt, anchor=west,"
            f" xshift=2pt, yshift={v_off:.2f}pt] "
            f"at (axis cs:{a:.2f},{k}) {{{a:.2f}}}; "
            f"\\node[font={value_font}, inner sep=1pt, anchor=west,"
            f" xshift=2pt, yshift=-{v_off:.2f}pt] "
            f"at (axis cs:{c:.2f},{k}) {{{c:.2f}}};"
            for k, a, c in data_rows)

    if tick_anchors:
        xticklabels = ",".join(
            f"{{{v}\\\\{{\\scriptsize ({lbl})}}}}" if lbl else f"{{{v}}}"
            for v, lbl in LIKERT_TICKS)
        xtick_line = f"xticklabels={{{xticklabels}}},\n    x tick label style={{font={label_font}, align=center}},"
    else:
        xtick_line = f"x tick label style={{font={label_font}}},"

    span_coords = "\n    ".join(
        f"\\coordinate (b{i}t) at (axis cs:0,{first});"
        f" \\coordinate (b{i}b) at (axis cs:0,{last});"
        for i, (_, first, last) in enumerate(block_spans))
    bracket_x = f"-\\dimexpr{label_w}+8pt\\relax"
    span_draws = "\n  ".join(
        f"\\draw ([xshift={bracket_x}, yshift={span_ext}]b{i}t)"
        f" -- ([xshift={bracket_x}, yshift=-{span_ext}]b{i}b)"
        f" node[midway, rotate=90, anchor=south, align=center,"
        f" font={title_font}]"
        f" {{{esc(title).replace(' ', chr(92) * 2)}}};"
        for i, (title, _, _) in enumerate(block_spans))

    if adhd_only:
        plots = (f"\\addplot[xbar, fill={ADHD_COLOR}, "
                 f"draw={ADHD_COLOR}!70!black] coordinates {{{coords_a}}};")
    else:
        plots = (
            f"\\addplot[xbar, fill={CTRL_COLOR}, "
            f"draw={CTRL_COLOR}!70!black] coordinates {{{coords_c}}};\n"
            f"    \\addplot[xbar, fill={ADHD_COLOR}, "
            f"draw={ADHD_COLOR}!70!black] coordinates {{{coords_a}}};\n"
            f"    \\legend{{{legend[0]}, {legend[1]}}}")
    # NO trim axis (see thesis variant note): the full bounding box must
    # include labels so \centering centers the ensemble.
    return f"""\\begin{{tikzpicture}}
  \\begin{{axis}}[
    xbar, bar width={bar_pt}pt, y={pitch},
    scale only axis, width={axis_w},
    symbolic y coords={{{sym}}}, ytick={{{sym}}}, y dir=reverse,
    yticklabels={{{yticklabels}}},
    yticklabel style={{font={label_font}, align=right, text width={label_w}}},
    xmin=0, xmax={xmax},
    xtick={{1,2,3,4,5}},
    {xtick_line}
    axis x line*=bottom, axis y line*=left,
    legend style={{font={label_font}, at={{(0.5,1.01)}}, anchor=south,
                   draw=none, fill=none}},
    legend columns=2,
    legend image code/.code={{\\draw[#1] (0cm,-0.06cm) rectangle (0.18cm,0.12cm);}},
    reverse legend,
  ]
    {plots}
    {value_nodes}
    {span_coords}
  \\end{{axis}}
  {span_draws}
\\end{{tikzpicture}}"""


def chart_feature_means(post, qtext, groups):
    """Thesis version: fills the text width, verbal tick anchors, per-bar
    value labels."""
    data = _feature_data(post, qtext, groups)
    n_a = sum(1 for g in groups.values() if g == GROUP_ADHD)
    n_c = len(groups) - n_a
    return "feature_means", _render_feature_chart(
        data, axis_w="0.48\\textwidth", label_w="0.42\\textwidth",
        legend=(f"No-ADHD ($n={n_c}$)", f"ADHD ($n={n_a}$)"),
        pitch="0.75cm", bar_pt=5.5, label_font="\\small",
        title_font="\\small\\bfseries", tick_anchors=True,
        value_labels=True, value_font="\\footnotesize", value_extra_pt=1.2)


def chart_feature_means_col(post, qtext, groups):
    """ACM column-width version (HRI): fits \\columnwidth in a two-column
    layout. Numeric ticks only (anchors in the caption); per-bar value
    labels in \\tiny, nudged slightly past the bar centres so the pair
    clears each other at the tight pitch."""
    data = _feature_data(post, qtext, groups)
    return "feature_means_col", _render_feature_chart(
        data, axis_w="0.40\\columnwidth", label_w="0.46\\columnwidth",
        pitch="0.48cm", bar_pt=4.0, label_font="\\scriptsize",
        title_font="\\scriptsize\\bfseries", tick_anchors=False,
        value_labels=True, value_font="\\tiny", value_extra_pt=1.6,
        xmax=5.6, span_ext="0.18cm")


# Compact row labels for the results-section table (the appendix keeps the
# long forms; the "(incl. interventions)" qualifier moves to the caption).
_SHORT_METRIC_LABELS = {
    "Robot turns (spoken)": "Robot turns",
    "User turns (spoken)": "User turns",
    "Engagement interventions": "Engagement interv.",
}


def _fmt_v(v, dec: int) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "--"
    return f"{v:.{dec}f}" if dec else f"{v:g}"


# --- siunitx S-column machinery (decided 02.09): every numeric column in
# the session-metrics table family is an S column, so values align on the
# decimal point and the number block centres under its header. Requires
# \usepackage{siunitx} in the target preamble. Non-numeric cells (p-value
# specials, '--') and text headers over S columns must be braced.

_NUM_RE = re.compile(r"-?(\d+\.?\d*|\.\d+)")


def _scell(v: str) -> str:
    """Cell content for an S column: bare numbers pass, all else braced."""
    v = v.strip()
    return v if _NUM_RE.fullmatch(v) else "{" + v + "}"


def _pcell(p: str) -> str:
    """p-value cell for an S column (input from _mwu/_wilcoxon cells)."""
    p = (p.replace("p = ", "").replace("p < ", "< ")
         .replace("$", "").strip())
    if p.startswith("<"):
        return "{$" + p.replace(" ", "") + "$}"
    return _scell(p)


def _welch_p(a: pd.Series, c: pd.Series) -> str:
    """Welch t-test p as an S-ready cell (Nicole 03.09: t sanity twins)."""
    a, c = a.dropna(), c.dropna()
    if len(a) < 2 or len(c) < 2:
        return "{--}"
    return _pcell(_fmt_p(sps.ttest_ind(a, c, equal_var=False).pvalue))


def _pairedt_p(a: pd.Series, b: pd.Series) -> str:
    """Paired t-test p as an S-ready cell (aligned on index)."""
    both = pd.concat([a, b], axis=1).dropna()
    if len(both) < 3:
        return "{--}"
    return _pcell(_fmt_p(
        sps.ttest_rel(both.iloc[:, 0], both.iloc[:, 1]).pvalue))


def _sspecs(matrix: list[list[str]]) -> list[str]:
    """Per-column S[table-format=...] specs from formatted cell strings
    (matrix is row-major, label column excluded)."""
    specs = []
    for col in zip(*matrix):
        ip, dp, sign = 1, 0, ""
        for v in col:
            v = v.strip()
            if not _NUM_RE.fullmatch(v):
                continue
            if v.startswith("-"):
                sign, v = "-", v[1:]
            i, _, d = v.partition(".")
            ip = max(ip, len(i))
            dp = max(dp, len(d))
        specs.append(f"S[table-format={sign}{ip}.{dp}]")
    return specs


def _sheads(heads: list[str]) -> str:
    """Header cells over S columns: brace each so it centres as text."""
    return " & ".join("{" + h + "}" for h in heads)


def _render_session_metrics_table(groups, *, quartiles, size, colsep,
                                  width="\\textwidth") -> str:
    """Robot-session metrics table for the results sections: one row per
    metric, each stat an 'ADHD | Control' pair, closed by the Mann-Whitney
    p value (U dropped for space, decided 30.08). Each pair is a
    right/left sub-column duo with the bar as fixed inter-column material,
    so the separators align vertically across all rows. The thesis variant
    carries the quartiles; the HRI variant drops Q1/Q3 to fit half a page.
    Interaction metrics only (decided 02.09): the intervention rows moved
    to the DiD summary, which owns the inattention-specific metrics."""
    sdirs = session_dirs()
    met = {k: session_metrics(d, k[1]) for k, d in sdirs.items()
           if k[0] in groups}
    rows = []
    n_a = n_c = 0
    for key, label, _, dec in _ROBOT_METRICS:
        if key.startswith("int_"):
            continue
        s_a = _metric_series(met, groups, "Robot", key, GROUP_ADHD)
        s_c = _metric_series(met, groups, "Robot", key, GROUP_CONTROL)
        n_a, n_c = max(n_a, s_a.dropna().size), max(n_c, s_c.dropna().size)
        # min/max are observed values (metric precision); the derived
        # stats get one decimal so count medians/quartiles keep their .5s.
        stats_ = [(s_a.min(), s_c.min(), dec)]
        if quartiles:
            stats_.append((s_a.quantile(.25), s_c.quantile(.25), 1))
        stats_.append((s_a.mean(), s_c.mean(), 1))
        stats_.append((s_a.median(), s_c.median(), 1))
        if quartiles:
            stats_.append((s_a.quantile(.75), s_c.quantile(.75), 1))
        stats_.append((s_a.max(), s_c.max(), dec))
        stats_.append((s_a.std(ddof=1), s_c.std(ddof=1), 1))
        _, p = _mwu_cells(s_a, s_c)
        rows.append([esc(_SHORT_METRIC_LABELS.get(label, label))]
                    + [_fmt_v(x, d) for a, c, d in stats_ for x in (a, c)]
                    + [_pcell(p)])
    stat_heads = (["Min", "$Q_1$", "Mean", "Median", "$Q_3$", "Max", "SD"]
                  if quartiles else ["Min", "Mean", "Median", "Max", "SD"])
    n_stats = len(stat_heads)
    specs = _sspecs([r[1:] for r in rows])
    # pairs keep the bar-anchored r/l alignment (a full decimal grid
    # across count and score rows would add ~100pt of reserved width);
    # the p column is an S column so its values align on the point.
    pair_spec = "r@{\\extracolsep{0pt}\\,\\textbar\\,}l@{\\extracolsep{\\fill}\\hspace{5pt}}" * n_stats
    heads = " & ".join(f"\\multicolumn{{2}}{{c}}{{{h}}}" for h in stat_heads)
    body = "\n".join(" & ".join(_scell(c) if i else c
                                for i, c in enumerate(r)) + " \\\\"
                     for r in rows)
    return f"""\\begingroup\\centering{size}
\\setlength{{\\tabcolsep}}{{{colsep}}}%
\\begin{{tabular*}}{{{width}}}{{@{{}}l@{{\\extracolsep{{\\fill}}}}{pair_spec}{specs[-1]}@{{}}}}
\\toprule
 & \\multicolumn{{{2 * n_stats}}}{{c}}{{ADHD ($n={n_a}$)\\,$|$\\,No-ADHD ($n={n_c}$)}} & \\\\
\\cmidrule(lr){{2-{2 * n_stats + 1}}}
 & {heads} & {{$p_U$}} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular*}}\\par\\endgroup"""


def table_session_metrics(post, qtext, groups):
    """Thesis version: full seven-stat spread including the quartiles."""
    return "session_metrics_robot", _render_session_metrics_table(
        groups, quartiles=False, size="\\small", colsep="2pt")


def table_session_metrics_col(post, qtext, groups):
    """HRI version: no Q1/Q3, \\scriptsize — sized for one acmart
    column (\\columnwidth; \\textwidth there spans BOTH columns)."""
    return "session_metrics_robot_col", _render_session_metrics_table(
        groups, quartiles=False, size="\\scriptsize", colsep="3pt",
        width="\\columnwidth")


def _interval_union(intervals: list[tuple[float, float]]) -> float:
    """Total length of the union of [start, end] intervals."""
    total, cur0, cur1 = 0.0, None, None
    for s0, s1 in sorted(intervals):
        if cur1 is None or s0 > cur1:
            if cur1 is not None:
                total += cur1 - cur0
            cur0, cur1 = s0, s1
        else:
            cur1 = max(cur1, s1)
    if cur1 is not None:
        total += cur1 - cur0
    return total


def _cross_condition_rows(groups, group=None) -> list[tuple[str, pd.DataFrame, int]]:
    """Session-metric rows shared by the cross-condition, fixed-condition
    and delta tables: intervention counts, session-mean signal values,
    per-participant median below-threshold episode durations, and
    %-of-observed-time within the engagement / emotion / both thresholds.
    Each row is (label, DataFrame[Robot, Control] indexed by pid, dec) for
    the given group (None = everyone); cells are NaN where a session or
    signal is unavailable — callers decide whether to pair-drop. The 80%
    signal-coverage gate applies: a gated (session, signal) blanks that
    signal's rows and the 'both'/'any' rows for that session.
    Episode-duration rows use observed (uncensored) episodes only."""
    sdirs = session_dirs()
    members = ({p for p, g in groups.items() if g == group}
               if group else set(groups))
    met = {k: session_metrics(d, k[1]) for k, d in sdirs.items()
           if k[0] in members}
    gated = gated_signals(sdirs)
    rows = []
    for key, label in (("int_eng", "Engagement interv."),
                       ("int_emo", "Emotion interv."),
                       ("int_tot", "All interv.")):
        df = pd.DataFrame({
            cond: _metric_series(met, groups, cond, key, group)
            for cond in ("Robot", "Control")})
        rows.append((label, df, 0))

    # Session-mean raw signal values over speech-excluded samples
    # (decided 05.09; no-op for no-robot sessions), gate-respecting.
    for sig, label in (("eng", "Mean engagement score"),
                       ("emo", "Mean neg.-emotion share")):
        vals = {}
        for (pid, cond), d in sdirs.items():
            if pid not in members or (pid, cond, sig) in gated:
                continue
            v = quiet_signal_mean(d, sig)
            if v is not None:
                vals[(pid, cond)] = v
        df = pd.Series(vals).unstack().reindex(
            columns=["Robot", "Control"])
        rows.append((label, df, 2))

    ep, spans = episode_records(groups, sdirs)
    ep = ep[ep.pid.isin(members)]

    # Episode durations: per-participant MEDIAN duration of observed
    # below-threshold episodes (start of detection to back-at-threshold).
    obs = ep.dropna(subset=["dur"])
    both_ok = {(pid, cond) for (pid, cond) in sdirs
               if pid in members and not any(
                   (pid, cond, s) in gated for s in ("eng", "emo"))}
    for sig, label in (("eng", "Diseng.\\ episode duration (s)"),
                       ("emo", "Neg.-emo.\\ episode duration (s)"),
                       ("any", "Any episode duration (s)")):
        if sig == "any":
            sub = obs[[(p, c) in both_ok
                       for p, c in zip(obs.pid, obs.cond)]]
        else:
            sub = obs[obs.sig == sig]
        med = sub.groupby(["pid", "cond"]).dur.median().unstack()
        med = med.reindex(columns=["Robot", "Control"])
        rows.append((label, med, 1))

    # %-within-threshold rows over the speech-excluded timeline (exact
    # subtraction; decided 05.09 — see quiet_within_pct). Gate applies
    # per (session, signal); 'both' needs both signals ungated.
    within = {}  # sig -> {(pid, cond): % within threshold}
    for (pid, cond), d in sdirs.items():
        if pid not in members:
            continue
        excl = speech_exclusions(d)
        for sig in ("eng", "emo"):
            if (pid, cond, sig) in gated:
                continue
            v = quiet_within_pct(d, (sig,), excl)
            if v is not None:
                within.setdefault(sig, {})[(pid, cond)] = v
        if (pid, cond) in both_ok:
            v = quiet_within_pct(d, ("eng", "emo"), excl)
            if v is not None:
                within.setdefault("both", {})[(pid, cond)] = v

    for sig, label in (("eng", "Time within eng.\\ threshold (\\%)"),
                       ("emo", "Time within emo.\\ threshold (\\%)"),
                       ("both", "Time within both thresholds (\\%)")):
        s = pd.Series(within.get(sig, {}))
        df = (s.unstack() if len(s) else pd.DataFrame()).reindex(
            columns=["Robot", "Control"])
        rows.append((label, df, 1))
    return rows


def _render_cross_table(groups, group, *, quartiles, size, colsep,
                        width="\\textwidth") -> str:
    """One group's robot-vs-control table: interventions (control =
    counterfactual upper bound), episode durations, and %-time within
    thresholds, each stat a 'Robot | Control' pair, closed by the paired
    Wilcoxon p. Same aligned-separator layout as the session-metrics
    table."""
    body_rows = []
    for label, df, dec in _cross_condition_rows(groups, group):
        df = df.dropna()  # paired design: both conditions required
        r, c = df["Robot"], df["Control"]
        dd = max(dec, 1)  # derived stats: >=1 decimal, more for scores
        stats_ = [(r.min(), c.min(), dec)]
        if quartiles:
            stats_.append((r.quantile(.25), c.quantile(.25), dd))
        stats_.append((r.mean(), c.mean(), dd))
        stats_.append((r.median(), c.median(), dd))
        if quartiles:
            stats_.append((r.quantile(.75), c.quantile(.75), dd))
        stats_.append((r.max(), c.max(), dec))
        stats_.append((r.std(ddof=1), c.std(ddof=1), dd))
        _, p, n = _wilcoxon_cells(r, c)
        body_rows.append(
            [label]
            + [_fmt_v(x, d).replace("100.0", "100")
               for a, b, d in stats_ for x in (a, b)]
            + [str(n), _pcell(p)])
    stat_heads = (["Min", "$Q_1$", "Mean", "Median", "$Q_3$", "Max", "SD"]
                  if quartiles else ["Min", "Mean", "Median", "Max", "SD"])
    n_stats = len(stat_heads)
    specs = _sspecs([r[1:] for r in body_rows])
    # quartile variant carries 7 pairs: a slimmer minimum inter-group gap
    # keeps the extra bar margins inside \textwidth at natural width.
    gap = "2pt" if quartiles else "5pt"
    pair_spec = (f"r@{{\\extracolsep{{0pt}}\\,$|$\\,}}"
                 f"l@{{\\extracolsep{{\\fill}}\\hspace{{{gap}}}}}") * n_stats
    heads = " & ".join(f"\\multicolumn{{2}}{{c}}{{{h}}}" for h in stat_heads)
    body = "\n".join(" & ".join(_scell(c) if i else c
                                for i, c in enumerate(r)) + " \\\\"
                     for r in body_rows)
    return f"""\\begingroup\\centering{size}
\\setlength{{\\tabcolsep}}{{{colsep}}}%
\\begin{{tabular*}}{{{width}}}{{@{{}}l@{{\\extracolsep{{\\fill}}}}{pair_spec}{specs[-2]}{specs[-1]}@{{}}}}
\\toprule
 & \\multicolumn{{{2 * n_stats}}}{{c}}{{Robot\\,$|$\\,No-Robot}} &
   \\multicolumn{{2}}{{c}}{{Within-subject}} \\\\
\\cmidrule(lr){{2-{2 * n_stats + 1}}} \\cmidrule(lr){{{2 * n_stats + 2}-{2 * n_stats + 3}}}
 & {heads} & {{$n$}} & {{$p_W$}} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular*}}\\par\\endgroup"""


def table_session_metrics_adhd(post, qtext, groups):
    """Thesis version: ADHD robot-vs-control, full stat spread."""
    return "session_metrics_adhd", _render_cross_table(
        groups, GROUP_ADHD, quartiles=False, size="\\footnotesize",
        colsep="3pt")


def table_session_metrics_adhd_col(post, qtext, groups):
    """HRI version: no Q1/Q3, \\scriptsize."""
    return "session_metrics_adhd_col", _render_cross_table(
        groups, GROUP_ADHD, quartiles=False, size="\\scriptsize",
        colsep="3pt")


def _render_group_stats_table(rows, groups, *, header, quartiles, size,
                              colsep, width="\\textwidth") -> str:
    """ADHD-vs-control table over per-participant values: each stat an
    'ADHD | Control' pair, closed by Mann-Whitney n (pair) and p. `rows`
    is a list of (label, Series indexed by pid, dec)."""
    body_rows = []
    for label, s, dec in rows:
        s = s.dropna()
        a = s[s.index.map(groups.get) == GROUP_ADHD]
        c = s[s.index.map(groups.get) == GROUP_CONTROL]
        dd = max(dec, 1)
        stats_ = [(a.min(), c.min(), dec)]
        if quartiles:
            stats_.append((a.quantile(.25), c.quantile(.25), dd))
        stats_.append((a.mean(), c.mean(), dd))
        stats_.append((a.median(), c.median(), dd))
        if quartiles:
            stats_.append((a.quantile(.75), c.quantile(.75), dd))
        stats_.append((a.max(), c.max(), dec))
        stats_.append((a.std(ddof=1), c.std(ddof=1), dd))
        _, p = _mwu_cells(a, c)
        body_rows.append(
            [label]
            + [_fmt_v(v, d).replace("100.0", "100")
               for x, y, d in stats_ for v in (x, y)]
            + [f"{len(a)}$|${len(c)}", _pcell(p)])
    stat_heads = (["Min", "$Q_1$", "Mean", "Median", "$Q_3$", "Max", "SD"]
                  if quartiles else ["Min", "Mean", "Median", "Max", "SD"])
    n_stats = len(stat_heads)
    specs = _sspecs([r[1:] for r in body_rows])
    pair_spec = "r@{\\extracolsep{0pt}\\,$|$\\,}l@{\\extracolsep{\\fill}\\hspace{5pt}}" * n_stats  # bar-anchored pairs; fill between groups
    heads = " & ".join(f"\\multicolumn{{2}}{{c}}{{{h}}}" for h in stat_heads)
    body = "\n".join(" & ".join(_scell(c2) if i else c2
                                for i, c2 in enumerate(r)) + " \\\\"
                     for r in body_rows)
    return f"""\\begingroup\\centering{size}
\\setlength{{\\tabcolsep}}{{{colsep}}}%
\\begin{{tabular*}}{{{width}}}{{@{{}}l@{{\\extracolsep{{\\fill}}}}{pair_spec}c{specs[-1]}@{{}}}}
\\toprule
 & \\multicolumn{{{2 * n_stats}}}{{c}}{{{header}}} &
   \\multicolumn{{2}}{{c}}{{Between groups}} \\\\
\\cmidrule(lr){{2-{2 * n_stats + 1}}} \\cmidrule(lr){{{2 * n_stats + 2}-{2 * n_stats + 3}}}
 & {heads} & $n$ & {{$p_U$}} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular*}}\\par\\endgroup"""


def _fixed_condition_rows(groups, cond):
    """One condition's per-participant values for every metric row."""
    return [(label, df[cond], dec)
            for label, df, dec in _cross_condition_rows(groups)]


def _delta_rows(groups):
    """Per-participant robot-minus-control deltas for every metric row.
    Duration deltas are rounded to whole seconds for width."""
    out = []
    for label, df, dec in _cross_condition_rows(groups):
        d = df["Robot"] - df["Control"]
        if label.endswith("(s)"):
            d, dec = d.round(0), 0
        out.append((label, d, dec))
    return out


def table_metrics_robot_by_group(post, qtext, groups):
    """Thesis: robot-session values, ADHD vs control, MWU."""
    return "session_metrics_robot_by_group", _render_group_stats_table(
        _fixed_condition_rows(groups, "Robot"), groups,
        header="ADHD\\,$|$\\,No-ADHD (Robot session)", quartiles=False,
        size="\\footnotesize", colsep="3pt")


def table_metrics_robot_by_group_col(post, qtext, groups):
    """HRI variant of the robot-session group table."""
    return "session_metrics_robot_by_group_col", _render_group_stats_table(
        _fixed_condition_rows(groups, "Robot"), groups,
        header="ADHD\\,$|$\\,No-ADHD (Robot session)", quartiles=False,
        size="\\scriptsize", colsep="3pt")


def table_metrics_control_by_group(post, qtext, groups):
    """Thesis: control-session values, ADHD vs control, MWU."""
    return "session_metrics_control_by_group", _render_group_stats_table(
        _fixed_condition_rows(groups, "Control"), groups,
        header="ADHD\\,$|$\\,No-ADHD (No-Robot session)", quartiles=False,
        size="\\footnotesize", colsep="3pt")


def table_metrics_control_by_group_col(post, qtext, groups):
    """HRI variant of the control-session group table."""
    return "session_metrics_control_by_group_col", _render_group_stats_table(
        _fixed_condition_rows(groups, "Control"), groups,
        header="ADHD\\,$|$\\,No-ADHD (No-Robot session)", quartiles=False,
        size="\\scriptsize", colsep="3pt")


def table_metrics_delta_by_group(post, qtext, groups):
    """Thesis: robot-minus-control deltas, ADHD vs control, MWU — the
    nonparametric group-by-condition interaction check."""
    return "session_metrics_delta_by_group", _render_group_stats_table(
        _delta_rows(groups), groups,
        header="ADHD\\,$|$\\,No-ADHD ($\\Delta$ Robot $-$ No-Robot)",
        quartiles=False, size="\\footnotesize", colsep="3pt")


def table_metrics_delta_by_group_col(post, qtext, groups):
    """HRI variant of the delta table."""
    return "session_metrics_delta_by_group_col", _render_group_stats_table(
        _delta_rows(groups), groups,
        header="ADHD\\,$|$\\,No-ADHD ($\\Delta$ Robot $-$ No-Robot)",
        quartiles=False, size="\\scriptsize", colsep="3pt")


def table_session_metrics_ctrl(post, qtext, groups):
    """Thesis version: control-group robot-vs-control counterpart."""
    return "session_metrics_ctrl", _render_cross_table(
        groups, GROUP_CONTROL, quartiles=False, size="\\footnotesize",
        colsep="3pt")


def table_session_metrics_ctrl_col(post, qtext, groups):
    """HRI version of the control-group table."""
    return "session_metrics_ctrl_col", _render_cross_table(
        groups, GROUP_CONTROL, quartiles=False, size="\\scriptsize",
        colsep="3pt")


# Full labels for the full-width DiD variant (the compact HRI-col
# variant keeps the abbreviated forms).
_DID_FULL_LABELS = {
    "Engagement interv.": "Engagement interventions",
    "Emotion interv.": "Emotion interventions",
    "All interv.": "All interventions",
    "Mean neg.-emotion share": "Mean negative-emotion share",
    "Diseng.\\ episode duration (s)": "Disengagement episode duration (s)",
    "Neg.-emo.\\ episode duration (s)": "Negative-emotion episode duration (s)",
    "Time within eng.\\ threshold (\\%)":
        "Time within engagement threshold (\\%)",
    "Time within emo.\\ threshold (\\%)":
        "Time within emotion threshold (\\%)",
}


def _render_did_table(groups, *, size, colsep, full_width=False,
                      stretch=None) -> str:
    """Consolidated factorial summary (layout decided 02.09, user's
    structure): per group a Robot / No-Robot mean pair plus that group's
    paired Wilcoxon p, then a Mann-Whitney block with the ADHD-vs-No-ADHD
    p at each condition and on the robot-minus-control deltas (the
    interaction). Nine numbers per row = the complete 2x2 report; all of
    them also appear in the per-comparison tables. Five separate rank
    tests, not one model — say so in the caption."""
    body_rows = []
    for label, df, dec in _cross_condition_rows(groups):
        dd = max(dec, 1)
        is_a = df.index.map(groups.get) == GROUP_ADHD
        delta = df["Robot"] - df["Control"]
        cells = []
        for sel in (is_a, ~is_a):
            sub = df.loc[sel]
            # means over the PAIRED subset (both conditions present), so
            # they agree with the within-subjects table and with the p_W
            # and n reported next to them (fixed 09.09)
            paired = sub.dropna()
            cells += [_scell(_fmt_v(paired[c].mean() if len(paired)
                                    else None, dd))
                      for c in ("Robot", "Control")]
            _, p_w, n_w = _wilcoxon_cells(sub["Robot"], sub["Control"])
            cells += [_scell(str(n_w)), _pcell(p_w)]
        for ser in (df["Robot"], df["Control"], delta):
            _, p_u = _mwu_cells(ser[is_a], ser[~is_a])
            cells += [_pcell(p_u)]
        # MWU ns equal the per-condition value counts (visible in the
        # by-group tables); only the paired-Wilcoxon ns are shown here.
        if full_width:
            label = _DID_FULL_LABELS.get(label, label)
        body_rows.append([label] + cells)
    specs = _sspecs([r[1:] for r in body_rows])
    body = "\n".join(" & ".join(r) + " \\\\" for r in body_rows)
    norob = "No-Robot" if full_width else "No-rob."
    between = "Between groups ($p_U$)"
    if full_width:
        # landscape (decided 04.09, reaffirmed 09.09 over a portrait
        # detour): the thesis wraps this in a sidewaystable (rotating
        # pkg), so the target width is \textheight
        env, env_arg = "tabular*", "{\\textheight}"
        colspec = ("@{}l@{\\extracolsep{\\fill}}" + "".join(specs) + "@{}")
    else:
        env, env_arg = "tabular", ""
        colspec = "l" + "".join(specs)
    stretch_cmd = (f"\\renewcommand{{\\arraystretch}}{{{stretch}}}%\n"
                   if stretch else "")
    return f"""\\begingroup\\centering{size}
\\setlength{{\\tabcolsep}}{{{colsep}}}%
{stretch_cmd}\\begin{{{env}}}{env_arg}{{{colspec}}}
\\toprule
 & \\multicolumn{{4}}{{c}}{{ADHD (within)}} &
   \\multicolumn{{4}}{{c}}{{No-ADHD (within)}} &
   \\multicolumn{{3}}{{c}}{{{between}}} \\\\
\\cmidrule(lr){{2-5}} \\cmidrule(lr){{6-9}} \\cmidrule(lr){{10-12}}
 & {_sheads(["Robot", norob, "$n$", "$p_W$", "Robot", norob,
             "$n$", "$p_W$", "Robot", norob, "$\\Delta$"])} \\\\
\\midrule
{body}
\\bottomrule
\\end{{{env}}}\\par\\endgroup"""


def table_metrics_did(post, qtext, groups):
    """Thesis version of the consolidated factorial (DiD) summary."""
    return "session_metrics_did", _render_did_table(
        groups, size="\\normalsize", colsep="2pt", full_width=True,
        stretch="1.35")


def table_metrics_did_col(post, qtext, groups):
    """HRI version of the consolidated factorial (DiD) summary."""
    return "session_metrics_did_col", _render_did_table(
        groups, size="\\scriptsize", colsep="3pt")


def _clip_len(intervals, lo: float, hi: float) -> float:
    """Total length of the union of intervals clipped to [lo, hi]."""
    clipped = [(max(s, lo), min(e, hi)) for s, e in intervals
               if min(e, hi) > max(s, lo)]
    return _interval_union(clipped)


def _half_split_rows(groups, members) -> list[tuple[str, dict, int]]:
    """Per-(pid, cond, half) values for the vigilance-decrement tables:
    intervention counts, mean raw signal values, and %-time within
    thresholds, split at the nominal session midpoint (22.5 min).
    Episodes are computed on the full session and their intervals clipped
    to each half, so episodes straddling the midpoint contribute to both.
    Episode-duration rows are omitted (too sparse when halved). The 80%
    coverage gate applies per whole (session, signal), as everywhere."""
    sdirs = session_dirs()
    gated = gated_signals(sdirs)
    mid, end = SESSION_MAX_MIN * 60 / 2, SESSION_MAX_MIN * 60
    halves = ((1, 0.0, mid), (2, mid, end))
    rows = {label: {} for label in (
        "Engagement interv.", "Emotion interv.", "All interv.",
        "Mean engagement score", "Mean neg.-emotion share",
        "Time within eng.\\ threshold (\\%)",
        "Time within emo.\\ threshold (\\%)",
        "Time within both thresholds (\\%)")}
    for (pid, cond), d in sdirs.items():
        if pid not in members:
            continue
        # intervention counts per half (same event kinds as session_metrics)
        for base, label in (("engagement", "Engagement interv."),
                            ("emotion", "Emotion interv.")):
            kind = (f"intervention_{base}_sent" if cond == "Robot"
                    else f"counterfactual_{base}")
            ts = [float(r["t_session_s"]) for r in _log_rows(d, "events.csv")
                  if r["event_type"] == kind and r["t_session_s"]]
            for h, lo, hi in halves:
                rows[label][(pid, cond, h)] = sum(1 for t in ts if lo <= t < hi)
        for h, _, _ in halves:
            rows["All interv."][(pid, cond, h)] = (
                rows["Engagement interv."][(pid, cond, h)]
                + rows["Emotion interv."][(pid, cond, h)])
        # signal metrics per half over the speech-excluded timeline
        # (decided 05.09): quiet means restricted to the half window,
        # %-within via quiet_within_pct with the half as an extra clip.
        excl = speech_exclusions(d)
        for sig, csv, col, label in (
                ("eng", "engagement.csv", "score", "Mean engagement score"),
                ("emo", "emotion.csv", "negative_share",
                 "Mean neg.-emotion share")):
            if (pid, cond, sig) in gated:
                continue
            pts = [(float(r["t_session_s"]), float(r[col]))
                   for r in _log_rows(d, csv)
                   if r.get(col) and r.get("t_session_s")
                   and float(r["t_session_s"]) >= 0]
            pts = [(t, v) for t, v in pts
                   if not any(s0 <= t <= s1 for s0, s1 in excl)]
            for h, lo, hi in halves:
                xs = [v for t, v in pts if lo <= t < hi]
                if xs:
                    rows[label][(pid, cond, h)] = sum(xs) / len(xs)
        eng_ok = (pid, cond, "eng") not in gated
        emo_ok = (pid, cond, "emo") not in gated
        for sig, ok, label in (
                ("eng", eng_ok, "Time within eng.\\ threshold (\\%)"),
                ("emo", emo_ok, "Time within emo.\\ threshold (\\%)")):
            if not ok:
                continue
            for h, lo, hi in halves:
                v = quiet_within_pct(d, (sig,), excl, lo=lo, hi=hi)
                if v is not None:
                    rows[label][(pid, cond, h)] = v
        if eng_ok and emo_ok:
            for h, lo, hi in halves:
                v = quiet_within_pct(d, ("eng", "emo"), excl, lo=lo, hi=hi)
                if v is not None:
                    rows["Time within both thresholds (\\%)"][(pid, cond, h)] = v
    decs = {"Mean engagement score": 2, "Mean neg.-emotion share": 2,
            "Engagement interv.": 0, "Emotion interv.": 0, "All interv.": 0}
    return [(label, vals, decs.get(label, 1))
            for label, vals in rows.items()]


def _render_halves_table(groups, member_group, *, size, colsep,
                         width="\\textwidth") -> str:
    """First-half vs second-half table for one participant set: per half
    a Robot / No-Robot mean pair with that half's paired Wilcoxon p, then
    a Wilcoxon block testing 1st vs 2nd within each condition and on the
    per-participant half-deltas (the half-by-condition interaction). All
    seven tests are within-subject -> Wilcoxon signed-rank throughout
    (Mann-Whitney would wrongly treat the halves as independent)."""
    members = (set(groups) if member_group is None
               else {p for p, g in groups.items() if g == member_group})
    body_rows = []
    for label, vals, dec in _half_split_rows(groups, members):
        dd = max(dec, 1)
        ser = {(c, h): pd.Series({pid: v for (pid, cc, hh), v in vals.items()
                                  if cc == c and hh == h})
               for c in ("Robot", "Control") for h in (1, 2)}
        cells = []
        for h in (1, 2):
            r, c = ser[("Robot", h)], ser[("Control", h)]
            cells += [_scell(_fmt_v(r.mean() if len(r) else None, dd)),
                      _scell(_fmt_v(c.mean() if len(c) else None, dd))]
            _, p, n = _wilcoxon_cells(r, c)
            cells += [_pcell(p)]
        for a, b in ((ser[("Robot", 1)], ser[("Robot", 2)]),
                     (ser[("Control", 1)], ser[("Control", 2)])):
            _, p, _ = _wilcoxon_cells(a, b)
            cells += [_pcell(p)]
        dr = ser[("Robot", 2)] - ser[("Robot", 1)]
        dc = ser[("Control", 2)] - ser[("Control", 1)]
        _, p, n = _wilcoxon_cells(dr, dc)
        cells += [_pcell(p), _scell(str(n))]
        body_rows.append([label] + cells)
    specs = _sspecs([r[1:] for r in body_rows])
    body = "\n".join(" & ".join(r) + " \\\\" for r in body_rows)
    return f"""\\begingroup\\centering{size}
\\setlength{{\\tabcolsep}}{{{colsep}}}%
\\begin{{tabular*}}{{{width}}}{{@{{}}l@{{\\extracolsep{{\\fill}}}}{"".join(specs)}@{{}}}}
\\toprule
 & \\multicolumn{{3}}{{c}}{{First half}} &
   \\multicolumn{{3}}{{c}}{{Second half}} &
   \\multicolumn{{4}}{{c}}{{1st vs 2nd (within-subject, $p_W$)}} \\\\
\\cmidrule(lr){{2-4}} \\cmidrule(lr){{5-7}} \\cmidrule(lr){{8-11}}
 & {_sheads(["Robot", "No-rob.", "$p_W$", "Robot",
             "No-rob.", "$p_W$", "Robot", "No-rob.",
             "$\\Delta$", "$n$"])} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular*}}\\par\\endgroup"""


def table_metrics_halves_adhd(post, qtext, groups):
    """Thesis appendix: session halves, ADHD participants."""
    return "session_metrics_halves_adhd", _render_halves_table(
        groups, GROUP_ADHD, size="\\scriptsize", colsep="0.7pt")


def table_metrics_halves_noadhd(post, qtext, groups):
    """Thesis appendix: session halves, No-ADHD participants."""
    return "session_metrics_halves_noadhd", _render_halves_table(
        groups, GROUP_CONTROL, size="\\scriptsize", colsep="0.7pt")


def table_metrics_halves_all(post, qtext, groups):
    """Thesis appendix: session halves, all participants."""
    return "session_metrics_halves_all", _render_halves_table(
        groups, None, size="\\scriptsize", colsep="0.7pt")


def table_metrics_halves_adhd_col(post, qtext, groups):
    """HRI-sized variant of the ADHD halves table."""
    return "session_metrics_halves_adhd_col", _render_halves_table(
        groups, GROUP_ADHD, size="\\scriptsize", colsep="0.7pt")


def table_metrics_halves_noadhd_col(post, qtext, groups):
    """HRI-sized variant of the No-ADHD halves table."""
    return "session_metrics_halves_noadhd_col", _render_halves_table(
        groups, GROUP_CONTROL, size="\\scriptsize", colsep="0.7pt")


def table_metrics_halves_all_col(post, qtext, groups):
    """HRI-sized variant of the all-participants halves table."""
    return "session_metrics_halves_all_col", _render_halves_table(
        groups, None, size="\\scriptsize", colsep="0.7pt")


def _pooled_rows(groups):
    """Per-participant mean across both conditions for every metric row
    (Nicole 03.09: ADHD-vs-control 'independent of condition'). A
    participant with one gated signal-session contributes the other
    session's value alone (mean skips NaN)."""
    return [(label, df.mean(axis=1), dec)
            for label, df, dec in _cross_condition_rows(groups)]


def table_metrics_all(post, qtext, groups):
    """Thesis: robot vs control paired over ALL participants (Nicole
    03.09: 'the robot might help anyone')."""
    return "session_metrics_all", _render_cross_table(
        groups, None, quartiles=True, size="\\scriptsize",
        colsep="1.5pt")


def table_metrics_all_col(post, qtext, groups):
    """HRI-sized variant of the all-participants cross table."""
    return "session_metrics_all_col", _render_cross_table(
        groups, None, quartiles=False, size="\\scriptsize", colsep="3pt")


def table_metrics_pooled_by_group(post, qtext, groups):
    """Thesis: ADHD vs control on per-participant means pooled across
    both conditions."""
    return "session_metrics_pooled_by_group", _render_group_stats_table(
        _pooled_rows(groups), groups,
        header="ADHD\\,$|$\\,No-ADHD (conditions pooled)", quartiles=False,
        size="\\footnotesize", colsep="3pt")


_GREYRULE = ("\\arrayrulecolor{black!25}\\cmidrule{{1-{n}}}"
             "\\arrayrulecolor{black}")


def _render_within_scopes_table(groups, *, size, colsep) -> str:
    """Consolidated within-subjects table (user layout 05.09 v2): each
    metric is a full-width bold header line, followed by All / ADHD /
    No-ADHD scope rows; Robot|No-Robot stat pairs without quartiles."""
    scopes = [("All", None), ("ADHD", GROUP_ADHD), ("No-ADHD", GROUP_CONTROL)]
    per_scope = {name: {l: (df, dec) for l, df, dec
                        in _cross_condition_rows(groups, g)}
                 for name, g in scopes}
    labels = [l for l, _, _ in _cross_condition_rows(groups)]
    blocks = []
    for label in labels:
        rows = []
        for name, _ in scopes:
            df, dec = per_scope[name][label]
            df = df.dropna()
            r, c = df["Robot"], df["Control"]
            dd = max(dec, 1)
            stats_ = [(r.min(), c.min(), dec), (r.mean(), c.mean(), dd),
                      (r.median(), c.median(), dd), (r.max(), c.max(), dec),
                      (r.std(ddof=1), c.std(ddof=1), dd)]
            _, p, n = _wilcoxon_cells(r, c)
            rows.append([name]
                        + [_scell(_fmt_v(x, d).replace("100.0", "100"))
                           for a, b, d in stats_ for x in (a, b)]
                        + [_scell(str(n)), _pcell(p)])
        blocks.append((_DID_FULL_LABELS.get(label, label), rows))
    specs = _sspecs([r[1:] for _, rows in blocks for r in rows])
    # pair halves are S columns (decimal-aligned) with a thin-space
    # margin around the bar; \extracolsep zeroed inside the bar boundary
    # and restored after so the fill only stretches between stat groups.
    pair_spec = "".join(
        f"{sl}@{{\\extracolsep{{0pt}}\\,$|$\\,}}{sr}"
        "@{\\extracolsep{\\fill}\\hspace{5pt}}"
        for sl, sr in zip(specs[0:10:2], specs[1:10:2]))
    ncols = 14
    lines = []
    for bi, (label, rows) in enumerate(blocks):
        if bi:
            lines.append("\\arrayrulecolor{black!25}"
                         f"\\cmidrule{{1-{ncols}}}"
                         "\\arrayrulecolor{black}")
        for i, r in enumerate(rows):
            lab = (f"\\multirow[t]{{{len(rows)}}}{{3.1cm}}"
                   f"{{\\raggedright {label}}}" if i == 0 else "")
            lines.append(f"{lab} & " + " & ".join(r) + " \\\\")
    body = "\n".join(lines)
    return f"""\\begingroup\\centering{size}
\\setlength{{\\tabcolsep}}{{{colsep}}}%
\\setlength{{\\aboverulesep}}{{0.15ex}}\\setlength{{\\belowrulesep}}{{0.3ex}}%
\\begin{{tabular*}}{{\\textheight}}{{@{{}}ll@{{\\extracolsep{{\\fill}}}}{pair_spec}{specs[-2]}{specs[-1]}@{{}}}}
\\toprule
 & & \\multicolumn{{10}}{{c}}{{Robot\\,$|$\\,No-Robot}} &
   \\multicolumn{{2}}{{c}}{{Within-subject}} \\\\
\\cmidrule(lr){{3-12}} \\cmidrule(lr){{13-14}}
Measure & Scope & \\multicolumn{{2}}{{c}}{{Min}} &
  \\multicolumn{{2}}{{c}}{{Mean}} & \\multicolumn{{2}}{{c}}{{Median}} &
  \\multicolumn{{2}}{{c}}{{Max}} & \\multicolumn{{2}}{{c}}{{SD}} &
  {{$n$}} & {{$p_W$}} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular*}}\\par\\endgroup"""


def table_metrics_within_combined(post, qtext, groups):
    """Consolidated within-subjects table (All/ADHD/No-ADHD sub-rows)."""
    return "session_metrics_within_combined", _render_within_scopes_table(
        groups, size="\\footnotesize", colsep="3pt")


def table_metrics_within_combined_col(post, qtext, groups):
    """HRI-sized variant of the consolidated within-subjects table."""
    return "session_metrics_within_combined_col", _render_within_scopes_table(
        groups, size="\\scriptsize", colsep="2pt")


def _render_between_scopes_table(groups, *, size, colsep) -> str:
    """Consolidated between-subjects table (v2): full-width metric
    header lines; Robot / No-Robot / Delta scope rows below each."""
    sources = [("Robot", {l: (sr, dec) for l, sr, dec
                          in _fixed_condition_rows(groups, "Robot")}),
               ("No-Robot", {l: (sr, dec) for l, sr, dec
                             in _fixed_condition_rows(groups, "Control")}),
               ("$\\Delta$", {l: (sr, dec) for l, sr, dec
                              in _delta_rows(groups)})]
    labels = [l for l, _, _ in _cross_condition_rows(groups)]
    blocks = []
    for label in labels:
        rows = []
        for name, rowmap in sources:
            sr, dec = rowmap[label]
            sr = sr.dropna()
            a = sr[sr.index.map(groups.get) == GROUP_ADHD]
            c = sr[sr.index.map(groups.get) == GROUP_CONTROL]
            dd = max(dec, 1)
            stats_ = [(a.min(), c.min(), dec), (a.mean(), c.mean(), dd),
                      (a.median(), c.median(), dd), (a.max(), c.max(), dec),
                      (a.std(ddof=1), c.std(ddof=1), dd)]
            _, p = _mwu_cells(a, c)
            rows.append([name]
                        + [_scell(_fmt_v(x, d).replace("100.0", "100"))
                           for x1, y1, d in stats_ for x in (x1, y1)]
                        + [_scell(f"{len(a)}$|${len(c)}"), _pcell(p)])
        blocks.append((_DID_FULL_LABELS.get(label, label), rows))
    specs = _sspecs([r[1:] for _, rows in blocks for r in rows])
    # decimal-aligned pair halves, thin-space bar margin (see within table)
    pair_spec = "".join(
        f"{sl}@{{\\extracolsep{{0pt}}\\,$|$\\,}}{sr}"
        "@{\\extracolsep{\\fill}\\hspace{5pt}}"
        for sl, sr in zip(specs[0:10:2], specs[1:10:2]))
    ncols = 14
    lines = []
    for bi, (label, rows) in enumerate(blocks):
        if bi:
            lines.append("\\arrayrulecolor{black!25}"
                         f"\\cmidrule{{1-{ncols}}}"
                         "\\arrayrulecolor{black}")
        for i, r in enumerate(rows):
            lab = (f"\\multirow[t]{{{len(rows)}}}{{3.1cm}}"
                   f"{{\\raggedright {label}}}" if i == 0 else "")
            lines.append(f"{lab} & " + " & ".join(r) + " \\\\")
    body = "\n".join(lines)
    return f"""\\begingroup\\centering{size}
\\setlength{{\\tabcolsep}}{{{colsep}}}%
\\setlength{{\\aboverulesep}}{{0.15ex}}\\setlength{{\\belowrulesep}}{{0.3ex}}%
\\begin{{tabular*}}{{\\textheight}}{{@{{}}ll@{{\\extracolsep{{\\fill}}}}{pair_spec}c{specs[-1]}@{{}}}}
\\toprule
 & & \\multicolumn{{10}}{{c}}{{ADHD\\,$|$\\,No-ADHD}} &
   \\multicolumn{{2}}{{c}}{{Between groups}} \\\\
\\cmidrule(lr){{3-12}} \\cmidrule(lr){{13-14}}
Measure & Scope & \\multicolumn{{2}}{{c}}{{Min}} &
  \\multicolumn{{2}}{{c}}{{Mean}} & \\multicolumn{{2}}{{c}}{{Median}} &
  \\multicolumn{{2}}{{c}}{{Max}} & \\multicolumn{{2}}{{c}}{{SD}} &
  $n$ & {{$p_U$}} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular*}}\\par\\endgroup"""


def table_metrics_between_combined(post, qtext, groups):
    """Consolidated between-subjects table (Robot/No-Robot/Delta rows)."""
    return "session_metrics_between_combined", _render_between_scopes_table(
        groups, size="\\footnotesize", colsep="3pt")


def table_metrics_between_combined_col(post, qtext, groups):
    """HRI-sized variant of the consolidated between-subjects table."""
    return ("session_metrics_between_combined_col",
            _render_between_scopes_table(
                groups, size="\\scriptsize", colsep="2pt"))


def _render_halves_scopes_table(groups, *, size, colsep) -> str:
    """Consolidated halves table (v2): full-width metric header lines;
    All / ADHD / No-ADHD scope rows with the halves column structure."""
    scopes = [("All", set(groups)),
              ("ADHD", {p for p, g in groups.items() if g == GROUP_ADHD}),
              ("No-ADHD", {p for p, g in groups.items()
                           if g == GROUP_CONTROL})]
    per_scope = {name: {l: (vals, dec) for l, vals, dec
                        in _half_split_rows(groups, members)}
                 for name, members in scopes}
    labels = [l for l, _, _ in _half_split_rows(groups, set(groups))]
    blocks = []
    for label in labels:
        rows = []
        for name, _ in scopes:
            vals, dec = per_scope[name][label]
            dd = max(dec, 1)
            ser = {(c2, h): pd.Series(
                {pid: v for (pid, cc, hh), v in vals.items()
                 if cc == c2 and hh == h})
                for c2 in ("Robot", "Control") for h in (1, 2)}
            cells = [name]
            for h in (1, 2):
                r, c2 = ser[("Robot", h)], ser[("Control", h)]
                cells += [_scell(_fmt_v(r.mean() if len(r) else None, dd)),
                          _scell(_fmt_v(c2.mean() if len(c2) else None, dd))]
                _, p, _ = _wilcoxon_cells(r, c2)
                cells += [_pcell(p)]
            for a, b in ((ser[("Robot", 1)], ser[("Robot", 2)]),
                         (ser[("Control", 1)], ser[("Control", 2)])):
                _, p, _ = _wilcoxon_cells(a, b)
                cells += [_pcell(p)]
            dr = ser[("Robot", 2)] - ser[("Robot", 1)]
            dc = ser[("Control", 2)] - ser[("Control", 1)]
            _, p, n = _wilcoxon_cells(dr, dc)
            cells += [_pcell(p), _scell(str(n))]
            rows.append(cells)
        blocks.append((_DID_FULL_LABELS.get(label, label), rows))
    specs = _sspecs([r[1:] for _, rows in blocks for r in rows])
    ncols = 12
    lines = []
    for bi, (label, rows) in enumerate(blocks):
        if bi:
            lines.append("\\arrayrulecolor{black!25}"
                         f"\\cmidrule{{1-{ncols}}}"
                         "\\arrayrulecolor{black}")
        for i, r in enumerate(rows):
            lab = (f"\\multirow[t]{{{len(rows)}}}{{3.1cm}}"
                   f"{{\\raggedright {label}}}" if i == 0 else "")
            lines.append(f"{lab} & " + " & ".join(r) + " \\\\")
    body = "\n".join(lines)
    return f"""\\begingroup\\centering{size}
\\setlength{{\\tabcolsep}}{{{colsep}}}%
\\setlength{{\\aboverulesep}}{{0.15ex}}\\setlength{{\\belowrulesep}}{{0.3ex}}%
\\begin{{tabular*}}{{\\textheight}}{{@{{}}ll@{{\\extracolsep{{\\fill}}}}{"".join(specs)}@{{}}}}
\\toprule
 & & \\multicolumn{{3}}{{c}}{{First half}} &
   \\multicolumn{{3}}{{c}}{{Second half}} &
   \\multicolumn{{4}}{{c}}{{1st vs 2nd (within-subject, $p_W$)}} \\\\
\\cmidrule(lr){{3-5}} \\cmidrule(lr){{6-8}} \\cmidrule(lr){{9-12}}
Measure & Scope & {_sheads(["Robot", "No-rob.", "$p_W$", "Robot",
             "No-rob.", "$p_W$", "Robot", "No-rob.",
             "$\\Delta$", "$n$"])} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular*}}\\par\\endgroup"""


def table_metrics_halves_combined(post, qtext, groups):
    """Consolidated halves table (All/ADHD/No-ADHD sub-rows)."""
    return "session_metrics_halves_combined", _render_halves_scopes_table(
        groups, size="\\footnotesize", colsep="2pt")


def table_metrics_halves_combined_col(post, qtext, groups):
    """HRI-sized variant of the consolidated halves table."""
    return ("session_metrics_halves_combined_col",
            _render_halves_scopes_table(
                groups, size="\\scriptsize", colsep="1.5pt"))


_glmm_rows_cache = None


def _glmm_rows_cached(groups):
    """glmm_rows result shared by the thesis and _col builders (the
    eleven mixed-model fits only need to run once per generation)."""
    global _glmm_rows_cache
    if _glmm_rows_cache is None:
        from glmm_comparison import glmm_rows
        _glmm_rows_cache = glmm_rows(groups)
    return _glmm_rows_cache


# In-cell 95% CI bar for the LMM table (18.12, HRI camera-ready): bar and
# dot in ADHD_COLOR, faint axis, black zero tick drawn on top. Arguments
# are lo / est / hi already divided by the row's scale, i.e. in [-1, 1].
# \providecommand so the fragment can be \input more than once.
#
# Accessibility (18.12): #5 is the CI as plain text ("−5.5 to 0.5", U+2212
# minus so screen readers say "minus"), passed as latex-lab's tikzpicture
# key actualtext, so a tagged PDF reads the bar as its bounds instead of
# skipping it as decoration. Without latex-lab's TikZ tagging (untagged
# builds) the key is unknown, so it is defined as a no-op there.
_CIBAR_MACRO = (
    "\\pgfkeysifdefined{/tikz/actualtext/.@cmd}{}"
    "{\\tikzset{actualtext/.code={}}}%\n"
    "\\providecommand\\glmmcibar[5]{\\begin{tikzpicture}"
    "[actualtext={#5},baseline=-0.55ex,x=#4]"
    "\\draw[black!20,line width=0.3pt] (-0.5,0)--(0.5,0);"
    f"\\draw[{ADHD_COLOR},line width=0.9pt] ({{0.5*#1}},0)--({{0.5*#3}},0);"
    "\\draw[black!85,line width=0.55pt] (0,-0.9ex)--(0,0.9ex);"
    f"\\fill[{ADHD_COLOR}] ({{0.5*#2}},0) circle (1.3pt);"
    "\\end{tikzpicture}}")


def _render_glmm_table(groups, *, size, colsep, barw="0.9cm",
                       width="\\textwidth") -> str:
    """LMM robustness table (Nicole 04.09; layout 18.09; estimates 18.12):
    per group the robot / no-robot cell means with that group's paired
    Wilcoxon p, then for the condition, group and interaction effects the
    Gaussian LMM (value ~ robot * adhd, random intercept per participant,
    effects coding) estimate, its 95% Wald CI as an in-cell bar, its p,
    and the nonparametric twin's p. CI bars share one scale per row (the
    three effects are in the measure's units) and are not comparable
    across rows. The Poisson GEE column was dropped 18.09 (unexplained in
    the paper, agrees with the LMM); glmm_rows still returns p_int_gee for
    glmm_comparison.py's own summary. Cell means are over all sessions
    entering the LMM (the n column), the per-group p_W is paired. Lazy
    import so the rest of the pipeline keeps running without
    statsmodels."""
    rows = _glmm_rows_cached(groups)
    effects = (("est_cond", "p_cond_lmm", "p_cond_w"),
               ("est_grp", "p_grp_lmm", "p_grp_u"),
               ("est_int", "p_int_lmm", "p_int_u"))

    def cell(v):
        if isinstance(v, str):
            return _scell(v)
        if v != v:
            return "{--}"
        return "{$<.001$}" if v < 0.001 else f"{v:.3f}"

    def est_txt(v, d):
        s = f"{v:+.{d}f}"
        if float(s) == 0:
            s = "+" + s.lstrip("+-")
        return s.replace("-", "$-$")

    def ci_alt(lo, hi, d):
        """Screen-reader text for a CI bar: bounds rounded like the
        estimate, Unicode minus, no '%' (the header says 95% CI)."""
        def b(v):
            s = f"{v:.{d}f}"
            if float(s) == 0:
                s = s.lstrip("-")
            return s.replace("-", "−")
        return f"{b(lo)} to {b(hi)}"

    def row(r):
        # 0-1 scores/shares (dec 2) get 3 decimals, as quoted in the text
        d = 3 if r["dec"] >= 2 else 1
        trip = [r[e] for e, _, _ in effects]
        scale = 1.08 * max((max(abs(lo), abs(hi)) for _, lo, hi in trip
                            if lo == lo and hi == hi), default=1.0) or 1.0
        cells = [r["label"], f"{{{r['n']}}}"]
        cells += [cell(r[k]) for k in ("m_ra", "m_ca", "p_w_adhd",
                                       "m_rn", "m_cn", "p_w_noadhd")]
        for (e, p_lmm, p_np), (est, lo, hi) in zip(effects, trip):
            if est != est:
                cells += ["{--}", "", cell(r[p_lmm]), cell(r[p_np])]
                continue
            cells += [est_txt(est, d),
                      f"\\glmmcibar{{{lo / scale:.4f}}}{{{est / scale:.4f}}}"
                      f"{{{hi / scale:.4f}}}{{{barw}}}{{{ci_alt(lo, hi, d)}}}",
                      cell(r[p_lmm]), cell(r[p_np])]
        return " & ".join(cells) + " \\\\"

    m = _sspecs([[r["m_ra"], r["m_ca"], r["m_rn"], r["m_cn"]] for r in rows])
    ps = "S[table-format=1.3]"
    colspec = f"{m[0]}{m[1]}{ps}{m[2]}{m[3]}{ps}" + f"cc{ps}{ps}" * 3
    body = "\n".join(row(r) for r in rows)
    eff_hdr = ("{\\begin{tabular}[b]{@{}c@{}}LMM\\\\est.\\end{tabular}} & "
               "{\\begin{tabular}[b]{@{}c@{}}95\\%\\\\CI\\end{tabular}} & "
               "{$p_{\\mathrm{LMM}}$}")
    # "Ctrl" (not No-Robot/Control) keeps the 20 columns at \footnotesize
    return f"""{_CIBAR_MACRO}
\\begingroup\\centering{size}
\\setlength{{\\tabcolsep}}{{{colsep}}}%
\\begin{{tabular*}}{{{width}}}{{@{{}}l@{{\\extracolsep{{\\fill}}}}c{colspec}@{{}}}}
\\toprule
 & & \\multicolumn{{3}}{{c}}{{ADHD}} &
   \\multicolumn{{3}}{{c}}{{No-ADHD}} &
   \\multicolumn{{4}}{{c}}{{Condition}} &
   \\multicolumn{{4}}{{c}}{{Group}} &
   \\multicolumn{{4}}{{c}}{{Interaction}} \\\\
\\cmidrule(lr){{3-5}} \\cmidrule(lr){{6-8}} \\cmidrule(lr){{9-12}}
\\cmidrule(lr){{13-16}} \\cmidrule(lr){{17-20}}
Measure & {{$n$}} & {{Robot}} & {{Ctrl}} & {{$p_W$}} &
  {{Robot}} & {{Ctrl}} & {{$p_W$}} &
  {eff_hdr} & {{$p_W$}} &
  {eff_hdr} & {{$p_U$}} &
  {eff_hdr} & {{$p_U(\\Delta)$}} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular*}}\\par\\endgroup"""


def table_glmm_comparison(post, qtext, groups):
    """Thesis version of the GLMM robustness table."""
    return "glmm_comparison", _render_glmm_table(
        groups, size="\\footnotesize", colsep="1.5pt")


def table_glmm_comparison_col(post, qtext, groups):
    """HRI-sized variant of the GLMM robustness table."""
    return "glmm_comparison_col", _render_glmm_table(
        groups, size="\\scriptsize", colsep="1.5pt")


def _render_halves_pooled(groups, *, size, colsep) -> str:
    """First vs second half pooled over conditions AND groups
    (Nicole/outline 04.09) — per participant and half, the mean of
    the robot and control values; paired 1st-vs-2nd across all 22."""
    body_rows = []
    for label, vals, dec in _half_split_rows(groups, set(groups)):
        dd = max(dec, 1)
        halves = {}
        for h in (1, 2):
            sub = pd.Series({(pid, cond): v
                             for (pid, cond, hh), v in vals.items()
                             if hh == h})
            halves[h] = sub.groupby(level=0).mean() if len(sub) else \
                pd.Series(dtype=float)
        h1, h2 = halves[1], halves[2]
        _, p, n = _wilcoxon_cells(h1, h2)
        body_rows.append([
            label,
            _scell(_fmt_v(h1.mean() if len(h1) else None, dd)),
            _scell(_fmt_v(h2.mean() if len(h2) else None, dd)),
            _scell(str(n)), _pcell(p)])
    specs = _sspecs([r[1:] for r in body_rows])
    body = "\n".join(" & ".join(r) + " \\\\" for r in body_rows)
    tex = f"""\\begingroup\\centering{size}
\\setlength{{\\tabcolsep}}{{{colsep}}}%
\\begin{{tabular}}{{l{"".join(specs)}}}
\\toprule
 & \\multicolumn{{2}}{{c}}{{Mean (all participants)}} &
   \\multicolumn{{2}}{{c}}{{1st vs 2nd (within)}} \\\\
\\cmidrule(lr){{2-3}} \\cmidrule(lr){{4-5}}
 & {{First half}} & {{Second half}} & {{$n$}} & {{$p_W$}} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}\\par\\endgroup"""
    return tex


def table_metrics_halves_pooled(post, qtext, groups):
    """Thesis version of the pooled halves table."""
    return "session_metrics_halves_pooled", _render_halves_pooled(
        groups, size="\\footnotesize", colsep="4pt")


def table_metrics_halves_pooled_col(post, qtext, groups):
    """HRI-sized variant of the pooled halves table."""
    return "session_metrics_halves_pooled_col", _render_halves_pooled(
        groups, size="\\scriptsize", colsep="3pt")


def _render_feature_stats(post, qtext, groups, *, size, colsep,
                          width=None, rot_font="\\tiny",
                          rot_breaks=None) -> str:
    """Companion stats table to the feature-means chart. Layout decided
    04.09: rotated block labels on the left (mirroring the chart's
    bracket labels), group ns under the column labels, light-grey rules
    between blocks. Needs multirow + graphicx + colortbl."""
    blocks, ns = [], (0, 0)
    pids_a = [p for p, g in groups.items() if g == GROUP_ADHD]
    for title, prefix, n_items in FEATURE_BLOCKS:
        items = []
        for i in range(1, n_items + 1):
            col = f"{prefix}{i}"
            if col not in post.columns:
                continue
            v = to_rank(post[col], "LIKERT5")
            a = v[post["PID"].isin(pids_a)]
            c = v[~post["PID"].isin(pids_a)]
            _, p_u = _mwu_cells(a, c)
            items.append((
                esc(SHORT_LABELS.get(col, strip_stem(qtext.get(col, col)))),
                f"{a.mean():.2f}", f"{c.mean():.2f}",
                _pcell(p_u)))
            ns = (a.dropna().size, c.dropna().size)
        blocks.append((title, items))
    lines = []
    for bi, (title, items) in enumerate(blocks):
        # rot_breaks: explicit line stacks for rotated labels that would
        # otherwise outgrow their block at the larger thesis font.
        stack = "\\\\".join((rot_breaks or {}).get(title, title.split()))
        for i, (lbl, ma, mc, pu) in enumerate(items):
            rot = ""
            if i == 0:
                rot = (f"\\multirow{{{len(items)}}}{{*}}"
                       f"{{\\rotatebox[origin=c]{{90}}{{{rot_font}"
                       f"\\bfseries\\shortstack{{{stack}}}}}}}")
            lines.append(f"{rot} & {lbl} & {ma} & {mc} & {pu} \\\\")
        if bi < len(blocks) - 1:
            lines.append("\\arrayrulecolor{black!25}\\cmidrule{2-5}"
                         "\\arrayrulecolor{black}")
    body = "\n".join(lines)
    na, nc = ns
    # width=None: natural-width tabular (HRI column); a width stretches
    # the table to it with the slack spread between the columns.
    env, wspec, fill = "tabular", "", ""
    if width:
        env, wspec = "tabular*", f"{{{width}}}"
        fill = "@{\\extracolsep{\\fill}}"
    return f"""\\begingroup\\centering{size}
\\renewcommand{{\\arraystretch}}{{1.2}}%
\\setlength{{\\tabcolsep}}{{{colsep}}}%
\\begin{{{env}}}{wspec}{{@{{}}cl{fill}S[table-format=1.2]S[table-format=1.2]S[table-format=1.3]@{{}}}}
\\toprule
 & & \\multicolumn{{2}}{{c}}{{Mean}} & \\\\
\\cmidrule(lr){{3-4}}
 & & {{ADHD}} & {{No-ADHD}} & {{$p_U$}} \\\\
 & & {{($n={na}$)}} & {{($n={nc}$)}} & \\\\
\\midrule
{body}
\\bottomrule
\\end{{{env}}}\\par\\endgroup"""


def table_feature_stats(post, qtext, groups):
    """Thesis companion table to the feature-means chart: full text
    width, \\small like the chart's labels."""
    return "feature_stats", _render_feature_stats(
        post, qtext, groups, size="\\small", colsep="6pt",
        width="\\textwidth", rot_font="\\small",
        rot_breaks={"Overall experience": ["Overall", "ex-", "perience"]})


def table_feature_stats_col(post, qtext, groups):
    """HRI-sized variant of the feature stats table."""
    return "feature_stats_col", _render_feature_stats(
        post, qtext, groups, size="\\scriptsize", colsep="3pt")


def table_metrics_pooled_by_group_col(post, qtext, groups):
    """HRI-sized variant of the pooled group table."""
    return "session_metrics_pooled_by_group_col", _render_group_stats_table(
        _pooled_rows(groups), groups,
        header="ADHD\\,$|$\\,No-ADHD (conditions pooled)", quartiles=False,
        size="\\scriptsize", colsep="3pt")


def _reengagement_gaps(groups) -> pd.DataFrame:
    """Post-recovery engaged gaps (Nicole 03.09, 'guilt effect'): for
    every episode with an observed recovery, the time until the same
    signal's next episode starts (or until the last poll = right-censored
    at session end). Cue attribution matches episode_records (same event
    kinds, same -5s tolerance); the coverage gate applies."""
    sdirs = session_dirs()
    gated = gated_signals(sdirs)
    recs = []
    for (pid, cond), d in sdirs.items():
        if pid not in groups:
            continue
        events = _log_rows(d, "events.csv")
        for sig in ("eng", "emo"):
            if (pid, cond, sig) in gated:
                continue
            polls = signal_polls(d, sig)
            eps = extract_episodes(polls)
            if not polls or not eps:
                continue
            base = "engagement" if sig == "eng" else "emotion"
            kind = (f"intervention_{base}" if cond == "Robot"
                    else f"counterfactual_{base}")
            cues = [float(r["t_session_s"]) for r in events
                    if r["event_type"] == kind and r["t_session_s"]]
            t_last = polls[-1][0]
            for i, e in enumerate(eps):
                if e["t1"] is None:
                    continue
                cued = any(e["t0"] - 5 <= t <= e["t1"] for t in cues)
                nxt = eps[i + 1]["t0"] if i + 1 < len(eps) else None
                recs.append({
                    "pid": pid, "cond": cond, "sig": sig, "cued": cued,
                    "gap": (nxt if nxt is not None else t_last) - e["t1"],
                    "censored": nxt is None,
                })
    return pd.DataFrame(recs)


_DIALOGUE_CHAIN_GAP_S = 10.0  # speech gap that still counts as one dialogue


def _post_cue_recovery(groups):
    """Simplified re-engagement analysis (user design 04.09).
    Robot sessions: for every intervention, wait until the ensuing
    dialogue ends (the cue utterance plus any speech, either actor,
    chained while gaps stay below _DIALOGUE_CHAIN_GAP_S), then measure
    the time until the signal is first back at threshold (0-ish if it
    recovered during the dialogue). Control sessions: plain observed
    episode durations (below-threshold start to back-at-threshold).
    NB the two clocks start at different points (post-dialogue vs
    episode start) — descriptive comparison only. Coverage gate applies;
    never-recovered cases are censored and only counted."""
    sdirs = session_dirs()
    gated = gated_signals(sdirs)
    rob, ctl, cens = [], [], 0
    for (pid, cond), d in sdirs.items():
        if pid not in groups:
            continue
        for sig in ("eng", "emo"):
            if (pid, cond, sig) in gated:
                continue
            polls = signal_polls(d, sig)
            if not polls:
                continue
            if cond == "Control":
                for e in extract_episodes(polls):
                    if e["t1"] is not None:
                        ctl.append({"pid": pid, "sig": sig,
                                    "dur": e["t1"] - e["t0"]})
                    else:
                        cens += 1
                continue
            base = "engagement" if sig == "eng" else "emotion"
            cues = [float(r["t_session_s"])
                    for r in _log_rows(d, "events.csv")
                    if r["event_type"] == f"intervention_{base}"
                    and r["t_session_s"]]
            speech = sorted(
                (float(r["t_start_s"]), float(r["t_end_s"]))
                for r in _log_rows(d, "speech.csv") if r["t_start_s"])
            for t0 in cues:
                segs = [sg for sg in speech if sg[0] >= t0]
                if not segs:
                    continue
                end = segs[0][1]
                for s0, s1 in segs[1:]:
                    if s0 - end <= _DIALOGUE_CHAIN_GAP_S:
                        end = max(end, s1)
                    else:
                        break
                rec = next((t for t, act in polls
                            if t >= end and not act), None)
                if rec is None:
                    cens += 1
                    continue
                rob.append({"pid": pid, "sig": sig,
                            "dur": max(rec - end, 0.0)})
    return pd.DataFrame(rob), pd.DataFrame(ctl), cens


def _render_reengagement(groups, *, size, colsep,
                         width="\\textwidth") -> str:
    """Post-intervention re-engagement (simplified design 04.09, layout
    05.09): robot = time from end of the post-intervention dialogue to
    back-at-threshold; control = observed episode duration. One value
    per participant (their median), full stat spread over the paired
    sample; raw event counts and the means-based sensitivity check live
    in the note (the pooled columns invited a severity-selection
    misreading: interventions only fire in sustained dips, while the
    No-Robot pool contains every mild self-resolving episode)."""
    rob, ctl, cens = _post_cue_recovery(groups)
    signame = {"eng": "Engagement", "emo": "Negative emotion"}
    scopes = [("All", None), ("ADHD", GROUP_ADHD), ("No-ADHD", GROUP_CONTROL)]
    blocks, counts, means_note = [], {}, {}
    for sig in ("eng", "emo"):
        r = rob[rob.sig == sig].set_index("pid").dur
        c = ctl[ctl.sig == sig].set_index("pid").dur
        counts[sig] = (len(r), len(c))
        med_all = pd.concat([r.groupby(level=0).median(),
                             c.groupby(level=0).median()],
                            axis=1, keys=["Robot", "Control"]).dropna()
        mean = pd.concat([r.groupby(level=0).mean(),
                          c.groupby(level=0).mean()],
                         axis=1, keys=["Robot", "Control"]).dropna()
        # means-based sensitivity (nonparametric per meeting 04.09:
        # Wilcoxon over per-participant means, no t-tests reported)
        _, p_means, _ = _wilcoxon_cells(mean["Robot"], mean["Control"])
        means_note[sig] = (mean["Robot"].mean(), mean["Control"].mean(),
                           _pcell(p_means))
        rows = []
        for name, g in scopes:
            med = (med_all if g is None else
                   med_all[med_all.index.map(groups.get) == g])
            mr, mc = med["Robot"], med["Control"]
            _, p, n = _wilcoxon_cells(mr, mc)
            stats_ = [(mr.min(), mc.min()), (mr.mean(), mc.mean()),
                      (mr.median(), mc.median()), (mr.max(), mc.max()),
                      (mr.std(ddof=1), mc.std(ddof=1))]
            rows.append(
                [name]
                + [_scell("--" if pd.isna(x) else f"{x:.0f}")
                   for a, b in stats_ for x in (a, b)]
                + [_scell(str(n)), _pcell(p)])
        blocks.append((signame[sig], rows))
    specs = _sspecs([r[1:] for _, rows in blocks for r in rows])
    pair_spec = ("r@{\\extracolsep{0pt}\\,$|$\\,}"
                 "l@{\\extracolsep{\\fill}\\hspace{5pt}}") * 5
    lines = []
    for bi, (label, rows) in enumerate(blocks):
        if bi:
            lines.append("\\arrayrulecolor{black!25}\\cmidrule{1-14}"
                         "\\arrayrulecolor{black}")
        for i, row in enumerate(rows):
            lab = (f"\\multirow[t]{{{len(rows)}}}{{*}}{{{label}}}"
                   if i == 0 else "")
            lines.append(f"{lab} & " + " & ".join(row) + " \\\\")
    body = "\n".join(lines)
    mn = {s: f"{v[0]:.0f} vs.\\ {v[1]:.0f}\\,s, $p_W$ = "
          + v[2].strip("{}") for s, v in means_note.items()}
    tex = f"""\\begingroup\\centering{size}
\\setlength{{\\tabcolsep}}{{{colsep}}}%
\\setlength{{\\aboverulesep}}{{0.15ex}}\\setlength{{\\belowrulesep}}{{0.3ex}}%
\\begin{{tabular*}}{{{width}}}{{@{{}}ll@{{\\extracolsep{{\\fill}}}}{pair_spec}{specs[-2]}{specs[-1]}@{{}}}}
\\toprule
 & & \\multicolumn{{10}}{{c}}{{Robot\\,$|$\\,No-Robot, time below
   threshold (s)}} &
   \\multicolumn{{2}}{{c}}{{Within-subject}} \\\\
\\cmidrule(lr){{3-12}} \\cmidrule(lr){{13-14}}
Signal & Scope & \\multicolumn{{2}}{{c}}{{Min}} &
  \\multicolumn{{2}}{{c}}{{Mean}} & \\multicolumn{{2}}{{c}}{{Median}} &
  \\multicolumn{{2}}{{c}}{{Max}} &
  \\multicolumn{{2}}{{c}}{{SD}} & {{$n$}} & {{$p_W$}} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular*}}\\par\\vspace{{0.4em}}
\\noindent{{\\small Robot sessions: clock starts when the dialogue
following an intervention ends (speech chained across gaps below
{_DIALOGUE_CHAIN_GAP_S:.0f}\\,s); No-Robot sessions: clock starts at
episode onset. The two clocks therefore start at different points —
descriptive comparison only. Each participant contributes their median
recovery time; the test is paired over those medians. Underlying
events: engagement {counts['eng'][0]}/{counts['eng'][1]}, emotion
{counts['emo'][0]}/{counts['emo'][1]} (Robot/No-Robot);
{cens} never-recovered cases censored. Durations are right-skewed —
per-participant means instead of medians (tail-inclusive):
engagement {mn['eng']}, emotion {mn['emo']}.}}\\par
\\endgroup"""
    return tex


def table_reengagement(post, qtext, groups):
    """Thesis version of the re-engagement table."""
    return "session_reengagement", _render_reengagement(
        groups, size="\\footnotesize", colsep="3pt")


def table_reengagement_col(post, qtext, groups):
    """HRI-sized variant of the re-engagement table."""
    return "session_reengagement_col", _render_reengagement(
        groups, size="\\scriptsize", colsep="2pt",
        width="\\columnwidth")


# Improvement suggestions of ADHD participants, O'Connell-style. This is
# AUTHOR-CODED content, frozen 03.09.2026 from the ADHD open-ended
# answers (n=12; counts are participants mentioning the suggestion at
# least once) — it does NOT recompute from data. If new ADHD
# participants are added, re-code by hand and update here.
# 17.12.2026: double-coded with a second coder (Cohen's kappa 0.75 over
# the 156 presence decisions); counts below are the consensus after
# discussion (rule-based check-ins 2 -> 1, track time 1 -> 2).
_SUGGESTIONS_N_ADHD = 12
_SUGGESTIONS = [
    # re-coded 05.09.2026: categories now mirror the system's feature
    # taxonomy (cf. the feature-ratings blocks)
    ("Inattention detection", [
        ("Improve accuracy, fewer interruptions", 5),
        ("Prefer strictly rule-based check-ins", 1),
        ("Add manual override for interventions", 1),
    ]),
    ("Task-aware support", [
        ("Ask fewer questions", 2),
        ("Display conversation transcript in webpage", 2),
        ("Track time spent on specific task", 2),
        ("Give less praise", 1),
        ("Provide more advice, summarise less", 1),
    ]),
    ("System interaction", [
        ("Improve latency", 1),
        ("Add screen to display diagrams", 1),
        ("Enable internet access", 1),
        ("Allow multimodal input, e.g., PDF", 1),
        ("No physical presence", 1),
    ]),
]


def _render_suggestions_table(*, cat_w, stmt_w, size,
                              width="\\textwidth",
                              break_cats=False, n_in_header=True) -> str:
    """Category | Suggestion | Participants (layout decided 04.09):
    the category prints on its first row only; categories are ordered by
    total mention count (desc), suggestions within a category by their
    own count (desc), ties keeping the coded order. break_cats stacks
    every category word on its own line (narrow HRI columns)."""
    cats = sorted(_SUGGESTIONS,
                  key=lambda c: -sum(n for _, n in c[1]))
    lines = []
    for category, items in cats:
        items = sorted(items, key=lambda it: -it[1])
        # break_cats: \multirow adds no height (a plain multi-line first
        # cell left an apparent blank line under row one), so "detection"
        # still sits level with the second suggestion.
        words = category.split()
        for i, (stmt, n) in enumerate(items):
            pct = round(100 * n / _SUGGESTIONS_N_ADHD)
            if break_cats:
                # One row-spanning cell, so a screen reader gets the whole
                # category name; \tagpdfsetup puts the span in the tagged PDF.
                # \lineskiplimit stops TeX adding 1pt between the two words, which
                # would push the second one below its row.
                cat_cell = (
                    f"\\tagpdfsetup{{table/multirow={len(items)}}}"
                    f"\\multirow[t]{{{len(items)}}}{{=}}"
                    "{\\lineskiplimit=-\\maxdimen"
                    f"\\textbf{{{'\\newline '.join(words)}}}}}"
                    if i == 0 else "")
            else:
                cat_cell = f"\\textbf{{{category}}}" if i == 0 else ""
            keep = "*" if i < len(items) - 1 else ""
            lines.append(f"{cat_cell} & {stmt} & {n} ({pct}\\%) "
                         f"\\\\{keep}")
        lines.append("\\arrayrulecolor{black!25}\\cmidrule{1-3}"
                     "\\arrayrulecolor{black}")
    body = "\n".join(lines[:-1])  # drop trailing rule
    # n in the header for the thesis; the narrow HRI column cannot fit it
    n_head = f" ($n={_SUGGESTIONS_N_ADHD}$)" if n_in_header else ""
    return f"""\\begingroup\\centering{size}
\\begin{{tabular*}}{{{width}}}{{@{{}}>{{\\raggedright\\arraybackslash}}p{{{cat_w}}}>{{\\raggedright\\arraybackslash}}p{{{stmt_w}}}@{{\\extracolsep{{\\fill}}}}r@{{}}}}
\\toprule
\\textbf{{Category}} & \\textbf{{Suggestion}} & \\textbf{{Participants{n_head}}} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular*}}\\par\\endgroup"""


def chart_interaction_excerpt(post, qtext, groups):
    """Main-report excerpt of the appendix interaction timelines: all
    ADHD-group participants (widened from four 06.09); the full chart
    incl. the No-ADHD group stays in the appendix. No gutter header —
    the caption identifies the group. Requires the apx colour
    definitions (ApxSilence/ApxUserSpeech/ApxRobotSpeech) from
    apx_preamble_snippet in the preamble."""
    from generate_appendix import _interaction_chart
    adhd = {int(p) for p, g in groups.items() if g == GROUP_ADHD}
    return "interaction_timeline_excerpt", _interaction_chart(
        groups, pids=adhd, group_headers=False)


def _score_excerpt(groups, cond: str, which: str) -> str:
    """ADHD-only, header-less version of one appendix score timeline
    (engagement or emotion; robot or no-robot session)."""
    from generate_appendix import _score_chart, _float_or_none, _neg_mass
    adhd = {int(p) for p, g in groups.items() if g == GROUP_ADHD}
    sent = cond == "Robot"
    if which == "engagement":
        spec = ("engagement.csv", lambda r: _float_or_none(r, "score"),
                lambda r: _float_or_none(r, "average"), 0.80,
                {"intervention_engagement_sent" if sent
                 else "counterfactual_engagement"}, "ApxTrigEng")
    else:
        spec = ("emotion.csv", _neg_mass,
                lambda r: _float_or_none(r, "negative_share"), 0.60,
                {"intervention_emotion_sent" if sent
                 else "counterfactual_emotion"}, "ApxTrigEmo")
    return _score_chart(groups, cond, *spec, pids=adhd, group_headers=False)


def _paired_excerpt(groups, which: str) -> str:
    """ADHD-only robot-vs-no-robot panels of one score signal."""
    from generate_appendix import _paired_score_chart, _float_or_none, _neg_mass
    adhd = {int(p) for p, g in groups.items() if g == GROUP_ADHD}
    if which == "engagement":
        return _paired_score_chart(
            groups, "engagement.csv", lambda r: _float_or_none(r, "score"),
            lambda r: _float_or_none(r, "average"), 0.80,
            {"Robot": {"intervention_engagement_sent"},
             "Control": {"counterfactual_engagement"}}, "ApxTrigEng", adhd)
    return _paired_score_chart(
        groups, "emotion.csv", _neg_mass,
        lambda r: _float_or_none(r, "negative_share"), 0.60,
        {"Robot": {"intervention_emotion_sent"},
         "Control": {"counterfactual_emotion"}}, "ApxTrigEmo", adhd)


def chart_engagement_paired_excerpt(post, qtext, groups):
    """Main report: engagement scores, ADHD only, robot | no-robot panels."""
    return "engagement_paired_excerpt", _paired_excerpt(groups, "engagement")


def chart_emotion_paired_excerpt(post, qtext, groups):
    """Main report: emotion scores, ADHD only, robot | no-robot panels."""
    return "emotion_paired_excerpt", _paired_excerpt(groups, "emotion")


def chart_engagement_robot_excerpt(post, qtext, groups):
    """Main-report excerpt: engagement scores, robot sessions, ADHD only."""
    return "engagement_robot_excerpt", _score_excerpt(groups, "Robot", "engagement")


def chart_emotion_robot_excerpt(post, qtext, groups):
    """Main-report excerpt: emotion scores, robot sessions, ADHD only."""
    return "emotion_robot_excerpt", _score_excerpt(groups, "Robot", "emotion")


def chart_engagement_control_excerpt(post, qtext, groups):
    """Main-report excerpt: engagement scores, no-robot sessions, ADHD only."""
    return "engagement_control_excerpt", _score_excerpt(groups, "Control", "engagement")


def chart_emotion_control_excerpt(post, qtext, groups):
    """Main-report excerpt: emotion scores, no-robot sessions, ADHD only."""
    return "emotion_control_excerpt", _score_excerpt(groups, "Control", "emotion")


def table_suggestions(post, qtext, groups):
    """Thesis version of the ADHD improvement-suggestions table."""
    return "improvement_suggestions", _render_suggestions_table(
        cat_w="0.26\\textwidth", stmt_w="0.52\\textwidth",
        size="\\small")


def table_suggestions_col(post, qtext, groups):
    """HRI column-width version."""
    return "improvement_suggestions_col", _render_suggestions_table(
        cat_w="0.16\\columnwidth", stmt_w="0.60\\columnwidth",
        size="\\footnotesize", width="\\columnwidth", break_cats=True,
        n_in_header=False)


def chart_feature_means_adhd(post, qtext, groups):
    """Thesis version, ADHD group only (restored 04.09): single blue
    bars, no legend, value labels on the bar ends."""
    data = _feature_data(post, qtext, groups)
    return "feature_means_adhd", _render_feature_chart(
        data, axis_w="0.48\\textwidth", label_w="0.42\\textwidth",
        pitch="0.58cm", bar_pt=6.5, label_font="\\small",
        title_font="\\small\\bfseries", tick_anchors=True,
        value_labels=True, value_font="\\small", adhd_only=True)


def chart_feature_means_adhd_col(post, qtext, groups):
    """ACM column-width version of the ADHD-only feature chart."""
    data = _feature_data(post, qtext, groups)
    return "feature_means_adhd_col", _render_feature_chart(
        data, axis_w="0.40\\columnwidth", label_w="0.46\\columnwidth",
        pitch="0.38cm", bar_pt=4.5, label_font="\\scriptsize",
        title_font="\\scriptsize\\bfseries", tick_anchors=False,
        value_labels=True, value_font="\\tiny", xmax=5.6,
        span_ext="0.18cm", adhd_only=True)


CHART_BUILDERS = [chart_feature_means, chart_feature_means_col,
                  chart_feature_means_adhd, chart_feature_means_adhd_col,
                  table_session_metrics, table_session_metrics_col,
                  table_session_metrics_adhd, table_session_metrics_adhd_col,
                  table_session_metrics_ctrl, table_session_metrics_ctrl_col,
                  table_metrics_robot_by_group,
                  table_metrics_robot_by_group_col,
                  table_metrics_control_by_group,
                  table_metrics_control_by_group_col,
                  table_metrics_delta_by_group,
                  table_metrics_delta_by_group_col,
                  table_metrics_did, table_metrics_did_col,
                  table_metrics_halves_adhd, table_metrics_halves_noadhd,
                  table_metrics_halves_all,
                  table_metrics_halves_adhd_col,
                  table_metrics_halves_noadhd_col,
                  table_metrics_halves_all_col,
                  table_metrics_all, table_metrics_all_col,
                  table_metrics_pooled_by_group,
                  table_metrics_pooled_by_group_col,
                  table_reengagement, table_reengagement_col,
                  table_metrics_halves_pooled,
                  table_metrics_halves_pooled_col,
                  table_metrics_within_combined,
                  table_metrics_within_combined_col,
                  table_metrics_between_combined,
                  table_metrics_between_combined_col,
                  table_metrics_halves_combined,
                  table_metrics_halves_combined_col,
                  table_glmm_comparison, table_glmm_comparison_col,
                  chart_interaction_excerpt,
                  chart_engagement_robot_excerpt, chart_emotion_robot_excerpt,
                  chart_engagement_control_excerpt,
                  chart_emotion_control_excerpt,
                  chart_engagement_paired_excerpt,
                  chart_emotion_paired_excerpt,
                  table_feature_stats, table_feature_stats_col,
                  table_suggestions, table_suggestions_col]


# ============================================================================
# Main + sync
# ============================================================================

def _paper_wording(tex: str) -> str:
    for report_word, paper_word in PAPER_WORDING:
        tex = tex.replace(report_word, paper_word)
    return tex


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR_PAPER, exist_ok=True)
    pre, _ = load_qualtrics(newest_file(FILE_PATTERNS["pre"]))
    pre = clean(pre, "PRE_PID", "pre")
    groups = assign_groups(pre)
    post, q_post = load_qualtrics(newest_file(FILE_PATTERNS["post"]))
    post = clean(post, "POST_PID", "post")

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    header = (f"% AUTO-GENERATED by generate_results.py on {stamp}\n"
              f"% Bare fragment — wrap in a figure/table environment in the "
              f"thesis;\n% do not edit by hand, rerun the script instead.\n")
    names = []
    for builder in CHART_BUILDERS:
        name, tex = builder(post, q_post, groups)
        path = os.path.join(OUTPUT_DIR, f"{name}.tex")
        with open(path, "w") as f:
            f.write(header + tex + "\n")
        with open(os.path.join(OUTPUT_DIR_PAPER, f"{name}.tex"), "w") as f:
            f.write(header + _paper_wording(tex) + "\n")
        names.append(name)
        print(f"  wrote results-charts/{name}.tex")

    preview = [header, "\\section*{Results chart preview}\n"]
    for name in names:
        preview.append(f"\\subsection*{{{name}}}\n"
                       f"\\input{{results-charts/{name}}}\n\\clearpage\n")
    for out_dir in (OUTPUT_DIR, OUTPUT_DIR_PAPER):
        with open(os.path.join(out_dir, "results_preview.tex"), "w") as f:
            f.write("\n".join(preview))
    print(f"  wrote results-charts/results_preview.tex ({len(names)} charts)")

    if "--sync" in sys.argv and not run_sync(SYNC_TARGETS, names):
        sys.exit(1)


# Routing (04.09): every fragment ships to both repos — the HRI repo kept
# falling behind the thesis repo, and an unused fragment there is harmless
# (nothing \inputs it). Fragments needing multirow/siunitx/colortbl/rotating
# only render once acmart's preamble loads those packages.


def run_sync(targets: list[str], names: list[str]) -> bool:
    """Sync every target (a refusal doesn't stop the others). Returns False,
    after one summary line on stderr, if any target was refused."""
    failed = [os.path.basename(os.path.dirname(t)) for t in targets
              if not sync_to_repo(t, names,
                                  OUTPUT_DIR_PAPER if "HRI-submission" in t
                                  else OUTPUT_DIR)]
    if failed:
        print(f"--sync: FAILED for {', '.join(failed)}; fragments were "
              "written, but nothing was pushed there.", file=sys.stderr)
    return not failed


def sync_to_repo(charts_dir: str, names: list[str],
                 src_dir: str = OUTPUT_DIR) -> bool:
    """Copy the chart fragments into one target repo's results-charts/ and
    push (every target repo must stay PRIVATE).

    The target is a dedicated sync clone, so it must be clean: the sync
    refuses to run if it has any uncommitted change, fast-forwards it to
    its upstream before copying (and stops if it has diverged), and commits
    only the charts folder. Returns True if it pushed or the charts were
    unchanged, False if it refused (missing clone, dirty, pull failed);
    commit/push errors raise."""
    repo = os.path.dirname(charts_dir)
    name = os.path.basename(repo)
    folder = os.path.basename(charts_dir)
    if not os.path.isdir(repo):
        print(f"--sync: {repo} not found — clone it first; skipping.",
              file=sys.stderr)
        return False
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo,
                           capture_output=True, text=True, check=True)
    if dirty.stdout.strip():
        print(f"--sync: {name}: the clone has uncommitted changes — commit, "
              f"stash or discard them in {repo} first; nothing synced.",
              file=sys.stderr)
        return False
    pull = subprocess.run(["git", "pull", "--ff-only"], cwd=repo,
                          capture_output=True, text=True)
    if pull.returncode != 0:
        print(f"--sync: {name}: `git pull --ff-only` failed — the clone has "
              f"diverged from its upstream (or the pull could not run); fix "
              f"{repo} by hand; nothing synced.\n{pull.stderr.strip()}",
              file=sys.stderr)
        return False
    os.makedirs(charts_dir, exist_ok=True)
    ship = names + ["results_preview"]
    for chart in ship:
        shutil.copy2(os.path.join(src_dir, f"{chart}.tex"),
                     os.path.join(charts_dir, f"{chart}.tex"))
    changed = subprocess.run(
        ["git", "status", "--porcelain", "--", folder],
        cwd=repo, capture_output=True, text=True).stdout.strip()
    if not changed:
        print(f"--sync: {name}: charts unchanged — nothing to push.")
        return True
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    subprocess.run(["git", "add", folder], cwd=repo, check=True)
    # The pathspec limits the commit to the charts folder, whatever else
    # happens to be staged in the clone.
    subprocess.run(
        ["git", "commit", "-m",
         f"chore(results): regenerate results charts ({stamp})\n\n"
         "Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>",
         "--", folder],
        cwd=repo, check=True)
    subprocess.run(["git", "push"], cwd=repo, check=True)
    print(f"--sync: pushed to {name} — in Overleaf: "
          "Menu -> GitHub -> Pull GitHub changes.")
    return True


if __name__ == "__main__":
    main()
