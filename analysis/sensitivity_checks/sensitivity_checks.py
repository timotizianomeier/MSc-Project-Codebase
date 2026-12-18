#!/usr/bin/env python3
"""
sensitivity_checks.py
=====================
Read-only robustness and sensitivity checks for the HRI 2027 paper, run on
the final 22 participants with the same loaders, INCLUDE_PIDS and
participant_groups.txt as the appendix generator. Prints aggregate numbers
only (pseudonymised IDs where a per-participant listing is unavoidable).
Items 9, 10 and 12 first verify that the baseline reproduces the published
glmm_comparison table and stop if it does not.

Run from analysis/:  .venv/bin/python sensitivity_checks/sensitivity_checks.py [items]
  items: 1-6, 8-12 (no item 7; default 1-6 and 8; 9-12 only when named)

Outputs (out_*) are gitignored; never commit them.
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from generate_appendix import (  # noqa: E402
    ASRS_PART_A, ASRS_THRESHOLD, FILE_PATTERNS, GROUP_ADHD, GROUP_CONTROL,
    INCLUDE_PIDS, TLX_DIMS, _asrs_code, asrs_metrics, assign_groups, clean,
    disp_pid, load_qualtrics, newest_file, session_dirs, session_metrics,
    to_rank, _read_rows,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_LOG_DIR = os.path.join(REPO_ROOT, "logs")
ITEMS = {"1", "2", "3", "4", "5", "6", "8", "9", "10", "11", "12"}  # no item 7
DEFAULT_ITEMS = {"1", "2", "3", "4", "5", "6", "8"}
SPEECH_BUFFER_S = 10.0


def bounds(d: str) -> tuple[datetime, datetime, bool]:
    """Session START/END banners; END falls back to the last log line
    (flagged) when the END banner is missing."""
    j = json.load(open(os.path.join(d, "session.json")))
    end = j["session_end"] or j["log_span"][1]
    return (datetime.fromisoformat(j["session_start"]),
            datetime.fromisoformat(end), j["session_end"] is None)


def complete_pids(sd, conds=("Robot", "Control")) -> list[str]:
    """INCLUDE_PIDS with a session folder for every cond (sorted); prints the rest."""
    ok = sorted((p for p in INCLUDE_PIDS if all((p, c) in sd for c in conds)), key=int)
    missing = sorted(set(INCLUDE_PIDS) - set(ok), key=int)
    if missing:
        print(f"    SKIPPED (missing {'/'.join(conds)} session folder): "
              f"{[label(p) for p in missing]}")
    return ok


def pid_span(pids) -> str:
    """'P1-P17 (IDs 11-27)' for a contiguous ID run, else a P-label list."""
    ids = sorted(int(p) for p in pids)
    if ids and ids == list(range(ids[0], ids[-1] + 1)):
        return (f"P{disp_pid(str(ids[0]))}-P{disp_pid(str(ids[-1]))} "
                f"(IDs {ids[0]}-{ids[-1]})")
    return ", ".join(f"P{disp_pid(str(i))}" for i in ids)


def label(pid: str) -> str:
    """Paper label plus study ID, e.g. 'P1 (ID 11)'."""
    return f"P{disp_pid(pid)} (ID {pid})"


def load_surveys():
    pre, q_pre = load_qualtrics(newest_file(FILE_PATTERNS["pre"]))
    pre = clean(pre, "PRE_PID", "pre")
    groups = assign_groups(pre)
    post, q_post = load_qualtrics(newest_file(FILE_PATTERNS["post"]))
    post = clean(post, "POST_PID", "post")
    ctrl, q_ctrl = load_qualtrics(newest_file(FILE_PATTERNS["control"]))
    ctrl = clean(ctrl, "POST_PID", "control")
    return pre, q_pre, post, q_post, ctrl, q_ctrl, groups


def scopes(groups):
    adhd = {p for p, g in groups.items() if g == GROUP_ADHD}
    ctrl = {p for p, g in groups.items() if g == GROUP_CONTROL}
    return [("Pooled", set(groups)), ("Screen+", adhd), ("Screen-", ctrl)]


# ---------------------------------------------------------------- item 1
def item1(post, q_post, ctrl, groups):
    print("\n[1] Frustration correlations (Spearman)")
    for col in ("POST_FEAT_INATT_1", "POST_FEAT_INATT_4"):
        print(f"    {col}: {q_post.get(col, '?')[:110]}")
    fr_r = pd.to_numeric(post.set_index("PID")["POST_TLX_FRUSTRATION_1"], errors="coerce")
    fr_c = pd.to_numeric(ctrl.set_index("PID")["POST_TLX_FRUSTRATION_1"], errors="coerce")
    sd = session_dirs()
    n_int = pd.Series({p: session_metrics(sd[(p, "Robot")], "Robot")["int_tot"]
                       for p in groups if (p, "Robot") in sd})
    p_idx = post.set_index("PID")
    xs = {
        "n interventions (eng+emo, robot)": n_int,
        "INATT_1 disengagement accurately detected": to_rank(p_idx["POST_FEAT_INATT_1"], "LIKERT5"),
        "INATT_4 negative emotions accurately detected": to_rank(p_idx["POST_FEAT_INATT_4"], "LIKERT5"),
    }
    ys = {"(a/b) frustration delta robot-control": fr_r - fr_c,
          "(c) robot-session frustration": fr_r}
    for yname, y in ys.items():
        print(f"  y = {yname}")
        for xname, x in xs.items():
            for sname, members in scopes(groups):
                df = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
                df = df[df.index.isin(members)]
                r = stats.spearmanr(df["x"], df["y"])
                print(f"    {xname:46s} [{sname:7s}] n={len(df):2d} "
                      f"rho={r.statistic:+.3f} p={r.pvalue:.3f}")


# ---------------------------------------------------------------- item 2
def item2(post, ctrl, groups):
    print("\n[2] TLX Wilcoxon signed-rank, robot vs control")
    for dim in TLX_DIMS:
        col = f"POST_TLX_{dim}_1"
        r = pd.to_numeric(post.set_index("PID")[col], errors="coerce")
        c = pd.to_numeric(ctrl.set_index("PID")[col], errors="coerce")
        both = pd.concat([r, c], axis=1, keys=["r", "c"]).dropna()
        for sname, members in scopes(groups):
            sub = both[both.index.isin(members)]
            try:
                w = stats.wilcoxon(sub["r"], sub["c"])
                ws = f"W={w.statistic:5.1f} p={w.pvalue:.3f}"
            except ValueError as e:
                ws = f"not computable ({e})"
            print(f"    {dim:12s} [{sname:7s}] n={len(sub):2d} robot "
                  f"M={sub['r'].mean():5.1f} Mdn={sub['r'].median():5.1f} | control "
                  f"M={sub['c'].mean():5.1f} Mdn={sub['c'].median():5.1f} | {ws}")
    print(f"    Bonferroni check: 0.035 x 6 = {0.035 * 6:.3f}")


# ---------------------------------------------------------------- item 3
def item3(q_pre):
    print("\n[3] Medication question in pre-survey CSV headers")
    pat = re.compile(r"medic|stimul|treat|prescri|methylph|amphet|drug", re.I)
    hits = [(k, v) for k, v in q_pre.items() if pat.search(k) or pat.search(v)]
    print(f"    {len(q_pre)} columns scanned; hits: {hits or 'none'}")
    print(f"    PRE_ADHD_SUPPORT text: {q_pre.get('PRE_ADHD_SUPPORT', 'absent')}")


# ---------------------------------------------------------------- item 4
def item4(pre, groups):
    print("\n[4] Grouping and diagnosis")
    pre = pre.set_index("PID")
    dx = pre["PRE_ADHD_DX"].astype(str).str.strip().map(
        {"1": "Yes", "2": "No", "3": "PNTS"}).fillna(pre["PRE_ADHD_DX"])
    n_pos = sum(1 for g in groups.values() if g == GROUP_ADHD)
    print(f"    groups file: N={len(groups)}, screen+ {n_pos}, screen- {len(groups) - n_pos}")
    print(f"    PRE_ADHD_DX value counts: {dx.value_counts().to_dict()}")
    diag = [p for p in groups if dx.get(p) == "Yes"]
    print(f"    diagnosed: {len(diag)}; in screen+: "
          f"{sum(groups[p] == GROUP_ADHD for p in diag)}; in screen-: "
          f"{[label(p) for p in diag if groups[p] != GROUP_ADHD]}")
    rows = []
    for p in groups:
        m = asrs_metrics(pre.loc[p])
        raw_a = sum(_asrs_code(pre.loc[p].get(f"PRE_ASRS_{item}"))
                    for item, _ in ASRS_PART_A.values())
        rule = "ADHD" if m["screener_positives"] > ASRS_THRESHOLD else "Control"
        rows.append({"pid": p, "group": groups[p], "dx": dx.get(p),
                     "pos": m["screener_positives"], "raw_a": raw_a, "rule": rule})
    df = pd.DataFrame(rows)
    mism = df[df["rule"] != df["group"]]
    print(f"    groups file vs recomputed ASRS rule mismatches: "
          f"{[label(p) for p in mism['pid']] or 'none'}")
    sub = {
        "screen-negative": df[df["group"] == GROUP_CONTROL],
        "undiagnosed screen+": df[(df["group"] == GROUP_ADHD) & (df["dx"] != "Yes")],
        "diagnosed screen+": df[(df["group"] == GROUP_ADHD) & (df["dx"] == "Yes")],
    }
    for name, s in sub.items():
        print(f"    {name:20s} n={len(s):2d} positives M={s['pos'].mean():.2f} "
              f"SD={s['pos'].std(ddof=1):.2f} | raw Part A (0-24) "
              f"M={s['raw_a'].mean():.2f} SD={s['raw_a'].std(ddof=1):.2f}")


# ---------------------------------------------------------------- item 5
def item5():
    print("\n[5] Session order and timing (session.json START/END banners)")
    sd = session_dirs()
    pids = complete_pids(sd)
    counts = {"Robot": 0, "Control": 0}
    firsts = []
    for p in pids:
        t = {}
        for cond in ("Robot", "Control"):
            a, b, no_end = bounds(sd[(p, cond)])
            t[cond] = (a, b)
            if no_end:
                print(f"    NOTE {label(p)} {cond}: no SESSION END banner, "
                      f"using last log line {b:%H:%M:%S}")
        first, second = sorted(t, key=lambda c: t[c][0])
        counts[first] += 1
        firsts.append(first)
        gap = (t[second][0] - t[first][1]).total_seconds() / 60
        same = t[first][0].date() == t[second][0].date()
        print(f"    {label(p):13s} first={first:7s} {t[first][0]:%Y-%m-%d %H:%M}"
              f"-{t[first][1]:%H:%M} | {second:7s} {t[second][0]:%Y-%m-%d %H:%M}"
              f"-{t[second][1]:%H:%M} | gap {gap:8.1f} min {'' if same else 'DIFFERENT DAY'}")
    alt = all(a != b for a, b in zip(firsts, firsts[1:]))
    print(f"    robot-first {counts['Robot']}, control-first {counts['Control']}; "
          f"strict alternation by ID: {alt}")


# ---------------------------------------------------------------- item 6
_TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) ")


def item6():
    print("\n[6] Missing/failed classifications during robot speech (+10s) vs outside")
    sd = session_dirs()
    kinds = ("eng_ok", "eng_fail", "eng_noframe", "emo_ok", "emo_noface", "emo_noframe")
    tally = {w: dict.fromkeys(kinds, 0) for w in ("speech", "outside")}
    buf = timedelta(seconds=SPEECH_BUFFER_S)
    for p in complete_pids(sd, ("Robot",)):
        d = sd[(p, "Robot")]
        log = os.path.join(RAW_LOG_DIR, os.path.basename(d)[:-4] + ".log")
        s0, s1, _ = bounds(d)
        iv = [(datetime.fromisoformat(r["timestamp_start"]),
               datetime.fromisoformat(r["timestamp_end"]))
              for r in _read_rows(d, "speech.csv") if r["actor"] == "robot"]
        for line in open(log, encoding="utf-8", errors="replace"):
            if ("poll" not in line and "Engagement service" not in line
                    and "Engagement scoring needs" not in line):
                continue
            m = _TS.match(line)
            if not m:
                continue
            ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f")
            if not (s0 <= ts <= s1):
                continue
            if "Engagement poll: score=" in line:
                k = "eng_ok"
            elif "Engagement service" in line or "Engagement scoring needs" in line:
                k = "eng_fail"
            elif "Engagement poll: no frame" in line:
                k = "eng_noframe"
            elif "Emotion poll: emotion=" in line:
                k = "emo_ok"
            elif "Emotion poll: no face" in line:
                k = "emo_noface"
            elif "Emotion poll: no frame" in line:
                k = "emo_noframe"
            else:
                continue
            in_sp = any(a <= ts <= b + buf for a, b in iv)
            tally["speech" if in_sp else "outside"][k] += 1
    for w, t in tally.items():
        eng_n = t["eng_ok"] + t["eng_fail"]
        emo_n = t["emo_ok"] + t["emo_noface"] + t["emo_noframe"]
        eng_pct = f"{100 * t['eng_fail'] / eng_n:.1f}%" if eng_n else "--"
        emo_pct = (f"{100 * (t['emo_noface'] + t['emo_noframe']) / emo_n:.1f}%"
                   if emo_n else "--")
        print(f"    {w:8s} engagement scoring attempts {eng_n:5d}, failed {t['eng_fail']:4d} "
              f"({eng_pct}); no-frame ticks {t['eng_noframe']}")
        print(f"    {w:8s} emotion polls {emo_n:5d}, no face {t['emo_noface']:4d}, "
              f"no frame {t['emo_noframe']:4d} -> missing "
              f"{emo_pct}")


# ---------------------------------------------------------------- item 8
def item8():
    from statsmodels.stats.power import TTestIndPower, TTestPower
    dz = TTestPower().solve_power(nobs=12, alpha=0.05, power=0.8, alternative="two-sided")
    d = TTestIndPower().solve_power(nobs1=12, ratio=10 / 12, alpha=0.05, power=0.8,
                                    alternative="two-sided")
    print(f"\n[8] Sensitivity: paired n=12 dz={dz:.3f}; independent 12 vs 10 d={d:.3f}")


# ------------------------------------------------- items 9/10: shared bits
PUBLISHED_TABLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               "output", "results-charts-hri", "glmm_comparison.tex")
TABLE_COLS = ["n", "m_ra", "m_ca", "p_w_adhd", "m_rn", "m_cn", "p_w_noadhd",
              "p_cond_lmm", "p_cond_w", "p_grp_lmm", "p_grp_u", "p_int_lmm", "p_int_u"]
SPEECH_MEASURES = ["Mean engagement score", "Mean neg.-emotion share",
                   "Time within eng.\\ threshold (\\%)", "Time within emo.\\ threshold (\\%)",
                   "Time within both thresholds (\\%)"]
ALPHA = 0.05


def fp(p) -> str:
    return "--" if p != p else ("<.001" if p < 0.001 else f"{p:.3f}")


def _tex_cell(k, v) -> str:
    if k == "n":
        return "{" + v + "}"
    if k.startswith("p_"):
        return "{--}" if v != v else ("{$<.001$}" if v < 0.001 else f"{v:.3f}")
    return v if v != "--" else "{--}"


# Body rows of the published table since 18.12: label, n, six group cells,
# then per effect (condition, group, interaction) LMM estimate, CI bar,
# p_LMM, nonparametric p = 20 cells. EST_IDX are the estimate cells.
EST_IDX = {"p_cond_lmm": 8, "p_grp_lmm": 12, "p_int_lmm": 16}
_DROP_IDX = {8, 9, 12, 13, 16, 17}


def published_rows() -> dict:
    """{label: (cells in [label] + TABLE_COLS order, all 20 raw cells)}."""
    out = {}
    for ln in open(PUBLISHED_TABLE):
        if ln.count(" & ") != 19 or ln.lstrip().startswith(("&", "{", "\\")):
            continue
        cells = [c.strip() for c in ln.rstrip().removesuffix("\\\\").split(" & ")]
        out[cells[0]] = ([c for i, c in enumerate(cells) if i not in _DROP_IDX], cells)
    return out


def sanity_check(rows) -> bool:
    """Baseline glmm_rows must reproduce the published table cell by cell."""
    if not os.path.exists(PUBLISHED_TABLE):
        print(f"    published table not found: {PUBLISHED_TABLE}\n"
              f"    generate it first (.venv/bin/python generate_results.py).")
        return False
    pub_rows = published_rows()
    ok = True
    for r in rows:
        mine_cells = [r["label"]] + [_tex_cell(k, r[k]) for k in TABLE_COLS]
        mine = " & ".join(mine_cells)
        pub = " & ".join(pub_rows[r["label"]][0]) if r["label"] in pub_rows else None
        if mine != pub:
            ok = False
            print(f"    MISMATCH {r['label']}\n      published: {pub}\n      recomputed: {mine}")
    print(f"    baseline vs {os.path.relpath(PUBLISHED_TABLE)}: "
          f"{len(rows)} rows, {'all cells identical' if ok else 'MISMATCH'}")
    return ok


def lmm_p(long: pd.DataFrame, formula: str) -> dict:
    """glmm_comparison's LMM: mixedlm, random intercept per pid, REML."""
    import warnings
    import statsmodels.formula.api as smf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = smf.mixedlm(formula, long, groups=long["pid"]).fit(reml=True)
    out = {k: float(fit.pvalues[k]) for k in fit.pvalues.index if k != "Group Var"}
    out["_nc"] = not fit.converged
    out["_re_var"] = float(fit.cov_re.iloc[0, 0])
    return out


def to_long(df: pd.DataFrame, groups) -> pd.DataFrame:
    """Same long frame and effects coding as glmm_comparison.glmm_rows."""
    long = df.stack().rename("value").reset_index()
    long.columns = ["pid", "cond", "value"]
    long = long.dropna(subset=["value"]).reset_index(drop=True)
    long["robot"] = (long["cond"] == "Robot").astype(float) - 0.5
    long["adhd"] = (long["pid"].map(groups.get) == GROUP_ADHD).astype(float) - 0.5
    return long


def session_order() -> tuple[dict, dict]:
    """pid -> first condition, pid -> both sessions on the same day."""
    sd = session_dirs()
    first, same = {}, {}
    for p in complete_pids(sd):
        t = {c: bounds(sd[(p, c)])[0] for c in ("Robot", "Control")}
        first[p] = min(t, key=t.get)
        same[p] = t["Robot"].date() == t["Control"].date()
    return first, same


def flag(a, b) -> bool:
    return a == a and b == b and (a < ALPHA) != (b < ALPHA)


def baseline_rows(groups):
    from glmm_comparison import glmm_rows
    return glmm_rows(groups)


# ---------------------------------------------------------------- item 9
def item9(groups, post, ctrl):
    import generate_results as gr
    print("\n[9] Order effects (condition order from session.json START banners)")
    first, same = session_order()
    nrf = sum(v == "Robot" for v in first.values())
    same_ids = [p for p in same if same[p]]
    diff_ids = [p for p in same if not same[p]]
    print(f"    robot-first {nrf}, control-first {len(first) - nrf}; same-day "
          f"{len(same_ids)}: {pid_span(same_ids)}; different-day {len(diff_ids)}: "
          f"{pid_span(diff_ids) or 'none'}")

    measures = [(lab, df) for lab, df, _ in gr._cross_condition_rows(groups, None)]
    for dim, name in (("FRUSTRATION", "NASA-TLX frustration"), ("MENTAL", "NASA-TLX mental demand")):
        col = f"POST_TLX_{dim}_1"
        r = pd.to_numeric(post.set_index("PID")[col], errors="coerce")
        c = pd.to_numeric(ctrl.set_index("PID")[col], errors="coerce")
        df = pd.concat([r, c], axis=1, keys=["Robot", "Control"])
        measures.append((name, df[df.index.isin(groups)]))

    def fit_pair(long):
        long = long.copy()
        long["period"] = np.where(long["cond"] == long["pid"].map(first), -0.5, 0.5)
        b = lmm_p(long, "value ~ robot * adhd")
        a = lmm_p(long, "value ~ robot * adhd + period")
        return b, a

    terms = [("robot", "cond"), ("adhd", "group"), ("robot:adhd", "int")]
    flags, full_before = [], {}
    all_keep = {p for p in groups if p in first}
    same_keep = {p for p in all_keep if same[p]}
    for sub_name, keep in ((f"(a) all {len(all_keep)}", all_keep),
                           (f"(c) same-day {pid_span(same_keep)}", same_keep)):
        print(f"\n  {sub_name}: LMM p before -> after adding period; p(period)")
        print(f"    {'measure':34s} {'n':>6} | {'cond':>13} | {'group':>13} | "
              f"{'cond x group':>13} | period")
        for lab, df in measures:
            long = to_long(df[df.index.isin(keep)], groups)
            b, a = fit_pair(long)
            cells = []
            for k, short in terms:
                mark = "*" if flag(b[k], a[k]) else " "
                if mark == "*":
                    flags.append(f"{sub_name}: {lab} {short} {fp(b[k])}->{fp(a[k])}")
                cells.append(f"{fp(b[k]):>5}->{fp(a[k]):>5}{mark}")
            if a["period"] < ALPHA:
                flags.append(f"{sub_name}: {lab} period p={fp(a['period'])}")
            if sub_name.startswith("(a)"):
                full_before[lab] = b
            else:
                for k, short in terms:
                    if flag(full_before[lab][k], b[k]):
                        flags.append(f"{sub_name}: {lab} {short} differs from all-22 model "
                                     f"already without period: {fp(full_before[lab][k])} -> {fp(b[k])}")
            npaired = int(df[df.index.isin(keep)].dropna().shape[0])
            note = "".join(f" [{w}: non-converged]" for w, f in (("before", b), ("after", a))
                           if f["_nc"])
            note += "".join(f" [{w}: RE var~0]" for w, f in (("before", b), ("after", a))
                            if f["_re_var"] < 1e-6)
            print(f"    {lab[:34]:34s} {len(long):>2}/{long['pid'].nunique():<3} | "
                  + " | ".join(cells) + f" | {fp(a['period'])}  paired={npaired}{note}")

    print("\n  (b) Mann-Whitney U on robot-minus-control delta, robot-first vs control-first")
    print(f"    {'measure':34s} {'pooled n RF/CF':>15} {'p':>6} | {'screen+ n RF/CF':>16} {'p':>6}")
    for lab, df in measures:
        d = (df["Robot"] - df["Control"]).dropna()
        out = []
        for members in (set(groups), {p for p, g in groups.items() if g == GROUP_ADHD}):
            dd = d[d.index.isin(members)]
            rf = dd[dd.index.map(first.get) == "Robot"]
            cf = dd[dd.index.map(first.get) == "Control"]
            p = (float(stats.mannwhitneyu(rf, cf).pvalue)
                 if len(rf) >= 3 and len(cf) >= 3 else float("nan"))
            if p < ALPHA:
                flags.append(f"(b) {lab} {'pooled' if len(out) == 0 else 'screen+'} p={fp(p)}")
            out.append((f"{len(rf)}/{len(cf)}", p))
        print(f"    {lab[:34]:34s} {out[0][0]:>15} {fp(out[0][1]):>6} | "
              f"{out[1][0]:>16} {fp(out[1][1]):>6}")

    print("\n  [9] flags (* = conclusion at alpha=.05 changes; plus any p<.05 for period / (b)):")
    for f in flags or ["none"]:
        print(f"    {f}")


# ---------------------------------------------------------------- item 10
def item10(groups, base):
    import generate_appendix as ga
    import generate_results as gr
    print("\n[10] Speech-exclusion window sensitivity (5 affected measures)")
    orig_buf, orig_ga, orig_gr = ga.SPEECH_EXCLUSION_BUFFER_S, ga.speech_exclusions, gr.speech_exclusions

    # robot-session time excluded by the current rule
    sd = session_dirs()
    shares = []
    for p in complete_pids(sd, ("Robot",)):
        d = sd[(p, "Robot")]
        s0, s1, _ = bounds(d)
        L = (s1 - s0).total_seconds()
        shares.append(100 * sum(max(0.0, min(e, L) - max(s, 0.0))
                                for s, e in orig_ga(d)) / L)
    shares = np.array(shares)
    print(f"    current rule (speech + {orig_buf:.0f} s) excludes {shares.mean():.1f}% of robot-"
          f"session time on average (range {shares.min():.1f}-{shares.max():.1f}%, "
          f"median {np.median(shares):.1f}%, n={len(shares)})")
    ctrl_n = sum(len(orig_ga(sd[(p, 'Control')])) for p in INCLUDE_PIDS
                 if (p, "Control") in sd)
    print(f"    control sessions: {ctrl_n} exclusion intervals in total")

    variants = {}
    try:
        for key, buf, none in (("(i) none", orig_buf, True), ("(ii) 0 s", 0.0, False),
                               ("(iv) 20 s", 20.0, False)):
            ga.SPEECH_EXCLUSION_BUFFER_S = buf
            ga.speech_exclusions = gr.speech_exclusions = (lambda d: []) if none else orig_ga
            variants[key] = {r["label"]: r for r in baseline_rows(groups)}
    finally:
        ga.SPEECH_EXCLUSION_BUFFER_S, ga.speech_exclusions, gr.speech_exclusions = \
            orig_buf, orig_ga, orig_gr
    variants["(iii) 10 s"] = {r["label"]: r for r in base}
    order = ["(i) none", "(ii) 0 s", "(iii) 10 s", "(iv) 20 s"]

    flags = []
    pk = [("p_w_adhd", "pW scr+"), ("p_cond_lmm", "cond"), ("p_grp_lmm", "group"),
          ("p_int_lmm", "int")]
    for lab in SPEECH_MEASURES:
        print(f"\n  {lab}")
        print(f"    {'variant':11s} {'n':>6} | {'scr+ R':>6} {'scr+ C':>6} {'scr- R':>6} "
              f"{'scr- C':>6} | {'pW scr+':>7} {'LMM cond':>8} {'group':>6} {'int':>6}")
        ref = variants["(iii) 10 s"][lab]
        for v in order:
            r = variants[v][lab]
            marks = []
            for k, short in pk:
                f = flag(ref[k], r[k])
                marks.append(f"{fp(r[k])}{'*' if f else ' '}")
                if f:
                    flags.append(f"{lab} {v}: {short} {fp(ref[k])}->{fp(r[k])}")
            print(f"    {v:11s} {r['n']:>6} | {r['m_ra']:>6} {r['m_ca']:>6} {r['m_rn']:>6} "
                  f"{r['m_cn']:>6} | {marks[0]:>7} {marks[1]:>8} {marks[2]:>6} {marks[3]:>6}")
        ns = {variants[v][lab]["n"] for v in order}
        if len(ns) > 1:
            flags.append(f"{lab}: n changes across variants {sorted(ns)}")

    print("\n  [10] flags (* = conclusion at alpha=.05 changes vs current 10 s rule):")
    for f in flags or ["none"]:
        print(f"    {f}")


# ---------------------------------------------------------------- item 11
def item11(groups, post, ctrl):
    """Follow-up to [9]: TLX frustration by session position and order cell."""
    print("\n[11] TLX frustration by session position and condition order")
    first, _ = session_order()
    col = "POST_TLX_FRUSTRATION_1"
    r = pd.to_numeric(post.set_index("PID")[col], errors="coerce")
    c = pd.to_numeric(ctrl.set_index("PID")[col], errors="coerce")
    df = pd.concat([r, c], axis=1, keys=["Robot", "Control"])
    df = df[df.index.isin(groups)].dropna()
    df["order"] = df.index.map(lambda p: "robot-first" if first[p] == "Robot" else "control-first")
    df["first_s"] = np.where(df["order"] == "robot-first", df["Robot"], df["Control"])
    df["second_s"] = np.where(df["order"] == "robot-first", df["Control"], df["Robot"])
    df["delta"] = df["Robot"] - df["Control"]

    def ms(s):
        return f"M={s.mean():5.1f} Mdn={s.median():5.1f} (n={len(s)})"

    for sname, members in (("Pooled", set(groups)),
                           ("Screen+", {p for p, g in groups.items() if g == GROUP_ADHD})):
        sub = df[df.index.isin(members)]
        print(f"\n  {sname} (n={len(sub)})")
        print(f"    1a session position: first  {ms(sub['first_s'])}")
        print(f"                         second {ms(sub['second_s'])}")
        print("    1b condition x order cell:")
        for o in ("robot-first", "control-first"):
            so = sub[sub["order"] == o]
            print(f"       {o:13s} robot   {ms(so['Robot'])}")
            print(f"       {o:13s} control {ms(so['Control'])}")
        print("    2  robot-minus-control delta:")
        for o in ("robot-first", "control-first"):
            so = sub[sub["order"] == o]
            print(f"       {o:13s} {ms(so['delta'])}; delta>0: {(so['delta'] > 0).sum()}, "
                  f"=0: {(so['delta'] == 0).sum()}, <0: {(so['delta'] < 0).sum()}")


# ---------------------------------------------------------------- item 12
# Effect sizes as reported in the HRI camera-ready: LMM fixed-effect
# estimates with 95% Wald CIs, Fisher-z CIs for the pooled correlations,
# multiplicity-adjusted TLX p and a t-test sensitivity (MDE) analysis.
EFFECTS_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out_effect_sizes.csv")


def _lmm_rows(long: pd.DataFrame, formula: str):
    """Fixed effects of glmm_comparison's LMM (mixedlm, RI per pid, REML),
    effects-coded +-0.5, so estimates are differences in the measure's units.
    A failed fit returns NaN rows marked as failed (as glmm_rows tolerates)."""
    import warnings
    import statsmodels.formula.api as smf
    terms = [t.strip() for t in formula.split("~")[1].replace("*", "+").split("+")]
    if "*" in formula:
        terms.append("robot:adhd")
    n = f"{len(long)}/{long['pid'].nunique()}"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = smf.mixedlm(formula, long, groups=long["pid"]).fit(reml=True)
        ci = fit.conf_int()
    except Exception as e:  # noqa: BLE001
        return {k: dict(n=n, estimate=np.nan, ci_low=np.nan, ci_high=np.nan, p=np.nan,
                        method=f"LMM fit failed ({type(e).__name__})") for k in terms}
    method = "LMM (REML, random intercept per participant), 95% Wald CI"
    if not fit.converged:
        method += " [not converged]"
    return {k: dict(n=n, estimate=float(fit.fe_params[k]), ci_low=float(ci.loc[k, 0]),
                    ci_high=float(ci.loc[k, 1]), p=float(fit.pvalues[k]), method=method)
            for k in fit.fe_params.index if k != "Intercept"}


def _spearman_fisher(x, y):
    """Pooled Spearman rho with a 95% Fisher-z CI using the Bonett-Wright
    (2000) SE sqrt((1 + rho^2/2) / (n - 3)); rho clipped at +-0.9999."""
    df = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    n = len(df)
    res = stats.spearmanr(df["x"], df["y"])
    rho = float(res.statistic)
    z = np.arctanh(np.clip(rho, -0.9999, 0.9999))
    se = np.sqrt((1 + rho ** 2 / 2) / (n - 3))
    return dict(n=str(n), estimate=rho, ci_low=float(np.tanh(z - 1.96 * se)),
                ci_high=float(np.tanh(z + 1.96 * se)), p=float(res.pvalue),
                method="Spearman rho, 95% Fisher-z CI (Bonett-Wright SE)")


def item12(groups, pre, post, ctrl):
    import generate_appendix as ga
    import generate_results as gr
    from statsmodels.stats.multitest import multipletests
    from statsmodels.stats.power import TTestIndPower, TTestPower

    print("\n[12] Effect sizes (LMM estimates, Fisher-z correlations, MDE)")
    rows = []

    def add(measure, effect, r):
        rows.append(dict(measure=measure, effect=effect, **r))

    # 1. Table 2: LMM condition / group / interaction, all 11 measures.
    # Guard: LMM p must equal the published table (output/results-charts-hri).
    if not os.path.exists(PUBLISHED_TABLE):
        print(f"    published table not found: {PUBLISHED_TABLE}\n"
              f"    generate it first (.venv/bin/python generate_results.py); item 12 skipped.")
        return
    pub_rows = published_rows()
    pub = {lab: cells for lab, (cells, _) in pub_rows.items()}
    raw = {lab: cells for lab, (_, cells) in pub_rows.items()}
    col = {k: i + 1 for i, k in enumerate(TABLE_COLS)}

    def est_matches(cell, est) -> bool:
        """Printed estimate (e.g. '$-$2.5', '+0.017') equals est rounded."""
        s = cell.replace("$-$", "-")
        try:
            d = len(s.split(".")[1]) if "." in s else 0
            return abs(float(s) - est) <= 0.5 * 10 ** -d + 1e-12
        except ValueError:
            return False
    terms = [("robot", "condition (robot - control)", "p_cond_lmm"),
             ("adhd", "group (screen+ - screen-)", "p_grp_lmm"),
             ("robot:adhd", "condition x group (difference of differences)", "p_int_lmm")]
    mism = []
    for lab, df, _ in gr._cross_condition_rows(groups, None):
        fx = _lmm_rows(to_long(df, groups), "value ~ robot * adhd")
        for k, eff, pk in terms:
            add(lab, eff, fx[k])
            want = _tex_cell("p_x", fx[k]["p"])
            got_pub = pub.get(lab, [""] * 14)[col[pk]]
            if want != got_pub:
                mism.append(f"{lab} {eff}: recomputed {want} vs table {got_pub}")
            got_est = raw.get(lab, [""] * 20)[EST_IDX[pk]]
            if not est_matches(got_est, fx[k]["estimate"]):
                mism.append(f"{lab} {eff}: recomputed estimate "
                            f"{fx[k]['estimate']:+.4g} vs table {got_est}")
    print(f"    Table 2 LMM p and estimates vs {os.path.relpath(PUBLISHED_TABLE)}: "
          f"{'33/33 identical' if not mism else 'MISMATCH'}")
    for m in mism:
        print(f"      {m}")
    if mism:
        print("    STOP: LMM p-values do not reproduce the published table.")
        return

    # 2. TLX frustration and mental demand LMM without / with session
    # (mental demand added 18.12 for the estimate quoted next to p_W in the
    # paper; same specification and drop rule as frustration)
    tlx = {}
    for dim in TLX_DIMS:
        c_ = f"POST_TLX_{dim}_1"
        r_ = pd.to_numeric(post.set_index("PID")[c_], errors="coerce")
        k_ = pd.to_numeric(ctrl.set_index("PID")[c_], errors="coerce")
        d_ = pd.concat([r_, k_], axis=1, keys=["Robot", "Control"])
        tlx[dim] = d_[d_.index.isin(groups)]
    first, _ = session_order()
    for dim, measure in (("FRUSTRATION", "TLX frustration"), ("MENTAL", "TLX mental")):
        long = to_long(tlx[dim], groups)
        no_order = sorted(set(long["pid"]) - set(first), key=int)
        print(f"    {measure} LMM: dropped (no session order): "
              f"{[label(p) for p in no_order] if no_order else 'none'}")
        long = long[long["pid"].isin(first)].reset_index(drop=True)
        long["period"] = np.where(long["cond"] == long["pid"].map(first), -0.5, 0.5)
        for formula, tag in (("value ~ robot * adhd", "without session"),
                             ("value ~ robot * adhd + period", "with session")):
            fx = _lmm_rows(long, formula)
            for k, eff in (("robot", "condition (robot - control)"),
                           ("adhd", "group (screen+ - screen-)"),
                           ("robot:adhd", "condition x group"),
                           ("period", "session (second - first)")):
                if k in fx:
                    add(measure, f"{eff}, {tag}", fx[k])

    # 3. TLX pooled Wilcoxon, Bonferroni / Holm across the 6 dimensions
    p6 = [float(stats.wilcoxon(tlx[d].dropna()["Robot"], tlx[d].dropna()["Control"]).pvalue)
          for d in TLX_DIMS]
    bonf = multipletests(p6, method="bonferroni")[1]
    holm = multipletests(p6, method="holm")[1]
    for d, p, b, h in zip(TLX_DIMS, p6, bonf, holm):
        n = str(len(tlx[d].dropna()))
        add(f"TLX {d.lower()}", "Wilcoxon robot vs control (pooled), unadjusted",
            dict(n=n, estimate=np.nan, ci_low=np.nan, ci_high=np.nan, p=p, method="Wilcoxon signed-rank"))
        add(f"TLX {d.lower()}", "Bonferroni-adjusted (6 dimensions)",
            dict(n=n, estimate=np.nan, ci_low=np.nan, ci_high=np.nan, p=float(b), method="Bonferroni"))
        add(f"TLX {d.lower()}", "Holm-adjusted (6 dimensions)",
            dict(n=n, estimate=np.nan, ci_low=np.nan, ci_high=np.nan, p=float(h), method="Holm"))

    # 4. pooled Spearman, frustration delta vs predictors
    y = tlx["FRUSTRATION"]["Robot"] - tlx["FRUSTRATION"]["Control"]
    sd = session_dirs()
    n_int = pd.Series({p: session_metrics(sd[(p, "Robot")], "Robot")["int_tot"]
                       for p in groups if (p, "Robot") in sd})
    inatt1 = ga.to_rank(post.set_index("PID")["POST_FEAT_INATT_1"], "LIKERT5")
    add("TLX frustration delta (robot - control)", "Spearman vs 'disengagement accurately detected'",
        _spearman_fisher(inatt1, y))
    add("TLX frustration delta (robot - control)", "Spearman vs total robot interventions",
        _spearman_fisher(n_int, y))

    # 5. minimal detectable effect, t-test power
    tp, ip = TTestPower(), TTestIndPower()
    kw = dict(alpha=.05, power=.8, alternative="two-sided")
    for name, n, val in (("paired n=12 (screen+ within)", "12", tp.solve_power(nobs=12, **kw)),
                         ("paired n=22 (pooled within)", "22", tp.solve_power(nobs=22, **kw)),
                         ("independent 12 vs 10 (between groups)", "12/10",
                          ip.solve_power(nobs1=12, ratio=10 / 12, **kw))):
        add("minimal detectable effect", name,
            dict(n=n, estimate=float(val), ci_low=np.nan, ci_high=np.nan, p=np.nan,
                 method="t-test power (statsmodels), alpha=.05 two-sided, power=.80; "
                        + ("Cohen's dz" if "paired" in name else "Cohen's d")))

    out = pd.DataFrame(rows)[["measure", "effect", "n", "estimate", "ci_low", "ci_high", "p", "method"]]
    out.to_csv(EFFECTS_CSV, index=False)
    print(f"    wrote {len(out)} rows -> {os.path.relpath(EFFECTS_CSV)}\n")
    for r in rows:
        est = "" if r["estimate"] != r["estimate"] else f"{r['estimate']:+.3g}"
        ci = "" if r["ci_low"] != r["ci_low"] else f" [{r['ci_low']:+.3g}, {r['ci_high']:+.3g}]"
        print(f"    {r['measure'][:40]:40s} {r['effect'][:58]:58s} n={r['n']:>6} {est}{ci}"
              + (f" p={fp(r['p'])}" if r["p"] == r["p"] else "") + f"  ({r['method']})")


def main():
    want = set(sys.argv[1:]) or DEFAULT_ITEMS
    unknown = want - ITEMS
    if unknown:
        sys.exit(f"unknown item(s) {sorted(unknown)}; valid: {sorted(ITEMS, key=int)}")
    if "11" in want:
        _, _, post, _, ctrl, _, groups = load_surveys()
        item11(groups, post, ctrl)
    if "12" in want:
        pre, _, post, _, ctrl, _, groups = load_surveys()
        item12(groups, pre, post, ctrl)
    if want & {"9", "10"}:
        _, _, post, _, ctrl, _, groups = load_surveys()
        print("\n[0] Sanity check: baseline glmm_rows vs published table")
        base = baseline_rows(groups)
        if not sanity_check(base):
            print("    STOP: baseline does not reproduce the published table; "
                  "items 9/10 skipped, other requested items still run.")
        else:
            if "9" in want:
                item9(groups, post, ctrl)
            if "10" in want:
                item10(groups, base)
    if want & {"5"}:
        item5()
    if want & {"6"}:
        item6()
    if want & {"8"}:
        item8()
    if want & {"1", "2", "3", "4"}:
        pre, q_pre, post, q_post, ctrl, _, groups = load_surveys()
        if "1" in want:
            item1(post, q_post, ctrl, groups)
        if "2" in want:
            item2(post, ctrl, groups)
        if "3" in want:
            item3(q_pre)
        if "4" in want:
            item4(pre, groups)


if __name__ == "__main__":
    main()
