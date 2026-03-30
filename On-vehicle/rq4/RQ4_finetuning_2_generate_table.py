import pandas as pd
import numpy as np
from pathlib import Path
import re
import warnings
from scipy.stats import mannwhitneyu, fisher_exact

INPUT_CSV = "On-vehicle/rq4/generated_data/RQ4_trajectories_export.csv"

OUTPUT_CSV = "On-vehicle/rq4/generated_data/rq4_relative_to_nominal_summary.csv"
OUTPUT_STATS_CSV = "On-vehicle/rq4/generated_data/rq4_stats_summary.csv"

OUTPUT_MERGED_CSV = "On-vehicle/rq4/generated_data/rq4_merged_summary.csv"
OUTPUT_MERGED_TEX = "On-vehicle/rq4/generated_data/rq4_merged_table.tex"

WEATHER_ORDER = ["Nominal", "Wetground", "Mud", "Sun", "Raindrops"]
SUT_ORDER = ["FT", "Non-FT"]

# used inside the LaTeX tikz mini-bars
BARWIDTH_NAME = r"\BARWIDTHfour"
BARHEIGHT_NAME = r"\BARHEIGHT"

# for failing runs: descriptive metrics use the prefix ending this many meters
# before the final trajectory point
FAIL_PREFIX_DISTANCE_M = 10.0

# only compute failing-run windows if the failed run reached at least this completion
MIN_COMPLETION_FOR_FAIL_METRICS = 6.0


def latex_escape(s):
    s = str(s)
    return (
        s.replace("\\", r"\textbackslash{}")
         .replace("_", r"\_")
         .replace("&", r"\&")
         .replace("%", r"\%")
         .replace("#", r"\#")
         .replace("{", r"\{")
         .replace("}", r"\}")
         .replace("$", r"\$")
    )


def fmt_num(x, d=2):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def fmt_p(x):
    if pd.isna(x):
        return "--"
    if x < 1e-4:
        return "<1e-4"
    return f"{x:.4f}"


def classify_weather(bag_name):
    b = str(bag_name).lower()
    if "nominal" in b:
        return "Nominal"
    if "wetground" in b or "wtground" in b:
        return "Wetground"
    if "mud" in b:
        return "Mud"
    if "sun" in b:
        return "Sun"
    if "raindrop" in b:
        return "Raindrops"
    if "fog" in b:
        return "Fog"
    return "Other"


def classify_sut_and_outcome(bag_name):
    """
    Examples:
      nominal                          -> (Reference, Reference, Success/None, None)
      FT_success_fog_1                 -> (FT, Success, Success/None, 1)
      NONFT_fail_type_4_wetground_1    -> (Non-FT, Fail, r, 1)
      NOFT_success_wtground_3          -> (Non-FT, Success, Success/None, 3)
      CONFIRMED_success_wetground_1    -> (FT, Success, Success/None, 1)
    """
    b = str(bag_name).lower()

    if b == "nominal":
        return "Reference", "Reference", "Success/None", None

    if b.startswith("nonft_") or b.startswith("noft_") or "nonft" in b or "noft" in b:
        sut = "Non-FT"
    elif b.startswith("ft_") or "ft_success" in b:
        sut = "FT"
    elif b.startswith("confirmed_"):
        sut = "FT"
    else:
        sut = "Unknown"

    if "_fail_" in b or "fail_type_" in b:
        outcome = "Fail"
    elif "_success_" in b:
        outcome = "Success"
    else:
        outcome = "Unknown"

    fail_type_map = {
        "2": "c",
        "3": "o",
        "4": "r",
    }

    m_fail = re.search(r"fail_type_(\d+)", b)
    if m_fail:
        fail_num = m_fail.group(1)
        fail_type = fail_type_map.get(fail_num, fail_num)
    else:
        fail_type = "t"

    m_run = re.search(r"_(\d+)$", b)
    run_id = int(m_run.group(1)) if m_run else None

    return sut, outcome, fail_type, run_id


def find_first_existing_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def compute_completion_pct_if_needed(df):
    df = df.copy()
    if "completion_pct" not in df.columns:
        if {"completed_sectors", "total_sectors"}.issubset(df.columns):
            total = pd.to_numeric(df["total_sectors"], errors="coerce")
            done = pd.to_numeric(df["completed_sectors"], errors="coerce")
            df["completion_pct"] = np.where(total > 0, (done / total) * 100.0, np.nan)
    else:
        df["completion_pct"] = pd.to_numeric(df["completion_pct"], errors="coerce")
    return df


def normalize_failure_letter(code):
    if code is None:
        return None

    s = str(code).strip().lower()
    if s in {"", "n", "nan", "none", "-"}:
        return None

    letters = "".join(ch for ch in s if ch.isalpha()).lower()
    if not letters:
        return None

    ch = letters[0]
    mapping = {
        "c": "C",
        "e": "E",
        "o": "O",
        "u": "U",
        "r": "R",
        "t": "T",
    }
    return mapping.get(ch, ch.upper())


def make_failure_type_list(tokens):
    return "[" + ",".join(tokens) + "]"


def make_completion_trend_bar(states, values):
    color_map = {
        "success": "green!70!black",
        "skip": "blue!70!black",
        "fail": "red!80!black",
    }

    parts = [
        r"\begin{tikzpicture}[baseline={(current bounding box.south) - 0.6ex}]"
    ]
    n = len(values)

    for i, (state, value) in enumerate(zip(states, values)):
        h = max(0.0, min(1.0, float(value)))
        color = color_map.get(state, "black")
        parts.append(
            rf"\draw[fill={color}, draw=white, line width=0.1mm] "
            rf"({i}*{BARWIDTH_NAME}, 0) rectangle ({i+1}*{BARWIDTH_NAME}, {h:.2f}*{BARHEIGHT_NAME});"
        )

    parts.append(rf"\draw[black] (0,0) -- ({n}*{BARWIDTH_NAME},0);")
    parts.append(rf"\draw[black] (0,1.3*{BARHEIGHT_NAME}) -- ({n}*{BARWIDTH_NAME},1.3*{BARHEIGHT_NAME});")
    parts.append(r"\end{tikzpicture}")

    return "".join(parts)


def build_completion_and_failure_columns(cat, max_runs=3):
    run_df = cat.copy()
    run_df["_run_sort"] = run_df["RunID"].fillna(10**9)
    run_df = run_df.sort_values(["_run_sort", "bag_name"]).head(max_runs)

    states = []
    values = []
    failure_tokens = []

    for _, r in run_df.iterrows():
        outcome = str(r["Outcome"])
        completion = pd.to_numeric(pd.Series([r["CompletionPct"]]), errors="coerce").iloc[0]
        fail_type = normalize_failure_letter(r["Fail Type"])

        if outcome == "Fail":
            states.append("fail")
            if pd.isna(completion):
                values.append(0.0)
            else:
                values.append(max(0.0, min(1.0, float(completion) / 100.0)))
            failure_tokens.append(fail_type if fail_type is not None else "-")
        else:
            states.append("success")
            values.append(1.0)
            failure_tokens.append(r"$\checkmark$")

    while len(states) < max_runs:
        states.append("skip")
        values.append(0.0)
        failure_tokens.append("-")

    return make_completion_trend_bar(states, values), make_failure_type_list(failure_tokens)


def cliffs_delta(x, y):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    y = np.asarray(pd.Series(y).dropna(), dtype=float)

    if len(x) == 0 or len(y) == 0:
        return np.nan

    greater = 0
    less = 0
    for xi in x:
        greater += np.sum(xi > y)
        less += np.sum(xi < y)

    return (greater - less) / (len(x) * len(y))


def benjamini_hochberg(pvals):
    pvals = np.asarray(pvals, dtype=float)
    out = np.full(len(pvals), np.nan)

    finite_mask = np.isfinite(pvals)
    finite_idx = np.where(finite_mask)[0]
    finite_p = pvals[finite_mask]

    if len(finite_p) == 0:
        return out

    order = np.argsort(finite_p)
    ranked_p = finite_p[order]

    q = np.empty(len(ranked_p), dtype=float)
    prev = 1.0
    m = len(ranked_p)

    for i in range(m - 1, -1, -1):
        rank = i + 1
        val = ranked_p[i] * m / rank
        prev = min(prev, val)
        q[i] = min(prev, 1.0)

    q_reordered = np.empty_like(q)
    q_reordered[order] = q
    out[finite_idx] = q_reordered
    return out


def stars_from_q(q):
    if pd.isna(q):
        return ""
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    return ""


def mannwhitney_with_effect(x, y):
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    y = pd.to_numeric(pd.Series(y), errors="coerce").dropna()

    if len(x) < 2 or len(y) < 2:
        return np.nan, np.nan, np.nan, len(x), len(y)

    _, p = mannwhitneyu(x, y, alternative="two-sided")
    delta = cliffs_delta(x, y)
    med_diff = float(np.median(x) - np.median(y))
    return p, delta, med_diff, len(x), len(y)


def fisher_with_effect(success_a, fail_a, success_b, fail_b):
    total_a = success_a + fail_a
    total_b = success_b + fail_b
    if total_a == 0 or total_b == 0:
        return np.nan, np.nan

    _, p = fisher_exact([[fail_a, success_a], [fail_b, success_b]], alternative="two-sided")
    fail_rate_a = fail_a / total_a
    fail_rate_b = fail_b / total_b
    return p, fail_rate_a - fail_rate_b


def truncate_to_prefix_before_failure(g, distance_before_failure=10.0):
    """
    For failing runs, keep only the trajectory prefix ending
    `distance_before_failure` meters before the final valid point.
    """
    g = g.sort_values("t").copy()

    valid_xy = (
        pd.to_numeric(g["x_mercator"], errors="coerce").notna() &
        pd.to_numeric(g["y_mercator"], errors="coerce").notna()
    )
    work = g.loc[valid_xy].copy()

    if len(work) < 2:
        return work.iloc[0:0].copy()

    x = work["x_mercator"].to_numpy(dtype=float)
    y = work["y_mercator"].to_numpy(dtype=float)

    seg_lengths = np.hypot(np.diff(x), np.diff(y))
    cumdist = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    work["_cumdist"] = cumdist

    total_dist = float(cumdist[-1])
    cutoff = total_dist - float(distance_before_failure)

    if cutoff <= 0:
        return work.iloc[0:0].copy()

    out = work.loc[work["_cumdist"] <= cutoff].copy()
    return out.drop(columns=["_cumdist"], errors="ignore")


def truncate_to_prefix_distance(g, prefix_distance_m):
    """
    Keep only the first `prefix_distance_m` meters of the trajectory.
    Used to force all runs to be evaluated on the same spatial prefix.
    """
    g = g.sort_values("t").copy()

    valid_xy = (
        pd.to_numeric(g["x_mercator"], errors="coerce").notna() &
        pd.to_numeric(g["y_mercator"], errors="coerce").notna()
    )
    work = g.loc[valid_xy].copy()

    if len(work) < 2:
        return work.iloc[0:0].copy()

    x = work["x_mercator"].to_numpy(dtype=float)
    y = work["y_mercator"].to_numpy(dtype=float)

    seg_lengths = np.hypot(np.diff(x), np.diff(y))
    cumdist = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    work["_cumdist"] = cumdist

    cutoff = float(prefix_distance_m)
    if cutoff <= 0:
        return work.iloc[0:0].copy()

    out = work.loc[work["_cumdist"] <= cutoff].copy()
    return out.drop(columns=["_cumdist"], errors="ignore")


def get_metric_window(
    g,
    outcome,
    completion_pct,
    min_completion_pct=6.0,
    distance_before_failure=10.0
):
    """
    Descriptive metric window.

    - non-failing: full run
    - failing: trajectory prefix ending `distance_before_failure` meters
      before the final point
    - if a failing run completed too little of the route, return empty
    """
    g = g.sort_values("t").copy()

    if outcome != "Fail":
        return g

    if pd.isna(completion_pct) or float(completion_pct) < float(min_completion_pct):
        return g.iloc[0:0].copy()

    return truncate_to_prefix_before_failure(g, distance_before_failure)


def compute_path_length_from_df(g):
    valid_xy = (
        pd.to_numeric(g["x_mercator"], errors="coerce").notna() &
        pd.to_numeric(g["y_mercator"], errors="coerce").notna()
    )
    work = g.loc[valid_xy].copy()

    if len(work) < 2:
        return np.nan

    x = work["x_mercator"].to_numpy(dtype=float)
    y = work["y_mercator"].to_numpy(dtype=float)
    return float(np.sum(np.hypot(np.diff(x), np.diff(y))))


def compute_jitter_metrics(g):
    if g.empty or "t" not in g.columns or "steering_pct" not in g.columns:
        return np.nan, np.nan, np.nan

    mt = pd.to_numeric(g["t"], errors="coerce").to_numpy(dtype=float)
    msteer = pd.to_numeric(g["steering_pct"], errors="coerce").to_numpy(dtype=float)

    valid_mask = np.isfinite(mt) & np.isfinite(msteer)
    t_valid = mt[valid_mask]
    steer_valid = msteer[valid_mask]

    if len(t_valid) <= 1:
        return np.nan, np.nan, np.nan

    dt = np.diff(t_valid)
    dsteer = np.diff(steer_valid)
    keep = dt > 0
    dt = dt[keep]
    dsteer = dsteer[keep]

    if len(dt) == 0:
        return np.nan, np.nan, np.nan

    jitter = dsteer / dt
    abs_jitter = np.abs(jitter)
    return float(np.mean(abs_jitter)), float(np.max(abs_jitter)), float(np.std(jitter))


def compute_cte_metrics(g, cte_col):
    if cte_col is None or g.empty:
        return np.nan, np.nan, np.nan

    cte_vals = pd.to_numeric(g[cte_col], errors="coerce").dropna().to_numpy()
    if len(cte_vals) == 0:
        return np.nan, np.nan, np.nan

    return float(np.mean(cte_vals)), float(np.max(cte_vals)), float(np.std(cte_vals))


def build_stats_summary_table(bag_df):
    rows = []

    for weather in WEATHER_ORDER:
        if weather == "Nominal":
            continue

        sub = bag_df[bag_df["Weather_Raw"] == weather].copy()
        if sub.empty:
            continue

        ft_all = sub[sub["SUT"] == "FT"].copy()
        nf_all = sub[sub["SUT"] == "Non-FT"].copy()
        if ft_all.empty or nf_all.empty:
            continue

        p_cte, d_cte, md_cte, n_cte_ft, n_cte_nf = mannwhitney_with_effect(
            ft_all["stat_prefix_avg_cte"], nf_all["stat_prefix_avg_cte"]
        )
        p_jit, d_jit, md_jit, n_jit_ft, n_jit_nf = mannwhitney_with_effect(
            ft_all["stat_prefix_avg_jitter"], nf_all["stat_prefix_avg_jitter"]
        )
        p_comp, d_comp, md_comp, n_comp_ft, n_comp_nf = mannwhitney_with_effect(
            ft_all["CompletionPct"], nf_all["CompletionPct"]
        )

        ft_fail = int((ft_all["Outcome"] == "Fail").sum())
        ft_succ = int((ft_all["Outcome"] != "Fail").sum())
        nf_fail = int((nf_all["Outcome"] == "Fail").sum())
        nf_succ = int((nf_all["Outcome"] != "Fail").sum())

        p_fail, fail_rate_diff = fisher_with_effect(
            ft_succ, ft_fail, nf_succ, nf_fail
        )

        rows.append({
            "Weather_Raw": weather,
            "FT_n_all": len(ft_all),
            "NonFT_n_all": len(nf_all),
            "FT_n_success": ft_succ,
            "NonFT_n_success": nf_succ,

            "FT_success_rate": ft_succ / len(ft_all) if len(ft_all) else np.nan,
            "NonFT_success_rate": nf_succ / len(nf_all) if len(nf_all) else np.nan,

            "FT_completion_median": pd.to_numeric(ft_all["CompletionPct"], errors="coerce").median(),
            "NonFT_completion_median": pd.to_numeric(nf_all["CompletionPct"], errors="coerce").median(),

            "FT_stat_prefix_avg_cte_median": pd.to_numeric(ft_all["stat_prefix_avg_cte"], errors="coerce").median(),
            "NonFT_stat_prefix_avg_cte_median": pd.to_numeric(nf_all["stat_prefix_avg_cte"], errors="coerce").median(),

            "FT_stat_prefix_avg_jitter_median": pd.to_numeric(ft_all["stat_prefix_avg_jitter"], errors="coerce").median(),
            "NonFT_stat_prefix_avg_jitter_median": pd.to_numeric(nf_all["stat_prefix_avg_jitter"], errors="coerce").median(),

            "FailureRate_p": p_fail,
            "FailureRateDiff": fail_rate_diff,

            "Completion_p": p_comp,
            "Completion_delta": d_comp,
            "Completion_median_diff_FT_minus_NonFT": md_comp,

            "StatPrefixAvgCTE_p": p_cte,
            "StatPrefixAvgCTE_delta": d_cte,
            "StatPrefixAvgCTE_median_diff_FT_minus_NonFT": md_cte,

            "StatPrefixAvgJitter_p": p_jit,
            "StatPrefixAvgJitter_delta": d_jit,
            "StatPrefixAvgJitter_median_diff_FT_minus_NonFT": md_jit,

            "StatPrefixAvgCTE_n_FT": n_cte_ft,
            "StatPrefixAvgCTE_n_NonFT": n_cte_nf,
            "StatPrefixAvgJitter_n_FT": n_jit_ft,
            "StatPrefixAvgJitter_n_NonFT": n_jit_nf,
            "Completion_n_FT": n_comp_ft,
            "Completion_n_NonFT": n_comp_nf,
        })

    out = pd.DataFrame(rows)

    if out.empty:
        return out

    for pcol in ["FailureRate_p", "Completion_p", "StatPrefixAvgCTE_p", "StatPrefixAvgJitter_p"]:
        out[pcol.replace("_p", "_q")] = benjamini_hochberg(out[pcol].to_numpy())

    return out


def build_merged_results_table(res_df, stats_df):
    rows = []

    stats_lookup = {}
    if not stats_df.empty:
        for _, srow in stats_df.iterrows():
            stats_lookup[srow["Weather_Raw"]] = srow

    for _, row in res_df.iterrows():
        weather_raw = row["Weather_Raw"]
        sut = row["SUT"]

        out = row.to_dict()

        out["FailureRate_q"] = np.nan
        out["Completion_q"] = np.nan
        out["Completion_median_diff_FT_minus_NonFT"] = np.nan

        out["StatPrefixAvgCTE_q"] = np.nan
        out["StatPrefixAvgCTE_median_diff_FT_minus_NonFT"] = np.nan

        out["StatPrefixAvgJitter_q"] = np.nan
        out["StatPrefixAvgJitter_median_diff_FT_minus_NonFT"] = np.nan

        out["FT_success_rate"] = np.nan
        out["NonFT_success_rate"] = np.nan

        if weather_raw != "Nominal" and sut == "FT" and weather_raw in stats_lookup:
            s = stats_lookup[weather_raw]
            out["FailureRate_q"] = s["FailureRate_q"]
            out["Completion_q"] = s["Completion_q"]
            out["Completion_median_diff_FT_minus_NonFT"] = s["Completion_median_diff_FT_minus_NonFT"]

            out["StatPrefixAvgCTE_q"] = s["StatPrefixAvgCTE_q"]
            out["StatPrefixAvgCTE_median_diff_FT_minus_NonFT"] = s["StatPrefixAvgCTE_median_diff_FT_minus_NonFT"]

            out["StatPrefixAvgJitter_q"] = s["StatPrefixAvgJitter_q"]
            out["StatPrefixAvgJitter_median_diff_FT_minus_NonFT"] = s["StatPrefixAvgJitter_median_diff_FT_minus_NonFT"]

            out["FT_success_rate"] = s["FT_success_rate"]
            out["NonFT_success_rate"] = s["NonFT_success_rate"]

        rows.append(out)

    return pd.DataFrame(rows)


def merged_table_to_latex(merged_df, fail_prefix_distance_m):
    def fmt_val(val):
        if pd.isna(val):
            return "--"
        return f"{val:.2f}"

    def fmt_qstar(val):
        if pd.isna(val):
            return "--"
        return fmt_p(val) + stars_from_q(val)

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\footnotesize")
    lines.append(r"\setlength{\tabcolsep}{3pt}")
    lines.append(r"\renewcommand{\arraystretch}{0.95}")
    lines.append(
        rf"\caption{{RQ4 closed-loop trajectory metrics and FT-vs-Non-FT statistical comparisons under real-world weather effects. "
        rf"Completion Trend shows the first three runs as compact bars: green indicates success, red indicates failure, and bar height gives the completion ratio for failures. "
        rf"Failure Types lists the corresponding per-run outcomes separately, with successful runs marked by $\checkmark$. "
        rf"Descriptive CTE and jitter are aggregated over all runs; for failing runs, these descriptive metrics are computed on the trajectory prefix ending {fail_prefix_distance_m:.0f}\,m before the terminal point. "
        rf"For the CTE and jitter statistical comparisons, both FT and Non-FT are evaluated on the same weather-specific spatial prefix shared across all runs in that weather condition. "
        rf"Weather-level statistical columns report Benjamini--Hochberg corrected q-values.}}"
    )
    lines.append(r"\label{tab:rq4-merged}")
    lines.append(r"\resizebox{\columnwidth}{!}{%")
    lines.append(r"\begin{tabular}{lllcccccccccc}")
    lines.append(r"\toprule")
    lines.append(
        r"Weather & SUT & Trend & Fail. types & "
        r"\multicolumn{2}{c}{CTE} & \multicolumn{3}{c}{Jitter} & "
        r"$q_{CTE}$ & $\Delta CTE$ & $q_{jit}$ & $\Delta jit$ \\"
    )
    lines.append(r"\cmidrule(lr){5-6} \cmidrule(lr){7-9}")
    lines.append(r" & & & & Avg & Max & Avg & Max & Std & & & & \\")
    lines.append(r"\midrule")

    prev_weather_raw = None
    for _, row in merged_df.iterrows():
        weather_raw = row["Weather_Raw"]

        if prev_weather_raw is not None and weather_raw != prev_weather_raw:
            if prev_weather_raw == "Nominal":
                lines.append(r"\midrule")

        line = " & ".join([
            latex_escape(row["Weather"]),
            latex_escape(row["SUT"]),
            row["Completion Trend"],
            row["Failure Types"],
            fmt_val(row["Avg CTE"]),
            fmt_val(row["Max CTE"]),
            fmt_val(row["Avg Jitter"]),
            fmt_val(row["Max Jitter"]),
            fmt_val(row["Std Jitter"]),
            fmt_qstar(row["StatPrefixAvgCTE_q"]),
            fmt_val(row["StatPrefixAvgCTE_median_diff_FT_minus_NonFT"]),
            fmt_qstar(row["StatPrefixAvgJitter_q"]),
            fmt_val(row["StatPrefixAvgJitter_median_diff_FT_minus_NonFT"]),
        ]) + r" \\"

        lines.append(line)
        prev_weather_raw = weather_raw

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}%")
    lines.append(r"}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def main():
    csv_path = Path(INPUT_CSV)
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find {csv_path}")

    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path, low_memory=False)
    df = compute_completion_pct_if_needed(df)

    required_cols = ["bag_name", "t", "x_mercator", "y_mercator", "steering_pct"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    numeric_cols = ["t", "x_mercator", "y_mercator", "steering_pct", "completion_pct"]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    cte_col = find_first_existing_column(df, [
        "avg_cte_m",
        "mean_cross_track_error_m",
        "Mean cross-track error (m)",
        "cross_track_error_m",
        "cte_m",
    ])
    if cte_col is not None:
        df[cte_col] = pd.to_numeric(df[cte_col], errors="coerce")

    bag_rows = []

    for bag_name, g in df.groupby("bag_name", sort=False):
        g = g.sort_values("t").copy()

        weather = classify_weather(bag_name)
        sut, outcome, fail_type, run_id = classify_sut_and_outcome(bag_name)

        t = g["t"].to_numpy(dtype=float)
        xm = g["x_mercator"].to_numpy(dtype=float)
        ym = g["y_mercator"].to_numpy(dtype=float)

        bag_completion = np.nan
        if "completion_pct" in g.columns:
            completion_vals = pd.to_numeric(g["completion_pct"], errors="coerce").dropna().to_numpy()
            if len(completion_vals):
                bag_completion = float(completion_vals[-1])

        # descriptive window
        metric_g = get_metric_window(
            g,
            outcome=outcome,
            completion_pct=bag_completion,
            min_completion_pct=MIN_COMPLETION_FOR_FAIL_METRICS,
            distance_before_failure=FAIL_PREFIX_DISTANCE_M
        )

        bag_avg_j, bag_max_j, bag_std_j = compute_jitter_metrics(metric_g)
        bag_avg_cte, bag_max_cte, bag_std_cte = compute_cte_metrics(metric_g, cte_col)

        bag_duration = np.nan
        valid_t = np.isfinite(t)
        t_full_valid = t[valid_t]
        if len(t_full_valid) > 1:
            bag_duration = float(np.nanmax(t_full_valid) - np.nanmin(t_full_valid))

        bag_path_length = np.nan
        valid_xy = np.isfinite(xm) & np.isfinite(ym)
        xm_v = xm[valid_xy]
        ym_v = ym[valid_xy]
        if len(xm_v) > 1:
            bag_path_length = float(np.sum(np.hypot(np.diff(xm_v), np.diff(ym_v))))

        metric_window_path_length = compute_path_length_from_df(metric_g)

        bag_rows.append({
            "bag_name": bag_name,
            "Weather_Raw": weather,
            "Weather": weather,
            "SUT": sut,
            "Outcome": outcome,
            "Fail Type": fail_type,
            "RunID": run_id,
            "CompletionPct": bag_completion,

            "bag_avg_jitter": bag_avg_j,
            "bag_max_jitter": bag_max_j,
            "bag_std_jitter": bag_std_j,

            "bag_avg_cte": bag_avg_cte,
            "bag_max_cte": bag_max_cte,
            "bag_std_cte": bag_std_cte,

            "bag_duration": bag_duration,
            "bag_path_length": bag_path_length,

            "metric_window_path_length": metric_window_path_length,
            "metric_window_points": int(len(metric_g)),
        })

    bag_df = pd.DataFrame(bag_rows)
    bag_df = bag_df[bag_df["Weather_Raw"].isin(WEATHER_ORDER)].copy()

    # Build weather-specific common prefix lengths for statistical CTE/jitter comparisons.
    # This uses the minimum descriptive metric-window path length across all runs in the same weather.
    weather_common_prefix = {}
    for weather in WEATHER_ORDER:
        if weather == "Nominal":
            continue
        sub = bag_df[bag_df["Weather_Raw"] == weather].copy()
        vals = pd.to_numeric(sub["metric_window_path_length"], errors="coerce").dropna()
        weather_common_prefix[weather] = float(vals.min()) if len(vals) else np.nan

    # Second pass: compute stat-only CTE/jitter on the same weather-specific prefix for all runs.
    stat_prefix_avg_cte_list = []
    stat_prefix_avg_jitter_list = []
    stat_prefix_len_used_list = []
    stat_prefix_points_list = []

    df_grouped = {bag_name: g.sort_values("t").copy() for bag_name, g in df.groupby("bag_name", sort=False)}

    for _, brow in bag_df.iterrows():
        bag_name = brow["bag_name"]
        weather = brow["Weather_Raw"]
        g = df_grouped[bag_name]

        common_prefix_len = weather_common_prefix.get(weather, np.nan)

        if pd.isna(common_prefix_len) or common_prefix_len <= 0:
            stat_g = g.iloc[0:0].copy()
        else:
            stat_g = truncate_to_prefix_distance(g, common_prefix_len)

        stat_avg_cte, _, _ = compute_cte_metrics(stat_g, cte_col)
        stat_avg_jitter, _, _ = compute_jitter_metrics(stat_g)

        stat_prefix_avg_cte_list.append(stat_avg_cte)
        stat_prefix_avg_jitter_list.append(stat_avg_jitter)
        stat_prefix_len_used_list.append(common_prefix_len)
        stat_prefix_points_list.append(int(len(stat_g)))

    bag_df["stat_prefix_avg_cte"] = stat_prefix_avg_cte_list
    bag_df["stat_prefix_avg_jitter"] = stat_prefix_avg_jitter_list
    bag_df["stat_prefix_length_used"] = stat_prefix_len_used_list
    bag_df["stat_prefix_points"] = stat_prefix_points_list

    summary_rows = []

    for weather in WEATHER_ORDER:
        w_group = bag_df[bag_df["Weather_Raw"] == weather]
        if w_group.empty:
            continue

        suts_here = ["Reference", "FT", "Non-FT"] if weather == "Nominal" else SUT_ORDER

        for sut in suts_here:
            cat = w_group[w_group["SUT"] == sut]
            if cat.empty:
                continue

            metric_cat = cat.copy()

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)

                completion_trend, failure_types = build_completion_and_failure_columns(cat, max_runs=3)

                summary_rows.append({
                    "Weather_Raw": weather,
                    "Weather": weather,
                    "SUT": sut,
                    "Completion Trend": completion_trend,
                    "Failure Types": failure_types,
                    "Runs": int(cat["bag_name"].nunique()),

                    "Avg Jitter": np.nanmean(metric_cat["bag_avg_jitter"]) if not metric_cat.empty else np.nan,
                    "Max Jitter": np.nanmax(metric_cat["bag_max_jitter"]) if not metric_cat.empty else np.nan,
                    "Std Jitter": np.nanmean(metric_cat["bag_std_jitter"]) if not metric_cat.empty else np.nan,

                    "Avg CTE": np.nanmean(metric_cat["bag_avg_cte"]) if not metric_cat.empty else np.nan,
                    "Max CTE": np.nanmax(metric_cat["bag_max_cte"]) if not metric_cat.empty else np.nan,

                    "Avg Duration": np.nanmean(cat["bag_duration"]),
                    "Avg PathLen": np.nanmean(cat["bag_path_length"]),
                })

    raw_df = pd.DataFrame(summary_rows)

    nominal_reference = raw_df[
        (raw_df["Weather_Raw"] == "Nominal") & (raw_df["SUT"] == "Reference")
    ]

    if nominal_reference.empty:
        raise ValueError(
            "No plain nominal reference row found. The CSV must contain a bag named exactly 'nominal'."
        )

    base = nominal_reference.iloc[0]

    jitter_cols = ["Avg Jitter", "Max Jitter", "Std Jitter"]
    cte_cols = ["Avg CTE", "Max CTE"]
    relative_cols = ["Avg Duration", "Avg PathLen"]

    rel_rows = []
    for _, row in raw_df.iterrows():
        if row["Weather_Raw"] == "Nominal" and row["SUT"] == "Reference":
            continue

        out = {
            "Weather_Raw": row["Weather_Raw"],
            "Weather": row["Weather"],
            "SUT": row["SUT"],
            "Completion Trend": row["Completion Trend"],
            "Failure Types": row["Failure Types"],
            "Runs": row["Runs"],
        }

        for col in cte_cols + jitter_cols:
            out[col] = row[col]

        for col in relative_cols:
            den = base[col]
            out[f"Rel {col}"] = (
                np.nan if pd.isna(row[col]) or pd.isna(den) or den == 0
                else row[col] / den
            )

        rel_rows.append(out)

    res_df = pd.DataFrame(rel_rows)

    gain_rows = []
    for weather in WEATHER_ORDER:
        if weather == "Nominal":
            continue

        sub = res_df[res_df["Weather_Raw"] == weather]
        if sub.empty:
            continue

        ft = sub[sub["SUT"] == "FT"]
        nf = sub[sub["SUT"] == "Non-FT"]
        if ft.empty or nf.empty:
            continue

        ft = ft.iloc[0]
        nf = nf.iloc[0]

        gain_row = {"Weather_Raw": weather}

        for col in cte_cols + jitter_cols:
            den = ft[col]
            gain_row[f"Gain {col}"] = (
                np.nan if pd.isna(nf[col]) or pd.isna(den) or den == 0
                else nf[col] / den
            )

        for col in relative_cols:
            den = ft[f"Rel {col}"]
            gain_row[f"Gain {col}"] = (
                np.nan if pd.isna(nf[f"Rel {col}"]) or pd.isna(den) or den == 0
                else nf[f"Rel {col}"] / den
            )

        gain_rows.append(gain_row)

    gain_df = pd.DataFrame(gain_rows)
    if not gain_df.empty:
        res_df = res_df.merge(gain_df, on="Weather_Raw", how="left")

    order_key = {w: i for i, w in enumerate(WEATHER_ORDER)}
    sut_key = {"Reference": 0, "FT": 1, "Non-FT": 2}

    res_df["_weather_order"] = res_df["Weather_Raw"].map(order_key)
    res_df["_sut_order"] = res_df["SUT"].map(sut_key)

    res_df = res_df.sort_values(
        by=["_weather_order", "_sut_order", "Weather_Raw", "SUT"]
    ).reset_index(drop=True)

    res_df = res_df.drop(columns=["_weather_order", "_sut_order"])

    prev_w = None
    for i in range(len(res_df)):
        w = res_df.at[i, "Weather"]
        if w == prev_w:
            res_df.at[i, "Weather"] = ""
        else:
            prev_w = w

    print_df = res_df.drop(columns=["Weather_Raw"])

    print("\n" + "=" * 140)
    print("RQ4 WEATHER EFFECTS SUMMARY")
    print("=" * 140)
    print(print_df.to_string(index=False))

    print_df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved summary CSV to {OUTPUT_CSV}")

    stats_df = build_stats_summary_table(bag_df)
    stats_df.to_csv(OUTPUT_STATS_CSV, index=False)
    print(f"Saved stats CSV to {OUTPUT_STATS_CSV}")

    merged_df = build_merged_results_table(res_df, stats_df)

    merged_df_to_save = merged_df.drop(columns=["Weather_Raw"], errors="ignore")
    merged_df_to_save.to_csv(OUTPUT_MERGED_CSV, index=False)
    print(f"Saved merged CSV to {OUTPUT_MERGED_CSV}")

    merged_tex = merged_table_to_latex(merged_df, FAIL_PREFIX_DISTANCE_M)

    with open(OUTPUT_MERGED_TEX, "w", encoding="utf-8") as f:
        f.write(merged_tex)

    print("\n" + "=" * 140)
    print("MERGED LATEX TABLE")
    print("=" * 140)
    print(merged_tex)
    print(f"\nSaved merged LaTeX table to {OUTPUT_MERGED_TEX}")


if __name__ == "__main__":
    main()