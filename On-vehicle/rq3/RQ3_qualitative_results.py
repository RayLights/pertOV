import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
from matplotlib.transforms import Affine2D
import matplotlib.patheffects as pe

try:
    import contextily as cx
    HAS_CONTEXTILY = True
except Exception as e:
    HAS_CONTEXTILY = False
    print(f"[DEBUG] contextily import failed: {e}")

try:
    from shapely.geometry import LineString
    from shapely.ops import unary_union
    import geopandas as gpd
    HAS_GEO = True
except Exception as e:
    HAS_GEO = False
    print(f"[DEBUG] shapely/geopandas import failed: {e}")

# --------------------------------------------------
# Manual plot fixes for known bad plotted endpoints
# key can be:
#   (Perturbation, Intensity)
# or
#   (Perturbation, Intensity, bag_name)
# --------------------------------------------------
MANUAL_TRIM_RULES = {
    ("L-F_IV", 2): {
        "keep_fraction": 0.83,   # adjust until it looks right
        # alternatively use "keep_n": 350
    },
}

try:
    from sklearn.cluster import DBSCAN
    HAS_SKLEARN = True
except Exception as e:
    HAS_SKLEARN = False
    print(f"[DEBUG] sklearn import failed: {e}")


# ---------------------------
# USER SETTINGS
# ---------------------------
CAMERA_TRAJ_CSV = Path("On-vehicle/rq3/generated_data/RQ3_CAMERA_trajectories_export_paper_names.csv")
LIDAR_TRAJ_CSV = Path("On-vehicle/rq3/generated_data/RQ3_LIDAR_trajectories_export_paper_names.csv")

CAMERA_FAILURE_CSV = Path("On-vehicle/rq3/generated_data/RQ3_CAMERA_failures_paper_names.csv")
LIDAR_FAILURE_CSV = Path("On-vehicle/rq3/generated_data/RQ3_LIDAR_failures_paper_names.csv")

OUTDIR = Path("On-vehicle/rq3/generated_data/RQ3_family_failure_maps")
OUTDIR.mkdir(parents=True, exist_ok=True)

USE_BASEMAP = True
BUFFER_M = 35
BASEMAP_ZOOM = 18
DEBUG = True

START_BOX_WIDTH_M = 30
START_BOX_HEIGHT_M = 15
START_BOX_ANGLE_DEG = -30

END_BOX_LENGTH_M = 40
END_BOX_WIDTH_M = 10

VALID_AREA_BUFFER_EXPAND = 5.0
VALID_AREA_BUFFER_SHRINK = 4.9

# LiDAR-only basemap tweak in EPSG:3857 meters
# positive X = right, negative X = left
# positive Y = up, negative Y = down
LIDAR_BASEMAP_SHIFT_X_M = 4.80
LIDAR_BASEMAP_SHIFT_Y_M = -8.0
LIDAR_BASEMAP_ROT_DEG = 0.0


# ---------------------------
# DEBUG PRINT
# ---------------------------
def dprint(msg):
    if DEBUG:
        print(msg)


def get_trim_rule(pert, intensity, bag_name):
    key3 = (str(pert).strip(), int(intensity), str(bag_name).strip())
    key2 = (str(pert).strip(), int(intensity))

    if key3 in MANUAL_TRIM_RULES:
        return MANUAL_TRIM_RULES[key3]
    if key2 in MANUAL_TRIM_RULES:
        return MANUAL_TRIM_RULES[key2]
    return None


def apply_manual_trim(xs, ys, pert, intensity, bag_name):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)

    rule = get_trim_rule(pert, intensity, bag_name)
    if rule is None:
        return xs, ys, False

    n = len(xs)
    if n <= 1:
        return xs, ys, False

    keep_n = None

    if "keep_n" in rule and rule["keep_n"] is not None:
        keep_n = int(rule["keep_n"])
    elif "keep_fraction" in rule and rule["keep_fraction"] is not None:
        keep_n = int(np.ceil(float(rule["keep_fraction"]) * n))
    else:
        return xs, ys, False

    keep_n = max(1, min(n, keep_n))

    if keep_n >= n:
        return xs, ys, False

    xs2 = xs[:keep_n].copy()
    ys2 = ys[:keep_n].copy()

    print(
        f"[DEBUG] Manual trim applied to {pert} i{intensity} "
        f"(bag={bag_name}): {n} -> {keep_n} points"
    )
    return xs2, ys2, True


# ---------------------------
# BASIC HELPERS
# ---------------------------
def extract_family(perturbation: str) -> str:
    s = str(perturbation).strip()
    m = re.match(r"^[CL]-([A-Z])_", s)
    return m.group(1) if m else "?"


def normalize_failure_code(code: str):
    if pd.isna(code):
        return None
    s = str(code).strip().lower()
    if s in {"", "n", "nan", "none", "-", "success"}:
        return None
    mapping = {
        "os": "O",   # oversteer
        "us": "U",   # understeer
        "cc": "C",   # collision
        "eo": "E",   # erratic start
        "r": "R",    # road departure
    }
    return mapping.get(s, s.upper())


def detect_nominal_mask(df: pd.DataFrame) -> pd.Series:
    pert = df.get("Perturbation", pd.Series("", index=df.index)).astype(str).str.lower()
    bag = df.get("bag_name", pd.Series("", index=df.index)).astype(str).str.lower()
    alg = df.get("algorithm", pd.Series("", index=df.index)).astype(str).str.lower()
    return pert.eq("nominal") | bag.str.contains("nominal", na=False) | alg.eq("nominal")


def cumulative_distance(xs, ys):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if len(xs) == 0:
        return np.array([], dtype=float)
    if len(xs) == 1:
        return np.array([0.0], dtype=float)
    ds = np.hypot(np.diff(xs), np.diff(ys))
    return np.concatenate([[0.0], np.cumsum(ds)])

def phase_from_completion(p):
    if pd.isna(p):
        return "unknown"
    if p < 10:
        return "start"
    if p < 33:
        return "early"
    if p < 66:
        return "mid"
    if p < 90:
        return "late"
    return "end"


def mode_or_unknown(series):
    s = series.dropna().astype(str)
    if s.empty:
        return "unknown"
    m = s.mode()
    if m.empty:
        return "unknown"
    return m.iloc[0]


def build_failure_points_table(run_df: pd.DataFrame, sensor_name: str) -> pd.DataFrame:
    """
    One row per plotted failure point.
    E uses start point, others use end point.
    X is kept in the exported points table, but you can exclude it later in summaries if desired.
    """
    fail = run_df[run_df["failed"]].copy()
    if fail.empty:
        return pd.DataFrame()

    fail["phase"] = fail["completion_pct"].apply(phase_from_completion)

    fail["failure_x"] = np.where(
        fail["failure_code"] == "E",
        fail["start_x"],
        fail["end_x"],
    )
    fail["failure_y"] = np.where(
        fail["failure_code"] == "E",
        fail["start_y"],
        fail["end_y"],
    )

    fail["sensor"] = sensor_name

    cols = [
        "sensor",
        "bag_name",
        "Perturbation",
        "family",
        "algorithm",
        "Intensity",
        "failure_code",
        "completion_pct",
        "phase",
        "failed_from_annotation",
        "failed_from_run_signals",
        "failure_x",
        "failure_y",
        "start_x",
        "start_y",
        "end_x",
        "end_y",
    ]

    out = fail[cols].copy()
    return out.reset_index(drop=True)


def fallback_distance_clusters(points_xy: np.ndarray, eps_m=18.0, min_samples=2):
    """
    Small fallback if sklearn is unavailable.
    Greedy connected-components clustering with threshold eps_m.
    """
    n = len(points_xy)
    labels = -1 * np.ones(n, dtype=int)
    used = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if used[i]:
            continue

        d = np.hypot(points_xy[:, 0] - points_xy[i, 0], points_xy[:, 1] - points_xy[i, 1])
        neighbors = np.where(d <= eps_m)[0]

        if len(neighbors) < min_samples:
            used[i] = True
            labels[i] = -1
            continue

        stack = list(neighbors)
        cluster_members = set()

        while stack:
            j = stack.pop()
            if j in cluster_members:
                continue
            cluster_members.add(j)

            d2 = np.hypot(points_xy[:, 0] - points_xy[j, 0], points_xy[:, 1] - points_xy[j, 1])
            neighbors2 = np.where(d2 <= eps_m)[0]

            if len(neighbors2) >= min_samples:
                for k in neighbors2:
                    if k not in cluster_members:
                        stack.append(k)

        for j in cluster_members:
            labels[j] = cluster_id
            used[j] = True

        cluster_id += 1

    return labels


def assign_spatial_clusters(points_df: pd.DataFrame, eps_m=18.0, min_samples=2) -> pd.DataFrame:
    if points_df.empty:
        out = points_df.copy()
        out["cluster_id"] = pd.Series(dtype=object)
        return out

    out_parts = []
    next_cluster_id = 0

    # failure types that must never merge with each other
    # this guarantees oversteer and understeer become separate clusters
    group_keys = ["failure_code"]

    for _, g in points_df.groupby(group_keys, dropna=False):
        g = g.copy()
        pts = g[["failure_x", "failure_y"]].to_numpy(dtype=float)

        if HAS_SKLEARN:
            model = DBSCAN(eps=eps_m, min_samples=min_samples)
            local_labels = model.fit_predict(pts)
        else:
            local_labels = fallback_distance_clusters(pts, eps_m=eps_m, min_samples=min_samples)

        # remap local cluster ids to global ids, keep noise as -1
        unique_local = sorted([x for x in pd.unique(local_labels) if x != -1])
        remap = {lab: next_cluster_id + i for i, lab in enumerate(unique_local)}

        g["cluster_id"] = [
            remap[x] if x != -1 else -1
            for x in local_labels
        ]

        next_cluster_id += len(unique_local)
        out_parts.append(g)

    out = pd.concat(out_parts, axis=0).sort_index()
    return out


def summarize_spatial_clusters(clustered_df: pd.DataFrame, include_untyped=False) -> pd.DataFrame:
    if clustered_df.empty:
        return pd.DataFrame()

    df = clustered_df.copy()

    if not include_untyped:
        df = df[df["failure_code"] != "X"].copy()

    if df.empty:
        return pd.DataFrame()

    rows = []

    grouped = df.groupby("cluster_id", dropna=False)

    for cluster_id, g in grouped:
        # keep noise points too (cluster_id == -1), but label them nicely
        cluster_name = f"noise_{g.index[0]}" if int(cluster_id) == -1 else f"C{int(cluster_id):02d}"

        rows.append({
            "cluster_id": cluster_name,
            "sensor": mode_or_unknown(g["sensor"]),
            "n_failures": int(len(g)),
            "center_x": float(g["failure_x"].mean()),
            "center_y": float(g["failure_y"].mean()),
            "dominant_failure_type": mode_or_unknown(g["failure_code"]),
            "dominant_family": mode_or_unknown(g["family"]),
            "dominant_phase": mode_or_unknown(g["phase"]),
            "mean_completion_pct": float(g["completion_pct"].mean()),
            "median_completion_pct": float(g["completion_pct"].median()),
            "min_completion_pct": float(g["completion_pct"].min()),
            "max_completion_pct": float(g["completion_pct"].max()),
            "families_present": ", ".join(sorted(g["family"].dropna().astype(str).unique().tolist())),
            "failure_types_present": ", ".join(sorted(g["failure_code"].dropna().astype(str).unique().tolist())),
            "perturbations_present": ", ".join(sorted(g["Perturbation"].dropna().astype(str).unique().tolist())),
            "example_runs": ", ".join(g["bag_name"].astype(str).head(5).tolist()),
        })

    out = pd.DataFrame(rows)

    # put real clusters first, largest first, then noise
    out["is_noise"] = out["cluster_id"].astype(str).str.startswith("noise_")
    out = out.sort_values(
        ["is_noise", "n_failures", "cluster_id"],
        ascending=[True, False, True]
    ).drop(columns=["is_noise"]).reset_index(drop=True)

    return out


def export_spatial_cluster_tables(run_df: pd.DataFrame, sensor_name: str, outdir: Path,
                                  eps_m=18.0, min_samples=2, include_untyped=False):
    points = build_failure_points_table(run_df, sensor_name)
    points_out = outdir / f"{sensor_name}_failure_points.csv"
    points.to_csv(points_out, index=False)
    dprint(f"[DEBUG] Wrote {sensor_name} failure points to {points_out}")

    clustered = assign_spatial_clusters(points, eps_m=eps_m, min_samples=min_samples)
    clustered_out = outdir / f"{sensor_name}_failure_points_clustered.csv"
    clustered.to_csv(clustered_out, index=False)
    dprint(f"[DEBUG] Wrote {sensor_name} clustered failure points to {clustered_out}")

    summary = summarize_spatial_clusters(clustered, include_untyped=include_untyped)
    summary_out = outdir / f"{sensor_name}_spatial_failure_clusters.csv"
    summary.to_csv(summary_out, index=False)
    dprint(f"[DEBUG] Wrote {sensor_name} spatial cluster summary to {summary_out}")

    if not summary.empty:
        dprint(f"[DEBUG] {sensor_name} spatial cluster summary preview:")
        dprint(summary.to_string(index=False))

    return points, clustered, summary
# ---------------------------
# FAILURE TABLE
# ---------------------------
def load_failure_table(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path).copy()
    df["Perturbation"] = df["Perturbation"].astype(str).str.strip()
    df["Intensity"] = pd.to_numeric(df["Intensity"], errors="coerce").astype("Int64")
    if "algorithm" in df.columns:
        df["algorithm"] = df["algorithm"].astype(str).str.strip()
    else:
        df["algorithm"] = ""

    df["FailureCodeNorm"] = df["FailureTypeCode"].apply(normalize_failure_code)

    df = (
        df.sort_values(["Perturbation", "Intensity", "algorithm"])
          .groupby(["Perturbation", "Intensity", "algorithm"], as_index=False)
          .tail(1)
          .copy()
    )

    dprint(f"[DEBUG] Loaded {len(df)} failure rows from {csv_path.name}")
    dprint("[DEBUG] Failure-code counts:")
    dprint(df["FailureCodeNorm"].fillna("None").value_counts(dropna=False).to_string())
    return df


def lookup_failure_code(pert, intensity, algorithm, failure_df):
    pert = str(pert).strip()
    algorithm = str(algorithm).strip()
    intensity = int(float(intensity))

    exact = failure_df[
        (failure_df["Perturbation"] == pert) &
        (failure_df["Intensity"] == intensity) &
        (failure_df["algorithm"] == algorithm)
    ]
    if not exact.empty:
        return exact.iloc[-1]["FailureCodeNorm"]

    fallback = failure_df[
        (failure_df["Perturbation"] == pert) &
        (failure_df["Intensity"] == intensity)
    ]
    if not fallback.empty:
        vals = fallback["FailureCodeNorm"].dropna().tolist()
        return vals[-1] if vals else None

    return None


# ---------------------------
# RUN-LEVEL STATUS INFERENCE
# ---------------------------
def infer_completion_pct(group: pd.DataFrame):
    if "completion_pct" in group.columns:
        vals = pd.to_numeric(group["completion_pct"], errors="coerce").dropna()
        if not vals.empty:
            return float(vals.iloc[-1])

    if {"completed_sectors", "total_sectors"}.issubset(group.columns):
        done = pd.to_numeric(group["completed_sectors"], errors="coerce").dropna()
        total = pd.to_numeric(group["total_sectors"], errors="coerce").dropna()
        if not done.empty and not total.empty and float(total.iloc[-1]) > 0:
            return 100.0 * float(done.iloc[-1]) / float(total.iloc[-1])

    return np.nan


def infer_failed_from_run_signals(group: pd.DataFrame):
    if "completed_run" in group.columns:
        vals = pd.to_numeric(group["completed_run"], errors="coerce").dropna()
        if not vals.empty and float(vals.iloc[-1]) < 1.0:
            return True

    if "fail_segment" in group.columns:
        vals = group["fail_segment"].dropna().astype(str).str.strip().str.lower()
        if not vals.empty and any(v != "success" for v in vals):
            return True

    comp = infer_completion_pct(group)
    if pd.notna(comp) and comp < 99.9:
        return True

    return False


# ---------------------------
# BUILD RUN TABLE
# ---------------------------
def build_run_table(traj_csv: Path, failure_csv: Path, label: str) -> pd.DataFrame:
    traj = pd.read_csv(traj_csv, low_memory=False).copy()
    fail = load_failure_table(failure_csv)

    traj["Perturbation"] = traj["Perturbation"].astype(str).str.strip()
    traj["algorithm"] = traj["algorithm"].astype(str).str.strip()
    traj["bag_name"] = traj["bag_name"].astype(str).str.strip()
    traj["Intensity"] = pd.to_numeric(traj["Intensity"], errors="coerce")
    traj["x_mercator"] = pd.to_numeric(traj["x_mercator"], errors="coerce")
    traj["y_mercator"] = pd.to_numeric(traj["y_mercator"], errors="coerce")
    if "t" in traj.columns:
        traj["t"] = pd.to_numeric(traj["t"], errors="coerce")

    traj = traj.dropna(subset=["Perturbation", "Intensity", "bag_name", "x_mercator", "y_mercator"]).copy()
    traj["Intensity"] = traj["Intensity"].astype(int)

    rows = []
    dropped_short = []

    group_cols = ["bag_name", "Perturbation", "Intensity", "algorithm"]
    for (bag, pert, inten, alg), g in traj.groupby(group_cols, sort=False):
        g = g.copy()
        if "t" in g.columns:
            g = g.sort_values("t")

        xs = g["x_mercator"].to_numpy(dtype=float)
        ys = g["y_mercator"].to_numpy(dtype=float)

        xs, ys, was_trimmed = apply_manual_trim(xs, ys, pert, inten, bag)

        if len(xs) < 1:
            dropped_short.append((bag, pert, inten, alg))
            continue

        annotated_code = lookup_failure_code(pert, inten, alg, fail)
        failed_from_annotation = annotated_code is not None
        failed_from_run_signals = infer_failed_from_run_signals(g)
        failed = failed_from_annotation or failed_from_run_signals

        completion_pct = infer_completion_pct(g)

        failure_code = annotated_code
        if failed and failure_code is None:
            failure_code = "X"

        start_x, start_y = float(xs[0]), float(ys[0])
        end_x, end_y = float(xs[-1]), float(ys[-1])

        rows.append({
            "bag_name": bag,
            "Perturbation": pert,
            "Intensity": int(inten),
            "algorithm": alg,
            "family": extract_family(pert),
            "completion_pct": completion_pct,
            "failed": bool(failed),
            "failed_from_annotation": bool(failed_from_annotation),
            "failed_from_run_signals": bool(failed_from_run_signals),
            "failure_code": failure_code,
            "start_x": start_x,
            "start_y": start_y,
            "end_x": end_x,
            "end_y": end_y,
            "xs": xs,
            "ys": ys,
            "is_nominal": bool(detect_nominal_mask(g).iloc[0]),
        })

    out = pd.DataFrame(rows)

    dprint(f"[DEBUG] Built run table for {label}: {len(out)} runs")
    dprint(f"[DEBUG] Failure-code counts in run table ({label}):")
    if not out.empty:
        dprint(out.loc[out["failed"], "failure_code"].fillna("None").value_counts(dropna=False).to_string())

    if dropped_short:
        dprint(f"[DEBUG] Dropped zero-point runs for {label}: {len(dropped_short)}")

    return out


# ---------------------------
# COLORS
# ---------------------------
def build_family_color_map(families):
    families = sorted(pd.Series(families).dropna().unique().tolist())

    preferred = {
        "A": "#0072B2",  # blue
        "B": "#E69F00",  # orange
        "C": "#D55E00",  # vermillion
        "D": "#CC79A7",  # magenta
        "F": "#009E73",  # green
        "G": "#6F42C1",  # violet
    }

    fallback = ["#0072B2", "#E69F00", "#D55E00", "#CC79A7", "#009E73", "#6F42C1", "#56B4E9"]

    cmap = {}
    used = 0
    for fam in families:
        if fam in preferred:
            cmap[fam] = preferred[fam]
        else:
            cmap[fam] = fallback[used % len(fallback)]
            used += 1
    return cmap


# ---------------------------
# MARKER PLACEMENT
# ---------------------------
def tangent_from_polyline(xs, ys, idx, look=10):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)

    if len(xs) < 2:
        return np.array([1.0, 0.0], dtype=float)

    i0 = max(0, idx - look)
    i1 = min(len(xs) - 1, idx + look)

    dx = xs[i1] - xs[i0]
    dy = ys[i1] - ys[i0]
    n = np.hypot(dx, dy)

    if n < 1e-9:
        return np.array([1.0, 0.0], dtype=float)
    return np.array([dx / n, dy / n], dtype=float)


def left_normal_from_tangent(t):
    return np.array([-t[1], t[0]], dtype=float)


def right_normal_from_tangent(t):
    return np.array([t[1], -t[0]], dtype=float)


def nearest_reference_info(px, py, ref_xm, ref_ym, ref_s, look=10):
    ref_xm = np.asarray(ref_xm, dtype=float)
    ref_ym = np.asarray(ref_ym, dtype=float)

    d2 = (ref_xm - px) ** 2 + (ref_ym - py) ** 2
    idx = int(np.argmin(d2))

    rx = float(ref_xm[idx])
    ry = float(ref_ym[idx])
    s_val = float(ref_s[idx]) if ref_s is not None and len(ref_s) > idx else float(idx)

    t = tangent_from_polyline(ref_xm, ref_ym, idx, look=look)

    dx = px - rx
    dy = py - ry
    signed_side = t[0] * dy - t[1] * dx

    return idx, s_val, rx, ry, t, signed_side


def family_index(family, family_order):
    try:
        return family_order.index(family)
    except ValueError:
        return 0


def type_index(code):
    return {
        "E": 0,
        "O": 1,
        "U": 2,
        "C": 3,
        "R": 4,
    }.get(code, 5)


def choose_failure_side_and_anchor(row, ref_xm, ref_ym, ref_s):
    xs = np.asarray(row["xs"], dtype=float)
    ys = np.asarray(row["ys"], dtype=float)
    code = row["failure_code"]

    if code == "E":
        anchor_x = float(row["start_x"])
        anchor_y = float(row["start_y"])

        _, s_anchor, _, _, t_anchor, _ = nearest_reference_info(
            anchor_x, anchor_y, ref_xm, ref_ym, ref_s, look=10
        )

        if len(xs) >= 2:
            j = min(10, len(xs) - 1)
            _, _, _, _, _, signed_side = nearest_reference_info(
                float(xs[j]), float(ys[j]), ref_xm, ref_ym, ref_s, look=10
            )
            if abs(signed_side) < 0.25:
                side_sign = -1.0
            else:
                side_sign = 1.0 if signed_side >= 0 else -1.0
        else:
            side_sign = -1.0

        return anchor_x, anchor_y, s_anchor, t_anchor, side_sign

    anchor_x = float(row["end_x"])
    anchor_y = float(row["end_y"])

    _, s_anchor, _, _, t_anchor, signed_side = nearest_reference_info(
        anchor_x, anchor_y, ref_xm, ref_ym, ref_s, look=12
    )

    if abs(signed_side) < 0.25 and len(xs) >= 2:
        j = max(0, len(xs) - 5)
        _, _, _, _, _, signed_side = nearest_reference_info(
            float(xs[j]), float(ys[j]), ref_xm, ref_ym, ref_s, look=12
        )

    side_sign = 1.0 if signed_side >= 0 else -1.0
    return anchor_x, anchor_y, s_anchor, t_anchor, side_sign


def compute_failure_marker_position(row, family_order, ref_xm, ref_ym, ref_s, occupancy):
    anchor_x, anchor_y, s_anchor, t, side_sign = choose_failure_side_and_anchor(
        row, ref_xm, ref_ym, ref_s
    )

    n = left_normal_from_tangent(t) if side_sign >= 0 else right_normal_from_tangent(t)

    fam_i = family_index(row["family"], family_order)
    inten = int(row["Intensity"])
    typ_i = type_index(row["failure_code"])
    code = row["failure_code"]

    bin_id = int(np.round(s_anchor / 6.0))
    side_key = 1 if side_sign >= 0 else -1
    key = (bin_id, side_key)
    stack_i = occupancy.get(key, 0)
    occupancy[key] = stack_i + 1

    if code == "E":
        lateral = 10.0 + 2.4 * stack_i + 0.8 * fam_i
        along = -5.0 + 1.6 * ((stack_i % 5) - 2) + 1.1 * inten
    else:
        lateral = 6.0 + 2.1 * stack_i + 0.6 * fam_i
        along = -2.5 + 1.2 * ((stack_i % 5) - 2) + 0.9 * inten + 0.4 * typ_i

    mx = anchor_x + lateral * n[0] + along * t[0]
    my = anchor_y + lateral * n[1] + along * t[1]

    return anchor_x, anchor_y, mx, my


def failure_marker_style(code):
    if code == "O":
        return {"marker": "^", "label": "Oversteer"}
    if code == "U":
        return {"marker": "v", "label": "Understeer"}
    if code == "C":
        return {"marker": "*", "label": "Collision"}
    if code == "E":
        return {"marker": "X", "label": "Erratic start"}
    if code == "R":
        return {"marker": "$R$", "label": "Road departure"}
    if code == "X":
        return {"marker": "X", "label": "Untyped failure"}
    return {"marker": "o", "label": "Unknown"}


# ---------------------------
# BASEMAP SHIFT / ROTATION
# ---------------------------
def transform_last_basemap_image(ax, dx=0.0, dy=0.0, angle_deg=0.0):
    if len(ax.images) == 0:
        dprint("[DEBUG] No raster image found on axes, cannot transform basemap.")
        return

    img = ax.images[-1]
    extent = img.get_extent()

    shifted_extent = (
        extent[0] + dx,
        extent[1] + dx,
        extent[2] + dy,
        extent[3] + dy,
    )
    img.set_extent(shifted_extent)

    if angle_deg != 0.0:
        cx0 = 0.5 * (shifted_extent[0] + shifted_extent[1])
        cy0 = 0.5 * (shifted_extent[2] + shifted_extent[3])
        img.set_transform(
            Affine2D().rotate_deg_around(cx0, cy0, angle_deg) + ax.transData
        )

    dprint(
        f"[DEBUG] Transformed basemap image: shift=({dx}, {dy}), rot={angle_deg} deg"
    )


# ---------------------------
# NOMINAL GEOMETRY
# ---------------------------
def build_nominal_geometry(run_df: pd.DataFrame):
    nom = run_df[run_df["is_nominal"]].copy()
    if nom.empty:
        return None

    primary = nom.iloc[0]
    ref_xm = np.asarray(primary["xs"], dtype=float)
    ref_ym = np.asarray(primary["ys"], dtype=float)
    ref_s = cumulative_distance(ref_xm, ref_ym)

    idx_back = min(10, len(ref_xm) - 1)
    dx = ref_xm[-1] - ref_xm[-idx_back]
    dy = ref_ym[-1] - ref_ym[-idx_back]
    auto_angle_deg = np.degrees(np.arctan2(dy, dx))

    shift_back_m = (END_BOX_LENGTH_M / 2) - 10
    center_x = ref_xm[-1] - shift_back_m * np.cos(np.radians(auto_angle_deg))
    center_y = ref_ym[-1] - shift_back_m * np.sin(np.radians(auto_angle_deg))

    valid_area = None
    if HAS_GEO:
        lines = []
        for _, row in nom.iterrows():
            xs = np.asarray(row["xs"], dtype=float)
            ys = np.asarray(row["ys"], dtype=float)
            if len(xs) >= 2:
                lines.append(LineString(np.c_[xs, ys]))
        if lines:
            merged_lines = unary_union(lines)
            valid_area = merged_lines.buffer(
                VALID_AREA_BUFFER_EXPAND, cap_style=1, join_style=1
            ).buffer(
                -VALID_AREA_BUFFER_SHRINK, cap_style=1, join_style=1
            )

    return {
        "valid_area": valid_area,
        "ref_xm": ref_xm,
        "ref_ym": ref_ym,
        "ref_s": ref_s,
        "end_center_x": center_x,
        "end_center_y": center_y,
        "end_box_angle_deg": auto_angle_deg,
    }


# ---------------------------
# DECORATION
# ---------------------------
def add_start_end_boxes(ax, geom):
    start_cx = geom["ref_xm"][0]
    start_cy = geom["ref_ym"][0]

    start_box = patches.Rectangle(
        (-START_BOX_WIDTH_M / 2, -START_BOX_HEIGHT_M / 2),
        START_BOX_WIDTH_M,
        START_BOX_HEIGHT_M,
        facecolor="#42A5F5",
        edgecolor="#1565C0",
        linewidth=1.5,
        linestyle="--",
        alpha=0.25,
        zorder=1.2,
    )
    start_box.set_transform(
        Affine2D().rotate_deg(START_BOX_ANGLE_DEG).translate(start_cx, start_cy) + ax.transData
    )
    ax.add_patch(start_box)

    end_box = patches.Rectangle(
        (-END_BOX_LENGTH_M / 2, -END_BOX_WIDTH_M / 2),
        END_BOX_LENGTH_M,
        END_BOX_WIDTH_M,
        facecolor="#EF5350",
        edgecolor="#C62828",
        linewidth=1.5,
        linestyle="--",
        alpha=0.25,
        zorder=1.2,
    )
    end_box.set_transform(
        Affine2D().rotate_deg(geom["end_box_angle_deg"]).translate(
            geom["end_center_x"], geom["end_center_y"]
        ) + ax.transData
    )
    ax.add_patch(end_box)


def add_scale_bar(ax, xmin, xmax, ymin, ymax, scale_length=50.0):
    bar_start_x = xmax - ((xmax - xmin) * 0.05) - scale_length
    bar_y = ymin + ((ymax - ymin) * 0.05)
    tick_h = (ymax - ymin) * 0.015

    ax.plot([bar_start_x, bar_start_x + scale_length], [bar_y, bar_y],
            color="black", linewidth=3.5, zorder=10, solid_capstyle="butt")
    ax.plot([bar_start_x, bar_start_x], [bar_y - tick_h, bar_y + tick_h],
            color="black", linewidth=2, zorder=10)
    ax.plot([bar_start_x + scale_length, bar_start_x + scale_length], [bar_y - tick_h, bar_y + tick_h],
            color="black", linewidth=2, zorder=10)
    ax.text(bar_start_x + (scale_length / 2), bar_y + (tick_h * 1.5), f"{int(scale_length)} m",
            ha="center", va="bottom", fontsize=11, fontweight="bold", color="black", zorder=10)


# ---------------------------
# EXPORT TABLE
# ---------------------------
def export_run_status_table(run_df: pd.DataFrame, out_csv: Path, label: str):
    out = run_df.copy()

    out["status"] = np.where(
        out["is_nominal"],
        "nominal",
        np.where(out["failed"], "failure", "success")
    )

    printable = out[[
        "bag_name",
        "Perturbation",
        "family",
        "algorithm",
        "Intensity",
        "status",
        "failed",
        "failed_from_annotation",
        "failed_from_run_signals",
        "failure_code",
        "completion_pct",
        "start_x",
        "start_y",
        "end_x",
        "end_y",
    ]].copy()

    printable = printable.sort_values(
        ["Perturbation", "Intensity", "bag_name"],
        ascending=[True, True, True]
    ).reset_index(drop=True)

    printable.to_csv(out_csv, index=False)

    dprint(f"[DEBUG] Wrote {label} run-status table to {out_csv}")
    dprint(f"[DEBUG] {label} run-status preview:")
    dprint(printable.to_string(index=False))

    return printable
def infer_sensor_name_from_title(title: str) -> str:
    t = str(title).lower()
    if "lidar" in t:
        return "lidar"
    return "camera"


def add_cluster_labels_to_map(ax, cluster_summary: pd.DataFrame):
    """
    Draw cluster IDs on the map as:
      - a small black circle
      - a black numeric label next to it
    Only real clusters C00, C01, ... are shown; noise points are skipped.
    """
    if cluster_summary is None or cluster_summary.empty:
        return

    real = cluster_summary[
        cluster_summary["cluster_id"].astype(str).str.match(r"^C\d+$", na=False)
    ].copy()

    if real.empty:
        return

    real = real.sort_values("cluster_id").reset_index(drop=True)

    for _, crow in cluster_summary.iterrows():
        cx = crow["center_x"]
        cy = crow["center_y"]

        circ = patches.Circle(
            (cx, cy),
            radius=8.0,
            facecolor="black",
            edgecolor="white",
            linewidth=0.8,
            alpha=0.15,
            zorder=6,
        )
        ax.add_patch(circ)

    # ---------------------------
# PLOTTING
# ---------------------------
def build_cluster_plot_circles(clustered_points_df, cluster_summary_df, q=0.95, min_radius=4.0, pad=2.0):
    """
    Returns a copy of cluster_summary_df with a plot_radius column derived
    from the actual spatial spread of each cluster.
    """
    if cluster_summary_df.empty:
        out = cluster_summary_df.copy()
        out["plot_radius"] = pd.Series(dtype=float)
        return out

    out = cluster_summary_df.copy()
    radii = []

    for _, crow in out.iterrows():
        cid = crow["cluster_id"]

        # skip noise if you do not want circles for singleton noise points
        g = clustered_points_df[clustered_points_df["cluster_id"] == cid].copy()

        # if your summary uses strings like C00/C01, map back to numeric ids
        if g.empty and isinstance(cid, str) and cid.startswith("C"):
            try:
                raw_id = int(cid[1:])
                g = clustered_points_df[clustered_points_df["cluster_id"] == raw_id].copy()
            except Exception:
                pass

        if g.empty and isinstance(cid, str) and cid.startswith("noise_"):
            # noise point: very small circle
            radii.append(min_radius)
            continue

        if g.empty:
            radii.append(min_radius)
            continue

        cx = float(crow["center_x"])
        cy = float(crow["center_y"])

        d = np.hypot(g["failure_x"].to_numpy() - cx, g["failure_y"].to_numpy() - cy)

        if len(d) == 0:
            r = min_radius
        elif len(d) == 1:
            r = min_radius
        else:
            r = max(min_radius, float(np.quantile(d, q)) + pad)

        radii.append(r)

    out["plot_radius"] = radii
    return out

def plot_family_failure_map(
    run_df: pd.DataFrame,
    title: str,
    outpath: Path,
    sensor_name: str = None,
    cluster_summary_df: pd.DataFrame = None,
    basemap_shift_x=0.0,
    basemap_shift_y=0.0,
    basemap_rot_deg=0.0,
):
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.subplots_adjust(right=0.78)
    ax.set_facecolor("white")

    geom = build_nominal_geometry(run_df)

    all_x = []
    all_y = []
    for _, row in run_df.iterrows():
        all_x.extend(row["xs"])
        all_y.extend(row["ys"])

    xmin, xmax = np.nanmin(all_x) - BUFFER_M, np.nanmax(all_x) + BUFFER_M
    ymin, ymax = np.nanmin(all_y) - BUFFER_M, np.nanmax(all_y) + BUFFER_M
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    dprint(f"[DEBUG] Plotting {title}")
    dprint(f"[DEBUG] contextily available: {HAS_CONTEXTILY}")
    dprint(f"[DEBUG] geopandas available: {HAS_GEO}")

    if USE_BASEMAP and HAS_CONTEXTILY:
        try:
            cx.add_basemap(
                ax,
                source=cx.providers.CartoDB.VoyagerNoLabels,
                crs="EPSG:3857",
                zoom=BASEMAP_ZOOM,
                attribution=False,
                reset_extent=False,
                zorder=0,
            )

            if basemap_shift_x != 0.0 or basemap_shift_y != 0.0 or basemap_rot_deg != 0.0:
                transform_last_basemap_image(
                    ax,
                    dx=basemap_shift_x,
                    dy=basemap_shift_y,
                    angle_deg=basemap_rot_deg,
                )

            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            dprint(
                f"[DEBUG] No-label basemap added for {title}"
                f" with shift=({basemap_shift_x}, {basemap_shift_y}), rot={basemap_rot_deg}"
            )
        except Exception as e:
            dprint(f"[DEBUG] Basemap failed for {title}: {e}")
    else:
        dprint(f"[DEBUG] No basemap possible for {title}")

    if geom is not None and HAS_GEO and geom["valid_area"] is not None:
        gpd.GeoSeries([geom["valid_area"]]).plot(
            ax=ax,
            facecolor="#2E7D32",
            alpha=0.08,
            edgecolor="#2E7D32",
            linewidth=0.8,
            linestyle="--",
            zorder=1.0,
        )

    if geom is not None:
        add_start_end_boxes(ax, geom)

    # nominal in black
    nom = run_df[run_df["is_nominal"]].copy()
    for _, row in nom.iterrows():
        ax.plot(
            row["xs"], row["ys"],
            color="#111111",
            linewidth=1.3,
            alpha=0.60,
            zorder=1.5
        )

    pert_runs = run_df[~run_df["is_nominal"]].copy()
    success_df = pert_runs[~pert_runs["failed"]].copy()
    fail_df = pert_runs[pert_runs["failed"]].copy()

    families = pert_runs["family"].dropna().unique().tolist()
    family_colors = build_family_color_map(families)
    family_order = sorted(family_colors.keys())

    ref_xm = geom["ref_xm"] if geom is not None else None
    ref_ym = geom["ref_ym"] if geom is not None else None
    ref_s = geom["ref_s"] if geom is not None else None

    # successful runs: family color, endpoint exactly at true end
    for _, row in success_df.iterrows():
        color = family_colors.get(row["family"], "black")

        if len(row["xs"]) >= 2:
            ax.plot(
                row["xs"], row["ys"],
                color=color,
                linewidth=0.95,
                alpha=0.18,
                zorder=2.0,
            )

        ax.plot(
            row["end_x"], row["end_y"],
            linestyle="None",
            marker="o",
            markersize=3.2,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.9,
            alpha=0.98,
            zorder=3.2,
        )

    # failing trajectories
    for _, row in fail_df.iterrows():
        color = family_colors.get(row["family"], "black")
        if len(row["xs"]) >= 2:
            ax.plot(
                row["xs"], row["ys"],
                color=color,
                linewidth=1.45,
                alpha=0.40,
                zorder=2.7,
            )

    plot_fail_df = fail_df[fail_df["failure_code"] != "X"].copy()

    dprint(f"[DEBUG] Failure types present in plotted failing runs for {title}:")
    if not plot_fail_df.empty:
        dprint(plot_fail_df["failure_code"].fillna("None").value_counts(dropna=False).to_string())

    e_count = 0
    r_count = 0
    occupancy = {}

    for _, row in plot_fail_df.iterrows():
        code = row["failure_code"]
        style = failure_marker_style(code)
        color = family_colors.get(row["family"], "black")

        ax_x, ax_y, mx, my = compute_failure_marker_position(
            row, family_order, ref_xm, ref_ym, ref_s, occupancy
        )

        ax.plot(
            [ax_x, mx], [ax_y, my],
            color=color,
            linewidth=0.75,
            alpha=0.70,
            zorder=3.0,
        )

        if code == "E":
            e_count += 1
        if code == "R":
            r_count += 1

        marker_size = {
            "C": 10.5,
            "E": 8.5,
            "O": 7.8,
            "U": 7.8,
            "R": 8.8,
        }.get(code, 7.8)

        ax.plot(
            mx, my,
            linestyle="None",
            marker=style["marker"],
            markersize=marker_size,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=1.0,
            alpha=1.0,
            zorder=5.0,
            clip_on=False,
        )

    dprint(f"[DEBUG] Erratic-start markers plotted for {title}: {e_count}")
    dprint(f"[DEBUG] Road-departure markers plotted for {title}: {r_count}")

    # ----------------------------------
    # semi-transparent spatial cluster circles
    # ----------------------------------
    if cluster_summary_df is not None and not cluster_summary_df.empty:
        for _, crow in cluster_summary_df.iterrows():
            cid = str(crow["cluster_id"])

            # skip noise singletons if desired
            if cid.startswith("noise_"):
                continue

            if "plot_radius" not in crow or pd.isna(crow["plot_radius"]):
                continue

            circ = patches.Circle(
                (float(crow["center_x"]), float(crow["center_y"])),
                radius=float(crow["plot_radius"]),
                facecolor="black",
                edgecolor="black",
                linewidth=0.8,
                alpha=0.12,
                zorder=4.4,
            )
            ax.add_patch(circ)

    add_scale_bar(ax, xmin, xmax, ymin, ymax, scale_length=50.0)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)

    family_handles = [
        Line2D([0], [0], color=family_colors[f], lw=2.5, label=f)
        for f in sorted(family_colors)
    ]

    status_handles = [
        Line2D([0], [0], color="#111111", lw=2, label="Nominal"),
        Line2D(
            [0], [0],
            color="black", lw=1.0,
            marker="o", markersize=5,
            markerfacecolor="white", markeredgecolor="black",
            label="Successful perturbation run"
        ),
    ]

    failure_handles = [
        Line2D([0], [0], marker="^", color="black", lw=0, markersize=7, label="Oversteer"),
        Line2D([0], [0], marker="v", color="black", lw=0, markersize=7, label="Understeer"),
        Line2D([0], [0], marker="*", color="black", lw=0, markersize=8, label="Collision"),
        Line2D([0], [0], marker="X", color="black", lw=0, markersize=7, label="Erratic start"),
        Line2D([0], [0], marker="$R$", color="black", lw=0, markersize=8, label="Road departure"),
    ]

    leg1 = ax.legend(
        handles=family_handles, title="Perturbation family",
        loc="upper left", bbox_to_anchor=(1.01, 1.00),
        frameon=True, fontsize=9, title_fontsize=10
    )
    ax.add_artist(leg1)

    leg2 = ax.legend(
        handles=status_handles, title="Run type",
        loc="upper left", bbox_to_anchor=(1.01, 0.56),
        frameon=True, fontsize=9, title_fontsize=10
    )
    ax.add_artist(leg2)

    ax.legend(
        handles=failure_handles, title="Failure type",
        loc="upper left", bbox_to_anchor=(1.01, 0.28),
        frameon=True, fontsize=9, title_fontsize=10
    )

    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    fig.savefig(outpath.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    dprint(f"[DEBUG] Saved {outpath}")


# ---------------------------
# MAIN
# ---------------------------
def main():
    camera_runs = build_run_table(CAMERA_TRAJ_CSV, CAMERA_FAILURE_CSV, "camera")
    lidar_runs = build_run_table(LIDAR_TRAJ_CSV, LIDAR_FAILURE_CSV, "lidar")

    export_run_status_table(
        camera_runs,
        OUTDIR / "camera_run_status.csv",
        "camera"
    )
    export_run_status_table(
        lidar_runs,
        OUTDIR / "lidar_run_status.csv",
        "lidar"
    )

    camera_points, camera_clustered_points, camera_cluster_summary = export_spatial_cluster_tables(
        camera_runs,
        sensor_name="camera",
        outdir=OUTDIR,
        eps_m=18.0,
        min_samples=2,
        include_untyped=False,
    )

    lidar_points, lidar_clustered_points, lidar_cluster_summary = export_spatial_cluster_tables(
        lidar_runs,
        sensor_name="lidar",
        outdir=OUTDIR,
        eps_m=18.0,
        min_samples=2,
        include_untyped=False,
    )

    camera_cluster_summary = build_cluster_plot_circles(
        camera_clustered_points,
        camera_cluster_summary,
        q=0.95,
        min_radius=5.0,
        pad=2.0,
    )

    lidar_cluster_summary = build_cluster_plot_circles(
        lidar_clustered_points,
        lidar_cluster_summary,
        q=0.95,
        min_radius=5.0,
        pad=2.0,
    )

    plot_family_failure_map(
        camera_runs,
        title="Camera RQ3 failures by perturbation family",
        outpath=OUTDIR / "camera_family_failure_map.pdf",
        sensor_name="camera",
        cluster_summary_df=camera_cluster_summary,
        basemap_shift_x=0.0,
        basemap_shift_y=0.0,
        basemap_rot_deg=0.0,
    )

    plot_family_failure_map(
        lidar_runs,
        title="LiDAR RQ3 failures by perturbation family",
        outpath=OUTDIR / "lidar_family_failure_map.pdf",
        sensor_name="lidar",
        cluster_summary_df=lidar_cluster_summary,
        basemap_shift_x=LIDAR_BASEMAP_SHIFT_X_M,
        basemap_shift_y=LIDAR_BASEMAP_SHIFT_Y_M,
        basemap_rot_deg=LIDAR_BASEMAP_ROT_DEG,
    )


if __name__ == "__main__":
    main()