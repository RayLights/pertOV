import math
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from pyproj import Transformer
from rosbags.highlevel import AnyReader

# ------------------- USER SETTINGS -------------------

BAGS_DIR = Path("data/rq3/RQ3_CAMERA_perturbation_tests")
OUTPUT_CSV = Path("On-vehicle/rq3/generated_data/RQ3_CAMERA_trajectories_export.csv")
REFERENCE_PREFIX = "nominal"

NOMINAL_TRIM_START_SEC = 12
NOMINAL_TRIM_END_SEC   = 37

MAP_SHIFT_X = -4.0
MAP_SHIFT_Y = 9

# --- Track Segmentation & Success Settings ---
SEGMENT_LENGTH_M = 5.0

# END box (success box)
END_BOX_LENGTH_M = 40.0
END_BOX_WIDTH_M = 15.0

# START box (gate at the beginning)
START_BOX_LENGTH_M = 40.0
START_BOX_WIDTH_M = 15.0

# Shift start box forward along nominal start heading (meters)
START_BOX_SHIFT_FWD_M = 10.0

# --- Debug plotting ---
PLOT_DEBUG = True
PLOTS_DIR = Path("debug_plots")
PLOT_PADDING_M = 80.0

odom_topic = "/odom"
steering_topic = "/vehicle/steering_pct"

LAT0 = 48.17552100
LON0 = 11.59523900
ODOM0_X = 692925.990
ODOM0_Y = 5339070.997
YAW_OFFSET = -0.04000000

try:
    from geographiclib.geodesic import Geodesic
    _USE_GEODESIC = True
except Exception:
    Geodesic = None
    _USE_GEODESIC = False


# ------------------- GEO MATH -------------------
def enu_to_latlon(dx_m, dy_m, lat_ref, lon_ref):
    if _USE_GEODESIC:
        dist = float(math.hypot(dx_m, dy_m))
        azi_deg = math.degrees(math.atan2(dx_m, dy_m))
        g = Geodesic.WGS84.Direct(lat_ref, lon_ref, azi_deg, dist)
        return g["lat2"], g["lon2"]
    lat_ref_rad = math.radians(lat_ref)
    m_per_deg_lat = 111132.92 - 559.82 * math.cos(2 * lat_ref_rad) + 1.175 * math.cos(4 * lat_ref_rad)
    m_per_deg_lon = 111412.84 * math.cos(lat_ref_rad) - 93.5 * math.cos(3 * lat_ref_rad)
    dlat_deg = dy_m / m_per_deg_lat
    dlon_deg = dx_m / m_per_deg_lon
    return lat_ref + dlat_deg, lon_ref + dlon_deg


def odom_xy_to_wgs84_vec(x_arr: np.ndarray, y_arr: np.ndarray):
    dx = x_arr.astype(float) - ODOM0_X
    dy = y_arr.astype(float) - ODOM0_Y
    c, s = math.cos(YAW_OFFSET), math.sin(YAW_OFFSET)
    dx_e = c * dx - s * dy
    dy_n = s * dx + c * dy
    lat = np.empty_like(dx_e, dtype=float)
    lon = np.empty_like(dy_n, dtype=float)
    for i in range(dx_e.size):
        lat[i], lon[i] = enu_to_latlon(dx_e[i], dy_n[i], LAT0, LON0)
    return lat, lon


def odom_xy_to_mercator(x, y):
    lat, lon = odom_xy_to_wgs84_vec(x, y)
    tf = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    xm, ym = tf.transform(lon.astype(float), lat.astype(float))
    return np.asarray(xm, dtype=float), np.asarray(ym, dtype=float)


# ------------------- BAG READING -------------------
def read_bag_odom_xy(bag_path: Path):
    odoms = []
    with AnyReader([bag_path]) as reader:
        conns = {c.topic: [c] for c in reader.connections}
        if odom_topic not in conns:
            return np.array([]), np.array([]), np.array([])
        for connection, ts, raw in reader.messages(connections=conns[odom_topic]):
            m = reader.deserialize(raw, connection.msgtype)
            odoms.append((ts * 1e-9, float(m.pose.pose.position.x), float(m.pose.pose.position.y)))
    odoms.sort(key=lambda r: r[0])
    if not odoms:
        return np.array([]), np.array([]), np.array([])
    t0 = odoms[0][0]
    return (
        np.array([r[0] - t0 for r in odoms], dtype=float),
        np.array([r[1] for r in odoms], dtype=float),
        np.array([r[2] for r in odoms], dtype=float),
    )


def read_bag_steering(bag_path: Path):
    samples = []
    with AnyReader([bag_path]) as reader:
        conns = {c.topic: [c] for c in reader.connections}
        if steering_topic not in conns:
            return np.array([]), np.array([])
        for connection, ts, raw in reader.messages(connections=conns[steering_topic]):
            msg = reader.deserialize(raw, connection.msgtype)
            val = getattr(msg, "data", getattr(msg, "value", None))
            if val is not None:
                samples.append((ts * 1e-9, float(val)))
    samples.sort(key=lambda r: r[0])
    if not samples:
        return np.array([]), np.array([])
    t0 = samples[0][0]
    return np.array([r[0] - t0 for r in samples], dtype=float), np.array([r[1] for r in samples], dtype=float)


# ------------------- METRICS -------------------
def nn_distances(query_xy: np.ndarray, ref_xy: np.ndarray) -> np.ndarray:
    if query_xy.size == 0 or ref_xy.size == 0:
        return np.array([], dtype=float)

    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(ref_xy)
        dists, _ = tree.query(query_xy, k=1)
        return np.asarray(dists, dtype=float)
    except Exception:
        out = np.empty(query_xy.shape[0], dtype=float)
        for i, p in enumerate(query_xy):
            diff = ref_xy - p
            out[i] = np.sqrt(np.min(np.sum(diff * diff, axis=1)))
        return out


def discrete_frechet(P: np.ndarray, Q: np.ndarray) -> float:
    if P is None or Q is None or P.shape[0] == 0 or Q.shape[0] == 0:
        return float("nan")
    n, m = P.shape[0], Q.shape[0]
    ca = np.full((n, m), -1.0, dtype=float)
    for i in range(n):
        for j in range(m):
            d = float(math.hypot(P[i, 0] - Q[j, 0], P[i, 1] - Q[j, 1]))
            if i == 0 and j == 0:
                ca[i, j] = d
            elif i > 0 and j == 0:
                ca[i, j] = max(ca[i - 1, 0], d)
            elif i == 0 and j > 0:
                ca[i, j] = max(ca[0, j - 1], d)
            else:
                ca[i, j] = max(min(ca[i - 1, j], ca[i - 1, j - 1], ca[i, j - 1]), d)
    return float(ca[n - 1, m - 1])


def closest_point_on_polyline(P: np.ndarray, poly: np.ndarray):
    if poly is None or poly.shape[0] < 2:
        return (np.array([np.nan, np.nan]), -1, np.nan, float("nan"))
    best_d2, best_xy, best_i, best_t = float("inf"), None, -1, 0.0
    for i in range(poly.shape[0] - 1):
        A, B = poly[i], poly[i + 1]
        AB = B - A
        ab2 = float(AB[0] ** 2 + AB[1] ** 2)
        if ab2 <= 1e-12:
            Q, t = A, 0.0
        else:
            AP = P - A
            t = float((AP[0] * AB[0] + AP[1] * AB[1]) / ab2)
            t = max(0.0, min(1.0, t))
            Q = A + t * AB
        d2 = float((P[0] - Q[0]) ** 2 + (P[1] - Q[1]) ** 2)
        if d2 < best_d2:
            best_d2, best_xy, best_i, best_t = d2, Q, i, t
    return np.asarray(best_xy, dtype=float), int(best_i), float(best_t), float(math.sqrt(best_d2))


def polyline_length(xy: np.ndarray) -> float:
    if xy is None or xy.shape[0] < 2:
        return 0.0
    d = np.diff(xy, axis=0)
    return float(np.sum(np.hypot(d[:, 0], d[:, 1])))


# ------------------- BOX / GATE HELPERS -------------------
def build_oriented_box(center_xy, angle_rad, length_m, width_m):
    cx, cy = float(center_xy[0]), float(center_xy[1])
    hl = float(length_m) / 2.0
    hw = float(width_m) / 2.0
    c, s = math.cos(angle_rad), math.sin(angle_rad)

    local = np.array([
        [+hl, +hw],
        [+hl, -hw],
        [-hl, -hw],
        [-hl, +hw],
    ], dtype=float)

    R = np.array([[c, -s], [s, c]], dtype=float)
    corners = local @ R.T
    corners[:, 0] += cx
    corners[:, 1] += cy
    return corners


def points_inside_oriented_box(xy: np.ndarray, center_xy, angle_rad, length_m, width_m) -> np.ndarray:
    cx, cy = float(center_xy[0]), float(center_xy[1])
    hl = float(length_m) / 2.0
    hw = float(width_m) / 2.0

    tx = xy[:, 0] - cx
    ty = xy[:, 1] - cy

    c = math.cos(-angle_rad)
    s = math.sin(-angle_rad)
    rx = tx * c - ty * s
    ry = tx * s + ty * c

    return (np.abs(rx) <= hl) & (np.abs(ry) <= hw)


def last_true_index(mask: np.ndarray):
    idx = np.where(mask)[0]
    return int(idx[-1]) if idx.size > 0 else None


def first_true_index_after(mask: np.ndarray, after_idx: int):
    idx = np.where(mask & (np.arange(mask.size) > after_idx))[0]
    return int(idx[0]) if idx.size > 0 else None


def closest_nominal_vertex_index_after(ref_xy: np.ndarray, start_after_idx: int, point_xy: np.ndarray) -> int:
    i0 = int(max(0, start_after_idx + 1))
    if i0 >= ref_xy.shape[0]:
        return ref_xy.shape[0] - 1
    sub = ref_xy[i0:]
    d2 = (sub[:, 0] - point_xy[0]) ** 2 + (sub[:, 1] - point_xy[1]) ** 2
    j = int(np.argmin(d2))
    return i0 + j


# ------------------- DEBUG PLOT -------------------
def save_debug_plot(
    bag_name: str,
    ref_all: np.ndarray,
    ref_used: np.ndarray,
    traj_all: np.ndarray,
    traj_used: np.ndarray,
    start_box_corners: np.ndarray,
    end_box_corners: np.ndarray,
    extra_title: str
):
    if not PLOT_DEBUG:
        return
    if ref_all is None or ref_all.shape[0] < 2 or traj_all is None or traj_all.shape[0] < 2:
        return

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(111)

    ax.plot(ref_all[:, 0], ref_all[:, 1], linewidth=1, alpha=0.25, label="nominal (full)")
    if ref_used is not None and ref_used.shape[0] >= 2:
        ax.plot(ref_used[:, 0], ref_used[:, 1], linewidth=2.5, label=f"nominal (used) n={ref_used.shape[0]}")

    ax.plot(traj_all[:, 0], traj_all[:, 1], linewidth=1.5, alpha=0.30, label="traj (full)")
    if traj_used is not None and traj_used.shape[0] >= 2:
        ax.plot(traj_used[:, 0], traj_used[:, 1], linewidth=2.5, label=f"traj (used) n={traj_used.shape[0]}")

    if start_box_corners is not None and start_box_corners.shape[0] == 4:
        sb = np.vstack([start_box_corners, start_box_corners[0]])
        ax.plot(sb[:, 0], sb[:, 1], linewidth=2, label="START box")
    if end_box_corners is not None and end_box_corners.shape[0] == 4:
        eb = np.vstack([end_box_corners, end_box_corners[0]])
        ax.plot(eb[:, 0], eb[:, 1], linewidth=2, label="END box")

    xs, ys = [], []
    if traj_used is not None and traj_used.shape[0] >= 2:
        xs.append(traj_used[:, 0]); ys.append(traj_used[:, 1])
    else:
        xs.append(traj_all[:, 0]); ys.append(traj_all[:, 1])
    if ref_used is not None and ref_used.shape[0] >= 2:
        xs.append(ref_used[:, 0]); ys.append(ref_used[:, 1])
    X = np.concatenate(xs); Y = np.concatenate(ys)
    ax.set_xlim(float(X.min() - PLOT_PADDING_M), float(X.max() + PLOT_PADDING_M))
    ax.set_ylim(float(Y.min() - PLOT_PADDING_M), float(Y.max() + PLOT_PADDING_M))

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.set_title(f"{bag_name} | {extra_title}")
    ax.legend(loc="best", fontsize=8)

    out = PLOTS_DIR / f"{bag_name}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ------------------- MAIN -------------------
def main():
    bags = sorted(BAGS_DIR.rglob("*.bag"))
    if not bags:
        raise FileNotFoundError("No .bag files found.")

    ref_bag = next(
        (b for b in bags if b.name.startswith(REFERENCE_PREFIX) and ("int_0" in b.name or REFERENCE_PREFIX in b.name)),
        None,
    )
    if ref_bag is None:
        raise RuntimeError("Could not find nominal bag (REFERENCE_PREFIX).")

    other_bags = [b for b in bags if b != ref_bag]

    # ---- Load nominal first ----
    ref_t, ref_x, ref_y = read_bag_odom_xy(ref_bag)
    ref_steer_t, ref_steer_v = read_bag_steering(ref_bag)

    if ref_t.size == 0:
        raise RuntimeError("Nominal bag has no odom samples.")

    ref_xm, ref_ym = odom_xy_to_mercator(ref_x, ref_y)
    ref_xm += MAP_SHIFT_X
    ref_ym += MAP_SHIFT_Y

    odom_mask = (ref_t >= NOMINAL_TRIM_START_SEC) & (ref_t <= ref_t[-1] - NOMINAL_TRIM_END_SEC)
    ref_t = ref_t[odom_mask]
    ref_xm = ref_xm[odom_mask]
    ref_ym = ref_ym[odom_mask]
    if ref_t.size == 0:
        raise RuntimeError("Nominal became empty after trimming.")

    # time shift only for CSV plotting; not used in comparisons
    ref_t = ref_t - ref_t[0]
    ref_steer = np.interp(ref_t, ref_steer_t, ref_steer_v) if ref_steer_t.size > 0 else np.zeros_like(ref_t)

    ref_xy_all = np.column_stack([ref_xm, ref_ym])

    # for failure segment labeling
    diffs = np.diff(ref_xy_all, axis=0)
    dists = np.hypot(diffs[:, 0], diffs[:, 1])
    ref_cum_dists = np.concatenate(([0.0], np.cumsum(dists)))

    # ---- Build START and END boxes from nominal headings ----
    idx_fwd = min(10, ref_xy_all.shape[0] - 1)
    dx0 = ref_xy_all[idx_fwd, 0] - ref_xy_all[0, 0]
    dy0 = ref_xy_all[idx_fwd, 1] - ref_xy_all[0, 1]
    start_angle = math.atan2(dy0, dx0)

    start_center = np.array([
        ref_xy_all[0, 0] + START_BOX_SHIFT_FWD_M * math.cos(start_angle),
        ref_xy_all[0, 1] + START_BOX_SHIFT_FWD_M * math.sin(start_angle),
    ], dtype=float)

    idx_back = min(10, ref_xy_all.shape[0] - 1)
    dx1 = ref_xy_all[-1, 0] - ref_xy_all[-idx_back, 0]
    dy1 = ref_xy_all[-1, 1] - ref_xy_all[-idx_back, 1]
    end_angle = math.atan2(dy1, dx1)

    shift_back_m = (END_BOX_LENGTH_M / 2.0) - 10.0
    end_center = np.array([
        ref_xy_all[-1, 0] - shift_back_m * math.cos(end_angle),
        ref_xy_all[-1, 1] - shift_back_m * math.sin(end_angle),
    ], dtype=float)

    start_box_corners = build_oriented_box(start_center, start_angle, START_BOX_LENGTH_M, START_BOX_WIDTH_M)
    end_box_corners = build_oriented_box(end_center, end_angle, END_BOX_LENGTH_M, END_BOX_WIDTH_M)

    # ---- Nominal cuts ----
    nom_in_start = points_inside_oriented_box(ref_xy_all, start_center, start_angle, START_BOX_LENGTH_M, START_BOX_WIDTH_M)
    nom_in_end = points_inside_oriented_box(ref_xy_all, end_center, end_angle, END_BOX_LENGTH_M, END_BOX_WIDTH_M)

    nom_start_cut = last_true_index(nom_in_start)
    if nom_start_cut is None:
        nom_start_cut = -1

    nom_end_hit = first_true_index_after(nom_in_end, nom_start_cut)
    if nom_end_hit is None:
        nom_end_hit = ref_xy_all.shape[0] - 1

    # total sectors based on nominal route actually used for success
    nom_used_start = nom_start_cut + 1
    if nom_used_start >= ref_xy_all.shape[0]:
        nom_used_start = max(0, ref_xy_all.shape[0] - 1)

    nominal_success_xy = ref_xy_all[nom_used_start:nom_end_hit + 1]
    nominal_success_length = polyline_length(nominal_success_xy)
    total_sectors = max(1, int(math.ceil(nominal_success_length / SEGMENT_LENGTH_M)))

    print(f"Extracting data to {OUTPUT_CSV}...")

    with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")

        writer.writerow([
            "bag_name",
            "t",
            "x_mercator",
            "y_mercator",
            "steering_pct",
            "mean_cross_track_error_m",
            "max_cross_track_error_m",
            "frechet_dist",
            "frechet_per_m",
            "frechet_per_sqrt_m",
            "fail_segment",
            "completed_sectors",
            "total_sectors",
            "completion_pct",
        ])

        # Nominal rows
        for i in range(ref_t.size):
            writer.writerow([
                "nominal",
                ref_t[i],
                ref_xm[i],
                ref_ym[i],
                ref_steer[i],
                "NaN",
                "NaN",
                "NaN",
                "NaN",
                "NaN",
                "Success",
                total_sectors,
                total_sectors,
                100.0,
            ])

        # ---- Process other bags ----
        for b in other_bags:
            try:
                t, x, y = read_bag_odom_xy(b)
                steer_t, steer_v = read_bag_steering(b)

                if t.size == 0:
                    writer.writerow([
                        b.stem, 0.0, ref_xm[0], ref_ym[0], 0.0,
                        "NaN", "NaN",
                        "NaN", "NaN", "NaN",
                        "0",
                        0, total_sectors, 0.0
                    ])
                    print(f"Extracted: {b.name} (EMPTY -> INSTANT FAIL)")
                    continue

                xm, ym = odom_xy_to_mercator(x, y)
                xm += MAP_SHIFT_X
                ym += MAP_SHIFT_Y
                traj_xy_all = np.column_stack([xm, ym])

                steer_interp = np.interp(t, steer_t, steer_v) if steer_t.size > 0 else np.zeros_like(t)

                max_displacement = float(np.max(np.hypot(xm - xm[0], ym - ym[0])))
                if max_displacement < 1.0:
                    writer.writerow([
                        b.stem, 0.0, xm[0], ym[0], steer_interp[0],
                        "NaN", "NaN",
                        "NaN", "NaN", "NaN",
                        "0",
                        0, total_sectors, 0.0
                    ])
                    print(f"Extracted: {b.name} (NO MOVEMENT -> FAIL SEG 0)")
                    continue

                # CTE over full trajectory vs trimmed nominal
                cte_dists = nn_distances(traj_xy_all, ref_xy_all)
                mean_cte = float(np.mean(cte_dists)) if cte_dists.size else float("nan")
                max_cte = float(np.max(cte_dists)) if cte_dists.size else float("nan")

                # Determine start/end cuts for this trajectory
                traj_in_start = points_inside_oriented_box(
                    traj_xy_all, start_center, start_angle, START_BOX_LENGTH_M, START_BOX_WIDTH_M
                )
                traj_in_end = points_inside_oriented_box(
                    traj_xy_all, end_center, end_angle, END_BOX_LENGTH_M, END_BOX_WIDTH_M
                )

                traj_start_cut = last_true_index(traj_in_start)
                if traj_start_cut is None:
                    traj_start_cut = -1

                traj_end_hit = first_true_index_after(traj_in_end, traj_start_cut)
                is_success = traj_end_hit is not None

                # traj_used: after start, before end box (or to last point if fail)
                traj_used_start = traj_start_cut + 1
                if traj_used_start >= traj_xy_all.shape[0]:
                    traj_used_start = max(0, traj_xy_all.shape[0] - 1)

                traj_used_end = traj_end_hit if is_success else (traj_xy_all.shape[0] - 1)
                traj_used = traj_xy_all[traj_used_start:traj_used_end + 1]

                # nominal_used: after nominal start; end depends on success/fail
                nom_used_start = nom_start_cut + 1
                if nom_used_start >= ref_xy_all.shape[0]:
                    nom_used_start = max(0, ref_xy_all.shape[0] - 1)

                if is_success:
                    nom_used_end = nom_end_hit
                else:
                    nom_used_end = closest_nominal_vertex_index_after(ref_xy_all, nom_start_cut, traj_xy_all[-1])

                if nom_used_end < nom_used_start:
                    nom_used_end = nom_used_start

                nominal_used = ref_xy_all[nom_used_start:nom_used_end + 1]

                # --- Compute metrics ---
                frechet_dist = discrete_frechet(nominal_used, traj_used)

                L = polyline_length(traj_used)
                frechet_per_m = frechet_dist / L if (np.isfinite(frechet_dist) and L > 1e-6) else float("nan")
                frechet_per_sqrt_m = frechet_dist / math.sqrt(L) if (np.isfinite(frechet_dist) and L > 1e-6) else float("nan")

                # segment label + completion
                if is_success:
                    segment_label = "Success"
                    completed_sectors = total_sectors
                    completion_pct = 100.0
                    title = (
                        f"SUCCESS | mean CTE={mean_cte:.2f}m | max CTE={max_cte:.2f}m | "
                        f"F={frechet_dist:.2f}m | F/m={frechet_per_m:.4f} | "
                        f"F/sqrt(m)={frechet_per_sqrt_m:.4f}"
                    )
                    print(
                        f"Extracted: {b.name} (SUCCESS | "
                        f"mean CTE: {mean_cte:.2f}m | max CTE: {max_cte:.2f}m | "
                        f"Frechet: {frechet_dist:.2f}m)"
                    )
                else:
                    _, best_i, best_t, _ = closest_point_on_polyline(traj_xy_all[-1], ref_xy_all)
                    best_i = int(np.clip(best_i, 0, ref_xy_all.shape[0] - 2))
                    seg_len = float(math.hypot(
                        ref_xy_all[best_i + 1, 0] - ref_xy_all[best_i, 0],
                        ref_xy_all[best_i + 1, 1] - ref_xy_all[best_i, 1]
                    ))
                    dist_along_nominal = float(ref_cum_dists[best_i] + best_t * seg_len)
                    segment_num = int(dist_along_nominal // SEGMENT_LENGTH_M) + 1

                    # clamp so failure segment cannot exceed total sectors
                    segment_num = max(1, min(segment_num, total_sectors))
                    segment_label = str(segment_num)

                    # failed run must never get full completion
                    completed_sectors = max(0, min(segment_num - 1, total_sectors - 1))
                    completion_pct = 100.0 * completed_sectors / total_sectors

                    title = (
                        f"FAIL seg={segment_num} | mean CTE={mean_cte:.2f}m | max CTE={max_cte:.2f}m | "
                        f"F={frechet_dist:.2f}m | F/m={frechet_per_m:.4f} | "
                        f"F/sqrt(m)={frechet_per_sqrt_m:.4f}"
                    )
                    print(
                        f"Extracted: {b.name} (FAILED in Seg {segment_num} | "
                        f"mean CTE: {mean_cte:.2f}m | max CTE: {max_cte:.2f}m | "
                        f"Frechet: {frechet_dist:.2f}m)"
                    )

                print(
                    f"DEBUG {b.stem}: is_success={is_success}, "
                    f"segment_label={segment_label}, completed_sectors={completed_sectors}, "
                    f"total_sectors={total_sectors}, completion_pct={completion_pct:.3f}"
                )

                # Debug plot
                save_debug_plot(
                    bag_name=b.stem,
                    ref_all=ref_xy_all,
                    ref_used=nominal_used,
                    traj_all=traj_xy_all,
                    traj_used=traj_used,
                    start_box_corners=start_box_corners,
                    end_box_corners=end_box_corners,
                    extra_title=title
                )

                # Write all rows (metrics constant per bag)
                for i in range(t.size):
                    writer.writerow([
                        b.stem,
                        t[i],
                        xm[i],
                        ym[i],
                        steer_interp[i],
                        mean_cte,
                        max_cte,
                        frechet_dist,
                        frechet_per_m,
                        frechet_per_sqrt_m,
                        segment_label,
                        completed_sectors,
                        total_sectors,
                        completion_pct,
                    ])

            except Exception as e:
                print(f"WARNING: skipping {b.name} due to error: {e}")

    print(f"Done! CSV: '{OUTPUT_CSV}'. Debug plots (if enabled): '{PLOTS_DIR}'.")


if __name__ == "__main__":
    main()