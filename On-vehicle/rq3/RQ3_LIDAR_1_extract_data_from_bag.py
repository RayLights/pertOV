import os
import math
import glob
import bisect
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from rosbags.highlevel import AnyReader

# ------------------- USER SETTINGS -------------------
# Recursively read all bags under this directory
BAG_GLOB = "data/rq3/RQ3_LIDAR_perturbation_tests/**/*.bag"
GLOB_RECURSIVE = True

# Reference bag(s): first match is used as the nominal/reference line
REF_BAG_GLOB = "data/rq3/RQ3_LIDAR_perturbation_tests/*.bag"
REF_GLOB_RECURSIVE = True

odom_topic = "/odom"
lanelet_markers_topic = "/tracked_objects_lanelet_markers"

# Output types like the second script
OUTPUT_CSV = Path("On-vehicle/rq3/generated_data/RQ3_LIDAR_trajectories_export.csv")
OUTPUT_MARKERS_CSV = Path("On-vehicle/rq3/generated_data/RQ3_LIDAR_markers_export.csv")

PLOT_DEBUG = True
PLOTS_DIR = Path("debug_plots")
PLOT_DPI = 180
PLOT_PADDING_M = 80.0

# Reference trimming
REF_TRIM_LAST_POSES = 800

# Completion criterion
FINISH_TOL_M = 20.0

# Marker handling
MARKER_STRIDE = 1
MARKER_LOCAL_YAW_OFFSET = -math.pi / 2

# Marker/object comparison thresholds
MARKER_MATCH_THRESHOLDS_M = [1.0, 2.0, 5.0]

# Debug plot styling
FIGSIZE = (7, 7)

# Start / end box settings
START_BOX_WIDTH_M = 40.0
START_BOX_HEIGHT_M = 15.0
START_BOX_SHIFT_FWD_M = 10.0

END_BOX_LENGTH_M = 40.0
END_BOX_WIDTH_M = 15.0
END_BOX_SHIFT_BACK_M = 10.0

# Failure segment labeling
SEGMENT_LENGTH_M = 5.0

# Marker styling for debug plots
REF_MARKER_COLOR = "green"
REF_MARKER_ALPHA = 0.12
REF_MARKER_SIZE = 1

RUN_MARKER_COLOR = "red"
RUN_MARKER_ALPHA = 0.35
RUN_MARKER_SIZE = 1
# -----------------------------------------------------


# --- Hardcoded Apollo odom XY -> WGS84 converter ---
LAT0 = 48.17552100
LON0 = 11.59523900
ODOM0_X = 692925.990
ODOM0_Y = 5339070.997
YAW_OFFSET = -0.04000000  # radians

try:
    from geographiclib.geodesic import Geodesic
    _USE_GEODESIC = True
except Exception:
    Geodesic = None
    _USE_GEODESIC = False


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


def quat_to_yaw(x, y, z, w):
    s = 2.0 * (w * z + x * y)
    c = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(s, c)


def is_discarded_bag(path: Path) -> bool:
    return path.stem.startswith("discarded_") or path.stem.startswith("maybe")


def find_bags(glob_pattern: str, recursive: bool, exclude_discarded: bool = True):
    bags = [Path(p) for p in sorted(glob.glob(glob_pattern, recursive=recursive))]
    if exclude_discarded:
        bags = [p for p in bags if not is_discarded_bag(p)]
    return bags


def marker_pose_to_matrix_2d(marker):
    pose = getattr(marker, "pose", None)
    if pose is None:
        return np.eye(3, dtype=float)

    px = float(getattr(getattr(pose, "position", None), "x", 0.0))
    py = float(getattr(getattr(pose, "position", None), "y", 0.0))

    ox = float(getattr(getattr(pose, "orientation", None), "x", 0.0))
    oy = float(getattr(getattr(pose, "orientation", None), "y", 0.0))
    oz = float(getattr(getattr(pose, "orientation", None), "z", 0.0))
    ow = float(getattr(getattr(pose, "orientation", None), "w", 1.0))
    yaw = quat_to_yaw(ox, oy, oz, ow)

    c = math.cos(yaw)
    s = math.sin(yaw)

    return np.array([
        [c, -s, px],
        [s,  c, py],
        [0,  0,  1],
    ], dtype=float)


def apply_T_2d(T, xy):
    xy = np.asarray(xy, dtype=float)
    if xy.size == 0:
        return np.empty((0, 2), dtype=float)
    homog = np.column_stack([xy, np.ones(xy.shape[0], dtype=float)])
    out = (T @ homog.T).T
    return out[:, :2]


def extract_marker_local_xy(marker):
    pts = []

    marker_points = getattr(marker, "points", None)
    if marker_points is not None and len(marker_points) > 0:
        for p in marker_points:
            pts.append((float(p.x), float(p.y)))
    else:
        pts.append((0.0, 0.0))

    arr = np.asarray(pts, dtype=float)
    valid = np.isfinite(arr).all(axis=1)
    arr = arr[valid]

    T_marker = marker_pose_to_matrix_2d(marker)
    arr = apply_T_2d(T_marker, arr)

    if MARKER_STRIDE > 1 and arr.shape[0] > 0:
        arr = arr[::MARKER_STRIDE]

    return arr


def build_odom_index(odoms):
    odoms = sorted(odoms, key=lambda x: x[0])
    times = np.array([t for (t, _, _, _) in odoms], dtype=float)
    xs = np.array([x for (_, x, _, _) in odoms], dtype=float)
    ys = np.array([y for (_, _, y, _) in odoms], dtype=float)
    yaws = np.array([yaw for (_, _, _, yaw) in odoms], dtype=float)
    return times, xs, ys, yaws


def nearest_odom_pose(msg_t, odom_times, odom_xs, odom_ys, odom_yaws):
    idx = bisect.bisect_left(odom_times.tolist(), msg_t)
    if idx <= 0:
        i = 0
    elif idx >= len(odom_times):
        i = len(odom_times) - 1
    else:
        i0 = idx - 1
        i1 = idx
        i = i0 if abs(odom_times[i0] - msg_t) <= abs(odom_times[i1] - msg_t) else i1

    return odom_xs[i], odom_ys[i], odom_yaws[i], odom_times[i]


def ego_local_to_global_xy(local_xy, ego_x, ego_y, ego_yaw, local_yaw_offset=0.0):
    c0 = math.cos(local_yaw_offset)
    s0 = math.sin(local_yaw_offset)
    R0 = np.array([[c0, -s0], [s0, c0]], dtype=float)
    local_xy_fixed = local_xy @ R0.T

    c = math.cos(ego_yaw)
    s = math.sin(ego_yaw)
    R = np.array([[c, -s], [s, c]], dtype=float)
    return local_xy_fixed @ R.T + np.array([ego_x, ego_y], dtype=float)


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


def symmetric_nn_distances(a_xy: np.ndarray, b_xy: np.ndarray):
    d_ab = nn_distances(a_xy, b_xy)
    d_ba = nn_distances(b_xy, a_xy)
    return d_ab, d_ba


def chamfer_distance(a_xy: np.ndarray, b_xy: np.ndarray) -> float:
    if a_xy.size == 0 or b_xy.size == 0:
        return float("nan")

    d_ab, d_ba = symmetric_nn_distances(a_xy, b_xy)
    if d_ab.size == 0 or d_ba.size == 0:
        return float("nan")

    return 0.5 * (float(np.mean(d_ab)) + float(np.mean(d_ba)))


def coverage_within_threshold(query_xy: np.ndarray, ref_xy: np.ndarray, threshold_m: float) -> float:
    if query_xy.size == 0 or ref_xy.size == 0:
        return float("nan")

    d = nn_distances(query_xy, ref_xy)
    if d.size == 0:
        return float("nan")

    return float(np.mean(d <= threshold_m))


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


def save_debug_plot(
    bag_name: str,
    ref_all: np.ndarray,
    ref_used: np.ndarray,
    traj_all: np.ndarray,
    traj_used: np.ndarray,
    ref_marker_xy: np.ndarray,
    run_marker_xy: np.ndarray,
    start_box_corners: np.ndarray,
    end_box_corners: np.ndarray,
    extra_title: str
):
    if not PLOT_DEBUG:
        return
    if ref_all is None or ref_all.shape[0] < 2 or traj_all is None or traj_all.shape[0] < 1:
        return

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=FIGSIZE)
    ax = fig.add_subplot(111)

    ax.plot(ref_all[:, 0], ref_all[:, 1], linewidth=1.0, alpha=0.25, label="reference (full)")
    if ref_used is not None and ref_used.shape[0] >= 2:
        ax.plot(ref_used[:, 0], ref_used[:, 1], linewidth=2.5, alpha=0.9, label=f"reference (used) n={ref_used.shape[0]}")

    if traj_all.shape[0] >= 2:
        ax.plot(traj_all[:, 0], traj_all[:, 1], linewidth=1.5, alpha=0.30, label="run (full)")
    if traj_used is not None and traj_used.shape[0] >= 2:
        ax.plot(traj_used[:, 0], traj_used[:, 1], linewidth=2.5, alpha=0.9, label=f"run (used) n={traj_used.shape[0]}")

    if ref_marker_xy is not None and ref_marker_xy.shape[0] > 0:
        ax.scatter(
            ref_marker_xy[:, 0], ref_marker_xy[:, 1],
            s=REF_MARKER_SIZE, c=REF_MARKER_COLOR, alpha=REF_MARKER_ALPHA,
            label="reference markers"
        )

    if run_marker_xy is not None and run_marker_xy.shape[0] > 0:
        ax.scatter(
            run_marker_xy[:, 0], run_marker_xy[:, 1],
            s=RUN_MARKER_SIZE, c=RUN_MARKER_COLOR, alpha=RUN_MARKER_ALPHA,
            label="run markers"
        )

    if start_box_corners is not None and start_box_corners.shape[0] == 4:
        sb = np.vstack([start_box_corners, start_box_corners[0]])
        ax.plot(sb[:, 0], sb[:, 1], linewidth=2, label="START box")

    if end_box_corners is not None and end_box_corners.shape[0] == 4:
        eb = np.vstack([end_box_corners, end_box_corners[0]])
        ax.plot(eb[:, 0], eb[:, 1], linewidth=2, label="END box")

    xs, ys = [ref_all[:, 0], traj_all[:, 0]], [ref_all[:, 1], traj_all[:, 1]]
    if ref_marker_xy is not None and ref_marker_xy.shape[0] > 0:
        xs.append(ref_marker_xy[:, 0]); ys.append(ref_marker_xy[:, 1])
    if run_marker_xy is not None and run_marker_xy.shape[0] > 0:
        xs.append(run_marker_xy[:, 0]); ys.append(run_marker_xy[:, 1])

    X = np.concatenate(xs)
    Y = np.concatenate(ys)
    ax.set_xlim(float(X.min() - PLOT_PADDING_M), float(X.max() + PLOT_PADDING_M))
    ax.set_ylim(float(Y.min() - PLOT_PADDING_M), float(Y.max() + PLOT_PADDING_M))

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.set_title(f"{bag_name} | {extra_title}")
    ax.legend(loc="best", fontsize=8)

    out = PLOTS_DIR / f"{bag_name}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=PLOT_DPI)
    plt.close(fig)


def read_bag_data(bag_path: Path):
    odoms = []
    marker_global_xy_chunks = []

    with AnyReader([bag_path]) as reader:
        conns = {}
        for c in reader.connections:
            conns.setdefault(c.topic, []).append(c)

        if odom_topic not in conns:
            raise ValueError(f"Topic not found in bag: {odom_topic}")

        if lanelet_markers_topic not in conns:
            print(f"WARNING: Topic not found in bag: {lanelet_markers_topic}")

        for c in conns[odom_topic]:
            for connection, ts, raw in reader.messages(connections=[c]):
                m = reader.deserialize(raw, connection.msgtype)
                p = m.pose.pose.position
                q = m.pose.pose.orientation
                yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
                odoms.append((ts * 1e-9, float(p.x), float(p.y), yaw))

        odoms.sort(key=lambda x: x[0])
        if not odoms:
            raise RuntimeError("No odometry messages found.")

        odom_times, odom_xs, odom_ys, odom_yaws = build_odom_index(odoms)

        if lanelet_markers_topic in conns:
            for c in conns[lanelet_markers_topic]:
                for connection, ts, raw in reader.messages(connections=[c]):
                    msg = reader.deserialize(raw, connection.msgtype)
                    msg_t = ts * 1e-9

                    ego_x, ego_y, ego_yaw, _ = nearest_odom_pose(
                        msg_t, odom_times, odom_xs, odom_ys, odom_yaws
                    )

                    per_msg_pts = []
                    for marker in getattr(msg, "markers", []):
                        local_xy = extract_marker_local_xy(marker)
                        if local_xy.shape[0] == 0:
                            continue

                        global_xy = ego_local_to_global_xy(
                            local_xy,
                            ego_x,
                            ego_y,
                            ego_yaw,
                            local_yaw_offset=MARKER_LOCAL_YAW_OFFSET,
                        )
                        per_msg_pts.append(global_xy)

                    if per_msg_pts:
                        marker_global_xy_chunks.append(np.vstack(per_msg_pts))

    odom_t = odom_times - odom_times[0]
    odom_x = odom_xs
    odom_y = odom_ys

    if marker_global_xy_chunks:
        marker_xy = np.vstack(marker_global_xy_chunks)
        marker_x = marker_xy[:, 0]
        marker_y = marker_xy[:, 1]
    else:
        marker_x = np.array([], dtype=float)
        marker_y = np.array([], dtype=float)

    lat, lon = odom_xy_to_wgs84_vec(odom_x, odom_y)

    from pyproj import Transformer
    transformer_to_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    x_merc, y_merc = transformer_to_3857.transform(lon, lat)

    if marker_x.size > 0:
        marker_lat, marker_lon = odom_xy_to_wgs84_vec(marker_x, marker_y)
        marker_x_merc, marker_y_merc = transformer_to_3857.transform(marker_lon, marker_lat)
    else:
        marker_x_merc = np.array([], dtype=float)
        marker_y_merc = np.array([], dtype=float)

    return {
        "bag_path": bag_path,
        "t": np.asarray(odom_t, dtype=float),
        "odom_x": np.asarray(odom_x, dtype=float),
        "odom_y": np.asarray(odom_y, dtype=float),
        "x_merc": np.asarray(x_merc, dtype=float),
        "y_merc": np.asarray(y_merc, dtype=float),
        "marker_x_merc": np.asarray(marker_x_merc, dtype=float),
        "marker_y_merc": np.asarray(marker_y_merc, dtype=float),
        "lat": np.asarray(lat, dtype=float),
        "lon": np.asarray(lon, dtype=float),
    }


def trim_reference_tail(ref_data, n_trim=400):
    if n_trim <= 0:
        return ref_data

    n = len(ref_data["x_merc"])
    if n <= n_trim:
        raise ValueError(f"Cannot trim last {n_trim} poses from reference with only {n} poses.")

    keep = n - n_trim
    out = dict(ref_data)

    for k in ["t", "odom_x", "odom_y", "x_merc", "y_merc", "lat", "lon"]:
        out[k] = ref_data[k][:keep]

    total_markers = len(ref_data["marker_x_merc"])
    if total_markers > 0:
        frac_keep = keep / n
        marker_keep = max(1, int(round(total_markers * frac_keep)))
        out["marker_x_merc"] = ref_data["marker_x_merc"][:marker_keep]
        out["marker_y_merc"] = ref_data["marker_y_merc"][:marker_keep]
    else:
        out["marker_x_merc"] = ref_data["marker_x_merc"]
        out["marker_y_merc"] = ref_data["marker_y_merc"]

    return out


def write_marker_rows(writer, bag_name: str, marker_x, marker_y, is_reference: bool):
    marker_x = np.asarray(marker_x, dtype=float)
    marker_y = np.asarray(marker_y, dtype=float)

    if marker_x.size == 0 or marker_y.size == 0:
        return

    n = min(marker_x.size, marker_y.size)
    for i in range(n):
        if not (np.isfinite(marker_x[i]) and np.isfinite(marker_y[i])):
            continue
        writer.writerow([
            bag_name,
            bool(is_reference),
            i,
            float(marker_x[i]),
            float(marker_y[i]),
        ])


def main():
    bags = find_bags(BAG_GLOB, GLOB_RECURSIVE, exclude_discarded=True)
    if not bags:
        raise FileNotFoundError(f"No bags found with BAG_GLOB={BAG_GLOB}")

    ref_bags = find_bags(REF_BAG_GLOB, REF_GLOB_RECURSIVE, exclude_discarded=True)
    if not ref_bags:
        raise FileNotFoundError(f"No reference bags found with REF_BAG_GLOB={REF_BAG_GLOB}")

    ref_bag = ref_bags[0]
    print(f"Using reference bag: {ref_bag}")

    ref_data_full = read_bag_data(ref_bag)
    ref_data = trim_reference_tail(ref_data_full, n_trim=REF_TRIM_LAST_POSES)

    ref_xy_all = np.column_stack([ref_data["x_merc"], ref_data["y_merc"]])
    ref_marker_xy = np.column_stack([ref_data["marker_x_merc"], ref_data["marker_y_merc"]]) \
        if ref_data["marker_x_merc"].size > 0 else np.empty((0, 2), dtype=float)

    if ref_xy_all.shape[0] < 2:
        raise RuntimeError("Reference trajectory has fewer than 2 points after trimming.")

    # cumulative distances for failure segment labeling
    diffs = np.diff(ref_xy_all, axis=0)
    dists = np.hypot(diffs[:, 0], diffs[:, 1])
    ref_cum_dists = np.concatenate(([0.0], np.cumsum(dists)))

    # START box from reference start heading
    idx_fwd = min(10, ref_xy_all.shape[0] - 1)
    dx0 = ref_xy_all[idx_fwd, 0] - ref_xy_all[0, 0]
    dy0 = ref_xy_all[idx_fwd, 1] - ref_xy_all[0, 1]
    start_angle = math.atan2(dy0, dx0)

    start_center = np.array([
        ref_xy_all[0, 0] + START_BOX_SHIFT_FWD_M * math.cos(start_angle),
        ref_xy_all[0, 1] + START_BOX_SHIFT_FWD_M * math.sin(start_angle),
    ], dtype=float)

    # END box from reference end heading
    idx_back = min(10, ref_xy_all.shape[0] - 1)
    dx1 = ref_xy_all[-1, 0] - ref_xy_all[-idx_back, 0]
    dy1 = ref_xy_all[-1, 1] - ref_xy_all[-idx_back, 1]
    end_angle = math.atan2(dy1, dx1)

    shift_back_m = (END_BOX_LENGTH_M / 2.0) - END_BOX_SHIFT_BACK_M
    end_center = np.array([
        ref_xy_all[-1, 0] - shift_back_m * math.cos(end_angle),
        ref_xy_all[-1, 1] - shift_back_m * math.sin(end_angle),
    ], dtype=float)

    start_box_corners = build_oriented_box(start_center, start_angle, START_BOX_WIDTH_M, START_BOX_HEIGHT_M)
    end_box_corners = build_oriented_box(end_center, end_angle, END_BOX_LENGTH_M, END_BOX_WIDTH_M)

    # reference cuts
    nom_in_start = points_inside_oriented_box(
        ref_xy_all, start_center, start_angle, START_BOX_WIDTH_M, START_BOX_HEIGHT_M
    )
    nom_in_end = points_inside_oriented_box(
        ref_xy_all, end_center, end_angle, END_BOX_LENGTH_M, END_BOX_WIDTH_M
    )

    nom_start_cut = last_true_index(nom_in_start)
    if nom_start_cut is None:
        nom_start_cut = -1

    nom_end_hit = first_true_index_after(nom_in_end, nom_start_cut)
    if nom_end_hit is None:
        nom_end_hit = ref_xy_all.shape[0] - 1

    # total sectors from reference route actually used
    nom_used_start = nom_start_cut + 1
    if nom_used_start >= ref_xy_all.shape[0]:
        nom_used_start = max(0, ref_xy_all.shape[0] - 1)

    nominal_success_xy = ref_xy_all[nom_used_start:nom_end_hit + 1]
    nominal_success_length = polyline_length(nominal_success_xy)
    total_sectors = max(1, int(math.ceil(nominal_success_length / SEGMENT_LENGTH_M)))

    print(f"Writing trajectory CSV export to {OUTPUT_CSV} ...")
    print(f"Writing marker CSV export to {OUTPUT_MARKERS_CSV} ...")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_MARKERS_CSV.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as traj_f, \
         OUTPUT_MARKERS_CSV.open("w", newline="", encoding="utf-8") as marker_f:

        traj_writer = csv.writer(traj_f, lineterminator="\n")
        marker_writer = csv.writer(marker_f, lineterminator="\n")

        traj_writer.writerow([
            "bag_name",
            "t",
            "x_mercator",
            "y_mercator",
            "mean_cross_track_error_m",
            "max_cross_track_error_m",
            "frechet_dist_m",
            "frechet_per_m",
            "frechet_per_sqrt_m",
            "completed_run",
            "distance_to_reference_finish_m",
            "fail_segment",
            "completed_sectors",
            "total_sectors",
            "completion_pct",
            "mean_marker_dist_run_to_ref_m",
            "max_marker_dist_run_to_ref_m",
            "mean_marker_dist_ref_to_run_m",
            "max_marker_dist_ref_to_run_m",
            "marker_chamfer_dist_m",
            "marker_coverage_1m",
            "marker_coverage_2m",
            "marker_coverage_5m",
            "num_run_markers",
            "num_ref_markers",
        ])

        marker_writer.writerow([
            "bag_name",
            "is_reference",
            "marker_index",
            "x_mercator",
            "y_mercator",
        ])

        # reference marker rows
        write_marker_rows(
            marker_writer,
            bag_name="nominal",
            marker_x=ref_data["marker_x_merc"],
            marker_y=ref_data["marker_y_merc"],
            is_reference=True,
        )

        # reference trajectory rows
        for i in range(ref_data["t"].size):
            traj_writer.writerow([
                "nominal",
                ref_data["t"][i],
                ref_data["x_merc"][i],
                ref_data["y_merc"][i],
                "NaN",
                "NaN",
                "NaN",
                "NaN",
                "NaN",
                True,
                0.0,
                "Success",
                total_sectors,
                total_sectors,
                100.0,
                "NaN",
                "NaN",
                "NaN",
                "NaN",
                "NaN",
                "NaN",
                "NaN",
                "NaN",
                int(ref_marker_xy.shape[0]),
                int(ref_marker_xy.shape[0]),
            ])

        for bag in bags:
            try:
                if bag.resolve() == ref_bag.resolve():
                    print(f"Skipping reference bag in comparison loop: {bag}")
                    continue

                if is_discarded_bag(bag):
                    print(f"Skipping discarded bag: {bag}")
                    continue

                print(f"\n=== Processing: {bag} ===")
                bag_data = read_bag_data(bag)

                run_xy_all = np.column_stack([bag_data["x_merc"], bag_data["y_merc"]])
                run_marker_xy = np.column_stack([bag_data["marker_x_merc"], bag_data["marker_y_merc"]]) \
                    if bag_data["marker_x_merc"].size > 0 else np.empty((0, 2), dtype=float)

                # write marker rows for this bag
                write_marker_rows(
                    marker_writer,
                    bag_name=bag.stem,
                    marker_x=bag_data["marker_x_merc"],
                    marker_y=bag_data["marker_y_merc"],
                    is_reference=False,
                )

                if run_xy_all.shape[0] == 0:
                    print(f"WARNING: empty trajectory in {bag}")
                    traj_writer.writerow([
                        bag.stem, 0.0, np.nan, np.nan,
                        "NaN", "NaN", "NaN", "NaN", "NaN",
                        False, "NaN", "0",
                        0, total_sectors, 0.0,
                        "NaN", "NaN", "NaN", "NaN", "NaN",
                        "NaN", "NaN", "NaN",
                        int(run_marker_xy.shape[0]),
                        int(ref_marker_xy.shape[0]),
                    ])
                    continue

                # nearest-neighbor CTE over full run vs trimmed reference
                dists = nn_distances(run_xy_all, ref_xy_all)
                mean_cte = float(np.mean(dists)) if len(dists) else float("nan")
                max_cte = float(np.max(dists)) if len(dists) else float("nan")

                # marker / detected-object similarity metrics
                if run_marker_xy.shape[0] > 0 and ref_marker_xy.shape[0] > 0:
                    marker_d_run_to_ref = nn_distances(run_marker_xy, ref_marker_xy)
                    marker_d_ref_to_run = nn_distances(ref_marker_xy, run_marker_xy)

                    mean_marker_dist_run_to_ref = float(np.mean(marker_d_run_to_ref)) if marker_d_run_to_ref.size else float("nan")
                    max_marker_dist_run_to_ref = float(np.max(marker_d_run_to_ref)) if marker_d_run_to_ref.size else float("nan")

                    mean_marker_dist_ref_to_run = float(np.mean(marker_d_ref_to_run)) if marker_d_ref_to_run.size else float("nan")
                    max_marker_dist_ref_to_run = float(np.max(marker_d_ref_to_run)) if marker_d_ref_to_run.size else float("nan")

                    marker_chamfer_dist = chamfer_distance(run_marker_xy, ref_marker_xy)

                    marker_coverage_1m = coverage_within_threshold(run_marker_xy, ref_marker_xy, 1.0)
                    marker_coverage_2m = coverage_within_threshold(run_marker_xy, ref_marker_xy, 2.0)
                    marker_coverage_5m = coverage_within_threshold(run_marker_xy, ref_marker_xy, 5.0)
                else:
                    mean_marker_dist_run_to_ref = float("nan")
                    max_marker_dist_run_to_ref = float("nan")
                    mean_marker_dist_ref_to_run = float("nan")
                    max_marker_dist_ref_to_run = float("nan")
                    marker_chamfer_dist = float("nan")
                    marker_coverage_1m = float("nan")
                    marker_coverage_2m = float("nan")
                    marker_coverage_5m = float("nan")

                ref_end = ref_xy_all[-1]
                dist_to_finish = float(np.hypot(
                    bag_data["x_merc"][-1] - ref_end[0],
                    bag_data["y_merc"][-1] - ref_end[1]
                ))

                # run cuts using gate logic
                traj_in_start = points_inside_oriented_box(
                    run_xy_all, start_center, start_angle, START_BOX_WIDTH_M, START_BOX_HEIGHT_M
                )
                traj_in_end = points_inside_oriented_box(
                    run_xy_all, end_center, end_angle, END_BOX_LENGTH_M, END_BOX_WIDTH_M
                )

                traj_start_cut = last_true_index(traj_in_start)
                if traj_start_cut is None:
                    traj_start_cut = -1

                traj_end_hit = first_true_index_after(traj_in_end, traj_start_cut)
                is_success_by_gate = traj_end_hit is not None

                # use gate success as actual completion flag
                completed = is_success_by_gate

                traj_used_start = traj_start_cut + 1
                if traj_used_start >= run_xy_all.shape[0]:
                    traj_used_start = max(0, run_xy_all.shape[0] - 1)

                traj_used_end = traj_end_hit if is_success_by_gate else (run_xy_all.shape[0] - 1)
                traj_used = run_xy_all[traj_used_start:traj_used_end + 1]

                nom_used_start = nom_start_cut + 1
                if nom_used_start >= ref_xy_all.shape[0]:
                    nom_used_start = max(0, ref_xy_all.shape[0] - 1)

                if is_success_by_gate:
                    nom_used_end = nom_end_hit
                else:
                    nom_used_end = closest_nominal_vertex_index_after(ref_xy_all, nom_start_cut, run_xy_all[-1])

                if nom_used_end < nom_used_start:
                    nom_used_end = nom_used_start

                nominal_used = ref_xy_all[nom_used_start:nom_used_end + 1]

                frechet_dist = discrete_frechet(nominal_used, traj_used)
                L = polyline_length(traj_used)
                frechet_per_m = frechet_dist / L if (np.isfinite(frechet_dist) and L > 1e-6) else float("nan")
                frechet_per_sqrt_m = frechet_dist / math.sqrt(L) if (np.isfinite(frechet_dist) and L > 1e-6) else float("nan")

                if completed:
                    fail_segment = "Success"
                    completed_sectors = total_sectors
                    completion_pct = 100.0
                    title = (
                        f"SUCCESS | mean CTE={mean_cte:.2f}m | max CTE={max_cte:.2f}m | "
                        f"F={frechet_dist:.2f}m | marker CD={marker_chamfer_dist:.2f}m"
                    )
                else:
                    _, best_i, best_t, _ = closest_point_on_polyline(run_xy_all[-1], ref_xy_all)
                    best_i = int(np.clip(best_i, 0, ref_xy_all.shape[0] - 2))

                    seg_len = float(math.hypot(
                        ref_xy_all[best_i + 1, 0] - ref_xy_all[best_i, 0],
                        ref_xy_all[best_i + 1, 1] - ref_xy_all[best_i, 1]
                    ))
                    dist_along_nominal = float(ref_cum_dists[best_i] + best_t * seg_len)

                    segment_num = int(dist_along_nominal // SEGMENT_LENGTH_M) + 1
                    segment_num = max(1, min(segment_num, total_sectors))
                    fail_segment = str(segment_num)

                    # failed run must never complete all sectors
                    completed_sectors = max(0, min(segment_num - 1, total_sectors - 1))
                    completion_pct = 100.0 * completed_sectors / total_sectors

                    title = (
                        f"FAIL seg={segment_num} | mean CTE={mean_cte:.2f}m | "
                        f"max CTE={max_cte:.2f}m | F={frechet_dist:.2f}m | "
                        f"marker CD={marker_chamfer_dist:.2f}m"
                    )

                print(
                    f"DEBUG {bag.stem}: completed={completed}, dist_to_finish={dist_to_finish:.3f}, "
                    f"fail_segment={fail_segment}, completed_sectors={completed_sectors}, "
                    f"total_sectors={total_sectors}, completion_pct={completion_pct:.3f}"
                )

                save_debug_plot(
                    bag_name=bag.stem,
                    ref_all=ref_xy_all,
                    ref_used=nominal_used,
                    traj_all=run_xy_all,
                    traj_used=traj_used,
                    ref_marker_xy=ref_marker_xy,
                    run_marker_xy=run_marker_xy,
                    start_box_corners=start_box_corners,
                    end_box_corners=end_box_corners,
                    extra_title=title,
                )

                for i in range(bag_data["t"].size):
                    traj_writer.writerow([
                        bag.stem,
                        bag_data["t"][i],
                        bag_data["x_merc"][i],
                        bag_data["y_merc"][i],
                        mean_cte,
                        max_cte,
                        frechet_dist,
                        frechet_per_m,
                        frechet_per_sqrt_m,
                        completed,
                        dist_to_finish,
                        fail_segment,
                        completed_sectors,
                        total_sectors,
                        completion_pct,
                        mean_marker_dist_run_to_ref,
                        max_marker_dist_run_to_ref,
                        mean_marker_dist_ref_to_run,
                        max_marker_dist_ref_to_run,
                        marker_chamfer_dist,
                        marker_coverage_1m,
                        marker_coverage_2m,
                        marker_coverage_5m,
                        int(run_marker_xy.shape[0]),
                        int(ref_marker_xy.shape[0]),
                    ])

                print(
                    f"Extracted: {bag.name} | completed={completed} | "
                    f"completion={completed_sectors}/{total_sectors} ({completion_pct:.1f}%) | "
                    f"mean CTE={mean_cte:.2f}m | max CTE={max_cte:.2f}m | "
                    f"Frechet={frechet_dist:.2f}m | "
                    f"marker CD={marker_chamfer_dist:.2f}m | "
                    f"marker cov@2m={marker_coverage_2m:.3f}"
                )

            except Exception as e:
                print(f"WARNING: skipping {bag.name} due to error: {e}")

    print(f"Done! Trajectory CSV: '{OUTPUT_CSV}'. Marker CSV: '{OUTPUT_MARKERS_CSV}'. Debug plots: '{PLOTS_DIR}'.")


if __name__ == "__main__":
    main()