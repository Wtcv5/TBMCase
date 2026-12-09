"""Core implementation of the three-layer surface-to-field geospatial coupling framework.

Implements Equations (1)-(14) of:
    Wu, T., Y. Ding, Q. Zhu, Q. Huang, and H. Wu.
    "Direction-Constrained Surface-to-Field Coupling and Entity-Anchored
    Spatiotemporal Representation for Mobile Machinery-Geology Interaction:
    A TBM Case Study."

Coordinate & azimuth conventions (consistent with Section 3.4, Figure 10, Table 5):
    - Local machine frame: +x = advance axis (face at x = 0, shield behind at x <= 0),
      +y = Right flank, +z = Crown.
    - Clockwise azimuth theta_cw measured from Crown (+z):
      Crown = 0 deg, Right = 90 deg, Invert = 180 deg, Left = 270 deg.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

COMPONENT_ORDER = ["cutterhead", "front_shield", "middle_shield", "tail_shield"]
COMP_SHORT = {
    "cutterhead": "CH",
    "front_shield": "FS",
    "middle_shield": "MS",
    "tail_shield": "TS",
}
CASE_NAMES = {
    "A": "Near-stall",
    "B": "High-resistance",
    "C": "Low-velocity",
    "D": "Reference",
}
QUAD_ORDER = ["Crown", "Right", "Invert", "Left"]

# Aligned longitudinal offsets (m) mapping the four overlapping windows onto a single 0.0-25.5 m corridor
WINDOW_OFFSETS = {"B": 5.50, "C": 13.50, "D": 18.00, "A": 24.75}

# Default TBM geometric and coupling parameters (Section 4.1)
TBM_RADIUS = 4.60
SIGMA_DIR = 3.6
SIGMA_CROSS_CH = 2.5
SIGMA_CROSS_SH = 2.0
A0 = 0.15
CAND_WINDOW = (-17.0, 5.0)
L0_WINDOW = (-13.0, 4.0)
EPS_NORM = 1e-8

ZONE_AXIAL_BOUNDS = {
    "CH": (-0.7, 3.6),
    "FS": (-4.0, -0.7),
    "MS": (-8.0, -4.0),
    "TS": (-12.0, -8.0),
}


def rot_yaw_pitch(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Rigid local-to-world rotation matrix R = Rz(yaw) @ Ry(pitch)."""
    y = np.radians(yaw_deg)
    p = np.radians(pitch_deg)
    cy, sy = np.cos(y), np.sin(y)
    cp, sp = np.cos(p), np.sin(p)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    return rz @ ry


def azimuth_cw_from_crown(ey: float, ez: float) -> float:
    """Clockwise azimuth in [0, 360) deg from Crown (+z): C=0, R=90, I=180, L=270."""
    return float(np.degrees(np.arctan2(ey, ez)) % 360.0)


def assign_quadrant(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Assign each point to Crown (0 deg), Right (90 deg), Invert (180 deg), or Left (270 deg)."""
    phi = np.degrees(np.arctan2(z, y))
    out = np.full(len(phi), "Left", dtype=object)
    out[(phi >= 45.0) & (phi < 135.0)] = "Crown"
    out[(phi >= -135.0) & (phi < -45.0)] = "Invert"
    out[(phi >= -45.0) & (phi < 45.0)] = "Right"
    return out


# =============================================================================
# Layer 1: Functional Outer-Surface Representation & Static KD-Tree Index
# =============================================================================
def build_surface_kdtrees(surf: pd.DataFrame, ch_mode: str = "advance_axis") -> dict[str, tuple]:
    """Build static per-zone 3D KD-trees over exterior samples (Eq. 1).

    Args:
        surf: DataFrame loaded from `data/tbm_hybrid_samples.csv`.
        ch_mode: 'advance_axis' (proposed normal-query decoupling) or 'cad_normal' (ablation).
    """
    comp_data: dict[str, tuple] = {}
    for comp in COMPONENT_ORDER:
        sub = surf.loc[surf["component"] == comp].reset_index(drop=True)
        ref_xyz = np.column_stack([
            -sub["x0_axial_offset_m"].to_numpy(float),
            sub["y0_m"].to_numpy(float),
            sub["z0_m"].to_numpy(float),
        ])
        if comp == "cutterhead":
            if ch_mode == "advance_axis":
                dirs = np.zeros_like(ref_xyz)
                dirs[:, 0] = 1.0
            elif ch_mode == "cad_normal":
                dirs = sub[["nx", "ny", "nz"]].to_numpy(float)
                dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
            else:
                raise ValueError(f"Unknown ch_mode: {ch_mode}")
        else:
            r = np.hypot(ref_xyz[:, 1], ref_xyz[:, 2])
            dirs = np.zeros_like(ref_xyz)
            dirs[:, 1] = ref_xyz[:, 1] / np.maximum(r, 1e-12)
            dirs[:, 2] = ref_xyz[:, 2] / np.maximum(r, 1e-12)
        node_ids = sub["node_id"].astype(str).to_numpy()
        comp_data[comp] = (cKDTree(ref_xyz), ref_xyz, dirs, node_ids)
    return comp_data


# =============================================================================
# Layer 2: Direction-Constrained Anisotropic Surface-to-Field Coupling
# =============================================================================
def couple_single_state(
    pts_world: np.ndarray,
    q_vals: np.ndarray,
    ids: np.ndarray,
    comp_data: dict[str, tuple],
    R_pose: np.ndarray | None = None,
    t_pose: np.ndarray | None = None,
    mode: str = "raised_cosine",
    sigma_dir: float = SIGMA_DIR,
    sigma_cross_ch: float = SIGMA_CROSS_CH,
    sigma_cross_sh: float = SIGMA_CROSS_SH,
    use_dir_gate: bool = True,
    a0: float = A0,
    k_nn: int = 1,
    isotropic_exp: bool = False,
) -> pd.DataFrame:
    """Evaluate surface-to-field couplings for one rigid SE(3) pose (Eqs. 2-6)."""
    if t_pose is None:
        t_pose = np.zeros(3)
    if R_pose is None:
        pts_loc = pts_world - t_pose[None, :]
    else:
        pts_loc = (pts_world - t_pose[None, :]) @ R_pose  # R^T (x - t)

    rad = np.hypot(pts_loc[:, 1], pts_loc[:, 2])
    ry = np.divide(pts_loc[:, 1], np.maximum(rad, 1e-12))
    rz = np.divide(pts_loc[:, 2], np.maximum(rad, 1e-12))
    ry[rad < 1e-9] = 0.0
    rz[rad < 1e-9] = 0.0
    quads = assign_quadrant(pts_loc[:, 1], pts_loc[:, 2])
    in_cavity = (pts_loc[:, 0] < 0.0) & (rad < TBM_RADIUS)

    rows: list[dict] = []
    n_pts = len(pts_loc)
    for comp in COMPONENT_ORDER:
        tree, ref_xyz, dirs, _ = comp_data[comp]
        sp = sigma_dir
        sc = sigma_cross_ch if comp == "cutterhead" else sigma_cross_sh

        dists, idxs = tree.query(pts_loc, k=k_nn)
        if k_nn == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]

        u = pts_loc[:, None, :] - ref_xyz[idxs]
        d_vec = dirs[idxs]
        d_dir = np.einsum("ijk,ijk->ij", u, d_vec)
        d_cross = np.linalg.norm(u - d_dir[:, :, None] * d_vec, axis=2)

        with np.errstate(divide="ignore", invalid="ignore"):
            a_raw = np.where(dists <= EPS_NORM, 1.0, d_dir / np.maximum(dists, EPS_NORM))
        a_pos = np.clip(a_raw, 0.0, 1.0)

        if isotropic_exp or mode == "euclidean":
            rho = dists / sp
        else:
            rho = np.sqrt((d_dir / sp) ** 2 + (d_cross / sc) ** 2)

        valid = rho <= 1.0
        if use_dir_gate:
            valid &= (a_pos >= a0)

        rho_masked = np.where(valid, rho, np.inf)
        best_c = np.argmin(rho_masked, axis=1)
        best_rho = rho_masked[np.arange(n_pts), best_c]
        sel = np.flatnonzero(np.isfinite(best_rho))
        if len(sel) == 0:
            continue

        bc = best_c[sel]
        b_rho = best_rho[sel]
        b_dist = dists[sel, bc]
        b_ddir = d_dir[sel, bc]
        b_dcross = d_cross[sel, bc]
        b_a = a_pos[sel, bc]

        if isotropic_exp:
            w = np.exp(-b_dist / sp) * (b_a if use_dir_gate else 1.0)
        elif mode == "euclidean":
            w = np.ones_like(b_rho)
        else:
            w = 0.5 * (1.0 + np.cos(np.pi * b_rho)) * (b_a if use_dir_gate else 1.0)

        reg = COMP_SHORT[comp]
        for k_i, r_i in enumerate(sel):
            wv = float(w[k_i])
            qv = float(q_vals[r_i])
            rows.append({
                "rock_unit_id": str(ids[r_i]),
                "region": reg,
                "distance": float(b_dist[k_i]),
                "d_dir": float(b_ddir[k_i]),
                "d_cross": float(b_dcross[k_i]),
                "a_val": float(b_a[k_i]),
                "rho": float(b_rho[k_i]),
                "w": wv,
                "q": qv,
                "h": wv * qv,
                "ry": float(ry[r_i]),
                "rz": float(rz[r_i]),
                "quadrant": str(quads[r_i]),
                "in_cavity": bool(in_cavity[r_i]),
            })
    return pd.DataFrame(rows)


def run_coupling_on_sequence(
    states_df: pd.DataFrame,
    voxels_df: pd.DataFrame,
    comp_data: dict[str, tuple],
    **kwargs,
) -> pd.DataFrame:
    """Run Layer 2 coupling over an ordered sequence of advance states."""
    rock_xyz_all = voxels_df[["x", "y", "z"]].to_numpy(float)
    rock_ids_all = voxels_df["voxel_id"].astype(str).to_numpy()
    rock_q_all = voxels_df["q"].to_numpy(float)

    frames = []
    for st in states_df.itertuples(index=False):
        fx = float(st.face_x)
        mask = (rock_xyz_all[:, 0] >= fx + CAND_WINDOW[0]) & (rock_xyz_all[:, 0] <= fx + CAND_WINDOW[1])
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            continue
        ed = couple_single_state(
            rock_xyz_all[idx],
            rock_q_all[idx],
            rock_ids_all[idx],
            comp_data,
            t_pose=np.array([fx, 0.0, 0.0]),
            **kwargs,
        )
        if not ed.empty:
            ed.insert(0, "face_x", fx)
            ed.insert(0, "step", str(st.step))
            ed.insert(0, "state_index", int(st.state_index))
            ed.insert(0, "case", str(st.case))
            frames.append(ed)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# =============================================================================
# Layer 3: Entity-Anchored Event Graph & Derived Persistence (Eqs. 8-10)
# =============================================================================
def propagate_entity_persistence(edges: pd.DataFrame, lam: float = 0.5) -> pd.DataFrame:
    """Compute gap-resetting run-scoped persistence W_mem along directed temporal edges (Eq. 9)."""
    df = edges.sort_values(["case", "state_index", "rock_unit_id", "region"]).copy()
    w_mem = np.zeros(len(df), dtype=np.float64)
    idx_pos = {idx: pos for pos, idx in enumerate(df.index)}
    for _, g_case in df.groupby("case", sort=False):
        prev_mean: dict[str, float] = {}
        prev_st: int | None = None
        for st_idx, g_st in g_case.groupby("state_index", sort=True):
            if prev_st is not None and int(st_idx) != prev_st + 1:
                prev_mean = {}
            cur_acc: dict[str, list[float]] = {}
            for r_idx, oid, wv in zip(
                g_st.index.to_numpy(), g_st["rock_unit_id"].to_numpy(), g_st["w"].to_numpy(float)
            ):
                wm = wv + lam * prev_mean.get(oid, 0.0)
                w_mem[idx_pos[r_idx]] = wm
                cur_acc.setdefault(oid, []).append(wm)
            prev_mean = {oid: float(np.mean(vs)) for oid, vs in cur_acc.items()}
            prev_st = int(st_idx)
    df["w_mem"] = w_mem
    df["h_mem"] = df["w_mem"] * df["q"]
    return df


def summarize_overlaps_and_trajectories(edges: pd.DataFrame, a0: float = A0) -> dict[str, float | int]:
    """Compute zone-overlap rates, cavity edge shares, and cross-zone encounter trajectories."""
    ev = edges.groupby(["case", "state_index", "rock_unit_id"])["region"].agg(lambda s: frozenset(s))
    ch_fs = float(ev.map(lambda s: {"CH", "FS"}.issubset(s)).mean() * 100.0)
    fs_ms = float(ev.map(lambda s: {"FS", "MS"}.issubset(s)).mean() * 100.0)
    ms_ts = float(ev.map(lambda s: {"MS", "TS"}.issubset(s)).mean() * 100.0)

    below_gate = float((edges["a_val"] < a0).mean() * 100.0)
    in_cavity = float(edges["in_cavity"].mean() * 100.0)

    ev_df = ev.reset_index().sort_values(["case", "rock_unit_id", "state_index"])
    new_traj = (
        ev_df["case"].ne(ev_df["case"].shift())
        | ev_df["rock_unit_id"].ne(ev_df["rock_unit_id"].shift())
        | ev_df["state_index"].diff().ne(1)
    )
    ev_df["traj_id"] = new_traj.cumsum()

    n_traj = int(ev_df["traj_id"].nunique())
    n_multi = 0
    n_34 = 0
    for _, g in ev_df.groupby("traj_id"):
        union_z = set().union(*g["region"])
        if len(union_z) >= 2:
            n_multi += 1
        if len(union_z) >= 3:
            n_34 += 1

    return {
        "n_edges": int(len(edges)),
        "CH_FS_overlap_pct": round(ch_fs, 2),
        "FS_MS_overlap_pct": round(fs_ms, 2),
        "MS_TS_overlap_pct": round(ms_ts, 2),
        "adj_shield_overlap_pct": round(0.5 * (fs_ms + ms_ts), 2),
        "below_gate_pct": round(below_gate, 2),
        "in_cavity_pct": round(in_cavity, 2),
        "n_trajectories": n_traj,
        "multi_zone_pct": round(100.0 * n_multi / max(n_traj, 1), 2),
        "span_34_pct": round(100.0 * n_34 / max(n_traj, 1), 2),
    }


# =============================================================================
# Downstream Cylindrical Circumferential Diagnostic (Eqs. 11-13)
# =============================================================================
def compute_circumferential_metrics(edges: pd.DataFrame, region: str) -> dict[str, float]:
    """Compute raw and four-quadrant debiased circumferential metrics (Crown-clockwise azimuth)."""
    g = edges.loc[edges["region"] == region]
    w = g["w"].to_numpy(float)
    q = g["q"].to_numpy(float)
    wq = w * q
    sw, swq = float(w.sum()), float(wq.sum())
    I_jk = swq / sw if sw > 1e-12 else np.nan
    ry, rz = g["ry"].to_numpy(float), g["rz"].to_numpy(float)

    ey_raw = float((wq * ry).sum() / swq) if swq > 1e-12 else 0.0
    ez_raw = float((wq * rz).sum() / swq) if swq > 1e-12 else 0.0
    eta_raw = float(np.hypot(ey_raw, ez_raw)) if swq > 1e-12 else np.nan
    az_raw_cw = azimuth_cw_from_crown(ey_raw, ez_raw)

    eta_geom = float(np.hypot((w * ry).sum() / sw, (w * rz).sum() / sw)) if sw > 1e-12 else np.nan

    qi = {}
    for qn in QUAD_ORDER:
        m = g["quadrant"].to_numpy() == qn
        qi[qn] = float(wq[m].sum() / w[m].sum()) if w[m].sum() > 1e-12 else np.nan

    n_pop = sum(np.isfinite(qi[qn]) for qn in QUAD_ORDER)
    c_quad = n_pop / 4.0
    iq_clean = {qn: (0.0 if not np.isfinite(qi[qn]) else qi[qn]) for qn in QUAD_ORDER}
    sQ = sum(iq_clean.values())
    if n_pop >= 2 and sQ > 1e-12:
        ey_deb = (iq_clean["Right"] - iq_clean["Left"]) / sQ
        ez_deb = (iq_clean["Crown"] - iq_clean["Invert"]) / sQ
        eta_tilde = float(np.hypot(ey_deb, ez_deb))
        az_deb_cw = azimuth_cw_from_crown(ey_deb, ez_deb)
    else:
        eta_tilde = np.nan
        az_deb_cw = np.nan

    return {
        "I_jk": I_jk,
        "I_C": qi["Crown"],
        "I_R": qi["Right"],
        "I_I": qi["Invert"],
        "I_L": qi["Left"],
        "c_quad": c_quad,
        "eta_geom": eta_geom,
        "eta_raw": eta_raw,
        "az_raw_cw_deg": az_raw_cw,
        "eta_tilde": eta_tilde,
        "az_deb_cw_deg": az_deb_cw,
        "I_env_raw": I_jk * (1.0 - eta_raw) if np.isfinite(eta_raw) else np.nan,
        "I_env_deb": I_jk * (1.0 - eta_tilde) if np.isfinite(eta_tilde) else np.nan,
    }


# =============================================================================
# Deidentified TBM Case Loader & Deduplicated 52-State Corridor Builder
# =============================================================================
def load_deidentified_cases(data_dir: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    """Load the four deidentified TBM excavation intervals and normalize q (Eq. 14)."""
    summary = pd.read_csv(data_dir / "experiment_input_summary.csv")
    cases: dict[str, dict] = {}
    windows: dict[str, dict] = {}
    for row in summary.itertuples(index=False):
        cid = str(row.case_id)
        cname = str(row.candidate_name)
        folder = data_dir / f"case_{cid}_{cname}"
        cases[cid] = {
            "align": pd.read_csv(folder / "alignment_map.csv"),
            "monitoring": pd.read_csv(folder / "tbm_monitoring.csv"),
            "support": pd.read_csv(folder / "tsp_voxels.csv"),
        }
        windows[cid] = {
            "candidate_name": cname,
            "core_lo": float(row.core_lo),
            "core_hi": float(row.core_hi),
            "core_center": float(row.core_center),
        }

    # Reference-interval P5 / P95 normalization (Eq. 14)
    ref_vp = cases["D"]["support"].loc[cases["D"]["support"]["valid_flag"] == 1, "Vp_m_per_s"].to_numpy(float)
    vp5, vp95 = float(np.percentile(ref_vp, 5)), float(np.percentile(ref_vp, 95))
    for cid, rec in cases.items():
        sup = rec["support"].copy()
        sup["q"] = np.clip((vp95 - sup["Vp_m_per_s"].to_numpy(float)) / (vp95 - vp5), 0.0, 1.0)
        rec["support"] = sup
    return cases, windows


def build_unified_corridor(cases: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align and deduplicate the four intervals into the 52-state, 3,322-voxel corridor."""
    m_rows = []
    for cid, off in WINDOW_OFFSETS.items():
        al = cases[cid]["align"].sort_values("face_chainage_m").reset_index(drop=True)
        mon = cases[cid]["monitoring"]
        merged = al[["step_id", "face_chainage_m"]].merge(mon, on="step_id", how="left")
        merged["aligned_x"] = (merged["face_chainage_m"] + off).round(4)
        merged["is_endpoint"] = (
            (merged["face_chainage_m"] == merged["face_chainage_m"].min())
            | (merged["face_chainage_m"] == merged["face_chainage_m"].max())
        )
        m_rows.append(merged)
    mdf = pd.concat(m_rows, ignore_index=True)
    mdf = mdf.sort_values(["aligned_x", "is_endpoint", "raw_record_count"], ascending=[True, True, False])
    dedup_states = mdf.drop_duplicates(subset=["aligned_x"], keep="first").sort_values("aligned_x").reset_index(drop=True)
    dedup_states["case"] = "UNI"
    dedup_states["state_index"] = np.arange(1, len(dedup_states) + 1)
    dedup_states["step"] = [f"U_{i:02d}" for i in range(1, len(dedup_states) + 1)]
    dedup_states["face_x"] = dedup_states["aligned_x"]

    ref_vp = cases["D"]["support"].loc[cases["D"]["support"]["valid_flag"] == 1, "Vp_m_per_s"].to_numpy(float)
    vp5, vp95 = float(np.percentile(ref_vp, 5)), float(np.percentile(ref_vp, 95))

    v_rows = []
    for cid, off in WINDOW_OFFSETS.items():
        v = cases[cid]["support"]
        v = v.loc[v["valid_flag"] == 1].copy()
        v["x"] = (v["chainage_m"] + off).round(6)
        v["y"] = v["y_local_m"]
        v["z"] = v["z_local_m"]
        v_rows.append(v[["x", "y", "z", "Vp_m_per_s", "Vs_m_per_s"]])
    vdf = pd.concat(v_rows, ignore_index=True).drop_duplicates().reset_index(drop=True)
    vdf["voxel_id"] = [f"UV_{i:05d}" for i in range(1, len(vdf) + 1)]
    vdf["q"] = np.clip((vp95 - vdf["Vp_m_per_s"].to_numpy(float)) / (vp95 - vp5), 0.0, 1.0)
    return dedup_states, vdf
