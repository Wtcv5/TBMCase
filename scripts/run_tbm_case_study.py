"""Reproduce the empirical shielded-TBM case study results (Tables 2, 3, 4 & Section 4.1-4.5).

Usage:
    python scripts/run_tbm_case_study.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import coupling_core as cc  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "tbm_intervals"
SURF_CSV = REPO_ROOT / "data" / "tbm_hybrid_samples.csv"
OUT_DIR = REPO_ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_case_inputs(cases: dict[str, dict], cid: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    al = cases[cid]["align"].sort_values("face_chainage_m").reset_index(drop=True)
    states = pd.DataFrame({
        "case": cid,
        "state_index": np.arange(1, len(al) + 1),
        "step": al["step_id"].astype(str),
        "face_x": al["face_chainage_m"].to_numpy(float),
    })
    sup = cases[cid]["support"]
    sup = sup.loc[sup["valid_flag"] == 1].reset_index(drop=True)
    voxels = pd.DataFrame({
        "voxel_id": sup["voxel_id"].astype(str),
        "x": sup["chainage_m"].to_numpy(float),
        "y": sup["y_local_m"].to_numpy(float),
        "z": sup["z_local_m"].to_numpy(float),
        "q": sup["q"].to_numpy(float),
    })
    return states, voxels


def compute_baselines_for_case(cases: dict[str, dict], cid: str) -> pd.DataFrame:
    states, voxels = make_case_inputs(cases, cid)
    vx = voxels["x"].to_numpy(float)
    vr = np.hypot(voxels["y"].to_numpy(float), voxels["z"].to_numpy(float))
    vq = voxels["q"].to_numpy(float)
    rows = []
    for st in states.itertuples(index=False):
        xrel = vx - float(st.face_x)
        rec = {"case": cid, "state_index": int(st.state_index), "face_x": float(st.face_x)}
        m_l0 = (xrel >= cc.L0_WINDOW[0]) & (xrel <= cc.L0_WINDOW[1])
        rec["L0"] = float(vq[m_l0].mean()) if m_l0.any() else np.nan
        for reg, (xlo, xhi) in cc.ZONE_AXIAL_BOUNDS.items():
            if reg == "CH":
                m_ax = (xrel >= xlo) & (xrel <= xhi)
                m_ann = (xrel >= 0.0) & (xrel <= cc.SIGMA_DIR) & (vr <= cc.TBM_RADIUS + cc.SIGMA_CROSS_CH)
            else:
                m_ax = (xrel >= xlo) & (xrel < xhi)
                m_ann = m_ax & (vr >= cc.TBM_RADIUS) & (vr <= cc.TBM_RADIUS + cc.SIGMA_DIR)
            rec[f"L0z_{reg}"] = float(vq[m_ax].mean()) if m_ax.any() else np.nan
            rec[f"L0z_ann_{reg}"] = float(vq[m_ann].mean()) if m_ann.any() else np.nan
        rec["L0z_MSTS"] = 0.5 * (rec["L0z_MS"] + rec["L0z_TS"])
        rec["L0z_ann_MSTS"] = 0.5 * (rec["L0z_ann_MS"] + rec["L0z_ann_TS"])
        rows.append(rec)
    return pd.DataFrame(rows)


def state_zone_table(edges: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cid, st_idx, fx, reg), g in edges.groupby(["case", "state_index", "face_x", "region"], sort=True):
        cm = cc.compute_circumferential_metrics(g, reg)
        rows.append({"case": cid, "state_index": st_idx, "face_x": fx, "region": reg, **cm})
    return pd.DataFrame(rows)


def main() -> None:
    surf = pd.read_csv(SURF_CSV)
    t0 = time.perf_counter()
    kd_ax = cc.build_surface_kdtrees(surf, "advance_axis")
    idx_ms = (time.perf_counter() - t0) * 1000.0
    kd_cad = cc.build_surface_kdtrees(surf, "cad_normal")

    cases, windows = cc.load_deidentified_cases(DATA_DIR)
    states_u, voxels_u = cc.build_unified_corridor(cases)

    # 1. Proposed coupling on each interval & deduplicated 52-state unified corridor
    t1 = time.perf_counter()
    edges_u = cc.run_coupling_on_sequence(states_u, voxels_u, kd_ax, mode="raised_cosine", use_dir_gate=True)
    l2_ms_per_state = (time.perf_counter() - t1) * 1000.0 / len(states_u)
    edges_u_mem = cc.propagate_entity_persistence(edges_u, lam=0.5)
    u_stats = cc.summarize_overlaps_and_trajectories(edges_u)

    print("=== UNIFIED 52-STATE CORRIDOR SUMMARY ===")
    print(f"Unique advance states: {len(states_u)} | Unique 3D voxels: {len(voxels_u)}")
    print(f"One-time KD-tree build: {idx_ms:.2f} ms | Layer-2 coupling: {l2_ms_per_state:.2f} ms/state")
    print(u_stats)

    # Provenance queries (Section 4.3)
    ev_u = edges_u.groupby(["rock_unit_id", "state_index"])["region"].agg(lambda s: frozenset(s)).reset_index()
    ev_u = ev_u.sort_values(["rock_unit_id", "state_index"])
    ev_u["traj_id"] = (
        ev_u["rock_unit_id"].ne(ev_u["rock_unit_id"].shift()) | ev_u["state_index"].diff().ne(1)
    ).cumsum()
    q_map = dict(zip(voxels_u["voxel_id"], voxels_u["q"]))
    n_persist_15 = 0
    max_len = 0
    for _, g in ev_u.groupby("traj_id"):
        qv = q_map[g["rock_unit_id"].iloc[0]]
        uz = set().union(*g["region"])
        if qv >= 0.70 and {"FS", "MS", "TS"}.issubset(uz) and len(g) >= 15:
            n_persist_15 += 1
            max_len = max(max_len, len(g))
    gap_entities = int((ev_u.groupby("rock_unit_id")["traj_id"].nunique() >= 2).sum())
    print(f"Query 1 (q>=0.70, FS+MS+TS, >=15 states): {n_persist_15} trajectories (max span = {max_len} states)")
    print(f"Query 2 (intermittent gap-reentry entities): {gap_entities} entities")

    # 2. Per-interval Table 2 & Table 3
    case_edges_ax = {}
    case_edges_iso = {}
    case_edges_cad = {}
    base_frames = []
    t2_rows = []
    for cid in ["B", "C", "D", "A"]:
        st_c, vx_c = make_case_inputs(cases, cid)
        ed_ax = cc.run_coupling_on_sequence(st_c, vx_c, kd_ax, mode="raised_cosine", use_dir_gate=True)
        ed_iso = cc.run_coupling_on_sequence(st_c, vx_c, kd_ax, isotropic_exp=True, use_dir_gate=True)
        ed_cad = cc.run_coupling_on_sequence(st_c, vx_c, kd_cad, mode="raised_cosine", use_dir_gate=True)
        case_edges_ax[cid] = ed_ax
        case_edges_iso[cid] = ed_iso
        case_edges_cad[cid] = ed_cad
        bdf = compute_baselines_for_case(cases, cid)
        base_frames.append(bdf)

        w = windows[cid]
        b_core = bdf.loc[bdf["face_x"].between(w["core_lo"], w["core_hi"])]
        cs = cc.summarize_overlaps_and_trajectories(ed_ax)
        med_vp = float(cases[cid]["support"].loc[cases[cid]["support"]["valid_flag"] == 1, "Vp_m_per_s"].median())
        t2_rows.append({
            "Interval": cc.CASE_NAMES[cid],
            "States": len(st_c),
            "Median_Vp_m_s": round(med_vp, 1),
            "Trajectories": cs["n_trajectories"],
            "Multi_Zone_pct": round(cs["multi_zone_pct"], 1),
            "1D_Chainage_Mean": round(float(b_core["L0"].mean()), 3),
        })
    t2_rows.append({
        "Interval": "Unified corridor (dedup.)",
        "States": len(states_u),
        "Median_Vp_m_s": f"{len(voxels_u)} unique voxels",
        "Trajectories": u_stats["n_trajectories"],
        "Multi_Zone_pct": round(u_stats["multi_zone_pct"], 1),
        "1D_Chainage_Mean": None,
    })
    t2_df = pd.DataFrame(t2_rows)
    t2_df.to_csv(OUT_DIR / "table2_summary.csv", index=False)
    print("\n=== TABLE 2 SUMMARY ===")
    print(t2_df.to_string(index=False))

    # Table 3: Circumferential MS & TS metrics
    sr_all = pd.concat([state_zone_table(case_edges_ax[c]) for c in ["A", "B", "C", "D"]], ignore_index=True)
    t3_rows = []
    for cid in ["A", "B", "C", "D"]:
        w = windows[cid]
        sub = sr_all.loc[(sr_all["case"] == cid) & (sr_all["face_x"].between(w["core_lo"], w["core_hi"]))]
        for reg in ["MS", "TS"]:
            g = sub.loc[sub["region"] == reg]
            t3_rows.append({
                "Interval": cc.CASE_NAMES[cid],
                "Zone": reg,
                "I_jk": round(float(g["I_jk"].mean()), 3),
                "I_C": round(float(g["I_C"].mean()), 3),
                "I_R": round(float(g["I_R"].mean()), 3),
                "I_I": round(float(g["I_I"].mean()), 3),
                "I_L": round(float(g["I_L"].mean()), 3),
                "eta_geom": round(float(g["eta_geom"].mean()), 3),
                "eta_raw": round(float(g["eta_raw"].mean()), 3),
                "eta_tilde": round(float(g["eta_tilde"].mean()), 3),
                "I_env": round(float(g["I_env_deb"].mean()), 3),
            })
    t3_df = pd.DataFrame(t3_rows)
    t3_df.to_csv(OUT_DIR / "table3_circumferential.csv", index=False)
    print("\n=== TABLE 3 CIRCUMFERENTIAL METRICS ===")
    print(t3_df.to_string(index=False))

    # Table 4: Spatial representation progression & deduplicated 52-state overlaps
    bases = pd.concat(base_frames, ignore_index=True)
    sr_iso = pd.concat([state_zone_table(case_edges_iso[c]) for c in ["B", "C"]], ignore_index=True)
    sr_cad = pd.concat([state_zone_table(case_edges_cad[c]) for c in ["B", "C"]], ignore_index=True)

    ed_u_iso = cc.run_coupling_on_sequence(states_u, voxels_u, kd_ax, isotropic_exp=True, use_dir_gate=True)
    ed_u_cad = cc.run_coupling_on_sequence(states_u, voxels_u, kd_cad, mode="raised_cosine", use_dir_gate=True)
    ov_iso = cc.summarize_overlaps_and_trajectories(ed_u_iso)
    ov_cad = cc.summarize_overlaps_and_trajectories(ed_u_cad)

    def msts_means(sr: pd.DataFrame, col: str, shared_1m: bool = False) -> tuple[float, float, float]:
        vals = {}
        for cid in ["B", "C"]:
            lo, hi = (-0.5, 0.5) if shared_1m else (windows[cid]["core_lo"], windows[cid]["core_hi"])
            sub = sr.loc[(sr["case"] == cid) & (sr["face_x"].between(lo, hi))]
            piv = sub.pivot(index="state_index", columns="region", values=col)
            vals[cid] = float((0.5 * (piv["MS"] + piv["TS"])).mean())
        return vals["B"], vals["C"], vals["B"] / vals["C"]

    def ch_mean(sr: pd.DataFrame) -> float:
        w = windows["B"]
        sub = sr.loc[(sr["case"] == "B") & (sr["region"] == "CH") & (sr["face_x"].between(w["core_lo"], w["core_hi"]))]
        return float(sub["I_jk"].mean())

    def base_row(label: str, ch_col: str, msts_col: str) -> dict:
        wb, wc = windows["B"], windows["C"]
        b_core = bases.loc[(bases["case"] == "B") & (bases["face_x"].between(wb["core_lo"], wb["core_hi"]))]
        c_core = bases.loc[(bases["case"] == "C") & (bases["face_x"].between(wc["core_lo"], wc["core_hi"]))]
        b_1m = bases.loc[(bases["case"] == "B") & (bases["face_x"].between(-0.5, 0.5))]
        c_1m = bases.loc[(bases["case"] == "C") & (bases["face_x"].between(-0.5, 0.5))]
        bh, cl = float(b_core[msts_col].mean()), float(c_core[msts_col].mean())
        r1 = float(b_1m[msts_col].mean()) / float(c_1m[msts_col].mean())
        return {
            "Representation": label,
            "High_res_CH": round(float(b_core[ch_col].mean()), 3),
            "High_res_MSTS": round(bh, 3),
            "Low_vel_MSTS": round(cl, 3),
            "Core_Ratio": f"{bh / cl:.2f}x",
            "Shared_1m_Ratio": f"{r1:.2f}x",
            "CH_FS_Overlap_pct": None,
            "Adj_Shield_Overlap_pct": None,
        }

    b_iso, c_iso, r_iso = msts_means(sr_iso, "I_jk", False)
    _, _, r1_iso = msts_means(sr_iso, "I_jk", True)
    b_ax, c_ax, r_ax = msts_means(sr_all, "I_jk", False)
    _, _, r1_ax = msts_means(sr_all, "I_jk", True)
    b_cad, c_cad, r_cad = msts_means(sr_cad, "I_jk", False)
    _, _, r1_cad = msts_means(sr_cad, "I_jk", True)
    b_env, c_env, r_env = msts_means(sr_all, "I_env_deb", False)
    _, _, r1_env = msts_means(sr_all, "I_env_deb", True)

    t4_df = pd.DataFrame([
        base_row("1D chainage window (17 m)", "L0", "L0"),
        base_row("Zone-sliced 1D chainage", "L0z_CH", "L0z_MSTS"),
        base_row("Annular zone-sliced baseline", "L0z_ann_CH", "L0z_ann_MSTS"),
        {
            "Representation": "Isotropic 3D directional surface",
            "High_res_CH": round(ch_mean(sr_iso), 3),
            "High_res_MSTS": round(b_iso, 3),
            "Low_vel_MSTS": round(c_iso, 3),
            "Core_Ratio": f"{r_iso:.2f}x",
            "Shared_1m_Ratio": f"{r1_iso:.2f}x",
            "CH_FS_Overlap_pct": ov_iso["CH_FS_overlap_pct"],
            "Adj_Shield_Overlap_pct": ov_iso["adj_shield_overlap_pct"],
        },
        {
            "Representation": "Anisotropic 3D surface (proposed)",
            "High_res_CH": round(ch_mean(sr_all), 3),
            "High_res_MSTS": round(b_ax, 3),
            "Low_vel_MSTS": round(c_ax, 3),
            "Core_Ratio": f"{r_ax:.2f}x",
            "Shared_1m_Ratio": f"{r1_ax:.2f}x",
            "CH_FS_Overlap_pct": u_stats["CH_FS_overlap_pct"],
            "Adj_Shield_Overlap_pct": u_stats["adj_shield_overlap_pct"],
        },
        {
            "Representation": "Facet-normal cutterhead ablation",
            "High_res_CH": round(ch_mean(sr_cad), 3),
            "High_res_MSTS": round(b_cad, 3),
            "Low_vel_MSTS": round(c_cad, 3),
            "Core_Ratio": f"{r_cad:.2f}x",
            "Shared_1m_Ratio": f"{r1_cad:.2f}x",
            "CH_FS_Overlap_pct": ov_cad["CH_FS_overlap_pct"],
            "Adj_Shield_Overlap_pct": ov_cad["adj_shield_overlap_pct"],
        },
        {
            "Representation": "Circumferentially debiased shield (I_env)",
            "High_res_CH": None,
            "High_res_MSTS": round(b_env, 3),
            "Low_vel_MSTS": round(c_env, 3),
            "Core_Ratio": f"{r_env:.2f}x",
            "Shared_1m_Ratio": f"{r1_env:.2f}x",
            "CH_FS_Overlap_pct": None,
            "Adj_Shield_Overlap_pct": None,
        },
    ])
    t4_df.to_csv(OUT_DIR / "table4_progression_and_ablation.csv", index=False)
    print("\n=== TABLE 4 PROGRESSION & ABLATION ===")
    print(t4_df.to_string(index=False))
    print(f"\nOutputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
