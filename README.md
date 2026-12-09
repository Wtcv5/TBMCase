# Surface-to-Field Coupling & Entity-Anchored Spatiotemporal Representation (TBM Case Study)

Official code and deidentified case-study data repository accompanying the manuscript:

> **Direction-Constrained Surface-to-Field Coupling and Entity-Anchored Spatiotemporal Representation for Mobile Machinery–Geology Interaction: A TBM Case Study**  
> Tingchen Wu, Yulin Ding\*, Qing Zhu, Qiyu Huang, Haoyu Wu  
> Faculty of Geosciences and Environmental Engineering, Southwest Jiaotong University, Chengdu, China

## Repository Structure

```text
TBMCase/
├── data/
│   ├── tbm_hybrid_samples.csv            # 800-point oriented exterior TBM hull sample set (CH, FS, MS, TS)
│   └── tbm_intervals/                    # Deidentified, interval-relative 3D TSP & TBM monitoring inputs
│       ├── experiment_input_metadata.json
│       ├── experiment_input_summary.csv
│       ├── case_A_A_jamming_candidate/           # Near-stall interval
│       ├── case_B_B_severe_resistance_candidate/ # High-resistance interval
│       ├── case_C_C_low_velocity_non_jamming_candidate/ # Low-velocity interval
│       └── case_D_D_ordinary_reference_candidate/# Reference interval
├── src/
│   └── coupling_core.py                  # Core 3-layer framework (Eqs. 1–14) & Crown-clockwise diagnostics
├── scripts/
│   ├── run_tbm_case_study.py             # Reproduces Tables 2, 3, 4 & 52-state corridor queries/ablations
│   └── run_controlled_verification.py    # Reproduces Table 5 (five controlled geometric ground-truth tests)
├── outputs/                              # Generated summary CSV tables
├── requirements.txt
└── LICENSE
```

## Quick Start

```bash
pip install -r requirements.txt
python scripts/run_tbm_case_study.py
python scripts/run_controlled_verification.py
```

## Key Reproduced Results

- **Unified deduplicated corridor** (`scripts/run_tbm_case_study.py`): 52 unique advance states, 3,322 unique 3D seismic voxels, 25,698 active coupling edges, 1,400 encounter trajectories (57.1% multi-zone), 128 persistent high-anomaly multi-shield trajectories, and 85 intermittent gap-reentry entities.
- **Exposure localization & angular debiasing** (Tables 3–4): High-resistance axial gradient `0.072` (CH) → `0.896` (TS), raising High-resistance-to-Low-velocity rear-shield contrast from `1.44×` (1D chainage) to `2.86×` (anisotropic 3D surface) and `3.33×` (four-quadrant debiased `I^env`).
- **Controlled geometric verification** (`scripts/run_controlled_verification.py`, Table 5): 100.0% ahead-of-face precision/recall, exact `90.0°` Crown-clockwise azimuth recovery under 3:1 sampling skew (vs. `73.3°` raw), 0.00% excavated-cavity contamination, `-42.3%` seam spillover reduction, and 100.0% rigid `SE(3)` pose recall at `270.0°` Left flank.

## Data Deidentification Notice

All supplied field datasets are interval-relative and fully deidentified. Absolute project chainage, original survey coordinates, calendar dates, ring identifiers, and site metadata are withheld to protect engineering confidentiality.

## Funding

This work was supported by the National Natural Science Foundation of China (Grant No. 42371436).
