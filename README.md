# ACCS-LG

MATLAB implementation of **Adaptive Anchor Capacity Learning via Common-Specific Decomposition for Multi-View Clustering**.

## Core structure

```text
ACCS_LG_GitHub_Core/
├── run_ACCS_LG.m              # Main running script
├── ACCS_LG.m                  # Core ACCS-LG optimization algorithm
├── load_multiview_data.m      # Multi-view dataset loader
├── Clustering8Measure_1.m     # Clustering evaluation
└── utils/                     # Required auxiliary functions
```

## Run

Place the `.mat` datasets in `./data/` (or add your dataset folder to the MATLAB path), then run:

```matlab
run_ACCS_LG
```

The main paper settings are already specified in `run_ACCS_LG.m`:
`q=50`, `lambda=1e-1`, `eta=1e-2`, `rho_s=0.35`, and `k_g=10`.
