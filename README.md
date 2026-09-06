# ACCS-LG
MATLAB implementation of ACCS-LG: adaptive common-specific anchor capacity learning for multi-view clustering.


Program structure
ACCS-LG/
├── run_ACCS_LG.m              # Main program
├── ACCS_LG.m                  # Core ACCS-LG optimization algorithm
├── load_multiview_data.m      # Multi-view dataset loader
├── Clustering8Measure_1.m     # Clustering evaluation
└── utils/                     # Required auxiliary functions


Requirements
MATLAB R2022b or later is recommended.

Statistics and Machine Learning Toolbox.

Data
Place the multi-view .mat datasets in your local dataset directory and set the data path in load_multiview_data.m.

Each dataset should contain:

multi-view feature matrices;

ground-truth labels for evaluation.

Running ACCS-LG
Open MATLAB, enter the ACCS-LG directory, and add all subfolders:

clear; clc;
addpath(genpath(pwd));
Then run:

run_ACCS_LG
To test another dataset, modify the dataset name/list in run_ACCS_LG.m. The data are loaded through:

load_multiview_data.m
The main parameters are set in the running script before calling ACCS_LG.m.

Typical settings used in the paper are:

q     = 50;
lambda = 1e-1;
eta    = 1e-2;
rho_s  = 0.35;
k_g    = 10;
The program returns the clustering labels and reports clustering performance such as ACC, NMI, ARI, Purity, F-score, Precision, Recall, and Entropy.

Citation
If you use this code, please cite:

Wei Zhang, Xiaoying Zheng, Juan Shen, Zizhu Fan, and Yuanyuan Li, Adaptive Anchor Capacity Learning via Common-Specific Decomposition for Multi-View Clustering,
submitted to Pattern Recognition, 2026.

