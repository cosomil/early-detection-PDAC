PARAMS = ["DPP4/FAP", "CTRB2", "CTRB1/CTRB2", "CELA3A"]

HYPERPARAMETER_GRID = {
    "max_depth": [2, 3],
    "ccp_alpha": [0.01, 0.02, 0.04, 0.08],
    "max_features": ["sqrt", None],
    "criterion": ["gini", "entropy", "log_loss"],
    "n_estimators": [100, 200],
}

SEED = 42
N_SPLITS = 5
N_REPEATS = 3
METRICS = "roc_auc"
LABEL_COL = "label"
