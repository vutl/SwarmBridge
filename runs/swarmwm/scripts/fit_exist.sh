#!/bin/bash
# existence-probability model for planner v2: LR on track-intrinsic causal features (no link/receiver features),
# fit on the out-of-fold train logs (qc1c) -> small json committed with the code.
cd /home/uservutl/work/swarmwm/w0; ls -la qc1c_log.npz qc_log_train.npz 2>&1 | cut -c1-120
/home/uservutl/envs/semcom-a/bin/python -I - <<'PY'
import json, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
z = np.load("qc1c_log.npz"); R = z["rows"]
names = ["hits", "age_fr", "miss_fr", "det_score", "log_objt_var", "log_kf_tr", "speed"]
X = R[:, 5:12].astype(float); X[:, 0] = np.log1p(X[:, 0]); X[:, 1] = np.log1p(X[:, 1]); y = R[:, 26]
# one row per (scene, frame, sender, tid): drop link duplicates
key = R[:, [0, 1, 2, 4]]; _, idx = np.unique(key, axis=0, return_index=True); X, y, sc = X[idx], y[idx], R[idx, 0]
mu, sd = X.mean(0), X.std(0) + 1e-6
tr = np.isin(sc, np.unique(sc)[::2]); te = ~tr
m = LogisticRegression(max_iter=2000).fit((X[tr] - mu) / sd, y[tr]); p = m.predict_proba((X[te] - mu) / sd)[:, 1]
print("rows", len(y), "base", y.mean(), "held-out scene AUC", roc_auc_score(y[te], p), "brier", np.mean((p - y[te]) ** 2))
m = LogisticRegression(max_iter=2000).fit((X - mu) / sd, y)
json.dump(dict(features=names, transform="log1p on hits and age_fr", mu=mu.tolist(), sd=sd.tolist(),
               coef=m.coef_.ravel().tolist(), intercept=float(m.intercept_[0]), source="qc1c_log.npz (out-of-fold OBJ-T, train scenes)"),
          open("/mnt/c/Users/USER/Documents/SwarmBridge/runs/swarmwm/planning/exist_lr.json", "w"), indent=1)
print("saved")
PY
