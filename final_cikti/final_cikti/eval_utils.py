import os
import json
import numpy as np
from scipy.sparse import load_npz
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    average_precision_score, roc_auc_score, precision_recall_curve
)

SEED = 42
BASE_DIR    = "/content/drive/MyDrive/imdb_ml_proje"
OUTPUT_DIR  = f"{BASE_DIR}/final_cikti"
CACHE_DIR   = f"{OUTPUT_DIR}/hazir_veri"
RESULTS_DIR = f"{OUTPUT_DIR}/model_sonuclari"

def load_meta():
    d = np.load(f"{CACHE_DIR}/meta.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}

def load_matrix(prefix):
    return (
        load_npz(f"{CACHE_DIR}/X_tr_{prefix}.npz"),
        load_npz(f"{CACHE_DIR}/X_val_{prefix}.npz"),
        load_npz(f"{CACHE_DIR}/X_te_{prefix}.npz"),
    )

def get_cv_splits(y_tr, tr_groups, n_splits=3):
    return list(
        StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        .split(np.zeros(len(y_tr)), y_tr, groups=tr_groups)
    )

def find_best_thr(y_true, probs):
    prec, rec, thr = precision_recall_curve(y_true, probs)
    f1s = 2 * (prec[:-1] * rec[:-1]) / (prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[np.argmax(f1s)])

def evaluate_probs(model_name, stage, y_val, val_probs, y_test, test_probs, fit_sec):
    thr = find_best_thr(y_val, val_probs)
    preds = (test_probs >= thr).astype(int)
    return {
        "Model": model_name,
        "Aşama": stage,
        "Val_Eşik": round(thr, 3),
        "Accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "Precision": round(float(precision_score(y_test, preds)), 4),
        "Recall": round(float(recall_score(y_test, preds)), 4),
        "Spoiler_F1": round(float(f1_score(y_test, preds)), 4),
        "PR_AUC": round(float(average_precision_score(y_test, test_probs)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_test, test_probs)), 4),
        "Süre_sn": round(float(fit_sec), 1),
    }

def save_experiment(slug, metrics_rows, val_opt, te_opt, best_params=None):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez_compressed(f"{RESULTS_DIR}/{slug}_probs.npz", val=val_opt, test=te_opt)
    payload = {
        "slug": slug,
        "rows": metrics_rows,
        "best_params": {k: str(v) for k, v in (best_params or {}).items()},
    }
    with open(f"{RESULTS_DIR}/{slug}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Kaydedildi -> {RESULTS_DIR}/{slug}_metrics.json ve {slug}_probs.npz")
