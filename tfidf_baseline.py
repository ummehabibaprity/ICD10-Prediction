import os, json, time, joblib
import numpy as np
import revised_pipeline as rp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score

start = time.time()
OUT = rp.OUT_DIR
os.makedirs(OUT, exist_ok=True)

# Verify patient-level split
assert not (set(rp.train_df.subject_id) & set(rp.dev_df.subject_id)), "train/dev patient overlap"
assert not (set(rp.train_df.subject_id) & set(rp.test_df.subject_id)), "train/test patient overlap"
assert not (set(rp.dev_df.subject_id) & set(rp.test_df.subject_id)), "dev/test patient overlap"
print("Patient partitions disjoint: PASS", flush=True)

# TF-IDF: fit on training data only
print("Vectorizing...", flush=True)
vec = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    stop_words=None,
    dtype=np.float64
)

X_train = vec.fit_transform(rp.train_df["text_raw"].fillna("").astype(str))
X_dev = vec.transform(rp.dev_df["text_raw"].fillna("").astype(str))
X_test = vec.transform(rp.test_df["text_raw"].fillna("").astype(str))

print(f"Train shape: {X_train.shape}", flush=True)
print(f"Dev shape: {X_dev.shape}", flush=True)
print(f"Test shape: {X_test.shape}", flush=True)

def get_Y(df):
    Y = np.zeros((len(df), rp.TOP_K), dtype=int)
    for i, codes in enumerate(df["codes"]):
        for c in codes:
            if c in rp.label_to_index:
                Y[i, rp.label_to_index[c]] = 1
    return Y

Y_train = get_Y(rp.train_df)
Y_dev = get_Y(rp.dev_df)
Y_test = get_Y(rp.test_df)

# Train classifier
print("Training TF-IDF + Logistic Regression...", flush=True)
train_start = time.time()

clf = OneVsRestClassifier(
    LogisticRegression(
        max_iter=1000,
        C=1.0,
        class_weight="balanced",
        solver="lbfgs",
        random_state=42
    ),
    n_jobs=int(os.environ.get("TFIDF_JOBS", "1")),
    verbose=1
)

clf.fit(X_train, Y_train)
training_minutes = (time.time() - train_start) / 60
print(f"Training time: {training_minutes:.2f} minutes", flush=True)

# Tune thresholds using development data only
print("Tuning thresholds on dev...", flush=True)
dev_probs = clf.predict_proba(X_dev)
thresholds = np.asarray(rp.tune_thresholds(dev_probs, Y_dev))
assert thresholds.shape == (rp.TOP_K,)

# Save trained model
model_path = os.path.join(OUT, "tfidf_logreg_model.joblib")

joblib.dump({
    "vectorizer": vec,
    "classifier": clf,
    "thresholds": thresholds,
    "top_codes": list(rp.top_codes),
    "label_to_index": rp.label_to_index
}, model_path)

print(f"Saved: {model_path}", flush=True)

# Evaluation metrics
def evaluate(y_true, probs, thr):
    P = (probs >= thr[None, :]).astype(int)

    micro = f1_score(y_true, P, average="micro", zero_division=0)
    macro = f1_score(y_true, P, average="macro", zero_division=0)

    pr, rc, _, _ = precision_recall_fscore_support(
        y_true, P, average="micro", zero_division=0
    )

    valid = [
        i for i in range(y_true.shape[1])
        if np.unique(y_true[:, i]).size == 2
    ]

    auc_micro = roc_auc_score(y_true.ravel(), probs.ravel())
    auc_macro = np.mean([
        roc_auc_score(y_true[:, i], probs[:, i])
        for i in valid
    ]) if valid else None

    return {
        "micro_f1": float(micro),
        "macro_f1": float(macro),
        "micro_precision": float(pr),
        "micro_recall": float(rc),
        "micro_auc": float(auc_micro),
        "macro_auc": float(auc_macro) if auc_macro is not None else None,
        "macro_auc_labels": len(valid)
    }

dev_results = evaluate(Y_dev, dev_probs, thresholds)

# Held-out test evaluation
print("Evaluating on test...", flush=True)
test_probs = clf.predict_proba(X_test)
test_results = evaluate(Y_test, test_probs, thresholds)

print("\n===== TF-IDF + Logistic Regression =====", flush=True)

for k, v in test_results.items():
    print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}", flush=True)

# Save test predictions
np.savez_compressed(
    os.path.join(OUT, "preds_tfidf_logreg.npz"),
    probs=test_probs,
    y_true=Y_test,
    thresholds=thresholds,
    subject_id=rp.test_df["subject_id"].astype(int).to_numpy(),
    hadm_id=rp.test_df["hadm_id"].astype(int).to_numpy()
)

# Save development predictions
np.savez_compressed(
    os.path.join(OUT, "dev_preds_tfidf_logreg.npz"),
    probs=dev_probs,
    y_true=Y_dev,
    thresholds=thresholds,
    subject_id=rp.dev_df["subject_id"].astype(int).to_numpy(),
    hadm_id=rp.dev_df["hadm_id"].astype(int).to_numpy()
)

# Save final results
results = {
    "model": "TF-IDF + Logistic Regression",
    "seed": 42,
    "text_column": "text_raw",
    "max_features": 20000,
    "actual_features": int(X_train.shape[1]),
    "ngram_range": [1, 2],
    "stop_words": None,
    "max_iter": 1000,
    "C": 1.0,
    "class_weight": "balanced",
    "solver": "lbfgs",
    "train_samples": len(rp.train_df),
    "dev_samples": len(rp.dev_df),
    "test_samples": len(rp.test_df),
    "n_labels": rp.TOP_K,
    "threshold_selection": "development_set_only",
    "thresholds": thresholds.tolist(),
    "development_results": dev_results,
    "test_results": test_results,
    "training_minutes": float(training_minutes),
    "total_minutes": float((time.time() - start) / 60),
    "optimizer_iterations_per_label": [
        int(est.n_iter_[0]) if hasattr(est, "n_iter_") else None
        for est in clf.estimators_
    ]
}

path = os.path.join(OUT, "tfidf_logreg_results.json")

with open(path + ".tmp", "w") as f:
    json.dump(results, f, indent=2)

os.replace(path + ".tmp", path)

print(f"\nTotal runtime: {results['total_minutes']:.2f} minutes", flush=True)
print("Saved outputs_revised/tfidf_logreg_results.json", flush=True)
print("Saved outputs_revised/preds_tfidf_logreg.npz", flush=True)
print("Saved outputs_revised/dev_preds_tfidf_logreg.npz", flush=True)
print("TF-IDF BASELINE COMPLETED SUCCESSFULLY.", flush=True)
