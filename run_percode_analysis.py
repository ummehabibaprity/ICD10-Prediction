import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

START = time.time()

ROOT = Path("outputs_revised")
OUT = ROOT / "reviewer_analysis"
OUT.mkdir(parents=True, exist_ok=True)

N_BOOT = 2000
SEED = 42

# ============================================================
# LOAD VERIFIED ALIGNMENT
# ============================================================

with open(OUT / "prediction_alignment.json") as f:
    alignment = json.load(f)

assert alignment[
    "primary_text_selection_alignment_pass"
]

codes = alignment["top_codes"]

assert len(codes) == 50
assert len(set(codes)) == 50

verified = {
    str(Path(r["file"])): r["status"]
    for r in alignment["results"]
}

# ============================================================
# RECOVER EXISTING ABLATION RESULTS
# ============================================================

with open(ROOT / "revised_results.json") as f:
    original = json.load(f)["experiments"]

ablation_names = [
    "ablation_baseline",
    "ablation_focal",
    "ablation_weighted",
    "ablation_focal_weighted"
]

ablation_rows = []
frequency_rows = []
original_percode = []

for name in ablation_names:

    result = original[name]

    ablation_rows.append({
        "configuration": name,
        "micro_f1": result["micro_f1"],
        "macro_f1": result["macro_f1"],
        "micro_precision": result["micro_precision"],
        "micro_recall": result["micro_recall"]
    })

    assert len(result["per_class"]) == 50

    for row in result["per_class"]:

        original_percode.append({
            "configuration": name,
            **row
        })

    for group, values in (
        result["frequency_groups"].items()
    ):

        frequency_rows.append({
            "configuration": name,
            "frequency_group": group,
            **values
        })

pd.DataFrame(ablation_rows).to_csv(
    OUT / "original_ablation_metrics.csv",
    index=False
)

pd.DataFrame(frequency_rows).to_csv(
    OUT / "frequency_stratified_ablation.csv",
    index=False
)

pd.DataFrame(original_percode).to_csv(
    OUT / "original_ablation_percode.csv",
    index=False
)

print("Original ablation tables exported.")

# ============================================================
# TRAINING FREQUENCIES
# ============================================================

reference = original[
    "ablation_baseline"
]["per_class"]

freq_map = {
    str(r["code"]): int(r["train_support"])
    for r in reference
}

assert set(freq_map) == set(codes)

train_freq = np.array([
    freq_map[c] for c in codes
])

assert train_freq.min() == 3946
assert train_freq.max() == 30872
assert train_freq.sum() == 434261

print("Training frequency validation: PASS")

# ============================================================
# VERIFIED PREDICTION FILES
# ============================================================

files = {
    "BCE_seed42":
        ROOT / "multiseed_loss_checkpoints"
        / "BCE_seed42_test.npz",

    "BCE_seed43":
        ROOT / "multiseed_loss_checkpoints"
        / "BCE_seed43_test.npz",

    "BCE_seed44":
        ROOT / "multiseed_loss_checkpoints"
        / "BCE_seed44_test.npz",

    "TFIDF_LogReg":
        ROOT / "preds_tfidf_logreg.npz"
}

def digest(a):

    return hashlib.sha256(
        np.ascontiguousarray(a).tobytes()
    ).hexdigest()

def divide(a, b):

    return np.divide(
        a,
        b,
        out=np.zeros_like(a, dtype=float),
        where=(b != 0)
    )

all_rows = []
summaries = []

reference_y = None
reference_subject = None
reference_hadm = None

# ============================================================
# PROCESS EACH MODEL
# ============================================================

for name, path in files.items():

    print("\n" + "=" * 60)
    print("ANALYZING:", name)
    print("=" * 60, flush=True)

    assert verified.get(str(path)) in [
        "PASS_FULL_METADATA",
        "PASS_IDS_AND_LABEL_MATRIX"
    ], f"Prediction alignment not verified: {path}"

    with np.load(path, allow_pickle=False) as d:

        probs = d["probs"]
        y = d["y_true"].astype(np.int8)
        thresholds = d["thresholds"]

        subjects = d["subject_id"].astype(
            np.int64
        )

        admissions = d["hadm_id"].astype(
            np.int64
        )

        if "top_codes" in d.files:

            assert np.array_equal(
                d["top_codes"].astype(str),
                np.asarray(codes)
            )

    assert y.shape == (17126, 50)
    assert probs.shape == y.shape
    assert thresholds.shape == (50,)

    assert np.isfinite(probs).all()
    assert np.isfinite(thresholds).all()

    assert ((probs >= 0) & (probs <= 1)).all()
    assert ((thresholds >= 0) &
            (thresholds <= 1)).all()

    assert digest(subjects) == alignment[
        "test_subject_hash"
    ]

    assert digest(admissions) == alignment[
        "test_admission_hash"
    ]

    assert digest(y) == alignment[
        "test_label_matrix_hash"
    ]

    if reference_y is None:

        reference_y = y.copy()
        reference_subject = subjects.copy()
        reference_hadm = admissions.copy()

    else:

        assert np.array_equal(y, reference_y)

        assert np.array_equal(
            subjects, reference_subject
        )

        assert np.array_equal(
            admissions, reference_hadm
        )

    pred = (
        probs >= thresholds[None, :]
    ).astype(np.int8)

    # ========================================================
    # PER-CODE POINT ESTIMATES
    # ========================================================

    tp = ((y == 1) & (pred == 1))
    fp = ((y == 0) & (pred == 1))
    fn = ((y == 1) & (pred == 0))

    TP = tp.sum(axis=0)
    FP = fp.sum(axis=0)
    FN = fn.sum(axis=0)

    precision = divide(TP, TP + FP)
    recall = divide(TP, TP + FN)

    f1 = divide(
        2 * TP,
        2 * TP + FP + FN
    )

    micro_f1 = float(
        divide(
            2 * TP.sum(),
            2 * TP.sum() + FP.sum() + FN.sum()
        )
    )

    macro_f1 = float(f1.mean())

    # ========================================================
    # AGGREGATE COUNTS BY PATIENT
    # ========================================================

    patients, patient_index = np.unique(
        subjects, return_inverse=True
    )

    n_patients = len(patients)

    assert n_patients == 9163

    patient_tp = np.zeros(
        (n_patients, 50),
        dtype=np.float64
    )

    patient_fp = np.zeros_like(patient_tp)
    patient_fn = np.zeros_like(patient_tp)

    np.add.at(patient_tp, patient_index, tp)
    np.add.at(patient_fp, patient_index, fp)
    np.add.at(patient_fn, patient_index, fn)

    assert np.array_equal(
        patient_tp.sum(axis=0), TP
    )

    assert np.array_equal(
        patient_fp.sum(axis=0), FP
    )

    assert np.array_equal(
        patient_fn.sum(axis=0), FN
    )

    counts = np.concatenate([
        patient_tp,
        patient_fp,
        patient_fn
    ], axis=1)

    # ========================================================
    # PATIENT-LEVEL BOOTSTRAP
    # ========================================================

    rng = np.random.default_rng(SEED)

    boot = np.empty(
        (N_BOOT, 50),
        dtype=np.float64
    )

    # Use identical patient resampling across models.

    for begin in range(0, N_BOOT, 50):

        end = min(begin + 50, N_BOOT)

        weights = np.empty(
            (end - begin, n_patients),
            dtype=np.float64
        )

        for j in range(end - begin):

            sample = rng.integers(
                0,
                n_patients,
                size=n_patients
            )

            weights[j] = np.bincount(
                sample,
                minlength=n_patients
            )

        aggregated = weights @ counts

        btp = aggregated[:, :50]
        bfp = aggregated[:, 50:100]
        bfn = aggregated[:, 100:]

        boot[begin:end] = divide(
            2 * btp,
            2 * btp + bfp + bfn
        )

        if end % 500 == 0:

            print(
                f"Bootstrap {end}/{N_BOOT}",
                flush=True
            )

    lower = np.percentile(
        boot, 2.5, axis=0
    )

    upper = np.percentile(
        boot, 97.5, axis=0
    )

    # ========================================================
    # SAVE PER-CODE RESULTS
    # ========================================================

    for i, code in enumerate(codes):

        group = (
            "top10" if i < 10
            else "mid15" if i < 25
            else "tail25"
        )

        all_rows.append({
            "model": name,
            "rank": i + 1,
            "code": code,
            "frequency_group": group,
            "train_support": int(train_freq[i]),
            "test_support": int(TP[i] + FN[i]),
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "f1_ci_lower": float(lower[i]),
            "f1_ci_upper": float(upper[i]),
            "true_positive": int(TP[i]),
            "false_positive": int(FP[i]),
            "false_negative": int(FN[i]),
            "threshold": float(thresholds[i])
        })

    summaries.append({
        "model": name,
        "micro_f1": micro_f1,
        "macro_f1": macro_f1,
        "n_patients": n_patients,
        "n_documents": len(y),
        "bootstrap_repetitions": N_BOOT
    })

    print(
        f"Micro-F1={micro_f1:.4f} | "
        f"Macro-F1={macro_f1:.4f}",
        flush=True
    )

    print(
        "Completed:", name,
        flush=True
    )

# ============================================================
# EXPORT RESULTS
# ============================================================

df = pd.DataFrame(all_rows)

assert len(df) == 200

df.to_csv(
    OUT / "percode_bootstrap_results.csv",
    index=False
)

pd.DataFrame(summaries).to_csv(
    OUT / "percode_model_summary.csv",
    index=False
)

# Separate table for the primary BCE model.

primary = df[
    df["model"] == "BCE_seed42"
].copy()

primary.to_csv(
    OUT / "percode_BCE_seed42.csv",
    index=False
)

# ============================================================
# DESCRIPTIVE TRAINING-SEED VARIABILITY
# ============================================================

bce = df[
    df["model"].str.startswith("BCE_seed")
]

seed_summary = bce.groupby(
    ["rank", "code", "train_support"],
    as_index=False
).agg(
    mean_f1=("f1", "mean"),
    sd_f1=("f1", "std"),
    min_f1=("f1", "min"),
    max_f1=("f1", "max")
)

seed_summary.to_csv(
    OUT / "percode_BCE_seed_variability.csv",
    index=False
)

# ============================================================
# FIGURE 1: ORIGINAL ABLATION F1 VS FREQUENCY
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5))

styles = {
    "ablation_baseline": ("o", "BCE"),
    "ablation_focal": ("s", "Focal"),
    "ablation_weighted": ("^", "Weighted sampling"),
    "ablation_focal_weighted": (
        "x", "Focal + weighted"
    )
}

for name in ablation_names:

    rows = original[name]["per_class"]

    marker, label = styles[name]

    ax.scatter(
        [r["train_support"] for r in rows],
        [r["f1"] for r in rows],
        marker=marker,
        facecolors="none" if marker != "x" else None,
        edgecolors="black" if marker != "x" else None,
        color="black",
        alpha=0.75,
        s=30,
        label=label
    )

ax.set_xscale("log")
ax.set_xlabel("Training frequency per ICD-10 code")
ax.set_ylabel("Test F1-score")
ax.set_ylim(0, 1)
ax.legend(frameon=False)
ax.grid(alpha=0.15)

fig.tight_layout()

for ext in ["png", "pdf"]:

    fig.savefig(
        OUT / f"ablation_f1_vs_frequency.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# ============================================================
# FIGURE 2: BCE PER-CODE CONFIDENCE INTERVALS
# ============================================================

primary = primary.sort_values("train_support")

fig, ax = plt.subplots(figsize=(8, 5))

ax.vlines(
    primary["train_support"],
    primary["f1_ci_lower"],
    primary["f1_ci_upper"],
    color="gray",
    linewidth=0.8
)

ax.scatter(
    primary["train_support"],
    primary["f1"],
    color="black",
    s=24,
    label="BCE seed 42"
)

ax.set_xscale("log")
ax.set_xlabel("Training frequency per ICD-10 code")
ax.set_ylabel("Test F1-score")
ax.set_ylim(0, 1)
ax.legend(frameon=False)
ax.grid(alpha=0.15)

fig.tight_layout()

for ext in ["png", "pdf"]:

    fig.savefig(
        OUT / f"percode_f1_confidence_intervals.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# ============================================================
# SUMMARY
# ============================================================

report = {
    "status": "completed",
    "models": summaries,
    "bootstrap_unit": "patient",
    "bootstrap_repetitions": N_BOOT,
    "confidence_level": 0.95,
    "interval_method": "percentile",
    "interval_type": "pointwise",
    "bootstrap_seed": SEED,
    "n_codes": 50,
    "runtime_minutes": (time.time() - START) / 60
}

with open(
    OUT / "percode_analysis_summary.json", "w"
) as f:

    json.dump(report, f, indent=2)

print("\n===== FINAL SUMMARY =====")

print(
    pd.DataFrame(summaries).to_string(
        index=False
    )
)

print(
    "\nRuntime:",
    round(report["runtime_minutes"], 2),
    "minutes"
)

print("Saved results in:", OUT)

print(
    "ALL PER-CODE ANALYSES COMPLETED.",
    flush=True
)
