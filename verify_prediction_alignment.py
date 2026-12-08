import os

# Prevent this analysis from using the GPU.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["RUN_PHASE"] = "none"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import hashlib
from pathlib import Path

import numpy as np
import revised_pipeline as rp

ROOT = Path("outputs_revised")

OUT = ROOT / "reviewer_analysis"
OUT.mkdir(parents=True, exist_ok=True)

RESULT = OUT / "prediction_alignment.json"

def build_reference(df):

    y = np.zeros(
        (len(df), rp.TOP_K),
        dtype=np.int8
    )

    for i, codes in enumerate(df["codes"]):

        for c in codes:

            if c in rp.label_to_index:

                y[i, rp.label_to_index[c]] = 1

    return {
        "subject_id": df.subject_id.to_numpy(
            dtype=np.int64
        ),
        "hadm_id": df.hadm_id.to_numpy(
            dtype=np.int64
        ),
        "y_true": y,
        "top_codes": np.asarray(
            rp.top_codes, dtype=str
        )
    }

refs = {
    "dev": build_reference(rp.dev_df),
    "test": build_reference(rp.test_df)
}

assert len(rp.dev_df) == 17158
assert len(rp.test_df) == 17126
assert rp.TOP_K == 50

assert len(set(
    refs["test"]["subject_id"]
)) == 9163

assert set(
    refs["dev"]["subject_id"]
).isdisjoint(
    refs["test"]["subject_id"]
)

def digest(a):

    return hashlib.sha256(
        np.ascontiguousarray(a).tobytes()
    ).hexdigest()

files = sorted(
    p for p in ROOT.rglob("*.npz")
    if not any(
        part.startswith("backup")
        for part in p.parts
    )
    and OUT not in p.parents
)

results = []

print("\n===== PREDICTION ALIGNMENT =====")

for path in files:

    row = {
        "file": str(path),
        "status": "NOT_VERIFIED"
    }

    try:

        with np.load(
            path, allow_pickle=False
        ) as d:

            y = d["y_true"]
            probs = d["probs"]

            if y.shape == (17158, 50):

                split = "dev"

            elif y.shape == (17126, 50):

                split = "test"

            else:

                raise ValueError(
                    f"Unexpected shape: {y.shape}"
                )

            ref = refs[split]

            row["split"] = split

            row["probability_shape_match"] = (
                probs.shape == y.shape
            )

            row["probabilities_finite"] = bool(
                np.isfinite(probs).all()
            )

            row["probabilities_in_range"] = bool(
                ((probs >= 0) &
                 (probs <= 1)).all()
            )

            row["ground_truth_match"] = bool(
                np.array_equal(
                    y, ref["y_true"]
                )
            )

            row["label_mismatches"] = int(
                np.count_nonzero(
                    y != ref["y_true"]
                )
            )

            for key in [
                "subject_id",
                "hadm_id",
                "top_codes"
            ]:

                if key in d.files:

                    row[key + "_match"] = bool(
                        np.array_equal(
                            d[key], ref[key]
                        )
                    )

                else:

                    row[key + "_match"] = None

            if "thresholds" in d.files:

                thr = d["thresholds"]

                row["thresholds_valid"] = bool(
                    thr.shape == (50,)
                    and np.isfinite(thr).all()
                    and ((thr >= 0) &
                         (thr <= 1)).all()
                )

            else:

                row["thresholds_valid"] = None

            invalid = (
                not row["probability_shape_match"]
                or not row["probabilities_finite"]
                or not row["probabilities_in_range"]
                or not row["ground_truth_match"]
                or row["subject_id_match"] is False
                or row["hadm_id_match"] is False
                or row["top_codes_match"] is False
                or row["thresholds_valid"] is False
            )

            if invalid:

                row["status"] = "FAIL"

            elif (
                row["subject_id_match"] is None
                or row["hadm_id_match"] is None
            ):

                row["status"] = (
                    "PARTIAL_MISSING_IDS"
                )

            elif row["top_codes_match"] is None:

                row["status"] = (
                    "PASS_IDS_AND_LABEL_MATRIX"
                )

            else:

                row["status"] = (
                    "PASS_FULL_METADATA"
                )

    except Exception as e:

        row["status"] = "ERROR"
        row["error"] = str(e)

    results.append(row)

    print(
        path.name,
        "|",
        row["status"]
    )

# Direct comparison of the corrected
# three text-selection strategies.

required = [
    "preds_A_raw.npz",
    "preds_B_raw.npz",
    "preds_C_filt.npz"
]

primary = {
    Path(r["file"]).name: r
    for r in results
    if Path(r["file"]).parent == ROOT
    and Path(r["file"]).name in required
}

primary_pass = (
    len(primary) == 3
    and all(
        primary[name]["status"] in [
            "PASS_IDS_AND_LABEL_MATRIX",
            "PASS_FULL_METADATA"
        ]
        for name in required
    )
)

summary = {
    "n_test_notes": 17126,
    "n_test_patients": 9163,
    "top_codes": [
        str(c) for c in rp.top_codes
    ],
    "test_subject_hash": digest(
        refs["test"]["subject_id"]
    ),
    "test_admission_hash": digest(
        refs["test"]["hadm_id"]
    ),
    "test_label_matrix_hash": digest(
        refs["test"]["y_true"]
    ),
    "primary_text_selection_alignment_pass":
        primary_pass,
    "files_checked": len(results),
    "results": results
}

tmp = Path(str(RESULT) + ".tmp")

with open(tmp, "w") as f:

    json.dump(summary, f, indent=2)

os.replace(tmp, RESULT)

print("\n===== SUMMARY =====")

for status in sorted(set(
    r["status"] for r in results
)):

    print(
        status,
        sum(
            r["status"] == status
            for r in results
        )
    )

print(
    "\nA_raw / B_raw / C_filt alignment:",
    "PASS" if primary_pass else "FAIL"
)

print("Saved:", RESULT)
print("PREDICTION ALIGNMENT CHECK COMPLETED.")
