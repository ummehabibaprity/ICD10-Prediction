import os

os.environ["RUN_PHASE"] = "none"
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from transformers import AutoTokenizer
from lime.lime_text import LimeTextExplainer, IndexedString

import revised_pipeline as rp

# ============================================================
# SETTINGS
# ============================================================

START = time.time()

SEED = 42
N_PATIENTS = 50
LIME_SAMPLES = 300
SHAP_PERMUTATIONS = 8
SHAP_GROUPS = 48
TOP_FEATURES = 5
RANDOM_REPEATS = 20
N_BOOT = 2000
BATCH_SIZE = 16

ROOT = Path("outputs_revised")
OUT = ROOT / "reviewer_analysis"
OUT.mkdir(parents=True, exist_ok=True)

PROGRESS = OUT / "faithfulness_progress.json"
RESULT = OUT / "faithfulness_summary.json"

if RESULT.exists():
    previous = json.loads(RESULT.read_text())

    if previous.get("status") == "completed":
        print("Faithfulness evaluation already completed.")
        raise SystemExit(0)

if not torch.cuda.is_available():
    raise RuntimeError("An allocated CUDA GPU is required.")

device = torch.device("cuda")

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

print("GPU:", torch.cuda.get_device_name(device))
print("PyTorch:", torch.__version__)

# ============================================================
# LOAD EXISTING TRAINED MODEL
# ============================================================

ckpt_path = ROOT / "baseline_distilbert.pt"

ckpt = torch.load(
    ckpt_path,
    map_location="cpu",
    weights_only=False
)

codes = [str(c) for c in ckpt["top_codes"]]

assert codes == [str(c) for c in rp.top_codes]

model = rp.ICDClassifier(
    ckpt["model_name"]
).to(device)

model.load_state_dict(
    ckpt["state_dict"],
    strict=True
)

model.eval()

tok = AutoTokenizer.from_pretrained(
    ckpt["model_name"]
)

assert tok.mask_token_id is not None
assert len(rp.test_df) == 17126

print("Existing checkpoint loaded successfully.")
print("No model training will be performed.")

# ============================================================
# SAFE SAVING
# ============================================================

def save_json(path, obj):

    tmp = Path(str(path) + ".tmp")

    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)

    os.replace(tmp, path)

# ============================================================
# SAMPLE ONE DOCUMENT PER PATIENT
# ============================================================

subjects = rp.test_df[
    "subject_id"
].to_numpy()

patients = np.unique(subjects)

assert len(patients) == 9163

rng = np.random.default_rng(SEED)

selected_patients = rng.choice(
    patients,
    size=N_PATIENTS,
    replace=False
)

indices = []

for patient in selected_patients:

    candidates = np.flatnonzero(
        subjects == patient
    )

    indices.append(
        int(rng.choice(candidates))
    )

assert len(set(indices)) == N_PATIENTS
assert len(set(subjects[indices])) == N_PATIENTS

print("Selected patients:", N_PATIENTS)
print("One document per patient.")

# ============================================================
# MODEL PREDICTION
# ============================================================

@torch.inference_mode()
def predict_arrays(ids, masks):

    outputs = []

    for start in range(
        0, len(ids), BATCH_SIZE
    ):

        x = torch.as_tensor(
            ids[start:start+BATCH_SIZE],
            dtype=torch.long,
            device=device
        )

        am = torch.as_tensor(
            masks[start:start+BATCH_SIZE],
            dtype=torch.long,
            device=device
        )

        logits = model(x, am)

        outputs.append(
            torch.sigmoid(logits)
            .float().cpu().numpy()
        )

    return np.concatenate(
        outputs, axis=0
    )

def encode(text):

    ids, am = rp.tokenize_head_tail(
        text,
        tok,
        rp.HEAD_TOKENS,
        rp.TAIL_TOKENS,
        rp.MAX_LENGTH
    )

    return (
        np.asarray(ids),
        np.asarray(am)
    )

def predict_texts(texts):

    all_ids = []
    all_masks = []

    for text in texts:

        ids, am = encode(text)

        all_ids.append(ids)
        all_masks.append(am)

    return predict_arrays(
        np.asarray(all_ids),
        np.asarray(all_masks)
    )

# ============================================================
# FAITHFULNESS METRICS
# ============================================================

def summarize_perturbations(
    original,
    selected_removed,
    selected_kept,
    random_removed,
    random_kept
):

    comp = (
        original - selected_removed
    )

    suff = (
        original - selected_kept
    )

    random_comp = float(
        original - np.mean(random_removed)
    )

    random_suff = float(
        original - np.mean(random_kept)
    )

    return {
        "original_probability":
            float(original),

        "comprehensiveness":
            float(comp),

        "random_comprehensiveness":
            random_comp,

        "comprehensiveness_advantage":
            float(comp - random_comp),

        "sufficiency_gap":
            float(suff),

        "random_sufficiency_gap":
            random_suff,

        "sufficiency_advantage":
            float(random_suff - suff)
    }

# ============================================================
# LIME FAITHFULNESS
# ============================================================

def evaluate_lime(
    text, target, original, seed
):

    local_rng = np.random.default_rng(seed)

    explainer = LimeTextExplainer(
        class_names=codes,
        random_state=seed,
        bow=True
    )

    explanation = explainer.explain_instance(
        text,
        predict_texts,
        labels=[target],
        num_features=10,
        num_samples=LIME_SAMPLES
    )

    indexed = IndexedString(
        text,
        split_expression=r"\W+",
        bow=True
    )

    n_features = indexed.num_words()

    ranked = sorted(
        [
            (int(i), float(w))
            for i, w in
            explanation.local_exp[target]
            if w > 0
        ],
        key=lambda x: x[1],
        reverse=True
    )

    k = min(
        TOP_FEATURES,
        len(ranked)
    )

    if k == 0:

        return {
            "status": "no_positive_features"
        }

    selected = np.asarray(
        [i for i, _ in ranked[:k]],
        dtype=int
    )

    all_features = np.arange(
        n_features
    )

    def remove(features):

        return indexed.inverse_removing(
            np.asarray(features, dtype=int)
        )

    def keep(features):

        remove_ids = np.setdiff1d(
            all_features,
            features
        )

        return remove(remove_ids)

    perturbations = [
        remove(selected),
        keep(selected)
    ]

    for _ in range(RANDOM_REPEATS):

        random_features = local_rng.choice(
            all_features,
            size=k,
            replace=False
        )

        perturbations.append(
            remove(random_features)
        )

        perturbations.append(
            keep(random_features)
        )

    probabilities = predict_texts(
        perturbations
    )[:, target]

    result = summarize_perturbations(
        original,
        probabilities[0],
        probabilities[1],
        probabilities[2::2],
        probabilities[3::2]
    )

    result.update({
        "status": "completed",
        "features_removed_or_kept": k,
        "available_features": n_features,
        "perturbation": "word_type_removal",
        "local_surrogate_r2":
            float(explanation.score)
    })

    return result

# ============================================================
# GROUPED-TOKEN SHAP FAITHFULNESS
# ============================================================

def evaluate_shap(
    ids, am, target, original, seed
):

    local_rng = np.random.default_rng(seed)

    special_ids = {
        tok.cls_token_id,
        tok.sep_token_id,
        tok.pad_token_id
    }

    visible = [
        int(p)
        for p in np.flatnonzero(am == 1)
        if ids[p] not in special_ids
    ]

    if not visible:

        return {
            "status": "no_visible_tokens"
        }

    # Match the original grouping implementation.

    chunk_size = max(
        1, len(visible) // SHAP_GROUPS
    )

    groups = [
        np.asarray(
            visible[i:i+chunk_size]
        )
        for i in range(
            0, len(visible), chunk_size
        )
    ]

    m = len(groups)

    def predict_flags(flags):

        flags = np.asarray(flags)

        token_batch = np.repeat(
            ids[None, :],
            len(flags),
            axis=0
        )

        masks = np.repeat(
            am[None, :],
            len(flags),
            axis=0
        )

        for r, flag in enumerate(flags):

            for j, positions in enumerate(groups):

                if flag[j] == 0:

                    token_batch[
                        r, positions
                    ] = tok.mask_token_id

        return predict_arrays(
            token_batch, masks
        )[:, target]

    # Permutation-based approximation of grouped
    # Shapley values, with forward and reverse paths.

    values = np.zeros(m, dtype=float)

    base = float(
        predict_flags(
            np.zeros((1, m))
        )[0]
    )

    paths = 0

    for _ in range(SHAP_PERMUTATIONS):

        order = local_rng.permutation(m)

        for permutation in [
            order, order[::-1]
        ]:

            flags = np.zeros(
                (m+1, m),
                dtype=np.int8
            )

            for step, group in enumerate(
                permutation, start=1
            ):

                flags[step] = flags[step-1]
                flags[step, group] = 1

            probabilities = predict_flags(flags)

            increments = np.diff(
                probabilities.astype(float)
            )

            values[permutation] += increments
            paths += 1

    values /= paths

    reconstructed = (
        base + values.sum()
    )

    additivity_error = abs(
        reconstructed - original
    )

    if additivity_error > 0.02:

        raise RuntimeError(
            "Grouped SHAP additivity check failed."
        )

    ranked = [
        int(i)
        for i in np.argsort(values)[::-1]
        if values[i] > 0
    ]

    k = min(
        TOP_FEATURES,
        len(ranked)
    )

    if k == 0:

        return {
            "status": "no_positive_features"
        }

    selected = np.asarray(
        ranked[:k], dtype=int
    )

    removed = np.ones(m, dtype=np.int8)
    removed[selected] = 0

    kept = np.zeros(m, dtype=np.int8)
    kept[selected] = 1

    flags = [removed, kept]

    # Match random groups to selected group sizes,
    # including the shorter final group if present.

    group_sizes = np.array([
        len(g) for g in groups
    ])

    for _ in range(RANDOM_REPEATS):

        random_selected = []

        for size in np.unique(
            group_sizes[selected]
        ):

            n = int(
                (group_sizes[selected] == size).sum()
            )

            candidates = np.flatnonzero(
                group_sizes == size
            )

            random_selected.extend(
                local_rng.choice(
                    candidates,
                    size=n,
                    replace=False
                ).tolist()
            )

        random_removed = np.ones(
            m, dtype=np.int8
        )

        random_removed[random_selected] = 0

        random_kept = np.zeros(
            m, dtype=np.int8
        )

        random_kept[random_selected] = 1

        flags.extend([
            random_removed,
            random_kept
        ])

    probabilities = predict_flags(flags)

    result = summarize_perturbations(
        original,
        probabilities[0],
        probabilities[1],
        probabilities[2::2],
        probabilities[3::2]
    )

    result.update({
        "status": "completed",
        "features_removed_or_kept": k,
        "available_features": m,
        "selected_token_count": int(
            group_sizes[selected].sum()
        ),
        "perturbation": "grouped_token_masking",
        "shapley_paths": paths,
        "additivity_error":
            float(additivity_error)
    })

    return result

# ============================================================
# RESUME EXISTING EVALUATION
# ============================================================

metadata = {
    "model": "baseline_distilbert.pt",
    "seed": SEED,
    "n_patients": N_PATIENTS,
    "lime_samples": LIME_SAMPLES,
    "shap_groups_requested": SHAP_GROUPS,
    "shap_permutations": SHAP_PERMUTATIONS,
    "top_features": TOP_FEATURES,
    "random_repeats": RANDOM_REPEATS,
    "bootstrap_repetitions": N_BOOT
}

records = []

if PROGRESS.exists():

    previous = json.loads(
        PROGRESS.read_text()
    )

    assert previous["metadata"] == metadata

    records = previous["records"]

    print(
        "Resuming from",
        len(records),
        "completed documents."
    )

completed = {
    int(r["sample_number"])
    for r in records
}

# ============================================================
# EVALUATE PATIENT SAMPLE
# ============================================================

for number, idx in enumerate(indices, 1):

    if number in completed:

        continue

    sample_start = time.time()

    text = str(
        rp.test_df.iloc[idx]["text"]
    )

    ids, am = encode(text)

    probs = predict_arrays(
        ids[None, :],
        am[None, :]
    )[0]

    target = int(np.argmax(probs))

    original = float(probs[target])

    lime = evaluate_lime(
        text,
        target,
        original,
        SEED + number
    )

    grouped_shap = evaluate_shap(
        ids,
        am,
        target,
        original,
        SEED + number
    )

    records.append({
        "sample_number": number,
        "original_probability": original,
        "LIME": lime,
        "Grouped_SHAP": grouped_shap
    })

    # No clinical text or patient identifiers saved.

    save_json(
        PROGRESS,
        {
            "metadata": metadata,
            "records": records
        }
    )

    print(
        f"Document {number}/{N_PATIENTS} | "
        f"LIME={lime['status']} | "
        f"SHAP={grouped_shap['status']} | "
        f"seconds={time.time()-sample_start:.1f}",
        flush=True
    )

# ============================================================
# PATIENT-LEVEL BOOTSTRAP
# ============================================================

def bootstrap_ci(values):

    values = np.asarray(
        values, dtype=float
    )

    if len(values) == 0:

        return None

    local_rng = np.random.default_rng(SEED)

    sample = local_rng.integers(
        0,
        len(values),
        size=(N_BOOT, len(values))
    )

    estimates = values[sample].mean(axis=1)

    return {
        "mean": float(values.mean()),
        "sd": float(
            values.std(ddof=1)
        ) if len(values) > 1 else 0.0,
        "ci_lower": float(
            np.percentile(estimates, 2.5)
        ),
        "ci_upper": float(
            np.percentile(estimates, 97.5)
        )
    }

# ============================================================
# AGGREGATE RESULTS
# ============================================================

summary_rows = []
detail_rows = []

metric_names = [
    "comprehensiveness",
    "random_comprehensiveness",
    "comprehensiveness_advantage",
    "sufficiency_gap",
    "random_sufficiency_gap",
    "sufficiency_advantage"
]

for method in [
    "LIME", "Grouped_SHAP"
]:

    valid = [
        r[method]
        for r in records
        if r[method]["status"] == "completed"
    ]

    for r in records:

        detail_rows.append({
            "method": method,
            "sample_number": r["sample_number"],
            **r[method]
        })

    for metric in metric_names:

        estimate = bootstrap_ci([
            r[metric]
            for r in valid
        ])

        if estimate is None:

            continue

        summary_rows.append({
            "method": method,
            "metric": metric,
            "n_evaluated": len(valid),
            "n_excluded": (
                N_PATIENTS - len(valid)
            ),
            **estimate
        })

summary = pd.DataFrame(summary_rows)

assert len(records) == N_PATIENTS

summary.to_csv(
    OUT / "faithfulness_metrics.csv",
    index=False
)

pd.DataFrame(detail_rows).to_csv(
    OUT / "faithfulness_per_document.csv",
    index=False
)

# ============================================================
# FINAL FIGURE
# ============================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 5))

plot = summary[
    summary["metric"].isin([
        "comprehensiveness_advantage",
        "sufficiency_advantage"
    ])
].reset_index(drop=True)

if not plot.empty:

    x = np.arange(len(plot))

    y = plot["mean"].to_numpy()

    lower = np.maximum(
        0, y - plot["ci_lower"].to_numpy()
    )

    upper = np.maximum(
        0, plot["ci_upper"].to_numpy() - y
    )

    ax.bar(
        x, y,
        color="lightgray",
        edgecolor="black"
    )

    ax.errorbar(
        x, y,
        yerr=[lower, upper],
        fmt="none",
        color="black",
        capsize=4
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [
            f"{r.method}\n"
            f"{r.metric.replace('_advantage','')}"
            for r in plot.itertuples()
        ],
        fontsize=9
    )

ax.axhline(
    0, color="black", linewidth=0.8
)

ax.set_ylabel(
    "Mean probability advantage over random"
)

ax.set_title(
    "Explanation Faithfulness"
)

fig.tight_layout()

for ext in ["png", "pdf"]:

    fig.savefig(
        OUT / f"explanation_faithfulness.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# ============================================================
# SAVE FINAL REPORT
# ============================================================

report = {
    "status": "completed",
    "metadata": metadata,
    "gpu": torch.cuda.get_device_name(device),
    "n_documents": len(records),
    "sampling": "one document per sampled patient",
    "confidence_interval_method":
        "patient-level percentile bootstrap",
    "confidence_level": 0.95,
    "metrics": summary_rows,
    "session_runtime_minutes":
        (time.time() - START) / 60
}

save_json(RESULT, report)

print("\n===== FINAL FAITHFULNESS RESULTS =====")

print(
    summary.to_string(index=False)
)

print(
    "\nRuntime:",
    round(
        report["session_runtime_minutes"], 2
    ),
    "minutes"
)

print("Saved:", RESULT)

print(
    "ALL FAITHFULNESS ANALYSES COMPLETED.",
    flush=True
)
