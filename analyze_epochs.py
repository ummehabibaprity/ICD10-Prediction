import os
import json
import csv
import time
import gc
import torch
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

START = time.time()

OUT_DIR = Path("outputs_revised")
FIG_DIR = OUT_DIR / "figures"

FIG_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_EPOCHS = 5

# ============================================================
# DISCOVER CHECKPOINTS
# ============================================================

ckpt_files = sorted(OUT_DIR.rglob("*.pt"))

# Exclude backup and intermediate resume checkpoints

ckpt_files = [
    p for p in ckpt_files
    if not any(
        part.lower().startswith("backup")
        for part in p.parts
    )
    and "resume" not in p.name.lower()
]

print(f"Found {len(ckpt_files)} checkpoint files.", flush=True)

# ============================================================
# HISTORY EXTRACTION
# ============================================================

F1_KEYS = [
    "dev_micro_f1_at_0.5",
    "dev_micro_f1_at_05",
    "dev_micro_at_0.5",
    "dev_micro_f1",
    "dev_micro"
]

LOSS_KEYS = [
    "train_loss",
    "training_loss",
    "loss"
]

def find_key(record, keys):
    for key in keys:
        if key in record:
            return record[key]
    return None

def extract_history(history):

    if isinstance(history, dict):

        f1 = find_key(history, F1_KEYS)

        if f1 is None:
            return None

        f1 = [float(x) for x in f1]

        epochs = history.get(
            "epoch",
            history.get(
                "epochs",
                list(range(1, len(f1) + 1))
            )
        )

        epochs = [int(e) for e in epochs]

        losses = find_key(history, LOSS_KEYS)

        if losses is not None:
            losses = [float(x) for x in losses]

        return epochs, f1, losses

    if isinstance(history, list):

        epochs = []
        f1 = []
        losses = []

        for i, record in enumerate(history):

            if not isinstance(record, dict):
                return None

            score = find_key(record, F1_KEYS)

            if score is None:
                return None

            epochs.append(
                int(record.get("epoch", i + 1))
            )

            f1.append(float(score))

            loss = find_key(record, LOSS_KEYS)

            losses.append(
                float(loss) if loss is not None else None
            )

        return epochs, f1, losses

    return None

# ============================================================
# CLASSIFY EXPERIMENTS
# ============================================================

def experiment_group(tag):

    name = tag.lower()

    if "multiseed" in name or "seed" in name:
        return "Multi-seed text selection"

    if "prep_" in name:
        return "Text selection"

    if "baseline_" in name:
        return "Architecture comparison"

    if "loss_" in name:
        return "Loss-function comparison"

    if any(x in name for x in [
        "focal", "weighted", "sampler",
        "imbalance", "optimization"
    ]):
        return "Imbalance-aware optimization"

    return "Other experiments"

# ============================================================
# READ CHECKPOINT HISTORIES
# ============================================================

summary = {}
skipped = []
warnings = []

for path in ckpt_files:

    tag = str(
        path.relative_to(OUT_DIR).with_suffix("")
    )

    print(f"\nReading: {tag}", flush=True)

    try:

        # Only load trusted locally generated checkpoints

        ckpt = torch.load(
            path,
            map_location="cpu",
            weights_only=False
        )

        if not isinstance(ckpt, dict):
            skipped.append({
                "file": str(path),
                "reason": "Checkpoint is not a dictionary"
            })
            continue

        history = ckpt.get("history")

        # Recover histories stored inside metrics
        if history is None:
            metrics = ckpt.get("metrics", {})
            if isinstance(metrics, dict):
                history = metrics.get("history")

        if history is None:
            skipped.append({
                "file": str(path),
                "reason": "No training history"
            })
            continue

        extracted = extract_history(history)

        if extracted is None:
            skipped.append({
                "file": str(path),
                "reason": "Unrecognized history format"
            })
            continue

        epochs, dev_f1, train_loss = extracted

        if not epochs or len(epochs) != len(dev_f1):
            skipped.append({
                "file": str(path),
                "reason": "Invalid history lengths"
            })
            continue

        if (
            not np.all(np.isfinite(dev_f1))
            or any(x < 0 or x > 1 for x in dev_f1)
        ):
            skipped.append({
                "file": str(path),
                "reason": "Invalid F1 values"
            })
            continue

        if epochs != sorted(set(epochs)):
            skipped.append({
                "file": str(path),
                "reason": "Invalid epoch ordering"
            })
            continue

        best_idx = int(np.argmax(dev_f1))
        observed_best_epoch = epochs[best_idx]

        saved_best_epoch = ckpt.get("best_epoch")

        if saved_best_epoch is not None:
            saved_best_epoch = int(saved_best_epoch)

            if saved_best_epoch != observed_best_epoch:
                warnings.append({
                    "file": str(path),
                    "saved_best_epoch": saved_best_epoch,
                    "observed_best_epoch": observed_best_epoch
                })

        by_epoch = dict(zip(epochs, dev_f1))

        complete_five_epochs = all(
            e in by_epoch for e in range(1, 6)
        ) and epochs[-1] == EXPECTED_EPOCHS

        gain_1_to_5 = (
            by_epoch[5] - by_epoch[1]
            if 1 in by_epoch and 5 in by_epoch
            else None
        )

        gain_4_to_5 = (
            by_epoch[5] - by_epoch[4]
            if 4 in by_epoch and 5 in by_epoch
            else None
        )

        summary[tag] = {
            "group": experiment_group(tag),
            "checkpoint": str(path),
            "epochs": epochs,
            "n_recorded_epochs": len(epochs),
            "complete_five_epoch_history": complete_five_epochs,

            "dev_f1_per_epoch": dev_f1,
            "train_loss_per_epoch": train_loss,

            "best_epoch": observed_best_epoch,
            "saved_best_epoch": saved_best_epoch,
            "best_dev_f1": float(max(dev_f1)),

            "first_recorded_f1": dev_f1[0],
            "last_recorded_f1": dev_f1[-1],

            "f1_at_epoch1": by_epoch.get(1),
            "f1_at_epoch4": by_epoch.get(4),
            "f1_at_epoch5": by_epoch.get(5),

            "gain_epoch1_to_5": gain_1_to_5,
            "gain_epoch4_to_5": gain_4_to_5,

            "best_before_epoch5": (
                observed_best_epoch < 5
                if complete_five_epochs else None
            ),

            "best_at_epoch5": (
                observed_best_epoch == 5
                if complete_five_epochs else None
            ),

            "improved_from_epoch4_to_5": (
                gain_4_to_5 > 0
                if gain_4_to_5 is not None else None
            )
        }

        print(
            f"  Group: {experiment_group(tag)}",
            flush=True
        )

        print(
            f"  Epochs: {epochs} | "
            f"Best epoch: {observed_best_epoch} | "
            f"Best dev F1: {max(dev_f1):.4f}",
            flush=True
        )

        if gain_4_to_5 is not None:
            print(
                f"  Epoch 4 -> 5 gain: "
                f"{gain_4_to_5:+.4f}",
                flush=True
            )

    except Exception as e:

        skipped.append({
            "file": str(path),
            "reason": str(e)
        })

        print(f"  SKIPPED: {e}", flush=True)

    finally:

        if "ckpt" in locals():
            del ckpt

        gc.collect()

# ============================================================
# AGGREGATE RESULTS
# ============================================================

complete = {
    tag: s for tag, s in summary.items()
    if s["complete_five_epoch_history"]
}

n_total = len(complete)

n_best_before5 = sum(
    s["best_before_epoch5"]
    for s in complete.values()
)

n_best_at5 = sum(
    s["best_at_epoch5"]
    for s in complete.values()
)

n_improved_at5 = sum(
    s["improved_from_epoch4_to_5"]
    for s in complete.values()
)

gains_1_5 = [
    s["gain_epoch1_to_5"]
    for s in complete.values()
]

gains_4_5 = [
    s["gain_epoch4_to_5"]
    for s in complete.values()
]

def mean_or_none(values):
    return float(np.mean(values)) if values else None

aggregate = {
    "checkpoints_discovered": len(ckpt_files),
    "histories_extracted": len(summary),
    "complete_five_epoch_histories": n_total,
    "skipped_checkpoints": len(skipped),

    "best_before_epoch5": n_best_before5,
    "best_at_epoch5": n_best_at5,
    "improved_from_epoch4_to_5": n_improved_at5,

    "mean_gain_epoch1_to_5": mean_or_none(gains_1_5),
    "mean_gain_epoch4_to_5": mean_or_none(gains_4_5),

    "interpretation": (
        "Best observed validation performance within "
        "the fixed five-epoch budget does not "
        "establish convergence or optimal training duration."
    )
}

print("\n===== EPOCH ANALYSIS SUMMARY =====", flush=True)

print(json.dumps(aggregate, indent=2), flush=True)

# ============================================================
# SAVE JSON RESULTS
# ============================================================

json_path = OUT_DIR / "epoch_analysis.json"

output = {
    "aggregate": aggregate,
    "runs": summary,
    "skipped_checkpoints": skipped,
    "warnings": warnings
}

with open(str(json_path) + ".tmp", "w") as f:
    json.dump(output, f, indent=2)

os.replace(str(json_path) + ".tmp", json_path)

# ============================================================
# SAVE CSV RESULTS
# ============================================================

csv_path = OUT_DIR / "epoch_analysis_summary.csv"

fields = [
    "run",
    "group",
    "n_recorded_epochs",
    "complete_five_epoch_history",
    "best_epoch",
    "best_dev_f1",
    "f1_at_epoch1",
    "f1_at_epoch4",
    "f1_at_epoch5",
    "gain_epoch1_to_5",
    "gain_epoch4_to_5",
    "best_before_epoch5",
    "best_at_epoch5",
    "improved_from_epoch4_to_5"
]

with open(csv_path, "w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fields
    )

    writer.writeheader()

    for tag, s in summary.items():

        row = {"run": tag}

        for key in fields[1:]:
            row[key] = s.get(key)

        writer.writerow(row)

# ============================================================
# PUBLICATION-QUALITY FIGURES
# ============================================================

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 8,
    "pdf.fonttype": 42
})

markers = [
    "o", "s", "^", "D",
    "v", "P", "X", "*"
]

styles = [
    "-", "--", "-.", ":"
]

groups = sorted(set(
    s["group"] for s in summary.values()
))

for group in groups:

    runs = {
        tag: s for tag, s in summary.items()
        if s["group"] == group
    }

    fig, ax = plt.subplots(
        figsize=(8.5, 5.5)
    )

    for i, (tag, s) in enumerate(runs.items()):

        ax.plot(
            s["epochs"],
            s["dev_f1_per_epoch"],
            marker=markers[i % len(markers)],
            linestyle=styles[i % len(styles)],
            linewidth=1.5,
            markersize=5,
            color=str(0.1 + 0.6 * (i % 7) / 6),
            label=Path(tag).name
        )

    ax.set_xlabel("Training Epoch")

    ax.set_ylabel(
        "Development Micro-F1"
    )

    ax.set_title(group)

    ax.set_xticks(sorted(set(
        e for s in runs.values()
        for e in s["epochs"]
    )))

    ax.grid(
        True,
        linestyle=":",
        alpha=0.35
    )

    ax.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=False
    )

    fig.tight_layout()

    safe_name = (
        group.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    png = FIG_DIR / f"epochs_{safe_name}.png"
    pdf = FIG_DIR / f"epochs_{safe_name}.pdf"

    fig.savefig(
        png,
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        pdf,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {png}", flush=True)
    print(f"Saved: {pdf}", flush=True)

# ============================================================
# FINAL CONFIRMATION
# ============================================================

print(f"\nSaved: {json_path}", flush=True)
print(f"Saved: {csv_path}", flush=True)

print(
    f"Runtime: {(time.time()-START)/60:.2f} minutes",
    flush=True
)

if not summary:
    raise RuntimeError(
        "No usable training histories were found. "
        "Inspect skipped_checkpoints in epoch_analysis.json."
    )

print("ALL EPOCH ANALYSIS COMPLETED.", flush=True)
