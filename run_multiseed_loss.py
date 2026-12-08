import os
import json
import time
import gc
import random
import hashlib
import fcntl
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import (
    f1_score,
    precision_recall_fscore_support
)

# Prevent accidental duplicate execution
OUT = Path("outputs_revised").resolve()
OUT.mkdir(parents=True, exist_ok=True)

lock = open(OUT / "multiseed_loss.lock", "w")

try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit(
        "Another multi-seed loss experiment is already running."
    )

import revised_pipeline as rp

# ============================================================
# EXPERIMENT SETTINGS
# ============================================================

MODEL_NAME = "distilbert-base-uncased"
SEEDS = [42, 43, 44]
EPOCHS = 5
BATCH_SIZE = 32
LR = 2e-5

CONFIGS = {
    "BCE": {
        "kind": "bce"
    },
    "BCE_pos_weight": {
        "kind": "weighted_bce"
    },
    "Focal_a075_g1": {
        "kind": "focal",
        "alpha": 0.75,
        "gamma": 1
    }
}

CKPT_DIR = OUT / "multiseed_loss_checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

RESULT_PATH = OUT / "multiseed_loss_results.json"
SUMMARY_PATH = OUT / "multiseed_loss_summary.json"
TEST_PATH = OUT / "multiseed_loss_selected_test.json"
OLD_RESULTS = OUT / "loss_sweep_devonly.json"

START = time.time()

device = torch.device(rp.device)

if device.type != "cuda":
    raise RuntimeError("CUDA GPU is required.")

print("Using GPU:", torch.cuda.get_device_name(device))
print("Seeds:", SEEDS)
print("Epochs per run:", EPOCHS)
print("Configurations:", list(CONFIGS))

# ============================================================
# VERIFY DATA PARTITIONS
# ============================================================

assert len(rp.train_df) == 80818
assert len(rp.dev_df) == 17158
assert len(rp.test_df) == 17126
assert rp.TOP_K == 50

train_ids = set(rp.train_df.subject_id)
dev_ids = set(rp.dev_df.subject_id)
test_ids = set(rp.test_df.subject_id)

assert train_ids.isdisjoint(dev_ids)
assert train_ids.isdisjoint(test_ids)
assert dev_ids.isdisjoint(test_ids)

top_codes = [str(c) for c in rp.top_codes]

assert len(top_codes) == rp.TOP_K

for i, code in enumerate(rp.top_codes):
    assert rp.label_to_index[code] == i

print("Patient partitions and label order: PASS")

# ============================================================
# REPRODUCIBILITY
# ============================================================

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device)
    }

def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"], device)

# Identify the existing cohort and label ordering

def split_signature(df):
    h = hashlib.sha256()

    h.update(
        df[["subject_id", "hadm_id"]]
        .to_numpy(dtype=np.int64)
        .tobytes()
    )

    for codes in df["codes"]:
        indices = sorted(
            set(
                rp.label_to_index[c]
                for c in codes
                if c in rp.label_to_index
            )
        )
        h.update(bytes(indices))
        h.update(b"\xff")

    return h.hexdigest()

pipeline_hash = hashlib.sha256(
    Path(rp.__file__).read_bytes()
).hexdigest()

metadata = {
    "model": MODEL_NAME,
    "seeds": SEEDS,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LR,
    "optimizer": "AdamW",
    "configs": CONFIGS,
    "top_codes": top_codes,
    "checkpoint_selection": "dev_micro_f1_at_0.5",
    "threshold_selection": "development_only",
    "pipeline_sha256": pipeline_hash,
    "train_signature": split_signature(rp.train_df),
    "dev_signature": split_signature(rp.dev_df),
    "test_signature": split_signature(rp.test_df)
}

# ============================================================
# ATOMIC SAVING
# ============================================================

def save_json(path, obj):
    tmp = Path(str(path) + ".tmp")

    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)

    os.replace(tmp, path)

def save_checkpoint(path, obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)

def save_predictions(path, probs, labels, thresholds, df):
    tmp = Path(str(path) + ".tmp")

    with open(tmp, "wb") as f:
        np.savez_compressed(
            f,
            probs=probs,
            y_true=labels,
            thresholds=thresholds,
            subject_id=df.subject_id.to_numpy(dtype=np.int64),
            hadm_id=df.hadm_id.to_numpy(dtype=np.int64),
            top_codes=np.asarray(top_codes)
        )

    os.replace(tmp, path)

def cpu_state(model):
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
    }

# ============================================================
# TOKENIZER AND DATASETS
# ============================================================

tok = AutoTokenizer.from_pretrained(MODEL_NAME)

if tok.pad_token is None:
    tok.pad_token = tok.eos_token or tok.sep_token

train_ds = rp.ICDDataset(rp.train_df, tok)
dev_ds = rp.ICDDataset(rp.dev_df, tok)

train_ld = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

dev_ld = DataLoader(
    dev_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ============================================================
# LOSS FUNCTIONS
# ============================================================

class FocalLoss(nn.Module):

    def __init__(self, alpha, gamma):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):

        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none"
        )

        p = torch.sigmoid(logits)

        p_t = (
            p * targets
            + (1 - p) * (1 - targets)
        )

        a_t = (
            self.alpha * targets
            + (1 - self.alpha) * (1 - targets)
        )

        return (
            a_t * (1 - p_t).pow(self.gamma) * bce
        ).mean()

# Preserve the exact positive weighting formula
# used in run_loss_sweep_v2.py

freqs = (
    rp.train_df["codes"]
    .apply(
        lambda x: [
            c for c in x
            if c in rp.label_to_index
        ]
    )
    .explode()
    .value_counts()
)

pos_weight = torch.tensor([
    len(rp.train_df) / (freqs.get(c, 1) + 1)
    for c in rp.top_codes
], dtype=torch.float32).to(device)

metadata["positive_class_weights"] = (
    pos_weight.cpu().tolist()
)

def make_loss(config):

    kind = config["kind"]

    if kind == "bce":
        return nn.BCEWithLogitsLoss()

    if kind == "weighted_bce":
        return nn.BCEWithLogitsLoss(
            pos_weight=pos_weight
        )

    if kind == "focal":
        return FocalLoss(
            alpha=config["alpha"],
            gamma=config["gamma"]
        )

    raise ValueError(kind)

# ============================================================
# INFERENCE AND METRICS
# ============================================================

def infer(model, loader):

    model.eval()

    probs = []
    labels = []

    with torch.no_grad():

        for b in loader:

            ids = b["input_ids"].to(device)
            mask = b["attention_mask"].to(device)

            logits = model(ids, mask)

            probs.append(
                torch.sigmoid(logits)
                .float()
                .cpu()
                .numpy()
            )

            labels.append(
                b["labels"].cpu().numpy()
            )

    return (
        np.concatenate(probs),
        np.concatenate(labels)
    )

def expected_labels(df):

    y = np.zeros(
        (len(df), rp.TOP_K),
        dtype=np.int8
    )

    for i, codes in enumerate(df["codes"]):
        for code in codes:
            if code in rp.label_to_index:
                y[i, rp.label_to_index[code]] = 1

    return y

Y_DEV = expected_labels(rp.dev_df)

def evaluate(probs, labels, thresholds):

    thresholds = np.asarray(thresholds)

    assert thresholds.shape == (rp.TOP_K,)
    assert np.isfinite(thresholds).all()
    assert ((thresholds >= 0) & (thresholds <= 1)).all()
    assert probs.shape == labels.shape
    assert np.isfinite(probs).all()

    pred = (
        probs >= thresholds[None, :]
    ).astype(int)

    micro = f1_score(
        labels, pred,
        average="micro",
        zero_division=0
    )

    macro = f1_score(
        labels, pred,
        average="macro",
        zero_division=0
    )

    pr, rc, _, _ = precision_recall_fscore_support(
        labels, pred,
        average="micro",
        zero_division=0
    )

    return {
        "micro_f1": float(micro),
        "macro_f1": float(macro),
        "micro_precision": float(pr),
        "micro_recall": float(rc)
    }

# ============================================================
# LOAD EXISTING RESULTS
# ============================================================

if not OLD_RESULTS.exists():
    raise FileNotFoundError(OLD_RESULTS)

with open(OLD_RESULTS) as f:
    old_results = {
        r["config"]: r for r in json.load(f)
    }

results = {
    "metadata": metadata,
    "runs": {name: {} for name in CONFIGS}
}

if RESULT_PATH.exists():

    with open(RESULT_PATH) as f:
        previous = json.load(f)

    if previous["metadata"] != metadata:
        raise RuntimeError(
            "Existing experiment metadata differs. "
            "Do not mix incompatible experimental runs."
        )

    results = previous

    print(
        "Previous results loaded. Resuming.",
        flush=True
    )

# ============================================================
# VERIFY AND REUSE SEED 42
# ============================================================

def reuse_seed42(name):

    path = OUT / f"loss_{name}.pt"

    if not path.exists():
        raise FileNotFoundError(path)

    if name not in old_results:
        raise RuntimeError(
            f"Missing seed-42 development result: {name}"
        )

    old = old_results[name]

    print(
        f"\nVerifying existing seed-42 checkpoint: {name}",
        flush=True
    )

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    assert ckpt["model_name"] == MODEL_NAME
    assert ckpt["configuration"] == name

    model = rp.ICDClassifier(MODEL_NAME).to(device)

    model.load_state_dict(ckpt["state_dict"])

    thresholds = np.asarray(
        ckpt["thresholds"]
    )

    probs, labels = infer(model, dev_ld)

    assert np.array_equal(labels, Y_DEV), \
        "Development label alignment failed."

    metrics = evaluate(
        probs,
        labels,
        thresholds
    )

    # Check that saved seed-42 development scores
    # can be reproduced with the current pipeline

    for key in [
        "micro_f1",
        "macro_f1",
        "micro_precision",
        "micro_recall"
    ]:

        old_value = old["dev_" + key]

        if abs(metrics[key] - old_value) > 0.0005:
            raise RuntimeError(
                f"Seed-42 metric mismatch: "
                f"{name}, {key}: "
                f"{metrics[key]} vs {old_value}"
            )

    save_predictions(
        CKPT_DIR / f"{name}_seed42_dev.npz",
        probs,
        labels,
        thresholds,
        rp.dev_df
    )

    result = {
        "config": name,
        "seed": 42,
        "source": "existing_checkpoint_verified",
        "best_epoch": int(ckpt["best_epoch"]),
        "dev_metrics": metrics,
        "checkpoint": str(path),
        "thresholds": thresholds.tolist()
    }

    print(
        f"Seed 42 verified: "
        f"Micro-F1={metrics['micro_f1']:.4f}",
        flush=True
    )

    del model, ckpt
    gc.collect()
    torch.cuda.empty_cache()

    return result

# ============================================================

# ============================================================
# REUSE EXISTING C_FILT BCE CHECKPOINTS
# ============================================================

def reuse_existing_bce(seed):

    path = (
        OUT / "multiseed_checkpoints" /
        f"C_filt_seed{seed}_best.pt"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    print(
        f"\nReusing existing C_filt BCE seed {seed}",
        flush=True
    )

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    assert ckpt["tag"] == "C_filt"
    assert int(ckpt["seed"]) == seed

    history = ckpt["metrics"]["history"]

    assert [r["epoch"] for r in history] == list(
        range(1, EPOCHS + 1)
    )

    scores = [
        float(r["dev_micro_f1_at_0.5"])
        for r in history
    ]

    best_epoch = int(ckpt["best_epoch"])

    assert best_epoch == int(np.argmax(scores)) + 1

    model = rp.ICDClassifier(MODEL_NAME).to(device)

    model.load_state_dict(ckpt["model_state"])

    probs, labels = infer(model, dev_ld)

    assert np.array_equal(labels, Y_DEV)

    actual_fixed_f1 = float(
        f1_score(
            labels,
            (probs >= 0.5).astype(int),
            average="micro",
            zero_division=0
        )
    )

    expected_fixed_f1 = float(
        ckpt["metrics"]["best_dev_micro_at_0.5"]
    )

    if abs(actual_fixed_f1 - expected_fixed_f1) > 0.0005:

        raise RuntimeError(
            f"Existing BCE checkpoint mismatch: "
            f"{actual_fixed_f1} vs {expected_fixed_f1}"
        )

    thresholds = np.asarray(
        rp.tune_thresholds(probs, labels)
    )

    saved_thresholds = np.asarray(
        ckpt["thresholds"]
    )

    old_metrics = evaluate(
        probs, labels, saved_thresholds
    )

    metrics = evaluate(
        probs, labels, thresholds
    )

    if abs(
        old_metrics["micro_f1"] -
        metrics["micro_f1"]
    ) > 0.0005:

        raise RuntimeError(
            "Threshold calibration mismatch."
        )

    tag = f"BCE_seed{seed}"

    best_path = CKPT_DIR / f"{tag}_best.pt"

    result = {
        "config": "BCE",
        "seed": seed,
        "source": "reused_C_filt_checkpoint",
        "original_checkpoint": str(path),
        "best_epoch": best_epoch,
        "best_dev_micro_at_0.5": actual_fixed_f1,
        "history": history,
        "dev_metrics": metrics,
        "thresholds": thresholds.tolist(),
        "checkpoint": str(best_path)
    }

    save_checkpoint(
        best_path,
        {
            "model_name": MODEL_NAME,
            "configuration": "BCE",
            "seed": seed,
            "state_dict": ckpt["model_state"],
            "best_epoch": best_epoch,
            "thresholds": thresholds.tolist(),
            "top_codes": top_codes,
            "history": history,
            "metrics": result,
            "metadata": metadata,
            "original_checkpoint": str(path)
        }
    )

    save_predictions(
        CKPT_DIR / f"{tag}_dev.npz",
        probs,
        labels,
        thresholds,
        rp.dev_df
    )

    print(
        f"BCE seed {seed} verified and reused | "
        f"Dev Micro-F1={metrics['micro_f1']:.4f} | "
        f"Macro-F1={metrics['macro_f1']:.4f}",
        flush=True
    )

    del model, ckpt
    gc.collect()
    torch.cuda.empty_cache()

    return result


# ============================================================
# TRAIN ONE CONFIGURATION AND SEED
# ============================================================

def train_one(name, config, seed):

    seed_everything(seed)

    tag = f"{name}_seed{seed}"

    resume_path = CKPT_DIR / f"{tag}_resume.pt"
    best_path = CKPT_DIR / f"{tag}_best.pt"

    print("\n" + "=" * 60, flush=True)
    print(f"TRAINING: {tag}", flush=True)
    print("=" * 60, flush=True)

    model = rp.ICDClassifier(MODEL_NAME).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR
    )

    criterion = make_loss(config)

    start_epoch = 1
    best_epoch = -1
    best_dev = -1.0
    best_state = None
    history = []

    # Resume from last fully completed epoch

    if resume_path.exists():

        state = torch.load(
            resume_path,
            map_location="cpu",
            weights_only=False
        )

        assert state["metadata"] == metadata
        assert state["config"] == name
        assert state["seed"] == seed

        model.load_state_dict(state["model_state"])

        optimizer.load_state_dict(
            state["optimizer_state"]
        )

        best_state = state["best_state"]
        best_epoch = state["best_epoch"]
        best_dev = state["best_dev"]
        history = state["history"]

        start_epoch = state["epoch"] + 1

        restore_rng_state(state["rng_state"])

        del state

        print(
            f"Resuming after epoch {start_epoch - 1}.",
            flush=True
        )

    # Training loop

    for epoch in range(start_epoch, EPOCHS + 1):

        model.train()

        total_loss = 0.0
        n_samples = 0

        epoch_start = time.time()

        for b in train_ld:

            ids = b["input_ids"].to(device)
            mask = b["attention_mask"].to(device)
            labels = b["labels"].float().to(device)

            optimizer.zero_grad()

            logits = model(ids, mask)

            loss = criterion(
                logits,
                labels
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite training loss: {tag}"
                )

            loss.backward()
            optimizer.step()

            n = labels.size(0)

            total_loss += loss.item() * n
            n_samples += n

        # Checkpoint selection at fixed threshold 0.5

        dev_probs, dev_labels = infer(
            model,
            dev_ld
        )

        assert np.array_equal(
            dev_labels, Y_DEV
        )

        dev_pred = (
            dev_probs >= 0.5
        ).astype(int)

        dev_micro = float(
            f1_score(
                dev_labels,
                dev_pred,
                average="micro",
                zero_division=0
            )
        )

        mean_loss = total_loss / n_samples

        history.append({
            "epoch": epoch,
            "train_loss": float(mean_loss),
            "dev_micro_f1_at_0.5": dev_micro
        })

        if dev_micro > best_dev:

            best_dev = dev_micro
            best_epoch = epoch
            best_state = cpu_state(model)

        print(
            f"E{epoch}/{EPOCHS} | "
            f"loss={mean_loss:.4f} | "
            f"dev_micro@0.5={dev_micro:.4f} | "
            f"minutes={(time.time()-epoch_start)/60:.2f}",
            flush=True
        )

        # Save complete training state after every epoch

        save_checkpoint(
            resume_path,
            {
                "metadata": metadata,
                "config": name,
                "seed": seed,
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_state": best_state,
                "best_epoch": best_epoch,
                "best_dev": best_dev,
                "history": history,
                "rng_state": get_rng_state()
            }
        )

        print(
            f"Epoch {epoch} checkpoint saved.",
            flush=True
        )

    # ========================================================
    # RESTORE BEST CHECKPOINT AND TUNE ON DEVELOPMENT SET
    # ========================================================

    if best_state is None:
        raise RuntimeError("Missing best checkpoint.")

    model.load_state_dict(best_state)

    dev_probs, dev_labels = infer(
        model,
        dev_ld
    )

    assert np.array_equal(dev_labels, Y_DEV)

    thresholds = np.asarray(
        rp.tune_thresholds(
            dev_probs,
            dev_labels
        )
    )

    metrics = evaluate(
        dev_probs,
        dev_labels,
        thresholds
    )

    result = {
        "config": name,
        "seed": seed,
        "source": "trained",
        "best_epoch": best_epoch,
        "best_dev_micro_at_0.5": best_dev,
        "history": history,
        "dev_metrics": metrics,
        "thresholds": thresholds.tolist(),
        "checkpoint": str(best_path)
    }

    save_checkpoint(
        best_path,
        {
            "model_name": MODEL_NAME,
            "configuration": name,
            "seed": seed,
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "thresholds": thresholds.tolist(),
            "top_codes": top_codes,
            "history": history,
            "metrics": result,
            "metadata": metadata
        }
    )

    save_predictions(
        CKPT_DIR / f"{tag}_dev.npz",
        dev_probs,
        dev_labels,
        thresholds,
        rp.dev_df
    )

    print(
        f"COMPLETED: {tag} | "
        f"Micro-F1={metrics['micro_f1']:.4f} | "
        f"Macro-F1={metrics['macro_f1']:.4f} | "
        f"best_epoch={best_epoch}",
        flush=True
    )

    del model, optimizer, best_state
    gc.collect()
    torch.cuda.empty_cache()

    return result

# ============================================================
# RUN ALL CONFIGURATIONS
# ============================================================

for name, config in CONFIGS.items():

    for seed in SEEDS:

        seed_key = str(seed)

        if seed_key in results["runs"][name]:

            print(
                f"Skipping {name}, seed={seed}: "
                "already completed.",
                flush=True
            )

            continue

        if seed == 42:

            result = reuse_seed42(name)

        elif name == "BCE" and seed in [43, 44]:

            result = reuse_existing_bce(seed)

        else:

            result = train_one(
                name, config, seed
            )

        results["runs"][name][seed_key] = result

        # Save final result before deleting resume checkpoint

        save_json(RESULT_PATH, results)

        resume_path = (
            CKPT_DIR /
            f"{name}_seed{seed}_resume.pt"
        )

        if resume_path.exists():
            resume_path.unlink()

        print(
            f"Results saved: {name}, seed={seed}",
            flush=True
        )

# ============================================================
# MEAN AND SAMPLE STANDARD DEVIATION
# ============================================================

metric_names = [
    "micro_f1",
    "macro_f1",
    "micro_precision",
    "micro_recall"
]

def summarize(records):

    out = {
        "n_seeds": len(records),
        "best_epochs": [
            r["best_epoch"] for r in records
        ]
    }

    for metric in metric_names:

        values = np.asarray([
            r["dev_metrics"][metric]
            for r in records
        ])

        out[metric + "_mean"] = float(
            np.mean(values)
        )

        out[metric + "_std"] = float(
            np.std(values, ddof=1)
        )

        out[metric + "_runs"] = values.tolist()

    return out

summary = {}

print(
    "\n===== MULTI-SEED DEVELOPMENT SUMMARY =====",
    flush=True
)

for name in CONFIGS:

    assert all(
        str(seed) in results["runs"][name]
        for seed in SEEDS
    )

    records = [
        results["runs"][name][str(seed)]
        for seed in SEEDS
    ]

    summary[name] = summarize(records)

    s = summary[name]

    print(
        f"{name:20s} | "
        f"Micro={s['micro_f1_mean']:.4f} "
        f"+/- {s['micro_f1_std']:.4f} | "
        f"Macro={s['macro_f1_mean']:.4f} "
        f"+/- {s['macro_f1_std']:.4f}",
        flush=True
    )

# Select configuration using development results only

winner = max(
    summary,
    key=lambda name:
        summary[name]["micro_f1_mean"]
)

save_json(
    SUMMARY_PATH,
    {
        "metadata": metadata,
        "development_summary": summary,
        "selected_configuration": winner,
        "selection_criterion":
            "highest_mean_development_micro_f1"
    }
)

print(
    f"\nSelected loss configuration: {winner}",
    flush=True
)

# ============================================================
# FINAL TEST EVALUATION
# ============================================================

test_ld = DataLoader(
    rp.ICDDataset(rp.test_df, tok),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

Y_TEST = expected_labels(rp.test_df)

test_results = {
    "metadata": metadata,
    "selected_configuration": winner,
    "runs": {}
}

if TEST_PATH.exists():

    with open(TEST_PATH) as f:
        previous_test = json.load(f)

    assert previous_test["metadata"] == metadata

    assert previous_test[
        "selected_configuration"
    ] == winner

    test_results = previous_test

for seed in SEEDS:

    seed_key = str(seed)

    if seed_key in test_results["runs"]:

        print(
            f"Test evaluation already completed: "
            f"seed={seed}",
            flush=True
        )

        continue

    record = results["runs"][winner][seed_key]

    path = record["checkpoint"]

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    model = rp.ICDClassifier(MODEL_NAME).to(device)

    model.load_state_dict(
        ckpt["state_dict"]
    )

    thresholds = np.asarray(
        record["thresholds"]
    )

    probs, labels = infer(
        model,
        test_ld
    )

    assert np.array_equal(labels, Y_TEST), \
        "Test label alignment failed."

    metrics = evaluate(
        probs,
        labels,
        thresholds
    )

    save_predictions(
        CKPT_DIR / f"{winner}_seed{seed}_test.npz",
        probs,
        labels,
        thresholds,
        rp.test_df
    )

    test_results["runs"][seed_key] = {
        "seed": seed,
        "config": winner,
        "best_epoch": record["best_epoch"],
        "test_metrics": metrics,
        "checkpoint": path
    }

    save_json(TEST_PATH, test_results)

    print(
        f"TEST: {winner}, seed={seed} | "
        f"Micro={metrics['micro_f1']:.4f} | "
        f"Macro={metrics['macro_f1']:.4f}",
        flush=True
    )

    del model, ckpt
    gc.collect()
    torch.cuda.empty_cache()

# ============================================================
# FINAL TEST SUMMARY
# ============================================================

test_summary = {}

for metric in metric_names:

    values = np.asarray([
        test_results["runs"][str(seed)]
        ["test_metrics"][metric]
        for seed in SEEDS
    ])

    test_summary[metric + "_mean"] = float(
        values.mean()
    )

    test_summary[metric + "_std"] = float(
        values.std(ddof=1)
    )

    test_summary[metric + "_runs"] = values.tolist()

test_results["test_summary"] = test_summary

save_json(TEST_PATH, test_results)

print(
    "\n===== SELECTED LOSS: HELD-OUT TEST =====",
    flush=True
)

print("Configuration:", winner)

for metric in metric_names:

    print(
        f"{metric}: "
        f"{test_summary[metric+'_mean']:.4f} "
        f"+/- {test_summary[metric+'_std']:.4f}",
        flush=True
    )

print(
    f"\nSession runtime: "
    f"{(time.time()-START)/60:.2f} minutes",
    flush=True
)

print(f"Saved: {RESULT_PATH}")
print(f"Saved: {SUMMARY_PATH}")
print(f"Saved: {TEST_PATH}")

print(
    "ALL MULTI-SEED LOSS EXPERIMENTS COMPLETED.",
    flush=True
)
