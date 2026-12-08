import os

os.environ["RUN_PHASE"] = "none"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import time
import random
import hashlib
import argparse
import fcntl
import gc
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import f1_score

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    required=True,
    choices=["distilbert", "bert"]
)

args = parser.parse_args()

MODEL_NAMES = {
    "distilbert": "distilbert-base-uncased",
    "bert": "bert-base-uncased"
}

MODEL_NAME = MODEL_NAMES[args.model]

SEED = 42
MAX_EPOCHS = 10
MIN_EPOCHS = 5
PATIENCE = 3
BATCH_SIZE = 32
LR = 2e-5

ROOT = Path("outputs_revised")

OUT = (
    ROOT / "training_sensitivity" / args.model
)

OUT.mkdir(parents=True, exist_ok=True)

RESUME = OUT / "resume.pt"
BEST5 = OUT / "best_first5.pt"
BEST10 = OUT / "best_extended.pt"
RESULT = OUT / "results.json"

START = time.time()

# Prevent duplicate runs of the same model.

lock = open(OUT / "training.lock", "a")

try:
    fcntl.flock(
        lock,
        fcntl.LOCK_EX | fcntl.LOCK_NB
    )
except BlockingIOError:
    raise SystemExit(
        "This model is already running."
    )

if RESULT.exists():

    previous = json.loads(
        RESULT.read_text()
    )

    if previous.get("status") == "completed":

        print("Experiment already completed.")
        raise SystemExit(0)

import revised_pipeline as rp

assert torch.cuda.is_available()

device = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(device))
print("Model:", MODEL_NAME)
print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)

# ============================================================
# REPRODUCIBILITY
# ============================================================

def seed_all(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_all(SEED)

def get_rng():

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state()
    }

def restore_rng(state):

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])

# ============================================================
# DATASET VALIDATION
# ============================================================

assert len(rp.train_df) == 80818
assert len(rp.dev_df) == 17158
assert len(rp.test_df) == 17126
assert rp.TOP_K == 50

alignment = json.loads(
    (
        ROOT / "reviewer_analysis"
        / "prediction_alignment.json"
    ).read_text()
)

assert alignment[
    "primary_text_selection_alignment_pass"
]

codes = [str(c) for c in rp.top_codes]

assert codes == alignment["top_codes"]

train_p = set(rp.train_df.subject_id)
dev_p = set(rp.dev_df.subject_id)
test_p = set(rp.test_df.subject_id)

assert train_p.isdisjoint(dev_p)
assert train_p.isdisjoint(test_p)
assert dev_p.isdisjoint(test_p)

tok = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

if tok.pad_token is None:

    tok.pad_token = (
        tok.eos_token or tok.sep_token
    )

train_ds = rp.ICDDataset(
    rp.train_df, tok
)

dev_ds = rp.ICDDataset(
    rp.dev_df, tok
)

test_ds = rp.ICDDataset(
    rp.test_df, tok
)

def digest(a):

    return hashlib.sha256(
        np.ascontiguousarray(a).tobytes()
    ).hexdigest()

assert digest(
    rp.test_df.subject_id.to_numpy(
        dtype=np.int64
    )
) == alignment["test_subject_hash"]

assert digest(
    rp.test_df.hadm_id.to_numpy(
        dtype=np.int64
    )
) == alignment["test_admission_hash"]

assert digest(
    test_ds.Y.astype(np.int8)
) == alignment["test_label_matrix_hash"]

def dataset_signature(df, dataset):

    h = hashlib.sha256()

    h.update(
        df[["subject_id", "hadm_id"]]
        .to_numpy(dtype=np.int64)
        .tobytes()
    )

    h.update(
        dataset.Y.astype(np.int8).tobytes()
    )

    for text in df["text"]:

        h.update(
            hashlib.sha256(
                str(text).encode("utf-8")
            ).digest()
        )

    return h.hexdigest()

metadata = {
    "model_name": MODEL_NAME,
    "seed": SEED,
    "max_epochs": MAX_EPOCHS,
    "min_epochs": MIN_EPOCHS,
    "patience": PATIENCE,
    "batch_size": BATCH_SIZE,
    "learning_rate": LR,
    "loss": "BCE",
    "optimizer": "AdamW",
    "precision": "AMP_FP16",
    "max_length": rp.MAX_LENGTH,
    "head_tokens": rp.HEAD_TOKENS,
    "tail_tokens": rp.TAIL_TOKENS,
    "top_codes": codes,
    "train_signature": dataset_signature(
        rp.train_df, train_ds
    ),
    "dev_signature": dataset_signature(
        rp.dev_df, dev_ds
    ),
    "test_signature": dataset_signature(
        rp.test_df, test_ds
    ),
    "pipeline_sha256": hashlib.sha256(
        Path(rp.__file__).read_bytes()
    ).hexdigest()
}

print(
    "Dataset and prediction alignment: PASS",
    flush=True
)

# ============================================================
# DATA LOADERS
# ============================================================

dev_loader = DataLoader(
    dev_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ============================================================
# MODEL
# ============================================================

model = rp.ICDClassifier(
    MODEL_NAME
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR
)

criterion = nn.BCEWithLogitsLoss()

# Match original architecture training precision.

scaler = torch.amp.GradScaler("cuda")

# ============================================================
# SAFE SAVING
# ============================================================

def save_json(path, obj):

    tmp = Path(str(path) + ".tmp")

    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)

    os.replace(tmp, path)

def save_torch(path, obj):

    tmp = Path(str(path) + ".tmp")

    torch.save(obj, tmp)

    os.replace(tmp, path)

def save_best(path, epoch, score):

    save_torch(
        path,
        {
            "metadata": metadata,
            "state_dict": {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            },
            "epoch": epoch,
            "dev_micro_at_0.5": score
        }
    )

# ============================================================
# INFERENCE
# ============================================================

@torch.inference_mode()
def infer(loader):

    model.eval()

    probabilities = []
    labels = []

    total_loss = 0.0
    n = 0

    for batch in loader:

        ids = batch["input_ids"].to(device)
        am = batch["attention_mask"].to(device)
        y = batch["labels"].to(device)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            logits = model(ids, am)

            loss = criterion(logits, y)

        probabilities.append(
            torch.sigmoid(logits)
            .float().cpu().numpy()
        )

        labels.append(
            y.cpu().numpy()
        )

        total_loss += (
            loss.item() * len(y)
        )

        n += len(y)

    p = np.concatenate(probabilities)
    y = np.concatenate(labels)

    assert np.isfinite(p).all()

    return p, y, total_loss / n

# ============================================================
# RESUME STATE
# ============================================================

start_epoch = 1
best5_score = -1.0
best10_score = -1.0
best5_epoch = -1
best10_epoch = -1
no_improvement = 0
history = []
training_finished = False

if RESUME.exists():

    state = torch.load(
        RESUME,
        map_location="cpu",
        weights_only=False
    )

    assert state["metadata"] == metadata, (
        "Resume metadata mismatch. "
        "Existing checkpoint preserved."
    )

    model.load_state_dict(
        state["model_state"]
    )

    optimizer.load_state_dict(
        state["optimizer_state"]
    )

    scaler.load_state_dict(
        state["scaler_state"]
    )

    start_epoch = state["next_epoch"]

    best5_score = state["best5_score"]
    best10_score = state["best10_score"]

    best5_epoch = state["best5_epoch"]
    best10_epoch = state["best10_epoch"]

    no_improvement = state[
        "no_improvement"
    ]

    history = state["history"]

    training_finished = state[
        "training_finished"
    ]

    restore_rng(state["rng"])

    del state
    gc.collect()

    print(
        "Resuming from epoch:",
        start_epoch,
        flush=True
    )

def save_resume(next_epoch, finished):

    save_torch(
        RESUME,
        {
            "metadata": metadata,
            "model_state":
                model.state_dict(),
            "optimizer_state":
                optimizer.state_dict(),
            "scaler_state":
                scaler.state_dict(),
            "next_epoch": next_epoch,
            "best5_score": best5_score,
            "best10_score": best10_score,
            "best5_epoch": best5_epoch,
            "best10_epoch": best10_epoch,
            "no_improvement":
                no_improvement,
            "history": history,
            "training_finished": finished,
            "rng": get_rng()
        }
    )

# ============================================================
# EXTENDED TRAINING
# ============================================================

if not training_finished:

    for epoch in range(
        start_epoch, MAX_EPOCHS + 1
    ):

        epoch_start = time.time()

        generator = torch.Generator()

        generator.manual_seed(
            SEED + epoch
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=generator,
            num_workers=0
        )

        model.train()

        running_loss = 0.0
        n_docs = 0

        for step, batch in enumerate(
            train_loader, 1
        ):

            optimizer.zero_grad(
                set_to_none=True
            )

            ids = batch["input_ids"].to(device)

            am = batch[
                "attention_mask"
            ].to(device)

            y = batch["labels"].to(device)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                logits = model(ids, am)

                loss = criterion(
                    logits, y
                )

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite training loss."
                )

            scaler.scale(loss).backward()

            scaler.step(optimizer)
            scaler.update()

            running_loss += (
                loss.item() * len(y)
            )

            n_docs += len(y)

            if step % 250 == 0:

                print(
                    f"E{epoch}/{MAX_EPOCHS} | "
                    f"step={step}/"
                    f"{len(train_loader)} | "
                    f"loss="
                    f"{running_loss/n_docs:.4f}",
                    flush=True
                )

        # Development evaluation only.

        dv_p, dv_y, dv_loss = infer(
            dev_loader
        )

        assert np.array_equal(
            dv_y, dev_ds.Y
        )

        pred = (
            dv_p >= 0.5
        ).astype(int)

        micro = float(
            f1_score(
                dv_y,
                pred,
                average="micro",
                zero_division=0
            )
        )

        macro = float(
            f1_score(
                dv_y,
                pred,
                average="macro",
                zero_division=0
            )
        )

        # Best checkpoint within first five epochs.

        if epoch <= 5 and micro > best5_score:

            best5_score = micro
            best5_epoch = epoch

            save_best(
                BEST5, epoch, micro
            )

        # Best checkpoint across extended training.

        if micro > best10_score:

            best10_score = micro
            best10_epoch = epoch

            no_improvement = 0

            save_best(
                BEST10, epoch, micro
            )

        elif epoch >= MIN_EPOCHS:

            no_improvement += 1

        record = {
            "epoch": epoch,
            "train_loss":
                running_loss / n_docs,
            "dev_loss": dv_loss,
            "dev_micro_at_0.5": micro,
            "dev_macro_at_0.5": macro,
            "minutes":
                (time.time()-epoch_start)/60,
            "gpu":
                torch.cuda.get_device_name(device)
        }

        history.append(record)

        stop = (
            epoch >= MIN_EPOCHS
            and no_improvement >= PATIENCE
        )

        finished = (
            stop or epoch == MAX_EPOCHS
        )

        save_resume(
            epoch + 1,
            finished
        )

        save_json(
            OUT / "history.json",
            history
        )

        print(
            f"E{epoch}/{MAX_EPOCHS} COMPLETE | "
            f"dev_micro@0.5={micro:.4f} | "
            f"best_epoch={best10_epoch} | "
            f"minutes={record['minutes']:.2f}",
            flush=True
        )

        print(
            "Resume checkpoint saved.",
            flush=True
        )

        if stop:

            print(
                "Early stopping triggered.",
                flush=True
            )

            break

# ============================================================
# EVALUATE BOTH TRAINING BUDGETS
# ============================================================

del optimizer, scaler

gc.collect()
torch.cuda.empty_cache()

assert BEST5.exists()
assert BEST10.exists()

def evaluate_checkpoint(path, tag):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    assert checkpoint["metadata"] == metadata

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True
    )

    # Optimize thresholds exclusively on development.

    dv_p, dv_y, _ = infer(
        dev_loader
    )

    assert np.array_equal(
        dv_y, dev_ds.Y
    )

    thresholds = np.asarray(
        rp.tune_thresholds(dv_p, dv_y)
    )

    assert thresholds.shape == (rp.TOP_K,)
    assert np.isfinite(thresholds).all()

    dev_metrics = rp.detailed_eval(
        dv_p,
        dv_y,
        thresholds,
        rp.train_freq
    )

    # Final test evaluation of predetermined checkpoints.

    te_p, te_y, _ = infer(
        test_loader
    )

    assert np.array_equal(
        te_y, test_ds.Y
    )

    test_metrics = rp.detailed_eval(
        te_p,
        te_y,
        thresholds,
        rp.train_freq
    )

    tmp = OUT / f"{tag}_test.npz.tmp"

    with open(tmp, "wb") as f:

        np.savez_compressed(
            f,
            probs=te_p,
            y_true=te_y,
            thresholds=thresholds,
            subject_id=rp.test_df.subject_id.to_numpy(),
            hadm_id=rp.test_df.hadm_id.to_numpy(),
            top_codes=np.asarray(codes)
        )

    os.replace(
        tmp,
        OUT / f"{tag}_test.npz"
    )

    result = {
        "tag": tag,
        "selected_epoch":
            checkpoint["epoch"],
        "selection_dev_micro_at_0.5":
            checkpoint["dev_micro_at_0.5"],
        "development_metrics": dev_metrics,
        "test_metrics": test_metrics
    }

    print(
        f"{tag} | "
        f"epoch={checkpoint['epoch']} | "
        f"Micro-F1="
        f"{test_metrics['micro_f1']:.4f} | "
        f"Macro-F1="
        f"{test_metrics['macro_f1']:.4f}",
        flush=True
    )

    return result

first5 = evaluate_checkpoint(
    BEST5,
    "first5"
)

extended = evaluate_checkpoint(
    BEST10,
    "extended"
)

differences = {}

for metric in [
    "micro_f1",
    "macro_f1",
    "micro_precision",
    "micro_recall"
]:

    differences[metric] = (
        extended["test_metrics"][metric]
        - first5["test_metrics"][metric]
    )

# ============================================================
# FINAL REPORT
# ============================================================

report = {
    "status": "completed",
    "metadata": metadata,
    "epochs_completed": len(history),
    "best_epoch_first5": best5_epoch,
    "best_epoch_extended": best10_epoch,
    "first5": first5,
    "extended": extended,
    "extended_minus_first5": differences,
    "history": history,
    "total_epoch_minutes": sum(
        r["minutes"] for r in history
    ),
    "session_runtime_minutes":
        (time.time()-START)/60
}

save_json(
    RESULT,
    report
)

print("\n===== TRAINING SENSITIVITY =====")

print(
    "Architecture:",
    MODEL_NAME
)

print(
    "Epochs completed:",
    len(history)
)

print(
    "Best first-five epoch:",
    best5_epoch
)

print(
    "Best extended epoch:",
    best10_epoch
)

print("\nExtended minus first-five:")

print(
    json.dumps(
        differences,
        indent=2
    )
)

print("Saved:", RESULT)

print(
    "TRAINING SENSITIVITY COMPLETED.",
    flush=True
)
