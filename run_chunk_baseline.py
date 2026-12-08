import os
import json
import time
import random
import hashlib
import fcntl
import gc
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import (
    f1_score,
    precision_recall_fscore_support
)

parser = argparse.ArgumentParser()
parser.add_argument("--pilot", action="store_true")
args = parser.parse_args()

# ============================================================
# SETTINGS
# ============================================================

MODEL_NAME = "distilbert-base-uncased"
SEED = 42
EPOCHS = 5

MAX_LENGTH = 512
CONTENT_LENGTH = 510

DOC_BATCH_SIZE = 4
EFFECTIVE_BATCH_SIZE = 32
CHUNK_BATCH_SIZE = 8

LR = 2e-5
CHECKPOINT_EVERY = 100

OUT = Path("outputs_revised").resolve()
RUN_DIR = OUT / "chunk_baseline"
RUN_DIR.mkdir(parents=True, exist_ok=True)

RESUME_PATH = RUN_DIR / "chunk_resume.pt"
BEST_PATH = RUN_DIR / "chunk_best.pt"
RESULT_PATH = RUN_DIR / "chunk_results.json"
HISTORY_PATH = RUN_DIR / "chunk_history.json"

if RESULT_PATH.exists() and not args.pilot:
    with open(RESULT_PATH) as f:
        previous = json.load(f)

    if previous.get("status") == "completed":
        print("Chunk baseline already completed.")
        print("Existing results:", RESULT_PATH)
        raise SystemExit(0)

# Prevent duplicate runs

lock = open(RUN_DIR / "chunk.lock", "w")

try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit(
        "Another chunk baseline process is running."
    )

import revised_pipeline as rp

START = time.time()

device = torch.device(rp.device)

if device.type != "cuda":
    raise RuntimeError("CUDA GPU required.")

print("GPU:", torch.cuda.get_device_name(device))
print("PyTorch:", torch.__version__)
print("PyTorch CUDA:", torch.version.cuda)

# Use FP32 to maintain comparability
# with the existing transformer experiments.

# ============================================================
# DATASET VALIDATION
# ============================================================

assert len(rp.train_df) == 80818
assert len(rp.dev_df) == 17158
assert len(rp.test_df) == 17126
assert rp.TOP_K == 50

train_patients = set(rp.train_df.subject_id)
dev_patients = set(rp.dev_df.subject_id)
test_patients = set(rp.test_df.subject_id)

assert train_patients.isdisjoint(dev_patients)
assert train_patients.isdisjoint(test_patients)
assert dev_patients.isdisjoint(test_patients)

for i, c in enumerate(rp.top_codes):
    assert rp.label_to_index[c] == i

for df in [
    rp.train_df,
    rp.dev_df,
    rp.test_df
]:
    assert "text_raw" in df.columns

print("Dataset partitions and label order: PASS")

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
        "cuda": torch.cuda.get_rng_state(device)
    }

def restore_rng(state):

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(
        state["cuda"], device=device
    )

def signature(df):

    h = hashlib.sha256()

    h.update(
        df[["subject_id", "hadm_id"]]
        .to_numpy(dtype=np.int64)
        .tobytes()
    )

    for text, codes in zip(
        df["text_raw"], df["codes"]
    ):

        h.update(
            hashlib.sha256(
                str(text).encode("utf-8")
            ).digest()
        )

        indices = sorted(set(
            rp.label_to_index[c]
            for c in codes
            if c in rp.label_to_index
        ))

        h.update(bytes(indices))
        h.update(b"\xff")

    return h.hexdigest()

metadata = {
    "model": MODEL_NAME,
    "seed": SEED,
    "epochs": EPOCHS,
    "max_length": MAX_LENGTH,
    "content_length": CONTENT_LENGTH,
    "input": "text_raw",
    "chunk_overlap": 0,
    "max_chunks": None,
    "aggregation": "mean_chunk_cls",
    "doc_batch_size": DOC_BATCH_SIZE,
    "effective_batch_size": EFFECTIVE_BATCH_SIZE,
    "chunk_batch_size": CHUNK_BATCH_SIZE,
    "learning_rate": LR,
    "loss": "BCE",
    "optimizer": "AdamW",
    "precision": "FP32",
    "top_codes": [
        str(c) for c in rp.top_codes
    ],
    "train_signature": signature(rp.train_df),
    "dev_signature": signature(rp.dev_df),
    "test_signature": signature(rp.test_df),
    "pipeline_sha256": hashlib.sha256(
        Path(rp.__file__).read_bytes()
    ).hexdigest()
}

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

def cpu_state(model):

    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
    }

def save_predictions(
    path, probs, labels, thresholds, df
):

    tmp = Path(str(path) + ".tmp")

    with open(tmp, "wb") as f:

        np.savez_compressed(
            f,
            probs=probs,
            y_true=labels,
            thresholds=thresholds,
            subject_id=df.subject_id.to_numpy(),
            hadm_id=df.hadm_id.to_numpy(),
            top_codes=np.asarray(metadata["top_codes"])
        )

    os.replace(tmp, path)

# ============================================================
# TOKENIZER
# ============================================================

tok = AutoTokenizer.from_pretrained(MODEL_NAME)

assert tok.cls_token_id is not None
assert tok.sep_token_id is not None
assert tok.pad_token_id is not None

# ============================================================
# DOCUMENT DATASET
# ============================================================

class ChunkDataset:

    def __init__(self, df, split):

        self.df = df.reset_index(drop=True)
        self.split = split

        self.Y = np.zeros(
            (len(df), rp.TOP_K),
            dtype=np.float32
        )

        for i, codes in enumerate(df["codes"]):

            for c in codes:

                if c in rp.label_to_index:
                    self.Y[i, rp.label_to_index[c]] = 1

    def __len__(self):

        return len(self.df)

    def __getitem__(self, i):

        text = str(
            self.df.iloc[i]["text_raw"]
        )

        ids = tok(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False
        )["input_ids"]

        # Every content token is retained.
        # No overlap and no document truncation.

        parts = [
            ids[j:j + CONTENT_LENGTH]
            for j in range(
                0, len(ids), CONTENT_LENGTH
            )
        ]

        if not parts:
            parts = [[]]

        chunks = []
        masks = []

        for part in parts:

            seq = (
                [tok.cls_token_id]
                + part
                + [tok.sep_token_id]
            )

            mask = [1] * len(seq)

            padding = MAX_LENGTH - len(seq)

            seq += [tok.pad_token_id] * padding
            mask += [0] * padding

            chunks.append(seq)
            masks.append(mask)

        assert sum(len(p) for p in parts) == len(ids)

        return (
            torch.tensor(chunks, dtype=torch.long),
            torch.tensor(masks, dtype=torch.long),
            torch.tensor(
                self.Y[i],
                dtype=torch.float32
            ),
            len(ids)
        )

train_ds = ChunkDataset(rp.train_df, "train")
dev_ds = ChunkDataset(rp.dev_df, "dev")
test_ds = ChunkDataset(rp.test_df, "test")

# ============================================================
# DOCUMENT BATCH
# ============================================================

def make_batch(dataset, indices):

    ids = []
    masks = []
    labels = []
    counts = []
    token_counts = []

    for idx in indices:

        x, am, y, n_tokens = dataset[int(idx)]

        ids.append(x)
        masks.append(am)
        labels.append(y)
        counts.append(x.shape[0])
        token_counts.append(n_tokens)

    return (
        torch.cat(ids, dim=0),
        torch.cat(masks, dim=0),
        torch.stack(labels),
        counts,
        token_counts
    )

# ============================================================
# CHUNK-BASED TRANSFORMER
# ============================================================

class ChunkClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.bert = AutoModel.from_pretrained(
            MODEL_NAME
        )

        self.dropout = nn.Dropout(0.3)

        self.out = nn.Linear(
            self.bert.config.hidden_size,
            rp.TOP_K
        )

        # Reduce activation-memory requirements.

        self.bert.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": False
            }
        )

    def forward(self, ids, masks, counts):

        representations = []

        # Process all chunks using shared encoder weights.

        for start in range(
            0, ids.shape[0], CHUNK_BATCH_SIZE
        ):

            x = ids[
                start:start + CHUNK_BATCH_SIZE
            ].to(device)

            am = masks[
                start:start + CHUNK_BATCH_SIZE
            ].to(device)

            h = self.bert(
                input_ids=x,
                attention_mask=am
            ).last_hidden_state[:, 0, :]

            representations.append(h)

        h = torch.cat(representations, dim=0)

        document_vectors = []

        start = 0

        for n in counts:

            document_vectors.append(
                h[start:start + n].mean(dim=0)
            )

            start += n

        document_vectors = torch.stack(
            document_vectors
        )

        return self.out(
            self.dropout(document_vectors)
        )

# ============================================================
# METRICS
# ============================================================

def metrics(probs, labels, thresholds):

    pred = (
        probs >= np.asarray(thresholds)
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

    p, r, _, _ = precision_recall_fscore_support(
        labels,
        pred,
        average="micro",
        zero_division=0
    )

    return {
        "micro_f1": float(micro),
        "macro_f1": float(macro),
        "micro_precision": float(p),
        "micro_recall": float(r)
    }

# ============================================================
# EVALUATION
# ============================================================

def infer(model, dataset):

    model.eval()

    all_probs = []
    all_labels = []

    n_chunks = 0
    n_tokens = 0

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()

    with torch.inference_mode():

        for begin in range(
            0, len(dataset), DOC_BATCH_SIZE
        ):

            indices = range(
                begin,
                min(
                    begin + DOC_BATCH_SIZE,
                    len(dataset)
                )
            )

            ids, masks, labels, counts, tokens = (
                make_batch(dataset, indices)
            )

            logits = model(ids, masks, counts)

            probs = torch.sigmoid(
                logits
            ).float().cpu().numpy()

            all_probs.append(probs)
            all_labels.append(labels.numpy())

            n_chunks += sum(counts)
            n_tokens += sum(tokens)

            if (
                begin > 0
                and begin % 2000 == 0
            ):

                print(
                    f"  Inference {dataset.split}: "
                    f"{begin}/{len(dataset)}",
                    flush=True
                )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)

    assert np.array_equal(labels, dataset.Y)
    assert np.isfinite(probs).all()

    stats = {
        "documents": len(dataset),
        "chunks": int(n_chunks),
        "content_tokens": int(n_tokens),
        "mean_chunks_per_document": (
            n_chunks / len(dataset)
        ),
        "seconds": elapsed,
        "ms_per_document": (
            elapsed * 1000 / len(dataset)
        ),
        "documents_per_second": (
            len(dataset) / elapsed
        ),
        "peak_allocated_gpu_mb": (
            torch.cuda.max_memory_allocated(device)
            / 1e6
        )
    }

    return probs, labels, stats

# ============================================================
# MODEL AND OPTIMIZER
# ============================================================

model = ChunkClassifier().to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR
)

criterion = nn.BCEWithLogitsLoss()

n_parameters = sum(
    p.numel()
    for p in model.parameters()
)

print("Model parameters:", n_parameters)
print("Document batch:", DOC_BATCH_SIZE)
print("Effective batch:", EFFECTIVE_BATCH_SIZE)
print("Chunk microbatch:", CHUNK_BATCH_SIZE)

# ============================================================
# SAFE MEMORY / RUNTIME PILOT
# ============================================================

if args.pilot:

    print("\n===== PILOT TEST =====", flush=True)

    rng = np.random.default_rng(SEED)

    pilot_indices = rng.permutation(
        len(train_ds)
    )[:128]

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()

    pilot_start = time.perf_counter()
    chunk_total = 0
    token_total = 0

    model.train()

    for begin in range(
        0, len(pilot_indices),
        EFFECTIVE_BATCH_SIZE
    ):

        group = pilot_indices[
            begin:begin + EFFECTIVE_BATCH_SIZE
        ]

        optimizer.zero_grad()

        for j in range(
            0, len(group), DOC_BATCH_SIZE
        ):

            indices = group[
                j:j + DOC_BATCH_SIZE
            ]

            ids, masks, labels, counts, tokens = (
                make_batch(train_ds, indices)
            )

            logits = model(ids, masks, counts)

            loss = criterion(
                logits,
                labels.to(device)
            )

            assert torch.isfinite(loss)

            (
                loss * len(indices) / len(group)
            ).backward()

            chunk_total += sum(counts)
            token_total += sum(tokens)

        optimizer.step()

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - pilot_start

    pilot_result = {
        "gpu": torch.cuda.get_device_name(device),
        "documents": len(pilot_indices),
        "chunks": int(chunk_total),
        "content_tokens": int(token_total),
        "elapsed_seconds": elapsed,
        "mean_chunks_per_document": (
            chunk_total / len(pilot_indices)
        ),
        "seconds_per_document": (
            elapsed / len(pilot_indices)
        ),
        "estimated_training_hours_per_epoch": (
            elapsed / len(pilot_indices)
            * len(train_ds) / 3600
        ),
        "estimated_five_epoch_training_hours": (
            elapsed / len(pilot_indices)
            * len(train_ds) * EPOCHS / 3600
        ),
        "peak_allocated_gpu_mb": (
            torch.cuda.max_memory_allocated(device)
            / 1e6
        )
    }

    save_json(
        RUN_DIR / "chunk_pilot.json",
        pilot_result
    )

    print(
        json.dumps(pilot_result, indent=2),
        flush=True
    )

    print(
        "CHUNK PILOT COMPLETED. "
        "No experimental model checkpoints modified.",
        flush=True
    )

    raise SystemExit(0)

# ============================================================
# RESUME STATE
# ============================================================

start_epoch = 1
start_position = 0

best_dev = -1.0
best_epoch = -1
history = []

running_loss = 0.0
running_docs = 0

if RESUME_PATH.exists():

    state = torch.load(
        RESUME_PATH,
        map_location="cpu",
        weights_only=False
    )

    if state["metadata"] != metadata:

        raise RuntimeError(
            "Resume metadata mismatch. "
            "Existing checkpoint preserved."
        )

    model.load_state_dict(
        state["model_state"]
    )

    optimizer.load_state_dict(
        state["optimizer_state"]
    )

    start_epoch = state["epoch"]
    start_position = state["next_position"]

    best_dev = state["best_dev"]
    best_epoch = state["best_epoch"]
    history = state["history"]

    running_loss = state["running_loss"]
    running_docs = state["running_docs"]

    restore_rng(state["rng"])

    del state
    gc.collect()

    print(
        f"RESUMING: epoch {start_epoch}, "
        f"document position {start_position}",
        flush=True
    )

def save_resume(epoch, next_position):

    save_torch(
        RESUME_PATH,
        {
            "metadata": metadata,
            "model_state": model.state_dict(),
            "optimizer_state":
                optimizer.state_dict(),
            "epoch": epoch,
            "next_position": next_position,
            "best_dev": best_dev,
            "best_epoch": best_epoch,
            "history": history,
            "running_loss": running_loss,
            "running_docs": running_docs,
            "rng": get_rng()
        }
    )

# ============================================================
# TRAINING
# ============================================================

for epoch in range(
    start_epoch, EPOCHS + 1
):

    model.train()

    # Reproducible document ordering,
    # including when resuming mid-epoch.

    rng = np.random.default_rng(
        SEED + epoch
    )

    indices = rng.permutation(
        len(train_ds)
    )

    position = (
        start_position
        if epoch == start_epoch
        else 0
    )

    if position == 0:

        running_loss = 0.0
        running_docs = 0

    epoch_start = time.time()

    print(
        f"\n===== EPOCH {epoch}/{EPOCHS} =====",
        flush=True
    )

    for begin in range(
        position,
        len(indices),
        EFFECTIVE_BATCH_SIZE
    ):

        group = indices[
            begin:begin + EFFECTIVE_BATCH_SIZE
        ]

        optimizer.zero_grad()

        for j in range(
            0, len(group), DOC_BATCH_SIZE
        ):

            model.train()

            batch_indices = group[
                j:j + DOC_BATCH_SIZE
            ]

            ids, masks, labels, counts, tokens = (
                make_batch(
                    train_ds,
                    batch_indices
                )
            )

            labels = labels.to(device)

            logits = model(
                ids, masks, counts
            )

            loss = criterion(
                logits, labels
            )

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Non-finite training loss."
                )

            # Effective batch size of 32 documents.

            scaled_loss = (
                loss
                * len(batch_indices)
                / len(group)
            )

            scaled_loss.backward()

            running_loss += (
                loss.item() * len(batch_indices)
            )

            running_docs += len(batch_indices)

        optimizer.step()

        next_position = begin + len(group)

        step = (
            begin // EFFECTIVE_BATCH_SIZE
        ) + 1

        if step % 25 == 0:

            print(
                f"E{epoch}/{EPOCHS} | "
                f"docs={next_position}/"
                f"{len(train_ds)} | "
                f"loss="
                f"{running_loss/running_docs:.4f}",
                flush=True
            )

        if (
            step % CHECKPOINT_EVERY == 0
            or next_position == len(indices)
        ):

            save_resume(
                epoch, next_position
            )

            print(
                f"Resume checkpoint saved: "
                f"epoch={epoch}, "
                f"docs={next_position}",
                flush=True
            )

    # ========================================================
    # DEVELOPMENT VALIDATION
    # ========================================================

    print(
        "Evaluating development set...",
        flush=True
    )

    dv_p, dv_y, dv_stats = infer(
        model, dev_ds
    )

    score = float(
        f1_score(
            dv_y,
            (dv_p >= 0.5).astype(int),
            average="micro",
            zero_division=0
        )
    )

    record = {
        "epoch": epoch,
        "train_loss": (
            running_loss / running_docs
        ),
        "dev_micro_f1_at_0.5": score,
        "development_inference": dv_stats,
        "session_epoch_minutes": (
            time.time() - epoch_start
        ) / 60,
        "gpu": torch.cuda.get_device_name(device)
    }

    history.append(record)

    if score > best_dev:

        best_dev = score
        best_epoch = epoch

        save_torch(
            BEST_PATH,
            {
                "metadata": metadata,
                "state_dict": cpu_state(model),
                "best_epoch": best_epoch,
                "best_dev_micro_f1": best_dev
            }
        )

        print(
            f"Best model saved at epoch {epoch}",
            flush=True
        )

    save_json(
        HISTORY_PATH,
        history
    )

    print(
        f"E{epoch}/{EPOCHS} COMPLETE | "
        f"dev_micro@0.5={score:.4f} | "
        f"best_epoch={best_epoch}",
        flush=True
    )

    running_loss = 0.0
    running_docs = 0
    start_position = 0

    save_resume(
        epoch + 1, 0
    )

# ============================================================
# RESTORE BEST MODEL
# ============================================================

assert BEST_PATH.exists()

ckpt = torch.load(
    BEST_PATH,
    map_location="cpu",
    weights_only=False
)

assert ckpt["metadata"] == metadata

model.load_state_dict(
    ckpt["state_dict"]
)

best_epoch = int(
    ckpt["best_epoch"]
)

del ckpt
del optimizer

gc.collect()
torch.cuda.empty_cache()

# ============================================================
# DEVELOPMENT THRESHOLD OPTIMIZATION
# ============================================================

print(
    "\nTuning thresholds on development set...",
    flush=True
)

dv_p, dv_y, dv_stats = infer(
    model, dev_ds
)

thresholds = np.asarray(
    rp.tune_thresholds(dv_p, dv_y)
)

assert thresholds.shape == (rp.TOP_K,)
assert np.isfinite(thresholds).all()

dev_metrics = metrics(
    dv_p, dv_y, thresholds
)

save_predictions(
    RUN_DIR / "chunk_dev_predictions.npz",
    dv_p,
    dv_y,
    thresholds,
    rp.dev_df
)

print(
    "Development results:",
    dev_metrics,
    flush=True
)

# ============================================================
# FINAL HELD-OUT TEST
# ============================================================

print(
    "\nEvaluating held-out test set...",
    flush=True
)

te_p, te_y, te_stats = infer(
    model, test_ds
)

test_metrics = metrics(
    te_p, te_y, thresholds
)

detailed = rp.detailed_eval(
    te_p,
    te_y,
    thresholds,
    rp.train_freq
)

save_predictions(
    RUN_DIR / "chunk_test_predictions.npz",
    te_p,
    te_y,
    thresholds,
    rp.test_df
)

# Save complete best model metadata.

save_torch(
    BEST_PATH,
    {
        "metadata": metadata,
        "state_dict": cpu_state(model),
        "best_epoch": best_epoch,
        "best_dev_micro_f1": best_dev,
        "thresholds": thresholds.tolist(),
        "history": history
    }
)

# ============================================================
# FINAL RESULTS
# ============================================================

result = {
    "status": "completed",
    "metadata": metadata,
    "parameters": n_parameters,
    "best_epoch": best_epoch,
    "history": history,
    "development_metrics": dev_metrics,
    "test_metrics": test_metrics,
    "detailed_test_results": detailed,
    "development_inference": dv_stats,
    "test_inference": te_stats,
    "thresholds": thresholds.tolist(),
    "evaluation_gpu":
        torch.cuda.get_device_name(device),
    "session_runtime_minutes":
        (time.time() - START) / 60
}

save_json(
    RESULT_PATH, result
)

if RESUME_PATH.exists():

    RESUME_PATH.unlink()

print(
    "\n===== CHUNK BASELINE FINAL RESULTS =====",
    flush=True
)

print("Best epoch:", best_epoch)

for key, value in test_metrics.items():

    print(
        f"{key}: {value:.4f}",
        flush=True
    )

print(
    "Mean chunks per test document:",
    te_stats["mean_chunks_per_document"]
)

print(
    "Test milliseconds per document:",
    te_stats["ms_per_document"]
)

print("Saved:", RESULT_PATH)

print(
    "ALL CHUNK BASELINE EXPERIMENTS COMPLETED.",
    flush=True
)
