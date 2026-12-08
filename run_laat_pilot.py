import os

os.environ["RUN_PHASE"] = "none"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import re
import json
import time
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from collections import Counter

import revised_pipeline as rp

# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
MAX_LENGTH = 4000
EMBED_DIM = 100
HIDDEN_SIZE = 512
ATTENTION_DIM = 512
DROPOUT = 0.3
BATCH_SIZE = 8
LEARNING_RATE = 0.001

PILOT_DOCUMENTS = 256
TOP_K = 50

OUT = Path(
    "outputs_revised/laat_baseline"
)

OUT.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

assert torch.cuda.is_available()

torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda")

print(
    "GPU:",
    torch.cuda.get_device_name(device),
    flush=True
)

assert len(rp.train_df) == 80818
assert len(rp.dev_df) == 17158
assert len(rp.test_df) == 17126

assert len(rp.top_codes) == TOP_K

# ============================================================
# LAAT MODEL
# ============================================================

class LAAT(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=100,
        hidden_size=512,
        attention_dim=512,
        n_labels=50,
        dropout=0.3
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.dropout = nn.Dropout(dropout)

        self.encoder = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        encoder_dim = hidden_size * 2

        self.attention_projection = nn.Linear(
            encoder_dim,
            attention_dim,
            bias=False
        )

        self.label_attention = nn.Linear(
            attention_dim,
            n_labels,
            bias=False
        )

        self.classifier_weight = nn.Parameter(
            torch.empty(
                n_labels, encoder_dim
            )
        )

        self.classifier_bias = nn.Parameter(
            torch.zeros(n_labels)
        )

        nn.init.xavier_uniform_(
            self.classifier_weight
        )

    def forward(self, ids, lengths):

        embedded = self.dropout(
            self.embedding(ids)
        )

        packed = (
            nn.utils.rnn.pack_padded_sequence(
                embedded,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False
            )
        )

        encoded, _ = self.encoder(packed)

        encoded, _ = (
            nn.utils.rnn.pad_packed_sequence(
                encoded,
                batch_first=True,
                total_length=ids.shape[1]
            )
        )

        encoded = self.dropout(encoded)

        projected = torch.tanh(
            self.attention_projection(encoded)
        )

        scores = self.label_attention(
            projected
        ).transpose(1, 2)

        mask = ids.ne(0).unsqueeze(1)

        scores = scores.masked_fill(
            ~mask,
            torch.finfo(scores.dtype).min
        )

        attention = torch.softmax(
            scores,
            dim=-1
        )

        representations = torch.bmm(
            attention,
            encoded
        )

        logits = (
            representations
            * self.classifier_weight.unsqueeze(0)
        ).sum(dim=-1)

        return logits + self.classifier_bias


# ============================================================
# REAL TRAINING DOCUMENTS
# ============================================================

print(
    "Preparing real pilot documents...",
    flush=True
)

WORD_RE = re.compile(r"\b\w+\b")

def tokenize(text):

    return [
        w for w in WORD_RE.findall(
            str(text).lower()
        )
        if not w.isnumeric()
    ][:MAX_LENGTH]

rng = np.random.default_rng(SEED)

indices = rng.choice(
    len(rp.train_df),
    size=PILOT_DOCUMENTS,
    replace=False
)

sample = rp.train_df.iloc[
    indices
].reset_index(drop=True)

tokenized = [
    tokenize(t)
    for t in sample["text_raw"]
]

counter = Counter(
    w for doc in tokenized for w in doc
)

vocab = {
    "<PAD>": 0,
    "<UNK>": 1
}

for word, frequency in counter.items():

    if frequency >= 2:

        vocab[word] = len(vocab)

encoded = [
    [
        vocab.get(w, 1)
        for w in doc
    ] or [1]
    for doc in tokenized
]

labels = np.zeros(
    (PILOT_DOCUMENTS, TOP_K),
    dtype=np.float32
)

for i, codes in enumerate(sample["codes"]):

    for code in codes:

        if code in rp.label_to_index:

            labels[
                i,
                rp.label_to_index[code]
            ] = 1

lengths = np.asarray([
    len(x) for x in encoded
])

print(
    "Pilot documents:",
    len(encoded)
)

print(
    "Mean sequence length:",
    float(lengths.mean())
)

print(
    "Maximum sequence length:",
    int(lengths.max())
)

print(
    "Pilot vocabulary:",
    len(vocab)
)

# ============================================================
# INITIALIZE MODEL
# ============================================================

model = LAAT(
    vocab_size=len(vocab),
    embedding_dim=EMBED_DIM,
    hidden_size=HIDDEN_SIZE,
    attention_dim=ATTENTION_DIM,
    n_labels=TOP_K,
    dropout=DROPOUT
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

criterion = nn.BCEWithLogitsLoss()

scaler = torch.amp.GradScaler("cuda")

n_parameters = sum(
    p.numel()
    for p in model.parameters()
)

print(
    "Pilot model parameters:",
    n_parameters
)

# ============================================================
# PILOT TRAINING
# ============================================================

def train_batch(indices):

    batch = [
        encoded[i] for i in indices
    ]

    lens = torch.tensor(
        [len(x) for x in batch],
        dtype=torch.long
    )

    max_len = int(lens.max())

    ids = np.zeros(
        (len(batch), max_len),
        dtype=np.int64
    )

    for j, doc in enumerate(batch):

        ids[j, :len(doc)] = doc

    ids = torch.as_tensor(
        ids,
        dtype=torch.long,
        device=device
    )

    targets = torch.as_tensor(
        labels[indices],
        dtype=torch.float32,
        device=device
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16
    ):

        logits = model(ids, lens)

        loss = criterion(
            logits,
            targets
        )

    assert torch.isfinite(loss)

    scaler.scale(loss).backward()

    scaler.step(optimizer)
    scaler.update()

    return float(loss.item())


# Warm-up, including the longest pilot sequences.

longest = np.argsort(
    lengths
)[-BATCH_SIZE:]

print("Running GPU warm-up...", flush=True)

train_batch(longest)

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

model.train()

start = time.perf_counter()

processed = 0
batch_times = []

for begin in range(
    0, PILOT_DOCUMENTS, BATCH_SIZE
):

    batch_indices = np.arange(
        begin,
        min(
            begin+BATCH_SIZE,
            PILOT_DOCUMENTS
        )
    )

    batch_start = time.perf_counter()

    loss = train_batch(
        batch_indices
    )

    torch.cuda.synchronize()

    elapsed = (
        time.perf_counter()
        - batch_start
    )

    batch_times.append(elapsed)

    processed += len(batch_indices)

    if processed % 32 == 0:

        print(
            f"Pilot {processed}/"
            f"{PILOT_DOCUMENTS} | "
            f"loss={loss:.4f} | "
            f"batch_seconds={elapsed:.2f}",
            flush=True
        )

elapsed = time.perf_counter() - start

seconds_per_doc = (
    elapsed / processed
)

epoch_hours = (
    seconds_per_doc
    * len(rp.train_df)
    / 3600
)

report = {
    "status": "completed",
    "gpu": torch.cuda.get_device_name(device),
    "pilot_documents": processed,
    "training_documents": len(rp.train_df),
    "mean_sequence_length": float(lengths.mean()),
    "max_sequence_length": int(lengths.max()),
    "max_allowed_length": MAX_LENGTH,
    "batch_size": BATCH_SIZE,
    "embedding_dim": EMBED_DIM,
    "hidden_size_per_direction": HIDDEN_SIZE,
    "attention_dim": ATTENTION_DIM,
    "pilot_elapsed_seconds": elapsed,
    "seconds_per_document": seconds_per_doc,
    "mean_batch_seconds": float(np.mean(batch_times)),
    "estimated_training_hours_per_epoch": epoch_hours,
    "estimated_training_hours_5_epochs": epoch_hours * 5,
    "estimated_training_hours_10_epochs": epoch_hours * 10,
    "estimated_training_hours_20_epochs": epoch_hours * 20,
    "peak_allocated_gpu_mb":
        torch.cuda.max_memory_allocated() / 1024**2,
    "peak_reserved_gpu_mb":
        torch.cuda.max_memory_reserved() / 1024**2,
    "pilot_model_parameters": n_parameters,
    "embedding_initialization": "random_for_timing_only"
}

with open(
    OUT / "laat_pilot.json", "w"
) as f:

    json.dump(report, f, indent=2)

print("\n===== LAAT PILOT RESULTS =====")

print(
    json.dumps(report, indent=2)
)

print(
    "LAAT PILOT COMPLETED.",
    flush=True
)
