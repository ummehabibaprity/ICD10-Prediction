import os

os.environ["RUN_PHASE"] = "none"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import re
import json
import time
import random
import hashlib
import inspect
import fcntl
import gc

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import f1_score

# ============================================================
# CONFIGURATION
# ============================================================

START = time.time()

SEED = 42

# Exactly five LAAT training epochs.
MAX_EPOCHS = 5

MAX_LENGTH = 4000
EMBED_DIM = 100
HIDDEN_SIZE = 512
ATTENTION_DIM = 512
DROPOUT = 0.3
BATCH_SIZE = 8
LEARNING_RATE = 0.001
MIN_COUNT = 2
TOP_K = 50

# Separate Word2Vec embedding preparation.
W2V_EPOCHS = 5
W2V_WINDOW = 5
W2V_WORKERS = 1

SAVE_EVERY = 500
LOG_EVERY = 250

ROOT = Path("outputs_revised")
OUT = ROOT / "laat_baseline"

OUT.mkdir(parents=True, exist_ok=True)

RESUME = OUT / "laat_resume.pt"
BEST = OUT / "laat_best.pt"
RESULT = OUT / "laat_results.json"
EMBEDDINGS = OUT / "laat_embeddings.pt"

# ============================================================
# PREVENT DUPLICATE RUNS
# ============================================================

lock = open(OUT / "laat.lock", "a")

try:

    fcntl.flock(
        lock,
        fcntl.LOCK_EX | fcntl.LOCK_NB
    )

except BlockingIOError:

    raise SystemExit(
        "LAAT experiment is already running."
    )

if RESULT.exists():

    previous = json.loads(
        RESULT.read_text()
    )

    if previous.get("status") == "completed":

        print("LAAT experiment already completed.")

        raise SystemExit(0)

# ============================================================
# GENSIM / SCIPY COMPATIBILITY
# ============================================================

import scipy
import scipy.linalg
import scipy.linalg.special_matrices as sm

if not hasattr(scipy.linalg, "triu"):

    scipy.linalg.triu = np.triu

if not hasattr(sm, "triu"):

    sm.triu = np.triu

import gensim
from gensim.models import Word2Vec

print("Gensim:", gensim.__version__, flush=True)
print("SciPy:", scipy.__version__, flush=True)
print("PyTorch:", torch.__version__, flush=True)

# ============================================================
# LOAD EXISTING DATASET
# ============================================================

import revised_pipeline as rp

assert torch.cuda.is_available(), (
    "An allocated GPU is required."
)

device = torch.device("cuda")

print(
    "GPU:",
    torch.cuda.get_device_name(device),
    flush=True
)

def seed_all(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

seed_all(SEED)

assert len(rp.train_df) == 80818
assert len(rp.dev_df) == 17158
assert len(rp.test_df) == 17126

assert rp.TOP_K == TOP_K

codes = [
    str(c) for c in rp.top_codes
]

alignment = json.loads(
    (
        ROOT / "reviewer_analysis"
        / "prediction_alignment.json"
    ).read_text()
)

assert alignment[
    "primary_text_selection_alignment_pass"
]

assert codes == alignment["top_codes"]

# ============================================================
# VERIFY PATIENT-LEVEL DISJOINTNESS
# ============================================================

train_patients = set(
    rp.train_df.subject_id
)

dev_patients = set(
    rp.dev_df.subject_id
)

test_patients = set(
    rp.test_df.subject_id
)

assert train_patients.isdisjoint(
    dev_patients
)

assert train_patients.isdisjoint(
    test_patients
)

assert dev_patients.isdisjoint(
    test_patients
)

def make_labels(df):

    y = np.zeros(
        (len(df), TOP_K),
        dtype=np.float32
    )

    for i, diagnoses in enumerate(
        df["codes"]
    ):

        for code in diagnoses:

            if code in rp.label_to_index:

                y[
                    i,
                    rp.label_to_index[code]
                ] = 1

    return y

train_y = make_labels(rp.train_df)
dev_y = make_labels(rp.dev_df)
test_y = make_labels(rp.test_df)

assert int(train_y.sum()) == 434261
assert int(dev_y.sum()) == 93078
assert int(test_y.sum()) == 90662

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
    test_y.astype(np.int8)
) == alignment["test_label_matrix_hash"]

print(
    "Patient split, label order and test alignment: PASS",
    flush=True
)

# ============================================================
# REPRODUCIBILITY SIGNATURES
# ============================================================

def dataset_signature(df, labels):

    h = hashlib.sha256()

    h.update(
        df[
            ["subject_id", "hadm_id"]
        ].to_numpy(
            dtype=np.int64
        ).tobytes()
    )

    h.update(
        labels.astype(np.int8).tobytes()
    )

    for text in df["text_raw"]:

        h.update(
            hashlib.sha256(
                str(text).encode("utf-8")
            ).digest()
        )

    return h.hexdigest()

metadata = {
    "architecture": "LAAT",
    "implementation": "adapted_LAAT",
    "seed": SEED,
    "epochs": MAX_EPOCHS,
    "max_length": MAX_LENGTH,
    "embedding_dim": EMBED_DIM,
    "hidden_size_per_direction": HIDDEN_SIZE,
    "attention_dim": ATTENTION_DIM,
    "dropout": DROPOUT,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "loss": "BCE",
    "optimizer": "AdamW",
    "precision": "AMP_FP16",
    "word2vec_epochs": W2V_EPOCHS,
    "word2vec_window": W2V_WINDOW,
    "word2vec_workers": W2V_WORKERS,
    "word2vec_algorithm": "skipgram",
    "minimum_word_count": MIN_COUNT,
    "input": "raw_discharge_summary",
    "tokenization": "lowercase_regex_words_remove_numeric_only",
    "top_codes": codes,
    "train_signature": dataset_signature(
        rp.train_df, train_y
    ),
    "dev_signature": dataset_signature(
        rp.dev_df, dev_y
    ),
    "test_signature": dataset_signature(
        rp.test_df, test_y
    ),
    "pipeline_sha256": hashlib.sha256(
        Path(rp.__file__).read_bytes()
    ).hexdigest(),
    "script_sha256": hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest(),
    "gensim_version": gensim.__version__,
    "torch_version": str(torch.__version__)
}

# ============================================================
# ATOMIC OUTPUT SAVING
# ============================================================

def save_json(path, obj):

    tmp = Path(str(path) + ".tmp")

    with open(tmp, "w") as f:

        json.dump(
            obj,
            f,
            indent=2,
            default=float
        )

    os.replace(tmp, path)

def save_torch(path, obj):

    tmp = Path(str(path) + ".tmp")

    torch.save(obj, tmp)

    os.replace(tmp, path)

# ============================================================
# TOKENIZATION
# Exactly the same approach as the successful pilot.
# ============================================================

WORD_RE = re.compile(r"\b\w+\b")

def tokenize(text):

    return [
        w for w in WORD_RE.findall(
            str(text).lower()
        )
        if not w.isnumeric()
    ][:MAX_LENGTH]

# ============================================================
# TRAINING-ONLY WORD2VEC
# ============================================================

class TrainingCorpus:

    def __iter__(self):

        for text in rp.train_df["text_raw"]:

            words = tokenize(text)

            if words:

                yield words

def stable_hash(word):

    return int.from_bytes(
        hashlib.sha256(
            str(word).encode("utf-8")
        ).digest()[:8],
        byteorder="little"
    )

embedding_metadata = {
    "train_signature":
        metadata["train_signature"],
    "seed": SEED,
    "embedding_dim": EMBED_DIM,
    "window": W2V_WINDOW,
    "min_count": MIN_COUNT,
    "epochs": W2V_EPOCHS,
    "workers": W2V_WORKERS,
    "max_length": MAX_LENGTH,
    "algorithm": "skipgram",
    "gensim_version": gensim.__version__,
    "tokenization":
        metadata["tokenization"]
}

if EMBEDDINGS.exists():

    print(
        "Loading saved training-only embeddings...",
        flush=True
    )

    saved = torch.load(
        EMBEDDINGS,
        map_location="cpu",
        weights_only=False
    )

    assert (
        saved["metadata"] ==
        embedding_metadata
    ), "Embedding cache metadata mismatch."

    vocab = saved["vocab"]

    embedding_matrix = (
        saved["embedding_matrix"]
        .float()
    )

    del saved

else:

    print(
        "Training Word2Vec on training documents only...",
        flush=True
    )

    w2v_start = time.time()

    corpus = TrainingCorpus()

    parameters = {
        "window": W2V_WINDOW,
        "min_count": MIN_COUNT,
        "workers": W2V_WORKERS,
        "seed": SEED,
        "sg": 1,
        "negative": 5,
        "hashfxn": stable_hash
    }

    # Support both older and newer Gensim APIs.

    available = inspect.signature(
        Word2Vec.__init__
    ).parameters

    if "vector_size" in available:

        parameters["vector_size"] = EMBED_DIM

    else:

        parameters["size"] = EMBED_DIM

    w2v = Word2Vec(**parameters)

    print(
        "Building Word2Vec vocabulary...",
        flush=True
    )

    w2v.build_vocab(corpus)

    print(
        "Word2Vec corpus documents:",
        w2v.corpus_count,
        flush=True
    )

    for epoch in range(W2V_EPOCHS):

        epoch_start = time.time()

        # Linear learning-rate decay across
        # the embedding preparation budget.

        start_alpha = (
            0.025
            - (0.025 - 0.0001)
            * epoch / W2V_EPOCHS
        )

        end_alpha = (
            0.025
            - (0.025 - 0.0001)
            * (epoch + 1) / W2V_EPOCHS
        )

        w2v.train(
            corpus,
            total_examples=w2v.corpus_count,
            epochs=1,
            start_alpha=start_alpha,
            end_alpha=end_alpha
        )

        print(
            f"Word2Vec epoch "
            f"{epoch+1}/{W2V_EPOCHS} completed | "
            f"minutes="
            f"{(time.time()-epoch_start)/60:.2f}",
            flush=True
        )

    if hasattr(
        w2v.wv, "index_to_key"
    ):

        words = list(
            w2v.wv.index_to_key
        )

    else:

        words = list(
            w2v.wv.index2word
        )

    vocab = {
        "<PAD>": 0,
        "<UNK>": 1
    }

    for word in words:

        vocab[word] = len(vocab)

    rng = np.random.default_rng(SEED)

    matrix = rng.normal(
        0,
        0.05,
        size=(len(vocab), EMBED_DIM)
    ).astype(np.float32)

    matrix[0] = 0.0

    for word in words:

        matrix[vocab[word]] = (
            w2v.wv[word]
        )

    embedding_matrix = (
        torch.from_numpy(matrix)
    )

    save_torch(
        EMBEDDINGS,
        {
            "metadata": embedding_metadata,
            "vocab": vocab,
            "embedding_matrix":
                embedding_matrix
        }
    )

    print(
        "Word2Vec preparation completed | "
        f"minutes="
        f"{(time.time()-w2v_start)/60:.2f}",
        flush=True
    )

    del w2v, matrix, words
    gc.collect()

assert embedding_matrix.shape == (
    len(vocab), EMBED_DIM
)

print(
    "Vocabulary size:",
    len(vocab),
    flush=True
)

# ============================================================
# ENCODE TRAIN / DEV / TEST
# ============================================================

def encode_dataset(df, name):

    documents = []

    raw_tokens = 0
    unknown_tokens = 0
    empty_documents = 0

    for i, text in enumerate(
        df["text_raw"], 1
    ):

        words = tokenize(text)

        if not words:

            empty_documents += 1

        ids = np.asarray(
            [
                vocab.get(w, 1)
                for w in words
            ] or [1],
            dtype=np.int32
        )

        documents.append(ids)

        raw_tokens += len(ids)

        unknown_tokens += int(
            (ids == 1).sum()
        )

        if i % 20000 == 0:

            print(
                f"Encoding {name}: "
                f"{i:,}/{len(df):,}",
                flush=True
            )

    lengths = np.asarray([
        len(x) for x in documents
    ])

    stats = {
        "documents": len(documents),
        "mean_length": float(lengths.mean()),
        "median_length": float(
            np.median(lengths)
        ),
        "max_length": int(lengths.max()),
        "documents_at_length_limit": int(
            (lengths == MAX_LENGTH).sum()
        ),
        "encoded_tokens": raw_tokens,
        "unknown_tokens": unknown_tokens,
        "unknown_token_pct": (
            100.0 * unknown_tokens
            / max(raw_tokens, 1)
        ),
        "empty_tokenized_documents":
            empty_documents
    }

    print(
        name,
        json.dumps(stats),
        flush=True
    )

    return documents, stats

print(
    "Encoding datasets...",
    flush=True
)

train_x, train_stats = encode_dataset(
    rp.train_df, "train"
)

dev_x, dev_stats = encode_dataset(
    rp.dev_df, "dev"
)

test_x, test_stats = encode_dataset(
    rp.test_df, "test"
)

encoding_stats = {
    "train": train_stats,
    "dev": dev_stats,
    "test": test_stats
}

save_json(
    OUT / "laat_encoding_stats.json",
    encoding_stats
)

# ============================================================
# LAAT ARCHITECTURE
# BiLSTM + label-specific attention.
# ============================================================

class LAAT(nn.Module):

    def __init__(self, embeddings):

        super().__init__()

        self.embedding = (
            nn.Embedding.from_pretrained(
                embeddings,
                freeze=False,
                padding_idx=0
            )
        )

        self.dropout = nn.Dropout(
            DROPOUT
        )

        self.encoder = nn.LSTM(
            input_size=EMBED_DIM,
            hidden_size=HIDDEN_SIZE,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        encoder_dim = HIDDEN_SIZE * 2

        self.attention_projection = nn.Linear(
            encoder_dim,
            ATTENTION_DIM,
            bias=False
        )

        self.label_attention = nn.Linear(
            ATTENTION_DIM,
            TOP_K,
            bias=False
        )

        self.classifier_weight = nn.Parameter(
            torch.empty(
                TOP_K, encoder_dim
            )
        )

        self.classifier_bias = nn.Parameter(
            torch.zeros(TOP_K)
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

        encoded, _ = self.encoder(
            packed
        )

        encoded, _ = (
            nn.utils.rnn.pad_packed_sequence(
                encoded,
                batch_first=True,
                total_length=ids.shape[1]
            )
        )

        encoded = self.dropout(
            encoded
        )

        projected = torch.tanh(
            self.attention_projection(
                encoded
            )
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

        return (
            logits + self.classifier_bias
        )

# ============================================================
# INITIALIZE MODEL AND OPTIMIZER
# ============================================================

seed_all(SEED)

model = LAAT(
    embedding_matrix.clone()
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

criterion = nn.BCEWithLogitsLoss()

scaler = torch.amp.GradScaler(
    "cuda"
)

parameters = sum(
    p.numel()
    for p in model.parameters()
)

print(
    "LAAT model parameters:",
    parameters,
    flush=True
)

# ============================================================
# DYNAMIC BATCH PADDING
# ============================================================

def make_batch(documents, labels, indices):

    batch = [
        documents[int(i)]
        for i in indices
    ]

    lengths = torch.tensor(
        [len(x) for x in batch],
        dtype=torch.long
    )

    max_len = int(
        lengths.max().item()
    )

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

    return ids, lengths, targets

# ============================================================
# DEVELOPMENT AND TEST INFERENCE
# ============================================================

@torch.inference_mode()
def infer(documents, labels):

    model.eval()

    probabilities = []
    total_loss = 0.0
    n_documents = 0

    for begin in range(
        0, len(documents), BATCH_SIZE
    ):

        indices = np.arange(
            begin,
            min(
                begin + BATCH_SIZE,
                len(documents)
            )
        )

        ids, lengths, y = make_batch(
            documents,
            labels,
            indices
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            logits = model(
                ids, lengths
            )

            loss = criterion(
                logits, y
            )

        p = torch.sigmoid(
            logits.float()
        ).cpu().numpy()

        probabilities.append(p)

        total_loss += (
            loss.item() * len(indices)
        )

        n_documents += len(indices)

    probs = np.concatenate(
        probabilities,
        axis=0
    )

    assert probs.shape == labels.shape
    assert np.isfinite(probs).all()

    return (
        probs,
        total_loss / n_documents
    )

# ============================================================
# RESUME SUPPORT
# ============================================================

def get_rng_state():

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state()
    }

def restore_rng_state(state):

    random.setstate(
        state["python"]
    )

    np.random.set_state(
        state["numpy"]
    )

    torch.set_rng_state(
        state["torch"]
    )

    torch.cuda.set_rng_state(
        state["cuda"]
    )

start_epoch = 1
start_batch = 0

best_score = -1.0
best_epoch = -1
best_state = None

history = []

partial_loss = 0.0
partial_docs = 0
partial_seconds = 0.0

if RESUME.exists():

    print(
        "Loading existing resume checkpoint...",
        flush=True
    )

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
        state["model_state"],
        strict=True
    )

    optimizer.load_state_dict(
        state["optimizer_state"]
    )

    scaler.load_state_dict(
        state["scaler_state"]
    )

    start_epoch = state["next_epoch"]
    start_batch = state["next_batch"]

    best_score = state["best_score"]
    best_epoch = state["best_epoch"]
    best_state = state["best_state"]

    history = state["history"]

    partial_loss = state["partial_loss"]
    partial_docs = state["partial_docs"]
    partial_seconds = state["partial_seconds"]

    restore_rng_state(
        state["rng"]
    )

    del state
    gc.collect()

    print(
        f"Resuming epoch={start_epoch}, "
        f"batch={start_batch}",
        flush=True
    )

def save_resume(
    next_epoch,
    next_batch,
    running_loss,
    running_docs,
    running_seconds
):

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
            "next_batch": next_batch,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "best_state": best_state,
            "history": history,
            "partial_loss": running_loss,
            "partial_docs": running_docs,
            "partial_seconds":
                running_seconds,
            "rng": get_rng_state()
        }
    )

# ============================================================
# TRAIN FOR EXACTLY FIVE EPOCHS
# ============================================================

torch.cuda.reset_peak_memory_stats()

n_batches = (
    len(train_x) + BATCH_SIZE - 1
) // BATCH_SIZE

print(
    f"Starting LAAT training: "
    f"{MAX_EPOCHS} epochs | "
    f"{n_batches} batches per epoch",
    flush=True
)

for epoch in range(
    start_epoch,
    MAX_EPOCHS + 1
):

    epoch_start = time.time()

    rng = np.random.default_rng(
        SEED + epoch
    )

    order = rng.permutation(
        len(train_x)
    )

    if epoch == start_epoch:

        batch_offset = start_batch

        running_loss = partial_loss
        running_docs = partial_docs

        previous_seconds = (
            partial_seconds
        )

    else:

        batch_offset = 0

        running_loss = 0.0
        running_docs = 0

        previous_seconds = 0.0

    model.train()

    for batch_number in range(
        batch_offset,
        n_batches
    ):

        begin = (
            batch_number * BATCH_SIZE
        )

        indices = order[
            begin:begin+BATCH_SIZE
        ]

        ids, lengths, y = make_batch(
            train_x,
            train_y,
            indices
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            logits = model(
                ids, lengths
            )

            loss = criterion(
                logits, y
            )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Nonfinite LAAT training loss."
            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)
        scaler.update()

        running_loss += (
            loss.item() * len(indices)
        )

        running_docs += len(indices)

        completed_batches = (
            batch_number + 1
        )

        if (
            completed_batches % LOG_EVERY == 0
            or completed_batches == n_batches
        ):

            print(
                f"E{epoch}/{MAX_EPOCHS} | "
                f"batch="
                f"{completed_batches}/"
                f"{n_batches} | "
                f"docs={running_docs}/"
                f"{len(train_x)} | "
                f"loss="
                f"{running_loss/running_docs:.4f}",
                flush=True
            )

        if (
            completed_batches % SAVE_EVERY == 0
            or completed_batches == n_batches
        ):

            save_resume(
                epoch,
                completed_batches,
                running_loss,
                running_docs,
                previous_seconds
                + time.time()
                - epoch_start
            )

            print(
                f"Resume saved: "
                f"epoch={epoch}, "
                f"batch={completed_batches}",
                flush=True
            )

    assert running_docs == len(train_x)

    # Development evaluation only.

    print(
        f"Evaluating development set "
        f"after epoch {epoch}...",
        flush=True
    )

    dev_probs, dev_loss = infer(
        dev_x,
        dev_y
    )

    dev_pred = (
        dev_probs >= 0.5
    ).astype(np.int8)

    dev_micro = float(
        f1_score(
            dev_y,
            dev_pred,
            average="micro",
            zero_division=0
        )
    )

    dev_macro = float(
        f1_score(
            dev_y,
            dev_pred,
            average="macro",
            zero_division=0
        )
    )

    if dev_micro > best_score:

        best_score = dev_micro
        best_epoch = epoch

        best_state = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }

    elapsed = (
        previous_seconds
        + time.time()
        - epoch_start
    )

    history.append({
        "epoch": epoch,
        "train_loss":
            running_loss / running_docs,
        "dev_loss": dev_loss,
        "dev_micro_at_0.5": dev_micro,
        "dev_macro_at_0.5": dev_macro,
        "minutes": elapsed / 60,
        "gpu": torch.cuda.get_device_name(
            device
        )
    })

    # Save the latest training state AND
    # best development model together.

    save_resume(
        epoch + 1,
        0,
        0.0,
        0,
        0.0
    )

    save_json(
        OUT / "laat_history.json",
        history
    )

    print(
        f"E{epoch}/{MAX_EPOCHS} COMPLETE | "
        f"dev_micro@0.5={dev_micro:.4f} | "
        f"dev_macro@0.5={dev_macro:.4f} | "
        f"best_epoch={best_epoch} | "
        f"minutes={elapsed/60:.2f}",
        flush=True
    )

assert len(history) == MAX_EPOCHS
assert best_state is not None

peak_training_memory = (
    torch.cuda.max_memory_allocated()
    / 1024**2
)

# ============================================================
# LOAD BEST DEVELOPMENT CHECKPOINT
# ============================================================

print(
    f"All five epochs completed. "
    f"Selected epoch: {best_epoch}",
    flush=True
)

model.load_state_dict(
    best_state,
    strict=True
)

del optimizer, scaler

gc.collect()
torch.cuda.empty_cache()

# ============================================================
# DEVELOPMENT-ONLY THRESHOLD OPTIMIZATION
# ============================================================

dev_probs, _ = infer(
    dev_x,
    dev_y
)

thresholds = np.asarray(
    rp.tune_thresholds(
        dev_probs,
        dev_y
    ),
    dtype=np.float32
)

assert thresholds.shape == (TOP_K,)
assert np.isfinite(thresholds).all()

assert (
    (thresholds >= 0)
    & (thresholds <= 1)
).all()

dev_metrics = rp.detailed_eval(
    dev_probs,
    dev_y,
    thresholds,
    rp.train_freq
)

save_torch(
    BEST,
    {
        "metadata": metadata,
        "architecture": "LAAT",
        "state_dict": best_state,
        "vocab_size": len(vocab),
        "top_codes": codes,
        "thresholds":
            thresholds.tolist(),
        "best_epoch": best_epoch,
        "best_dev_micro_at_0.5":
            best_score
    }
)

# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print(
    "Evaluating final test set...",
    flush=True
)

test_probs, _ = infer(
    test_x,
    test_y
)

test_metrics = rp.detailed_eval(
    test_probs,
    test_y,
    thresholds,
    rp.train_freq
)

# ============================================================
# SAVE ALIGNED PREDICTIONS
# ============================================================

def save_predictions(
    path,
    probs,
    labels,
    df
):

    tmp = Path(str(path) + ".tmp")

    with open(tmp, "wb") as f:

        np.savez_compressed(
            f,
            probs=probs,
            y_true=labels,
            thresholds=thresholds,
            subject_id=df.subject_id.to_numpy(
                dtype=np.int64
            ),
            hadm_id=df.hadm_id.to_numpy(
                dtype=np.int64
            ),
            top_codes=np.asarray(codes)
        )

    os.replace(tmp, path)

save_predictions(
    OUT / "laat_dev_predictions.npz",
    dev_probs,
    dev_y,
    rp.dev_df
)

save_predictions(
    OUT / "laat_test_predictions.npz",
    test_probs,
    test_y,
    rp.test_df
)

# ============================================================
# PER-CODE AND FREQUENCY-GROUP RESULTS
# ============================================================

pd.DataFrame(
    test_metrics["per_class"]
).to_csv(
    OUT / "laat_percode.csv",
    index=False
)

group_rows = []

for group, values in (
    test_metrics["frequency_groups"].items()
):

    group_rows.append({
        "frequency_group": group,
        **values
    })

pd.DataFrame(
    group_rows
).to_csv(
    OUT / "laat_frequency_groups.csv",
    index=False
)

pd.DataFrame(
    history
).to_csv(
    OUT / "laat_training_history.csv",
    index=False
)

# ============================================================
# PUBLICATION-QUALITY LEARNING CURVES
# ============================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

epochs = [
    r["epoch"] for r in history
]

fig, ax = plt.subplots(
    figsize=(7, 4)
)

ax.plot(
    epochs,
    [
        r["dev_micro_at_0.5"]
        for r in history
    ],
    "o-",
    color="black",
    label="Micro-F1"
)

ax.plot(
    epochs,
    [
        r["dev_macro_at_0.5"]
        for r in history
    ],
    "s--",
    color="gray",
    label="Macro-F1"
)

ax.axvline(
    best_epoch,
    color="gray",
    linestyle=":",
    label="Selected checkpoint"
)

ax.set_xlabel("Training epoch")
ax.set_ylabel("Development F1 at threshold 0.5")
ax.set_xticks(epochs)

ax.legend(frameon=False)
ax.grid(alpha=0.15)

fig.tight_layout()

for ext in ["png", "pdf"]:

    fig.savefig(
        OUT / f"laat_learning_curve.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# ============================================================
# FINAL RESULTS
# ============================================================

report = {
    "status": "completed",
    "metadata": metadata,
    "gpu": torch.cuda.get_device_name(
        device
    ),
    "cuda_runtime": torch.version.cuda,
    "vocabulary_size": len(vocab),
    "model_parameters": parameters,
    "epochs_completed": len(history),
    "best_epoch": best_epoch,
    "best_dev_micro_at_0.5":
        best_score,
    "thresholds": thresholds.tolist(),
    "encoding_statistics":
        encoding_stats,
    "development_metrics":
        dev_metrics,
    "test_metrics":
        test_metrics,
    "history": history,
    "peak_allocated_gpu_mb_current_session":
        peak_training_memory,
    "total_epoch_minutes": sum(
        r["minutes"]
        for r in history
    ),
    "session_runtime_minutes":
        (time.time() - START) / 60
}

save_json(
    RESULT,
    report
)

print("\n===== FINAL LAAT RESULTS =====")

print("Epochs completed:", len(history))
print("Best epoch:", best_epoch)
print("Parameters:", parameters)

for metric in [
    "micro_f1",
    "macro_f1",
    "micro_precision",
    "micro_recall"
]:

    print(
        f"Test {metric}: "
        f"{test_metrics[metric]:.6f}"
    )

print(
    "Total epoch minutes:",
    round(
        report["total_epoch_minutes"],
        2
    )
)

print(
    "Session runtime minutes:",
    round(
        report["session_runtime_minutes"],
        2
    )
)

print("Saved:", RESULT)

print(
    "ALL LAAT EXPERIMENTS COMPLETED.",
    flush=True
)
