import os, json, re, time, csv
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
import revised_pipeline as rp

START = time.time()
OUT = rp.OUT_DIR
MAX_LENGTH = 512
BATCH_SIZE = 256

os.makedirs(OUT, exist_ok=True)

tok = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased"
)

# Clean missing text

def clean_text(text):
    if pd.isna(text):
        return ""
    return str(text)

# Approximate sentence count

def sentence_count(text):
    text = clean_text(text).strip()
    if not text:
        return 0

    return len([
        s for s in re.split(r"(?<=[.!?])\s+", text)
        if s.strip()
    ])

# Whitespace-separated word count

def word_count(text):
    return len(clean_text(text).split())

# Actual DistilBERT token lengths
# No truncation and no padding

def tokenizer_lengths(texts):
    lengths = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]

        encoded = tok(
            batch,
            add_special_tokens=False,
            truncation=False,
            padding=False,
            return_length=True,
            verbose=False
        )

        lengths.extend(encoded["length"])

    return np.asarray(lengths, dtype=np.int64)

# Descriptive statistics

def describe(values):
    values = np.asarray(values)

    return {
        "total": int(values.sum()),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "min": int(values.min()),
        "max": int(values.max()),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95))
    }

def retention(original, filtered):
    total = original.sum()
    return float(100 * filtered.sum() / total) if total else None

# Calculate statistics for one split

def analyze(name, raw, filtered, raw_tokens, filt_tokens):

    n = len(raw)

    raw_s = np.asarray([sentence_count(t) for t in raw])
    filt_s = np.asarray([sentence_count(t) for t in filtered])

    raw_w = np.asarray([word_count(t) for t in raw])
    filt_w = np.asarray([word_count(t) for t in filtered])

    # Account for special tokens in the 512-token limit

    special = tok.num_special_tokens_to_add(pair=False)
    content_limit = MAX_LENGTH - special

    raw_over = int((raw_tokens > content_limit).sum())
    filt_over = int((filt_tokens > content_limit).sum())

    sent_ret = retention(raw_s, filt_s)
    word_ret = retention(raw_w, filt_w)
    token_ret = retention(raw_tokens, filt_tokens)

    empty_raw = sum(not t.strip() for t in raw)
    empty_filtered = sum(not t.strip() for t in filtered)

    newly_empty = sum(
        bool(a.strip()) and not b.strip()
        for a, b in zip(raw, filtered)
    )

    unchanged = sum(
        a == b for a, b in zip(raw, filtered)
    )

    result = {
        "n_notes": n,

        "orig_sentences": int(raw_s.sum()),
        "filtered_sentences": int(filt_s.sum()),
        "sentence_retention_pct": sent_ret,

        "orig_words": int(raw_w.sum()),
        "filtered_words": int(filt_w.sum()),
        "word_retention_pct": word_ret,

        "orig_tokens": int(raw_tokens.sum()),
        "filtered_tokens": int(filt_tokens.sum()),
        "token_retention_pct": token_ret,
        "token_reduction_pct": 100.0 - token_ret,

        "original_sentence_stats": describe(raw_s),
        "filtered_sentence_stats": describe(filt_s),

        "original_word_stats": describe(raw_w),
        "filtered_word_stats": describe(filt_w),

        "original_token_stats": describe(raw_tokens),
        "filtered_token_stats": describe(filt_tokens),

        "max_model_length": MAX_LENGTH,
        "special_tokens": special,
        "content_token_limit": content_limit,

        "raw_notes_exceeding_limit": raw_over,
        "filtered_notes_exceeding_limit": filt_over,

        "raw_notes_exceeding_limit_pct": 100.0 * raw_over / n,
        "filtered_notes_exceeding_limit_pct": 100.0 * filt_over / n,

        "empty_raw_notes": int(empty_raw),
        "empty_filtered_notes": int(empty_filtered),
        "newly_empty_notes": int(newly_empty),

        "empty_filtered_notes_pct": 100.0 * empty_filtered / n,

        "unchanged_notes": int(unchanged),
        "unchanged_notes_pct": 100.0 * unchanged / n,

        "notes_with_fewer_tokens": int(
            (filt_tokens < raw_tokens).sum()
        ),

        "notes_with_more_tokens": int(
            (filt_tokens > raw_tokens).sum()
        )
    }

    print(f"\n===== {name.upper()} =====", flush=True)

    print(f"Notes: {n:,}", flush=True)

    print(
        f"Sentence retention: {sent_ret:.2f}%",
        flush=True
    )

    print(
        f"Word retention: {word_ret:.2f}%",
        flush=True
    )

    print(
        f"Tokenizer retention: {token_ret:.2f}%",
        flush=True
    )

    print(
        f"Token reduction: {100-token_ret:.2f}%",
        flush=True
    )

    print(
        f"Mean tokens: "
        f"{raw_tokens.mean():.2f} -> "
        f"{filt_tokens.mean():.2f}",
        flush=True
    )

    print(
        f"Median tokens: "
        f"{np.median(raw_tokens):.2f} -> "
        f"{np.median(filt_tokens):.2f}",
        flush=True
    )

    print(
        f"Notes exceeding model limit: "
        f"{raw_over:,} ({100*raw_over/n:.2f}%) -> "
        f"{filt_over:,} ({100*filt_over/n:.2f}%)",
        flush=True
    )

    print(
        f"Empty filtered notes: {empty_filtered:,}",
        flush=True
    )

    print(
        f"Newly empty notes: {newly_empty:,}",
        flush=True
    )

    print(
        f"Unchanged notes: {unchanged:,}",
        flush=True
    )

    return result

# Process each data split

stats = {}
all_raw = []
all_filtered = []
all_raw_tokens = []
all_filt_tokens = []

for name, df in [
    ("train", rp.train_df),
    ("dev", rp.dev_df),
    ("test", rp.test_df)
]:

    print(
        f"\nProcessing {name}: {len(df):,} notes",
        flush=True
    )

    raw = [
        clean_text(t) for t in df["text_raw"]
    ]

    filtered = [
        clean_text(t) for t in df["text_filtered"]
    ]

    print("Counting original tokens...", flush=True)
    raw_tokens = tokenizer_lengths(raw)

    print("Counting filtered tokens...", flush=True)
    filt_tokens = tokenizer_lengths(filtered)

    stats[name] = analyze(
        name, raw, filtered,
        raw_tokens, filt_tokens
    )

    all_raw.extend(raw)
    all_filtered.extend(filtered)
    all_raw_tokens.append(raw_tokens)
    all_filt_tokens.append(filt_tokens)

# Overall dataset statistics

stats["overall"] = analyze(
    "overall",
    all_raw,
    all_filtered,
    np.concatenate(all_raw_tokens),
    np.concatenate(all_filt_tokens)
)

# Save complete JSON results

output = {
    "metadata": {
        "tokenizer": "distilbert-base-uncased",
        "max_model_length": MAX_LENGTH,
        "token_counts_exclude_special_tokens": True,
        "token_count_truncation": False,
        "sentence_count_method": "punctuation_regex_approximation",
        "retention_method": "corpus_level_ratio",
        "runtime_minutes": float((time.time()-START)/60)
    },
    "statistics": stats
}

json_path = os.path.join(
    OUT, "filter_stats.json"
)

with open(json_path + ".tmp", "w") as f:
    json.dump(output, f, indent=2)

os.replace(json_path + ".tmp", json_path)

# Save compact CSV table

csv_path = os.path.join(
    OUT, "filter_stats_summary.csv"
)

fields = [
    "split",
    "n_notes",
    "original_sentences",
    "filtered_sentences",
    "sentence_retention_pct",
    "original_words",
    "filtered_words",
    "word_retention_pct",
    "original_tokens",
    "filtered_tokens",
    "token_retention_pct",
    "token_reduction_pct",
    "original_mean_tokens",
    "filtered_mean_tokens",
    "original_median_tokens",
    "filtered_median_tokens",
    "raw_exceeding_limit_pct",
    "filtered_exceeding_limit_pct",
    "empty_filtered_notes",
    "newly_empty_notes",
    "unchanged_notes"
]

with open(csv_path + ".tmp", "w", newline="") as f:

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for name, r in stats.items():

        writer.writerow({
            "split": name,
            "n_notes": r["n_notes"],
            "original_sentences": r["orig_sentences"],
            "filtered_sentences": r["filtered_sentences"],
            "sentence_retention_pct": r["sentence_retention_pct"],
            "original_words": r["orig_words"],
            "filtered_words": r["filtered_words"],
            "word_retention_pct": r["word_retention_pct"],
            "original_tokens": r["orig_tokens"],
            "filtered_tokens": r["filtered_tokens"],
            "token_retention_pct": r["token_retention_pct"],
            "token_reduction_pct": r["token_reduction_pct"],
            "original_mean_tokens": r["original_token_stats"]["mean"],
            "filtered_mean_tokens": r["filtered_token_stats"]["mean"],
            "original_median_tokens": r["original_token_stats"]["median"],
            "filtered_median_tokens": r["filtered_token_stats"]["median"],
            "raw_exceeding_limit_pct": r["raw_notes_exceeding_limit_pct"],
            "filtered_exceeding_limit_pct": r["filtered_notes_exceeding_limit_pct"],
            "empty_filtered_notes": r["empty_filtered_notes"],
            "newly_empty_notes": r["newly_empty_notes"],
            "unchanged_notes": r["unchanged_notes"]
        })

os.replace(csv_path + ".tmp", csv_path)

print(f"\nRuntime: {(time.time()-START)/60:.2f} minutes")
print(f"Saved: {json_path}")
print(f"Saved: {csv_path}")
print("ALL FILTER STATISTICS COMPLETED.", flush=True)
