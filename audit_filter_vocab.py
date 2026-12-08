import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import re
import json
import time
import hashlib

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

START = time.time()

ROOT = Path("outputs_revised")
OUT = ROOT / "reviewer_analysis"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
TOP_K = 50
ICD_VERSION = 10

NOTES_FILE = "discharge.csv.gz"
DX_FILE = "diagnoses_icd (1).csv.gz"
DESC_FILE = "d_icd_diagnoses.csv.gz"

MANUAL = {
    "denies", "without", "negative",
    "history", "status", "acute",
    "chronic", "no"
}

NEGATION = {
    "denies", "without", "negative", "no"
}

WORD_RE = re.compile(r"\b[a-z]{4,}\b")
SENT_RE = re.compile(r"(?<=[.!?])\s+")

# ============================================================
# RECONSTRUCT ORIGINAL PRE-FILTER COHORT
# ============================================================

print("[1/6] Reconstructing original cohort...", flush=True)

notes = pd.read_csv(
    NOTES_FILE,
    compression="infer"
).fillna("")

notes = notes.sort_values(
    ["hadm_id", "text"],
    ascending=[True, False]
).drop_duplicates("hadm_id")

dx = pd.read_csv(
    DX_FILE,
    compression="infer"
)

dx = dx[dx["icd_version"] == ICD_VERSION]

grp = (
    dx.groupby("hadm_id")["icd_code"]
    .apply(lambda s: sorted(set(s)))
    .reset_index()
    .rename(columns={"icd_code": "codes"})
)

joined = notes.merge(
    grp, on="hadm_id"
).reset_index(drop=True)

del notes, dx, grp

pats = joined[
    ["subject_id"]
].drop_duplicates()

multi = (
    joined.groupby("subject_id")["codes"]
    .apply(lambda s: int(any(
        len(x) > 1 for x in s
    )))
    .reset_index(name="m")
)

pats = pats.merge(
    multi, on="subject_id"
)

train_p, tmp_p = train_test_split(
    pats,
    test_size=0.30,
    stratify=pats["m"],
    random_state=SEED
)

dev_p, test_p = train_test_split(
    tmp_p,
    test_size=0.50,
    stratify=tmp_p["m"],
    random_state=SEED
)

smap = {
    **{
        int(s): "train"
        for s in train_p["subject_id"]
    },
    **{
        int(s): "dev"
        for s in dev_p["subject_id"]
    },
    **{
        int(s): "test"
        for s in test_p["subject_id"]
    }
}

joined["split"] = joined[
    "subject_id"
].map(smap)

assert joined["split"].notna().all()

assert set(train_p.subject_id).isdisjoint(
    dev_p.subject_id
)

assert set(train_p.subject_id).isdisjoint(
    test_p.subject_id
)

assert set(dev_p.subject_id).isdisjoint(
    test_p.subject_id
)

# ============================================================
# EXACT TRAINING-ONLY VOCABULARY CONSTRUCTION
# ============================================================

print("[2/6] Reconstructing vocabulary...", flush=True)

train_only = joined[
    joined["split"] == "train"
]

counter = Counter(
    c
    for codes in train_only["codes"]
    for c in codes
)

top_codes = [
    c for c, _ in counter.most_common(TOP_K)
]

code_index = {
    c: i for i, c in enumerate(top_codes)
}

top_set = set(top_codes)

with open(
    OUT / "prediction_alignment.json"
) as f:

    alignment = json.load(f)

assert top_codes == alignment["top_codes"]

desc = pd.read_csv(
    DESC_FILE,
    compression="infer"
)

desc = desc[
    (desc["icd_version"] == ICD_VERSION)
    & desc["icd_code"].isin(top_codes)
]

def title_words(text):

    return {
        w for w in WORD_RE.findall(
            str(text).lower()
        )
        if w not in ENGLISH_STOP_WORDS
    }

titles = (
    desc["long_title"]
    .dropna()
    .astype(str)
)

icd_vocab = set()

for title in titles:

    icd_vocab.update(
        title_words(title)
    )

vocab = icd_vocab | MANUAL

active_manual = {
    w for w in MANUAL
    if WORD_RE.fullmatch(w)
}

inactive_manual = MANUAL - active_manual

manual_only_vocab = MANUAL - icd_vocab

print("ICD-derived vocabulary:", len(icd_vocab))
print("Manually specified terms:", len(MANUAL))
print("Total vocabulary:", len(vocab))
print("Overlapping terms:", sorted(
    icd_vocab & MANUAL
))
print("Inactive manual terms:", sorted(
    inactive_manual
))

assert "no" in inactive_manual

# ============================================================
# PER-CODE DESCRIPTION TERMS
# ============================================================

code_terms = {
    c: set() for c in top_codes
}

for c, title in zip(
    desc["icd_code"],
    desc["long_title"]
):

    if pd.notna(title):

        code_terms[c].update(
            title_words(title)
        )

# Map vocabulary terms to codes.

term_to_codes = {}

for c, terms in code_terms.items():

    for term in terms:

        term_to_codes.setdefault(
            term, set()
        ).add(code_index[c])

vocabulary_report = {
    "top_codes": top_codes,
    "training_only_selection": True,
    "icd_derived_terms": sorted(icd_vocab),
    "manual_terms": sorted(MANUAL),
    "manual_only_terms": sorted(
        manual_only_vocab
    ),
    "overlapping_terms": sorted(
        icd_vocab & MANUAL
    ),
    "active_manual_terms": sorted(
        active_manual
    ),
    "inactive_manual_terms": sorted(
        inactive_manual
    ),
    "full_vocabulary": sorted(vocab),
    "counts": {
        "icd_derived": len(icd_vocab),
        "manual": len(MANUAL),
        "manual_only": len(manual_only_vocab),
        "overlap": len(icd_vocab & MANUAL),
        "total": len(vocab)
    }
}

# ============================================================
# AUDIT EXACT FILTERING RULES
# ============================================================

print("[3/6] Auditing sentence matching...", flush=True)

split_rows = []
term_rows = []
association_rows = []

expected = {
    "train": 80818,
    "dev": 17158,
    "test": 17126
}

expected_positive_labels = {
    "train": 434261,
    "dev": 93078,
    "test": 90662
}

def digest(a):

    return hashlib.sha256(
        np.ascontiguousarray(a).tobytes()
    ).hexdigest()

def pct(a, b):

    return 100.0 * a / b if b else 0.0

for split in ["train", "dev", "test"]:

    print("\n" + "=" * 60)
    print("AUDITING:", split)
    print("=" * 60, flush=True)

    df = joined[
        joined["split"] == split
    ]

    stats = Counter()

    term_hits = Counter()
    term_exclusive = Counter()
    term_note_hits = Counter()

    term_removal_losses = Counter()

    positive_notes = np.zeros(
        TOP_K, dtype=np.int64
    )

    negative_notes = np.zeros(
        TOP_K, dtype=np.int64
    )

    positive_hits = np.zeros(
        TOP_K, dtype=np.int64
    )

    negative_hits = np.zeros(
        TOP_K, dtype=np.int64
    )

    eligible_positive = np.zeros(
        TOP_K, dtype=np.int64
    )

    excluded_positive = np.zeros(
        TOP_K, dtype=np.int64
    )

    retained_subjects = []
    retained_admissions = []
    retained_labels = []

    for n, row in enumerate(
        df.itertuples(index=False), 1
    ):

        stats["prefilter_documents"] += 1

        text = str(row.text)

        present_codes = (
            set(row.codes) & top_set
        )

        eligible = bool(present_codes)

        if eligible:

            stats["top50_eligible"] += 1

            for c in present_codes:

                eligible_positive[
                    code_index[c]
                ] += 1

        else:

            stats["no_top50_label"] += 1

        segments = SENT_RE.split(text)

        total_segments = 0
        retained = 0

        icd_only = 0
        manual_only = 0
        both = 0

        negation_only = 0
        without_negation = 0
        without_manual_additions = 0

        note_matches = set()
        note_exclusive = Counter()

        icd_note = False
        manual_note = False

        for sentence in segments:

            if not sentence.strip():
                continue

            total_segments += 1

            words = set(
                WORD_RE.findall(
                    sentence.lower()
                )
            )

            hits = words & vocab

            if not hits:
                continue

            retained += 1

            note_matches.update(hits)

            has_icd = bool(
                hits & icd_vocab
            )

            has_manual = bool(
                hits & MANUAL
            )

            icd_note |= has_icd
            manual_note |= has_manual

            if has_icd and has_manual:

                both += 1

            elif has_icd:

                icd_only += 1

            elif has_manual:

                manual_only += 1

            if hits <= NEGATION:

                negation_only += 1

            if hits - NEGATION:

                without_negation += 1

            if hits & icd_vocab:

                without_manual_additions += 1

            if len(hits) == 1:

                term = next(iter(hits))
                note_exclusive[term] += 1

        filter_nonempty = retained > 0

        stats["filter_nonempty_all"] += int(
            filter_nonempty
        )

        stats["empty_filtered_all"] += int(
            not filter_nonempty
        )

        if not eligible:

            continue

        # Count only documents eligible for Top-50.

        stats["eligible_segments"] += (
            total_segments
        )

        stats["eligible_retained_segments"] += (
            retained
        )

        if not filter_nonempty:

            stats["eligible_empty_filtered"] += 1

            for c in present_codes:

                excluded_positive[
                    code_index[c]
                ] += 1

            continue

        stats["final_documents"] += 1

        retained_subjects.append(
            int(row.subject_id)
        )

        retained_admissions.append(
            int(row.hadm_id)
        )

        label_vector = np.zeros(
            TOP_K, dtype=np.int8
        )

        for c in present_codes:

            label_vector[code_index[c]] = 1

        retained_labels.append(
            label_vector
        )

        stats["final_raw_segments"] += (
            total_segments
        )

        stats["final_retained_segments"] += (
            retained
        )

        stats["icd_only_segments"] += icd_only
        stats["manual_only_segments"] += manual_only
        stats["both_segments"] += both

        stats["negation_only_segments"] += (
            negation_only
        )

        stats["segments_without_negation"] += (
            without_negation
        )

        stats["segments_icd_vocabulary_only"] += (
            without_manual_additions
        )

        stats["notes_with_icd_matches"] += int(
            icd_note
        )

        stats["notes_with_manual_matches"] += int(
            manual_note
        )

        stats["notes_empty_without_negation"] += int(
            without_negation == 0
        )

        stats[
            "notes_empty_without_manual_additions"
        ] += int(
            without_manual_additions == 0
        )

        term_note_hits.update(
            note_matches
        )

        term_exclusive.update(
            note_exclusive
        )

        for term in note_matches & MANUAL:

            if note_exclusive[term] == retained:

                term_removal_losses[term] += 1

        # Per-code lexical association.
        # Labels are used only for this post-hoc
        # analysis, not for constructing vocabulary.

        hit_indices = set()

        for term in note_matches:

            hit_indices.update(
                term_to_codes.get(term, set())
            )

        hit_vector = np.zeros(
            TOP_K, dtype=np.int8
        )

        for i in hit_indices:

            hit_vector[i] = 1

        positive_notes += label_vector
        negative_notes += 1 - label_vector

        positive_hits += (
            label_vector * hit_vector
        )

        negative_hits += (
            (1 - label_vector) * hit_vector
        )

        if n % 10000 == 0:

            print(
                f"{split}: {n:,}/{len(df):,}",
                flush=True
            )

    # ========================================================
    # VERIFY EXACT COHORT
    # ========================================================

    final_n = stats["final_documents"]

    assert final_n == expected[split], (
        split, final_n, expected[split]
    )

    assert int(positive_notes.sum()) == (
        expected_positive_labels[split]
    )

    assert (
        stats["top50_eligible"]
        - stats["eligible_empty_filtered"]
        == final_n
    )

    total_retained = stats[
        "final_retained_segments"
    ]

    assert (
        stats["icd_only_segments"]
        + stats["manual_only_segments"]
        + stats["both_segments"]
        == total_retained
    )

    subjects = np.asarray(
        retained_subjects, dtype=np.int64
    )

    admissions = np.asarray(
        retained_admissions, dtype=np.int64
    )

    labels = np.stack(
        retained_labels
    ).astype(np.int8)

    assert labels.shape == (
        final_n, TOP_K
    )

    if split == "test":

        assert digest(subjects) == alignment[
            "test_subject_hash"
        ]

        assert digest(admissions) == alignment[
            "test_admission_hash"
        ]

        assert digest(labels) == alignment[
            "test_label_matrix_hash"
        ]

        print(
            "Exact test-cohort identity: PASS",
            flush=True
        )

    # ========================================================
    # INDIVIDUAL KEYWORD CONTRIBUTIONS
    # ========================================================

    # Count individual manual keyword occurrences
    # at sentence-segment level in retained documents.

    final_ids = set(retained_admissions)

    for row in df.itertuples(index=False):

        if int(row.hadm_id) not in final_ids:

            continue

        for sentence in SENT_RE.split(
            str(row.text)
        ):

            words = set(
                WORD_RE.findall(
                    sentence.lower()
                )
            )

            term_hits.update(
                words & MANUAL
            )

    for term in sorted(MANUAL):

        term_rows.append({
            "split": split,
            "term": term,
            "active_under_regex":
                term in active_manual,
            "also_icd_derived":
                term in icd_vocab,
            "segments_matching":
                int(term_hits[term]),
            "segments_exclusively_matching":
                int(term_exclusive[term]),
            "documents_matching":
                int(term_note_hits[term]),
            "documents_lost_if_removed":
                int(term_removal_losses[term]),
            "pct_retained_segments_matching":
                pct(
                    term_hits[term],
                    total_retained
                )
        })

    # ========================================================
    # PER-CODE ASSOCIATION
    # ========================================================

    for i, c in enumerate(top_codes):

        pos_rate = pct(
            positive_hits[i],
            positive_notes[i]
        )

        neg_rate = pct(
            negative_hits[i],
            negative_notes[i]
        )

        association_rows.append({
            "split": split,
            "code": c,
            "rank": i + 1,
            "description_terms": "|".join(
                sorted(code_terms[c])
            ),
            "n_description_terms":
                len(code_terms[c]),
            "positive_documents":
                int(positive_notes[i]),
            "negative_documents":
                int(negative_notes[i]),
            "positive_documents_with_title_match":
                int(positive_hits[i]),
            "negative_documents_with_title_match":
                int(negative_hits[i]),
            "positive_match_pct": pos_rate,
            "negative_match_pct": neg_rate,
            "match_rate_difference_pp":
                pos_rate - neg_rate,
            "eligible_positive_documents":
                int(eligible_positive[i]),
            "excluded_positive_documents":
                int(excluded_positive[i]),
            "exclusion_rate_pct":
                pct(
                    excluded_positive[i],
                    eligible_positive[i]
                )
        })

    # ========================================================
    # SPLIT SUMMARY
    # ========================================================

    summary = {
        "split": split,
        **{
            k: int(v)
            for k, v in stats.items()
        },
        "final_patients": int(
            len(np.unique(subjects))
        ),
        "eligible_exclusion_pct": pct(
            stats["eligible_empty_filtered"],
            stats["top50_eligible"]
        ),
        "sentence_segment_retention_pct": pct(
            total_retained,
            stats["final_raw_segments"]
        ),
        "icd_only_pct": pct(
            stats["icd_only_segments"],
            total_retained
        ),
        "manual_only_pct": pct(
            stats["manual_only_segments"],
            total_retained
        ),
        "both_pct": pct(
            stats["both_segments"],
            total_retained
        ),
        "negation_only_pct": pct(
            stats["negation_only_segments"],
            total_retained
        ),
        "pct_segments_retained_using_icd_only":
            pct(
                stats[
                    "segments_icd_vocabulary_only"
                ],
                total_retained
            )
    }

    split_rows.append(summary)

    print(
        json.dumps(summary, indent=2),
        flush=True
    )

# ============================================================
# EXPORT RESULTS
# ============================================================

print("[4/6] Saving vocabulary audit...", flush=True)

pd.DataFrame(split_rows).fillna(0).to_csv(
    OUT / "vocabulary_audit_by_split.csv",
    index=False
)

pd.DataFrame(term_rows).to_csv(
    OUT / "vocabulary_manual_term_contributions.csv",
    index=False
)

pd.DataFrame(association_rows).to_csv(
    OUT / "vocabulary_percode_association.csv",
    index=False
)

with open(
    OUT / "filter_vocabulary.json", "w"
) as f:

    json.dump(
        vocabulary_report,
        f,
        indent=2
    )

# ============================================================
# FIGURES
# ============================================================

print("[5/6] Creating figures...", flush=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

summary_df = pd.DataFrame(split_rows)

fig, ax = plt.subplots(figsize=(7, 4))

bottom = np.zeros(
    len(summary_df)
)

groups = [
    ("icd_only_pct", "ICD-derived only", "white", "//"),
    ("manual_only_pct", "Manual only", "lightgray", ".."),
    ("both_pct", "Both", "gray", "xx")
]

for col, label, color, hatch in groups:

    values = summary_df[col].to_numpy()

    ax.bar(
        summary_df["split"],
        values,
        bottom=bottom,
        label=label,
        color=color,
        edgecolor="black",
        hatch=hatch
    )

    bottom += values

ax.set_ylabel(
    "Percentage of retained sentence segments"
)

ax.set_ylim(0, 100)

ax.legend(
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=3
)

fig.tight_layout()

for ext in ["png", "pdf"]:

    fig.savefig(
        OUT / f"vocabulary_contributions.{ext}",
        dpi=300,
        bbox_inches="tight"
    )

plt.close(fig)

# ============================================================
# FINAL REPORT
# ============================================================

print("[6/6] Final report...", flush=True)

report = {
    "status": "completed",
    "training_only_top50_verified": True,
    "test_cohort_identity_verified": True,
    "vocabulary_counts":
        vocabulary_report["counts"],
    "inactive_manual_terms":
        sorted(inactive_manual),
    "split_results": split_rows,
    "sentence_definition":
        "Nonempty segments from original punctuation regex",
    "association_definition":
        "At least one term from a code description matches the document",
    "runtime_minutes":
        (time.time() - START) / 60
}

with open(
    OUT / "vocabulary_audit_summary.json", "w"
) as f:

    json.dump(report, f, indent=2)

print("\n===== FINAL VOCABULARY AUDIT =====")

for row in split_rows:

    print("\nSplit:", row["split"])

    for key in [
        "prefilter_documents",
        "top50_eligible",
        "eligible_empty_filtered",
        "final_documents",
        "eligible_exclusion_pct",
        "icd_only_pct",
        "manual_only_pct",
        "both_pct",
        "negation_only_pct",
        "notes_empty_without_negation",
        "notes_empty_without_manual_additions"
    ]:

        print(
            key,
            ":",
            row.get(key, 0)
        )

print(
    "\nRuntime:",
    round(report["runtime_minutes"], 2),
    "minutes"
)

print("Saved:", OUT)

print(
    "ALL VOCABULARY AUDITS COMPLETED.",
    flush=True
)
