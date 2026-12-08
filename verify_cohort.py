import json, os
from collections import Counter
import torch
import revised_pipeline as rp
from transformers import AutoTokenizer

print("=" * 65)
print("COHORT VERIFICATION")
print("=" * 65)

print(f"Train: {len(rp.train_df):,}  Dev: {len(rp.dev_df):,}  Test: {len(rp.test_df):,}")
print("Expected: 80,818 / 17,158 / 17,126")
print()

for col in ["text_raw", "text_filtered"]:
    for name, df in [("train", rp.train_df), ("dev", rp.dev_df), ("test", rp.test_df)]:
        assert col in df.columns, f"{col} missing from {name}_df"

for name, df in [("train", rp.train_df), ("dev", rp.dev_df), ("test", rp.test_df)]:
    n = int((df["text_filtered"].str.len() == 0).sum())
    print(f"Empty-filtered ({name}): {n} / {len(df)}")
print()

tr_p, dv_p, te_p = set(rp.train_df.subject_id), set(rp.dev_df.subject_id), set(rp.test_df.subject_id)
assert not (tr_p & dv_p), "train/dev patient overlap"
assert not (tr_p & te_p), "train/test patient overlap"
assert not (dv_p & te_p), "dev/test patient overlap"
tr_h, dv_h, te_h = set(rp.train_df.hadm_id), set(rp.dev_df.hadm_id), set(rp.test_df.hadm_id)
assert not (tr_h & dv_h) and not (tr_h & te_h) and not (dv_h & te_h), "admission overlap"
print("Split disjointness (patients + admissions): PASS")
print(f"Patients: {len(tr_p):,} / {len(dv_p):,} / {len(te_p):,}")
print(f"Admissions: {len(tr_h):,} / {len(dv_h):,} / {len(te_h):,}")
print()

# Non-circular Top-50 recomputation from pre-filter training population
if hasattr(rp, "train_only"):
    pre_counter = Counter(c for codes in rp.train_only["codes"] for c in codes)
    recomputed = [c for c, _ in pre_counter.most_common(50)]
    if recomputed != list(rp.top_codes):
        print("Top-50 MISMATCH (pre-filter vs rp.top_codes)")
        print(f"  recomputed[:5] = {recomputed[:5]}")
        print(f"  rp.top_codes[:5] = {list(rp.top_codes)[:5]}")
        raise AssertionError("Top-50 verification failed")
    print("Top-50 verified against PRE-FILTER training population: PASS")
    print(f"  Min freq: {pre_counter[recomputed[-1]]}  Max freq: {pre_counter[recomputed[0]]}")
else:
    print("rp.train_only not accessible; skipping non-circular Top-50 check")
print()

# Label encoder check
assert len(rp.label_to_index) == 50, f"label_to_index has {len(rp.label_to_index)} entries"
for i, c in enumerate(rp.top_codes):
    assert rp.label_to_index[c] == i, f"label_to_index ordering broken at rank {i}"

tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
if tok.pad_token is None: tok.pad_token = tok.eos_token or tok.sep_token
sample_df = rp.dev_df.iloc[:10].reset_index(drop=True)
ds = rp.ICDDataset(sample_df, tok)
sample_labels = torch.stack([ds[i]["labels"] for i in range(len(sample_df))])
assert sample_labels.shape == (10, 50), f"ICDDataset returns {sample_labels.shape}"
print("Label encoder produces 50 columns in top_codes order: PASS")
print()

if len(rp.test_df) != 17126:
    print(f"WARNING: test count = {len(rp.test_df)}, manuscript claims 17,126.")
    print("Update Section 3.2.1 and rerun all baselines before submission.")
else:
    print("Test count = 17,126 (matches manuscript).")
print()

manifest = {
    "n_train": len(rp.train_df), "n_dev": len(rp.dev_df), "n_test": len(rp.test_df),
    "n_train_patients": len(tr_p), "n_dev_patients": len(dv_p), "n_test_patients": len(te_p),
    "n_train_admissions": len(tr_h), "n_dev_admissions": len(dv_h), "n_test_admissions": len(te_h),
    "empty_filtered_train": int((rp.train_df["text_filtered"].str.len()==0).sum()),
    "empty_filtered_dev":   int((rp.dev_df["text_filtered"].str.len()==0).sum()),
    "empty_filtered_test":  int((rp.test_df["text_filtered"].str.len()==0).sum()),
    "top50_codes": list(rp.top_codes),
    "top50_train_freqs": [int(pre_counter[c]) for c in rp.top_codes] if hasattr(rp, "train_only") else None,
}
json.dump(manifest, open(os.path.join(rp.OUT_DIR, "cohort_manifest.json"), "w"), indent=2)
print("Saved outputs_revised/cohort_manifest.json")
print("=" * 65)
