import os, json, torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from sklearn.metrics import f1_score, precision_recall_fscore_support
import revised_pipeline as rp

OUT_DIR = rp.OUT_DIR
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
if tok.pad_token is None: tok.pad_token = tok.eos_token or tok.sep_token

def std_fn(text, t):
    e = t(text, max_length=512, truncation=True, padding="max_length")
    return e["input_ids"], e["attention_mask"]
def ht_fn(text, t):
    return rp.tokenize_head_tail(text, t, rp.HEAD_TOKENS, rp.TAIL_TOKENS, rp.MAX_LENGTH)

class WrapDS(Dataset):
    def __init__(self, df, tok, tokfn, col):
        self.df = df; self.tok = tok; self.tokfn = tokfn; self.col = col
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        ids, am = self.tokfn(str(self.df.iloc[i][self.col]), self.tok)
        y = np.zeros(rp.TOP_K, dtype=np.float32)
        for c in self.df.iloc[i]["codes"]:
            if c in rp.label_to_index: y[rp.label_to_index[c]] = 1.0
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(am),
                "labels": torch.tensor(y)}

test_keys = list(zip(rp.test_df["subject_id"].astype(int), rp.test_df["hadm_id"].astype(int)))
def load_and_align(tag):
    d = np.load(os.path.join(OUT_DIR, f"preds_{tag}.npz"))
    saved = list(zip(d["subject_id"].astype(int), d["hadm_id"].astype(int)))
    assert saved == test_keys, f"{tag}: note order does not match rp.test_df"
    return d["probs"], d["y_true"]

p_A, y_A = load_and_align("A_raw")
p_B, y_B = load_and_align("B_raw")
p_C, y_C = load_and_align("C_filt")
assert np.array_equal(y_A, y_B) and np.array_equal(y_A, y_C), "label mismatch"

def tune_for(tag, tokfn, col):
    ckpt = torch.load(os.path.join(OUT_DIR, f"prep_{tag}.pt"), map_location="cpu")
    m = rp.ICDClassifier(ckpt["model_name"]).to(rp.device)
    m.load_state_dict(ckpt["state_dict"]); m.eval()
    ld = DataLoader(WrapDS(rp.dev_df, tok, tokfn, col), batch_size=32)
    p, y = [], []
    with torch.no_grad():
        for b in ld:
            p.append(torch.sigmoid(m(b["input_ids"].to(rp.device), b["attention_mask"].to(rp.device))).float().cpu().numpy())
            y.append(b["labels"].numpy())
    return rp.tune_thresholds(np.concatenate(p), np.concatenate(y))

thr_A = tune_for("A_raw",  std_fn, "text_raw")
thr_B = tune_for("B_raw",  ht_fn,  "text_raw")
thr_C = tune_for("C_filt", ht_fn,  "text_filtered")

def metrics(y, p, t):
    P = (p >= t[None,:]).astype(int)
    micro = f1_score(y, P, average="micro", zero_division=0)
    macro = f1_score(y, P, average="macro", zero_division=0)
    pr, rc, _, _ = precision_recall_fscore_support(y, P, average="micro", zero_division=0)
    return {"micro_f1": float(micro), "macro_f1": float(macro),
            "micro_precision": float(pr), "micro_recall": float(rc)}

mA = metrics(y_A, p_A, thr_A); mB = metrics(y_A, p_B, thr_B); mC = metrics(y_A, p_C, thr_C)
print("\n--- Harmonized Table 6 ---")
for name, m in [("A (raw + standard)", mA), ("B (raw + head/tail)", mB), ("C (filtered + head/tail)", mC)]:
    print(f"{name}: micro={m['micro_f1']:.4f} macro={m['macro_f1']:.4f} P={m['micro_precision']:.4f} R={m['micro_recall']:.4f}")

sid = rp.test_df["subject_id"].values
uniq = np.unique(sid)

def paired(P1, P2, t1, t2, n1, n2, n_iter=1000):
    P1_bin = (P1 >= t1[None,:]).astype(int)
    P2_bin = (P2 >= t2[None,:]).astype(int)
    f1_1 = f1_score(y_A, P1_bin, average="micro", zero_division=0)
    f1_2 = f1_score(y_A, P2_bin, average="micro", zero_division=0)
    observed = f1_1 - f1_2

    rng = np.random.RandomState(42); diffs = []
    for _ in range(n_iter):
        bp = rng.choice(uniq, size=len(uniq), replace=True)
        idx = []
        for pid in bp: idx.extend(np.where(sid == pid)[0])
        idx = np.array(idx)
        fa = f1_score(y_A[idx], (P1[idx] >= t1[None,:]).astype(int), average="micro", zero_division=0)
        fb = f1_score(y_A[idx], (P2[idx] >= t2[None,:]).astype(int), average="micro", zero_division=0)
        diffs.append(fa - fb)
    d = np.array(diffs)
    out = {"observed_diff": float(observed),
           "bootstrap_mean": float(np.mean(d)),
           "ci_lower": float(np.percentile(d, 2.5)),
           "ci_upper": float(np.percentile(d, 97.5)),
           "f1_first_full": float(f1_1),
           "f1_second_full": float(f1_2)}
    print(f"{n1} - {n2}: observed={observed:+.4f}  bootstrap_mean={np.mean(d):+.4f}  95% CI [{out['ci_lower']:+.4f}, {out['ci_upper']:+.4f}]")
    return out

print("\n--- Harmonized Table 8 (paired patient-level bootstrap) ---")
res = {"A_vs_B": paired(p_A, p_B, thr_A, thr_B, "A", "B"),
       "B_vs_C": paired(p_B, p_C, thr_B, thr_C, "B", "C"),
       "A_vs_C": paired(p_A, p_C, thr_A, thr_C, "A", "C")}

json.dump({"metrics": {"A": mA, "B": mB, "C": mC},
           "bootstrap": res,
           "thresholds": {"A": thr_A.tolist(), "B": thr_B.tolist(), "C": thr_C.tolist()}},
          open(os.path.join(OUT_DIR, "harmonized_v2.json"), "w"), indent=2)
print("\nSaved outputs_revised/harmonized_v2.json")
