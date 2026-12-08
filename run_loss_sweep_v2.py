import os, torch, json
import torch.nn as nn, torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import f1_score, precision_recall_fscore_support
import revised_pipeline as rp

class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma):
        super().__init__(); self.alpha = alpha; self.gamma = gamma
    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        a_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (a_t * (1 - p_t).pow(self.gamma) * bce).mean()

tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
if tok.pad_token is None: tok.pad_token = tok.eos_token or tok.sep_token
tr_ld = DataLoader(rp.ICDDataset(rp.train_df, tok), batch_size=32, shuffle=True)
dv_ld = DataLoader(rp.ICDDataset(rp.dev_df, tok), batch_size=32)

freqs = rp.train_df["codes"].apply(lambda x: [c for c in x if c in rp.label_to_index]).explode().value_counts()
pw = torch.tensor([len(rp.train_df) / (freqs.get(c, 1) + 1) for c in rp.top_codes]).float().to(rp.device)

def infer(m, ld):
    m.eval(); p, y = [], []
    with torch.no_grad():
        for b in ld:
            p.append(torch.sigmoid(m(b["input_ids"].to(rp.device), b["attention_mask"].to(rp.device))).float().cpu().numpy())
            y.append(b["labels"].numpy())
    return np.concatenate(p), np.concatenate(y)

def train_cfg(name, crit=None, use_pw=False):
    print(f"\n--- {name} ---", flush=True)
    torch.manual_seed(42); np.random.seed(42)
    m = rp.ICDClassifier("distilbert-base-uncased").to(rp.device)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-5)
    best_dev = -1.0; best_state = None; best_epoch = -1
    for ep in range(1, 6):
        m.train()
        for b in tr_ld:
            opt.zero_grad()
            y = b["labels"].to(rp.device)
            logits = m(b["input_ids"].to(rp.device), b["attention_mask"].to(rp.device))
            if use_pw:
                loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw)
            elif crit is not None:
                loss = crit(logits, y)
            else:
                loss = F.binary_cross_entropy_with_logits(logits, y)
            loss.backward(); opt.step()
        dv_p, dv_y = infer(m, dv_ld)
        dev_f1 = f1_score(dv_y, (dv_p >= 0.5).astype(int), average="micro", zero_division=0)
        print(f"  E{ep}/5 | dev_micro@0.5={dev_f1:.4f}", flush=True)
        if dev_f1 > best_dev:
            best_dev = dev_f1; best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    dv_p, dv_y = infer(m, dv_ld)
    thr = rp.tune_thresholds(dv_p, dv_y)
    P = (dv_p >= thr[None,:]).astype(int)
    micro = f1_score(dv_y, P, average="micro", zero_division=0)
    macro = f1_score(dv_y, P, average="macro", zero_division=0)
    pr, rc, _, _ = precision_recall_fscore_support(dv_y, P, average="micro", zero_division=0)

    checkpoint_path = os.path.join(rp.OUT_DIR, f"loss_{name}.pt")
    torch.save({"model_name": "distilbert-base-uncased",
                "state_dict": best_state,
                "best_epoch": best_epoch,
                "thresholds": thr.tolist(),
                "configuration": name}, checkpoint_path)
    print(f"  Saved: {checkpoint_path}", flush=True)
    print(f"  DEV micro-F1={micro:.4f} macro={macro:.4f} P={pr:.4f} R={rc:.4f} best_epoch={best_epoch}", flush=True)
    del m; torch.cuda.empty_cache()
    return {"config": name, "best_epoch": best_epoch, "checkpoint": checkpoint_path,
            "dev_micro_f1": float(micro), "dev_macro_f1": float(macro),
            "dev_micro_precision": float(pr), "dev_micro_recall": float(rc)}

configs = [
    ("BCE", None, False),
    ("BCE_pos_weight", None, True),
    ("Focal_a025_g2", FocalLoss(0.25, 2.0), False),
    ("Focal_a050_g2", FocalLoss(0.50, 2.0), False),
    ("Focal_a075_g2", FocalLoss(0.75, 2.0), False),
    ("Focal_a075_g1", FocalLoss(0.75, 1.0), False),
]
results = [train_cfg(n, c, p) for n, c, p in configs]

print("\n=== DEV-ONLY comparison (test set untouched) ===")
for r in results:
    print(f"{r['config']:18s} micro-F1={r['dev_micro_f1']:.4f} macro={r['dev_macro_f1']:.4f} P={r['dev_micro_precision']:.4f} R={r['dev_micro_recall']:.4f}")

json.dump(results, open(os.path.join(rp.OUT_DIR, "loss_sweep_devonly.json"), "w"), indent=2)
print("\nSaved outputs_revised/loss_sweep_devonly.json")
