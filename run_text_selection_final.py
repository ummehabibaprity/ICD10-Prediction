import os
os.environ["USE_TF"] = "0"; os.environ["USE_TORCH"] = "1"

import time, random, gc
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from transformers import AutoTokenizer
from sklearn.metrics import f1_score
import revised_pipeline as rp

class SimpleDataset(Dataset):
    def __init__(self, df, tok, label_to_index, top_k, tokenize_fn, text_col):
        self.df = df.reset_index(drop=True); self.tok = tok
        self.tokenize_fn = tokenize_fn; self.text_col = text_col
        self.Y = np.zeros((len(df), top_k), dtype=np.float32)
        for i, codes in enumerate(df["codes"]):
            for c in codes:
                if c in label_to_index: self.Y[i, label_to_index[c]] = 1.0
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        ids, am = self.tokenize_fn(str(self.df.iloc[i][self.text_col]), self.tok)
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(am),
                "labels": torch.tensor(self.Y[i], dtype=torch.float)}

def standard_tokenize(text, tok):
    e = tok(text, max_length=512, truncation=True, padding="max_length")
    return e["input_ids"], e["attention_mask"]

def headtail_tokenize(text, tok):
    return rp.tokenize_head_tail(text, tok, rp.HEAD_TOKENS, rp.TAIL_TOKENS, rp.MAX_LENGTH)

def train_and_save(tag, tokenize_fn, text_col, seed=42):
    print(f"\n{'='*62}\n[{tag}] text_col={text_col} seed={seed}\n{'='*62}", flush=True)
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    if tok.pad_token is None: tok.pad_token = tok.eos_token or tok.sep_token

    train_ds = SimpleDataset(rp.train_df, tok, rp.label_to_index, rp.TOP_K, tokenize_fn, text_col)
    dev_ds   = SimpleDataset(rp.dev_df,   tok, rp.label_to_index, rp.TOP_K, tokenize_fn, text_col)
    test_ds  = SimpleDataset(rp.test_df,  tok, rp.label_to_index, rp.TOP_K, tokenize_fn, text_col)

    tr_ld = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    dv_ld = DataLoader(dev_ds,   batch_size=32, num_workers=0)
    te_ld = DataLoader(test_ds,  batch_size=32, num_workers=0)

    model = rp.ICDClassifier("distilbert-base-uncased").to(rp.device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    scaler = GradScaler()
    start = time.time()

    def infer(ld):
        model.eval(); p, y = [], []
        with torch.no_grad():
            for b in ld:
                with autocast(enabled=(rp.device == "cuda")):
                    logits = model(b["input_ids"].to(rp.device), b["attention_mask"].to(rp.device))
                p.append(torch.sigmoid(logits).float().cpu().numpy())
                y.append(b["labels"].numpy())
        return np.concatenate(p), np.concatenate(y)

    best_dev_f1 = -1.0; best_state = None; best_epoch = -1
    history = []
    for epoch in range(1, 6):
        model.train(); tot = 0.0
        for b in tr_ld:
            opt.zero_grad()
            with autocast(enabled=(rp.device == "cuda")):
                loss = F.binary_cross_entropy_with_logits(
                    model(b["input_ids"].to(rp.device), b["attention_mask"].to(rp.device)),
                    b["labels"].to(rp.device))
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item()
        dv_p, dv_y = infer(dv_ld)
        dv_f1 = f1_score(dv_y, (dv_p >= 0.5).astype(int), average="micro", zero_division=0)
        history.append({"epoch": epoch, "train_loss": tot / len(tr_ld), "dev_micro_f1_at_0.5": float(dv_f1)})
        print(f"  E{epoch}/5 | loss={tot/len(tr_ld):.4f} | dev_micro@0.5={dv_f1:.4f}", flush=True)
        if dv_f1 > best_dev_f1:
            best_dev_f1 = dv_f1; best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    print(f"  Best epoch: {best_epoch} (dev micro@0.5 = {best_dev_f1:.4f})", flush=True)
    model.load_state_dict(best_state)

    dv_p, dv_y = infer(dv_ld)
    thresholds = rp.tune_thresholds(dv_p, dv_y)
    te_p, te_y = infer(te_ld)

    np.savez(os.path.join(rp.OUT_DIR, f"preds_{tag}.npz"),
             probs=te_p, y_true=te_y,
             subject_id=rp.test_df["subject_id"].values,
             hadm_id=rp.test_df["hadm_id"].values)
    torch.save({"model_name": "distilbert-base-uncased",
                "state_dict": best_state,
                "thresholds": thresholds.tolist(),
                "tag": tag, "text_col": text_col,
                "best_epoch": best_epoch,
                "best_dev_f1": float(best_dev_f1),
                "history": history},
               os.path.join(rp.OUT_DIR, f"prep_{tag}.pt"))
    print(f"  Saved {tag} in {(time.time() - start) / 60:.1f} min", flush=True)
    del model, opt, scaler; gc.collect(); torch.cuda.empty_cache()

if __name__ == "__main__":
    train_and_save("A_raw",  standard_tokenize, text_col="text_raw")
    train_and_save("B_raw",  headtail_tokenize, text_col="text_raw")
    train_and_save("C_filt", headtail_tokenize, text_col="text_filtered")
