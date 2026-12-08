import os, torch, json, random, gc
import numpy as np
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import f1_score, precision_recall_fscore_support
import revised_pipeline as rp

EPOCHS = 5
BATCH_SIZE = 32
LR = 2e-5

OUT = rp.OUT_DIR
RESULT_PATH = os.path.join(OUT, "multiseed_textselection.json")
CKPT_DIR = os.path.join(OUT, "multiseed_checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)

# Dataset and tokenization
# Defined here to avoid accidentally rerunning the original script.

class SimpleDataset(Dataset):
    def __init__(self, df, tok, label_to_index, top_k, tokenize_fn, text_col):
        self.df = df.reset_index(drop=True)
        self.tok = tok
        self.tokenize_fn = tokenize_fn
        self.text_col = text_col
        self.Y = np.zeros((len(df), top_k), dtype=np.float32)

        for i, codes in enumerate(df["codes"]):
            for c in codes:
                if c in label_to_index:
                    self.Y[i, label_to_index[c]] = 1.0

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        ids, am = self.tokenize_fn(
            str(self.df.iloc[i][self.text_col]), self.tok
        )
        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.tensor(am),
            "labels": torch.tensor(self.Y[i], dtype=torch.float)
        }

def standard_tokenize(text, tok):
    e = tok(text, max_length=512, truncation=True,
            padding="max_length")
    return e["input_ids"], e["attention_mask"]

def headtail_tokenize(text, tok):
    return rp.tokenize_head_tail(
        text, tok, rp.HEAD_TOKENS,
        rp.TAIL_TOKENS, rp.MAX_LENGTH
    )

# Safe file saving

def save_json(data, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)

def save_torch(data, path):
    tmp = path + ".tmp"
    torch.save(data, tmp)
    os.replace(tmp, path)

# Metrics

def compute_metrics(te_p, te_y, thr):
    thr = np.asarray(thr)
    P = (te_p >= thr[None, :]).astype(int)

    micro = f1_score(te_y, P, average="micro",
                     zero_division=0)
    macro = f1_score(te_y, P, average="macro",
                     zero_division=0)

    pr, rc, _, _ = precision_recall_fscore_support(
        te_y, P, average="micro", zero_division=0
    )

    return {
        "micro_f1": float(micro),
        "macro_f1": float(macro),
        "micro_precision": float(pr),
        "micro_recall": float(rc)
    }

# Reuse seed 42

def load_seed42(tag):
    prep = torch.load(
        os.path.join(OUT, f"prep_{tag}.pt"),
        map_location="cpu",
        weights_only=False
    )

    thr = np.asarray(prep["thresholds"])

    with np.load(os.path.join(OUT, f"preds_{tag}.npz")) as preds:

        saved_keys = list(zip(
            preds["subject_id"].astype(int),
            preds["hadm_id"].astype(int)
        ))

        test_keys = list(zip(
            rp.test_df["subject_id"].astype(int),
            rp.test_df["hadm_id"].astype(int)
        ))

        assert saved_keys == test_keys, f"{tag}: test order mismatch"

        metrics = compute_metrics(
            preds["probs"], preds["y_true"], thr
        )

    metrics.update({
        "tag": tag,
        "seed": 42,
        "best_epoch": int(prep["best_epoch"]),
        "source": "reused_from_step2"
    })

    del prep
    gc.collect()
    return metrics

# Inference

def infer(m, ld):
    m.eval()
    p, y = [], []

    with torch.no_grad():
        for b in ld:
            logits = m(
                b["input_ids"].to(rp.device),
                b["attention_mask"].to(rp.device)
            )

            p.append(
                torch.sigmoid(logits).float().cpu().numpy()
            )
            y.append(b["labels"].numpy())

    return np.concatenate(p), np.concatenate(y)

# Training with epoch-level checkpointing

def one_run(tag, tokfn, col, seed):

    print(f"\n[{tag}] seed={seed}", flush=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    resume_path = os.path.join(
        CKPT_DIR, f"{tag}_seed{seed}_resume.pt"
    )

    best_path = os.path.join(
        CKPT_DIR, f"{tag}_seed{seed}_best.pt"
    )

    tok = AutoTokenizer.from_pretrained(
        "distilbert-base-uncased"
    )

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.sep_token

    tr_ld = DataLoader(
        SimpleDataset(
            rp.train_df, tok, rp.label_to_index,
            rp.TOP_K, tokfn, col
        ),
        batch_size=BATCH_SIZE, shuffle=True
    )

    dv_ld = DataLoader(
        SimpleDataset(
            rp.dev_df, tok, rp.label_to_index,
            rp.TOP_K, tokfn, col
        ),
        batch_size=BATCH_SIZE
    )

    te_ld = DataLoader(
        SimpleDataset(
            rp.test_df, tok, rp.label_to_index,
            rp.TOP_K, tokfn, col
        ),
        batch_size=BATCH_SIZE
    )

    m = rp.ICDClassifier(
        "distilbert-base-uncased"
    ).to(rp.device)

    opt = torch.optim.AdamW(m.parameters(), lr=LR)

    best_dev = -1.0
    best_state = None
    best_epoch = -1
    history = []
    start_epoch = 1

    # Resume from last saved epoch

    if os.path.exists(resume_path):

        ckpt = torch.load(
            resume_path,
            map_location="cpu",
            weights_only=False
        )

        assert ckpt["tag"] == tag
        assert ckpt["seed"] == seed
        assert ckpt["epochs"] == EPOCHS

        m.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["optimizer_state"])

        best_dev = ckpt["best_dev"]
        best_state = ckpt["best_state"]
        best_epoch = ckpt["best_epoch"]
        history = ckpt["history"]

        start_epoch = ckpt["completed_epoch"] + 1

        random.setstate(ckpt["python_rng"])
        np.random.set_state(ckpt["numpy_rng"])
        torch.set_rng_state(ckpt["torch_rng"])

        if torch.cuda.is_available():
            torch.cuda.set_rng_state(
                ckpt["cuda_rng"], device=rp.device
            )

        print(
            f"Resuming {tag}, seed={seed}, "
            f"from epoch {start_epoch}",
            flush=True
        )

        del ckpt
        gc.collect()

    # Five fixed epochs

    for ep in range(start_epoch, EPOCHS + 1):

        m.train()
        total_loss = 0.0

        for b in tr_ld:

            opt.zero_grad()

            loss = F.binary_cross_entropy_with_logits(
                m(
                    b["input_ids"].to(rp.device),
                    b["attention_mask"].to(rp.device)
                ),
                b["labels"].to(rp.device)
            )

            loss.backward()
            opt.step()
            total_loss += loss.item()

        dv_p, dv_y = infer(m, dv_ld)

        dv_f1 = f1_score(
            dv_y,
            (dv_p >= 0.5).astype(int),
            average="micro",
            zero_division=0
        )

        avg_loss = total_loss / len(tr_ld)

        history.append({
            "epoch": ep,
            "train_loss": float(avg_loss),
            "dev_micro_f1_at_0.5": float(dv_f1)
        })

        print(
            f"  E{ep}/{EPOCHS} | "
            f"loss={avg_loss:.4f} | "
            f"dev_micro@0.5={dv_f1:.4f}",
            flush=True
        )

        if dv_f1 > best_dev:
            best_dev = float(dv_f1)
            best_epoch = ep

            best_state = {
                k: v.detach().cpu().clone()
                for k, v in m.state_dict().items()
            }

        # Save model, optimizer and RNG after every epoch

        save_torch({
            "tag": tag,
            "seed": seed,
            "epochs": EPOCHS,
            "completed_epoch": ep,
            "model_state": m.state_dict(),
            "optimizer_state": opt.state_dict(),
            "best_dev": best_dev,
            "best_state": best_state,
            "best_epoch": best_epoch,
            "history": history,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(
                device=rp.device
            ) if torch.cuda.is_available() else None
        }, resume_path)

        print(
            f"  Epoch {ep} checkpoint saved.",
            flush=True
        )

    # Restore best model

    m.load_state_dict(best_state)

    # Threshold tuning on development set only

    dv_p, dv_y = infer(m, dv_ld)
    thr = np.asarray(rp.tune_thresholds(dv_p, dv_y))

    # Held-out test evaluation

    te_p, te_y = infer(m, te_ld)
    metrics = compute_metrics(te_p, te_y, thr)

    metrics.update({
        "tag": tag,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_dev_micro_at_0.5": best_dev,
        "history": history,
        "source": "trained"
    })

    # Save final best model

    save_torch({
        "tag": tag,
        "seed": seed,
        "best_epoch": best_epoch,
        "model_state": best_state,
        "thresholds": thr.tolist(),
        "metrics": metrics
    }, best_path)

    # Save test predictions

    pred_path = os.path.join(
        CKPT_DIR, f"preds_{tag}_seed{seed}.npz"
    )

    np.savez_compressed(
        pred_path + ".tmp.npz",
        probs=te_p,
        y_true=te_y,
        thresholds=thr,
        subject_id=rp.test_df["subject_id"].astype(int).to_numpy(),
        hadm_id=rp.test_df["hadm_id"].astype(int).to_numpy()
    )

    os.replace(pred_path + ".tmp.npz", pred_path)

    print(
        f"  best_epoch={best_epoch} | "
        f"micro={metrics['micro_f1']:.4f} | "
        f"macro={metrics['macro_f1']:.4f} | "
        f"P={metrics['micro_precision']:.4f} | "
        f"R={metrics['micro_recall']:.4f}",
        flush=True
    )

    print(f"  Saved: {best_path}", flush=True)

    del m, opt, best_state
    gc.collect()
    torch.cuda.empty_cache()

    return metrics

# Main experiment

if __name__ == "__main__":

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available.")

    seeds = [43, 44]

    configs = [
        ("A_raw", standard_tokenize, "text_raw"),
        ("B_raw", headtail_tokenize, "text_raw"),
        ("C_filt", headtail_tokenize, "text_filtered")
    ]

    # Load previous results if restarting

    if os.path.exists(RESULT_PATH):
        with open(RESULT_PATH) as f:
            all_results = json.load(f)

        print("Existing results found. Resuming...",
              flush=True)
    else:
        all_results = {tag: [] for tag, _, _ in configs}

    for tag, tokfn, col in configs:

        all_results.setdefault(tag, [])

        completed = {
            r["seed"] for r in all_results[tag]
        }

        if 42 not in completed:

            seed42 = load_seed42(tag)
            all_results[tag].append(seed42)
            save_json(all_results, RESULT_PATH)

            print(
                f"\n[{tag}] seed=42 reused: "
                f"micro={seed42['micro_f1']:.4f}",
                flush=True
            )

        for s in seeds:

            if s in completed:
                print(
                    f"Skipping {tag}, seed={s}: completed",
                    flush=True
                )
                continue

            result = one_run(tag, tokfn, col, s)

            all_results[tag].append(result)
            all_results[tag].sort(key=lambda r: r["seed"])

            # Save immediately after each seed

            save_json(all_results, RESULT_PATH)

            print(
                f"COMPLETED: {tag}, seed={s}. Results saved.",
                flush=True
            )

            # Remove resume checkpoint only after saving results

            resume_path = os.path.join(
                CKPT_DIR, f"{tag}_seed{s}_resume.pt"
            )

            if os.path.exists(resume_path):
                os.remove(resume_path)

    # Final summary

    print(
        "\n===== MULTI-SEED SUMMARY "
        "(n=3, mean +/- sample std) =====",
        flush=True
    )

    summary = {}

    for tag, _, _ in configs:

        results = sorted(
            all_results[tag], key=lambda r: r["seed"]
        )

        assert [r["seed"] for r in results] == [42, 43, 44]

        micros = np.array([r["micro_f1"] for r in results])
        macros = np.array([r["macro_f1"] for r in results])
        precs = np.array([r["micro_precision"] for r in results])
        recs = np.array([r["micro_recall"] for r in results])
        epochs = [r["best_epoch"] for r in results]

        summary[tag] = {
            "n_seeds": 3,
            "micro_f1_mean": float(micros.mean()),
            "micro_f1_std": float(micros.std(ddof=1)),
            "macro_f1_mean": float(macros.mean()),
            "macro_f1_std": float(macros.std(ddof=1)),
            "precision_mean": float(precs.mean()),
            "precision_std": float(precs.std(ddof=1)),
            "recall_mean": float(recs.mean()),
            "recall_std": float(recs.std(ddof=1)),
            "best_epochs": epochs
        }

        print(
            f"{tag:8s} "
            f"micro={micros.mean():.4f} +/- {micros.std(ddof=1):.4f} "
            f"macro={macros.mean():.4f} +/- {macros.std(ddof=1):.4f} "
            f"P={precs.mean():.4f} +/- {precs.std(ddof=1):.4f} "
            f"R={recs.mean():.4f} +/- {recs.std(ddof=1):.4f}",
            flush=True
        )

        print(
            f"  runs={micros.tolist()} best_epochs={epochs}",
            flush=True
        )

    save_json(all_results, RESULT_PATH)

    save_json(
        summary,
        os.path.join(OUT, "multiseed_textselection_summary.json")
    )

    print("\nSaved outputs_revised/multiseed_textselection.json")
    print("Saved outputs_revised/multiseed_textselection_summary.json")
    print("ALL MULTI-SEED EXPERIMENTS COMPLETED.", flush=True)
