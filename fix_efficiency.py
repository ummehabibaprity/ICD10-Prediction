import os, torch, time, json, gc
import numpy as np
import transformers
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
import revised_pipeline as rp

# ============================================================
# SETTINGS
# ============================================================

OUT_DIR = rp.OUT_DIR
RESULT_PATH = os.path.join(OUT_DIR, "efficiency_fixed.json")

BATCH_SIZE = 32
WARMUP_BATCHES = 10
REPEATS = 5

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is required for this experiment.")

device = torch.device(rp.device)

if device.type != "cuda":
    raise RuntimeError("revised_pipeline is not using CUDA.")

checkpoints = {
    "DistilBERT":   "baseline_distilbert.pt",
    "BERT":         "baseline_bert.pt",
    "BioBERT":      "baseline_biobert.pt",
    "ClinicalBERT": "baseline_clinicalbert.pt",
}

# ============================================================
# VERIFY CHECKPOINTS
# ============================================================

missing = [
    name for name, ckpt in checkpoints.items()
    if not os.path.isfile(os.path.join(OUT_DIR, ckpt))
]

if missing:
    raise FileNotFoundError(
        f"Missing checkpoints: {missing}"
    )

# ============================================================
# HARDWARE AND SOFTWARE INFORMATION
# ============================================================

metadata = {
    "gpu": torch.cuda.get_device_name(device),
    "gpu_memory_mb": float(
        torch.cuda.get_device_properties(device).total_memory / 1e6
    ),
    "pytorch_version": str(torch.__version__),
    "transformers_version": transformers.__version__,
    "cuda_version": torch.version.cuda,
    "batch_size": BATCH_SIZE,
    "warmup_batches": WARMUP_BATCHES,
    "repeats": REPEATS,
    "test_samples": len(rp.test_df),
    "precision": "FP32",
    "num_workers": 0,
    "checkpoints": {
        name: {
            "filename": ckpt,
            "size": os.path.getsize(os.path.join(OUT_DIR, ckpt)),
            "mtime": os.path.getmtime(os.path.join(OUT_DIR, ckpt))
        }
        for name, ckpt in checkpoints.items()
    }
}

print("\n===== BENCHMARK SETTINGS =====", flush=True)
print(json.dumps(metadata, indent=2), flush=True)

# ============================================================
# SAFE SAVING AND RESUME
# ============================================================

def save_results(results):
    tmp = RESULT_PATH + ".tmp"

    with open(tmp, "w") as f:
        json.dump({
            "metadata": metadata,
            "results": results
        }, f, indent=2)

    os.replace(tmp, RESULT_PATH)
    print("Benchmark progress saved.", flush=True)

results = {}

if os.path.exists(RESULT_PATH):
    with open(RESULT_PATH) as f:
        previous = json.load(f)

    if previous.get("metadata") != metadata:
        raise RuntimeError(
            "Existing efficiency results use different settings. "
            "Back up the old JSON before starting a new benchmark."
        )

    results = previous["results"]
    print("Existing results found. Resuming...", flush=True)

# ============================================================
# BENCHMARK EACH MODEL
# ============================================================

for name, ckpt_name in checkpoints.items():

    if name in results:
        print(f"Skipping {name}: already completed.", flush=True)
        continue

    print(f"\n{'=' * 60}", flush=True)
    print(f"BENCHMARKING: {name}", flush=True)
    print(f"{'=' * 60}", flush=True)

    path = os.path.join(OUT_DIR, ckpt_name)

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    # Model loading time

    load_start = time.perf_counter()

    ckpt = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    tok = AutoTokenizer.from_pretrained(
        ckpt["model_name"]
    )

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.sep_token

    model = rp.ICDClassifier(
        ckpt["model_name"]
    ).to(device).float()

    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    torch.cuda.synchronize(device)
    load_time = time.perf_counter() - load_start

    del ckpt
    gc.collect()

    # Parameter counts

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(f"Parameters: {total_params:,}", flush=True)
    print(f"Model loading time: {load_time:.2f}s", flush=True)

    # Identical test dataset and batch size

    ld = DataLoader(
        rp.ICDDataset(rp.test_df, tok),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # ========================================================
    # GPU WARM-UP
    # ========================================================

    print("Warming up GPU...", flush=True)

    with torch.inference_mode():
        for i, b in enumerate(ld):

            if i >= WARMUP_BATCHES:
                break

            ids = b["input_ids"].to(device)
            mask = b["attention_mask"].to(device)

            _ = model(ids, mask)

    torch.cuda.synchronize(device)

    del ids, mask, _

    # ========================================================
    # REPEATED BENCHMARKS
    # ========================================================

    model_latencies = []
    end_to_end_latencies = []
    throughputs = []
    allocated_peaks = []
    reserved_peaks = []

    for rep in range(REPEATS):

        print(
            f"Benchmark repeat {rep + 1}/{REPEATS}",
            flush=True
        )

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        n = 0
        events = []

        total_start = time.perf_counter()

        with torch.inference_mode():

            for b in ld:

                ids = b["input_ids"].to(device)
                mask = b["attention_mask"].to(device)

                # CUDA events measure model-only GPU time

                start_event = torch.cuda.Event(
                    enable_timing=True
                )

                end_event = torch.cuda.Event(
                    enable_timing=True
                )

                start_event.record()

                logits = model(ids, mask)

                end_event.record()

                events.append(
                    (start_event, end_event)
                )

                n += ids.size(0)

        torch.cuda.synchronize(device)

        total_seconds = (
            time.perf_counter() - total_start
        )

        model_ms = sum(
            start.elapsed_time(end)
            for start, end in events
        )

        assert n == len(rp.test_df), \
            "Unexpected number of test samples"

        model_latency = model_ms / n

        end_to_end_latency = (
            total_seconds * 1000.0 / n
        )

        throughput = n / total_seconds

        peak_allocated = (
            torch.cuda.max_memory_allocated(device) / 1e6
        )

        peak_reserved = (
            torch.cuda.max_memory_reserved(device) / 1e6
        )

        model_latencies.append(model_latency)
        end_to_end_latencies.append(end_to_end_latency)
        throughputs.append(throughput)
        allocated_peaks.append(peak_allocated)
        reserved_peaks.append(peak_reserved)

        print(
            f"  Model-only={model_latency:.4f} ms/sample | "
            f"End-to-end={end_to_end_latency:.4f} ms/sample | "
            f"Throughput={throughput:.2f} samples/s | "
            f"GPU allocated={peak_allocated:.2f} MB",
            flush=True
        )

        del events, ids, mask, logits

    # ========================================================
    # RECORD MODEL RESULTS
    # ========================================================

    results[name] = {
        "checkpoint": ckpt_name,
        "total_parameters": int(total_params),
        "trainable_parameters": int(trainable_params),
        "parameters_million": float(total_params / 1e6),
        "checkpoint_size_mb": float(os.path.getsize(path) / 1e6),
        "load_time_s": float(load_time),

        "model_latency_ms_mean": float(
            np.mean(model_latencies)
        ),
        "model_latency_ms_std": float(
            np.std(model_latencies, ddof=1)
        ),

        "end_to_end_latency_ms_mean": float(
            np.mean(end_to_end_latencies)
        ),
        "end_to_end_latency_ms_std": float(
            np.std(end_to_end_latencies, ddof=1)
        ),

        "throughput_samples_per_s_mean": float(
            np.mean(throughputs)
        ),
        "throughput_samples_per_s_std": float(
            np.std(throughputs, ddof=1)
        ),

        "peak_gpu_allocated_mb_mean": float(
            np.mean(allocated_peaks)
        ),
        "peak_gpu_allocated_mb_max": float(
            np.max(allocated_peaks)
        ),
        "peak_gpu_reserved_mb_mean": float(
            np.mean(reserved_peaks)
        ),

        "model_latency_runs": model_latencies,
        "end_to_end_latency_runs": end_to_end_latencies,
        "throughput_runs": throughputs,

        "batch_size": BATCH_SIZE,
        "repeats": REPEATS,
        "test_samples": n
    }

    print(f"\n{name} completed.", flush=True)

    # Save immediately after each model
    save_results(results)

    del model, tok, ld
    gc.collect()
    torch.cuda.empty_cache()

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n===== FINAL EFFICIENCY COMPARISON =====", flush=True)

for name, r in results.items():

    print(
        f"{name:15s} | "
        f"Params={r['parameters_million']:.2f}M | "
        f"Model latency={r['model_latency_ms_mean']:.4f} "
        f"+/- {r['model_latency_ms_std']:.4f} ms/sample | "
        f"End-to-end={r['end_to_end_latency_ms_mean']:.4f} "
        f"+/- {r['end_to_end_latency_ms_std']:.4f} ms/sample | "
        f"Throughput={r['throughput_samples_per_s_mean']:.2f} samples/s | "
        f"Peak GPU={r['peak_gpu_allocated_mb_mean']:.2f} MB",
        flush=True
    )

save_results(results)

print("\nSaved outputs_revised/efficiency_fixed.json", flush=True)
print("ALL EFFICIENCY EXPERIMENTS COMPLETED.", flush=True)
