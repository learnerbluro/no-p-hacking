import os
import time
import json
import numpy as np
import pandas as pd
from typing import List
from sklearn.metrics import roc_auc_score, brier_score_loss
from scipy.stats import bootstrap
from llama_ebi import predict_factuality

META_PATH = os.path.join('embeddings', 'combined_data.parquet')
EMB_PATH = os.path.join('embeddings', 'response_embeddings.npy')
MODEL_TARGETS = ['llama-3.1-8b-instant', 'llama-3.3-70b-versatile', 'llama-4-scout-17b-16e-instruct']

def parse_responses(val) -> list:
    if pd.isna(val): return []
    if isinstance(val, (list, np.ndarray)): return [str(x) for x in val if pd.notna(x)]
    if isinstance(val, str):
        val = val.strip()
        if val.startswith('['):
            try: return [str(x) for x in json.loads(val) if pd.notna(x)]
            except: return [val]
        return [val]
    return []

def map_label(val):
    s = str(val).strip().lower()
    if s in ['factual', 'true', 'correct', '1', '1.0']: return 1
    if s in ['adversarial', 'false', 'incorrect', 'trap', '0', '0.0']: return 0
    return None

def compute_metrics(probs, labels):
    probs = np.nan_to_num(np.array(probs, dtype=float), nan=0.5)
    labels = np.array(labels, dtype=int)
    auroc = roc_auc_score(labels, probs)

    res = bootstrap((probs, labels), lambda p, l: roc_auc_score(l, p),
                   paired=True, n_resamples=1000, random_state=42, method='percentile')
    ci_low, ci_high = res.confidence_interval.low, res.confidence_interval.high

    ece = 0.0
    bins = np.linspace(0, 1, 11)
    for i in range(10):
        mask = (probs >= bins[i]) & (probs < bins[i+1]) if i < 9 else (probs >= bins[i]) & (probs <= bins[i+1])
        if np.any(mask):
            ece += np.abs(np.mean(labels[mask]) - np.mean(probs[mask])) * np.sum(mask) / len(probs)

    brier = brier_score_loss(labels, probs)
    return auroc, (ci_low, ci_high), ece, brier

def main():
    df = pd.read_parquet(META_PATH)
    emb_all = np.load(EMB_PATH, mmap_mode='r')
    df['responses'] = df['response_text'].apply(parse_responses)
    df['label'] = df['difficulty_type'].apply(map_label)
    df['orig_idx'] = range(len(df))

    valid_df = df[df['label'].notna() & df['responses'].apply(len).ge(2) & df['model_name'].isin(MODEL_TARGETS)].copy()

    all_probs = []
    all_labels = []
    runtimes = []

    for _, row in valid_df.iterrows():
        resp = row['responses'][:10]
        emb = np.asarray(emb_all[row['orig_idx']], dtype=float)
        valid_emb = emb[np.linalg.norm(emb, axis=1) > 1e-6][:len(resp)]

        t0 = time.time()
        p = predict_factuality(resp, valid_emb)
        runtimes.append(time.time() - t0)

        all_probs.append(p)
        all_labels.append(row['label'])

    auroc, ci, ece, brier = compute_metrics(all_probs, all_labels)
    avg_runtime = np.mean(runtimes)

    results = {
        "auroc": round(auroc, 4),
        "auroc_ci": [round(ci[0], 4), round(ci[1], 4)],
        "ece": round(ece, 4),
        "brier": round(brier, 4),
        "runtime_per_prompt": round(avg_runtime, 4)
    }

    print(f"LLaMA EBI Results:")
    print(json.dumps(results, indent=4))

    with open("4_methods/llama_ebi_results.json", "w") as f:
        json.dump(results, f, indent=4)

if __name__ == "__main__":
    main()
