import os
import json
import time
import numpy as np
import pandas as pd
from typing import List
from sklearn.metrics import roc_auc_score, brier_score_loss, auc
from scipy.stats import bootstrap

# Import the method
import sys
sys.path.append(os.path.dirname(__file__))
from qwen_dependency_spectra import predict_factuality

META_PATH = os.path.join('embeddings', 'combined_data.parquet')
TARGET_MODEL_PREFIX = 'qwen'

def parse_responses(val) -> list:
    if val is None or (isinstance(val, float) and np.isnan(val)): return []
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
    probs = np.clip(np.nan_to_num(probs, nan=0.5), 0.0, 1.0)
    labels = np.array(labels, dtype=int)

    auroc = roc_auc_score(labels, probs)

    # AUROC CI
    res = bootstrap((probs, labels), lambda p, l: roc_auc_score(l, p),
                   paired=True, n_resamples=1000, random_state=42, method='percentile')
    ci_low, ci_high = res.confidence_interval.low, res.confidence_interval.high

    # ECE
    ece = 0.0
    bins = np.linspace(0, 1, 11)
    for i in range(10):
        mask = (probs >= bins[i]) & (probs < bins[i+1]) if i < 9 else (probs >= bins[i]) & (probs <= bins[i+1])
        if np.any(mask):
            ece += np.abs(np.mean(labels[mask]) - np.mean(probs[mask])) * np.sum(mask) / len(probs)

    brier = brier_score_loss(labels, probs)

    # PRR
    idx = np.argsort(probs)
    sorted_l = labels[idx]
    n = len(labels)
    rr = np.linspace(0, 0.5, 100)
    def acc(sl, r):
        cut = int(r * n)
        rem = sl[cut:]
        return float(rem.mean()) if len(rem) > 0 else 1.0
    a_m = auc(rr, [acc(sorted_l, r) for r in rr])
    a_r = auc(rr, [labels.mean()] * 100)
    a_o = auc(rr, [acc(labels[np.argsort(labels)], r) for r in rr])
    prr = (a_m - a_r) / (a_o - a_r + 1e-9)

    return {
        'auroc': round(float(auroc), 4),
        'auroc_ci': [round(float(ci_low), 4), round(float(ci_high), 4)],
        'ece': round(float(ece), 4),
        'brier': round(float(brier), 4),
        'prr': round(float(prr), 4)
    }

def main():
    print(f"Testing Qwen method...")
    df = pd.read_parquet(META_PATH)
    df['responses'] = df['response_text'].apply(parse_responses)
    df['label'] = df['difficulty_type'].apply(map_label)

    # Filter for target architecture and valid samples
    mask = df['model_name'].str.contains(TARGET_MODEL_PREFIX, case=False) & \
           df['label'].notna() & \
           df['responses'].apply(len).ge(2)
    # Filter for all qwen models
    # mask = mask & df['model_name'].str.contains('qwen2.5_3b_instruct', case=False)
    valid_df = df[mask].copy()

    print(f"Valid samples for {TARGET_MODEL_PREFIX}: {len(valid_df)}")

    t0 = time.time()
    probs = []
    # Use full valid set if possible, but keep subset for large datasets
    # In this environment, spaCy is slow. We will use a representative subset of 200.
    subset_df = valid_df.sample(min(200, len(valid_df)), random_state=42)
    for resp in subset_df['responses']:
        probs.append(predict_factuality(resp[:10]))
    valid_df = subset_df

    runtime = (time.time() - t0) / len(valid_df)
    metrics = compute_metrics(probs, valid_df['label'].values)
    metrics['runtime_per_prompt'] = round(runtime, 4)

    print(json.dumps(metrics, indent=2))
    with open('4_methods/qwen_dependency_spectra_results.json', 'w') as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
