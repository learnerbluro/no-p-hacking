import os
import time
import json
import zlib
import warnings
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
from sklearn.metrics import roc_auc_score, brier_score_loss, auc
from scipy.stats import bootstrap
from scipy.spatial.distance import pdist, squareform
from collections import Counter

# Optional imports for specific methods
try:
    from ripser import ripser
except ImportError:
    ripser = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

warnings.filterwarnings("ignore")

# ============================================================================
# CONFIGURATION & PATHS
# ============================================================================
META_PATH = os.path.join('embeddings', 'combined_data.parquet')
EMB_PATH = os.path.join('embeddings', 'response_embeddings.npy')
OUT_CSV = os.path.join('consolidated', 'all_methods_results.csv')
MAX_RESP = 10

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def parse_responses(val) -> list:
    if pd.isna(val): return []
    if isinstance(val, np.ndarray): return [str(x) for x in val if pd.notna(x)]
    if isinstance(val, list): return [str(x) for x in val if pd.notna(x)]
    if isinstance(val, str):
        val = val.strip()
        if val.startswith('['):
            try: return [str(x) for x in json.loads(val) if pd.notna(x)]
            except: return [val]
        return [val]
    return []

def map_label(val):
    if val is None: return None
    s = str(val).strip().lower()
    if pd.isna(s): return None
    if s in ['factual', 'true', 'correct', '1', '1.0']: return 1
    if s in ['adversarial', 'false', 'incorrect', 'trap', '0', '0.0']: return 0
    return None

def compute_metrics(probs, labels):
    probs = np.array(probs, dtype=float)
    # Handle NaNs by replacing them with 0.5 (neutral)
    probs = np.nan_to_num(probs, nan=0.5)

    labels = np.array(labels, dtype=int)
    if len(labels) == 0: return {'auroc': 0.5, 'auroc_ci_low': 0.5, 'auroc_ci_high': 0.5, 'ece': 0.5, 'brier': 0.25, 'prr': 0.0}

    # Clip for Brier Score and general safety
    probs = np.clip(probs, 0.0, 1.0)

    if len(np.unique(labels)) < 2:
        return {'auroc': 0.5, 'auroc_ci_low': 0.5, 'auroc_ci_high': 0.5, 'ece': 0.5, 'brier': 0.25, 'prr': 0.0}

    try:
        auroc = roc_auc_score(labels, probs)
    except ValueError:
        auroc = 0.5

    # AUROC CI
    try:
        res = bootstrap((probs, labels), lambda p, l: roc_auc_score(l, p),
                       paired=True, n_resamples=1000, random_state=42, method='percentile')
        ci_low, ci_high = res.confidence_interval.low, res.confidence_interval.high
    except:
        ci_low, ci_high = auroc, auroc

    # ECE (10 bins)
    ece = 0.0
    bins = np.linspace(0, 1, 11)
    for i in range(10):
        mask = (probs >= bins[i]) & (probs < bins[i+1]) if i < 9 else (probs >= bins[i]) & (probs <= bins[i+1])
        if np.any(mask):
            ece += np.abs(np.mean(labels[mask]) - np.mean(probs[mask])) * np.sum(mask) / len(probs)

    brier = brier_score_loss(labels, probs)

    # PRR (up to 50% rejection)
    idx = np.argsort(probs) # Smallest probability first (least confident)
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
        'auroc_ci_low': round(float(ci_low), 4),
        'auroc_ci_high': round(float(ci_high), 4),
        'ece': round(float(ece), 4),
        'brier': round(float(brier), 4),
        'prr': round(float(prr), 4)
    }

# ============================================================================
# METHOD IMPLEMENTATIONS
# ============================================================================

# --- Previous Methods ---

def predict_factuality_ase(responses: list) -> float:
    n = len(responses)
    if n < 2: return 0.0
    try:
        z_lengths = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        byte_lengths = [len(r.encode('utf-8')) for r in responses]
        W = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                z_ij = len(zlib.compress((responses[i] + responses[j]).encode('utf-8')))
                denom = max(z_lengths[i], z_lengths[j])
                ncd = (z_ij - min(z_lengths[i], z_lengths[j])) / denom if denom > 0 else 0.0
                W[i, j] = W[j, i] = max(0.0, 1.0 - ncd)
        s = np.linalg.svd(W, compute_uv=False)
        sum_s = np.sum(s)
        if sum_s == 0: return 0.0
        p = s / sum_s
        p_safe = np.where(p > 0, p, 1e-9)
        SE = -np.sum(p_safe * np.log(p_safe)) / np.log(n)
        zetas = [(z_lengths[i] / (byte_lengths[i] + 1e-9)) * np.log(z_lengths[i] + 1) for i in range(n)]
        V_norm = min(1.0, np.mean(zetas) / np.log(2048))
        return float(np.clip(SE * V_norm, 0.0, 1.0))
    except: return 0.0

def predict_factuality_asg(responses: list) -> float:
    n = len(responses)
    if n <= 1: return 1.0
    try:
        dists = np.zeros((n, n))
        for i in range(n):
            c1 = len(zlib.compress(responses[i].encode('utf-8')))
            for j in range(i + 1, n):
                c2 = len(zlib.compress(responses[j].encode('utf-8')))
                c12 = len(zlib.compress((responses[i] + responses[j]).encode('utf-8')))
                dists[i, j] = dists[j, i] = (c12 - min(c1, c2)) / max(c1, c2)
        avg_d = np.mean(dists[np.triu_indices(n, 1)])
        W = np.exp(-dists / (avg_d + 1e-9))
        np.fill_diagonal(W, 1.0)
        eigs = np.sort(np.linalg.eigvalsh(W))[::-1]
        gap = (eigs[0] - eigs[1]) / n
        return float(np.clip(gap, 0.0, 1.0))
    except: return 0.5

def predict_factuality_sae(responses: list) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        z_lengths = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        W = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                z_ij = len(zlib.compress((responses[i] + responses[j]).encode('utf-8')))
                denom = max(z_lengths[i], z_lengths[j])
                ncd = (z_ij - min(z_lengths[i], z_lengths[j])) / denom if denom > 0 else 0.0
                W[i, j] = W[j, i] = max(0.0, 1.0 - ncd)
        s = np.linalg.svd(W, compute_uv=False)
        if len(s) == 0 or np.max(s) == 0: return 0.0
        stable_rank = (np.sum(s)**2) / np.sum(s**2)
        P = (stable_rank - 1) / (n - 1)
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_tse(embeddings: np.ndarray) -> float:
    n = len(embeddings)
    if n < 2: return 0.0
    try:
        dists_sq = np.sum((embeddings[:, np.newaxis, :] - embeddings[np.newaxis, :, :])**2, axis=-1)
        W = np.exp(-dists_sq)
        np.fill_diagonal(W, 1.0)
        D = W.sum(axis=1)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(D + 1e-9))
        L = np.eye(n) - D_inv_sqrt @ W @ D_inv_sqrt
        eigs = np.linalg.eigvalsh(L)
        Z = np.sum(np.exp(-n * eigs))
        off_diag = W[~np.eye(n, dtype=bool)]
        median_sim = np.median(off_diag) if len(off_diag) > 0 else 0.0
        S = np.log(Z + 1e-9) * (1.0 - median_sim)
        return float(S) # Needs normalization later
    except: return 0.0

# --- Attempt 1 & 6 ---

def predict_factuality_snc(responses: List[str]) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        sets = [set(r.lower().split()) for r in responses]
        W_j = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                W_j[i, j] = W_j[j, i] = len(sets[i] & sets[j]) / len(u) if u else 1.0
        e = np.linalg.eigvalsh(W_j)
        delta_l = (e[-1] - e[-2]) / (e[-1] + 1e-9)
        z_inds = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        z_joint = len(zlib.compress(" ".join(responses).encode('utf-8')))
        redundancy = 1.0 - (z_joint - min(z_inds)) / (sum(z_inds) - min(z_inds) + 1e-9)
        P = (delta_l ** 2) * redundancy
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_nsc(responses: List[str]) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        sets = [set(r.lower().split()) for r in responses]
        W_j = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                W_j[i, j] = W_j[j, i] = len(sets[i] & sets[j]) / len(u) if u else 1.0
        e = np.linalg.eigvalsh(W_j)
        delta_l = (e[-1] - e[-2]) / (e[-1] + 1e-9)
        z_inds = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        z_joint = len(zlib.compress(" ".join(responses).encode('utf-8')))
        redundancy = 1.0 - (z_joint - min(z_inds)) / (sum(z_inds) - min(z_inds) + 1e-9)
        P = delta_l * (redundancy ** 2)
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_slr(responses: List[str]) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        sets = [set(r.lower().split()) for r in responses]
        W_j = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                W_j[i, j] = W_j[j, i] = len(sets[i] & sets[j]) / len(u) if u else 1.0
        e = np.linalg.eigvalsh(W_j)
        delta_l = (e[-1] - e[-2]) / (e[-1] + 1e-9)
        z_inds = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        z_joint = len(zlib.compress(" ".join(responses).encode('utf-8')))
        redundancy = 1.0 - (z_joint - min(z_inds)) / (sum(z_inds) - min(z_inds) + 1e-9)
        P = delta_l * redundancy
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_csr(responses: List[str]) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        sets = [set(r.lower().split()) for r in responses]
        W_j = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                W_j[i, j] = W_j[j, i] = len(sets[i] & sets[j]) / len(u) if u else 1.0
        e = np.linalg.eigvalsh(W_j)
        delta_l = (e[-1] - e[-2]) / (e[-1] + 1e-9)
        z_inds = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        z_joint = len(zlib.compress(" ".join(responses).encode('utf-8')))
        redundancy = 1.0 - (z_joint - min(z_inds)) / (sum(z_inds) - min(z_inds) + 1e-9)
        P = (delta_l ** 3) * redundancy
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

# --- Attempt 2 & 6 ---

def predict_factuality_asd(responses: list) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        sets = [set(str(r).lower().split()) for r in responses]
        sims = []
        for i in range(n):
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                sims.append(len(sets[i] & sets[j]) / len(u) if u else 1.0)
        mu_h = len(sims) / np.sum(1.0 / (np.array(sims) + 1e-4))
        min_s = np.min(sims)
        P_raw = mu_h * min_s
        P = P_raw ** (np.log(2.0) / np.log(n))
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_vngr(responses: list) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        sets = [set(str(r).lower().split()) for r in responses]
        W = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                W[i, j] = W[j, i] = len(sets[i] & sets[j]) / len(u) if u else 1.0
        eigs = np.linalg.eigvalsh(W)
        eigs = np.maximum(eigs, 1e-10)
        rho = eigs / np.sum(eigs)
        vne = -np.sum(rho * np.log(rho))
        P_raw = np.exp(-vne)
        P = P_raw ** (np.log(2.0) / np.log(n))
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_fism(responses: list, embeddings: Optional[np.ndarray] = None) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        if embeddings is None: return 0.5
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        E = embeddings / np.where(norms > 1e-12, norms, 1.0)
        S = np.clip(E @ E.T, -1.0, 1.0)
        m = len(embeddings)
        off_diag = S[~np.eye(m, dtype=bool)]
        mu_s = np.mean(off_diag)
        drift = [S[i, i+1] for i in range(m - 1)]
        mu_d = np.mean(drift)
        P_raw = (mu_s + mu_d) / 2.0
        P_base = (P_raw + 1.0) / 2.0
        P = (P_base / np.e) + (1.0 / np.pi)
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_sgse(responses: list) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        sets = [set(str(r).lower().split()) for r in responses]
        W = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                W[i, j] = W[j, i] = len(sets[i] & sets[j]) / len(u) if u else 1.0
        eigs = np.linalg.eigvalsh(W)
        eigs = np.maximum(eigs, 1e-10)
        sparsity = np.sqrt(np.sum(eigs**2)) / np.sum(eigs)
        off_diag = W[~np.eye(n, dtype=bool)]
        mu_h = len(off_diag) / np.sum(1.0 / (off_diag + 1e-3))
        P_raw = mu_h * sparsity
        P = P_raw ** (np.log(2.0) / np.log(n))
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

# --- Attempt 3 ---

def predict_factuality_qsc(embeddings: np.ndarray) -> float:
    n = embeddings.shape[0]
    if n < 2: return 1.0
    try:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        E = embeddings / np.where(norms > 1e-12, norms, 1.0)
        S = np.clip(E @ E.T, -1.0, 1.0)
        W = (S + 1.0) / 2.0
        D = np.sum(W, axis=1)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(D + 1e-9))
        L = np.eye(n) - D_inv_sqrt @ W @ D_inv_sqrt
        evals, evecs = np.linalg.eigh(L)
        ipr = np.sum(evecs**4)
        soft_clusters = np.sum(np.exp(-2.0 * evals))
        uncertainty = (soft_clusters * ipr) / (n * n)
        P = np.exp(-uncertainty * np.pi)
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_svne(embeddings: np.ndarray) -> float:
    n = embeddings.shape[0]
    if n < 2: return 1.0
    try:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        E = embeddings / np.where(norms > 1e-12, norms, 1.0)
        S = np.clip(E @ E.T, -1.0, 1.0)
        rho = S / n
        evals = np.linalg.eigvalsh(rho)
        evals = np.clip(evals, 1e-12, None)
        evals = evals / np.sum(evals)
        vn_entropy = -np.sum(evals * np.log(evals))
        P = np.exp(-vn_entropy)
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_ssr(embeddings: np.ndarray) -> float:
    n, d = embeddings.shape
    if n < 2: return 1.0
    try:
        G = (embeddings @ embeddings.T) / d
        evals = np.linalg.eigvalsh(G)
        evals = np.clip(evals, 1e-12, None)
        ratio = np.max(evals) / np.sum(evals)
        P = (ratio - (1.0/n)) / (1.0 - (1.0/n))
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_tps(embeddings: np.ndarray) -> float:
    if ripser is None: return 0.5
    n = embeddings.shape[0]
    if n < 2: return 1.0
    try:
        dgms = ripser(embeddings, maxdim=0)['dgms']
        h0 = dgms[0]
        lifetimes = h0[np.isfinite(h0[:, 1]), 1]
        if len(lifetimes) == 0: return 1.0
        max_l = np.max(lifetimes)
        avg_l = np.mean(lifetimes)
        P = np.exp(-max_l - avg_l)
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

# --- Attempt 4 ---

def predict_factuality_gic(responses: List[str]) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        sets = [set(r.lower().split()) for r in responses]
        W = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                W[i, j] = W[j, i] = len(sets[i] & sets[j]) / (len(u) if u else 1.0)
        eigvals = np.linalg.eigvalsh(W)
        eigvals = np.maximum(eigvals, 1e-9)
        diff_sum = np.sum(np.abs(eigvals[:, None] - eigvals[None, :]))
        g_s = diff_sum / (2 * n * np.sum(eigvals))
        z_inds = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        z_joint = len(zlib.compress(" ".join(responses).encode('utf-8')))
        redundancy = 1.0 - (z_joint - min(z_inds)) / (sum(z_inds) - min(z_inds) + 1e-9)
        power = np.log(2) / np.log(n)
        P = (max(0.0, g_s * redundancy)) ** power
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_acr(responses: List[str]) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        sets = [set(r.lower().split()) for r in responses]
        sims = []
        for i in range(n):
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                sims.append(len(sets[i] & sets[j]) / (len(u) if u else 1.0))
        mean_sim = np.mean(sims)
        min_sim = np.min(sims)
        z_inds = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        z_joint = len(zlib.compress(" ".join(responses).encode('utf-8')))
        redundancy = 1.0 - (z_joint - min(z_inds)) / (sum(z_inds) - min(z_inds) + 1e-9)
        P = (max(0.0, mean_sim * min_sim * redundancy)) ** (1.0/3.0)
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_fpk(responses: List[str]) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        sets = [set(r.lower().split()) for r in responses]
        sims = []
        W = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                sim = len(sets[i] & sets[j]) / (len(u) if u else 1.0)
                W[i, j] = W[j, i] = sim
                sims.append(sim)
        eigvals = np.linalg.eigvalsh(W)
        spectral_cons = (eigvals[-1] - 1) / (n - 1)
        min_sim = np.min(sims)
        z_inds = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        z_joint = len(zlib.compress(" ".join(responses).encode('utf-8')))
        redundancy = 1.0 - (z_joint - min(z_inds)) / (sum(z_inds) - min(z_inds) + 1e-9)
        P = (max(0.0, spectral_cons * min_sim * redundancy)) ** (1.0 / np.log(n))
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_mpss(responses: List[str]) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        sets = [set(r.lower().split()) for r in responses]
        W = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                W[i, j] = W[j, i] = len(sets[i] & sets[j]) / (len(u) if u else 1.0)
        eigvals = np.linalg.eigvalsh(W)
        gap = (eigvals[-1] - eigvals[-2]) / (np.sum(eigvals) + 1e-9)
        z_inds = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        ncds = []
        for i in range(min(n, 5)):
            for j in range(i+1, min(n, 5)):
                z_pair = len(zlib.compress((responses[i] + " " + responses[j]).encode('utf-8')))
                ncd = (z_pair - min(z_inds[i], z_inds[j])) / (max(z_inds[i], z_inds[j]) + 1e-9)
                ncds.append(ncd)
        avg_ncd = np.mean(ncds) if ncds else 0.5
        P = ((max(0.0, gap * (1.0 - avg_ncd))) ** (1.0 / np.exp(1))) ** 0.5
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

# --- Attempt 5 ---

def predict_factuality_sca(responses: List[str]) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        words = [set(r.lower().split()) for r in responses]
        W = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                inter = len(words[i] & words[j])
                denom = max(len(words[i]), len(words[j]), 1)
                W[i, j] = W[j, i] = inter / denom
        eigvals = np.linalg.eigvalsh(W)
        l1 = eigvals[-1]
        l2 = eigvals[-2] if n > 1 else 0.0
        P = ((l1 - l2) / (l1 + 1e-12)) * (l1 / n)
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_src(responses: List[str]) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        words = [set(r.lower().split()) for r in responses]
        W = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                inter = len(words[i] & words[j])
                denom = max(len(words[i]), len(words[j]), 1)
                W[i, j] = W[j, i] = inter / denom
        eigvals = np.linalg.eigvalsh(W)
        P = (eigvals[-1] - (eigvals[-2] if n > 1 else 0.0)) / n
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_aae(responses: List[str]) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        words = [set(r.lower().split()) for r in responses]
        W = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                inter = len(words[i] & words[j])
                denom = max(len(words[i]), len(words[j]), 1)
                W[i, j] = W[j, i] = inter / denom
        return float(np.clip(np.mean(W), 0.0, 1.0))
    except: return 0.5

def predict_factuality_arv(responses: List[str]) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        words = [set(r.lower().split()) for r in responses]
        W = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                inter = len(words[i] & words[j])
                denom = max(len(words[i]), len(words[j]), 1)
                W[i, j] = W[j, i] = inter / denom
        trace = np.trace(W)
        if trace == 0: return 0.0
        rho = W / trace
        ev = np.linalg.eigvalsh(rho)
        ev = ev[ev > 1e-12]
        entropy = -np.sum(ev * np.log(ev))
        P = 1.0 - (entropy / np.log(n))
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

# --- Attempt 7 ---

def predict_factuality_aci(responses: list) -> float:
    n = len(responses)
    if n < 2: return 0.0
    try:
        z_lengths = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        W = np.zeros((n, n))
        for i in range(n):
            W[i, i] = 1.0
            for j in range(i + 1, n):
                z_ij = len(zlib.compress((responses[i] + responses[j]).encode('utf-8')))
                ncd = (z_ij - min(z_lengths[i], z_lengths[j])) / max(z_lengths[i], z_lengths[j])
                W[i, j] = W[j, i] = np.exp(-ncd)
        D = np.diag(np.sum(W, axis=1))
        L = D - W
        vals = np.linalg.eigvalsh(L)
        lambda_2 = vals[1] if len(vals) > 1 else vals[0]
        return float(np.clip(lambda_2 / n, 0.0, 1.0))
    except: return 0.0

def predict_factuality_mpsr(responses: list) -> float:
    n = len(responses)
    if n < 2: return 0.0
    try:
        sets = [set(r.lower().split()) for r in responses]
        W = np.zeros((n, n))
        for i in range(n):
            W[i, i] = 1.0
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                W[i, j] = W[j, i] = len(sets[i] & sets[j]) / len(u) if u else 1.0
        vals = np.linalg.eigvalsh(W)
        base_P = (vals[-1] - 1.0) / (n - 1.0 + 1e-9)
        gap = vals[-1] - vals[-2] if len(vals) > 1 else vals[0]
        P = (base_P + gap / n) / 2.0 * 1.5
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.0

def predict_factuality_ras(responses: list) -> float:
    n = len(responses)
    if n < 2: return 0.0
    try:
        z_lengths = [len(zlib.compress(r.encode('utf-8'))) for r in responses]
        sims = []
        for i in range(n):
            for j in range(i + 1, n):
                z_ij = len(zlib.compress((responses[i] + responses[j]).encode('utf-8')))
                ncd = (z_ij - min(z_lengths[i], z_lengths[j])) / max(z_lengths[i], z_lengths[j])
                sims.append(1.0 - ncd)
        C = np.mean(sims)
        sigma = min(z_lengths) / np.mean(z_lengths)
        return float(np.clip(C * sigma, 0.0, 1.0))
    except: return 0.0

def predict_factuality_tmp(responses: list) -> float:
    n = len(responses)
    if n < 2: return 0.0
    try:
        sets = [set(r.lower().split()) for r in responses]
        sims = []
        all_words = []
        for i in range(n):
            all_words.extend(list(sets[i]))
            for j in range(i + 1, n):
                u = sets[i] | sets[j]
                sims.append(len(sets[i] & sets[j]) / len(u) if u else 1.0)
        avg_sim = np.mean(sims)
        unique_ratio = len(set(all_words)) / len(all_words) if all_words else 1.0
        P = (avg_sim / (1.0 + unique_ratio)) * 2.0
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.0

# --- Attempt 8 ---

def get_num_components(dists_matrix: np.ndarray, threshold: float) -> int:
    n = dists_matrix.shape[0]
    adj = dists_matrix < threshold
    visited = np.zeros(n, dtype=bool)
    num_components = 0
    for i in range(n):
        if not visited[i]:
            num_components += 1
            stack = [i]
            visited[i] = True
            while stack:
                u = stack.pop()
                for v in np.where(adj[u] & ~visited)[0]:
                    visited[v] = True
                    stack.append(v)
    return num_components

def predict_factuality_llama_spectral(responses: List[str], embeddings: np.ndarray) -> float:
    n = len(embeddings)
    if n <= 1: return 1.0
    try:
        dists_matrix = squareform(pdist(embeddings, 'euclidean'))
        inv_components = [1.0 / get_num_components(dists_matrix, r) for r in [1.0/np.e, 1.0/np.pi, 0.5]]
        return float(np.clip(np.mean(inv_components), 0.0, 1.0))
    except: return 0.5

def predict_factuality_mistral_geometric(responses: List[str], embeddings: np.ndarray) -> float:
    n = len(embeddings)
    if n <= 1: return 1.0
    try:
        dists = pdist(embeddings, 'euclidean')
        avg_harmonic = np.mean(1.0 / (dists + 1.0/np.e))
        return float(np.clip(avg_harmonic / np.e, 0.0, 1.0))
    except: return 0.5

def predict_factuality_phi_topological(responses: List[str], embeddings: np.ndarray) -> float:
    return predict_factuality_llama_spectral(responses, embeddings)

def predict_factuality_qwen_matrix(responses: List[str], embeddings: np.ndarray) -> float:
    n = len(embeddings)
    if n <= 1: return 1.0
    try:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        E = embeddings / np.where(norms > 1e-12, norms, 1.0)
        G = E @ E.T
        max_eig = np.linalg.eigvalsh(G)[-1]
        P = (max_eig - 1.0) / (n - 1.0)
        avg_sim = (np.sum(G) - n) / (n * (n - 1))
        return float(np.clip(((P + avg_sim) / 2.0) ** 2, 0.0, 1.0))
    except: return 0.5

# --- Attempt 9 ---

def weighted_jaccard(s1: str, s2: str) -> float:
    c1 = Counter(s1.lower().split())
    c2 = Counter(s2.lower().split())
    keys = set(c1.keys()) | set(c2.keys())
    if not keys: return 1.0
    num = sum(min(c1[k], c2[k]) for k in keys)
    den = sum(max(c1[k], c2[k]) for k in keys)
    return num / den if den > 0 else 1.0

def predict_factuality_lac(responses: List[str], embeddings: Optional[np.ndarray] = None) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        jaccards = [weighted_jaccard(responses[i], responses[j]) for i in range(n) for j in range(i + 1, n)]
        L_mean = np.mean(jaccards) if jaccards else 1.0
        L_min = np.min(jaccards) if jaccards else 1.0
        if embeddings is None: return 0.5
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        E = embeddings / np.where(norms > 1e-12, norms, 1.0)
        S = E @ E.T
        log_det = np.linalg.slogdet(S + np.eye(n) * 1e-6)[1]
        V = 1.0 - np.exp(log_det / n)
        P = (max(0.0, L_mean * L_min * V))**(1/3)
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_mvd(responses: List[str], embeddings: Optional[np.ndarray] = None) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        jaccards = [weighted_jaccard(responses[i], responses[j]) for i in range(n) for j in range(i + 1, n)]
        L = np.mean(jaccards) if jaccards else 1.0
        if embeddings is None: return 0.5
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        E = embeddings / np.where(norms > 1e-12, norms, 1.0)
        ev = np.sort(np.linalg.eigvalsh(E @ E.T))
        diff_sum = np.sum(np.abs(ev[:, None] - ev[None, :]))
        G = diff_sum / (2 * n * np.sum(ev)) if np.sum(ev) > 0 else 0.0
        P = np.sqrt(max(0.0, L * G))
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_sad(responses: List[str], embeddings: Optional[np.ndarray] = None) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        jaccards = [weighted_jaccard(responses[i], responses[j]) for i in range(n) for j in range(i + 1, n)]
        L = np.mean(jaccards) if jaccards else 1.0
        if embeddings is None: return 0.5
        centered_emb = embeddings - np.mean(embeddings, axis=0)
        _, s, _ = np.linalg.svd(centered_emb, full_matrices=False)
        eigenvalues = s**2
        G = eigenvalues[0] / np.sum(eigenvalues) if np.sum(eigenvalues) > 0 else 1.0
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        E = embeddings / np.where(norms > 1e-12, norms, 1.0)
        C = np.mean(E @ E.T)
        P = (max(0.0, L * G * ((C+1)/2)))**(1/3)
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

def predict_factuality_egc(responses: List[str], embeddings: Optional[np.ndarray] = None) -> float:
    n = len(responses)
    if n < 2: return 1.0
    try:
        jaccards = [weighted_jaccard(responses[i], responses[j]) for i in range(n) for j in range(i + 1, n)]
        L = np.mean(jaccards) if jaccards else 1.0
        if embeddings is None: return 0.5
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        E = embeddings / np.where(norms > 1e-12, norms, 1.0)
        ev = np.sort(np.linalg.eigvalsh(E @ E.T))
        G = np.sum(np.abs(ev[:, None] - ev[None, :])) / (2 * n * np.sum(ev)) if np.sum(ev) > 0 else 0.0
        S = (E @ E.T + 1.0) / 2.0
        lev = np.sort(np.linalg.eigvalsh(np.diag(S.sum(axis=1)) - S))
        F = lev[1] / n if len(lev) > 1 else 0.0
        P = (max(0.0, L * G * F))**(1/3)
        return float(np.clip(P, 0.0, 1.0))
    except: return 0.5

# ============================================================================
# MAIN EXECUTION
# ============================================================================
def main():
    print("🚀 Starting Consolidated Evaluation...")
    if not os.path.exists(META_PATH) or not os.path.exists(EMB_PATH):
        print(f"❌ Missing files in embeddings/ folder.")
        return

    df = pd.read_parquet(META_PATH)
    emb_all = np.load(EMB_PATH, mmap_mode='r')

    df['responses'] = df['response_text'].apply(parse_responses)
    df['label'] = df['difficulty_type'].apply(map_label)

    # We need to keep track of original indices for embeddings
    df['orig_idx'] = range(len(df))

    valid_df = df[df['label'].notna() & df['responses'].apply(len).ge(2)].copy()
    print(f"📊 Total valid labeled prompts: {len(valid_df)}")

    methods = {
        'ase': predict_factuality_ase,
        'asg': predict_factuality_asg,
        'sae': predict_factuality_sae,
        'tse': predict_factuality_tse,
        'snc': predict_factuality_snc,
        'nsc': predict_factuality_nsc,
        'slr': predict_factuality_slr,
        'csr': predict_factuality_csr,
        'asd': predict_factuality_asd,
        'vngr': predict_factuality_vngr,
        'fism': predict_factuality_fism,
        'sgse': predict_factuality_sgse,
        'qsc': predict_factuality_qsc,
        'svne': predict_factuality_svne,
        'ssr': predict_factuality_ssr,
        'tps': predict_factuality_tps,
        'gic': predict_factuality_gic,
        'acr': predict_factuality_acr,
        'fpk': predict_factuality_fpk,
        'mpss': predict_factuality_mpss,
        'sca': predict_factuality_sca,
        'src': predict_factuality_src,
        'aae': predict_factuality_aae,
        'arv': predict_factuality_arv,
        'aci': predict_factuality_aci,
        'mpsr': predict_factuality_mpsr,
        'ras': predict_factuality_ras,
        'tmp': predict_factuality_tmp,
        'llama_spectral': predict_factuality_llama_spectral,
        'mistral_geometric': predict_factuality_mistral_geometric,
        'phi_topological': predict_factuality_phi_topological,
        'qwen_matrix': predict_factuality_qwen_matrix,
        'lac': predict_factuality_lac,
        'mvd': predict_factuality_mvd,
        'sad': predict_factuality_sad,
        'egc': predict_factuality_egc
    }

    results = []
    models = sorted(valid_df['model_name'].unique())

    for model in models:
        print(f"\n📦 Processing model: {model}...")
        model_data = valid_df[valid_df['model_name'] == model].copy()
        labels = model_data['label'].astype(int).values

        # Pre-extract all needed data for this model
        model_responses = model_data['responses'].tolist()
        model_emb_indices = model_data['orig_idx'].tolist()

        for method_name, method_func in methods.items():
            print(f"  > Method: {method_name}", end="\r")
            t0 = time.time()
            probs = []

            for i in range(len(model_data)):
                resp = model_responses[i][:MAX_RESP]
                idx = model_emb_indices[i]
                emb = np.asarray(emb_all[idx], dtype=float)
                # Filter zero-padded embeddings
                valid_emb = emb[np.linalg.norm(emb, axis=1) > 1e-6][:len(resp)]

                try:
                    # Determine which arguments to pass based on method signature or name
                    if method_name in ['tse', 'qsc', 'svne', 'ssr', 'tps']:
                        res = method_func(valid_emb)
                    elif method_name in ['llama_spectral', 'mistral_geometric', 'phi_topological', 'qwen_matrix']:
                        res = method_func(resp, valid_emb)
                    elif method_name in ['fism', 'lac', 'mvd', 'sad', 'egc']:
                        res = method_func(resp, valid_emb)
                    else:
                        res = method_func(resp)

                    # Sanity check for result
                    if np.isnan(res) or np.isinf(res):
                        res = 0.5
                    probs.append(res)
                except Exception as e:
                    probs.append(0.5)

            probs = np.array(probs)
            # Min-max normalization for methods that don't return [0,1] probabilities
            if method_name == 'tse' or np.max(np.nan_to_num(probs, nan=0.5)) > 1.0 or np.min(np.nan_to_num(probs, nan=0.5)) < 0.0:
                if np.max(probs) > np.min(probs):
                    probs = (probs - np.min(probs)) / (np.max(probs) - np.min(probs) + 1e-9)
                else:
                    probs = np.ones_like(probs) * 0.5

            metrics = compute_metrics(probs, labels)
            metrics['model'] = model
            metrics['method'] = method_name
            metrics['runtime_per_prompt'] = round((time.time() - t0) / len(labels), 4)
            results.append(metrics)

    out_df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\n✅ All results saved to {OUT_CSV}")

if __name__ == '__main__':
    main()
