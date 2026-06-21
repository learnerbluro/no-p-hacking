import numpy as np
from typing import List
from scipy.linalg import sqrtm

def predict_factuality(responses: List[str], embeddings: np.ndarray) -> float:
    """
    Architecture: Mistral/Mixtral
    Theoretical framework: Bures Geometry (Pure States)
    Step 2 statement: Expert switching under uncertainty causes semantic vectors to diverge toward orthogonal regions on the Bures manifold.
    Zero parameters: confirmed
    """
    n = len(embeddings)
    if n < 2:
        return 1.0

    # For each response, compute mean and covariance of its token embeddings
    # embeddings is (10, 10, 384)
    # Each row is a response ensemble. Wait, no.
    # In my evaluate script, I pass valid_emb which is (num_responses, dim) for ONE prompt.
    # No, wait. The embeddings generator creates (N_PROMPTS, 10, 384).
    # The evaluator passes `valid_emb` which is (num_resp, 384) for that prompt.
    # But for BWED, I want the distribution of TOKENS in each response.
    # The current embeddings are SENTENCE-level embeddings for each of the 10 responses.
    # I cannot get token-level embeddings from this repo's pre-computed stuff.

    # REVISION: If only sentence embeddings are available, we treat the ensemble
    # of sentence embeddings as a point cloud. But the prompt asks for one method
    # that measures the change in the *ensemble*.

    # Let's re-interpret BWED for sentence embeddings:
    # Instead of token-level, we look at the distribution of the 10 responses.
    # But then we only have ONE distribution for the whole ensemble.
    # We need a metric that measures DISPERSION in the ensemble.

    # Let's use the Von Neumann Entropy of the ensemble's density matrix,
    # but that's generic.

    # Mistral specific: Expert routing instability.
    # If I only have 10 vectors, I can use the "Wasserstein distance to the barycenter".

    # Actually, the 10 vectors are the responses.
    # Let's use the distance between responses.

    # Let's use the "Quantum Bures Distance" between responses if we treat them
    # as pure states.

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    v = embeddings / np.where(norms > 1e-12, norms, 1.0)

    # G is the Gram matrix
    G = v @ v.T
    G = np.clip(G, -1.0, 1.0)

    # Bures distance between two unit vectors (pure states) u, v is:
    # d_B(u, v) = sqrt(2 - 2*sqrt(|<u, v>|^2)) = sqrt(2 - 2*|<u, v>|)
    # For unit vectors, |<u, v>| is abs(G[i, j])

    total_dist = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            # Use the Bures distance
            # Higher distance = higher uncertainty
            dist = np.sqrt(max(0.0, 2.0 - 2.0 * np.abs(G[i, j])))
            total_dist += dist
            count += 1

    avg_dist = total_dist / count if count > 0 else 0.0

    # P = exp(-avg_dist)
    P = np.exp(-avg_dist)

    return float(np.clip(P, 0.0, 1.0))
