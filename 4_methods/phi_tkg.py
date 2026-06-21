from ripser import ripser
import numpy as np
from typing import List

def predict_factuality(responses: List[str], embeddings: np.ndarray) -> float:
    """
    Architecture: Phi
    Theoretical framework: Persistent Homology (TDA)
    Step 2 statement: Distillation gaps manifest as persistent 1-dimensional topological cycles (loops) in the semantic point cloud of the ensemble.
    Zero parameters: confirmed
    """
    n = len(embeddings)
    if n < 3: # Need at least 3 points for a 1D loop
        return 1.0

    # Standardize embeddings
    # We use raw embeddings to preserve distance geometry
    # or normalized if we want to work on the sphere.
    # Knowledge gaps are often distance-based, so let's normalize.
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    v = embeddings / np.where(norms > 1e-12, norms, 1.0)

    try:
        # Compute persistent homology up to dim 1
        # maxdim=1 gives H0 and H1
        dgms = ripser(v, maxdim=1)['dgms']

        # H1 is dgms[1]
        h1 = dgms[1]

        if len(h1) == 0:
            return 1.0

        # Sum of lifetimes: d - b
        lifetimes = h1[:, 1] - h1[:, 0]
        # Filter infinite lifetimes (shouldn't happen in H1 for finite points)
        lifetimes = lifetimes[np.isfinite(lifetimes)]

        l_total = np.sum(lifetimes)

        # P = exp(-l_total)
        P = np.exp(-l_total)

        return float(np.clip(P, 0.0, 1.0))
    except:
        return 0.5
