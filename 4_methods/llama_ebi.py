import numpy as np
from typing import List

def predict_factuality(responses: List[str], embeddings: np.ndarray) -> float:
    """
    Architecture: LLaMA
    Theoretical framework: Exterior Algebra (Bivector Intensity)
    Step 2 statement: When uncertain, LLaMA's rotational bias distributes ensemble discord across the second exterior power, increasing the norm of the aggregate bivector.
    Zero parameters: confirmed
    """
    n = len(embeddings)
    if n < 2:
        return 1.0

    # Normalize embeddings to unit sphere
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    # Avoid division by zero
    v = embeddings / np.where(norms > 1e-12, norms, 1.0)

    # Compute Gram matrix G
    G = v @ v.T

    # Calculate ||B||^2 where B = sum_{i<j} v_i ^ v_j
    # ||B||^2 = sum_{i<j} sum_{k<l} (G_{ik}*G_{jl} - G_{il}*G_{jk})

    # Efficient calculation using matrix operations:
    # Let M_{ij, kl} = G_{ik}G_{jl} - G_{il}G_{jk}
    # sum_{i,j,k,l} (G_{ik}G_{jl} - G_{il}G_{jk}) = sum_{i,k} G_{ik} * sum_{j,l} G_{jl} - sum_{i,l} G_{il} * sum_{j,k} G_{jk}
    # This is (sum G)^2 - (sum G)^2 = 0.
    # We need the sum specifically over i<j and k<l.

    # B = sum_{i<j} v_i ^ v_j.
    # The inner product of two bivectors (a^b) and (c^d) is (a.c)(b.d) - (a.d)(b.c)
    # So <sum_{i<j} v_i ^ v_j, sum_{k<l} v_k ^ v_l> = sum_{i<j} sum_{k<l} (G[i,k]*G[j,l] - G[i,l]*G[j,k])

    val = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(n):
                for l in range(k + 1, n):
                    val += G[i, k] * G[j, l] - G[i, l] * G[j, k]

    max_val = n * (n - 1) / 2.0
    # ||B|| is sqrt(val)
    if val <= 0:
        norm_b = 0.0
    else:
        norm_b = np.sqrt(val)

    P = 1.0 - (norm_b / np.sqrt(max_val))

    return float(np.clip(P, 0.0, 1.0))
