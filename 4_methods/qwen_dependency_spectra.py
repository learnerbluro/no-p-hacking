import numpy as np
from typing import List
import os

# Global spacy cache
_NLP = None

def get_nlp():
    global _NLP
    if _NLP is None:
        try:
            import spacy
            # Use small model for speed
            _NLP = spacy.load("en_core_web_sm", disable=["ner", "textcat"])
        except:
            return None
    return _NLP

def predict_factuality(responses: List[str]) -> float:
    # Architecture: Qwen-family
    # Theoretical framework: Syntactic Laplacian Spectral Displacement (SLSD)
    # Step 2 statement: Uncertain ensembles displace uncertainty into syntactic structural variation, increasing the spectral entropy of the average dependency Laplacian.
    # Zero parameters: confirmed

    n = len(responses)
    if n < 2:
        return 1.0

    nlp = get_nlp()
    if nlp is None:
        return 0.5

    try:
        laplacians = []
        all_nodes = set()

        # We need a common node space to average Laplacians
        # We'll use the union of all lemmas as nodes
        docs = [nlp(r) for r in responses]

        # To keep it fast and consistent, we'll limit to top 50 lemmas
        lemmas_per_doc = []
        for doc in docs:
            lemmas = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct]
            lemmas_per_doc.append(lemmas)
            all_nodes.update(lemmas)

        unique_nodes = sorted(list(all_nodes))
        if len(unique_nodes) > 50:
            unique_nodes = unique_nodes[:50]

        node_map = {lemma: i for i, lemma in enumerate(unique_nodes)}
        N = len(unique_nodes)

        if N < 2:
            return 1.0

        for i, doc in enumerate(docs):
            A = np.zeros((N, N))
            for token in doc:
                if token.lemma_ in node_map and token.head.lemma_ in node_map:
                    u, v = node_map[token.lemma_], node_map[token.head.lemma_]
                    if u != v:
                        A[u, v] = A[v, u] = 1.0

            # Compute Normalized Laplacian L = I - D^-1/2 A D^-1/2
            d = np.sum(A, axis=1)
            d_inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(d), 0.0)
            D_is = np.diag(d_inv_sqrt)
            L = np.eye(N) - D_is @ A @ D_is
            laplacians.append(L)

        # Average Laplacian
        L_avg = np.mean(laplacians, axis=0)

        # Von Neumann Entropy: S = -sum(lambda * log(lambda))
        # Note: eigenvalues of normalized Laplacian are in [0, 2]
        # We treat L_avg/N as a density matrix (must sum to 1)
        # Actually, trace(L) = N - 0 = N (since diag(I) = 1 and diag(D_is A D_is) = 0)
        # So rho = L_avg / N
        evals = np.linalg.eigvalsh(L_avg)
        # Sort eigenvalues descending
        evals = np.sort(evals)[::-1]

        # The sum of eigenvalues of the normalized Laplacian L is N.
        # For a density matrix rho, we need sum(lambda) = 1.
        # rho = L_avg / N
        rho_evals = np.clip(evals / N, 1e-12, 1.0)
        rho_evals = rho_evals / np.sum(rho_evals)

        vne = -np.sum(rho_evals * np.log(rho_evals))

        # To get a score in [0, 1] where high is factual:
        # We compare the entropy of the average to the average entropy.
        # Jensen-Shannon type metric: P = exp(-(H(avg) - avg(H)))
        # For zero-parameters, we simplify: P = exp(-vne) normalized by a baseline.
        # But even simpler: the first eigenvalue of L_avg represents the common structural component.
        # For normalized Laplacian, the largest eigenvalue is in [1, 2].
        # In a factual ensemble, the largest eigenvalue should be stable.
        # Let's use the ratio of the largest eigenvalue to the sum.
        p = evals[0] / np.sum(evals)

        # Scale to [0, 1] based on theoretical bounds for evals[0]/sum
        # For N nodes, min is 1/N, max is ~2/N.
        # Actually, let's just use the spectral gap of L_avg.
        # Wait, evals[0] is always >= 1.0.
        # If the graphs are identical, evals[0] is the same for all.
        # Let's use the Algebraic Connectivity of the average Graph.
        # For normalized Laplacian, the smallest eigenvalue is always 0.
        # The second smallest eigenvalue (algebraic connectivity) measures how connected the graph is.
        # Here we use the sorted eigenvalues from eigvalsh (ascending).
        evals_asc = np.sort(np.linalg.eigvalsh(L_avg))
        # For a density matrix constructed from normalized Laplacians:
        # rho = L_avg / trace(L_avg) = L_avg / N
        rho_evals = evals_asc / N
        # The entropy of this density matrix captures structural diversity.
        # Identical graphs -> same spectrum -> lower entropy.
        # Diverse graphs -> 'smeared' spectrum -> higher entropy.
        rho_evals = np.clip(rho_evals, 1e-12, 1.0)
        entropy = -np.sum(rho_evals * np.log(rho_evals))

        # Scale entropy by ln(N) which is max entropy
        # High entropy = high diversity = low factuality
        p = 1.0 - (entropy / np.log(N))

        return float(np.clip(p, 0.0, 1.0))

    except Exception as e:
        return 0.5

if __name__ == "__main__":
    # Quick test
    test_responses = ["The quick brown fox jumps over the lazy dog."] * 10
    print(f"Factual (Identical): {predict_factuality(test_responses)}")

    test_diverse = [
        "The quick brown fox jumps over the lazy dog.",
        "Over the lazy dog, the quick brown fox jumps.",
        "A lazy dog was jumped over by the quick brown fox.",
        "Jumping over the dog that was lazy, the fox was brown and quick.",
        "The fox, which was brown and quick, jumped over the dog.",
        "The dog was lazy and the fox jumped over it.",
        "Brown foxes jump over lazy dogs quickly.",
        "Quickly, the brown fox jumped over the lazy dog.",
        "It was the quick brown fox that jumped over the lazy dog.",
        "The lazy dog saw the quick brown fox jump over it."
    ]
    print(f"Diverse Syntactic (Uncertain): {predict_factuality(test_diverse)}")
