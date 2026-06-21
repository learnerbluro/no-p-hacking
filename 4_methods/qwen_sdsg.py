import spacy
import networkx as nx
import numpy as np
from typing import List

# Load spaCy model globally to save time
try:
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer", "textcat"])
except:
    # Handle if not downloaded (though it should be)
    nlp = None

def predict_factuality(responses: List[str]) -> float:
    """
    Architecture: Qwen
    Theoretical framework: Spectral Graph Theory (Syntactic Dependency)
    Step 2 statement: RLHF alignment displaces uncertainty into syntactic structural choices, causing the spectral gap of the union dependency graph to collapse.
    Zero parameters: confirmed
    """
    if not nlp or len(responses) < 2:
        return 0.5

    # Build a union graph of dependencies
    # We look at the relationships between POS tags or dependency labels
    # to keep the graph size manageable and focused on structure
    G = nx.Graph()

    for resp in responses:
        doc = nlp(resp)
        for token in doc:
            u = token.dep_
            v = token.head.dep_
            if u == v: continue # skip self-loops at root

            if G.has_edge(u, v):
                G[u][v]['weight'] += 1.0
            else:
                G.add_edge(u, v, weight=1.0)

    if G.number_of_nodes() < 2:
        return 1.0

    # Compute normalized Laplacian eigenvalues
    try:
        # Using normalized_laplacian_spectrum for stability
        # It's in [0, 2]
        evals = nx.normalized_laplacian_spectrum(G)
        evals = np.sort(evals)

        # Spectral gap of the normalized Laplacian
        # Usually lambda_2 (Fiedler value) measures connectivity
        # But we use gap from max to n-1 to capture structural "blurring"
        gap = evals[-1] - evals[-2]

        # P = gap / lambda_max. Since lambda_max <= 2.
        P = gap / evals[-1] if evals[-1] > 1e-9 else 0.0

        return float(np.clip(P, 0.0, 1.0))
    except:
        return 0.5
