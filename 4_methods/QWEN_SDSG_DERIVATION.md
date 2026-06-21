# Method: Qwen - Syntactic Dependency Spectral Gap (SDSG)

## Architectural Motivation
Qwen models are heavily RLHF and SFT aligned toward helpfulness and caution. This alignment training suppresses surface-level uncertainty signals (like "I am not sure" or high semantic variance in embeddings), as the model is incentivized to produce well-structured, confident-sounding prose regardless of its internal certainty. However, the uncertainty is displaced into the **syntactic dependency structure** of the responses. In a certain state, the model follows a singular logical and syntactic "template" for the fact. Under uncertainty, while the surface embeddings remain similar, the syntactic choices (e.g., modifier placement, clause ordering, dependency patterns) vary as the model "stumbles" through different ways to structure its plausible but uncertain output.

## Formal Mathematical Statement (Step 2)
Let $G_i = (V_i, E_i)$ be the syntactic dependency graph of response $r_i$. Under certainty, the ensemble of graphs $\{G_1, \dots, G_{10}\}$ share a dominant common structure, resulting in a large **spectral gap** in the Laplacian of their union graph. Under uncertainty, the displaced variance creates a disjointed dependency union with multiple competing structural "islands," causing the spectral gap of the union graph's Laplacian to collapse.

## Mathematical Object (Step 3)
The chosen object is the **Syntactic Dependency Spectral Gap (SDSG)**.
1. For each response $r_i$, build its syntactic dependency graph using a dependency parser.
2. Construct the **Union Syntactic Graph** $\mathcal{G}$ where an edge exists between two dependency types (e.g., `nsubj`, `dobj`) if they appear in any response, weighted by their frequency across the ensemble.
3. Compute the normalized Laplacian $L$ of $\mathcal{G}$.
4. The factuality score $P$ is the **spectral gap** $\Delta \lambda = \lambda_n - \lambda_{n-1}$ of the Laplacian, where $\lambda_n$ is the largest eigenvalue. To ensure $P \in [0,1]$, we use $P = \frac{\lambda_n - \lambda_{n-1}}{\lambda_n}$.

## Proof of Monotonicity (Step 4)
Consider an ensemble where all responses share identical syntactic dependencies. The union graph $\mathcal{G}$ is isomorphic to the individual graphs, exhibiting strong connectivity and a clear structural "backbone," resulting in a high spectral gap (as $\lambda_{n-1}$ is small relative to $\lambda_n$ in well-connected graphs).
Under uncertainty, the model produces divergent syntactic structures. The union graph $\mathcal{G}$ becomes a superposition of disparate dependency paths, increasing the density and "structural noise" of the graph. This "blurring" of the syntactic backbone pushes $\lambda_{n-1}$ toward $\lambda_n$, collapsing the spectral gap. Thus, $P$ is monotone with respect to the syntactic coherence of the ensemble, which serves as a proxy for factuality in RLHF-aligned models.

## Zero-Parameter Confirmation
- The dependency parsing is a fixed property of the language model (spaCy `en_core_web_sm`).
- The spectral gap is a fundamental property of graph theory.
- No tunable weights or scaling factors are used.
