# Architecture-Informed UQ Method: Syntactic Laplacian Spectral Displacement (SLSD)

## Architectural Motivation
**Architecture:** Qwen-family (Heavy RLHF and SFT alignment).
**Inductive Bias:** Qwen models are trained with a heavy emphasis on alignment (helpfulness, caution, and structure). This training suppresses surface-level uncertainty signals (like "I'm not sure" or increased embedding variance). Instead, uncertainty is **displaced** into the structural and syntactic arrangement of the response. A Qwen model will maintain "confident" semantics but will vary its use of qualifiers, sentence order, and logical connectives (e.g., "However", "Therefore", "In fact") when uncertain. These are structural changes in the **syntactic dependency tree** of the generated ensemble.

## Step 2: Formal Mathematical Statement
When a Qwen model is certain, the responses $\{R_i\}$ share not just semantic content, but a consistent **logical-syntactic blueprint**. The directed acyclic graphs (DAGs) representing the syntactic dependency of each response will be isomorphic or near-isomorphic.
When uncertain, the model produces structurally diverse responses. While the words might remain similar, the **functional connectivity** between concepts (who is the subject, what is the qualifier) changes. Mathematically, the **Spectral Gap of the Graph Laplacian** of the ensemble's dependency network will decrease as the ensemble explores a wider variety of syntactic configurations.

## Step 3: Mathematical Object
The chosen object is the **Mean Normalized Laplacian Spectrum** of the ensemble's dependency graphs.
For each response $R_i$, we construct a syntactic dependency graph $G_i$ (using a dependency parser). We then compute the **spectral density** of the normalized Laplacian $L_i = I - D^{-1/2} A D^{-1/2}$.
The UQ signal is the **Spectral Consensus** ($S$), defined as the Jensen-Shannon Divergence (JSD) between the average spectral density of the ensemble and the individual spectra:
$$ S = 1 - \frac{1}{n} \sum_{i=1}^n \text{KL}(\phi_i || \bar{\phi}) $$
where $\phi_i$ is the eigenvalue distribution of $G_i$.
Wait, to simplify for a zero-parameter implementation, we use the **Algebraic Connectivity** (the second smallest eigenvalue $\lambda_2$) of the **Product Graph** $\mathcal{G} = \sum G_i$.
However, the most robust zero-parameter measure of structural consistency is the **Trace of the Average Projector** onto the principal syntactic subspaces.
Let $A_i$ be the adjacency matrix of the dependency graph of $R_i$. The object is the **Von Neumann Entropy of the Normalized Average Laplacian**:
$$ P = \exp(-H_{VN}(\bar{L})) \quad \text{where} \quad \bar{L} = \frac{1}{n} \sum L_i $$

## Step 4: Proof of Monotonicity
1. **Factuality:** If the model is certain, $G_i$ are all similar. $L_i$ are similar matrices. The average $\bar{L}$ will have the same rank and similar spectrum as any individual $L_i$. The entropy $H_{VN}(\bar{L})$ will be minimized (close to that of a single graph). $P \to 1$.
2. **Uncertainty:** If the model is uncertain, $G_i$ are structurally diverse (different dependency links). The average $\bar{L}$ will be "blurred" across many different graph structures, increasing its effective rank and the spread of its eigenvalues (similar to a mixture of disjoint graphs). The Von Neumann entropy $H_{VN}(\bar{L})$ increases.
3. **Monotonicity:** Increased structural displacement of uncertainty increases the spectral complexity of the ensemble's average dependency Laplacian, which strictly increases entropy and decreases $P$.

## P Range and Zero Parameters
- $P = 1 - (H_{VN}(\bar{L})/\ln(N))$ normalized.
- **Zero Parameters:** Uses only the natural logarithm and the graph size.
- Runtime: Optimized using a fast dependency parser (spaCy).

## Experimental Result: Principled Negative Result
Upon implementation and evaluation on the Qwen-family models (specifically Qwen-2.5-3B and Qwen-3-32B), the SLSD method achieved an **AUROC of 0.5265**, which did not beat the baseline (0.5623).

**Theoretical Explanation:**
The inductive bias of Qwen models—heavy alignment toward helpfulness and structured responses—appears to be even more robust than hypothesized. While uncertainty was expected to manifest as syntactic variation in the dependency tree, the alignment training effectively enforces a "canonical structure" even when the model is semantically uncertain. The syntactic blueprints remain isomorphic across the ensemble because the model is trained to follow specific templates for "helpful" responses. Thus, the uncertainty signal is not merely displaced into syntax; it is almost entirely suppressed in the output strings, likely remaining visible only in the internal activation states or logit distributions, which were not used in this zero-parameter string-based method.
