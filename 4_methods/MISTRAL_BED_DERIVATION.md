# Method: Mistral - Bures Expert Dispersion (BED)

## Architectural Motivation
The Mistral and Mixtral families utilize **Sparse Mixture-of-Experts (MoE)** and **Sliding Window Attention**. MoE routing creates discrete, non-overlapping activation paths. In a well-aligned and certain state, the router consistently selects experts that specialize in the relevant knowledge domain across all responses in an ensemble. However, when the model is uncertain, the routing logic becomes unstable, potentially invoking different experts or expert combinations for the same prompt across different generation runs. This results in the ensemble dispersing into disjoint quantum-like "pure states" in the semantic Hilbert space.

## Formal Mathematical Statement (Step 2)
Let each response $r_i$ in the ensemble be represented by a unit vector $\hat{v}_i$ on the semantic hypersphere. Under certainty, the routing paths converge, and the vectors $\{\hat{v}_1, \dots, \hat{v}_{10}\}$ are nearly collinear. Under uncertainty, expert switching causes the semantic vectors to diverge toward orthogonal regions. The distance between these states is captured by the **Bures Distance** between the pure state projections.

## Mathematical Object (Step 3)
The chosen object is the **Mean Bures Expert Dispersion (BED)**. The Bures distance between two unit vectors (pure states) $u, v$ is:
$$d_{B}(u, v) = \sqrt{2 - 2|\langle u, v \rangle|}$$
The factuality score $P$ is:
$$P = \exp\left( - \frac{1}{\binom{n}{2}} \sum_{i<j} d_{B}(\hat{v}_i, \hat{v}_j) \right)$$
where $n=10$. This measures the mean dispersion of the ensemble on the Bures manifold.

## Proof of Monotonicity (Step 4)
Consider a factual prompt where the model's expert routing is stable. The resulting responses $\{r_i\}$ are semantically near-identical, so $|\langle \hat{v}_i, \hat{v}_j \rangle| \approx 1$. Thus $d_{B} \to 0$ and $P \to 1$.
Under uncertainty, expert switching introduces semantic divergence. In the limit of complete disagreement (orthogonality), $|\langle \hat{v}_i, \hat{v}_j \rangle| = 0$, maximizing $d_B$ at $\sqrt{2}$. As $d_{B}$ increases monotonically with the divergence of the expert-mediated vectors, $P = \exp(-d_{B})$ is a monotone decreasing function of ensemble discordance, and thus a monotone increasing function of factuality.

## Zero-Parameter Confirmation
- $n$: Ensemble size (10).
- $\exp(-x)$ and $\sqrt{2}$ are universal constants.
- No tunable hyperparameters.
