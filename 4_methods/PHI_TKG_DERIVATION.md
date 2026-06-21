# Method: Phi - Topological Knowledge Gap (TKG)

## Architectural Motivation
Small dense models like the Phi family are often distilled from much larger teachers. Distillation compresses a vast knowledge manifold into a limited parameter budget. While the small model can interpolate locally between high-probability knowledge points, the distillation process inevitably leaves "holes" or "gaps" in the knowledge manifold—regions where the student cannot smoothly replicate the teacher's distribution. Under uncertainty, the ensemble's semantics don't just disperse; they "fall into" these distillation boundaries. A full-size model might show a smooth semantic spread, but a distilled model's ensemble will exhibit local coherence but global "voids" or inconsistent loops in the semantic point cloud as it fails to bridge these gaps.

## Formal Mathematical Statement (Step 2)
Let $X = \{v_1, \dots, v_{10}\} \subset \mathbb{R}^d$ be the point cloud of response embeddings. In a certain model, $X$ forms a tight, contractible cluster with no significant topological features. In an uncertain distilled model, $X$ disperses around the "knowledge gaps," forming non-trivial topological structures. Specifically, the **1-dimensional homology group** $H_1$ of the Vietoris-Rips filtration of $X$ will contain persistent cycles (loops) that represent the model's inability to interpolate across the distilled boundary.

## Mathematical Object (Step 3)
The chosen object is the **Persistent $H_1$ Intensity (TKG)**.
1. Construct the Vietoris-Rips filtration of the embedding point cloud $X$.
2. Compute the persistent homology of dimension 1.
3. Sum the "lifetimes" (birth-death difference) of all persistent cycles in $H_1$:
$$L_{H1} = \sum_{(b, d) \in \text{dgms}[1]} (d - b)$$
4. The factuality score $P$ is:
$$P = \exp(-L_{H1})$$
Where $L_{H1} = 0$ for a contractible cluster (highest factuality).

## Proof of Monotonicity (Step 4)
If a model is factual, its responses are semantically identical, making the point cloud a single point (or a very tight cluster). In the Vietoris-Rips filtration, all points merge at a very small radius, and no 1-dimensional cycles (loops) are formed. Thus $L_{H1} \approx 0$ and $P \to 1$.
Under uncertainty, if the response embeddings form a loop (e.g., $v_1 \approx v_2, v_2 \approx v_3, \dots, v_n \approx v_1$ but no central point is covered), $L_{H1}$ becomes large. Since $L_{H1}$ measures the presence and persistence of semantic "voids" in the ensemble, and these voids are a direct consequence of the distillation boundary under uncertainty, $P = \exp(-L_{H1})$ is a monotone decreasing function of topological discordance, and thus a monotone proxy for factuality.

## Zero-Parameter Confirmation
- Persistence is computed using the standard Vietoris-Rips algorithm.
- $\exp(-x)$ is a universal decay function.
- No tunable parameters, epsilon-thresholds, or scaling factors are used.
