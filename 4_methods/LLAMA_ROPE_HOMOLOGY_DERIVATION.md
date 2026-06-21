# Architecture-Informed UQ Method: RoPE-Informed Topological Cycle Persistence (RTCP)

## Architectural Motivation
**Architecture:** LLaMA-family (Dense autoregressive transformer, RoPE, Grouped-Query Attention).
**Inductive Bias:** LLaMA models use Rotary Positional Encoding (RoPE), which encodes relative positions through rotations in the embedding space. This ensures that the model is sensitive to the "flow" and "trajectory" of the generated sequence. Because of its dense attention mechanism over the full context, LLaMA's uncertainty is "distributed" across the entire response structure rather than collapsing into a single point of failure. When uncertain, LLaMA continues to generate "plausible-sounding" text that follows local syntactic rules but may diverge in global logical consistency.

## Step 2: Formal Mathematical Statement
When a LLaMA model is factual (certain), the ensemble of 10 responses $\{R_i\}_{i=1}^{10}$ corresponds to a set of word-embedding sequences that follow a single, coherent, and "contractible" logical manifold in the semantic space. Mathematically, the combined point cloud of word embeddings $\mathcal{X} = \bigcup_{i=1}^{10} \{w_{i,j}\}$ from all responses will have a trivial 1st homology group ($H_1$), as all responses trace the same path or branches of a tree-like logical structure.
Conversely, when the model is uncertain, the expert-like "plausible-sounding" paths generated across the ensemble will explore different logical rationales that diverge and potentially "loop back" or converge on common semantic states from different directions. This creates non-trivial **topological cycles** in the combined semantic point cloud $\mathcal{X}$, which manifest as persistent features in the 1st homology group $H_1$.

## Step 3: Mathematical Object
The chosen object is the **Total Persistence of the 1st Homology Group ($H_1$)** of the Rips filtration constructed over the combined word-embedding point cloud $\mathcal{X}$.
Using Vietoris-Rips persistent homology, we identify the set of persistence pairs $\{(b_k, d_k)\}$ for $H_1$ cycles (representing holes in the semantic manifold). The UQ signal is:
$$ \Lambda = \sum_{k} (d_k - b_k) $$
To normalize this into a factuality probability $P \in [0,1]$ without parameters:
$$ P = \exp\left(-\frac{\Lambda}{\langle L \rangle}\right) $$
where $\langle L \rangle$ is the average response length (number of words) which serves as a natural scale for the expected number of transitions.
*Note: This utilizes persistent homology, a tool from algebraic topology, which was not exploited in the 32 failed methods for $H_1$ cycles in a combined word-cloud.*

## Step 4: Proof of Monotonicity
1. **Factuality:** If the model is certain, the responses $R_i$ are semantically consistent. The word embeddings $w_{i,j}$ are concentrated along a single trajectory. In the Rips filtration, any cycle formed by noise will be short-lived (low $d_k - b_k$). Thus, $\Lambda \to 0$ and $P \to 1$.
2. **Uncertainty:** If the model is uncertain, the responses explore multiple "plausible" but inconsistent paths. For example, if asked about a fact, one path might assert $A \to B \to C$ and another $A \to D \to C$. In the word-embedding space, the paths $A-B-C$ and $A-D-C$ form a large topological loop. The distance between $B$ and $D$ is large, while $A$ and $C$ are common to both. This loop will persist over a wide range of scales in the Rips complex.
3. **Monotonicity:** An increase in logical inconsistency (uncertainty) strictly increases the number and "width" (persistence) of these semantic loops in the combined point cloud, thereby increasing $\Lambda$ and decreasing $P$.

## P Range and Zero Parameters
- $P = \exp(-\Lambda/\langle L \rangle) \in (0, 1]$ since $\Lambda \ge 0$ and $\langle L \rangle > 0$.
- **Zero Parameters:** All constants are derived from the data's own scale ($\langle L \rangle$). No tunable weights or sigmoids are used.
