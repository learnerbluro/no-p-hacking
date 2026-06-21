# Architecture-Informed UQ Method: Distillation Boundary Stable Rank (DBSR)

## Architectural Motivation
**Architecture:** Phi-family (Small dense model, knowledge-distilled).
**Inductive Bias:** Phi models are small but highly capable due to distillation from larger teacher models. Distillation compresses a vast distribution into a limited parameter budget, leading to "patchy" knowledge. When the model is uncertain, it cannot interpolate smoothly between knowledge states, producing responses that are locally coherent but belong to disjoint semantic subspaces across the ensemble. This manifests as an increase in the **effective dimensionality** of the response ensemble.

## Step 2: Formal Mathematical Statement
When a Phi model is certain, the ensemble of 10 responses $\{R_i\}$ is redundant and occupies a low-dimensional semantic manifold. The embedding matrix $E \in \mathbb{R}^{n \times d}$ will have its variance concentrated in a very small number of principal components.
When uncertain, the 10 responses are drawn from different "knowledge pockets" at the distillation boundary, making them more independent (less redundant). Mathematically, the **Stable Rank** of the embedding matrix $E$ will increase as the responses become less aligned. The Stable Rank is a robust, zero-parameter measure of effective dimensionality that is less sensitive to noise than the standard algebraic rank.

## Step 3: Mathematical Object
The chosen object is the **Stable Rank** of the response embedding matrix $E$.
Let $\sigma_1, \dots, \sigma_k$ be the singular values of $E$. The Stable Rank is defined as:
$$ sr(E) = \frac{\|E\|_F^2}{\|E\|_2^2} = \frac{\sum \sigma_i^2}{\sigma_{max}^2} $$
where $\|E\|_F$ is the Frobenius norm and $\|E\|_2$ is the spectral norm (largest singular value).
The Stable Rank is always in the range $[1, n]$.
To normalize this into a factuality probability $P \in [0,1]$ without parameters:
$$ P = \frac{n - sr(E)}{n - 1} $$

## Step 4: Proof of Monotonicity
1. **Factuality:** If the model is certain, responses are nearly identical. $E \approx \mathbf{v}\mathbf{1}^T$. $E$ has only one non-zero singular value $\sigma_1$. Then $sr(E) = \sigma_1^2 / \sigma_1^2 = 1$. This gives $P = (n-1)/(n-1) = 1$.
2. **Uncertainty:** If the model is uncertain, responses are disjoint/orthogonal. For $n$ orthogonal unit vectors, all singular values $\sigma_i = 1$. Then $\sum \sigma_i^2 = n$ and $\sigma_{max}^2 = 1$. Thus $sr(E) = n$. This gives $P = (n-n)/(n-1) = 0$.
3. **Monotonicity:** Increased "patchiness" and independence in the ensemble strictly increases the spread of singular values, increasing the Stable Rank and decreasing $P$.

## P Range and Zero Parameters
- $P = \frac{n - sr(E)}{n - 1} \in [0, 1]$ since $1 \le sr(E) \le n$.
- **Zero Parameters:** Uses only the ensemble size $n$ and the analytically derived formula for Stable Rank. No magic constants or log-determinants are used.
