---
course: Machine Learning
semester: Spring 2026
lecturer: Volker Roth
institution: University of Basel
document: Chapter 7 — Support Vector Machines and Kernels
slides: 27
topics:
  - Large-margin classifiers and the link to capacity control
  - Hard-margin SVM (linearly separable case)
  - Soft-margin SVM with slack variables
  - Hinge loss as regularized empirical loss minimization
  - Comparison of SVM and logistic regression losses
  - Lagrangian formulation, dual problem, support vectors
  - KKT conditions, Slater's condition, strong duality, saddle points
  - Kernel functions (RBF / Gaussian, polynomial)
  - Mercer's theorem and feature-space interpretation
  - Document kernels (cosine similarity, TF-IDF)
  - String kernels and bag-of-characters
  - The kernel trick (kernel ridge regression, kernelized SVM)
  - Bioinformatics applications: diffusion kernels, alignment kernels
  - Kernel combinations and data fusion
references:
  - Shawe-Taylor and Cristianini (2004), Kernel Methods for Pattern Analysis
  - Watkins (2000), alignment kernels via Pair HMMs
  - Kondor and Lafferty (2002), diffusion kernels on graphs
  - Durbin, Eddy, Krogh, Mitchison. Biological Sequence Analysis. Cambridge.
  - Lodish et al. (2000), Globin Family Tree figure
  - Saddle-point figure by Nicoguaro, CC BY 3.0, <https://commons.wikimedia.org/w/index.php?curid=20570051>
---

## Slide 1: Title

Machine Learning — Volker Roth, Department of Mathematics & Computer Science, University of Basel.

## Slide 2: Chapter 7 — Support Vector Machines and Kernels

Recall the generalization bound from earlier chapters:

$$
R[f_n] \;\leq\; R_{\text{emp}}[f_n] \;+\; \sqrt{\frac{a}{n}\left(\operatorname{capacity}(\mathcal{H}) + \ln\frac{b}{\delta}\right)}.
$$

→ Minimizing $\operatorname{capacity}(\mathcal{H})$ corresponds to maximizing the margin.

→ **Large-margin classifiers.**

## Slide 3: SVMs

When the training examples are **linearly separable** we can maximize the margin by minimizing the regularization term

$$
\|\mathbf{w}\|^2/2 \;=\; \sum_{i=1}^d w_i^2/2
$$

subject to the **classification constraints**

$$
y_i[\mathbf{x}_i^{t}\mathbf{w}] - 1 \;\geq\; 0, \quad i = 1,\dots,n.
$$

The solution is defined only on the basis of a subset of examples, the **support vectors**.

*[Figure: 2D scatter of two classes (×'s on the lower-left, ○'s on the upper-right) with a separating line through the middle and two parallel dashed margin lines. The weight vector $\mathbf{w}$ is drawn as a magenta arrow perpendicular to the boundary. A green double-arrow on the right marks the margin width between the boundary and the dashed line through the closest ○. Conveys: the separator is parameterized by $\mathbf{w}$; only the points sitting on the dashed margins (the support vectors) determine the solution.]*

## Slide 4: SVMs — nonseparable case

Modify the optimization slightly by adding a **penalty for violating the classification constraints**:

$$
\text{minimize}\quad \|\mathbf{w}\|^2/2 \;+\; C\sum_{i=1}^n \xi_i
$$

subject to **relaxed constraints**

$$
y_i[\mathbf{x}_i^{t}\mathbf{w}] - 1 + \xi_i \;\geq\; 0, \quad i = 1,\dots,n.
$$

The $\xi_i \geq 0$ are called **slack variables**.

*[Figure: same 2D scatter as Slide 3 but now with a few × points on the ○ side of the boundary and vice versa. Green arrows show how far each violator sits inside or past the wrong margin — these distances are the slack values $\xi_i$. Conveys: $C$ trades off margin width against total slack.]*

## Slide 5: SVMs — nonseparable case (cont'd)

We can also write the SVM optimization problem more compactly as

$$
C \sum_{i=1}^n \underbrace{(1 - y_i[\mathbf{x}_i^{t}\mathbf{w}])_+}_{\xi_i} \;+\; \|\mathbf{w}\|^2/2,
$$

where $(z)_+ = z$ if $z \geq 0$ and zero otherwise.

This is equivalent to **regularized empirical loss minimization**

$$
\underbrace{\frac{1}{n}\sum_{i=1}^n (1 - y_i[\mathbf{x}_i^{t}\mathbf{w}])_+}_{R_{\text{emp}}} \;+\; \lambda \|\mathbf{w}\|^2,
$$

where $\lambda = 1/(2nC)$ is the regularization parameter.

## Slide 6: SVMs and LOGREG

Viewed from regularized empirical loss minimization, SVM and logistic regression appear quite similar:

$$
\begin{aligned}
\text{SVM:} \quad & \frac{1}{n}\sum_{i=1}^n (1 - y_i[\mathbf{x}_i^{t}\mathbf{w}])_+ + \lambda\|\mathbf{w}\|^2, \\[4pt]
\text{LOGREG:} \quad & \frac{1}{n}\sum_{i=1}^n -\log \underbrace{\sigma(y_i[\mathbf{x}_i^{t}\mathbf{w}])}_{P(y_i\mid \mathbf{x}_i, \mathbf{w})} + \lambda\|\mathbf{w}\|^2,
\end{aligned}
$$

where $\sigma(z) = (1 + e^{-z})^{-1}$ is the logistic function.

## Slide 7: SVMs and LOGREG (cont'd)

The difference comes from how we penalize errors:

$$
\text{Both:} \quad \frac{1}{n}\sum_{i=1}^n \operatorname{Loss}(\underbrace{y_i[\mathbf{x}_i^{t}\mathbf{w}]}_{z}) + \lambda\|\mathbf{w}\|^2,
$$

with

- **SVM:** $\operatorname{Loss}(z) = (1 - z)_+$ (hinge loss)
- **LOGREG:** $\operatorname{Loss}(z) = \log(1 + \exp(-z))$

*[Figure: loss curves on the axis $z = y\,\mathbf{x}^t\mathbf{w} \in [-3, 3]$, vertical range roughly $[0, 3]$. Hinge loss (blue): straight line $1-z$ for $z \le 1$, flat at zero for $z \ge 1$ — kink at $z=1$. Logistic loss (red): smooth, strictly decreasing, asymptotes to $0$ as $z \to \infty$ and to $-z$ as $z \to -\infty$. The two curves cross near $z \approx 0.5$. Takeaway: hinge loss penalizes nothing once you are past the margin ($z\ge 1$), while logistic loss never quite reaches zero — confident-and-correct points still have small influence on LOGREG.]*

## Slide 8: SVMs — solution, Lagrange multipliers

Back to the separable case: how do we solve

$$
\min_{\mathbf{w}}\; \|\mathbf{w}\|^2/2 \quad \text{s.t.} \quad y_i[\mathbf{x}_i^{t}\mathbf{w}] - 1 \geq 0,\; i=1,\dots,n?
$$

Represent the constraints as individual loss terms:

$$
\sup_{\alpha_i \geq 0}\, \alpha_i(1 - y_i[\mathbf{x}_i^{t}\mathbf{w}]) \;=\; \begin{cases} 0, & \text{if } y_i[\mathbf{x}_i^{t}\mathbf{w}] - 1 \geq 0, \\ \infty, & \text{otherwise.} \end{cases}
$$

Rewrite the minimization problem:

$$
\begin{aligned}
&\min_{\mathbf{w}}\; \|\mathbf{w}\|^2/2 + \sum_{i=1}^n \sup_{\alpha_i \geq 0} \alpha_i(1 - y_i[\mathbf{x}_i^{t}\mathbf{w}]) \\
=\;&\min_{\mathbf{w}}\; \sup_{\alpha_i \geq 0}\left( \|\mathbf{w}\|^2/2 + \sum_{i=1}^n \alpha_i(1 - y_i[\mathbf{x}_i^{t}\mathbf{w}]) \right).
\end{aligned}
$$

## Slide 9: SVMs — solution, Lagrange multipliers (cont'd)

Swap maximization and minimization (technically this requires that the problem is convex and feasible → **Slater's condition**):

$$
\begin{aligned}
&\min_{\mathbf{w}} \left[\sup_{\alpha_i \geq 0}\left(\|\mathbf{w}\|^2/2 + \sum_{i=1}^n \alpha_i(1 - y_i[\mathbf{x}_i^{t}\mathbf{w}])\right)\right] \\
=\;&\max_{\alpha_i \geq 0}\left[\min_{\mathbf{w}}\underbrace{\left(\|\mathbf{w}\|^2/2 + \sum_{i=1}^n \alpha_i(1 - y_i[\mathbf{x}_i^{t}\mathbf{w}])\right)}_{J(\mathbf{w};\boldsymbol{\alpha})}\right].
\end{aligned}
$$

We have to minimize $J(\mathbf{w};\boldsymbol{\alpha})$ over parameters $\mathbf{w}$ for fixed **Lagrange multipliers** $\alpha_i \geq 0$.

Simple, because $J(\mathbf{w})$ is convex → set derivative to zero → only one stationary point → global minimum.

## Slide 10: SVMs — solution, Lagrange multipliers (cont'd)

Find the optimal $\mathbf{w}$ by setting the derivatives to zero:

$$
\frac{\partial}{\partial \mathbf{w}} J(\mathbf{w};\boldsymbol{\alpha}) \;=\; \mathbf{w} - \sum_i \alpha_i y_i \mathbf{x}_i \;=\; 0 \;\Rightarrow\; \hat{\mathbf{w}} = \sum_i \alpha_i y_i \mathbf{x}_i.
$$

Substitute the solution back into the objective and (after some re-arrangement) get:

$$
\begin{aligned}
&\max_{\alpha_i \geq 0}\, \min_{\mathbf{w}}\left(\|\mathbf{w}\|^2/2 + \sum_{i=1}^n \alpha_i(1 - y_i[\mathbf{x}_i^{t}\mathbf{w}])\right) \\
=\;&\max_{\alpha_i \geq 0}\left( \|\hat{\mathbf{w}}\|^2/2 + \sum_{i=1}^n \alpha_i(1 - y_i[\mathbf{x}_i^{t}\hat{\mathbf{w}}]) \right) \\
=\;&\max_{\alpha_i \geq 0}\left( \sum_{i=1}^n \alpha_i - \frac{1}{2}\sum_{i,j=1}^n y_i y_j \alpha_i \alpha_j \mathbf{x}_i^{t}\mathbf{x}_j \right).
\end{aligned}
$$

## Slide 11: SVMs — summary

Find optimal Lagrange multipliers $\hat{\alpha}_i$ by maximizing

$$
\sum_{i=1}^n \alpha_i - \frac{1}{2}\sum_{i,j=1}^n y_i y_j \alpha_i \alpha_j \mathbf{x}_i^{t}\mathbf{x}_j \quad \text{subject to } \alpha_i \geq 0.
$$

- Only $\hat{\alpha}_i$'s corresponding to **support vectors** will be non-zero.
- Make **predictions** on any new example $\mathbf{x}$ according to:

$$
\operatorname{sign}(\mathbf{x}^{t}\hat{\mathbf{w}}) \;=\; \operatorname{sign}\!\left(\mathbf{x}^{t}\sum_{i=1}^n \hat{\alpha}_i y_i \mathbf{x}_i\right) \;=\; \operatorname{sign}\!\left(\sum_{i \in SV} \hat{\alpha}_i y_i\, \mathbf{x}^{t}\mathbf{x}_i\right).
$$

> **Observation:** dependency on input vectors only via **dot products**.

Later we will introduce the **kernel trick** for efficiently computing these dot products in implicitly defined feature spaces.

## Slide 12: SVMs — formal derivation

**Definition (Convex optimization problem).** An optimization problem

$$
\begin{aligned}
\text{minimize} \quad & f(\mathbf{x}) \\
\text{subject to} \quad & g_i(\mathbf{x}) \leq 0, \quad i = 1,\dots,m
\end{aligned}
$$

is convex if the functions $f, g_1, \dots, g_m : \mathbb{R}^n \to \mathbb{R}$ are convex.

**Definition (Lagrangian function).**

$$
\mathcal{L}(\mathbf{x}, \lambda_0, \dots, \lambda_m) \;=\; \lambda_0 f(\mathbf{x}) + \lambda_1 g_1(\mathbf{x}) + \dots + \lambda_m g_m(\mathbf{x}).
$$

**Theorem (Karush–Kuhn–Tucker conditions).** For each point $\hat{\mathbf{x}}$ that minimizes $f$, there exist real numbers $\lambda_0, \dots, \lambda_m$, called **Lagrange multipliers**, that simultaneously satisfy:

1. $\hat{\mathbf{x}}$ minimizes $\mathcal{L}(\mathbf{x}, \lambda_0, \lambda_1, \dots, \lambda_m)$.
2. $\lambda_0 \geq 0,\; \lambda_1 \geq 0,\; \dots,\; \lambda_m \geq 0$, with at least one $\lambda_k > 0$.
3. **Complementary slackness:** $g_i(\hat{\mathbf{x}}) < 0 \;\Rightarrow\; \lambda_i = 0$, for $1 \leq i \leq m$.

## Slide 13: SVMs — formal derivation (cont'd)

**Slater's condition:** if there exists a **strictly feasible point** $\mathbf{z}$ satisfying $g_1(\mathbf{z}) < 0, \dots, g_m(\mathbf{z}) < 0$, then one can set $\lambda_0 = 1$.

Assume Slater's condition holds. Minimizing the supremum $\mathcal{L}^*(\mathbf{x}) = \sup_{\boldsymbol{\lambda}\geq 0} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda})$ is the **primal problem P:**

$$
\hat{\mathbf{x}} \;=\; \arg\min_{\mathbf{x}} \mathcal{L}^*(\mathbf{x}).
$$

Note that

$$
\mathcal{L}^*(\mathbf{x}) \;=\; \sup_{\boldsymbol{\lambda}\geq 0}\!\left( f(\mathbf{x}) + \sum_{i=1}^m \lambda_i g_i(\mathbf{x}) \right) \;=\; \begin{cases} f(\mathbf{x}), & \text{if } g_i(\mathbf{x}) \leq 0\;\forall i, \\ \infty, & \text{else.} \end{cases}
$$

> **Minimizing $\mathcal{L}^*(\mathbf{x})$ is equivalent to minimizing $f(\mathbf{x})$.**

The maximizer of the **dual problem D** is

$$
\hat{\boldsymbol{\lambda}} \;=\; \arg\max_{\boldsymbol{\lambda}}\, \mathcal{L}_*(\boldsymbol{\lambda}), \quad \text{where } \mathcal{L}_*(\boldsymbol{\lambda}) = \inf_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}).
$$

## Slide 14: SVMs — formal derivation (cont'd)

The non-negative number $\min(P) - \max(D)$ is the **duality gap**.

> **Convexity and Slater's condition imply strong duality:**
> 1. The optimal solution $(\hat{\mathbf{x}}, \hat{\boldsymbol{\lambda}})$ is a saddle point of $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda})$.
> 2. The duality gap is zero.

**Discussion:** for any real function $f(a, b)$,

$$
\min_a \left[\max_b f(a, b)\right] \;\geq\; \max_b \left[\min_a f(a, b)\right].
$$

Equality → saddle value exists.

*[Figure: 3D surface plot of a saddle, $z = a^2 - b^2$ shape, over $[-1,1]^2$. A red dot marks the saddle point at the origin where the surface is simultaneously a min along one axis and a max along the orthogonal axis. Conveys: at the saddle the order of $\min$ and $\max$ can be exchanged; this is exactly what strong duality guarantees for the SVM Lagrangian. Source: Nicoguaro, Wikimedia, CC BY 3.0.]*

## Slide 15: Kernel functions

A **kernel function** is a real-valued function of two arguments,

$$
k(\mathbf{x}, \mathbf{x}') \in \mathbb{R}, \quad \text{for } \mathbf{x}, \mathbf{x}' \in \mathcal{X}.
$$

- Typically the function is **symmetric**, and sometimes non-negative.
- In the latter case, it might be interpreted as a measure of similarity.

**Example (isotropic Gaussian kernel).**

$$
k(\mathbf{x}, \mathbf{x}') \;=\; \exp\!\left(-\frac{\|\mathbf{x} - \mathbf{x}'\|^2}{2\sigma^2}\right).
$$

Here, $\sigma^2$ is the **bandwidth**. This is an example of a **radial basis function (RBF) kernel** (only a function of $\|\mathbf{x} - \mathbf{x}'\|^2$).

## Slide 16: Mercer kernels

**Definition (Mercer kernel).** A symmetric kernel is a Mercer kernel iff the **Gram matrix**

$$
K = \begin{pmatrix} k(\mathbf{x}_1, \mathbf{x}_1) & \dots & k(\mathbf{x}_1, \mathbf{x}_n) \\ \vdots & & \vdots \\ k(\mathbf{x}_n, \mathbf{x}_1) & \dots & k(\mathbf{x}_n, \mathbf{x}_n) \end{pmatrix}
$$

is **positive semidefinite** for any set of inputs $\{\mathbf{x}_1, \dots, \mathbf{x}_n\}$.

**Theorem (Mercer's theorem).** Eigenvector decomposition

$$
K \;=\; V \Lambda V^{t} \;=\; (V\Lambda^{1/2})(V\Lambda^{1/2})^{t} \;=:\; \Phi \Phi^{t}.
$$

Eigenvectors are the columns of $V$. Eigenvalues are the entries of the diagonal matrix $\Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$. Note that $\lambda_i \in \mathbb{R}$ and $\lambda_i \geq 0$.

Define $\boldsymbol{\phi}(\mathbf{x}_i)^{t}$ as the $i$-th row of $\Phi = V_{[i\bullet]}\Lambda^{1/2}$:

$$
k(\mathbf{x}_i, \mathbf{x}_{i'}) \;=\; \boldsymbol{\phi}(\mathbf{x}_i)^{t}\, \boldsymbol{\phi}(\mathbf{x}_{i'}).
$$

> Entries of $K$ are **inner products of feature vectors** implicitly defined by the eigenvectors $V$.

## Slide 17: Mercer kernels (cont'd)

If the kernel is Mercer, then there exists $\boldsymbol{\phi}: \mathbf{x} \to \mathbb{R}^d$ such that

$$
k(\mathbf{x}, \mathbf{x}') \;=\; \boldsymbol{\phi}(\mathbf{x})^{t}\, \boldsymbol{\phi}(\mathbf{x}'),
$$

where $\boldsymbol{\phi}$ depends on the eigenfunctions of $k$ ($d$ might be infinite).

**Example (polynomial kernel).**

$$
k(\mathbf{x}, \mathbf{x}') \;=\; (1 + \mathbf{x}^{t}\mathbf{x}')^{m}.
$$

The corresponding feature vector contains terms up to degree $m$.

For $m = 2$, $\mathbf{x} \in \mathbb{R}^2$:

$$
(1 + \mathbf{x}^{t}\mathbf{x}')^{2} \;=\; 1 + 2 x_1 x_1' + 2 x_2 x_2' + (x_1 x_1')^2 + (x_2 x_2')^2 + 2 x_1 x_1' x_2 x_2'.
$$

Thus,

$$
\boldsymbol{\phi}(\mathbf{x}) \;=\; [1,\; \sqrt{2}\, x_1,\; \sqrt{2}\, x_2,\; x_1^2,\; x_2^2,\; \sqrt{2}\, x_1 x_2]^{t}.
$$

Equivalent to working in a 6-dim feature space.

**Gaussian kernel:** feature map lives in an infinite-dimensional space.

## Slide 18: Kernels for documents

In document classification or retrieval, we want to compare two documents, $\mathbf{x}_i$ and $\mathbf{x}_{i'}$.

**Bag-of-words representation:** $x_{ij}$ is the number of times word $j$ occurs in document $i$.

One possible choice: **cosine similarity:**

$$
k(\mathbf{x}_i, \mathbf{x}_{i'}) \;=\; \frac{\mathbf{x}_i^{t}\mathbf{x}_{i'}}{\|\mathbf{x}_i\|\,\|\mathbf{x}_{i'}\|} \;=:\; \boldsymbol{\phi}(\mathbf{x}_i)^{t}\boldsymbol{\phi}(\mathbf{x}_{i'}).
$$

Problems:

- Popular words (like "the" or "and") are not discriminative → remove these **stop words**.
- Bias: once a word is used in a document, it is very likely to be **used again**.

Solution: replace word counts with a "normalized" representation.

## Slide 19: Kernels for documents (cont'd)

**TF-IDF** ("term frequency – inverse document frequency"):

**Term frequency** is the log-transform of the count:

$$
\operatorname{tf}(x_{ij}) \;=\; \log(1 + x_{ij}).
$$

**Inverse document frequency:**

$$
\operatorname{idf}(j) \;=\; \log \frac{\#(\text{documents})}{\#(\text{documents containing term } j)} \;=\; \log\frac{1}{\hat{p}_j}.
$$

→ Shannon information content: **idf is a measure of how much information a word provides.**

Combine with tf → counts weighted by information content:

$$
\operatorname{tf\text{-}idf}(\mathbf{x}_i) \;=\; \big[\operatorname{tf}(x_{ij})\cdot \operatorname{idf}(j)\big]_{j=1}^V, \quad V = \text{size of vocabulary}.
$$

We then use this inside the **cosine similarity measure**. With $\boldsymbol{\phi}(\mathbf{x}) = \operatorname{tf\text{-}idf}(\mathbf{x})$:

$$
k(\mathbf{x}_i, \mathbf{x}_{i'}) \;=\; \frac{\boldsymbol{\phi}(\mathbf{x}_i)^{t}\boldsymbol{\phi}(\mathbf{x}_{i'})}{\|\boldsymbol{\phi}(\mathbf{x}_i)\|\,\|\boldsymbol{\phi}(\mathbf{x}_{i'})\|}.
$$

## Slide 20: String kernels

The real power of kernels arises for **structured input objects.**

Consider two strings $x$ and $x'$ of lengths $d, d'$, over alphabet $\mathcal{A}$. Idea: define similarity as the **number of common substrings**.

If $s$ is a substring of $x$ → $\phi_s(x) = $ number of times $s$ appears in $x$.

**String kernel:**

$$
k(x, x') \;=\; \sum_{s \in \mathcal{A}^*} w_s\, \phi_s(x)\, \phi_s(x'),
$$

where $w_s \geq 0$ and $\mathcal{A}^*$ is the set of all strings (any length) from $\mathcal{A}$.

One can show: a Mercer kernel, computable in $O(|x| + |x'|)$ time using suffix trees (Shawe-Taylor and Cristianini, 2004).

**Special case** ($w_s = 0$ for $|s| > 1$): **bag-of-characters kernel** — $\phi(x)$ is the number of times each character in $\mathcal{A}$ occurs in $x$.

## Slide 21: The kernel trick

> **Idea:** modify an algorithm so that it replaces all inner products $\mathbf{x}^{t}\mathbf{x}'$ with a call to the kernel function $k(\mathbf{x}, \mathbf{x}')$.

**Kernelized ridge regression:** $\hat{\mathbf{w}} = (X^{t}X + \lambda I)^{-1} X^{t}\mathbf{y}$.

Matrix inversion lemma:

$$
(I + UV)^{-1} U \;=\; U(I + VU)^{-1}.
$$

Define new variables $\alpha_i$:

$$
\hat{\mathbf{w}} \;=\; (X^{t}X + \lambda I)^{-1} X^{t}\mathbf{y} \;=\; X^{t}\underbrace{(XX^{t} + \lambda I)^{-1}\mathbf{y}}_{\hat{\boldsymbol{\alpha}}} \;=\; \sum_{i=1}^n \hat{\alpha}_i \mathbf{x}_i.
$$

→ The solution is a **linear sum of the $n$ training vectors.**

## Slide 22: The kernel trick (cont'd)

Use this and the kernel trick to make **predictions for $\mathbf{x}$:**

$$
\hat{f}(\mathbf{x}) \;=\; \hat{\mathbf{w}}^{t}\mathbf{x} \;=\; \sum_{i=1}^n \hat{\alpha}_i\, \mathbf{x}_i^{t}\mathbf{x} \;=\; \sum_{i=1}^n \hat{\alpha}_i\, k(\mathbf{x}_i, \mathbf{x}).
$$

Same for SVMs:

$$
\hat{\mathbf{w}}^{t}\mathbf{x} \;=\; \sum_{i \in SV} \hat{\alpha}_i y_i\, \mathbf{x}_i^{t}\mathbf{x} \;=\; \sum_{i \in SV} \hat{\alpha}_i'\, k(\mathbf{x}_i, \mathbf{x}).
$$

… and for most other classical algorithms in ML.

## Slide 23: Some applications in bioinformatics

Bioinformatics often deals with **non-vectorial** data types:

- interaction graphs
- phylogenetic trees
- strings, e.g. `GSAQVKGHGKKVADALTNAVAHV`

> **Data fusion:** convert data of each type into a kernel matrix → fuse kernel matrices → **"common language" for heterogeneous data.**

*[Figure: protein–protein interaction graph (dense network of nodes connected by many edges) shown alongside a phylogenetic tree of the globin family (Hemoglobin α/β subunits, Myoglobin, Leghemoglobin), with leaves labeled human/monkey/cow/whale/chicken/fish/shark/insect/soybean. Source: Lodish et al. (2000). Decorative — illustrates the kinds of objects bioinformatics works with rather than making a quantitative point.]*

## Slide 24: RBF kernels from expression data

**Measurements** (for each gene): vector of expression values under different experimental conditions.

"Classical" RBF kernel:

$$
k(\mathbf{x}_1, \mathbf{x}_2) \;=\; \exp(-\sigma\,\|\mathbf{x}_1 - \mathbf{x}_2\|^2).
$$

*[Figure: red/green gene-expression heatmap on the left (rows = genes, columns = experimental conditions, color = up-/down-regulation). Two highlighted rows are pulled out and compared; arrows point to a specific entry of an $n\times n$ Gram matrix on the right (orange/yellow/black squares = pairwise kernel values). Pedagogical takeaway: each gene becomes a row vector of expression values; the RBF kernel turns the table of vectors into a pairwise similarity matrix that can then be fed into any kernelized algorithm.]*

## Slide 25: Diffusion kernels from interaction graphs

Let $A$ be the adjacency matrix, $D$ the diagonal of node degrees, and $L = D - A$ the graph Laplacian.

$$
K \;:=\; \frac{1}{Z(\beta)}\, \exp(-\beta L), \quad \text{with transition probability } \beta.
$$

**Physical interpretation (random walk):** randomly choose the next node among neighbors.

- Self-transition occurs with probability $1 - d_i \beta$.
- $K_{ij}$: probability of a (diffusion) walk from $i$ to $j$.

(Kondor and Lafferty, 2002)

*[Figure: small graph schematic — a central node with three outgoing edges each labeled $\beta$ and a self-loop labeled $1 - 3\beta$ — illustrating the local transition probabilities. Next to it: a screenshot of a real biological interaction network with two highlighted regions; cyan arrows connect those regions to two specific cells of the resulting $n\times n$ kernel matrix on the right. Pedagogical takeaway: even when raw inputs are graph nodes (no vector representation), the matrix exponential of $-\beta L$ produces a valid PSD kernel whose entries encode "how easily diffusion gets from $i$ to $j$".]*

## Slide 26: Alignment kernels from sequences

Alignment with **Pair HMMs** → Mercer kernel (Watkins, 2000).

*[Figure (state diagram): Pair-HMM with three emitting states — Match $M$ (emits aligned pair $p_{x_i y_j}$), insertion $X$ (emits $q_{x_i}$ in sequence 1 only), insertion $Y$ (emits $q_{y_j}$ in sequence 2 only) — plus Begin and End states. Transitions: $M\to M$ with probability $1-2\delta-\tau$, $M\to X$ and $M\to Y$ with $\delta$, $X\to X$ and $Y\to Y$ with $\varepsilon$, return arcs $X\to M, Y\to M$ with $1-\varepsilon-\tau$, and all three emitting states transition to End with $\tau$. Below: a real alignment between human haemoglobin (HBA_HUMAN) and lupin leghaemoglobin (LGB2_LUPLU) with a column of match-quality markers (`+`, `++`, `+++`), and a thumbnail of the kernel matrix where one cell is highlighted by a cyan square. Pedagogical takeaway: the Pair HMM scores all alignments probabilistically; summing over alignments yields a similarity that turns out to be a valid Mercer kernel between sequences. Source: Durbin, Eddy, Krogh, Mitchison.]*

## Slide 27: Combination of heterogeneous data

**Adding kernels ⇒ new kernel:**

$$
\begin{aligned}
k_1(\mathbf{x}, \mathbf{y}) &= \boldsymbol{\phi}_1(\mathbf{x}) \cdot \boldsymbol{\phi}_1(\mathbf{y}), \\
k_2(\mathbf{x}, \mathbf{y}) &= \boldsymbol{\phi}_2(\mathbf{x}) \cdot \boldsymbol{\phi}_2(\mathbf{y})
\end{aligned}
\;\Rightarrow\; k' = k_1 + k_2 = \begin{pmatrix}\boldsymbol{\phi}_1(\mathbf{x}) \\ \boldsymbol{\phi}_2(\mathbf{x})\end{pmatrix} \cdot \begin{pmatrix}\boldsymbol{\phi}_1(\mathbf{y}) \\ \boldsymbol{\phi}_2(\mathbf{y})\end{pmatrix}.
$$

**Fusion & relevance determination:** kernel combinations

$$
K \;=\; c_1 K_1 + c_2 K_2 + c_3 K_3 + c_4 K_4.
$$

*[Figure: four heterogeneous data sources stacked above their respective kernel matrices — multiple sequence alignment block, gene-expression heatmap, small interaction graph, and a large dense interaction network. Below them, four red boxes labeled $K_1, K_2, K_3, K_4$ are summed (with coefficients $c_1, \dots, c_4$) into a single combined kernel matrix $K$. Conveys: the kernel formalism unifies heterogeneous data types; learning the weights $c_k$ assigns a relevance to each source.]*
