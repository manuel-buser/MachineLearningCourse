---
course: Machine Learning
semester: Spring 2026
lecturer: Volker Roth
institution: University of Basel
document: Chapter 9 — Mixture Models (also contains Chapter 10 — Linear Latent Variable Models)
slides: 69
note: Source PDF is titled "Chapter 9" but slides 43–69 cover Chapter 10 (Factor Analysis, PCA, CCA). Slide 15 is a full-bleed image with no extractable text — placeholder inserted.
topics:
  - Mixture models as latent variable models
  - Mixture of Gaussians
  - EM algorithm (E-step, M-step) for mixture density estimation
  - Bayesian model selection (BIC) for choosing number of components
  - Jensen's inequality and non-negativity of KL divergence
  - EM as max-max on a lower bound; monotonic convergence
  - Conditional mixtures (mixtures of experts) with gating networks
  - Factor analysis as a low-rank parameterization of an MVN
  - Principal Component Analysis (classical and probabilistic)
  - Canonical Correlation Analysis (classical and probabilistic)
  - Connections: LDA, Gaussian Information Bottleneck, dependency-seeking clustering
references:
  - K. Murphy, "Machine Learning", MIT Press 2012 (Figs. 11.11, 11.16, 12.1, 12.2, 12.19)
  - K. Murphy, "Probabilistic Machine Learning", MIT Press 2023 (Fig. 13.23)
  - Tipping & Bishop 1999 — probabilistic PCA
  - Bach & Jordan 2005 — probabilistic CCA
  - Turk & Pentland 1991 — Eigen-faces
  - Hotelling 1936 — Canonical Correlation Analysis
  - Shalizi 2009 — cars factor-analysis example
  - Hastie et al. 1994 — LDA / CCA equivalence
  - Chechik et al. 2005 — Gaussian Information Bottleneck
  - Klami & Kaski 2008 — dependency-seeking clustering
  - Kidron, Schechner & Elad 2005 — Pixels That Sound, <https://webee.technion.ac.il/yoav/research/pixels-that-sound.html>
---

## Slide 1: Title

Machine Learning — Volker Roth, Department of Mathematics & Computer Science, University of Basel.

## Slide 2: Chapter 9 — Mixture Models

*[Figure: a small directed graph on the left — root node $P(z)$ branches into $z=1$ (blue, $p(x|z=1)$) and $z=2$ (red, $p(x|z=2)$) — together with a 2D scatter plot on the right showing two visually separable clusters, the upper one labelled "1" (blue) and lower one labelled "2" (red). Establishes the running visual: a latent indicator $z$ chooses which conditional distribution generates each observed point.]*

## Slide 3: Structure and mixtures

Assume input examples come in different, potentially **unobserved types** (groups, clusters, etc.). Specifically:

1. There are $m$ underlying types $z = 1, \ldots, m$.
2. Each type $z$ occurs with probability $P(z)$.
3. Examples of type $z$ are distributed according to $p(\boldsymbol{x}|z)$.

Each observed $\boldsymbol{x}$ then comes from a **mixture distribution**:

$$
p(\boldsymbol{x}) = \sum_{j=1}^{m} \underbrace{P(z=j)}_{\pi_j}\, p(\boldsymbol{x} \mid z=j, \boldsymbol{\theta}_j).
$$

In probabilistic clustering and similar problems, we want to **estimate** such parametric models from samples $\{\boldsymbol{x}_1, \ldots, \boldsymbol{x}_n\}$. We are often particularly interested in identifying the types that generated the examples.

## Slide 4: Mixture of Gaussians

A **mixture of Gaussians** has the form

$$
p(\boldsymbol{x} \mid \boldsymbol{\theta}) = \sum_{j=1}^{m} \pi_j\, \mathcal{N}(\boldsymbol{x} \mid \boldsymbol{\mu}_j, \Sigma_j),
$$

where $\boldsymbol{\theta} = \{\pi_1, \ldots, \pi_m, \boldsymbol{\mu}_1, \ldots, \boldsymbol{\mu}_m, \Sigma_1, \ldots, \Sigma_m\}$ collects all the parameters. The $\{\pi_j\}$ are the **mixing proportions**.

*[Figure: 2D scatter plot of points sampled from a 2-component Gaussian mixture; the points form two overlapping but distinguishable elongated blobs. No colouring — illustrates the observed-data view, before any clustering structure is inferred.]*

## Slide 5: Mixture densities

Data generation process: $z \sim P(z)$, then $\boldsymbol{x} \sim p(\boldsymbol{x}|z)$.

$$
p(\boldsymbol{x} \mid \boldsymbol{\theta}) = \sum_{j=1}^{m} \pi_j\, p(\boldsymbol{x} \mid \boldsymbol{\mu}_j, \Sigma_j).
$$

Any data point $\boldsymbol{x}$ could have been **generated in two ways** $\to$ the responsible component needs to be **inferred**.

*[Figure: same generative-tree diagram and 2-cluster scatter as slide 2 — repeated here to anchor the inference problem.]*

## Slide 6: Mixtures as latent variable models

In the model $p(\boldsymbol{x} \mid z=j, \boldsymbol{\theta})$ the class indicator $z$ is **latent**. This is an instance of a large class of **latent variable models (LVM)**.

A **Bayesian network (DAG)** is a graphical representation of a joint distribution of random variables (nodes) as

$$
P(x_1, \ldots, x_n) = \prod_{i=1}^{n} P\bigl(x_i \mid \operatorname{parents}(x_i)\bigr).
$$

*[Figure: plate notation for a Gaussian mixture. Outside the plate: parameter nodes $\boldsymbol{\pi}$, $\boldsymbol{\mu}$, $\Sigma$. Inside an $n$-plate: latent indicator $z_i$ (parent: $\boldsymbol{\pi}$) pointing to observation $\boldsymbol{x}_i$ (additional parents: $\boldsymbol{\mu}$, $\Sigma$). Encodes the factorization below.]*

Marginalising the latent variable:

$$
\begin{aligned}
p(\boldsymbol{x}_i \mid \boldsymbol{\theta}) &= \sum_{z_i} p(\boldsymbol{x}_i, z_i \mid \boldsymbol{\theta}) \\
&= \sum_{z_i} p(\boldsymbol{x}_i \mid \boldsymbol{\mu}, \Sigma, z_i)\, p(z_i \mid \boldsymbol{\pi}).
\end{aligned}
$$

## Slide 7: Mixture densities (cont'd)

Consider a two-component mixture of Gaussians:

$$
p(\boldsymbol{x} \mid \boldsymbol{\theta}) = \pi_1\, p(\boldsymbol{x} \mid \boldsymbol{\mu}_1, \Sigma_1) + \pi_2\, p(\boldsymbol{x} \mid \boldsymbol{\mu}_2, \Sigma_2).
$$

If we **knew** the generating component $z_i \in \{1, 2\}$ for each example $\boldsymbol{x}_i$, estimation would be easy: estimate each Gaussian independently from its assigned points.

*[Figure: same generative tree + 2-cluster scatter as before, here colour-coded to suggest the (hypothetical) supervised case.]*

## Slide 8: Mixture density estimation — the supervised case

Let $\delta(j \mid i)$ be an indicator of whether example $i$ is labelled $j$. Then for each $j = 1, 2$:

$$
\begin{aligned}
\hat{\pi}_j &\leftarrow \frac{\hat{n}_j}{n}, \quad \hat{n}_j = \sum_{i=1}^{n} \delta(j \mid i), \\
\hat{\boldsymbol{\mu}}_j &\leftarrow \frac{1}{\hat{n}_j} \sum_{i=1}^{n} \delta(j \mid i)\, \boldsymbol{x}_i, \\
\hat{\Sigma}_j &\leftarrow \frac{1}{\hat{n}_j} \sum_{i=1}^{n} \delta(j \mid i)\,(\boldsymbol{x}_i - \boldsymbol{\mu}_j)(\boldsymbol{x}_i - \boldsymbol{\mu}_j)^t.
\end{aligned}
$$

## Slide 9: Mixture density estimation — soft labels

We don't have hard labels, but we can guess them based on the current parameters. Evaluate the **posterior** that an observed $\boldsymbol{x}$ was generated from the first component:

$$
\begin{aligned}
P(z=1 \mid \boldsymbol{x}, \boldsymbol{\theta}) &= \frac{P(z=1)\, p(\boldsymbol{x} \mid z=1)}{\sum_{j=1,2} P(z=j)\, p(\boldsymbol{x} \mid z=j)} \\
&= \frac{\pi_1\, p(\boldsymbol{x} \mid \boldsymbol{\mu}_1, \Sigma_1)}{\sum_{j=1,2} \pi_j\, p(\boldsymbol{x} \mid \boldsymbol{\mu}_j, \Sigma_j)}.
\end{aligned}
$$

This is information about which component was responsible for $\boldsymbol{x}$.

**Soft labels** (posterior probabilities):

$$
\hat{p}(j \mid i) \leftarrow P(z_i = j \mid \boldsymbol{x}_i, \boldsymbol{\theta}), \qquad \sum_{j=1,2} \hat{p}(j \mid i) = 1, \;\; \forall\, i = 1, \ldots, n.
$$

## Slide 10: The EM algorithm — iteration $k$

**E-step:** softly assign examples to mixture components

$$
\hat{p}(j \mid i) \leftarrow P(z_i = j \mid \boldsymbol{x}_i, \boldsymbol{\theta}^{t}), \quad \forall j = 1, 2,\; i = 1, \ldots, n.
$$

(Superscript is the time index.)

**M-step:** estimate new parameters $\boldsymbol{\theta}^{t+1}$ from the soft assignments (separately per Gaussian):

$$
\begin{aligned}
\hat{\pi}_j &\leftarrow \frac{\hat{n}_j}{n}, \quad \hat{n}_j = \sum_{i=1}^{n} \hat{p}(j \mid i), \\
\hat{\boldsymbol{\mu}}_j &\leftarrow \frac{1}{\hat{n}_j} \sum_{i=1}^{n} \hat{p}(j \mid i)\, \boldsymbol{x}_i, \\
\hat{\Sigma}_j &\leftarrow \frac{1}{\hat{n}_j} \sum_{i=1}^{n} \hat{p}(j \mid i)\,(\boldsymbol{x}_i - \boldsymbol{\mu}_j)(\boldsymbol{x}_i - \boldsymbol{\mu}_j)^t.
\end{aligned}
$$

This is the supervised update of slide 8 with hard labels $\delta(j\mid i)$ replaced by soft posteriors $\hat{p}(j\mid i)$.

## Slide 11: The EM algorithm — convergence

EM **monotonically increases** the log-likelihood of the training data (proof later):

$$
l(\boldsymbol{\theta}^{0}) < l(\boldsymbol{\theta}^{1}) < l(\boldsymbol{\theta}^{2}) < \cdots \quad \text{until convergence},
$$

with $l(\boldsymbol{\theta}^{t}) = \sum_{i=1}^{n} \log p(\boldsymbol{x}_i \mid \boldsymbol{\theta}^{t})$.

*[Figure: log-likelihood vs. iteration number (0–35). Curve rises sharply in the first ~5 iterations, plateaus through ~25 iterations, then has a second sharp rise around iterations 27–32 before flattening. Illustrates that EM convergence is not always uniformly fast — long flat regions can precede later improvements.]*

## Slide 12: Mixture density estimation — example

*[Figure: four panels arranged 2×2. Top-left: ground-truth 2D data, all green points, with two empty circles marking initial component centres in upper-left (red) and lower-right (blue). Top-right: same data after a tentative point assignment, points coloured red/blue. Bottom-left: iteration 1, fitted Gaussian ellipses (red, blue) overlap heavily and lie along the data's principal direction. Bottom-right: iteration 3, ellipses still overlap substantially but begin to separate. Source: Murphy 2012 Fig. 11.11.]*

## Slide 13: Mixture density estimation — example (cont'd)

*[Figure: continuation of Murphy 2012 Fig. 11.11. Two panels: iteration 5 (left) — red ellipse covers a long diagonal swath, blue ellipse a tighter upper-right cluster; iteration 16 (right) — clean separation, blue ellipse is a compact upper-right cluster, red ellipse a compact lower-left cluster. Takeaway: EM eventually finds the two underlying clusters cleanly even when initialised poorly.]*

## Slide 14: EM example — Iris data

The famous (Fisher's or Anderson's) Iris dataset gives measurements in centimetres of four variables — **sepal length and width** and **petal length and width** — for 50 flowers from each of **3 iris species**: *setosa*, *versicolor*, and *virginica*.

*[Figure: photograph of an iris flower with the petal and sepal labelled — illustrates the morphological terminology used for the four features.]*

## Slide 15: [PLACEHOLDER — content not extracted]

> **Note for future-Claude:** the source PDF page 15 contains only a footer; no text or vector content was extracted. Almost certainly a full-bleed continuation of the Iris example (likely a scatter / pairs plot). Fill in from the original slide.

## Slide 16: Bayesian model selection for mixture models

A simple strategy for choosing the number of components $m$: minimise the overall **description length** (cf. BIC):

$$
\mathrm{DL} \approx -\log p(\text{data} \mid \hat{\boldsymbol{\theta}}_m) + \frac{d_m}{n} \log(n),
$$

where

- $n$ is the number of training points,
- $\hat{\boldsymbol{\theta}}_m$ are the maximum-likelihood parameters of the $m$-component mixture,
- $d_m$ is the number of parameters in the $m$-component mixture.

## Slide 17: Model selection example — Iris data, $m=2$

*[Figure: 4×4 scatterplot matrix of the four Iris features. Each off-diagonal panel shows the two-feature projection of the data with a 2-component mixture overlaid: blue points/ellipse cluster in one corner, red points/ellipse spread along the rest of the data. The two-component fit captures *setosa* (blue, well separated) versus *versicolor + virginica* lumped together (red).]*

## Slide 18: Model selection example — Iris data, $m=3$

*[Figure: same 4×4 scatterplot matrix as slide 17 but with a 3-component fit. Three coloured groups: blue (compact, separated — *setosa*), red (intermediate), green (right end of the data). The three components plausibly correspond to the three species, though red/green overlap noticeably in the sepal-only projections.]*

## Slide 19: Model selection example — Iris data, $m=4$

*[Figure: same 4×4 panel layout, four-component fit. The blue *setosa* cluster remains intact; the rest of the data is split into three groups (red, green, purple), with the additional component creating a sub-cluster within the *versicolor + virginica* region rather than a meaningfully new structure.]*

## Slide 20: Model selection example — Iris data, $m=5$

*[Figure: five-component fit. Blue *setosa* still distinct; the remaining data carved into four components (red, green, purple, orange) with substantial overlap. Visually clear that further splitting beyond $m=3$ does not reveal new structure — components are now slicing the same underlying clusters.]*

## Slide 21: Model selection example — Iris data, BIC

*[Figure: BIC score vs. number of mixture components, $m \in \{1, \ldots, 9\}$. Sharp jump from $m=1$ (~$-830$) to $m=2$ (~$-590$). Plateau at $m=2$ and $m=3$ (both ~$-585$). Monotonic decrease for $m \geq 4$, ending around $-810$ at $m=9$. Takeaway: BIC favours $m=2$ or $m=3$, consistent with the visual evidence that splitting beyond 3 just sub-divides existing clusters. The BIC plateau between 2 and 3 reflects the dataset's known three-species structure being barely distinguishable from a two-cluster fit by likelihood alone.]*

| $m$ | BIC (approx.) |
|-----|---------------|
| 1   | $-830$        |
| 2   | $-585$        |
| 3   | $-585$        |
| 4   | $-605$        |
| 5   | $-635$        |
| 6   | $-680$        |
| 7   | $-715$        |
| 8   | $-725$        |
| 9   | $-810$        |

## Slide 22: The EM algorithm — convergence (formal statement)

**Step 0:** specify initial parameters $\boldsymbol{\theta} = \boldsymbol{\theta}^{0}$.

**E-step:** complete the incomplete data (missing $z$) with posterior probabilities ("soft labels")

$$
P(z = j \mid \boldsymbol{x}_i, \boldsymbol{\theta}^{t}), \quad j = 1, \ldots, m,\; i = 1, \ldots, n.
$$

**M-step:** find new parameters $\boldsymbol{\theta}^{t+1}$ by maximising the log-likelihood of the inferred ("expected complete") data:

$$
\boldsymbol{\theta}^{t+1} = \arg\max_{\boldsymbol{\theta}} \underbrace{\sum_{i=1}^{n} \sum_{j=1}^{m} P(z=j \mid \boldsymbol{x}_i, \boldsymbol{\theta}^{t}) \log[\pi_j\, p(\boldsymbol{x}_i \mid \boldsymbol{\theta}_j)]}_{\text{inferred (= expected complete) log-likelihood }\, Q(\boldsymbol{\theta}, \boldsymbol{\theta}^{t})}.
$$

The expected complete log-likelihood $Q(\boldsymbol{\theta}, \boldsymbol{\theta}^{t})$ is called the **auxiliary objective**.

## Slide 23: The EM algorithm — convergence (cont'd)

The EM algorithm **monotonically increases the log-likelihood** of the training data:

$$
l(\boldsymbol{\theta}^{0}) < l(\boldsymbol{\theta}^{1}) < l(\boldsymbol{\theta}^{2}) < \cdots \quad \text{until convergence},
$$

with $l(\boldsymbol{\theta}^{t}) = \sum_{i=1}^{n} \log p(\boldsymbol{x}_i \mid \boldsymbol{\theta}^{t})$.

*[Figure: same log-likelihood-vs-iteration plot as slide 11.]*

## Slide 24: Jensen's inequality

A **convex function** has its secant line above its graph $\to$ Jensen's inequality for two points.

The secant line gives weighted means of the convex function. For $a \in [0,1]$:

$$
a f(x_1) + (1-a) f(x_2).
$$

The graph at the same weighted argument:

$$
f\bigl(a x_1 + (1-a) x_2\bigr).
$$

**Jensen's inequality** (two points, $f$ convex):

$$
f\bigl(a x_1 + (1-a) x_2\bigr) \leq a f(x_1) + (1-a) f(x_2).
$$

In probability theory: if $X$ is a random variable and $\varphi$ is convex,

$$
\varphi(\mathbb{E}[X]) \leq \mathbb{E}[\varphi(X)].
$$

If $\varphi$ is convex, then $\psi := -\varphi$ is concave, and

$$
\psi(\mathbb{E}[X]) \geq \mathbb{E}[\psi(X)]. \qquad \text{Example: } \log(\mathbb{E}[X]) \geq \mathbb{E}[\log(X)].
$$

## Slide 25: Jensen's inequality (visual)

*[Figure: a convex function $f(x)$ plotted in blue, a magenta secant line connecting $(x_1, f(x_1))$ and $(x_2, f(x_2))$. The convex combination $a x_1 + (1-a) x_2$ is marked on the x-axis. Two horizontal dashed lines mark $f(a x_1 + (1-a) x_2)$ (lower) and $a f(x_1) + (1-a) f(x_2)$ (upper). The graph sits below the secant — the geometric content of Jensen's inequality.]*

## Slide 26: Non-negativity of KL divergence

$$
\begin{aligned}
-\mathrm{KL}\bigl(p(x) \,\|\, q(x)\bigr) &= \int p(x) \log \frac{q(x)}{p(x)} \, dx \\
&\stackrel{\text{Jensen}}{\leq} \log \int p(x) \frac{q(x)}{p(x)} \, dx \\
&= \log \int q(x) \, dx \\
&= \log(1) = 0.
\end{aligned}
$$

This is also known as **Gibbs' inequality**.

## Slide 27: The EM algorithm — theoretical basis

Consider a distribution $q(z_i)$ over the latent assignments. The log-likelihood:

$$
\begin{aligned}
l(\boldsymbol{\theta}) &= \sum_{i=1}^{n} \log p(\boldsymbol{x}_i \mid \boldsymbol{\theta}) \\
&= \sum_{i=1}^{n} \log \sum_{z_i} p(\boldsymbol{x}_i, z_i \mid \boldsymbol{\theta}) \\
&= \sum_{i=1}^{n} \log \sum_{z_i} q(z_i) \frac{p(\boldsymbol{x}_i, z_i \mid \boldsymbol{\theta})}{q(z_i)} \\
&= \sum_{i=1}^{n} \log \mathbb{E}_{q_i}\!\left[\frac{p(\boldsymbol{x}_i, z_i \mid \boldsymbol{\theta})}{q(z_i)}\right] \\
&\stackrel{\text{Jensen}}{\geq} \sum_{i=1}^{n} \sum_{z_i} q(z_i) \log \frac{p(\boldsymbol{x}_i, z_i \mid \boldsymbol{\theta})}{q(z_i)} =: Q(\boldsymbol{\theta}, q).
\end{aligned}
$$

## Slide 28: Lower bound

$$
l(\boldsymbol{\theta}) \geq Q(\boldsymbol{\theta}, q) := \sum_{i=1}^{n} \sum_{z_i} q(z_i) \log \frac{p(\boldsymbol{x}_i, z_i \mid \boldsymbol{\theta})}{q(z_i)}
$$

is valid for any positive distribution $q$. Which one should we choose?

**Intuition:** pick the $q$ that yields the **tightest** lower bound. This will be the **E-step**.

At time $t$, assume we have chosen $q^{t}$ based on current parameters $\boldsymbol{\theta}^{t}$. In the next **M-step** we maximise the **expected complete log-likelihood**:

$$
\boldsymbol{\theta}^{t+1} = \arg\max_{\boldsymbol{\theta}}\, Q(\boldsymbol{\theta}, \boldsymbol{\theta}^{t}) = \arg\max_{\boldsymbol{\theta}} \sum_{i=1}^{n} \mathbb{E}_{q_i^{t}} \log p(\boldsymbol{x}_i, z_i \mid \boldsymbol{\theta}).
$$

This last equation follows from the decomposition:

$$
Q(\boldsymbol{\theta}, q) = \underbrace{\sum_{i=1}^{n} \mathbb{E}_{q_i} \log p(\boldsymbol{x}_i, z_i \mid \boldsymbol{\theta})}_{\text{expected complete log-l.}} + \sum_{i=1}^{n} \underbrace{\Bigl[-\sum_{z_i} q(z_i) \log q(z_i)\Bigr]}_{h(q_i),\; \text{independent of } \boldsymbol{\theta}}.
$$

## Slide 29: The E-step — derivation

Rewrite the lower bound as $Q(\boldsymbol{\theta}, q) = \sum_i L(\boldsymbol{\theta}, q_i)$ with

$$
\begin{aligned}
L(\boldsymbol{\theta}, q_i)
&= \sum_{z_i} q(z_i) \log \frac{p(\boldsymbol{x}_i, z_i \mid \boldsymbol{\theta})}{q(z_i)} \\
&= \sum_{z_i} q(z_i) \log \frac{p(z_i \mid \boldsymbol{x}_i, \boldsymbol{\theta})\, p(\boldsymbol{x}_i \mid \boldsymbol{\theta})}{q(z_i)} \\
&= \sum_{z_i} q(z_i) \log \frac{p(z_i \mid \boldsymbol{x}_i, \boldsymbol{\theta})}{q(z_i)} + \sum_{z_i} q(z_i) \log p(\boldsymbol{x}_i \mid \boldsymbol{\theta}) \\
&= \underbrace{-\mathrm{KL}\bigl(q(z_i) \,\|\, p(z_i \mid \boldsymbol{x}_i, \boldsymbol{\theta})\bigr)}_{\leq 0,\; = 0 \text{ iff } q = p} + \underbrace{\log p(\boldsymbol{x}_i \mid \boldsymbol{\theta})}_{\text{independent of } q_i}.
\end{aligned}
$$

## Slide 30: The E-step

For $q_i^{t}(z_i) = p(z_i \mid \boldsymbol{x}_i, \boldsymbol{\theta}^{t})$, the KL divergence is zero, and $L(\boldsymbol{\theta}^{t}, q_i)$ is maximised over all possible distributions $q_i$:

$$
\begin{aligned}
q_i^{t}(z_i) &= p(z_i \mid \boldsymbol{x}_i, \boldsymbol{\theta}^{t}) = \arg\max_{q_i} L(\boldsymbol{\theta}^{t}, q_i) \quad (\to \text{E-step}), \\
L(\boldsymbol{\theta}^{t}, q_i^{t}) &= \log p(\boldsymbol{x}_i \mid \boldsymbol{\theta}^{t}), \\
Q(\boldsymbol{\theta}^{t}, \boldsymbol{\theta}^{t}) &= \sum_i \log p(\boldsymbol{x}_i \mid \boldsymbol{\theta}^{t}) = l(\boldsymbol{\theta}^{t}).
\end{aligned}
$$

> **Lower bound "touches" the log-likelihood:** after the E-step, the auxiliary objective equals the log-likelihood — the lower bound is **tight**.

## Slide 31: The E-step — picture

*[Figure: parameter axis $\boldsymbol{\theta}$ on x; objective on y. Three curves: $l(\boldsymbol{\theta})$ (red dash-dot, the true log-likelihood, multimodal), $Q(\boldsymbol{\theta}, \boldsymbol{\theta}_t)$ (blue solid, a lower bound that touches $l$ at $\boldsymbol{\theta}_t$ and peaks at $\boldsymbol{\theta}_{t+1}$), and $Q(\boldsymbol{\theta}, \boldsymbol{\theta}_{t+1})$ (green dotted, a new lower bound touching $l$ at $\boldsymbol{\theta}_{t+1}$ and peaking at $\boldsymbol{\theta}_{t+2}$). Three vertical dotted lines mark $\boldsymbol{\theta}_t$, $\boldsymbol{\theta}_{t+1}$, $\boldsymbol{\theta}_{t+2}$. Each iteration constructs a tangent lower bound, climbs it, and repeats — the visual proof of monotonic ascent. Source: Murphy 2012 Fig. 11.16.]*

## Slide 32: EM as max-max — and monotonicity

Rewrite EM as **two maximisations** of the auxiliary objective:

- **E-step:** $q^{t} = \arg\max_{q}\, Q(\boldsymbol{\theta}^{t}, q)$.
- **M-step:** $\boldsymbol{\theta}^{t+1} = \arg\max_{\boldsymbol{\theta}}\, Q(\boldsymbol{\theta}, \boldsymbol{\theta}^{t})$.

**Monotonic increase of the log-likelihood:**

$$
l(\boldsymbol{\theta}^{t+1}) \;\geq\; \underbrace{Q(\boldsymbol{\theta}^{t+1}, \boldsymbol{\theta}^{t})}_{\text{lower bound on } l(\boldsymbol{\theta}^{t+1})} \;\geq\; Q(\boldsymbol{\theta}^{t}, \boldsymbol{\theta}^{t}) \;=\; l(\boldsymbol{\theta}^{t}).
$$

The second inequality holds because $Q(\boldsymbol{\theta}^{t+1}, \boldsymbol{\theta}^{t}) = \max_{\boldsymbol{\theta}} Q(\boldsymbol{\theta}, \boldsymbol{\theta}^{t}) \geq Q(\boldsymbol{\theta}^{t}, \boldsymbol{\theta}^{t})$.

## Slide 33: Conditional mixtures

Some regression or classification problems can be **decomposed into easier sub-problems**. Examples:

- style in handwritten character recognition,
- dialect/accent in speech recognition, etc.

Each sub-problem could be solved by a specific "expert". The selection of which expert to rely on now depends on the position $\boldsymbol{x}$ in the input space. This gives **mixtures of experts** models.

## Slide 34: Experts (regression)

Suppose we have several regression "experts" generating conditional Gaussian outputs:

$$
p(y \mid \boldsymbol{x}, z=j, \boldsymbol{\theta}) = \mathcal{N}(y \mid \boldsymbol{\beta}_j^{t} \boldsymbol{x},\, \sigma_j^{2}),
$$

with $\boldsymbol{\delta}_j = \{\boldsymbol{\beta}_j, \sigma_j^{2}\}$ the parameters of the $j$-th expert.

We need a way of **allocating tasks** to these experts. The full parameter vector contains the means and variances of the $m$ experts plus parameters $\boldsymbol{\eta}$ of the allocation mechanism:

$$
\boldsymbol{\theta} = \{\boldsymbol{\delta}_j, \boldsymbol{\eta}_j\}_{j=1}^{m}.
$$

*[Figure: plate notation. Outer $m$-plate contains expert parameters $\boldsymbol{\eta}_j$, $\boldsymbol{\delta}_j$. Inner $n$-plate contains observed $\boldsymbol{x}_i$, latent $z_i$, observed $y_i$. Edges: $\boldsymbol{x}_i \to z_i$ (gating depends on input), $\boldsymbol{\eta}_j \to z_i$, $\boldsymbol{\delta}_j \to y_i$, $\boldsymbol{x}_i \to y_i$, $z_i \to y_i$. Encodes that the gating distribution is conditional on $\boldsymbol{x}$, distinguishing this from an unconditional mixture.]*

## Slide 35: Joint distribution

From the DAG:

$$
\begin{aligned}
p(y, z=j \mid \boldsymbol{x}) &= p(y \mid \boldsymbol{\delta}, z=j, \boldsymbol{x})\, P(z=j \mid \boldsymbol{\eta}, \boldsymbol{x}) \\
&= p(y \mid \boldsymbol{\delta}_j, \boldsymbol{x})\, P(z=j \mid \boldsymbol{\eta}, \boldsymbol{x}) \\
&= \mathcal{N}(y \mid \boldsymbol{\beta}_j^{t} \boldsymbol{x}, \sigma_j^{2})\, P(z=j \mid \boldsymbol{\eta}, \boldsymbol{x}).
\end{aligned}
$$

The overall prediction is

$$
\begin{aligned}
p(y \mid \boldsymbol{x}, \boldsymbol{\theta}) &= \sum_j p(y, z=j \mid \boldsymbol{x}, \boldsymbol{\eta}, \boldsymbol{\delta}) \\
&= \sum_j P(z=j \mid \boldsymbol{x}, \boldsymbol{\eta})\, p(y \mid \boldsymbol{x}, \boldsymbol{\delta}_j) \\
&= \sum_j P(z=j \mid \boldsymbol{x}, \boldsymbol{\eta})\, p(y \mid \boldsymbol{x}, \boldsymbol{\beta}_j, \sigma_j^{2}).
\end{aligned}
$$

## Slide 36: Mixtures of experts

Here we need to switch from one linear regression model to another:

$$
p(y \mid \boldsymbol{x}, z=j, \boldsymbol{\theta}) = \mathcal{N}(y \mid \boldsymbol{\beta}_j^{t} \boldsymbol{x}, \sigma_j^{2}).
$$

The switch can be **probabilistic** $\to$ **probabilistic gating function** $P(z \mid \boldsymbol{x}, \boldsymbol{\eta})$.

*[Figure: two panels. Left ("Estimated experts and clusters"): scatter of $(x, y)$ with two clearly different linear regimes — a cyan rising-then-flat regime for $x \in [-1, 0]$ with cyan dashed expert line, and a red declining regime for $x \in [0, 1]$ with red dashed expert line; points coloured by responsibility. Right ("Mixing probabilities"): two sigmoid curves vs $x$ — cyan starts at 1, red at 0 for $x = -1$; they cross at $x \approx 0.1$ and swap. Together: the gating function smoothly hands off between the two linear experts.]*

## Slide 37: Gating network

A **gating network** specifies a distribution over $m$ experts, conditional on the input $\boldsymbol{x}$.

For two experts, the gating network can be a **logistic regression** model:

$$
P(z=1 \mid \boldsymbol{x}, \boldsymbol{\eta}) = \sigma(\boldsymbol{\eta}^{t} \boldsymbol{x}), \qquad \sigma(z) = (1 + e^{-z})^{-1}.
$$

For $m > 2$, a **softmax** model:

$$
P(z=j \mid \boldsymbol{x}, \boldsymbol{\eta}) = \frac{\exp(\boldsymbol{\eta}_j^{t} \boldsymbol{x})}{\sum_{j'=1}^{m} \exp(\boldsymbol{\eta}_{j'}^{t} \boldsymbol{x})},
$$

with $\boldsymbol{\eta} = \{\boldsymbol{\eta}_1, \ldots, \boldsymbol{\eta}_m\}$ the gating parameters.

Overall prediction:

$$
p(y \mid \boldsymbol{x}, \boldsymbol{\theta}) = \sum_j p(y, z=j \mid \boldsymbol{x}, \boldsymbol{\eta}, \boldsymbol{\delta}) = \sum_j P(z=j \mid \boldsymbol{x}, \boldsymbol{\eta})\, p(y \mid \boldsymbol{x}, \boldsymbol{\delta}_j).
$$

## Slide 38: Mixture of experts — fitted example

*[Figure: 2×2 panel of a fitted 2-expert regression. Top-left ("Estimated experts and clusters"): same as slide 36 left panel. Top-right ("Estimated mean and experts"): same data, with both expert lines shown plus the overall conditional mean (solid red, the gated combination); the mean tracks an inverted-V shape that neither linear expert alone could produce. Bottom-left ("Log-Likelihood"): EM convergence curve, rising from $-840$ to $-720$ over ~60 iterations, sharpest gain in iterations 5–15. Bottom-right ("Mixing probabilities"): same sigmoid handoff as slide 36 right panel. Takeaway: the mixture-of-experts captures piecewise-linear-with-soft-handoff structure that a single linear regression cannot.]*

## Slide 39: A mixture of experts model — estimation

**Soft labels** — conditional probability that $(\boldsymbol{x}_i, y_i)$ came from expert $j$:

$$
\hat{P}(j \mid i) = P(z=j \mid \boldsymbol{x}_i, y_i, \boldsymbol{\theta}) = \frac{P(z=j \mid \boldsymbol{x}_i, \boldsymbol{\eta}^{t})\, p(y_i \mid \boldsymbol{x}_i, (\boldsymbol{\beta}_j, \sigma_j^{2}))}{\sum_{j'=1}^{m} P(z=j' \mid \boldsymbol{x}_i, \boldsymbol{\eta}^{t})\, p(y_i \mid \boldsymbol{x}_i, (\boldsymbol{\beta}_{j'}, \sigma_{j'}^{2}))}.
$$

*[Figure: same two-panel illustration as slide 36 — the cluster-coloured scatter and the sigmoid mixing probabilities — repeated to anchor the soft-label intuition.]*

## Slide 40: EM for mixtures of experts

**E-step:** compute soft labels $\hat{P}(j \mid i)$.

**M-step:** separately re-estimate experts and the gating network using the soft assignments:

1. For each expert $j$: find $(\hat{\boldsymbol{\beta}}_j, \hat{\sigma}_j^{2})$ that maximise

$$
\sum_{i=1}^{n} \hat{P}(j \mid i) \log p\bigl(y_i \mid \boldsymbol{x}_i, (\boldsymbol{\beta}_j, \sigma_j^{2})\bigr) \quad \to \quad \text{linear regression with weighted training set.}
$$

2. For the gating network: find $\hat{\boldsymbol{\eta}}$ that maximises

$$
\sum_{i=1}^{n} \sum_{j=1}^{m} \hat{P}(j \mid i) \log P(j \mid \boldsymbol{x}_i, \boldsymbol{\eta}_j) \quad \to \quad \text{logistic regression with weighted training set.}
$$

## Slide 41: Real-world example — temperature anomalies

Global annual temperature anomalies (degrees C) computed from land meteorological stations, 1880–2015. Anomalies are relative to the 1951–1980 base-period means.

*[Figure: 2×2 panel. Top-left: scatter of anomaly vs. year, points coloured by responsibility (cyan for the early/flatter regime, red for the recent steep-warming regime); two dashed expert lines: a shallow cyan line covering ~1880–1980, a much steeper red line for ~1960–2015. Top-right: same data with overall mean (solid red) — a hinge-like curve that is nearly flat through ~1960 then rises steeply. Bottom-left: log-likelihood from ~50 to ~105 over ~45 iterations, with most gain in the first ~15 iterations. Bottom-right: mixing probabilities — cyan stays at 1 until ~1960, then drops to 0 over a narrow handoff window, with red going to 1. Pedagogical point: a 2-expert model identifies the well-known mid-20th-century shift in the warming rate without being told to look for one.]*

## Slide 42: Conditional mixtures for inverse problems

*[Figure: 2×2 panel from Murphy 2023, Fig. 13.23. (a) "Inverse problem": $y$ vs $x$ scatter showing a sideways-S, where the same $x$ can correspond to two or three different $y$ values — a one-to-many function. (b) "Gating functions": three responsibility curves (blue, orange, green) over $x \in [0, 1]$, each peaking in a different region. (c) "Expert predictions": three linear experts (blue, orange, green) covering different branches of the S. (d) "Prediction": overall conditional mean (red) — a smooth curve that runs through the *middle* of the data and is **wrong** at every point (bridges the gap between branches), and overall conditional mode (black) — a multi-valued curve that follows the actual branches. Takeaway: for inverse problems with multimodal $p(y \mid x)$, the conditional mean is a poor summary; the mode (or a sample) is what you want.]*

---

## Slide 43: Chapter 10 — Linear latent variable models

> **Chapter break:** the source PDF is titled "Chapter 9" but slides 43–69 cover Chapter 10: linear latent variable models (factor analysis, PCA, CCA).

*[Figure: Murphy 2012 Fig. 12.1, the canonical latent-variable picture. Three coordinate frames. Left: 1D axis with $z$ marked, magenta Gaussian density $p(z)$ centred on it, one sample point marked. Middle ($x_1$–$x_2$ plane): a blue 1D line through the origin, parameterised as $\hat{z}\,|w|$ along direction $\boldsymbol{w}$, offset by $\boldsymbol{\mu}$; small red Gaussian "spray" $p(\boldsymbol{x} \mid \hat{z})$ centred at $\hat{z}|w|$ on the line. Right ($x_1$–$x_2$ plane): green elongated 2D Gaussian $p(\boldsymbol{x})$ centred at $\boldsymbol{\mu}$. Generative reading: sample 1D $z$, place an isotropic blob along the line at $w z + \mu$, marginalising $z$ produces the elongated 2D Gaussian on the right.]*

## Slide 44: Factor analysis

One problem with mixture models: only a **single latent variable**. Each observation can only come from one of $K$ prototypes.

**Alternative:** $\boldsymbol{z}_i \in \mathbb{R}^{k}$ with a Gaussian prior:

$$
p(\boldsymbol{z}_i) = \mathcal{N}(\boldsymbol{z}_i \mid \boldsymbol{\mu}_0, \Sigma_0).
$$

For observations $\boldsymbol{x}_i \in \mathbb{R}^{p}$, use a **Gaussian likelihood**, with mean a **linear** function of $\boldsymbol{z}_i$ (as in linear regression):

$$
p(\boldsymbol{x}_i \mid \boldsymbol{z}_i, \boldsymbol{\theta}) = \mathcal{N}(W \boldsymbol{z}_i + \boldsymbol{\mu},\, \Psi),
$$

where $W$ is the **factor loading matrix** and $\Psi$ the **covariance matrix**.

We take $\Psi$ to be **diagonal**, since the whole point of the model is to "force" $\boldsymbol{z}_i$ to **explain the correlation**.

*[Figure: plate diagram. Outside the $N$-plate: prior hyperparameters $\boldsymbol{\mu}_0$, $\Sigma_0$ (parents of $\boldsymbol{z}_i$); likelihood parameters $\boldsymbol{\mu}$, $\Psi$, $W$ (parents of $\boldsymbol{x}_i$). Inside: $\boldsymbol{z}_i \to \boldsymbol{x}_i$.]*

## Slide 45: Factor analysis — generative process

Generative process for $k = 1$, $p = 2$, diagonal $\Psi$:

We take an **isotropic Gaussian "spray can"** and slide it along the 1D line defined by $w z_i + \boldsymbol{\mu}$. This induces a **correlated Gaussian in 2D**.

*[Figure: same Murphy 2012 Fig. 12.1 as slide 43, repeated to anchor the spray-can intuition.]*

## Slide 46: FA is a low-rank parameterisation of an MVN

The induced **marginal distribution** $p(\boldsymbol{x}_i \mid \boldsymbol{\theta})$ is Gaussian:

$$
\begin{aligned}
p(\boldsymbol{x}_i \mid \boldsymbol{\theta}) &= \int \mathcal{N}(\boldsymbol{x}_i,\, W \boldsymbol{z}_i + \boldsymbol{\mu},\, \Psi)\, \mathcal{N}(\boldsymbol{z}_i \mid \boldsymbol{\mu}_0, \Sigma_0)\, d\boldsymbol{z}_i \\
&= \mathcal{N}(\boldsymbol{x}_i \mid W \boldsymbol{\mu}_0 + \boldsymbol{\mu},\, \Psi + W \Sigma_0 W^{t}).
\end{aligned}
$$

We can set $\boldsymbol{\mu}_0 = \boldsymbol{0}$ without loss of generality (absorb $W \boldsymbol{\mu}_0$ into $\boldsymbol{\mu}$). Similarly we can set $\Sigma_0 = I$ using $\tilde{W} = W \Sigma_0^{-1/2}$.

Covariance structure:

$$
\operatorname{cov}[\boldsymbol{x} \mid \boldsymbol{\theta}] = (W \Sigma_0^{-1/2}) \Sigma_0 (W \Sigma_0^{-1/2})^{t} + \Psi = W W^{t} + \Psi.
$$

So FA **approximates the covariance matrix of $\boldsymbol{x}$ using a low-rank decomposition**:

$$
C := \operatorname{cov}[\boldsymbol{x}] = W W^{t} + \Psi.
$$

Only $O(p \cdot k)$ parameters $\to$ a compromise between full covariance ($O(p^{2})$ parameters) and a diagonal covariance ($O(p)$ parameters).

## Slide 47: Inference of the latent factors

We hope the latent factors $\boldsymbol{z}$ reveal something interesting about the data $\to$ compute the **posterior** over the latents:

$$
\begin{aligned}
p(\boldsymbol{z}_i \mid \boldsymbol{x}_i, \boldsymbol{\theta}) &= \mathcal{N}(\boldsymbol{z}_i \mid \boldsymbol{m}_i, \Sigma), \\
\Sigma &= (I + W^{t} \Psi^{-1} W)^{-1}, \\
\boldsymbol{m}_i &= \Sigma\, W^{t} \Psi^{-1} \boldsymbol{x}_i.
\end{aligned}
$$

The posterior means $\boldsymbol{m}_i$ are called the **latent scores** (or **latent factors**).

## Slide 48: Example — cars dataset

Example from (Shalizi 2009): $p = 11$ variables, $n = 387$ cases describing aspects of cars (engine size, number of cylinders, miles per gallon, price, etc.).

- Fit a $k = 2$ dimensional model. Plot $\boldsymbol{m}_i$ scores as points in $\mathbb{R}^{2}$.
- To interpret the latent factors, project unit vectors $\boldsymbol{e}_1 = (1, 0, \ldots, 0)$, $\boldsymbol{e}_2 = (0, 1, 0, \ldots, 0)$, etc. into the low-dimensional space (blue lines).
- The horizontal axis aligns with **price** (features "dealer" and "retail"), with expensive cars on the right. The vertical axis represents **fuel efficiency vs. size**: heavy vehicles are less efficient and higher up; light vehicles are more efficient and lower down.
- This can be verified by finding the closest exemplars in the training set.

## Slide 49: Example — biplot

*[Figure: biplot of the 2D latent space (Murphy 2012 Fig. 12.2). Red points are individual cars. Blue radial lines (length proportional to loading) show the projected feature directions: "Dealer"/"Retail" point right (component 1 = price), "Wheelbase"/"Width"/"Length"/"Weight"/"Engine"/"Cylinders"/"Horsepower" point upper-right (heavy/powerful), "CityMPG"/"HighwayMPG" point down-left (efficient). Selected exemplars labelled in blue/black: Porsche 911 (far right, expensive sports car), Honda Insight (far left-low, efficient hybrid), GMC Yukon XL 2500 SLT and Nissan Pathfinder Armada SE (upper, large SUVs), Mercedes-Benz CL600 / G500 (right, expensive), Saturn Ion1 / Kia Sorento LX (centre-left, modest).]*

## Slide 50: Special cases — PCA and CCA

- Covariance matrix $\Psi = \sigma^{2} I$ $\to$ **(probabilistic) PCA**.
- Two-view version involving $\boldsymbol{x}$ and $\boldsymbol{y}$ $\to$ **CCA**.

*[Figure: CCA plate diagram (Murphy 2012 Fig. 12.19). Three latent variables per data point: $\boldsymbol{z}_i^{x}$ (private to view $x$), $\boldsymbol{z}_i^{s}$ (shared), $\boldsymbol{z}_i^{y}$ (private to view $y$). Two observations: $\boldsymbol{x}_i$ depends on $\boldsymbol{z}_i^{x}$, $\boldsymbol{z}_i^{s}$, plus loading matrix $W_x$ and bias $B_x$; symmetrically for $y_i$. Captures the asymmetric private-vs-shared decomposition that probabilistic CCA implements.]*

## Slide 51: PCA and dimensionality reduction

Given $n$ data points in $p$ dimensions:

$$
X = \begin{bmatrix} - \boldsymbol{x}_1 - \\ - \boldsymbol{x}_2 - \\ \vdots \\ - \boldsymbol{x}_n - \end{bmatrix} \in \mathbb{R}^{n \times p}.
$$

We want to reduce dimensionality from $p$ to $k$. Choose $k$ directions $\boldsymbol{w}_1, \ldots, \boldsymbol{w}_k$, arranged as columns of a matrix $W$:

$$
W = \begin{bmatrix} \boldsymbol{w}_1 & \boldsymbol{w}_2 & \cdots & \boldsymbol{w}_k \end{bmatrix} \in \mathbb{R}^{p \times k}.
$$

For each $\boldsymbol{w}_j$, compute similarity $z_j = \boldsymbol{w}_j^{t} \boldsymbol{x}$, $j = 1, \ldots, k$. Project $\boldsymbol{x}$ down to $\boldsymbol{z} = (z_1, \ldots, z_k)^{t} = W^{t} \boldsymbol{x}$.

How to choose $W$?

## Slide 52: Encoding–decoding model

The projection matrix $W$ serves two functions:

- **Encode:** $\boldsymbol{z} = W^{t} \boldsymbol{x}$, $\boldsymbol{z} \in \mathbb{R}^{k}$, $z_j = \boldsymbol{w}_j^{t} \boldsymbol{x}$.
  - The vectors $\boldsymbol{w}_j$ form a basis of the projected space.
  - We require this basis to be **orthonormal**: $W^{t} W = I$.

- **Decode:** $\tilde{\boldsymbol{x}} = W \boldsymbol{z} = \sum_{j=1}^{k} z_j \boldsymbol{w}_j$, $\tilde{\boldsymbol{x}} \in \mathbb{R}^{p}$.
  - If $k = p$, orthonormality implies $W^{t} = W^{-1}$, and encoding can be undone without loss of information.
  - If $k < p$, we use the pseudo-inverse $\to$ the reconstruction error will be nonzero.

We assume the origin of the coordinate system is at the sample mean: $\sum_i \boldsymbol{x}_i = \boldsymbol{0}$.

## Slide 53: Principal Component Analysis (PCA)

In the general case, we want the reconstruction error $\|\boldsymbol{x} - \tilde{\boldsymbol{x}}\|$ to be small.

**Objective:**

$$
\min_{W \in \mathbb{R}^{p \times k}\, :\, W^{t} W = I}\; \sum_{i=1}^{n} \bigl\| \boldsymbol{x}_i - W W^{t} \boldsymbol{x}_i \bigr\|^{2}.
$$

## Slide 54: Finding the principal components

The projection vectors are orthogonal $\to$ we can treat them separately:

$$
\min_{\boldsymbol{w}\, :\, \|\boldsymbol{w}\| = 1}\, \sum_{i=1}^{n} \bigl\| \boldsymbol{x}_i - \boldsymbol{w} \boldsymbol{w}^{t} \boldsymbol{x}_i \bigr\|^{2}.
$$

Expanding:

$$
\begin{aligned}
\sum_i \| \boldsymbol{x}_i - \boldsymbol{w} \boldsymbol{w}^{t} \boldsymbol{x}_i \|^{2}
&= \sum_{i=1}^{n} \bigl[\boldsymbol{x}_i^{t} \boldsymbol{x}_i - 2 \boldsymbol{x}_i^{t} \boldsymbol{w} \boldsymbol{w}^{t} \boldsymbol{x}_i + \boldsymbol{x}_i^{t} \boldsymbol{w} \underbrace{\boldsymbol{w}^{t} \boldsymbol{w}}_{=1} \boldsymbol{w}^{t} \boldsymbol{x}_i\bigr] \\
&= \sum_i \bigl[\boldsymbol{x}_i^{t} \boldsymbol{x}_i - \boldsymbol{x}_i^{t} \boldsymbol{w} \boldsymbol{w}^{t} \boldsymbol{x}_i\bigr] \\
&= \sum_i \boldsymbol{x}_i^{t} \boldsymbol{x}_i - \boldsymbol{w}^{t} \Bigl(\sum_{i=1}^{n} \boldsymbol{x}_i \boldsymbol{x}_i^{t}\Bigr) \boldsymbol{w} \\
&= \underbrace{\sum_i \boldsymbol{x}_i^{t} \boldsymbol{x}_i}_{\text{const.}} - \boldsymbol{w}^{t} X^{t} X \boldsymbol{w}.
\end{aligned}
$$

## Slide 55: Finding the principal components (cont'd)

We want to maximise $\boldsymbol{w}^{t} X^{t} X \boldsymbol{w}$ subject to $\|\boldsymbol{w}\| = 1$. Equivalently, maximise the **Rayleigh quotient**

$$
J(\boldsymbol{w}) = \frac{\boldsymbol{w}^{t} X^{t} X \boldsymbol{w}}{\boldsymbol{w}^{t} \boldsymbol{w}}
$$

and rescale $\hat{\boldsymbol{w}}$.

The optimal projection $\boldsymbol{u}$ is the **eigenvector of $X^{t} X$ with the largest eigenvalue**.

We assumed $\sum_i \boldsymbol{x}_i = \boldsymbol{0}$, so the columns of $X$ are centred. Then:

- compute the SVD of the **centred** matrix $X$,
- column vectors in $W$ are the eigenvectors of $X^{t} X$,
- they are the **principal components**.

## Slide 56: Eigen-faces (Turk and Pentland, 1991)

- $p =$ number of pixels.
- Each $\boldsymbol{x}_i \in \mathbb{R}^{p}$ is a face image.
- $x_{ji} =$ intensity of the $j$-th pixel in image $i$.

$$
\underbrace{(X^{t})_{p \times n}}_{\text{stacked face columns}} \;\approx\; \underbrace{W_{p \times k}}_{\text{eigen-faces (basis)}} \cdot \underbrace{(Z^{t})_{k \times n}}_{\text{coefficients}}.
$$

**Idea:** $\boldsymbol{z}_i$ is a more "meaningful" representation of the $i$-th face than $\boldsymbol{x}_i$. Use $\boldsymbol{z}_i$ for nearest-neighbour classification — much faster when $p \gg k$.

*[Figure: matrix-factorisation cartoon. Left: a column of two raw face thumbnails standing in for $X^{t}$. Middle: a row of five "eigen-face" thumbnails (ghostly composite faces) standing in for $W$. Right: a $k \times n$ coefficient matrix sketched as columns $\boldsymbol{z}_1, \ldots, \boldsymbol{z}_n$. The factorisation says each face is a linear combination of a small basis of canonical face directions.]*

## Slide 57: Probabilistic PCA

Assuming $\Psi = \sigma^{2} I$ and centred data in the FA model $\to$ likelihood and marginal likelihood:

$$
\begin{aligned}
p(\boldsymbol{x}_i \mid \boldsymbol{z}_i, \boldsymbol{\theta}) &= \mathcal{N}(W \boldsymbol{z}_i,\, \sigma^{2} I), \\
p(\boldsymbol{x}_i \mid \boldsymbol{\theta}) &= \int \mathcal{N}(\boldsymbol{x}_i,\, W \boldsymbol{z}_i,\, \sigma^{2} I)\, \mathcal{N}(\boldsymbol{z}_i \mid \boldsymbol{0}, I)\, d\boldsymbol{z}_i \\
&= \mathcal{N}(\boldsymbol{x}_i \mid \boldsymbol{0},\, \sigma^{2} I + W W^{t}).
\end{aligned}
$$

*[Figure: simplified plate diagram with $\boldsymbol{\mu} = \boldsymbol{0}$ and $\Psi = \sigma^{2} I$ as the two extra-plate parameter nodes; $\boldsymbol{z}_i \to \boldsymbol{x}_i$ inside the $N$-plate.]*

## Slide 58: Probabilistic PCA — MLE

(Tipping & Bishop 1999): the maxima of the marginal likelihood are given by

$$
\hat{W} = V (\Lambda - \sigma^{2} I)^{1/2} R,
$$

where

- $R$ is an arbitrary orthogonal matrix,
- the columns of $V$ are the first $k$ eigenvectors of $S = \tfrac{1}{n} X^{t} X$,
- $\Lambda$ is the diagonal matrix of eigenvalues.

> As $\sigma^{2} \to 0$, $\hat{W} \to V$, **as in classical PCA** (for $R = \Lambda^{-1/2}$).

**Projections $\boldsymbol{z}_i$.** The posterior over the latent factors:

$$
\begin{aligned}
p(\boldsymbol{z}_i \mid \boldsymbol{x}_i, \hat{\boldsymbol{\theta}}) &= \mathcal{N}(\boldsymbol{z}_i \mid \hat{\boldsymbol{m}}_i,\, \sigma^{2} \hat{F}^{-1}), \\
\hat{F} &= \sigma^{2} I + \hat{W}^{t} \hat{W}, \\
\boldsymbol{m}_i &= \hat{F}^{-1} \hat{W}^{t} \boldsymbol{x}_i.
\end{aligned}
$$

For $\sigma^{2} \to 0$, $\boldsymbol{z}_i \to \boldsymbol{m}_i$ and $\boldsymbol{m}_i \to V^{t} \boldsymbol{x}_i$ — the orthogonal projection of the data onto the column space of $V$, **as in classical PCA**.

## Slide 59: Multiple views — CCA

- Consider **paired** samples from different views.
- What is the dependency structure between the views?
- Standard approach: detect **global linear dependency** by **CCA**.

*[Figure: a single rendered scene — a translucent 3D object (a cylinder) lit by two coloured light sources, casting a circular yellow shadow on one wall and a rounded square blue shadow on another. Pedagogical metaphor: a single underlying 3D object is observed via two different "views" (shadows); CCA aims to recover the shared structure that links the views.]*

## Slide 60: Canonical Correlation Analysis (Hotelling, 1936)

Often each data point consists of **two views**:

- **Image retrieval:** for each image, $X$ = pixels (or visual features), $Y$ = text around the image.
- **Time series:** $X$ = signal at time $t$; $Y$ = signal at time $t + 1$.
- **Two-view learning:** divide features into two sets — $X$ = features of a word/object, $Y$ = features of the context.

> **Goal:** reduce the dimensionality of the two views **jointly**. Find projections such that projected views are **maximally correlated**.

## Slide 61: CCA vs. PCA — illustration

*[Figure: two clouds of paired points (left and right), each colour-coded from blue (one extreme of a pairing) through pink to red (the other extreme). Each cloud has its own elongated shape. Blue arrows pointing along each cloud's principal direction are labelled "separate PCA" — they would be the result of running PCA on each view independently. Red arrows pointing along a *different* direction in each cloud are labelled "CCA" — they align with the direction along which the colour gradient (i.e., the cross-view correspondence) varies. Takeaway: CCA's directions are not the directions of maximum within-view variance; they are the directions that carry the most cross-view correspondence.]*

## Slide 62: CCA vs. PCA — data plot

*[Figure: a single scatter showing two clouds (left cloud centred near $x = -2$, right cloud centred near $x = 11$), both elongated. Each cloud has a thin black ellipse around it (the within-view covariance). Two blue lines run along the major axes of the two ellipses (the separate PCA directions). Two dark-red lines cut across both clouds in a different orientation (CCA-aligned directions for the two views). The plot dramatises the contrast between within-view variance and cross-view correlation.]*

## Slide 63: CCA — setting

Let $\boldsymbol{X}$ be a random vector in $\mathbb{R}^{p_x}$ and $\boldsymbol{Y}$ a random vector in $\mathbb{R}^{p_y}$. Consider the combined $(p := p_x + p_y)$-dimensional vector $\boldsymbol{Z} = (\boldsymbol{X}, \boldsymbol{Y})^{t}$. Partition its $(p \times p)$ covariance matrix into blocks:

$$
\boldsymbol{Z} = \begin{bmatrix} \Sigma_{XX} \in \mathbb{R}^{p_x \times p_x} & \big| & \Sigma_{XY} \in \mathbb{R}^{p_x \times p_y} \\ \Sigma_{YX} \in \mathbb{R}^{p_y \times p_x} & \big| & \Sigma_{YY} \in \mathbb{R}^{p_y \times p_y} \end{bmatrix}.
$$

Assuming centred data, the blocks can be estimated from observations $X \in \mathbb{R}^{n \times p_x}$, $Y \in \mathbb{R}^{n \times p_y}$:

$$
\boldsymbol{Z} \approx \frac{1}{n} \begin{bmatrix} X^{t} X & \big| & X^{t} Y \\ Y^{t} X & \big| & Y^{t} Y \end{bmatrix}.
$$

## Slide 64: CCA — setting (cont'd)

Correlation:

$$
\rho = \operatorname{cor}(x, y) = \frac{\operatorname{cov}(x, y)}{\sigma(x)\, \sigma(y)}.
$$

**Sample correlation:**

$$
\rho = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})^{t}}{\sqrt{\sum_i (x_i - \bar{x})^{2}}\, \sqrt{\sum_i (y_i - \bar{y})^{2}}} \;\stackrel{\text{centered obs.}}{=}\; \frac{\boldsymbol{x}^{t} \boldsymbol{y}}{\sqrt{\boldsymbol{x}^{t} \boldsymbol{x}}\, \sqrt{\boldsymbol{y}^{t} \boldsymbol{y}}}.
$$

We want maximally correlated 1D projections $\boldsymbol{x}^{t} \boldsymbol{a}$ and $\boldsymbol{y}^{t} \boldsymbol{b}$.

Projected covariance (with zero means): $\operatorname{cov}(\boldsymbol{x}^{t} \boldsymbol{a}, \boldsymbol{y}^{t} \boldsymbol{b}) = \boldsymbol{a}^{t} \Sigma_{XY} \boldsymbol{b}$.

Define $\boldsymbol{c} = \Sigma_{XX}^{1/2} \boldsymbol{a}$, $\boldsymbol{d} = \Sigma_{YY}^{1/2} \boldsymbol{b}$. Then the projected correlation coefficient is

$$
\rho = \frac{\boldsymbol{c}^{t} \Sigma_{XX}^{-1/2} \Sigma_{XY} \Sigma_{YY}^{-1/2} \boldsymbol{d}}{\sqrt{\boldsymbol{c}^{t} \boldsymbol{c}}\, \sqrt{\boldsymbol{d}^{t} \boldsymbol{d}}}.
$$

## Slide 65: CCA — setting (cont'd)

By the **Cauchy–Schwarz inequality** ($\boldsymbol{x}^{t} \boldsymbol{y} \leq \|\boldsymbol{x}\| \cdot \|\boldsymbol{y}\|$):

$$
\Bigl(\boldsymbol{c}^{t} \underbrace{\Sigma_{XX}^{-1/2} \Sigma_{XY} \Sigma_{YY}^{-1/2}}_{H}\Bigr) \boldsymbol{d} \leq \Bigl(\boldsymbol{c}^{t} \underbrace{\Sigma_{XX}^{-1/2} \Sigma_{XY} \Sigma_{YY}^{-1} \Sigma_{YX} \Sigma_{XX}^{-1/2}}_{G := H H^{t}} \boldsymbol{c}\Bigr)^{1/2} (\boldsymbol{d}^{t} \boldsymbol{d})^{1/2},
$$

$$
\rho \leq \frac{(\boldsymbol{c}^{t} G \boldsymbol{c})^{1/2}}{(\boldsymbol{c}^{t} \boldsymbol{c})^{1/2}}, \qquad \rho^{2} \leq \frac{\boldsymbol{c}^{t} G \boldsymbol{c}}{\boldsymbol{c}^{t} \boldsymbol{c}}.
$$

- **Equality** holds when the vectors $\boldsymbol{d}$ and $\Sigma_{YY}^{-1/2} \Sigma_{YX} \Sigma_{XX}^{-1/2} \boldsymbol{c}$ are collinear.
- **Maximum:** $\boldsymbol{c}$ is the eigenvector of $G = \Sigma_{XX}^{-1/2} \Sigma_{XY} \Sigma_{YY}^{-1} \Sigma_{YX} \Sigma_{XX}^{-1/2}$ with the largest eigenvalue. Subsequent canonical pairs use eigenvalues of decreasing magnitude.
- **Collinearity:** $\boldsymbol{d} \propto \Sigma_{YY}^{-1/2} \Sigma_{YX} \Sigma_{XX}^{-1/2} \boldsymbol{c}$.
- **Transform back** to original variables: $\boldsymbol{a} = \Sigma_{XX}^{-1/2} \boldsymbol{c}$, $\boldsymbol{b} = \Sigma_{YY}^{-1/2} \boldsymbol{d}$.

## Slide 66: Pixels That Sound (Kidron, Schechner, Elad, 2005)

> "People and animals fuse auditory and visual information to obtain robust perception. A particular benefit of such cross-modal analysis is the ability to localize visual events associated with sound sources. We aim to achieve this using computer-vision aided by a single microphone."

<https://webee.technion.ac.il/yoav/research/pixels-that-sound.html>

*[Figure: three video frames of a scene with both a guitar and an electronic keyboard. In each frame, a hand plays one of the instruments, and the active instrument's region is highlighted (light blob) by the cross-modal analysis — auditory features tell the system which visual region to attend to. Application of CCA-style cross-modal correspondence.]*

## Slide 67: Probabilistic CCA

(Bach and Jordan 2005): with Gaussian priors

$$
p(\boldsymbol{z}) = \mathcal{N}(\boldsymbol{z}^{s} \mid \boldsymbol{0}, I)\, \mathcal{N}(\boldsymbol{z}^{x} \mid \boldsymbol{0}, I)\, \mathcal{N}(\boldsymbol{z}^{y} \mid \boldsymbol{0}, I),
$$

the MLE in the two-view FA model is **equivalent to classical CCA** (up to rotation and scaling).

*[Figure: same CCA plate diagram as slide 50 (Murphy 2012 Fig. 12.19) — three latents $\boldsymbol{z}_i^{x}$, $\boldsymbol{z}_i^{s}$, $\boldsymbol{z}_i^{y}$, two observations $\boldsymbol{x}_i$, $y_i$, loadings $W_x$, $W_y$, biases $B_x$, $B_y$.]*

## Slide 68: Probabilistic CCA — essential model structure

The shared latent $\boldsymbol{z}^{S}$ **decorrelates** the two views $(\boldsymbol{x}, \boldsymbol{y})$:

$$
\begin{aligned}
\boldsymbol{x} &\in \mathbb{R}^{p}, \quad \boldsymbol{y} \in \mathbb{R}^{q}, \\
\boldsymbol{z}^{S} &\sim \mathcal{N}(\boldsymbol{z}^{s} \mid \boldsymbol{0}, I), \\
(\boldsymbol{x}, \boldsymbol{y}) \mid \boldsymbol{z} &\sim \mathcal{N}_{p+q}(\boldsymbol{\mu}_z, \Sigma), \\
\Sigma &= \begin{pmatrix} \Sigma_x & 0 \\ 0 & \Sigma_y \end{pmatrix}.
\end{aligned}
$$

*[Figure: minimal plate diagram. Inside the $N$-plate: shared latent $\boldsymbol{z}_i^{s}$ at the top (white), with arrows to two observed nodes $\boldsymbol{x}_i$ and $\boldsymbol{y}_i$ (shaded). Encodes the conditional independence $\boldsymbol{x} \perp \boldsymbol{y} \mid \boldsymbol{z}^{s}$ — the shared latent carries all cross-view information.]*

## Slide 69: Further connections

- **Discrete class label $y$** $\to$ CCA is (essentially) equivalent to **Linear Discriminant Analysis (LDA)** — see Hastie et al. 1994.

- **Arbitrary $\boldsymbol{y}$** $\to$ CCA is (essentially) equivalent to the **Gaussian Information Bottleneck** (Chechik et al. 2005).

  - **Basic idea:** **compress $\boldsymbol{x}$** into a compact latent representation while **preserving information about $\boldsymbol{y}$**.
  - **Information-theoretic motivation:** find an encoding distribution $p(\boldsymbol{z} \mid \boldsymbol{x})$ minimising
  $$
  I(\boldsymbol{x}; \boldsymbol{z}) - \beta\, I(\boldsymbol{z}; \boldsymbol{y}),
  $$
  where $\beta \geq 0$ controls the trade-off between compression and predictive accuracy.

- **Arbitrary $\boldsymbol{y}$, discrete shared latent $\boldsymbol{z}^{s}$** $\to$ **dependency-seeking clustering** (Klami and Kaski 2008): find clusters that "explain" the dependency between the two views.
