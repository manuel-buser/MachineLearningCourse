---
course: Machine Learning
semester: Spring 2026
lecturer: Volker Roth
institution: University of Basel
document: Chapter 8 — Gaussian Processes
slides: 35
topics:
  - Properties of the multivariate Gaussian distribution
  - From random variables to random vectors to stochastic processes
  - Gaussian processes for regression
  - Model selection via marginal likelihood
  - Gaussian processes for classification (Laplace approximation)
  - Relation to kernel models (SVMs, kernel ridge regression)
  - Relation to neural networks (NN-GP kernel, Neural Tangent Kernel)
references:
  - Rasmussen & Williams (2006), Gaussian Processes for Machine Learning
  - B. Flury (1997), A first course in multivariate statistics, Springer (basketball example, Fig. 7.5.1)
  - Neal (1996), Bayesian Learning for Neural Networks
  - Williams (1998), Computing with infinite networks
---

## Slide 1: Title

Machine Learning — Volker Roth, Department of Mathematics & Computer Science, University of Basel.

## Slide 2: Chapter 8 — Gaussian Processes

The use of the Gaussian distribution in ML:

- Properties of the **multivariate Gaussian distribution**
- Random variables $\to$ random vectors $\to$ **stochastic processes**
- **Gaussian processes for regression**
- **Model selection**
- **Gaussian processes for classification**
- Relation to **kernel models** (e.g. SVMs)
- Relation to **neural networks**

## Slide 3: Kernel Ridge Regression

**Kernelized ridge regression:** $\hat{\boldsymbol{w}} = (X^t X + \lambda I)^{-1} X^t \boldsymbol{y}$.

**Matrix inversion lemma:** $(I + UV)^{-1} U = U(I + VU)^{-1}$.

Define new variables $\alpha_i$:

$$
\begin{aligned}
\hat{\boldsymbol{w}} &= (X^t X + \lambda I)^{-1} X^t \boldsymbol{y} \\
&= X^t \underbrace{(X X^t + \lambda I)^{-1} \boldsymbol{y}}_{\hat{\boldsymbol{\alpha}}} = \sum_{i=1}^n \hat{\alpha}_i \boldsymbol{x}_i .
\end{aligned}
$$

**Predictions for new $\boldsymbol{x}_*$:**

$$
\hat{f}(\boldsymbol{x}_*) = \hat{\boldsymbol{w}}^t \boldsymbol{x}_* = \sum_{i=1}^n \hat{\alpha}_i \boldsymbol{x}_i^t \boldsymbol{x}_* = \sum_{i=1}^n \hat{\alpha}_i k(\boldsymbol{x}_i, \boldsymbol{x}_*) .
$$

## Slide 4: Kernel Ridge Regression — sin(x)/x example

Kernel function: $k(\boldsymbol{x}_i, \boldsymbol{x}_j) = \exp\left(-\frac{1}{2 l^2} \| \boldsymbol{x}_i - \boldsymbol{x}_j \|^2\right)$.

*[Figure: kernel ridge regression fit on $x \in [-10, 10]$. Green curve is the true function $f(x) = \sin(x)/x$; red dots are noisy training samples; blue curve is the kernel ridge regression estimate $\hat{f}(x)$. The fit closely tracks the true function around the central peak but oscillates more in the tails where data is sparse — illustrating that with the RBF kernel the estimate fits training points well but extrapolates with kernel-induced wiggles.]*

## Slide 5: How can we make use of the Gaussian distribution?

*[Figure: 2D Gaussian shown two ways — left panel: contour lines of an elongated 2D Gaussian centred at the origin in the $(x_1, x_2)$ plane, showing positive correlation; right panel: corresponding 3D surface plot of the density $z = p(x_1, x_2)$.]*

- Is it possible to fit a **nonlinear regression line** with the "boring" Gaussian distribution?
- **Yes**, but we need to introduce the concept of **Gaussian processes**!

## Slide 6: The 2D Gaussian distribution

**2D Gaussian:** $P(\boldsymbol{y}; \boldsymbol{\mu} = \boldsymbol{0}, \Sigma = K) = \dfrac{1}{\sqrt{2\pi |K|}} \exp\!\left(-\tfrac{1}{2} \boldsymbol{y}^t K^{-1} \boldsymbol{y}\right)$.

**Covariance** (also written "co-variance") is a measure of how much two random variables vary together:

- $+1$: perfect linear coherence,
- $-1$: perfect negative linear coherence,
- $0$: no linear coherence.

*[Figure: 4-panel parameter sweep showing contour plots of zero-mean 2D Gaussians for different covariance matrices $K$. Each panel covers $(x_1, x_2) \in [-2, 2]^2$.]*

| Panel | $K$ | Shape |
|---|---|---|
| Top left | $\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$ | Circular contours, no correlation |
| Top right | $\begin{pmatrix} 1.0 & 0.5 \\ 0.5 & 1.0 \end{pmatrix}$ | Mild positive tilt along the $y = x$ direction |
| Bottom left | $\begin{pmatrix} 1.00 & 0.95 \\ 0.95 & 1.00 \end{pmatrix}$ | Strongly elongated along $y = x$ — near-perfect positive correlation |
| Bottom right | $\begin{pmatrix} 1.00 & -0.8 \\ -0.8 & 1.00 \end{pmatrix}$ | Strongly elongated along $y = -x$ — strong negative correlation |

## Slide 7: Properties of the Multivariate Gaussian distribution

$\boldsymbol{y} \sim \mathcal{N}(\boldsymbol{\mu}, K)$. Let $\boldsymbol{y} = \begin{pmatrix} \boldsymbol{y}_1 \\ \boldsymbol{y}_2 \end{pmatrix}$ and $K = \begin{pmatrix} K_{11} & K_{12} \\ K_{21} & K_{22} \end{pmatrix}$.

Then $\boldsymbol{y}_1 \sim \mathcal{N}(\boldsymbol{\mu}_1, K_{11})$ and $\boldsymbol{y}_2 \sim \mathcal{N}(\boldsymbol{\mu}_2, K_{22})$.

*[Figure: 2D Gaussian with $K = \begin{pmatrix} 0.75 & -0.2 \\ -0.2 & 0.25 \end{pmatrix}$ (negatively-correlated, anisotropic) shown as central blue contour plot, with the two 1D marginals plotted on the side axes — wide red curve (marginal of $y_1$) on the left, narrower green curve (marginal of $y_2$) below. Visualizes the projection from joint to marginals.]*

> **Marginals of Gaussians are again Gaussian!**

## Slide 8: Properties of the Multivariate Gaussian distribution (2)

$\boldsymbol{y} \sim \mathcal{N}(\boldsymbol{\mu}, K)$. Let $\boldsymbol{y} = \begin{pmatrix} \boldsymbol{y}_1 \\ \boldsymbol{y}_2 \end{pmatrix}$ and $K = \begin{pmatrix} K_{11} & K_{12} \\ K_{21} & K_{22} \end{pmatrix}$.

Then

$$
\boldsymbol{y}_2 \mid \boldsymbol{y}_1 \sim \mathcal{N}\!\left(\boldsymbol{\mu}_2 + K_{21} K_{11}^{-1} (\boldsymbol{y}_1 - \boldsymbol{\mu}_1),\; K_{22} - K_{21} K_{11}^{-1} K_{12}\right).
$$

*[Figure: 3D surface plot of the conditional density $p(y_2 \mid y_1)$, showing a sharp ridge running through the joint $(y_1, y_2)$ plane — the slice of the joint along a fixed $y_1$ value, renormalized.]*

> **Conditionals of Gaussians are again Gaussian!**

## Slide 9: 2D Gaussians — a new visualization

Four-panel visualization showing how to read a 2D Gaussian as a function of dimension index (preparing for the GP view).

*[Figure: 4-panel layout.]*

- **Top left:** contour plot of the joint $p(y_1, y_2)$. The vertical line $y_1 = 1$ slices the joint; pink markers show the conditional mean and $\pm$ std.dev. of $p(y_2 \mid y_1 = 1)$.
- **Bottom left:** the 1D conditional density $p(y_2 \mid y_1 = 1)$ plotted in blue, with its mean and $\pm$ std.dev. overlaid in pink, plus samples drawn from it (dots along the $y_2$ axis).
- **Top right:** alternative "stick-plot" view. $x$-axis is dimension index $\{1, 2\}$, $y$-axis is the value in that component. Shown: the fixed $y_1 = 1$ (red dot at $x=1$) and the conditional mean $\bar{p}(y_2 \mid y_1 = 1)$ at $x=2$ with vertical std.dev. bar.
- **Bottom right:** many samples from the same conditional, drawn as line segments connecting $(1, y_1)$ to $(2, y_2^{(s)})$ — these are the GP-style "sample paths" over a 2-dimensional index set.

The key takeaway: a 2D Gaussian conditioned on one component induces a fan of sample lines over the index set $\{1, 2\}$ — exactly the picture that generalizes to GPs over continuous index sets.

## Slide 10: Visualizing high-dimensional Gaussians

Same idea as slide 9, but now in 5 dimensions.

*[Figure: 4-panel layout, all using dimension index on the $x$-axis.]*

- **Top left:** 6 sample paths drawn from a 5-dimensional zero-mean Gaussian. Blue horizontal line at $0$ is the mean; magenta lines at $\pm 1$ mark $\sigma = 1$.
- **Bottom left:** conditional mean and $\pm$ std.dev of $p(y_4, y_5 \mid y_1 = -1, y_2 = 0, y_3 = 0.5)$. The first three indices are pinned (red dots); the conditional means at $y_4, y_5$ are shown with std.dev. bars.
- **Top right:** contour lines of the bivariate conditional $p(y_4, y_5 \mid y_1 = -1, y_2 = 0, y_3 = 0.5)$ in the $(y_4, y_5)$ plane.
- **Bottom right:** many sample paths drawn from the same conditional, connecting the three pinned values to sampled $(y_4, y_5)$ pairs.

Key takeaway: conditioning a high-dim Gaussian on a subset of components shrinks the uncertainty at the remaining indices to a posterior fan, which becomes the GP posterior in the limit.

## Slide 11: From covariance matrices to Gaussian processes

*[Figure: 4-panel sample-path visualization built from explicit covariance matrices, showing what happens as the index set is refined.]*

**Construction:** choose $n$ input points $\boldsymbol{x}_i$ at random $\to$ build covariance matrix $K$ with covariance function $k(\boldsymbol{x}, \boldsymbol{x}') = \exp\!\left(-\tfrac{1}{2 l^2} \|\boldsymbol{x} - \boldsymbol{x}'\|^2\right)$ $\to$ draw $\boldsymbol{f} \sim \mathcal{N}(\boldsymbol{0}, K)$ $\to$ plot as a function of inputs.

| Panel | Setup | Visual character |
|---|---|---|
| Top left | 8 samples, 6-dim, $x$-axis is dimension index | Jagged piecewise-linear lines connecting 6 points |
| Bottom left | 8 samples, viewed as $y = f(\boldsymbol{x})$ over 6 chosen inputs | Same data, plotted against the actual input values |
| Top right | 12 inputs | Smoother — more index points reveal more structure |
| Bottom right | 100 inputs | Effectively continuous smooth curves — the GP sample-path limit |

Takeaway: as $n$ grows, joining the sampled values across indices yields what increasingly looks like a sample from a distribution over functions.

## Slide 12: This looks similar to Kernel Regression...

*[Figure: same kernel ridge regression plot as slide 4 — green true $\sin(x)/x$, red noisy samples, blue $\hat{f}(x)$ — shown again to set up the GP–kernel regression connection that follows.]*

## Slide 13: Gaussian Processes

- **Gaussian Random Variable** (RV): $f \sim \mathcal{N}(\mu, \sigma^2)$.
- **Gaussian Random Vector:** collection of $n$ RVs, characterized by mean vector and covariance matrix: $\boldsymbol{f} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)$.
- **Gaussian Process:** infinite Gaussian random vector, every finite subset of which is jointly Gaussian distributed. **Continuous index**, e.g. time $t$ $\to$ **function $f(t)$**.
  - Fully specified by **mean function** $m(t) = \mathbb{E}[f(t)]$ and **covariance function** $k(t, t') = \mathbb{E}\!\left[(f(t) - m(t))(f(t') - m(t'))\right]$.
- In ML, we will focus on more general index sets $\boldsymbol{x} \in \mathbb{R}^d$ with **mean function** $m(\boldsymbol{x})$ and **covariance function** $k(\boldsymbol{x}, \boldsymbol{x}')$:

$$
f(\boldsymbol{x}) \sim \mathcal{GP}(m(\boldsymbol{x}), k(\boldsymbol{x}, \boldsymbol{x}')).
$$

## Slide 14: Visualizing Gaussian Processes — Sampling

- **Problem:** working with infinite vectors and covariance matrices is not very intuitive...
- **Solution:** evaluate the GP at a set of $n$ discrete times (or input vectors $\boldsymbol{x} \in \mathbb{R}^d$):
  - Choose $n$ **input points** $\boldsymbol{x}_i$ at random $\to$ matrix $X$
  - Build **covariance matrix** $K(X, X)$ with **covariance function** $k(\boldsymbol{x}_i, \boldsymbol{x}_j)$
  - **Sample** realizations of the Gaussian random vector $\boldsymbol{f} \sim \mathcal{N}(\boldsymbol{0}, K(X, X))$
  - Plot $\boldsymbol{f}$ as **function of inputs**.

## Slide 15: This is exactly what we have done here...

*[Figure: same 4-panel sample-path figure as slide 11 — 6, 8 (twice), and 100 inputs respectively — shown again to make explicit that the slide-11 construction is exactly GP sampling.]*

## Slide 16: From the Prior to the Posterior

GP defines distribution over functions $\to$ $\boldsymbol{f}$ evaluated at training points $X$ and $\boldsymbol{f}_*$ evaluated at test points $X_*$ are jointly Gaussian:

$$
\begin{bmatrix} \boldsymbol{f} \\ \boldsymbol{f}_* \end{bmatrix}
\sim \mathcal{N}\!\left(\boldsymbol{0},\;
\begin{bmatrix} K(X, X) & K(X, X_*) \\ K(X_*, X) & K(X_*, X_*) \end{bmatrix}\right) .
$$

**Posterior** $p(\boldsymbol{f}_* \mid X_*, X, \boldsymbol{f}(X))$: conditional of a Gaussian distribution.

Recall: let $\boldsymbol{x} \sim \mathcal{N}(\boldsymbol{\mu}, K)$, $\boldsymbol{x} = (\boldsymbol{x}_1, \boldsymbol{x}_2)^t$, $K$ block-partitioned. Then

$$
\boldsymbol{x}_2 \mid \boldsymbol{x}_1 \sim \mathcal{N}\!\left(\boldsymbol{\mu}_2 + K_{21} K_{11}^{-1} (\boldsymbol{f}_1 - \boldsymbol{\mu}_1),\; K_{22} - K_{21} K_{11}^{-1} K_{12}\right) .
$$

Applied to our block matrix:

$$
\begin{aligned}
\boldsymbol{f}_* \mid X_*, X, \boldsymbol{f} \;\sim\; \mathcal{N}\!\big(\;
& K(X_*, X) (K(X, X))^{-1} \boldsymbol{f}, \\
& K(X_*, X_*) - K(X_*, X) (K(X, X))^{-1} K(X, X_*) \big) .
\end{aligned}
$$

For only one test case:

$$
f_* \mid \boldsymbol{x}_*, X, \boldsymbol{f} \;\sim\; \mathcal{N}\!\left(\boldsymbol{k}_*^t K^{-1} \boldsymbol{f},\; k_{**} - \boldsymbol{k}_*^t K^{-1} \boldsymbol{k}_*\right) .
$$

## Slide 17: A simple extension — noisy observations

- Assume we have access only to noisy versions of function values: $y = f(\boldsymbol{x}) + \eta$, $\eta \sim \mathcal{N}(0, \sigma^2)$ (cf. initial example of **ridge regression**).
- Noise $\eta$ does not depend on data!
- Covariance of noisy observations $\boldsymbol{y}$ is sum of covariance of $\boldsymbol{f}$ and variance of noise: $\operatorname{cov}(\boldsymbol{y}) = K(X, X) + \sigma^2 I$.

$$
\begin{bmatrix} \boldsymbol{y} \\ \boldsymbol{f}_* \end{bmatrix}
\sim \mathcal{N}\!\left(\boldsymbol{0},\;
\begin{bmatrix} K(X, X) + \sigma^2 I & K(X, X_*) \\ K(X_*, X) & K(X_*, X_*) \end{bmatrix}\right) .
$$

$$
\begin{aligned}
\boldsymbol{f}_* \mid X_*, X, \boldsymbol{y} \;\sim\; \mathcal{N}\!\big(\;
& K(X_*, X) (K(X, X) + \sigma^2 I)^{-1} \boldsymbol{y}, \\
& K(X_*, X_*) - K(X_*, X) (K(X, X) + \sigma^2 I)^{-1} K(X, X_*) \big) .
\end{aligned}
$$

$$
f_* \mid \boldsymbol{x}_*, X, \boldsymbol{y} \;\sim\; \mathcal{N}\!\left(\boldsymbol{k}_*^t (K + \sigma^2 I)^{-1} \boldsymbol{y},\; k_{**} - \boldsymbol{k}_*^t (K + \sigma^2 I)^{-1} \boldsymbol{k}_*\right) .
$$

> **$\Rightarrow$ Posterior mean is solution of kernel ridge regression!**

## Slide 18: Noisy observations — examples

**Noisy observations:** $y = f(\boldsymbol{x}) + \eta$, $\eta \sim \mathcal{N}(0, \sigma^2)$.

**Mean predictions:** $\hat{\boldsymbol{f}}_* = K_*(K + \sigma^2 I)^{-1} \boldsymbol{y}$.

*[Figure: two examples side by side.]*

- **Left:** linear case. $f(x) = 0.5 x$ (green line) on $x \in [0, 1]$; black noisy observations sit around it with red vertical residual segments labelled $\sim \mathcal{N}(0, \sigma^2)$; blue line is the GP mean prediction $\hat{f}(x)$, slightly steeper than the truth because the GP fits the noisy slope.
- **Right:** the $\sin(x)/x$ example again with green truth, red noisy points, blue GP mean prediction — same picture as kernel ridge regression.

## Slide 19: Gaussian processes for regression

*[Figure: three-panel summary of GP regression on the $\sin(x)/x$ benchmark.]*

Setup: 11 training points generated as $y = \sin(x)/x + \nu$, $\nu \sim \mathcal{N}(0, 0.01)$. Covariance $k(\boldsymbol{x}_p, \boldsymbol{x}_q) = \exp\!\left(-\tfrac{1}{2 l^2} \|\boldsymbol{x}_p - \boldsymbol{x}_q\|^2\right) + \sigma^2 \delta_{p, q}$. 100 test points uniformly chosen from $[-10, 10]$ $\to$ matrix $X_*$.

- **Left:** mean prediction $\mathbb{E}[\boldsymbol{f}_* \mid X_*, X, \boldsymbol{y}]$ in blue, $\pm$ std.dev. envelope in magenta, true $\sin(x)/x$ in green, red dots are training data. Uncertainty band tightens around training points and widens between/beyond them.
- **Middle:** ~30 sample functions drawn from the **posterior** $\boldsymbol{f}_* \mid X_*, X, \boldsymbol{y}$ — they all pass tightly through the training points and fan out where data is absent.
- **Right:** sample functions drawn from the **prior** $\boldsymbol{f} \sim \mathcal{N}(\boldsymbol{0}, K(X, X))$ — wandering smooth curves with no constraint, contained in $\pm \sigma$ band.

## Slide 20: Covariance Functions

- A GP specifies a distribution over functions $f(\boldsymbol{x})$, characterized by **mean function** $m(\boldsymbol{x})$ and **covariance function** $k(\boldsymbol{x}_i, \boldsymbol{x}_j)$.
- Finite subset evaluated at $n$ inputs $\to$ Gaussian distribution: $\boldsymbol{f}(X) = (f(\boldsymbol{x}_1), \ldots, f(\boldsymbol{x}_n))^t \sim \mathcal{N}(\boldsymbol{\mu}, K)$, where $K$ is the covariance matrix with entries $K_{ij} = k(\boldsymbol{x}_i, \boldsymbol{x}_j)$.
- Covariance matrices are **symmetric positive semi-definite:** $K_{ij} = K_{ji}$ and $\boldsymbol{x}^t K \boldsymbol{x} \geq 0$, $\forall \boldsymbol{x}$.
- We already know that **Mercer kernels** have this property $\to$ all Mercer kernels define proper covariance functions in GPs.
- Kernels frequently have **additional parameters**.
- The **noise variance** in the observation model $y = f(\boldsymbol{x}) + \eta$, $\eta \sim \mathcal{N}(0, \sigma^2)$ is another parameter.
- How should we choose these parameters? $\to$ **model selection**.

## Slide 21: Model Selection

Sweep over the length scale $l$ in the RBF covariance $k(\boldsymbol{x}, \boldsymbol{x}') = \exp\!\left(-\tfrac{1}{2 l^2} \|\boldsymbol{x} - \boldsymbol{x}'\|^2\right)$, drawing one sample $\boldsymbol{f} \sim \mathcal{N}(\boldsymbol{0}, K(X, X))$ over a 2D input grid $X \subset [-4, 4]^2$ for each setting.

*[Figure: 4-panel parameter sweep, each panel a 3D surface over the $(x_1, x_2)$ plane.]*

| Panel | Length scale $l$ | Surface character |
|---|---|---|
| Top left | $10^{-0.5}$ (small) | Highly varying, jagged surface |
| Bottom left | $10^{0}$ | Smoother, a few hills and valleys |
| Top right | $10^{0.5}$ | Even smoother, broad gentle features |
| Bottom right | $10^{1}$ | Almost linear / nearly flat surface |

Takeaway: the length scale controls smoothness — short $l$ gives wiggly samples, long $l$ gives essentially linear samples.

## Slide 22: Model Selection (2)

- How to select the parameters?
- One possibility: maximize **marginal likelihood:**

$$
p(\boldsymbol{y} \mid X) = \int p(\boldsymbol{y} \mid \boldsymbol{f}, X) \, p(\boldsymbol{f} \mid X) \, d\boldsymbol{f} .
$$

- We do not need to integrate: we know that $\boldsymbol{f} \mid X \sim \mathcal{N}(\boldsymbol{0}, K)$ and $\boldsymbol{y} = \boldsymbol{f} + \boldsymbol{\eta}$, $\boldsymbol{\eta} \sim \mathcal{N}(\boldsymbol{0}, \sigma^2 I)$. Since $\boldsymbol{\eta}$ does not depend on $X$, the variances simply add:

$$
\boldsymbol{y} \mid X \sim \mathcal{N}(\boldsymbol{0}, K + \sigma^2 I) .
$$

- Possible strategy: select parameters on a grid and choose maximum.
- Or: compute derivatives of marginal likelihood and use gradient descent.

## Slide 23: Model Selection (3)

**Example problem:** $y = \sin(x)/x + \eta$, $\eta \sim \mathcal{N}(0, 0.01)$.

**Log marginal likelihood:** $\log \mathcal{N}(\boldsymbol{0}, K + \sigma^2 I) =$

$$
\underbrace{-\tfrac{1}{2} \boldsymbol{y}^t (K + \sigma^2 I)^{-1} \boldsymbol{y}}_{\text{data fit}}
\;-\; \underbrace{\tfrac{1}{2} \log |K + \sigma^2 I|}_{\text{complexity penalty}}
\;-\; \underbrace{\tfrac{n}{2} \log(2\pi)}_{\text{norm. constant}} .
$$

**2d-Example with Gaussian RBF:**

$$
(K + \sigma^2 I) = \begin{pmatrix} 1 + \sigma^2 & a \\ a & 1 + \sigma^2 \end{pmatrix}
\;\Rightarrow\; |K + \sigma^2 I| = (1 + \sigma^2)^2 - a^2 > 0 .
$$

Note that $a \to 0$ if length scale $l \to 0$ $\to$ complexity penalty has high values for small length scales. Matrix inverse includes a dominating factor $|K + \sigma^2 I|^{-1}$ $\to$ data fit term also high for small $l$.

## Slide 24: Model Selection (4)

Fixing $\sigma^2 = 0.01$ and **varying length scale $l$** (note: the $x$-axis is $\log l$).

*[Figure: three log-likelihood components plotted against $\log l \in [-1, 1]$.]*

- **Green curve — neg. complexity penalty:** monotonically increasing in $\log l$, plateauing around $+40$ for large $l$. Long length scales give simple (low-complexity) functions.
- **Blue curve — data fit:** roughly constant, mildly negative at small $l$, then crashes downward for large $l$ (around $\log l > 0.5$). Long length scales can't fit the wiggly data.
- **Red curve — marginal likelihood (sum of green + blue + constant):** peaks around $\log l \approx 0.5$ — the trade-off optimum between fit and complexity.

## Slide 25: Model Selection (5)

Fixing length scale $\log(l) = 0.5$ and **varying the noise level $\sigma^2$** (the $x$-axis is $\log \sigma^2$).

*[Figure: same three components plotted against $\log \sigma^2 \in [-3, 1]$.]*

- **Green — neg. complexity penalty:** monotonically decreasing line. More noise variance is treated as more "freedom" / lower model complexity penalty.
- **Blue — data fit:** rises sharply from very negative values at small $\sigma^2$, plateaus near $0$ for moderate-to-large $\sigma^2$. With too little assumed noise, the model cannot explain the data.
- **Red — marginal likelihood:** peaks around $\log \sigma^2 \approx -2$ (i.e. $\sigma^2 \approx 0.01$, matching the data-generating noise).

## Slide 26: Model Selection (6)

**Varying both $\sigma^2$ and $l$.**

*[Figure: 2D log-likelihood landscape over $(\log l, \log \sigma^2) \in [-1, 1] \times [-3, 1]$, shown as a heatmap with contour lines. A clear single peak (lighter colour, contour labelled around $+5$) sits near $(\log l, \log \sigma^2) \approx (0.4, -2)$, consistent with the 1D slices in slides 24–25. The likelihood drops off steeply at small $l$ / small $\sigma^2$ and gently for large $l$ / large $\sigma^2$.]*

## Slide 27: Classification — Basket Ball Example

*[Figure: 1D classification example. $x$-axis: distance to basket; $y$-axis: hit (1) or miss (0). Black dots show outcomes — clusters at $y = 1$ for short distances and $y = 0$ for long distances. Steep blue line is a linear activation $f(x) = w^t x$, which crosses outside $[0, 1]$ and so is unsuitable as a probability. The red curve is the logistic transfer function applied to the linear activation, smoothly mapping into $(0, 1)$. Adapted from Fig. 7.5.1 in B. Flury, A first course in multivariate statistics, Springer 1997.]*

## Slide 28: Classical Logistic Regression

- Targets $y \in \{0, 1\}$ $\to$ Bernoulli RV with "success probability" $\pi(\boldsymbol{x}) = P(1 \mid \boldsymbol{x})$.
- **Likelihood:** $P(\boldsymbol{y} \mid X, f) = \prod_{i=1}^n \pi_f(\boldsymbol{x}_i)^{y_i} (1 - \pi_f(\boldsymbol{x}_i))^{1 - y_i}$.
- **Linear logistic regression:** unbounded $f(\boldsymbol{x}) = \boldsymbol{w}^t \boldsymbol{x}$ ("activation").
- **Bounded estimates:** pass $f(\boldsymbol{x})$ through **logistic transfer function** $\sigma(f(\boldsymbol{x})) = \dfrac{e^{f(\boldsymbol{x})}}{1 + e^{f(\boldsymbol{x})}} = \dfrac{1}{1 + e^{-f(\boldsymbol{x})}}$ and set $\pi_f(\boldsymbol{x}) = \sigma(f(\boldsymbol{x}))$.
- Use gradient-based methods for finding $\hat{\boldsymbol{w}}$ that maximizes the log posterior.
- **Kernel trick:** expand $\boldsymbol{w} = X^t \boldsymbol{\alpha}$, substitute dot products by kernel function $k(\boldsymbol{x}, \boldsymbol{x}')$ $\to$ **kernel logistic regression**.

## Slide 29: GP Classification

- Place GP prior over "**latent**" function $f(\boldsymbol{x}) \sim \mathcal{GP}(0, k(\boldsymbol{x}, \boldsymbol{x}'))$.
- "Squash" it through logistic function $\to$ prior on $\pi(\boldsymbol{x}) = \sigma(f(\boldsymbol{x}))$.

*[Figure: two side-by-side plots over a 1D input axis (Rasmussen & Williams, 2006). Left: a sample latent function $f(x)$, freely ranging across roughly $[-5, 4]$. Right: the corresponding $\pi(x) = \sigma(f(x))$, which lies in $(0, 1)$ — essentially a step-and-bump version of $f$, saturating near 0 and 1 wherever $f$ is far from zero.]*

- **Problem:** Bernoulli likelihood $\to$ predictive distribution $p(y_* = 1 \mid X, \boldsymbol{y}, \boldsymbol{x}_*)$ cannot be calculated analytically.
- Possible **solution:** use **Laplace approximation** of posterior $p(\boldsymbol{f} \mid X, \boldsymbol{y})$.

## Slide 30: GP Classification using Laplace's approximation

- Prior $\boldsymbol{f} \mid X \sim \mathcal{N}(\boldsymbol{0}, K)$. **Bernoulli likelihood:**

$$
p(\boldsymbol{y} \mid X, \boldsymbol{f}) = \prod_{i=1}^n \sigma(f(\boldsymbol{x}_i))^{y_i} (1 - \sigma(f(\boldsymbol{x}_i)))^{1 - y_i} .
$$

- Gaussian approximation of posterior:

$$
p(\boldsymbol{f} \mid X, \boldsymbol{y}) \approx \mathcal{N}(\hat{\boldsymbol{f}}, H^{-1}) .
$$

- **Predictions:** compute

$$
p(y_* = 1 \mid \boldsymbol{y}, \boldsymbol{x}_*, X) = \int \sigma(f_*) \, p\underbrace{(f_* \mid \boldsymbol{y}, \boldsymbol{x}_*, X)}_{\text{latent function at }\boldsymbol{x}_*} \, df_* = \mathbb{E}_{p(f_* \mid \boldsymbol{y}, \boldsymbol{x}_*, X)}(\sigma) .
$$

*[Figure: graphical model for GP classification. Three layers of nodes from bottom to top — bottom row: input nodes $\boldsymbol{x}_1, \boldsymbol{x}_2, \ldots, \boldsymbol{x}_n, \boldsymbol{x}_*$; middle row: latent function values $f_1, f_2, \ldots, f_n, f_*$, all interconnected horizontally to indicate the GP-induced joint Gaussian over latents; sigmoid (logistic) nodes above each $f_i$; top row: observed binary outcomes $y_1, \ldots, y_n$ and the unknown $y_*$. Each $\boldsymbol{x}_i \to f_i \to \sigma \to y_i$.]*

## Slide 31: GP Classification using Laplace's approximation (2)

First **predict latent function** at test case $\boldsymbol{x}_*$:

$$
\begin{aligned}
p(f_* \mid \boldsymbol{y}, \boldsymbol{x}_*, X) &= \int \underbrace{p(f_* \mid \boldsymbol{f}, \boldsymbol{x}_*, X)}_{\text{Gaussian}} \, \underbrace{p(\boldsymbol{f} \mid X, \boldsymbol{y})}_{\text{approx.\ Gaussian }\mathcal{N}(\hat{\boldsymbol{f}}, H^{-1})} \, d\boldsymbol{f} \\
&\approx \mathcal{N}(\mu_*, \sigma_*), \quad \text{with} \\
\mu_* &= \boldsymbol{k}_*^t K^{-1} \hat{\boldsymbol{f}}, \\
\sigma_* &= k_{**} - \boldsymbol{k}_*^t \tilde{K}^{-1} \boldsymbol{k}_* .
\end{aligned}
$$

Then use **Monte Carlo approximation:**

$$
p(y_* \mid \boldsymbol{y}, \boldsymbol{x}_*, X) = \mathbb{E}_{p(f_* \mid \boldsymbol{y}, \boldsymbol{x}_*, X)}(\sigma) \approx \frac{1}{S} \sum_{s=1}^S \sigma(f_*^s(\boldsymbol{x}_*)),
$$

where $f_*^s$ are samples from the (approximated) distribution over latent function values.

## Slide 32: GPs and Neural networks

Consider a neural network with one hidden layer of $n_H$ units:

$$
f(\boldsymbol{x}) = b + \sum_{j=1}^{n_H} v_j \, g(\boldsymbol{x}; \boldsymbol{u}_j) .
$$

*[Figure: feed-forward network with two input units $x_1, x_2$ on the left, a single hidden layer of multiple units in the middle (one highlighted, computing $g(\boldsymbol{u}_j^t \boldsymbol{x})$ from edges $u_{j1} x_1, u_{j2} x_2$), and an output summation node $\Sigma$ on the right with bias $b$ and output weights $v_j$.]*

- **Bayesian treatment: all weights are considered as RVs** for which we define **prior distributions**: zero-mean Gaussian priors for $b$ and $v$, and for components of the weight vector $\boldsymbol{u}_j$ at the $j$-th hidden unit.
- What is the asymptotic distribution of $f(\boldsymbol{x})$, as $n_H \to \infty$?

## Slide 33: GPs and Neural networks (2)

> **NN-GP kernel (Neal 1996, Williams 1998).** A MLP with one hidden layer of infinite width, which has Gaussian priors on all parameters, converges to a Gaussian process with a well-defined covariance function (extensions to deep MLPs, CNNs etc. exist).

- Network with $n_H$ hidden units implements function $f(\boldsymbol{x}) = b + \sum_{j=1}^{n_H} v_j g(\boldsymbol{x}; \boldsymbol{u}_j)$, $\;g(\boldsymbol{x}; \boldsymbol{u}_j) = \varphi(u_{j0} + \boldsymbol{x}^t \boldsymbol{u}_j)$.
- Priors: $b \sim \mathcal{N}(0, \sigma_b^2)$, $v_j \sim \mathcal{N}(0, \sigma_v^2)$, $\boldsymbol{u}_j \sim \mathcal{N}(\boldsymbol{0}, \Sigma_u)$ $\forall j = 1, \ldots, n_H$.
- Let $\boldsymbol{\theta} = \{b, v_j, \boldsymbol{u}_j\}$ be all the parameters.

**Mean of network output:**

$$
\begin{aligned}
\mathbb{E}_{\boldsymbol{\theta}}[f(\boldsymbol{x})]
&= \overbrace{\mathbb{E}_{\boldsymbol{\theta}}[b]}^{=\,0} + \sum_{j=1}^{n_H} \mathbb{E}_{\boldsymbol{\theta}}[v_j \, g(\boldsymbol{x}; \boldsymbol{u}_j)] \\
&\stackrel{(v\text{ indep.\ of }u)}{=} \sum_{j=1}^{n_H} \underbrace{\mathbb{E}_{\boldsymbol{\theta}}[v_j]}_{=\,0} \mathbb{E}_{\boldsymbol{u}}[g(\boldsymbol{x}; \boldsymbol{u}_j)] = 0 .
\end{aligned}
$$

## Slide 34: GPs and Neural networks — Covariance

Covariance when the function is applied to two inputs:

$$
\begin{aligned}
\mathbb{E}_{\boldsymbol{\theta}}[f(\boldsymbol{x}) f(\boldsymbol{x}')]
&= \mathbb{E}_{\boldsymbol{\theta}}\!\left[\Big(b + \sum_{j=1}^{n_H} v_j g_j(\boldsymbol{x})\Big)\Big(b + \sum_{j=1}^{n_H} v_j g_j(\boldsymbol{x}')\Big)\right] \\
&= \sigma_b^2 + \sum_{j=1}^{n_H} \mathbb{E}_{\boldsymbol{\theta}}[v_j^2] \, \mathbb{E}_{\boldsymbol{u}}[g(\boldsymbol{x}; \boldsymbol{u}_j) \, g(\boldsymbol{x}'; \boldsymbol{u}_j)] \\
&= \sigma_b^2 + \sigma_v^2 n_H \, \mathbb{E}_{\boldsymbol{u}}[g(\boldsymbol{x}; \boldsymbol{u}) \, g(\boldsymbol{x}'; \boldsymbol{u})] ,
\end{aligned}
$$

because all of the hidden units are identically distributed.

- Let $n_H \to \infty$. Scale magnitude of output by defining $\sigma_v^2 = \dfrac{\omega}{n_H}$.
- Input to the output neuron is an **infinite sum over i.i.d. RVs.** $\to$ **central limit theorem** $\to$ for a single input $\boldsymbol{x}$: Gaussian distribution $f(\boldsymbol{x}) \sim \mathcal{N}(0, \sigma_b^2 + \omega \, \mathbb{E}_{\boldsymbol{u}}[g(\boldsymbol{x})^2])$.
- Collection of $n$ inputs $\boldsymbol{x}_i$ $\to$ joint distribution: multivariate zero-mean Gaussian with covariance $\sigma_b^2 + \omega \, \mathbb{E}_{\boldsymbol{u}}[g(\boldsymbol{x}) g(\boldsymbol{x}')] := k_{\text{NN-GP}}(\boldsymbol{x}, \boldsymbol{x}')$.
- For some activations $\varphi$, NN-GP kernel can be computed analytically.

## Slide 35: Summary

- **GPs: fully probabilistic models** $\to$ posterior $p(\boldsymbol{f}_* \mid X, \boldsymbol{y}, \boldsymbol{x}_*)$.
- Uniquely defined by specifying **covariance function**.
- **Mathematically simple:** we only need to calculate **conditionals of Gaussians**!
- **Connections:**
  - regression: $\operatorname{MAP}(\mathrm{GP}_r) = $ kernel ridge regression.
  - $\mathrm{GP}_c \approx$ probabilistic version of SVM.
- Networks of infinite width can be interpreted as **Gaussian Processes with the NN-GP kernel.** It is also possible to derive kernels from networks **after training: Neural Tangent Kernel.**
