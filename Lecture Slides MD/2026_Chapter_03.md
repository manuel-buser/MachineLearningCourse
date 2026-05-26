---
course: Machine Learning
semester: Spring 2026
lecturer: Volker Roth
institution: University of Basel
document: Chapter 3 — Regression
slides: 62
topics:
  - Multivariate Normal distribution and affine transformations
  - Linear Gaussian regression and least squares as MLE
  - Frequentist confidence limits and the standard parametric rate
  - Basis functions and additive models
  - Bayesian regression: prior, posterior, posterior predictive
  - MAP estimation, ridge regression, Tikhonov regularization
  - Marginal likelihood, model selection, Bayesian score
  - Laplace's approximation and the Bayesian Information Criterion (BIC)
  - Minimum Description Length interpretation of BIC
  - Sparse models, Bayesian variable selection, spike-and-slab prior
  - $\ell_0$, $\ell_1$, and general $\ell_p$ vector norms
  - Lasso, subgradients, soft thresholding, coordinate-wise descent
references:
  - "Hastie, Tibshirani, Friedman: The Elements of Statistical Learning. Springer (Fig. 3.2)"
  - "K. Murphy: Machine Learning. MIT Press 2012 (Figs. 1.7, 7.12, 13.1, 13.4, 13.5)"
  - "Mitchell, T.J. and Beauchamp, J.J. (1988): Bayesian variable selection in linear regression"
  - "<https://commons.wikimedia.org/w/index.php?curid=17428655> (vector $\\ell_p$ norms figure, Quartl, CC BY-SA 3.0)"
---

> **Source PDF note.** The source's slide footer numbers PDF page 47 and PDF page 48 both as "47 / 62". This appears to be a duplicate slide-number bug in the source rather than missing content. Treated below as Slide 47 and Slide 47 (cont'd). All 62 logical slides are present.

## Slide 1: Title

Machine Learning. Volker Roth, Department of Mathematics & Computer Science, University of Basel.

## Slide 2: Chapter 3 — Regression (cover)

*[Figure: scatterplot of ~15 points $(x_i, y_i)$ with $x \in [-1.5, 1.5]$ and $y \in [-1, 4]$. Red line is the least-squares fit. Two green lines through the same central pivot show the slopes corresponding to the upper and lower 95% confidence limits. Same plot reappears as Slide 14. Caption: "Least-squares fit (red) and two lines with slopes according to upper (lower) 95% confidence limit (green)."]*

## Slide 3: Common continuous distributions — Multivariate Normal

The multivariate normal distribution of a $k$-dimensional random vector $\mathbf{X} = (X_1, \ldots, X_k)^\top$ is written

$$\mathbf{X} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma),$$

with $k$-dimensional **mean vector**

$$\boldsymbol{\mu} = \mathbb{E}[\mathbf{X}] = [\mathbb{E}[X_1], \mathbb{E}[X_2], \ldots, \mathbb{E}[X_k]]^\top$$

and $k \times k$ **covariance matrix**

$$\Sigma := \mathbb{E}[(\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^\top] = [\operatorname{Cov}[X_i, X_j];\; 1 \le i, j \le k],$$

where $\operatorname{Cov}[X_i, X_j] = \mathbb{E}[(X_i - \mu_i)(X_j - \mu_j)]$.

The inverse of the covariance matrix is called the **precision matrix**.

The pdf is

$$p(x_1, \ldots, x_k \mid \boldsymbol{\mu}, \Sigma) = \frac{1}{\sqrt{(2\pi)^k |\Sigma|}} \exp\!\left(-\tfrac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^\top \Sigma^{-1} (\mathbf{x} - \boldsymbol{\mu})\right).$$

## Slide 4: The multivariate Normal distribution — affine transformations

*[Figure: two panels of a 2D Gaussian. Left: contour plot in the $(x_1, x_2)$ plane showing concentric tilted ellipses (correlated covariance), centred at the origin, with level sets labelled 0.05–0.35. Right: 3D mesh surface of the same density over $x \in [-2, 2]^2$, $z \in [0, 0.35]$.]*

**Affine transformations.** If $\mathbf{Y} = \mathbf{c} + B\mathbf{X}$ is an affine transformation of $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\mu}, \Sigma)$, then

$$\mathbf{Y} \sim \mathcal{N}\!\left(\mathbf{c} + B\boldsymbol{\mu},\; B \Sigma B^\top\right).$$

**Why?**

$$\begin{aligned}
\boldsymbol{\mu}_\mathbf{Y} &= \mathbb{E}[\mathbf{c} + B\mathbf{X}] = \mathbf{c} + B\,\mathbb{E}[\mathbf{X}] = \mathbf{c} + B\boldsymbol{\mu}, \\
\Sigma_\mathbf{Y} &= \mathbb{E}\!\left[(\mathbf{c} + B\mathbf{X} - \mathbf{c} - B\boldsymbol{\mu})(\mathbf{c} + B\mathbf{X} - \mathbf{c} - B\boldsymbol{\mu})^\top\right] \\
&= \mathbb{E}\!\left[B(\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^\top B^\top\right] = B\Sigma B^\top.
\end{aligned}$$

## Slide 5: The multivariate normal distribution — covariance regimes

2D Gaussian:

$$p(\mathbf{x} \mid \boldsymbol{\mu} = \mathbf{0}, \Sigma) = \tfrac{1}{\sqrt{2\pi |\Sigma|}} \exp\!\left(-\tfrac{1}{2} \mathbf{x}^\top \Sigma^{-1} \mathbf{x}\right).$$

**Covariance** ("co-variance") measures how much two random variables vary together: positive → positive linear coherence; negative → negative linear coherence; $0$ → no linear coherence.

*[Figure: 2×2 grid of contour plots showing 2D Gaussians for four covariance matrices. The takeaway is how the contour orientation and elongation depend on $\Sigma$:]*

| Panel | $\Sigma$ | Contour shape |
|---|---|---|
| Top-left | $\begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}$ | Concentric circles (uncorrelated, equal variance) |
| Top-right | $\begin{pmatrix} 1.0 & 0.5 \\ 0.5 & 1.0 \end{pmatrix}$ | Mildly tilted ellipses, positive slope |
| Bottom-left | $\begin{pmatrix} 1.00 & 0.95 \\ 0.95 & 1.00 \end{pmatrix}$ | Highly elongated ellipses along $y = x$ |
| Bottom-right | $\begin{pmatrix} 1.00 & -0.8 \\ -0.8 & 1.00 \end{pmatrix}$ | Elongated ellipses along $y = -x$ |

## Slide 6: Regression basics

In regression we assume that a response variable $y \in \mathbb{R}$ is a noisy function of the input $\mathbf{x} \in \mathbb{R}^d$:

$$y = f(\mathbf{x}) + \eta.$$

We often assume $f$ is linear, $f(\mathbf{x}) = \mathbf{w}^\top \mathbf{x}$, and that $\eta \sim \mathcal{N}(0, \sigma^2)$. Equivalently,

$$p(y \mid \mathbf{x}) = \mathcal{N}(\mu(\mathbf{x}), \sigma^2), \quad \mu(\mathbf{x}) = \mathbf{w}^\top \mathbf{x}.$$

In one dimension: $\mu(x) = w_0 + w_1 x$ with augmented $\mathbf{x} = (1, x)$. $w_0$ is the **intercept** (bias term), $w_1$ is the **slope**. If $w_1 > 0$ we expect the output to increase as the input increases.

## Slide 7: Linear Gaussian regression

*[Figure: cartoon of 1D linear regression. Horizontal axis "Inputs", vertical axis "Targets". Yellow dots are training points scattered around a blue line $f(x) = w_0 + w_1 x$, which intercepts the $y$-axis at $f(0) = w_0$. A vertical dashed line marks $x = x_1$. A green Gaussian curve sits sideways at $x = x_1$, illustrating the conditional density $p(y \mid x = x_1)$ centred at $f(x_1) = \mathbb{E}[y \mid x = x_1]$. A pink point at $y_1 = f(x_1) + \eta$ shows a sample, with $\eta \sim \mathcal{N}(0, \sigma^2)$. Takeaway: the line is the conditional mean and the noise pushes individual targets off it.]*

## Slide 8: Least Squares and Maximum Likelihood

Fit $n$ data points $(\mathbf{x}_i, y_i)$ to a model with $d+1$ parameters $w_j,\; j = 0, \ldots, d$.

- Notation: $\mathbf{x} \leftarrow (1, \mathbf{x}) \to w_0$ is the intercept.
- **Frequentist view:** $\mathbf{w}$ is an unknown parameter vector, not a random variable.
- We assume the $n$ observations are iid.
- **Linear model:** $y_i = \mathbf{w}^\top \mathbf{x}_i + \eta_i,\; \eta_i \sim \mathcal{N}(0, \sigma^2)$. Observed $y_i$ generated from a normal distribution centred at $\mathbf{w}^\top \mathbf{x}_i$.
- The model predicts a linear relationship between conditional expectation of observations $y_i$ and inputs $\mathbf{x}_i$:

$$\mathbb{E}[y_i \mid \mathbf{x}_i] = w_0 + w_1 x_{i1} + \cdots + w_d x_{id} = \mathbf{w}^\top \mathbf{x}_i = f(\mathbf{x}_i; \mathbf{w}).$$

Note: the expectation operator is linear and $\mathbb{E}[\eta_i] = 0$.

> **Regression function = conditional expectation.**

## Slide 9: LS and Maximum Likelihood

**Likelihood function** — conditional probability of all observed $y_i$ given their explanation, treated as a function of $\mathbf{w}$:

$$L(\mathbf{w}) \propto \prod_i \exp\!\left(-\tfrac{1}{2\sigma^2}(y_i - \mathbf{w}^\top \mathbf{x}_i)^2\right).$$

**Maximizing $L$ = finding model that best explains observations:**

$$\begin{aligned}
\hat{\mathbf{w}} &= \arg\max_{\mathbf{w}} L(\mathbf{w}) = \arg\min_{\mathbf{w}}[-L(\mathbf{w})] = \arg\min_{\mathbf{w}}[-\log L(\mathbf{w})] \\
&= \arg\min_{\mathbf{w}} \sum_i (y_i - \mathbf{w}^\top \mathbf{x}_i)^2.
\end{aligned}$$

> **Least-squares fit = ML estimate under Gaussian error model.**

$\hat{\mathbf{w}}_{\text{MLE}}$ minimizes the **residual sum of squares**

$$\operatorname{RSS}(\mathbf{w}) = \sum_{i=1}^n r_i^2 = \sum_{i=1}^n [y_i - f(\mathbf{x}_i; \mathbf{w})]^2 = \|\mathbf{y} - X\mathbf{w}\|^2.$$

## Slide 10: LS and Maximum Likelihood — the normal equations

Finding the optimal weights:

$$\frac{\partial \operatorname{RSS}(\mathbf{w})}{\partial \mathbf{w}} = \frac{\partial}{\partial \mathbf{w}}\!\left[\mathbf{y}^\top \mathbf{y} - 2\mathbf{y}^\top X \mathbf{w} + \mathbf{w}^\top X^\top X \mathbf{w}\right] \stackrel{!}{=} \mathbf{0}.$$

Using the matrix-calculus identities

$$\frac{\partial}{\partial \mathbf{x}} \mathbf{y}^\top \mathbf{x} = \mathbf{y}, \qquad \frac{\partial}{\partial \mathbf{x}} \mathbf{x}^\top M \mathbf{x} = 2 M \mathbf{x} \;\;\text{($M$ symmetric)},$$

we arrive at

$$\hat{\mathbf{w}} = (X^\top X)^{-1} X^\top \mathbf{y}.$$

## Slide 11: Least squares regression — Geometry

The **residual** is $\mathbf{r} = \mathbf{y} - X\mathbf{w}$. The **gradient at $\mathbf{w} = \hat{\mathbf{w}}$ vanishes**:

$$\hat{\mathbf{w}} = (X^\top X)^{-1} X^\top \mathbf{y} \;\Rightarrow\; X^\top(\mathbf{y} - X\hat{\mathbf{w}}) = X^\top \mathbf{r} = \mathbf{0}.$$

Hence $\sum_{i=1}^n X_{ij} r_i = 0$ for all $j = 0, 1, \ldots, d$.

> **Residual is orthogonal to every input dimension $X_{\bullet j}$.**

*[Figure: 3D geometric picture (adapted from Fig. 3.2, Hastie/Tibshirani/Friedman). A yellow triangle in 3D represents the column-space plane spanned by two input columns $X_{[\cdot,1]}$ and $X_{[\cdot,2]}$ (cyan vector). The target vector $\mathbf{y}$ (red) sticks up out of this plane; a red dashed line shows its perpendicular drop to the prediction $\hat{\mathbf{y}}$ inside the plane. The right-angle tick at $\hat{\mathbf{y}}$ emphasizes that $\hat{\mathbf{y}}$ is the orthogonal projection of $\mathbf{y}$ onto $\operatorname{span}(X)$, so the residual $\mathbf{y} - \hat{\mathbf{y}}$ is perpendicular to every column of $X$.]*

## Slide 12: Frequentist confidence limits

**Recall:** $y_i = f(\mathbf{x}_i; \mathbf{w}) + \eta_i$ with independent Gaussian noise. In matrix-vector form $\mathbf{y} = X\mathbf{w} + \boldsymbol{\eta}$ with $\boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, \sigma^2 I_n)$.

$$\begin{aligned}
\hat{\mathbf{w}} &= (X^\top X)^{-1} X^\top \mathbf{y} \\
&= (X^\top X)^{-1} X^\top X \mathbf{w} + (X^\top X)^{-1} X^\top \boldsymbol{\eta} \\
&= \mathbf{w} + (X^\top X)^{-1} X^\top \boldsymbol{\eta}, \\
\Rightarrow \hat{\mathbf{w}} - \mathbf{w} &= (X^\top X)^{-1} X^\top \boldsymbol{\eta} =: A \boldsymbol{\eta}.
\end{aligned}$$

**Linear functions of normals are normal:** $\boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, \sigma^2 I_n) \Rightarrow A\boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, \sigma^2 A A^\top)$.

Here $A = (X^\top X)^{-1} X^\top$, so $A A^\top = (X^\top X)^{-1}$.

Conditioned on $X$ and $\sigma^2$:

$$\hat{\mathbf{w}} - \mathbf{w} \mid X, \sigma^2 \sim \mathcal{N}\!\left(\mathbf{0},\; \sigma^2 (X^\top X)^{-1}\right).$$

## Slide 13: Frequentist confidence limits — derivation

Distribution completely specified $\to$ **confidence limits**. For the $k$-th component:

$$\hat{w}_k - w_k \sim \mathcal{N}(0, \sigma^2 S^{kk}),$$

where $S^{kk}$ denotes the $k$-th diagonal element of $(X^\top X)^{-1}$.

Thus $z_k$ is standard normal:

$$z_k := (w_k - \hat{w}_k) / \sqrt{\sigma^2 S^{kk}} \sim \mathcal{N}(0, 1).$$

CDF:

$$P(z_k < k_c) = \frac{1}{\sqrt{2\pi}} \int_{-\infty}^{k_c} e^{-t^2/2}\, dt =: \Phi(k_c) = 1 - c.$$

**Upper limit** for $w_k$:

$$\begin{aligned}
P(z_k < k_c) &= P\!\left(\sqrt{\sigma^2 S^{kk}}\, z_k < \sqrt{\sigma^2 S^{kk}}\, k_c\right) \\
&= P\!\left(w_k - (w_k - \hat{w}_k) > w_k - \sqrt{\sigma^2 S^{kk}}\, k_c\right) \\
&= P\!\left(\hat{w}_k > w_k - \sqrt{\sigma^2 S^{kk}}\, k_c\right) \\
&= P\!\left(w_k < \hat{w}_k + \sqrt{\sigma^2 S^{kk}}\, k_c\right) = 1 - c.
\end{aligned}$$

The same argument with $z_k' = -z_k \to$ **lower limit**.

## Slide 14: Frequentist confidence limits — example plot

*[Figure: same scatterplot as Slide 2. Red least-squares fit, two green lines pivoting through the centroid showing the slopes at the 95% upper and lower confidence limits. Pedagogical point: the slope estimate has a confidence interval, and the green lines show the family of plausible slopes consistent with the data at the 95% level.]*

## Slide 15: Standard parametric rate

Assume parameters estimated from $n$ samples:

$$\begin{aligned}
(\hat{\mathbf{w}}_n - \mathbf{w}) &\sim \mathcal{N}\!\left(\mathbf{0},\; \sigma^2 (X^\top X)^{-1}\right) \\
&= \mathcal{N}\!\left(\mathbf{0},\; \sigma^2 (X^\top X / n)^{-1} \cdot 1/n\right), \\
\sqrt{n}(\hat{\mathbf{w}}_n - \mathbf{w}) &\sim \mathcal{N}\!\left(\mathbf{0},\; \sigma^2 \underbrace{(X^\top X / n)}_{\xrightarrow{n \to \infty} \Sigma}^{-1}\right).
\end{aligned}$$

Since for $n \to \infty$, $X^\top X / n \to \Sigma = \text{const}$, this means

> **$\hat{\mathbf{w}}_n$ converges to $\mathbf{w}$ at a rate of $1/\sqrt{n}$.**

This is a very general result that holds in an asymptotic sense even without assuming normality, due to the **central limit theorem**. Because of its universality, it is called the **standard parametric rate**.

Equivalent statement: $1/\sqrt{n}$ represents the magnitude of the estimation error.

## Slide 16: Basis functions

We can model non-linear relationships by replacing $\mathbf{x}$ with some non-linear function $\boldsymbol{\phi}(\mathbf{x})$:

$$p(y \mid \mathbf{x}) = \mathcal{N}(\mathbf{w}^\top \boldsymbol{\phi}(\mathbf{x}), \sigma^2).$$

Predictions are a linear combination of basis functions $\boldsymbol{\phi}(\mathbf{x}) = \{g_0(\mathbf{x}), g_1(\mathbf{x}), \ldots, g_m(\mathbf{x})\}$ with $g_i(\mathbf{x}) : \mathbb{R}^d \to \mathbb{R}$. Setting $g_0(\mathbf{x}) = 1$ models the intercept:

$$f(\mathbf{x}; \mathbf{w}) = w_0 + w_1 g_1(\mathbf{x}) + \cdots + w_m g_m(\mathbf{x}). \quad \to \text{additive models}$$

*[Figure (Murphy, MIT Press 2012, Fig. 1.7): two scatterplots of the same dataset $x \in [0, 20]$, $y \in [-10, 15]$, ~20 points. Left ("degree 1") shows a straight-line fit cutting through the cloud. Right ("degree 2") shows a parabolic fit that bends down to capture a U-shape in the data. Takeaway: increasing basis-function richness lets the model fit curvature.]*

## Slide 17: Additive models — examples

If $\mathbf{x} \in \mathbb{R}^d$, $m = d + 1$, $g_0(\mathbf{x}) = 1$, $g_i(\mathbf{x}) = x_i$, $i = 1, \ldots, d$:

$$f(\mathbf{x}; \mathbf{w}) = w_0 + w_1 x_1 + \cdots + w_d x_d.$$

If $x \in \mathbb{R}$, $g_0(x) = 1$, $g_i(x) = x^i$, $i = 1, \ldots, m$:

$$f(x; \mathbf{w}) = w_0 + w_1 x^1 + \cdots + w_m x^m.$$

Basis functions can capture various properties of the inputs.

**Example: Document analysis.**

$$\begin{aligned}
\mathbf{x} &= \text{text document (collection of words)}, \\
g_i(\mathbf{x}) &= \begin{cases} 1, & \text{if word } i \text{ appears in the document} \\ 0, & \text{otherwise} \end{cases}, \\
f(\mathbf{x}; \mathbf{w}) &= w_0 + \sum_{i \in \text{words}} w_i g_i(\mathbf{x}).
\end{aligned}$$

## Slide 18: Additive models cont'd — radial basis functions

We can also make predictions by gauging the **similarity of examples to prototypes**.

$$f(\mathbf{x}; \mathbf{w}) = w_0 + w_1 g_1(\mathbf{x}) + \cdots + w_m g_m(\mathbf{x}),$$

where the basis functions are **radial basis functions**

$$g_k(\mathbf{x}) = \exp\!\left(-\tfrac{1}{2\sigma^2} \|\mathbf{x} - \mathbf{x}_k\|^2\right)$$

measuring similarity to the prototypes $\mathbf{x}_k$. The variance $\sigma^2$ controls how quickly the basis function vanishes with distance to the prototype.

> **Training examples themselves can serve as prototypes.**

## Slide 19: Additive models cont'd — graphical view

We can view additive models graphically in terms of **units** and **weights**.

*[Figure: small computational graph. Inputs $x_1, x_2$ at the bottom feed into a hidden layer of basis-function units $\phi_1 = g_1(\mathbf{x}), \ldots, \phi_m = g_m(\mathbf{x})$ (with one greyed-out dashed unit indicating "more units possible"). These feed forward via weights $w_1 \phi_1, \ldots, w_m \phi_m$ into a single green output unit computing $f(\mathbf{w}^\top \boldsymbol{\phi}(\mathbf{x}))$. A constant "1" node feeds in via weight $w_0$ (the intercept). A target $t$ enters from the top right, and a loss node $L(t, f)$ sits above the output. Takeaway: a linear-in-features regressor is a one-hidden-layer network with fixed features.]*

In **Multi Layer Perceptrons** the basis functions have adjustable parameters.

## Slide 20: Example — Polynomial regression

*[Figure: 2×2 grid of polynomial-fit plots, all on the same dataset of ~10 points $x \in [0, 20]$, $y \in [100, 800]$. Each panel shows the observations (circles), the true underlying function (red), and the predicted polynomial (green). Pedagogical sweep of model complexity:]*

| Panel | Degree | Behaviour |
|---|---|---|
| Top-left | 1 | Linear — clearly underfits the curvature |
| Top-right | 3 | Captures the shape well, mild misfit at the right tail |
| Bottom-left | 8 | Wiggles between points, starts overfitting at the right tail |
| Bottom-right | 10 | Severe overfitting; the green curve oscillates wildly, especially at the boundaries |

## Slide 21: Complexity and overfitting

With limited training examples our polynomial regression model may achieve zero training error but nevertheless have a large expected error:

$$\text{training: } \tfrac{1}{n} \sum_{i=1}^n (y_i - f(\mathbf{x}_i; \hat{\mathbf{w}}))^2 \approx 0,$$

$$\text{expectation: } \mathbb{E}_{(\mathbf{x}, y) \sim p}(y - f(\mathbf{x}; \hat{\mathbf{w}}))^2 \gg 0.$$

We suffer from **over-fitting** $\to$ should reconsider our model $\to$ **model selection**.

We discuss model selection from a Bayesian perspective first; a frequentist approach follows later in the chapter on **statistical learning theory**.

## Slide 22: Bayesian interpretation — priors

Suppose our generative model takes input $\mathbf{x} \in \mathbb{R}^d$ and maps it to a real valued output $y$ according to

$$p(y \mid \mathbf{x}, \mathbf{w}, \sigma^2) = \mathcal{N}(y \mid \mathbf{w}^\top \mathbf{x}, \sigma^2).$$

Keep $\sigma^2$ fixed and only estimate $\mathbf{w}$. Given data $\mathcal{D} = \{(\mathbf{x}_1, y_1), \ldots, (\mathbf{x}_n, y_n)\}$, the **likelihood function** is

$$L(\mathbf{w}; \mathcal{D}) = \prod_{i=1}^n \mathcal{N}(y_i \mid \mathbf{w}^\top \mathbf{x}_i, \sigma^2) = \prod_{i=1}^n \tfrac{1}{Z} \exp\!\left(-\tfrac{1}{2\sigma^2}(y_i - \mathbf{w}^\top \mathbf{x}_i)^2\right).$$

Predictions in classical regression are based on the maximizer $\hat{\mathbf{w}}$.

> **In Bayesian analysis we keep all regression functions, weighted by their posterior probability:**
>
> $$p(y \mid \mathbf{x}, \mathcal{D}, \sigma^2) = \int p(y \mid \mathbf{x}, \mathbf{w}, \sigma^2)\, p(\mathbf{w} \mid \mathcal{D}, \sigma^2)\, d\mathbf{w}.$$

## Slide 23: Bayesian regression — Prior and posterior

We specify our **prior belief** about parameter values as $p(\mathbf{w})$. For instance, we could prefer small parameter values:

$$p(\mathbf{w}) = \mathcal{N}\!\left(\mathbf{w} \mid \mathbf{0}, \tau^2 I\right).$$

The smaller $\tau^2$ is, the smaller values of $\mathbf{w}$ we prefer **prior to seeing the data**.

**Posterior** proportional to prior $\times$ likelihood:

$$p(\mathbf{w} \mid \mathcal{D}, \cdot) \propto L(\mathbf{w}; \mathcal{D})\, p(\mathbf{w}).$$

Here the posterior is **Gaussian**, $p(\mathbf{w} \mid \mathcal{D}, \sigma^2) = \mathcal{N}(\mathbf{w} \mid \mathbf{w}_n, V_n)$ with conditional mean $\mathbf{w}_n$ and conditional covariance $V_n$:

$$\mathbf{w}_n = (X^\top X + \lambda I)^{-1} X^\top \mathbf{y}, \qquad V_n = \sigma^2 (X^\top X + \lambda I)^{-1}, \qquad \lambda = \tfrac{\sigma^2}{\tau^2}.$$

## Slide 24: Bayesian regression — Posterior computation (linear Gaussian system)

Given variables $\mathbf{w} \in \mathbb{R}^d$ and $\mathbf{y} \in \mathbb{R}^n$, assume a **linear Gaussian system**:

$$\begin{aligned}
p(\mathbf{w}) &= \mathcal{N}(\mathbf{w} \mid \boldsymbol{\mu}_w, \Sigma_w) \quad (\to \text{prior}), \\
p(\mathbf{y} \mid \mathbf{w}) &= \mathcal{N}(\mathbf{y} \mid A\mathbf{w} + \mathbf{b}, \Sigma_y) \quad (\to \text{likelihood}).
\end{aligned}$$

> **The posterior is also Gaussian** with conditional mean $\boldsymbol{\mu}_{w \mid y}$ and conditional covariance $\Sigma_{w \mid y}$:

$$\begin{aligned}
p(\mathbf{w} \mid \mathbf{y}) &= \mathcal{N}(\mathbf{w} \mid \boldsymbol{\mu}_{w \mid y}, \Sigma_{w \mid y}), \\
\Sigma_{w \mid y}^{-1} &= \Sigma_w^{-1} + A^\top \Sigma_y^{-1} A, \\
\boldsymbol{\mu}_{w \mid y} &= \Sigma_{w \mid y}\!\left(A^\top \Sigma_y^{-1} (\mathbf{y} - \mathbf{b}) + \Sigma_w^{-1} \boldsymbol{\mu}_w\right).
\end{aligned}$$

> **Gaussian likelihood and Gaussian prior form a conjugate pair.**

The normalization constant (denominator in Bayes' formula) is

$$p(\mathbf{y}) = \mathcal{N}(\mathbf{y} \mid A\boldsymbol{\mu}_w + \mathbf{b},\; \Sigma_y + A \Sigma_w A^\top).$$

## Slide 25: Bayesian regression — Posterior predictive

Prediction of $y$ for new $\mathbf{x}$: use posterior as weights for predictions based on individual $\mathbf{w}$'s $\to$ **Posterior predictive:**

$$\begin{aligned}
p(y \mid \mathbf{x}, \mathcal{D}, \sigma^2) &= \int p(y \mid \mathbf{x}, \mathbf{w}, \sigma^2)\, p(\mathbf{w} \mid \mathcal{D}, \sigma^2)\, d\mathbf{w} \\
&= \int \mathcal{N}(y \mid \mathbf{x}^\top \mathbf{w}, \sigma^2) \mathcal{N}(\mathbf{w} \mid \mathbf{w}_n, V_n)\, d\mathbf{w} \\
&= \mathcal{N}(y \mid \mathbf{w}_n^\top \mathbf{x}, \sigma_n^2(\mathbf{x})), \qquad \sigma_n^2(\mathbf{x}) = \sigma^2 + \mathbf{x}^\top V_n \mathbf{x}.
\end{aligned}$$

The variance $\sigma_n^2(\mathbf{x})$ depends on two terms:

- the variance of the observation noise, $\sigma^2$;
- the variance in the parameters, $V_n$.

$\to$ depends on how close $\mathbf{x}$ is to training data $\mathcal{D}$ $\to$ **error bars get larger as we move away from training points.**

## Slide 26: Bayesian regression — Posterior predictive vs plugin

By contrast, the **plugin approximation** uses only the ML estimate via the degenerate distribution $p(\mathbf{w} \mid \mathcal{D}, \sigma^2) = \delta_{\hat{\mathbf{w}}}(\mathbf{w})$:

$$p(y \mid \mathbf{x}, \mathcal{D}, \sigma^2) \approx \int p(y \mid \mathbf{x}, \mathbf{w}, \sigma^2) \delta_{\hat{\mathbf{w}}}(\mathbf{w})\, d\mathbf{w} = p(y \mid \mathbf{x}, \hat{\mathbf{w}}, \sigma^2) = \mathcal{N}(y \mid \mathbf{x}^\top \hat{\mathbf{w}}, \sigma^2).$$

*[Figure (Murphy 2012, Fig. 7.12): two side-by-side plots over $x \in [-8, 8]$, ~5 red training points with quadratic mean shape, error bars at each test $x$ shown in blue. Left ("plugin approximation (MLE)"): error bars are uniform width across all $x$, equal to $\sigma$. Right ("Posterior predictive (known variance)"): error bars are smallest where training data lies (around $x \in [-3, 3]$) and grow visibly larger as $x$ moves away from training data toward $\pm 8$. Takeaway: the Bayesian posterior predictive correctly reflects increased uncertainty in extrapolation regions; the plugin estimator does not.]*

## Slide 27: Sampling from posterior predictive

Left: plugin approximation $f(y) = \boldsymbol{\phi}(\mathbf{x})^\top \hat{\mathbf{w}}$, where $\boldsymbol{\phi}(\mathbf{x})$ is the expanded input vector $(1, x, x^2)^\top$.

Right: sampled functions $\boldsymbol{\phi}(\mathbf{x})^\top \mathbf{w}^{(s)}$, where $\mathbf{w}^{(s)}$ are samples from the posterior.

*[Figure (Murphy 2012, Fig. 7.12): two plots over $x \in [-8, 8]$, same five training points. Left: a single black quadratic curve — the plugin/MLE fit. Right: a fan of ~10 black curves, all sampled from the posterior. The fan is tightly bundled near the training points and spreads dramatically at the extrapolation boundaries, vividly showing parameter uncertainty translating into function uncertainty.]*

## Slide 28: MAP approximation and ridge regression

Posterior $\propto$ prior $p(\mathbf{w}) = \mathcal{N}(\mathbf{w} \mid \mathbf{0}, \tau^2 I)$ times likelihood. The **MAP estimate** is

$$\begin{aligned}
\mathbf{w}_{\text{MAP}} &= \arg\max\{\log L(\mathbf{w}; \mathcal{D}) + \log p(\mathbf{w})\} \\
&= \arg\min\{-\log L(\mathbf{w}; \mathcal{D}) - \log p(\mathbf{w})\} \\
&= \arg\min\!\left\{\tfrac{1}{2\sigma^2} \sum_i (y_i - \mathbf{w}^\top \mathbf{x}_i)^2 + \tfrac{1}{2\tau^2} \mathbf{w}^\top \mathbf{w}\right\} \\
&= \arg\min\!\left\{\sum_i (y_i - \mathbf{w}^\top \mathbf{x}_i)^2 + \tfrac{\sigma^2}{\tau^2} \mathbf{w}^\top \mathbf{w}\right\} \\
&= \arg\min\!\left\{\sum_i (y_i - \mathbf{w}^\top \mathbf{x}_i)^2 + \lambda\, \mathbf{w}^\top \mathbf{w}\right\}.
\end{aligned}$$

In classical statistics, this is called **ridge regression**:

$$\mathbf{w}_{\text{MAP}} = \mathbf{w}_{\text{ridge}} = (X^\top X + \lambda I)^{-1} X^\top \mathbf{y}.$$

In regularization theory, this is an example of **Tikhonov Regularization**.

## Slide 29: Bayesian regression (again)

(Restated, now within an explicit **model family** $\mathcal{F}$.)

Suppose our model within model family $\mathcal{F}$ takes input $\mathbf{x} \in \mathbb{R}^d$ and maps it to a real valued output $y$ according to $p(y \mid \mathbf{x}, \mathbf{w}, \sigma^2) = \mathcal{N}(y;\, \mathbf{w}^\top \mathbf{x}, \sigma^2)$. Keep $\sigma^2$ fixed and only estimate $\mathbf{w}$.

Given data $\mathcal{D} = \{(\mathbf{x}_1, y_1), \ldots, (\mathbf{x}_n, y_n)\}$, define the likelihood

$$L(\mathbf{w}; \mathcal{D}) = \prod_{i=1}^n \mathcal{N}(y_i;\, \mathbf{w}^\top \mathbf{x}_i, \sigma^2) = \prod_{i=1}^n \tfrac{1}{Z} \exp\!\left(-\tfrac{1}{2\sigma^2}(y_i - \mathbf{w}^\top \mathbf{x}_i)^2\right).$$

Predictions in classical regression based on maximizing parameters $\hat{\mathbf{w}}$.

> **In Bayesian analysis we keep all regression functions, just weighted by their posterior probability:**
>
> $$p(y \mid \mathbf{x}, \mathcal{D}, \sigma^2) = \int p(y \mid \mathbf{x}, \mathbf{w}, \sigma^2)\, p(\mathbf{w} \mid \mathcal{D}, \sigma^2)\, d\mathbf{w}.$$

## Slide 30: Bayesian regression (again) — marginal likelihood

We specify our **prior belief** about parameter values as $p(\mathbf{w} \mid \mathcal{F})$. For instance, $p(\mathbf{w} \mid \mathcal{F}) = \mathcal{N}(\mathbf{w};\, \mathbf{0}, \tau^2 I)$. Small $\tau^2 \to$ small values $\mathbf{w}$ preferred prior to seeing the data.

Posterior proportional to prior times likelihood:

$$p(\mathbf{w} \mid \mathcal{D}, \cdot) = \frac{p(\mathbf{y} \mid \mathbf{w}, X) p(\mathbf{w} \mid \mathcal{F})}{p(\mathbf{y} \mid \mathcal{F}, X)} \propto L(\mathbf{w}; \mathcal{D}) p(\mathbf{w} \mid \mathcal{F}).$$

Normalization constant, a.k.a. **marginal likelihood**:

$$p(\mathbf{y} \mid \mathcal{F}, X) = \int \underbrace{L(\mathbf{w}; \mathcal{D})}_{p(\mathbf{y} \mid \mathbf{w}, X)} p(\mathbf{w} \mid \mathcal{F})\, d\mathbf{w} = \int p(\mathbf{y}, \mathbf{w} \mid \mathcal{F}, X)\, d\mathbf{w}.$$

> **Depends on model family $\mathcal{F}$, but not on parameter values of a specific model in the family.**

## Slide 31: Example — Bayesian regression (model selection)

**Goal:** choose among regression model families, specified by different feature mappings (basis functions) $\mathbf{x} \to \boldsymbol{\phi}(\mathbf{x})$.

Example: linear $\boldsymbol{\phi}_1(\mathbf{x}) \in \mathbb{R}^{d_1}$ and quadratic $\boldsymbol{\phi}_2(\mathbf{x}) \in \mathbb{R}^{d_2}$.

For both families, specify a Gaussian regression model:

$$\mathcal{F}_i :\; p(y \mid \mathbf{x}, \mathbf{w}_i, \sigma^2) = \mathcal{N}(y \mid \mathbf{w}_i^\top \boldsymbol{\phi}_i(\mathbf{x}), \sigma^2), \quad i \in \{1, 2\}.$$

Two failure modes for the posterior predictive:

- $\mathcal{F}$ **too flexible**: posterior requires many training examples before it focuses on useful parameter values.
- $\mathcal{F}$ **too simple**: posterior concentrates quickly but the predictions remain poor.

**But how can we formalize this intuition?**

**Posterior of family**, given $\mathcal{D} = \{(y_1, \mathbf{x}_1), \ldots, (y_n, \mathbf{x}_n)\} = \{\mathbf{y}, X\}$:

$$p(\mathcal{F} \mid \mathbf{y}, X) \propto p(\mathbf{y} \mid \mathcal{F}, X)\, P(\mathcal{F}).$$

Pragmatic choice: uniform prior over families $\to$ select the family whose **marginal likelihood** (a.k.a. **Bayesian score**) is larger, i.e. select family $\mathcal{F}_1$ if $p(\mathbf{y} \mid \mathcal{F}_1, X) > p(\mathbf{y} \mid \mathcal{F}_2, X)$.

## Slides 32–38: Marginal likelihood as data accumulates

These seven slides form one pedagogical sequence: a quadratic-shaped target function with $\mathcal{N}(0, \sigma^2)$ noise is sampled at progressively more $x$-locations. Each slide has the same two-panel structure.

*[Figure (left panel of every slide): plot over $x \in [-4, 4]$, $y \in [0, 25]$. Blue dots are the (few) training points. Red curve is the predicted posterior mean. Black curves are individual draws from the posterior. Vertical red bars are $\pm 1\sigma$ error bars at a grid of test $x$-values.]*

*[Figure (right panel of every slide): line plot of log marginal likelihood vs polynomial degree, degree on $x$-axis $\in [1, 10]$.]*

The story across slides is that the marginal likelihood favors progressively more complex models as data informativeness grows, and asymptotically peaks near the true degree (2):

| Slide | Training pts | Posterior fit (left panel) | Log marg. lik shape (right panel) | Maximum at |
|---|---|---|---|---|
| 32 | 1 | Single anchor point; posterior fan of curves widely splayed elsewhere | Monotone decreasing, $\approx -3.7 \to -4.8$ | degree 1 |
| 33 | 2 | Two anchor points; tighter through them, splayed in between | Monotone decreasing, $\approx -7.5 \to -11$ | degree 1 |
| 34 | 3 | U-shape starting to emerge | Monotone decreasing, $\approx -10 \to -14$ | degree 1 |
| 35 | 4 | Clear quadratic emerging | Small bump appears at degree 2; otherwise decreasing | degree 2 (~$-12$) |
| 36 | 5 | Quadratic well-determined | Sharp peak at degree 2, then steady decline | degree 2 (~$-13$) |
| 37 | 8 | Quadratic very tight | Sharp peak at degree 2 | degree 2 (~$-17$) |
| 38 | ~15 | Posterior fan collapses to a single quadratic | Pronounced peak at degree 2; degrees 1 and 10 both deeply penalized | degree 2 (~$-25$) |

**Pedagogical takeaways.** With very little data, simpler models always win the marginal-likelihood comparison (the **Bayesian Occam's razor** in its weakest form: complex models spread their prior mass thinly). As the number of points grows past the intrinsic complexity of the true function, the marginal likelihood develops a sharp interior peak at the true degree, and the posterior over models concentrates there. Higher-degree models are penalized by the marginal likelihood automatically — no separate regularization is needed.

## Slide 39: Approximating the marginal likelihood

**Problem:** in most cases we cannot compute the marginal likelihood in closed form $\to$ approximations are needed. A specific approximation will lead to the **Bayesian Information Criterion (BIC)**.

**Key insight:** when computing

$$p(\mathbf{y} \mid \mathcal{F}, X) = \int L(\mathbf{w}; \mathcal{D}) p(\mathbf{w} \mid \mathcal{F})\, d\mathbf{w},$$

the integrand is a product of two densities $\to$ the integrand itself is an **unnormalized density**.

**Laplace's approximation** uses a clever trick to approximate such integrals.

## Slide 40: Approximation details — Laplace's Method

Assume an unnormalized density $p^*(\theta)$ with peak at $\hat{\theta}$. Goal: calculate the normalizing constant

$$Z_p = \int p^*(\theta)\, d\theta.$$

Taylor-expand the logarithm around $\hat{\theta}$:

$$\ln p^*(\theta) \approx \ln p^*(\hat{\theta}) - \tfrac{c}{2}(\theta - \hat{\theta})^2 + \cdots,$$

where

$$c := -\left.\frac{\partial^2}{\partial \theta^2} \ln p^*(\theta)\right|_{\theta = \hat{\theta}}.$$

Note that the first-order term vanishes (because $\hat{\theta}$ is the peak).

*[Figure: two stacked sketches. Top: $p^*(\theta)$ as a unimodal bump; the peak is marked. Bottom: $\ln p^*(\theta)$ as an inverted parabola with the same peak location. Together they motivate the quadratic Taylor approximation around the mode.]*

## Slide 41: Laplace's Method (cont'd) — 1D Gaussian fit

Approximate $p^*(\theta)$ by an **unnormalized Gaussian**

$$Q^*(\theta) := p^*(\hat{\theta}) \exp\!\left[-c/2 \cdot (\theta - \hat{\theta})^2\right].$$

A normalized Gaussian would be

$$Q(\theta \mid \mu = \hat{\theta}, \sigma^2) = \tfrac{1}{Z_Q} \exp\!\left[-\tfrac{(\theta - \hat{\theta})^2}{2\sigma^2}\right], \quad Z_Q = \sqrt{2\pi \sigma^2} = \int \exp\!\left[-\tfrac{1}{2\sigma^2}(\theta - \hat{\theta})^2\right] d\theta.$$

Approximate $Z_p = \int p^*(\theta)\, d\theta$ by

$$\begin{aligned}
Z_p &\approx \int Q^*(\theta)\, d\theta \\
&= p^*(\hat{\theta}) \int \exp\!\left[-c/2 \cdot (\theta - \hat{\theta})^2\right] d\theta \\
&= p^*(\hat{\theta}) \sqrt{2\pi / c} \quad \to c \text{ is the inverse variance.}
\end{aligned}$$

*[Figure: two stacked sketches comparing $\ln p^*(\theta)$ vs $\ln Q^*(\theta)$ (top) and $p^*(\theta)$ vs $Q^*(\theta)$ (bottom). Solid is true; dashed is the Gaussian approximation. They match perfectly in curvature at the peak and diverge in the tails.]*

## Slide 42: Laplace's Method (cont'd) — multivariate generalization

Multivariate generalization in $d$ dimensions: the second derivative becomes the **Hessian matrix**

$$H_{ij} = \left.\frac{\partial^2 \ln p^*(\boldsymbol{\theta})}{\partial \theta_i\, \partial \theta_j}\right|_{\boldsymbol{\theta} = \hat{\boldsymbol{\theta}}},$$

$$\begin{aligned}
Z_p &\approx p^*(\hat{\boldsymbol{\theta}}) \int \exp\!\left[-\tfrac{1}{2}(\boldsymbol{\theta} - \hat{\boldsymbol{\theta}})^\top H (\boldsymbol{\theta} - \hat{\boldsymbol{\theta}})\right] d\boldsymbol{\theta} \\
&= p^*(\hat{\boldsymbol{\theta}}) \sqrt{\tfrac{(2\pi)^d}{|H|}} = p^*(\hat{\boldsymbol{\theta}}) \left|\tfrac{H}{2\pi}\right|^{-1/2},
\end{aligned}$$

using the determinant property $|aM| = a^d |M|$ for $M \in \mathbb{R}^{d \times d}$, $a \in \mathbb{R}$.

> **Interpretation.** $p(\boldsymbol{\theta})$ is approximated by a Gaussian centred at the mode $\hat{\boldsymbol{\theta}}$:
>
> $$p(\boldsymbol{\theta}) \approx \mathcal{N}(\boldsymbol{\theta} \mid \boldsymbol{\mu} = \hat{\boldsymbol{\theta}}, \Sigma = H^{-1}).$$

## Slide 43: Bayesian Information Criterion (BIC)

$$\begin{aligned}
p(\mathcal{D} \mid \mathcal{F}) &= \int p(\mathcal{D} \mid \mathbf{w}) \cdot p(\mathbf{w} \mid \mathcal{F})\, d\mathbf{w} \\
&\approx p(\mathcal{D} \mid \mathbf{w}^*) \cdot p(\mathbf{w}^* \mid \mathcal{F}) |H/(2\pi)|^{-1/2} \stackrel{\text{flat prior}}{\approx} p(\mathcal{D} \mid \hat{\mathbf{w}}) |H/(2\pi)|^{-1/2}, \\
\log p(\mathcal{D} \mid \mathcal{F}) &\approx \log p(\mathcal{D} \mid \hat{\mathbf{w}}) - \tfrac{1}{2} \log |H| + C, \quad \hat{\mathbf{w}} = \mathbf{w}_{\text{MLE}} \text{ in } \mathcal{F}.
\end{aligned}$$

iid $\to \log p(\mathcal{D} \mid \hat{\mathbf{w}}) = \sum_{i=1}^n p(\mathcal{D}_i \mid \hat{\mathbf{w}})$, but $C$ independent of $n$.

> **Idea: for large $n$, drop all terms that do not depend on $n$.**

Focus on the Hessian:

$$H = \sum_{i=1}^n H_i, \quad H_{i,jk} = \left.\frac{\partial^2 \log p(\mathcal{D}_i \mid \mathbf{w})}{\partial w_j\, \partial w_k}\right|_{\mathbf{w} = \hat{\mathbf{w}}}.$$

Approximate each $H_i$ with a **fixed** matrix $H'$:

$$\log |H| = \log |n H'| = \log(n^d |H'|) = d \log n + \log |H'|.$$

Drop terms that don't depend on $n$:

$$\log p(\mathcal{D} \mid \mathcal{F}) + C' \approx \log p(\mathcal{D} \mid \hat{\mathbf{w}}) - \tfrac{d}{2} \log n =: \operatorname{BIC}(\mathcal{F}, n \mid \mathcal{D}).$$

## Slide 44: Intuitive interpretation of BIC — surprise

The **Shannon information content** of an outcome $a$ is

$$h(a) = -\log_2 P(a) = \log \tfrac{1}{P(a)}.$$

It measures the "**surprise**" (in bits): outcomes that are less probable have larger surprise.

**Information theory:** there exists a code such that the number of bits to encode each symbol $a \in \mathcal{A}$ is essentially $-\log_2 P(a)$.

Here:

$$-\operatorname{BIC}(\mathcal{F}, n \mid \mathcal{D}) = \overbrace{\sum_{i=1}^n \underbrace{(-\log_2 p(y_i \mid \mathbf{x}_i, \hat{\mathbf{w}}))}_{\text{surprise of } y_i}}^{\text{DL of observations given model}} + \tfrac{d}{2} \log_2(n).$$

> **The sum of surprises of all observations is the description length of the observations given the (most probable) model in $\mathcal{F}$.**

## Slide 45: Intuitive interpretation of BIC — DL of the model

Second term: **DL of the model.** Intuitive explanation:

- The model, i.e. $\hat{\mathbf{w}} \in \mathbb{R}^d$, was estimated based on $n$ samples.
- We can quantize every component into $\sqrt{n}$ levels. **Why?**
- Recall the **standard parametric rate**:

$$\sqrt{n}(\hat{\mathbf{w}}_n - \mathbf{w}) \sim \mathcal{N}\!\left(\mathbf{0},\; \sigma^2 \underbrace{(X^\top X / n)}_{\xrightarrow{n \to \infty} \Sigma}^{-1}\right).$$

$\to \hat{\mathbf{w}}_n$ converges to true $\mathbf{w}$ at a rate of $1/\sqrt{n}$.

> **$1/\sqrt{n}$ represents the magnitude of the estimation error $\to$ no need for encoding with greater precision:**

- Assume $w \in \mathbb{R}$ and range of $w$ rescaled to the unit interval $[0, 1]$.
- Instead of communicating the exact numerical value of $\hat{w}_n$ over the channel, partition the unit interval into $\sqrt{n}$ bins and communicate only the bin number.

## Slide 46: Intuitive interpretation of BIC — total description length

In $\mathbb{R}^d$: a grid of $(\sqrt{n})^d$ possible values describes the model. We need only

$$\log_2((\sqrt{n})^d) = \log_2 n^{d/2} = \tfrac{d}{2} \log_2 n$$

bits to encode $\hat{\mathbf{w}}$ with sufficient precision.

In summary:

$$-\operatorname{BIC} = -\log_2 p(\mathcal{D} \mid \hat{\mathbf{w}}) + \tfrac{d}{2} \log_2 n = \operatorname{DL}(\text{data} \mid \text{model}) + \operatorname{DL}(\text{model}).$$

> **Maximizing BIC = minimizing the joint DL of data and model $\to$ Minimum Description Length principle.**

## Slide 47: BIC in action — polynomial degree sweep

*[Figure: 2×3 grid of polynomial fits to a dataset with $x \in [0, 20]$, $y \in [400, 800]$. Each panel shows ~15 observations (circles), the true function (red), and the fitted polynomial (green), with an inset box giving the BIC decomposition. Sweep of degrees 1, 2, 3, 4, 6, 12 with the following numbers:]*

| Degree | DL(data\|model) | DL(model) | $-\operatorname{BIC}$ |
|---|---|---|---|
| 1  | 161.18 | 4.32  | 165.50 |
| 2  | 160.33 | 6.48  | **166.81** (best so far) |
| 3  | 145.79 | 8.64  | 154.43 (best overall) |
| 4  | 145.79 | 10.80 | 156.59 |
| 6  | 143.89 | 15.13 | 159.02 |
| 12 | 132.41 | 28.09 | 160.50 |

(Recall: smaller $-\operatorname{BIC}$ = larger $\operatorname{BIC}$ = preferred model. Reading the column, degree 3 minimizes $-\operatorname{BIC}$, and the green fit at degree 12 is visibly overfitting wildly while the data-fit term still keeps shrinking only modestly; the model-DL term punishes the extra parameters and wins.)

## Slide 47 (cont'd): Sparse Models

*Note: source PDF labels both this and the previous slide as "47 / 62"; treated as a continuation.*

- Sometimes we have many more dimensions $d$ than training cases $n$. The corresponding design matrix $X$ is "**short and fat**" rather than "tall and skinny". This is called the **small $n$, large $d$ problem**.
- Example: with **gene microarrays** it is common to measure expression levels of $d \approx 20{,}000$ genes from only $n \approx 100$ samples (e.g. 100 patients).
- **Q:** what is the **smallest set of features** that can accurately predict the response, in order to **prevent overfitting**, **reduce the cost** of building a diagnostic device, or help with **scientific insight** into the problem?

## Slide 48: Bayesian variable selection

Let $\gamma_j = 1$ if feature $j$ is **relevant**, and $\gamma_j = 0$ otherwise. The goal is to compute the posterior over models

$$p(\boldsymbol{\gamma} \mid \mathcal{D}) \propto p(\mathcal{D} \mid \boldsymbol{\gamma})\, p(\boldsymbol{\gamma}).$$

**Example.** Generate $n = 20$ samples from a $d = 10$ dimensional linear model, $y_i \sim \mathcal{N}(\mathbf{w}^\top \mathbf{x}_i, \sigma^2)$, in which $K = 5$ elements of $\mathbf{w}$ are non-zero. Enumerate all $2^{10} = 1024$ models. A model is expressed as a specific **sparsity pattern** via a bit string, such as $(0, 1, 1, 0, 0, 1, 0, 1, 1, 0)$. Then compute $p(\boldsymbol{\gamma} \mid \mathcal{D})$ for each.

Interpreting the posterior over a large number of models is difficult $\to$ seek **summary statistics**.

Natural choice — **MAP estimate:** $\hat{\boldsymbol{\gamma}} = \arg\max_{\boldsymbol{\gamma}} p(\boldsymbol{\gamma} \mid \mathcal{D})$.

## Slide 49: Bayesian variable selection — posterior plot

*[Figure (Murphy 2012, Fig. 13.1): stem plot of $p(\text{model} \mid \text{data})$ over the 1024 models (model index $\in [0, 1024]$ on the $x$-axis, probability $\in [0, 0.1]$ on the $y$-axis, vertical scale truncated at 0.1 for clarity). The plot shows that posterior mass is highly concentrated on a small handful of models — visible spikes at indices roughly $\{8, 60, 70, 460\}$ at heights ~0.04, ~0.09, ~0.02, and one off-scale near 0.1; the rest of the 1024 indices have near-zero probability. Takeaway: the posterior over sparsity patterns is itself effectively sparse.]*

## Slide 50: Bayesian variable selection — scaling

- The previous example illustrates the **gold standard** for variable selection: $d = 10$ was small enough that we could **compute the full posterior exactly**.
- Variable selection is most useful when $d$ is **large**.
- There are $2^d$ possible models (bit vectors) $\to$ **impossible** to compute the full posterior in general.
- Even finding summaries is **intractable** $\to$ **algorithmic speedups** necessary.
- But first, focus on the computation of the posterior $p(\boldsymbol{\gamma} \mid \mathcal{D})$.

## Slide 51: The spike-and-slab model

The posterior is

$$p(\boldsymbol{\gamma} \mid \mathcal{D}) = p(\boldsymbol{\gamma} \mid \mathbf{y}, X) \propto p(\boldsymbol{\gamma}) p(\mathbf{y} \mid \boldsymbol{\gamma}, X).$$

It is common to use the prior

$$p(\boldsymbol{\gamma}) = \prod_{j=1}^d \operatorname{Ber}(\gamma_j \mid \pi_0) = \pi_0^{\|\boldsymbol{\gamma}\|_0}(1 - \pi_0)^{d - \|\boldsymbol{\gamma}\|_0},$$

$$\log p(\boldsymbol{\gamma} \mid \pi_0) = -\lambda \|\boldsymbol{\gamma}\|_0 + \text{const.},$$

where $\pi_0$ is the probability that a feature is relevant, and

$$\|\boldsymbol{\gamma}\|_0 = \sum_{j=1}^d \gamma_j$$

is the **$\ell_0$ pseudo-norm** — the number of non-zero elements. $\lambda = \log\!\frac{1 - \pi_0}{\pi_0}$ controls the sparsity of the model.

Setting $\sigma^2 = 1$, the marginal likelihood is

$$p(\mathbf{y} \mid X, \boldsymbol{\gamma}) = \int p(\mathbf{y} \mid X, \mathbf{w}, \boldsymbol{\gamma}) p(\mathbf{w} \mid \boldsymbol{\gamma})\, d\mathbf{w}.$$

## Slide 52: The spike-and-slab model — prior on weights

Focus on prior over weights $p(\mathbf{w} \mid \boldsymbol{\gamma})$. If $\gamma_j = 0$, feature $j$ is **irrelevant**, so we expect $w_j = 0$. If $\gamma_j = 1$, we expect $w_j$ to be non-zero.

Assume a **Gaussian prior** $\mathcal{N}(0, \sigma_w^2)$, where $\sigma_w^2$ reflects our expectation of the coefficients associated with the relevant variables:

$$p(w_j \mid \gamma_j) = \begin{cases} \delta_0(w_j), & \text{if } \gamma_j = 0, \\ \mathcal{N}(w_j \mid 0, \sigma_w^2), & \text{else.} \end{cases}$$

> **The first term is a spike at the origin.**

As $\sigma_w^2 \to \infty$, the distribution $p(w_j \mid \gamma_j = 1)$ approaches a uniform distribution $\to$ **the second term is a slab of constant height**.

**Definition (Spike and slab model).** *Mitchell and Beauchamp 1988.*

> **Full Bayesian treatment is computationally challenging!**

## Slide 53: Simplifying the model — BIC reduction and $\ell_0$-penalized MLE

Assume $\sigma_w^2 \to \infty$ ($\to$ uniform prior $p(w_j \mid \gamma_j)$ over nonzero components) and approximate the marginal likelihood using **BIC**:

$$\begin{aligned}
\log p(\mathbf{y} \mid \boldsymbol{\gamma}, X) &= \int p(\mathbf{y} \mid X, \mathbf{w}, \boldsymbol{\gamma}) p(\mathbf{w} \mid \boldsymbol{\gamma})\, d\mathbf{w} \\
&\approx \log p(\mathbf{y} \mid X, \hat{\mathbf{w}}_{\boldsymbol{\gamma}}) - \tfrac{1}{2} \underbrace{\|\hat{\mathbf{w}}_{\boldsymbol{\gamma}}\|_0}_{\text{"effective" dimension}} \log n,
\end{aligned}$$

where $\hat{\mathbf{w}}_{\boldsymbol{\gamma}}$ is the ML estimate.

Another view: select $\hat{\mathbf{w}}$ by minimizing the negative log likelihood under an **$\ell_0$-penalty:**

$$\text{minimize } -\log p(\mathbf{y} \mid X, \mathbf{w}) + \lambda \|\mathbf{w}\|_0.$$

> **Practical problem: $\ell_0$ pseudo-norm is highly non-convex!**

## Slide 54: Vector norms

The vector $p$-norms ($\ell_p$ norms) are defined by

$$\|\mathbf{x}\|_p = \left(\sum_{i=1}^n |x_i|^p\right)^{1/p}, \quad 1 \le p \le \infty,$$

$$\|\mathbf{x}\|_\infty = \max(|x_1|, \ldots, |x_n|).$$

*[Figure (Quartl, CC BY-SA 3.0): two plots of unit balls $\{\mathbf{x} : \|\mathbf{x}\|_p \le 1\}$ in 2D. Left panel shows the convex unit balls for $p \in \{1, 1.5, 2, 3, 6, \infty\}$, nested from the inner diamond ($p = 1$) through circles ($p = 2$) out to the bounding square ($p = \infty$). Right panel shows the **non-convex** $p = 0.5$ unit ball as a four-pointed star (an astroid), with concave "petals" along the axes — illustrating that $\ell_p$ for $p < 1$ is not a true norm and the unit "ball" is non-convex. Pedagogical point: $\ell_1$ is the smallest convex envelope around the axes; smaller $p$ would push toward the axes harder but loses convexity. This sets up why $\ell_1$ is the natural convex relaxation of $\ell_0$.]*

## Slide 55: Simplifying the model further — Laplace prior and $\ell_1$ penalty

> **$\ell_0$ penalty $\to$ combinatorial optimization problem.**

When we have many variables it is computationally difficult to find the minimizer of $-\log p(\mathbf{y} \mid X, \mathbf{w}) + \lambda \|\mathbf{w}\|_0$.

**Idea:** replace discrete variables with continuous ones. Use continuous priors that "encourage" $w_j = 0$ by putting a lot of probability density near the origin, such as a **zero-mean Laplace distribution**:

$$p(\mathbf{w} \mid \lambda) = \prod_{j=1}^d \operatorname{Lap}(w_j \mid 0, 1/\lambda) \propto \prod_{j=1}^d \exp(-\lambda |w_j|).$$

MAP estimation with this prior:

$$f(\mathbf{w}) = -\log p(\mathbf{y} \mid \mathbf{w}, X) - \log p(\mathbf{w} \mid \lambda) = \operatorname{NLL}(\mathbf{w}) + \lambda \|\mathbf{w}\|_1,$$

where $\|\mathbf{w}\|_1 = \sum_{j=1}^d |w_j|$ is the $\ell_1$ norm of $\mathbf{w}$, and NLL is the negative log-likelihood.

## Slide 56: The Lasso

- A **convex approximation** to the $\ell_0$ norm.
- For suitably large $\lambda$, the estimate $\hat{\mathbf{w}}$ will still be **sparse**.
- This model has the colorful name **least absolute shrinkage and selection operator** (Lasso).

*[Figure: two side-by-side cartoons illustrating the geometry of constrained least-squares vs Lasso (left) and ridge (right). Each panel shows red elliptical contours of the squared-error objective centred at the unconstrained least-squares solution $\hat{\mathbf{w}}$ (top-right), and a cyan feasibility region centred at the origin: a diamond ($\ell_1$ ball) on the left, a disk ($\ell_2$ ball) on the right. The optimum lies at the contour-region tangency. On the left, tangency happens at a vertex of the diamond, putting one component exactly to zero (sparsity). On the right, tangency happens generically on the smooth boundary, no zeroing. Takeaway: the geometry of the $\ell_1$ ball (corners on the axes) is precisely what produces sparse solutions.]*

## Slide 57: The Lasso — subgradient

Unfortunately, the $\|\mathbf{w}\|_1$ term is not differentiable at $0$ $\to$ **convex, but non-smooth optimization problem.**

**Definition (Subderivative / subgradient).** The subderivative of a convex function $f : \mathcal{I} \to \mathbb{R}$ at a point $x_0$ is a scalar $c$ such that

$$f(x) - f(x_0) \ge c(x - x_0), \quad \forall x \in \mathcal{I},$$

where $\mathcal{I}$ is some interval containing $x_0$. Note that $c$ is a linear lower bound to $f$ at $x_0$.

*[Figure (Murphy 2012, Fig. 13.4): a convex function $f$ (blue, V-shaped with rounded vertex) plotted with two red linear lower bounds with different slopes $c$ and $c'$, each tangent to (or supporting) $f$ at $x_0$. A vertical bracket on the right marks $f(x) - f(x_0)$ at a generic $x$, and a dashed segment from the same $x$ down to the supporting line marks $c(x - x_0)$, illustrating the inequality. The picture makes clear that at a non-differentiable point $x_0$, multiple supporting linear lower bounds exist — a whole interval of slopes $c$.]*

## Slide 58: The Lasso — subdifferential and least squares

The set of all subderivatives is called the **subdifferential**.

For the **absolute value function** $f(x) = |x|$:

$$\partial f(x) = \begin{cases} -1, & \text{if } x < 0, \\ [-1, 1], & \text{if } x = 0, \\ +1, & \text{if } x > 0. \end{cases}$$

For least-squares regression it is easy to show that

$$\frac{\partial}{\partial w_j} \operatorname{RSS}(\mathbf{w}) = a_j w_j - c_j,$$

$$a_j = 2 \sum_{i=1}^n x_{ij}^2, \qquad c_j = 2 \sum_{i=1}^n x_{ij}(y_i - \mathbf{w}_{-j}^\top \mathbf{x}_{i, -j}),$$

where $\mathbf{w}_{-j}$ is $\mathbf{w}$ without component $j$.

## Slide 59: The Lasso — interpretation of $c_j$

$c_j$ is (proportional to) the correlation between the $j$-th feature $\mathbf{x}_{\cdot j} = (x_{1j}, x_{2j}, \ldots, x_{nj})^\top$ and the **residual due to other features:**

$$c_j \propto \mathbf{x}_{\cdot j}^\top \mathbf{r}_{(-j)}, \quad \mathbf{r}_{(-j)} = \mathbf{y} - \underbrace{X_{-j}}_{X \text{ w/o } j\text{-th col}} \mathbf{w}_{-j}.$$

Recall the residual from the least-squares estimate is **orthogonal to every input feature**.

> **Magnitude of $c_j$ indicates how relevant feature $j$ is, relative to all other features.**

Adding the $\ell_1$ penalty term:

$$\partial_{w_j} f(\mathbf{w}) = (a_j w_j - c_j) + \lambda\, \partial_{w_j} \|\mathbf{w}\|_1 = \begin{cases} a_j w_j - c_j - \lambda, & \text{if } w_j < 0, \\ [-c_j - \lambda,\, -c_j + \lambda], & \text{if } w_j = 0, \\ a_j w_j - c_j + \lambda, & \text{if } w_j > 0. \end{cases}$$

## Slide 60: The Lasso — soft thresholding

Depending on the value of $c_j$, the solution to $\partial_{w_j} f(\mathbf{w}) = 0$ can occur at three different values of $w_j$:

$$\hat{w}_j = \begin{cases} (c_j + \lambda)/a_j, & \text{if } c_j < -\lambda, \\ 0, & \text{if } c_j \in [-\lambda, \lambda], \\ (c_j - \lambda)/a_j, & \text{if } c_j > \lambda. \end{cases}$$

We can write this as

$$\hat{w}_j = \operatorname{soft}\!\left(\tfrac{c_j}{a_j};\; \tfrac{\lambda}{a_j}\right),$$

where

$$\operatorname{soft}(a; \delta) = \operatorname{sign}(a) (|a| - \delta)_+,$$

and $x_+ = \max(x, 0)$ is the positive part of $x$.

> **This is called soft thresholding.**

## Slide 61: The Lasso — soft vs hard thresholding

*[Figure (Murphy 2012, Fig. 13.5): two side-by-side plots, $x$-axis labelled $c_k$ in both. Left panel: soft thresholding. The black diagonal line is the unregularized least-squares solution $w_k = c_k / a_k$. The red line (regularized estimate $\hat{w}_k(c_k)$) is the same diagonal, but shifted vertically toward zero by $\lambda$, with a flat plateau at $w_k = 0$ for $c_k \in [-\lambda, \lambda]$. Right panel: hard thresholding. The black line is again the LS solution. The red line equals zero for $c_k \in [-\lambda, \lambda]$ and equals $c_k / a_k$ exactly outside that interval — there is a discontinuous jump at $\pm \lambda$, and no shrinkage of the surviving coefficients.]*

The red line (regularized estimate) $\hat{w}_k(c_k)$ shifts the black line down (or up) by $\lambda$, except when $-\lambda \le c_k \le \lambda$, in which case it sets $w_k = 0$.

By contrast, **hard thresholding** sets values of $w_k$ to $0$ if $-\lambda \le c_k \le \lambda$, but **does not shrink the values of $w_k$ outside of this interval.**

## Slide 62: Lasso Algorithms — Coordinate-wise Descent

Sometimes it is hard to optimize all variables simultaneously, but easy to optimize them one by one. Assume we can efficiently solve for the $j$-th coefficient $w_j$ with all other coefficients held fixed:

$$\hat{w}_j = \arg\min_{z} f(\mathbf{w} + z \mathbf{e}_j),$$

where $\mathbf{e}_j$ is the $j$-th unit vector. Then cycle through these component-wise updates.

For the Lasso, this is particularly simple:

```
for j = 1, ..., d do:
    a_j = 2 * sum_{i=1}^n x_{ij}^2
    c_j = 2 * sum_{i=1}^n x_{ij} * (y_i - w_{-j}^T x_{i,-j})
    w_j = soft(c_j / a_j ; lambda / a_j)
```

In math:

$$\begin{aligned}
a_j &= 2 \sum_{i=1}^n x_{ij}^2, \\
c_j &= 2 \sum_{i=1}^n x_{ij}(y_i - \mathbf{w}_{-j}^\top \mathbf{x}_{i, -j}), \\
\hat{w}_j &= \operatorname{soft}\!\left(\tfrac{c_j}{a_j};\; \tfrac{\lambda}{a_j}\right).
\end{aligned}$$
