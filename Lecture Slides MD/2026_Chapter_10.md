---
course: Machine Learning
semester: Spring 2026
lecturer: Volker Roth
institution: University of Basel
document: Chapter 10 — Linear latent variable models
slides: 17
topics:
  - Factor analysis (FA) as a continuous latent-variable generalization of mixture models
  - FA as a low-rank parameterization of an MVN covariance
  - Posterior inference of latent factors / latent scores
  - PCA and CCA as special cases of FA
  - PCA via reconstruction-error minimization (encode/decode view)
  - Principal components from the eigendecomposition of $X^t X$
  - Eigen-faces as an application of PCA
  - Probabilistic PCA (Tipping & Bishop 1999) and its limit $\sigma^2 \to 0$
references:
  - "K. Murphy, Machine Learning: A Probabilistic Perspective, MIT Press 2012 (Figures 12.1, 12.2, 12.19)"
  - "Shalizi (2009) — cars dataset example for factor analysis"
  - "Turk & Pentland (1991) — Eigen-faces"
  - "Tipping & Bishop (1999) — Probabilistic Principal Component Analysis"
---

## Slide 1: Title

Machine Learning — Volker Roth, Department of Mathematics & Computer Science, University of Basel.

## Slide 2: Chapter 10 — Linear latent variable models

*[Figure: Murphy 12.1, the canonical FA generative-process picture (also reused on Slide 4). Three panels left-to-right: (i) the 1D latent prior $p(z)$ shown as a Gaussian bump on the $z$-axis; (ii) the 2D observation space with the blue line $\mu + zw$ along which $\hat{z}|w|$ marks the projection of a sampled latent point, surrounded by red elliptical contours of the conditional $p(x \mid \hat{z})$ — an isotropic Gaussian "spray can" centred on the line; (iii) the resulting marginal $p(x)$ as a correlated 2D Gaussian, shown as green ellipses centred at $\mu$. Takeaway: sliding an isotropic Gaussian along a 1D linear subspace induces a correlated Gaussian in the ambient space.]*

## Slide 3: Factor analysis

- Problem with mixture models: only a **single latent variable**. Each observation can come from only one of $K$ prototypes.
- Alternative — let the latent be continuous: $z_i \in \mathbb{R}^k$, with Gaussian prior

$$p(z_i) = \mathcal{N}(z_i \mid \boldsymbol{\mu}_0, \Sigma_0).$$

- For observations $x_i \in \mathbb{R}^p$, use a **Gaussian likelihood**. As in linear regression, assume the mean is a **linear** function of $z_i$:

$$p(x_i \mid z_i, \boldsymbol{\theta}) = \mathcal{N}(W z_i + \boldsymbol{\mu}, \Psi),$$

where $W$ is the **factor loading matrix** and $\Psi$ the **covariance matrix**.

- Take $\Psi$ to be **diagonal**, since the whole point is to force $z_i$ to **explain the correlation** between coordinates of $x_i$.

*[Figure: plate-notation graphical model. Outside the plate: parameters $\boldsymbol{\mu}, \Psi, W$ on the left and hyperparameters $\boldsymbol{\mu}_0, \Sigma_0$ on the upper right. Inside the plate (indexed by $N$): hidden $z_i$ at the top, observed (shaded) $x_i$ below. Edges: $\boldsymbol{\mu}_0, \Sigma_0 \to z_i$; $z_i, W, \boldsymbol{\mu}, \Psi \to x_i$.]*

## Slide 4: Factor analysis — generative process

Generative process ($k=1$, $p=2$, diagonal $\Psi$):

*[Figure: same as Slide 2 — Murphy 12.1.]*

> **Intuition.** Take an isotropic Gaussian "spray can" and slide it along the 1D line $w z_i + \boldsymbol{\mu}$. This induces a correlated Gaussian in 2D.

## Slide 5: FA is a low-rank parameterization of an MVN

The induced marginal distribution $p(x_i \mid \boldsymbol{\theta})$ is Gaussian:

$$
\begin{aligned}
p(x_i \mid \boldsymbol{\theta}) &= \int \mathcal{N}(x_i \mid W z_i + \boldsymbol{\mu}, \Psi)\, \mathcal{N}(z_i \mid \boldsymbol{\mu}_0, \Sigma_0)\, dz_i \\
&= \mathcal{N}\!\left(x_i \mid W \boldsymbol{\mu}_0 + \boldsymbol{\mu},\; \Psi + W \Sigma_0 W^t\right).
\end{aligned}
$$

- We can set $\boldsymbol{\mu}_0 = \mathbf{0}$ without loss of generality (absorb $W \boldsymbol{\mu}_0$ into $\boldsymbol{\mu}$).
- Similarly, we can set $\Sigma_0 = I$ using $\tilde{W} = W \Sigma_0^{-1/2}$.

Covariance structure:

$$\operatorname{cov}[x \mid \boldsymbol{\theta}] = (W \Sigma_0^{-1/2})\, \Sigma_0\, (W \Sigma_0^{-1/2})^t + \Psi = WW^t + \Psi.$$

FA approximates the covariance matrix of $x$ by a **low-rank decomposition**:

$$C := \operatorname{cov}[x] = WW^t + \Psi.$$

> Only $O(p \cdot k)$ parameters → compromise between the full covariance ($O(p^2)$) and a diagonal covariance ($O(p)$).

## Slide 6: Inference of the latent factors

We hope the latent factors $z$ reveal something interesting about the data → compute the posterior over the latent variables:

$$
\begin{aligned}
p(z_i \mid x_i, \boldsymbol{\theta}) &= \mathcal{N}(z_i \mid m_i, \Sigma) \\
\Sigma &= (I + W^t \Psi^{-1} W)^{-1} \\
m_i &= \Sigma\, W^t \Psi^{-1} x_i
\end{aligned}
$$

> The posterior means $m_i$ are called the **latent scores** or **latent factors**.

## Slide 7: Example — cars dataset

- Example from (Shalizi 2009). $p = 11$ variables and $n = 387$ cases describing aspects of cars: engine size, #(cylinders), miles per gallon (MPG), price, etc.
- Fit a $k = 2$ dimensional model. Plot the $m_i$ scores as points in $\mathbb{R}^2$.
- To get a better understanding of the "meaning" of the latent factors, project the unit vectors $e_1 = (1, 0, \dots, 0)$, $e_2 = (0, 1, 0, \dots, 0)$, etc. into the low-dimensional space (blue lines).
- Horizontal axis represents **price**, corresponding to the features labelled "dealer" and "retail", with expensive cars on the right. Vertical axis represents **fuel efficiency** (MPG) versus **size**: heavy vehicles are less efficient and are higher up; light vehicles are more efficient and are lower down.
- Verify by finding the closest exemplars in the training set.

## Slide 8: Example — biplot

*[Figure: Murphy 12.2, biplot of the fitted FA model on the cars dataset. Red dots are the latent scores $m_i$ for each car, plotted in the 2D latent space (Component 1 horizontal, Component 2 vertical, both ranging over $[-1, 1]$). Blue arrows are the projections of the original feature unit vectors into latent space, labelling the feature axes: "Dealer" and "Retail" (price) point right along Component 1; "Wheelbase / Width / Length / Weight / Engine / Cylinders" point upper-right (size, weight, displacement); "Horsepower" points right; "CityMPG / HighwayMPG" point down-left along negative Component 2. Annotated exemplars at the extremes: Porsche 911 GT2 far right (expensive, low MPG); Mercedes-Benz CL600 right (expensive); GMC Yukon XL 2500 SLT, Nissan Pathfinder Armada SE upper-middle (heavy SUVs); Mercedes-Benz G500 mid-right; Honda Insight lower-middle (high MPG); Saturn Ion 1, Kia Sorento LX near origin (cheap, average). Takeaway: Component 1 ≈ price/luxury, Component 2 ≈ size-vs-efficiency.]*

## Slide 9: Special cases — PCA and CCA

- Covariance matrix $\Psi = \sigma^2 I$ → **(probabilistic) PCA**.
- Two-view version involving $x$ and $y$ → **CCA**.

*[Figure: Murphy 12.19, plate-notation graphical model for CCA. Outside the plate, top: weight matrices $W_x$ (left) and $W_y$ (right); outside, bottom: bias matrices $B_x$ (left) and $B_y$ (right). Inside the plate (indexed by $N$): three latent variables on top — view-specific $z_i^x$ (left), shared $z_i^s$ (middle), view-specific $z_i^y$ (right) — and two observed (shaded) variables on bottom: $x_i$ (left) and $y_i$ (right). Edges: $z_i^x, z_i^s, W_x, B_x \to x_i$; $z_i^s, z_i^y, W_y, B_y \to y_i$. The shared latent $z_i^s$ couples the two views.]*

## Slide 10: PCA and dimensionality reduction

Given $n$ data points in $p$ dimensions:

$$X = \begin{pmatrix} -\, x_1\, - \\ -\, x_2\, - \\ \vdots \\ -\, x_n\, - \end{pmatrix} \in \mathbb{R}^{n \times p}$$

Want to reduce dimensionality from $p$ to $k$. Choose $k$ directions $w_1, \dots, w_k$ and arrange them as the columns of a matrix $W$:

$$W = \begin{bmatrix} w_1 & w_2 & \cdots & w_k \end{bmatrix} \in \mathbb{R}^{p \times k}.$$

For each $w_j$, compute the similarity $z_j = w_j^t x$, $j = 1, \dots, k$. Project $x$ down to

$$z = (z_1, \dots, z_k)^t = W^t x.$$

How to choose $W$?

## Slide 11: Encoding–decoding model

The projection matrix $W$ serves two functions:

- **Encode:** $z = W^t x$, $z \in \mathbb{R}^k$, $z_j = w_j^t x$.
  - The vectors $w_j$ form a basis of the projected space.
  - We require this basis to be orthonormal, i.e. $W^t W = I$.
- **Decode:** $\tilde{x} = W z = \sum_{j=1}^k z_j w_j$, $\tilde{x} \in \mathbb{R}^p$.
  - If $k = p$, the orthonormality condition implies $W^t = W^{-1}$, and encoding can be undone without loss of information.
  - If $k < p$, we use the pseudo-inverse → the **reconstruction error** will be nonzero.

Throughout we assume the origin of the coordinate system is the sample mean, i.e. $\sum_i x_i = 0$.

## Slide 12: Principal Component Analysis (PCA)

In the general case, we want the reconstruction error $\|x - \tilde{x}\|$ to be small.

> **Objective.** Minimize
> $$\min_{W \in \mathbb{R}^{p \times k}\, :\, W^t W = I} \sum_{i=1}^n \| x_i - W W^t x_i \|^2.$$

## Slide 13: Finding the principal components

Projection vectors are orthogonal → can treat them separately:

$$\min_{w\, :\, \|w\| = 1} \sum_{i=1}^n \| x_i - w w^t x_i \|^2.$$

Expanding the squared norm:

$$
\begin{aligned}
\sum_i \| x_i - w w^t x_i \|^2
&= \sum_{i=1}^n \Big[\, x_i^t x_i \;-\; 2\, x_i^t w w^t x_i \;+\; x_i^t w\, \underbrace{w^t w}_{=\,1}\, w^t x_i \,\Big] \\
&= \sum_i \big[\, x_i^t x_i - x_i^t w w^t x_i \,\big] \\
&= \sum_i x_i^t x_i \;-\; w^t \!\left(\sum_{i=1}^n x_i x_i^t\right)\! w \\
&= \underbrace{\sum_i x_i^t x_i}_{\text{const.}} \;-\; w^t X^t X\, w.
\end{aligned}
$$

## Slide 14 (cont'd): Finding the principal components

- We want to maximize $w^t X^t X w$ under the constraint $\|w\| = 1$.
- Equivalently, maximize the ratio

$$J(w) = \frac{w^t X^t X w}{w^t w}$$

and rescale $\hat{w}$.

- The optimal projection $u$ is the **eigenvector of $X^t X$ with the largest eigenvalue** ($J$ is a Rayleigh quotient).
- Recall we assumed $\sum_i x_i = 0$, so the columns of $X$ sum to zero.
  - → compute the SVD of the **centered** matrix $X$
  - → the column vectors of $W$ are eigenvectors of $X^t X$
  - → they are the **principal components**.

## Slide 15: Eigen-faces (Turk & Pentland, 1991)

- $p =$ number of pixels.
- Each $x_i \in \mathbb{R}^p$ is a face image.
- $x_{ji} =$ intensity of the $j$-th pixel in image $i$.

$$(X^t)_{p \times n} \;\approx\; W_{p \times k}\, (Z^t)_{k \times n}.$$

Schematically:

$$
\big(\, [\text{face}_1] \; \cdots \; [\text{face}_n] \,\big)
\;\approx\;
\big(\, [\text{eigenface}_1] \; \cdots \; [\text{eigenface}_k] \,\big)
\begin{bmatrix} \mid & & \mid \\ z_1 & \cdots & z_n \\ \mid & & \mid \end{bmatrix}.
$$

> **Idea.** $z_i$ is a more 'meaningful' representation of the $i$-th face than $x_i$. Use $z_i$ for nearest-neighbor classification; much faster when $p \gg k$.

*[Figure: matrix-factorization schematic. Left: a row of grayscale face thumbnails from the training set (the columns of $X^t$). Middle: a row of "eigenfaces" — ghostly average-looking faces that are the columns of $W$, each capturing a principal direction of variation. Right: a $k \times n$ coefficient matrix $Z^t$, drawn schematically as columns of latent codes $z_1, \dots, z_n$. Takeaway: each face is reconstructed as a linear combination of a small number of eigenfaces.]*

## Slide 16: Probabilistic PCA

*[Figure: simplified plate-notation graphical model. Outside the plate: $\boldsymbol{\mu} = 0$, $\Psi = \sigma^2 I$, $W$. Inside the plate (indexed by $N$): hidden $z_i$ at top, observed (shaded) $x_i$ at bottom; edge $z_i \to x_i$, with $\boldsymbol{\mu}, \Psi, W$ all feeding into $x_i$.]*

Assuming $\Psi = \sigma^2 I$ and centered data in the FA model → likelihood and marginal likelihood:

$$
\begin{aligned}
p(x_i \mid z_i, \boldsymbol{\theta}) &= \mathcal{N}(W z_i,\, \sigma^2 I), \\
p(x_i \mid \boldsymbol{\theta}) &= \int \mathcal{N}(x_i \mid W z_i, \sigma^2 I)\, \mathcal{N}(z_i \mid \mathbf{0}, I)\, dz_i \\
&= \mathcal{N}(x_i \mid \mathbf{0},\, \sigma^2 I + W W^t).
\end{aligned}
$$

## Slide 17 (cont'd): Probabilistic PCA

(Tipping & Bishop, 1999): The maxima of the marginal likelihood are given by

$$\hat{W} = V (\Lambda - \sigma^2 I)^{1/2} R,$$

where

- $R$ is an arbitrary orthogonal matrix,
- the columns of $V$ are the first $k$ eigenvectors of $S = \tfrac{1}{n} X^t X$,
- $\Lambda$ is the diagonal matrix of eigenvalues.

> As $\sigma^2 \to 0$, $\hat{W} \to V$, **as in classical PCA** (with $R = \Lambda^{-1/2}$).

**Projections $z_i$.** Posterior over the latent factors:

$$
\begin{aligned}
p(z_i \mid x_i, \hat{\boldsymbol{\theta}}) &= \mathcal{N}(z_i \mid \hat{m}_i,\, \sigma^2 \hat{F}^{-1}) \\
\hat{F} &= \sigma^2 I + \hat{W}^t \hat{W} \\
m_i &= \hat{F}^{-1} \hat{W}^t x_i
\end{aligned}
$$

> For $\sigma^2 \to 0$: $z_i \to m_i$ and $m_i \to V^t x_i$ → **orthogonal projection of the data onto the column space of $V$**, as in classical PCA.
