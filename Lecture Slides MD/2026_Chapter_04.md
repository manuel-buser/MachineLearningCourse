---
course: Machine Learning
semester: Spring 2026
lecturer: Volker Roth
institution: University of Basel
document: Chapter 4 — Classification
slides: 31
topics:
  - Bayesian decision theory and the Bayes-optimal classifier
  - Linear discriminant functions and decision hyperplanes
  - Generalized linear discriminants via basis expansion
  - Linear separability, margins, and the perceptron algorithm
  - Generative vs. discriminative classifiers
  - Linear Discriminant Analysis (LDA)
  - Logistic regression and the sigmoid/softmax
  - Model selection via BIC
  - Connection between LOGREG, perceptron, and Multi-Layer Perceptrons
references:
  - "K. Murphy: Machine Learning. MIT Press 2012 (Fig. 4.5)"
  - "R. O. Duda, P. E. Hart & D. G. Stork: Pattern Classification. Wiley 2001 (Figs. 5.2, 5.5, 5.6, 5.8, 5.9, 5.12)"
  - "B. Flury: A First Course in Multivariate Statistics. Springer 1997 (Fig. 7.5.1)"
---

## Slide 1: Title

Machine Learning — Volker Roth, Department of Mathematics & Computer Science, University of Basel.

## Slide 2: Chapter 4 — Classification

*[Figure: 2D scatter plot (Murphy Fig. 4.5). Two Gaussian classes — orange circles centered near $(-1, -1)$ and blue plusses centered near $(1, 1)$ — with elliptical density contours of the same shape (shared covariance). A thick black line cuts diagonally between them with negative slope, separating the classes almost perfectly. Sets up the chapter: classification by a linear boundary derived from class-conditional Gaussians.]*

## Slide 3: Bayesian Decision Theory

Assign observed $\boldsymbol{x} \in \mathbb{R}^d$ into one of $k$ classes. A **classifier** is a mapping that assigns labels to observations,

$$
f_\alpha : \boldsymbol{x} \to \{1, \dots, k\}.
$$

For any observation $\boldsymbol{x}$ there exists a set of $k$ **possible actions** $\alpha_i$, i.e. $k$ different assignments of labels.

The **loss** $L$ incurred for taking action $\alpha_i$ when the true label is $j$ is denoted by a loss matrix $L_{ij} = L(\alpha_i \mid c = j)$.

"Natural" $0$–$1$ loss function $\to$ counting misclassifications:

$$
L_{ij} = 1 - \delta_{ij}, \qquad
\delta_{ij} = \begin{cases} 1 & \text{if } i = j, \\ 0 & \text{otherwise.} \end{cases}
$$

## Slide 4: Bayesian Decision Theory (cont'd)

A classifier is trained on a set of **observed pairs**, drawn from a true but unknown "state of the nature", formalized by the joint probability $p(\boldsymbol{x}, c)$:

$$
\{(\boldsymbol{x}_1, c_1), \dots, (\boldsymbol{x}_n, c_n)\} \stackrel{\text{i.i.d.}}{\sim} p(\boldsymbol{x}, c) = p(c \mid \boldsymbol{x})\, p(\boldsymbol{x}).
$$

We assume $\boldsymbol{x}$ can be observed for every object, but the true class labels are unknown (unobservable states of nature).

The probability that a given $\boldsymbol{x}$ is a member of class $c_j$ — the **posterior probability** of membership in class $j$ — is obtained via **Bayes' rule**:

$$
P(c_j \mid \boldsymbol{x}) = \frac{\overbrace{p(\boldsymbol{x} \mid c = j)}^{\text{likelihood}}\; \overbrace{P(c = j)}^{\text{prior}}}{p(\boldsymbol{x})},
\qquad
p(\boldsymbol{x}) = \sum_{j=1}^{k} p(\boldsymbol{x} \mid c = j)\, P(c = j).
$$

Given an observation $\boldsymbol{x}$, the expected loss for choosing action $\alpha_i$ — the **conditional risk** or **posterior expected loss** — is

$$
R(f_{\alpha_i} \mid \boldsymbol{x}) = \sum_{j=1}^{k} L_{ij}\, P(c_j \mid \boldsymbol{x})
\stackrel{(L_{ij}=1-\delta_{ij})}{=}
\sum_{j \ne i} P(c_j \mid \boldsymbol{x}) = 1 - P(c_i \mid \boldsymbol{x}).
$$

## Slide 5: Bayesian Decision Theory (cont'd)

> **Goal:** minimize the **Bayes risk** (a.k.a. **integrated risk**) of the classifier $f_\alpha$:
> $$
> R(f_\alpha) = \int_{\mathbb{R}^d} R\!\left(f_\alpha(\boldsymbol{x}) \mid \boldsymbol{x}\right) p(\boldsymbol{x})\, d\boldsymbol{x}
> = \mathbb{E}_{p(\boldsymbol{x})} \mathbb{E}_{p(c \mid \boldsymbol{x})} \operatorname{loss}(f_\alpha(\boldsymbol{x}), c).
> $$

If $f_\alpha(\boldsymbol{x})$ minimizes the conditional risk $R(f_\alpha(\boldsymbol{x}) \mid \boldsymbol{x})$ for every $\boldsymbol{x}$, the overall risk is minimized as well.

This is achieved by the **Bayes-optimal classifier**, which chooses

$$
f(\boldsymbol{x}) = \arg\min_i \sum_{j=1}^{k} L_{ij}\, P(c = j \mid \boldsymbol{x}).
$$

For $0$–$1$ loss this reduces to classifying $\boldsymbol{x}$ to the class with **highest posterior probability**:

$$
f(\boldsymbol{x}) = \arg\max_i P(c = i \mid \boldsymbol{x}).
$$

## Slide 6: Bayesian Decision Theory (cont'd)

**Simplification:** only 2 classes — $c$ is a Bernoulli RV.

The Bayes-optimal classifier is defined by the **zero crossings** of the **Bayes-optimal discriminant function**

$$
G(\boldsymbol{x}) = P(c_1 \mid \boldsymbol{x}) - P(c_2 \mid \boldsymbol{x}),
\qquad \text{or} \qquad
g(\boldsymbol{x}) = \log \frac{P(c_1 \mid \boldsymbol{x})}{P(c_2 \mid \boldsymbol{x})}.
$$

Problem: direct approximation of $G$ would require knowledge of the Bayes-optimal discriminant.

Define a **parametrized family of classifiers** $\mathcal{F}_{\boldsymbol{w}}$ from which we can choose one (or more) function(s) by some **inference mechanism**.

One such family: **linear discriminant functions** $g(\boldsymbol{x}; \boldsymbol{w}) = w_0 + \boldsymbol{w}^t \boldsymbol{x}$.

Two-category case: decide $c_1$ if $g(\boldsymbol{x}; \boldsymbol{w}) > 0$ and $c_2$ if $g(\boldsymbol{x}; \boldsymbol{w}) < 0$. The equation $g(\boldsymbol{x}; \boldsymbol{w}) = 0$ defines the **decision surface**. The hyperplane divides feature space into half-spaces $\mathcal{R}_1$ ("positive side") and $\mathcal{R}_2$ ("negative side").

## Slide 7: Decision Hyperplanes

$g(\boldsymbol{x}; \boldsymbol{w})$ defines the signed distance $r$ from $\boldsymbol{x}$ to the hyperplane:

$$
\boldsymbol{x} = \boldsymbol{x}_p + r\, \frac{\boldsymbol{w}}{\|\boldsymbol{w}\|}.
$$

Since $g(\boldsymbol{x}_p) = 0$, we get $g(\boldsymbol{x}) = r \|\boldsymbol{w}\| \;\Leftrightarrow\; r = g(\boldsymbol{x})/\|\boldsymbol{w}\|$.

*[Figure: 3D geometric diagram of a decision hyperplane (Duda, Hart & Stork Fig. 5.2). Axes $x_1, x_2, x_3$. A grey rectangular plane $H$ defined by $g(\boldsymbol{x}) = \boldsymbol{w}^t \boldsymbol{x} + w_0 = 0$ slices through the space. The bias term $w_0/\|\boldsymbol{w}\|$ appears as the signed distance from the origin to the plane along the normal direction. The weight vector $\boldsymbol{w}$ is drawn as a black arrow normal to $H$, defining the positive side $\mathcal{R}_1$ and negative side $\mathcal{R}_2$. A red point $\boldsymbol{x}$ floats off the plane, its foot of the perpendicular labeled $\boldsymbol{x}_p$, and the perpendicular distance labeled $r$. Pedagogical takeaway: $g(\boldsymbol{x})$ is the signed distance to $H$ scaled by $\|\boldsymbol{w}\|$, and $\boldsymbol{w}$ is the plane's normal.]*

## Slide 8: Generalized Linear Discriminant Functions

Use basis functions $\{b_1(\boldsymbol{x}), \dots, b_m(\boldsymbol{x})\}$, where each $b_i(\boldsymbol{x}) : \mathbb{R}^d \to \mathbb{R}$, and

$$
g(\boldsymbol{x}; \boldsymbol{w}) = w_0 + w_1 b_1(\boldsymbol{x}) + \cdots + w_m b_m(\boldsymbol{x}) =: \boldsymbol{w}^t \boldsymbol{y}
$$

(note that we have redefined $\boldsymbol{y}$ here in order to be consistent with the following figure).

*[Figure: 1D-to-3D lifting (Duda, Hart & Stork Fig. 5.5). Bottom: a 1D number line in $x$ from $-2$ to $2$, with class regions $\hat{\mathcal{R}}_1$ at $x < -1$ and $x > 1$, and $\hat{\mathcal{R}}_2$ for $-1 < x < 1$ — a non-simply-connected decision region in 1D. The map $\boldsymbol{y} = (1, x, x^2)^t$ lifts the line to a parabola sitting inside a 3D $(y_1, y_2, y_3)$-space. A flat plane in that 3D space cuts the parabola at two points, and pulling those cuts back to 1D gives the two boundary points at $x = \pm 1$. Pedagogical takeaway: a linear discriminant in the lifted space corresponds to a nonlinear (here disconnected) decision rule in the original space.]*

## Slide 9: Generalized Linear Discriminant Functions (cont'd)

Use basis functions $\{b_1(\boldsymbol{x}), \dots, b_m(\boldsymbol{x})\}$, where each $b_i(\boldsymbol{x}) : \mathbb{R}^d \to \mathbb{R}$, and

$$
g(\boldsymbol{x}; \boldsymbol{w}) = w_0 + w_1 b_1(\boldsymbol{x}) + \cdots + w_m b_m(\boldsymbol{x}) =: \boldsymbol{w}^t \boldsymbol{y}.
$$

*[Figure: 2D-to-3D lifting via a polynomial feature (Duda, Hart & Stork Fig. 5.6). A 2D input grid in $(x_1, x_2)$ is mapped via $\boldsymbol{y} = (x_1, x_2, \alpha x_1 x_2)^t$ into a 3D saddle-shaped surface in $(y_1, y_2, y_3)$. A flat hyperplane $\hat{H}$ (normal vector $\boldsymbol{w}$) slices the saddle, cutting out a curved boundary that, when pulled back to the input plane, yields a hyperbolic-shaped decision region splitting the $(x_1, x_2)$-plane into $\mathcal{R}_1$ and $\mathcal{R}_2$. Pedagogical takeaway: adding the interaction feature $x_1 x_2$ promotes a linear classifier to a quadratic decision boundary in input space.]*

## Slide 10: Separable Case

Consider a sample $\{\boldsymbol{y}_i, c_i\}_{i=1}^n$. If there exists $f(\boldsymbol{y}; \boldsymbol{w}) = \boldsymbol{y}^t \boldsymbol{w}$ that is positive for all class-1 examples and negative for all class-2 examples, the sample is **linearly separable**.

**Normalization:** replace all class-$c_2$ samples by their negatives $\to$ simply write $\boldsymbol{y}^t \boldsymbol{w} > 0$ for all samples.

Each sample places a constraint on the possible location of $\boldsymbol{w}$ $\to$ **solution region**.

*[Figure: two side-by-side 2D plots in feature space $(y_1, y_2)$ (Duda, Hart & Stork Fig. 5.8). Both show four sample vectors as arrows from the origin (two black for class 1, two red for class 2 in the original convention; after normalization, all are required to satisfy $\boldsymbol{y}^t \boldsymbol{w} > 0$). The shaded grey wedge is the **solution region** — the cone of all $\boldsymbol{w}$ vectors that classify every sample correctly. Left panel: solution region with $b = 0$ (no margin). Right panel: same data but with the negated samples shown explicitly, giving a "separating plane" rather than the original separating plane. Pedagogical takeaway: the set of valid $\boldsymbol{w}$ forms an open cone bounded by the hyperplanes $\boldsymbol{y}_i^t \boldsymbol{w} = 0$.]*

## Slide 11: Separable Case — Margin

Different solution vectors may have different **classification margins** $b$: $\boldsymbol{y}^t \boldsymbol{w} \ge b > 0$.

Intuitively, **large margins are good**. We will formalize this in the chapter on **Statistical Learning Theory**.

*[Figure: two 2D plots in $(a_1, a_2)$ (Duda, Hart & Stork Fig. 5.9). Three sample vectors $\boldsymbol{y}_1, \boldsymbol{y}_2, \boldsymbol{y}_3$ shown as red arrows from the origin. Left panel: the wedge-shaped solution region with $b = 0$ (boundaries are the hyperplanes through each $\boldsymbol{y}_i$). Right panel: the same setup but with $b > 0$; each constraint hyperplane is shifted inward by a margin $b/\|\boldsymbol{y}_i\|$, so the solution region shrinks to a strictly smaller cone. Pedagogical takeaway: requiring a margin removes solutions that classify correctly but barely, narrowing the cone of admissible $\boldsymbol{w}$.]*

## Slide 12: Gradient Descent

Solve $\boldsymbol{y}^t \boldsymbol{w} > 0$ by defining $J(\boldsymbol{w})$ such that a minimizer of $J$ is a solution.

Most obvious choice for $J$: $\#(\text{misclassifications})$ — **not differentiable**.

Alternative choice: the **perceptron criterion**

$$
J_p(\boldsymbol{w}) = \sum_{\boldsymbol{y} \in \mathcal{M}} -\boldsymbol{y}^t \boldsymbol{w},
$$

where $\mathcal{M}(\boldsymbol{w})$ is the set of samples misclassified by $\boldsymbol{w}$. $J_p(\boldsymbol{w})$ is differentiable.

Note that $\boldsymbol{y}^t \boldsymbol{w} < 0 \;\forall \boldsymbol{y} \in \mathcal{M}$ $\to$ $J_p$ is non-negative, and zero only if $\boldsymbol{w}$ is a solution.

**Gradient descent:** start with initial $\boldsymbol{w}^{(1)}$, choose next move in the direction of the negative gradient:

$$
\boldsymbol{w}^{(k+1)} = \boldsymbol{w}^{(k)} - \eta^{(k)} \nabla J(\boldsymbol{w}^{(k)}).
$$

Gradient: $\nabla J(\boldsymbol{w}) = -\sum_{\boldsymbol{y} \in \mathcal{M}} \boldsymbol{y}$. Hence

$$
\boldsymbol{w}^{(k+1)} = \boldsymbol{w}^{(k)} + \eta^{(k)} \sum_{\boldsymbol{y} \in \mathcal{M}} \boldsymbol{y}.
$$

This defines the **Batch Perceptron algorithm**.

## Slide 13: Fixed-Increment Single Sample Perceptron

- Fix learning rate $\eta = 1$.
- The gradient step is the **sum of individual steps** in the direction of single misclassified samples.
- **Sequential single-sample updates:** use superscripts $\boldsymbol{y}^1, \boldsymbol{y}^2, \dots$ for misclassified samples $\boldsymbol{y} \in \mathcal{M}$. Ordering is irrelevant.

Simple algorithm:

$$
\boldsymbol{w}^{(1)} \text{ arbitrary}, \qquad
\boldsymbol{w}^{(k+1)} = \boldsymbol{w}^{(k)} + \boldsymbol{y}^k, \quad k \ge 1.
$$

**Theorem (Perceptron Convergence).** If the samples are linearly separable, the sequence of weight vectors given by the Fixed-Increment Single Sample Perceptron algorithm will terminate at a solution vector.

**Proof.** Exercises. $\square$

## Slide 14: Minimizing the Perceptron Criterion (2)

*[Figure: 3D surface plot of $J_p(\boldsymbol{a})$ over $(a_1, a_2)$ for a three-pattern problem (Duda, Hart & Stork Fig. 5.12). The surface is **piecewise linear** — flat regions where $\mathcal{M}$ is constant, with creases (kinks) along the hyperplanes where a sample switches between misclassified and correctly classified. Surface height ranges from $0$ at the bottom (in the solution region) to about $10$ at the corners. A red zig-zag path of gradient steps walks down the creased surface toward the bottom. Below the surface, the projection onto the $(a_1, a_2)$-plane shows the sample vectors $\boldsymbol{y}_1, \boldsymbol{y}_2, \boldsymbol{y}_3$ and a pink wedge marking the solution region. Pedagogical takeaway: $J_p$ is convex but not smooth — gradient descent works because the gradient is well-defined wherever $\mathcal{M}$ doesn't change, and the algorithm walks into the flat $J_p = 0$ valley.]*

## Slide 15: Issues

A number of problems with the perceptron algorithm:

- When the data are separable, there are **many solutions**, and which one is found **depends on the starting values**.
- In particular, no **separation margin** can be guaranteed (however, there exist modified versions...).
- The number of steps can be **very** large.
- When the data are **not separable**, the algorithm will **not necessarily converge**, and **cycles** may occur. The cycles can be **long** and therefore **hard to detect**.
- Method "technical" in nature, no (obvious) probabilistic interpretation (but we will see that there is one).

But the perceptron algorithm is **historically important** (1957, one of the first ML algorithms) — was even implemented in analog hardware.

## Slide 16: Generative (or Informative) vs. Discriminative

Notation: for the following discussion it is more convenient to go back to the original $\boldsymbol{x}$-vectors (potentially after some basis expansion) instead of using the "normalized" representation $\boldsymbol{y}$.

Two main strategies:

- **Generative:** generative classifiers specify how to generate data using the **class densities**. Likelihood/posterior of each class is examined and classification is usually done by assigning to the most likely class.
- **Discriminative:** these classifiers focus on modeling the **class boundaries** or the class-membership probabilities directly. No attempt is made to model the underlying class-conditional densities.

## Slide 17: Generative Classifiers

Central idea: model the **conditional class densities** $p(\boldsymbol{x} \mid c)$.

Assuming a parametrized family $p_{\boldsymbol{w}_j}(\boldsymbol{x} \mid c = j)$ and collecting all model parameters in a vector $\boldsymbol{w}$, a typical **Frequentist** approach proceeds by maximizing the log-likelihood:

$$
\hat{\boldsymbol{w}}_{\text{MLE}} = \arg\max_{\boldsymbol{w}} \sum_{i=1}^{n} \log p_{\boldsymbol{w}}(\boldsymbol{x}_i \mid c_i).
$$

(Approximate) **Bayesian** interpretation: $\hat{\boldsymbol{w}}_{\text{MLE}}$ is plugged into Bayes' rule to compute class-assignment probabilities

$$
P(c_j \mid \boldsymbol{x}) = \frac{p_{\hat{\boldsymbol{w}}_{\text{MLE}}}(\boldsymbol{x} \mid c = j)}{p(\boldsymbol{x})}\, P(c = j).
$$

In **Linear Discriminant Analysis (LDA)**, a Gaussian model is used where all classes share a common covariance matrix $\Sigma$:

$$
p_{\boldsymbol{w}}(\boldsymbol{x} \mid c = j) = \mathcal{N}(\boldsymbol{x};\, \boldsymbol{\mu}_j,\, \Sigma).
$$

## Slide 18: Generative Classifiers — LDA

In **Linear Discriminant Analysis**, a Gaussian model is used where all classes share a common covariance matrix $\Sigma$:

$$
p_{\boldsymbol{w}}(\boldsymbol{x} \mid c = j) = \mathcal{N}(\boldsymbol{x};\, \boldsymbol{\mu}_j,\, \Sigma).
$$

The resulting **discriminant functions are linear**:

$$
\begin{aligned}
g(\boldsymbol{x}) &= \log \frac{P(c_1 \mid \boldsymbol{x})}{P(c_2 \mid \boldsymbol{x})}
= \log \frac{P(c_1)\, \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_1, \Sigma)}{P(c_2)\, \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_2, \Sigma)} \\[4pt]
&= \underbrace{\log \frac{P(c_1)}{P(c_2)} - \tfrac{1}{2} (\boldsymbol{\mu}_1 + \boldsymbol{\mu}_2)^t \Sigma^{-1} (\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2)}_{w_0}
+ \underbrace{(\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2)^t \Sigma^{-1} \boldsymbol{x}}_{\boldsymbol{w}^t \boldsymbol{x}} \\[4pt]
&= w_0 + \boldsymbol{w}^t \boldsymbol{x}, \qquad \text{with } \boldsymbol{w} = \Sigma^{-1}(\boldsymbol{\mu}_1 - \boldsymbol{\mu}_2).
\end{aligned}
$$

## Slide 19: LDA Algorithm

Let $\hat{\Sigma}$ be an estimate of the shared covariance matrix $\Sigma$:

$$
\Sigma_c = \frac{1}{n_c} \sum_{\boldsymbol{x} \in \mathcal{X}_c} (\boldsymbol{x} - \boldsymbol{m}_c)(\boldsymbol{x} - \boldsymbol{m}_c)^t,
\quad c \in \{c_1, c_2\},
\qquad
\hat{\Sigma} = \tfrac{1}{2}(\Sigma_1 + \Sigma_2).
$$

Let $\boldsymbol{m}_j$ be an estimate of $\boldsymbol{\mu}_j$:

$$
\boldsymbol{m}_c = \frac{1}{n_c} \sum_{\boldsymbol{x} \in \mathcal{X}_c} \boldsymbol{x}, \qquad n_c = |\mathcal{X}_c|.
$$

LDA finds the weight vector

$$
\boldsymbol{w}^{\text{LDA}} = \hat{\Sigma}^{-1}(\boldsymbol{m}_1 - \boldsymbol{m}_2).
$$

Law of large numbers: as $n \to \infty$, $\hat{\Sigma} \to \Sigma$ and $\boldsymbol{m}_j \to \boldsymbol{\mu}_j$ $\to$

> **This classifier is asymptotically Bayes-optimal — _if_ the Gaussian model with shared covariances is correct.**

## Slide 20: LDA

*[Figure: same Murphy Fig. 4.5 as slide 2 — two Gaussians with shared covariance, the LDA boundary shown as a thick black line cutting cleanly between them. Reused here to visually identify the linear-boundary classifier produced by the LDA derivation on slides 18–19 with the chapter-opener picture.]*

## Slide 21: Discriminative Classifiers

- Discriminative classifiers focus directly on the **discriminant function**.
- In general, they are more flexible with regard to the class-conditional densities they are capable of modeling.
- Notation: can use any class encoding scheme. Here: $c \in \{0, 1\}$.

Bayes' formula:

$$
g(\boldsymbol{x}) = \log \frac{P(c = 1 \mid \boldsymbol{x})}{P(c = 0 \mid \boldsymbol{x})}
= \log \frac{p(\boldsymbol{x} \mid c = 1)\, P(c = 1)}{p(\boldsymbol{x} \mid c = 0)\, P(c = 0)}.
$$

Can model any conditional probabilities that are exponential "tilts" of each other:

$$
p(\boldsymbol{x} \mid c = 1) = e^{g(\boldsymbol{x})}\, p(\boldsymbol{x} \mid c = 0)\, \frac{P(c = 0)}{P(c = 1)}.
$$

## Slide 22: Logistic Regression (LOGREG)

**Logistic regression** uses a **linear discriminant function**, i.e. $g(\boldsymbol{x}) = \boldsymbol{w}^t \boldsymbol{x} + w_0$.

For the special case $p(\boldsymbol{x} \mid c) = \mathcal{N}(\boldsymbol{x};\, \boldsymbol{\mu}_{0,1},\, \Sigma)$, this is the same as LDA:

$$
\begin{aligned}
p(\boldsymbol{x} \mid c = 1) = \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_1, \Sigma)
&= e^{g(\boldsymbol{x})}\, \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_0, \Sigma)\, \frac{P(c = 0)}{P(c = 1)} \\
\Rightarrow\; g(\boldsymbol{x}) = w_0 + \boldsymbol{w}^t \boldsymbol{x}
&= \log \frac{P(c = 1)\, \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_1, \Sigma)}{P(c = 0)\, \mathcal{N}(\boldsymbol{x}; \boldsymbol{\mu}_0, \Sigma)}.
\end{aligned}
$$

*[Figure: Murphy Fig. 4.5 again — same two-Gaussian linear-boundary picture as slides 2 and 20, reused to identify the LOGREG decision rule with the LDA boundary in the Gaussian special case.]*

## Slide 23: Logistic Regression (LOGREG) — Bernoulli Setup

Two-class problem with Bernoulli RV $c$ taking values in $\{0, 1\}$ $\to$ sufficient to represent $P(1 \mid \boldsymbol{x})$, since $P(0 \mid \boldsymbol{x}) = 1 - P(1 \mid \boldsymbol{x})$.

"Success probability" of the Bernoulli RV: $\pi(\boldsymbol{x}) := P(1 \mid \boldsymbol{x})$.

Probability of miss ($c = 0$) or hit ($c = 1$) as a function of $\boldsymbol{x}$:

$$
p(c \mid \boldsymbol{x}) = \pi(\boldsymbol{x})^c\, (1 - \pi(\boldsymbol{x}))^{1-c},
\qquad \pi(\boldsymbol{x}) = P(c = 1 \mid \boldsymbol{x}).
$$

*[Figure: basketball example (adapted from Flury Fig. 7.5.1). Horizontal axis is shooting **distance** from $0$ to $20$; vertical axis is binary outcome **Hit (1) or Miss (0)**. Black dots cluster at $y = 1$ for short distances (mostly distance $\lesssim 7$, plus two outliers around $14$–$15$) and at $y = 0$ for long distances ($\gtrsim 6$, dense from $16$–$20$). A smooth red sigmoid curve fits through the cloud, starting at roughly $0.9$ at distance $0$ and decaying to $\approx 0.05$ by distance $20$. Pedagogical takeaway: the sigmoid models the **probability** of a hit as a smooth function of a continuous covariate, even though the outcomes themselves are $0/1$.]*

## Slide 24: Logistic Regression (LOGREG) — Sigmoid and Softmax

LOGREG: $g(\boldsymbol{x}) = \boldsymbol{w}^t \boldsymbol{x} + w_0 = \log \dfrac{P(c=1 \mid \boldsymbol{x})}{P(c=0 \mid \boldsymbol{x})} = \log \dfrac{\pi(\boldsymbol{x})}{1 - \pi(\boldsymbol{x})}$.

This implies $\dfrac{\pi(\boldsymbol{x})}{1 - \pi(\boldsymbol{x})} = \exp\{g(\boldsymbol{x})\}$, hence

$$
\pi(\boldsymbol{x}) = P(c = 1 \mid \boldsymbol{x}) = \frac{\exp\{g(\boldsymbol{x})\}}{1 + \exp\{g(\boldsymbol{x})\}} =: \sigma(g(\boldsymbol{x})).
$$

The **sigmoid** or **logistic** "squashing function"

$$
\sigma(z) = \frac{e^z}{1 + e^z} = \frac{1}{1 + e^{-z}}
$$

turns linear predictions into probabilities.

*[Figure: standard sigmoid curve. Horizontal axis $z \in [-4, 4]$, vertical axis $\sigma(z) \in [0, 1]$. Smooth monotone S-shape passing through $(0, 0.5)$, asymptoting to $0$ as $z \to -\infty$ and to $1$ as $z \to +\infty$. Steepest slope at the origin.]*

Simple extension for $K$ classes — the **softmax** function:

$$
P(c = k \mid \boldsymbol{x}) = \frac{\exp\{g_k(\boldsymbol{x})\}}{\sum_{m=1}^{K} \exp\{g_m(\boldsymbol{x})\}}.
$$

## Slide 25: Logistic Regression (LOGREG) — MLE

Assume that $w_0$ is "absorbed" in $\boldsymbol{w}$ using $\boldsymbol{x} \leftarrow (1, \boldsymbol{x})$. Estimate $\boldsymbol{w}$ by maximizing the **conditional likelihood**

$$
\hat{\boldsymbol{w}}_{\text{DISCR}} = \arg\max_{\boldsymbol{w}} \prod_{i=1}^{n} \pi(\boldsymbol{x}_i; \boldsymbol{w})^{c_i}\, (1 - \pi(\boldsymbol{x}_i; \boldsymbol{w}))^{1 - c_i},
$$

or by **minimizing the negative log-likelihood**:

$$
-l(\boldsymbol{w}) = -\sum_{i=1}^{n} \left[ c_i \log \pi(\boldsymbol{x}_i; \boldsymbol{w}) + (1 - c_i) \log(1 - \pi(\boldsymbol{x}_i; \boldsymbol{w})) \right].
$$

The **gradient of $l$** is:

$$
\nabla_{\boldsymbol{w}} l = \frac{\partial}{\partial \boldsymbol{w}} l(\boldsymbol{w})
= \sum_{i=1}^{n} \boldsymbol{x}_i (c_i - \pi_i).
$$

The $\pi_i$ depend non-linearly on $\boldsymbol{w}$ $\to$ the equation system $\nabla_{\boldsymbol{w}} l = \boldsymbol{0}$ cannot be solved analytically $\to$ iterative techniques needed (e.g. gradient descent).

## Slide 26: Logistic Regression (LOGREG) — Polynomial Bases

Simple binary classification problem in $\mathbb{R}^2$. Solved with LOGREG using polynomial basis functions.

*[Figure: 2D scatter in $(x_1, x_2)$ over roughly $[-4, 6] \times [-4, 3]$. Green plusses form a dense central blob around $(-1, 0)$; red plusses are spread through the rest of the plane, especially to the upper-right. Two LOGREG decision boundaries are overlaid: a **blue straight line** with positive slope (the linear/degree-1 fit) cutting diagonally across the plot — clearly mis-classifying many green points to the red side; and a **black curved boundary** (the polynomial-basis fit) that wraps around the green blob from below and to the right, correctly enclosing most green points. Pedagogical takeaway: a polynomial basis gives the curved decision region the data actually wants, where a linear boundary cannot.]*

## Slide 27: Logistic Regression and BIC

Example: polynomial logistic regression, $n = 100$.

$$
\phi_1(\boldsymbol{x}) = (1, x_1, x_2)^t, \qquad
\phi_2(\boldsymbol{x}) = (1, x_1, x_2, (x_1 + x_2)^2)^t.
$$

$$
-\mathrm{BIC} = \sum_{i=1}^{n} \left( -\log_2 p(y_i \mid \boldsymbol{x}_i, \hat{\boldsymbol{w}}) \right) + \frac{d}{2} \log_2(n).
$$

*[Figure: 2D scatter plot in $(x_1, x_2)$ on $[-3, 2] \times [-1.5, 1.5]$. Green plusses on the left ($x_1 \lesssim 0$), red plusses on the right — roughly **linearly separable** along a near-vertical boundary. Two fitted boundaries are overlaid: a blue near-vertical straight line (degree 1) and a black curve (degree 2) that nearly coincides with the line near the data but bends away above and below. With well-separated data, the linear model is sufficient.]*

| degree | #(param) | DL(data \| model) | DL(model)  | BIC score   |
|:------:|:--------:|:-----------------:|:----------:|:-----------:|
| 1      | 3        | 16.36 bits        | 9.97 bits  | **−26.33**  |
| 2      | 4        | 15.77 bits        | 13.29 bits | −29.06      |

> **Linear model wins** (higher $-\mathrm{BIC}$): the small reduction in data description length doesn't justify the extra parameter.

## Slide 28: Logistic Regression and BIC (cont'd)

Example: polynomial logistic regression, $n = 100$.

$$
\phi_1(\boldsymbol{x}) = (1, x_1, x_2)^t, \qquad
\phi_2(\boldsymbol{x}) = (1, x_1, x_2, (x_1 + x_2)^2)^t.
$$

$$
-\mathrm{BIC} = \sum_{i=1}^{n} \left( -\log_2 p(y_i \mid \boldsymbol{x}_i, \hat{\boldsymbol{w}}) \right) + \frac{d}{2} \log_2(n).
$$

*[Figure: 2D scatter plot in $(x_1, x_2)$ on $[-4, 6] \times [-4, 3]$ — the same configuration as slide 26: green plusses form a dense central blob around $(-1, 0)$; red plusses fill the remainder of the plane. The two fitted boundaries are again a blue diagonal line (degree 1) and a black curved boundary (degree 2) that wraps around the green blob. Here the **linear model is clearly inadequate** while the quadratic captures the structure.]*

| degree | #(param) | DL(data \| model) | DL(model)  | BIC score   |
|:------:|:--------:|:-----------------:|:----------:|:-----------:|
| 1      | 3        | 58.56 bits        | 9.97 bits  | −68.53      |
| 2      | 4        | 38.05 bits        | 13.29 bits | **−51.34**  |

> **Quadratic model wins** (higher $-\mathrm{BIC}$): the large drop in data DL ($58.56 \to 38.05$ bits) easily pays for the extra parameter.

## Slide 29: LOGREG and Perceptron

Gradient of log-likelihood (at step $k$):

$$
\nabla_{\boldsymbol{w}^{(k)}} l = \left.\frac{\partial}{\partial \boldsymbol{w}} l(\boldsymbol{w}) \right|_{\boldsymbol{w} = \boldsymbol{w}^{(k)}}
= \sum_{i=1}^{n} \boldsymbol{x}_i \left( c_i - \pi_i^{(k)} \right).
$$

Gradient descent (for negative log-likelihood): $\boldsymbol{w}^{(k+1)} = \boldsymbol{w}^{(k)} + \eta \nabla_{\boldsymbol{w}^{(k)}}$.

Assume a stream of data $\to$ **online** update for new observation $\boldsymbol{x}_i$:

$$
\boldsymbol{w}^{(k+1)} = \boldsymbol{w}^{(k)} + \eta (c_i - \pi_i^{(k)}) \boldsymbol{x}_i,
\qquad \pi_i^{(k)} = P(c = 1 \mid \boldsymbol{x}_i, \boldsymbol{w}^{(k)}).
$$

Now consider an approximation: define the **most probable label**

$$
\hat{c}_i = \arg\max_{c \in \{0, 1\}} P(c \mid \boldsymbol{x}_i, \boldsymbol{w}^{(k)})
$$

and replace $\pi_i$ with $\hat{c}_i$.

- If we predicted correctly, then $\hat{c}_i = c_i$ $\to$ approximate gradient is zero $\to$ update has no effect.
- If $\hat{c}_i = 0$ but $c_i = 1$: $\boldsymbol{w}^{(k+1)} = \boldsymbol{w}^{(k)} + \eta (c_i - \hat{c}_i) \boldsymbol{x}_i = \boldsymbol{w}^{(k)} + \eta \boldsymbol{x}_i$.

Note that **this is again the perceptron algorithm**.

> **Solution to most problems of the classical perceptron:** use the exact gradient instead of the approximation based on most probable labels. We do this in modern **Multi-Layer Perceptrons (MLP)**.

## Slide 30: Loss Function

LOGREG minimizes the negative log-likelihood

$$
-l(\boldsymbol{w}) = -\sum_{i=1}^{n} \left[ c_i \log \pi(\boldsymbol{x}_i; \boldsymbol{w}) + (1 - c_i) \log(1 - \pi(\boldsymbol{x}_i; \boldsymbol{w})) \right],
$$

where $z = \boldsymbol{w}^t \boldsymbol{x}$, $\pi = \dfrac{1}{1 + e^{-z}}$, $\;1 - \pi = \dfrac{e^{-z}}{1 + e^{-z}}$.

Introducing a **loss function**, we can write this as minimizing the average loss

$$
\frac{1}{n} \sum_{i=1}^{n} \operatorname{Loss}(c_i, z_i).
$$

## Slide 31: The Perceptron / LOGREG as a Neural Network

Can be viewed as an **output layer in a neural network**:

*[Figure: small computation graph. Bottom row of light-blue input nodes $x_1, x_2, \dots, x_d$ (with one dashed node indicating ellipsis) feeding upward into a green node that computes $z = \boldsymbol{w}^t \boldsymbol{x}$. A separate constant node "$1$" on the left feeds in via the bias weight $w_0$. The edges from inputs to $z$ are labeled $w_1 x_1, \dots, w_d x_d$. Above $z$, a red node holds the true label $c$, and both $z$ and $c$ feed into a tan node computing the loss $L(c, z)$. Pedagogical takeaway: a single (logistic) perceptron is exactly the output layer of a neural network — input → linear combination → loss against the label.]*

Adding additional layers $\to$ **Multi-Layer Perceptrons (MLP)**.
