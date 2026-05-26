---
course: Machine Learning
semester: Spring 2026
lecturer: Volker Roth
institution: University of Basel
document: Chapter 6 — Elements of Statistical Learning Theory
slides: 41
topics:
  - Frequentist decision theory, empirical risk, hypothesis space
  - Generalization and consistency of ERM
  - Hoeffding's inequality and finite hypothesis spaces
  - The key theorem of learning theory (Vapnik–Chervonenkis)
  - Shattering coefficient and growth function
  - VC dimension
  - Margin-based capacity and large-margin classifiers
references:
  - Vapnik & Chervonenkis (1998) — necessary and sufficient conditions for ERM consistency
  - Vapnik (1982) — VC bound for canonical hyperplanes with bounded norm
  - Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* — Figure 7.5 (sin(50x) counter-example)
  - Duda, Hart & Stork, *Pattern Classification* (Wiley, 2001) — Figure 5.2 (decision hyperplane geometry)
---

## Slide 1: Title

Machine Learning — Volker Roth, Department of Mathematics & Computer Science, University of Basel.

## Slide 2: Chapter 6 — Elements of Statistical Learning Theory

*[Figure: chapter cover schematic showing how the three quantities of interest behave as a function of sample size $n$. Three curves are plotted against $n$: a blue curve labeled $R[f_n]$ (true risk of the empirical risk minimizer) starting high and decreasing toward a horizontal line; a green curve labeled $R_{\text{emp}}[f_n]$ (empirical risk) starting low and rising to meet the same horizontal line from below; a black horizontal line labeled $R[f^*]$ (best achievable risk in the hypothesis space). Both colored curves carry shrinking error bars, narrowing as $n$ grows. Takeaway: ERM is consistent when both $R[f_n]$ and $R_{\text{emp}}[f_n]$ converge in probability to $R[f^*]$.]*

## Slide 3: A "black box" model of learning

*[Figure: block diagram with three boxes. Generator $G$ feeds an input $\boldsymbol{x}$ to both the supervisor $S$ and the learning machine $LM$. $S$ produces the true label $y$ and feeds it to $LM$ during training. $LM$ outputs a prediction $\bar y$. Arrows: $G \to \boldsymbol{x} \to S \to y$, $\boldsymbol{x} \to LM$, $y \to LM$, $LM \to \bar y$.]*

- **G** generates i.i.d. samples $\boldsymbol{x}$ according to unknown pdf $p^*(\boldsymbol{x})$.
- **S** outputs values $y$ according to unknown $p^*(y \mid \boldsymbol{x})$.
- **LM** is trained on a set of **observed pairs**, drawn from a **true but unknown "state of nature"** formalized by the joint probability $p^*(\boldsymbol{x}, y)$:

$$\mathcal{D} = \{(\boldsymbol{x}_1, y_1), \dots, (\boldsymbol{x}_n, y_n)\} \overset{\text{i.i.d.}}{\sim} p^*(\boldsymbol{x}, y).$$

LM tries to capture the relation between $\boldsymbol{x}$ and $y$.

## Slide 4: Frequentist Decision Theory

- We assume that $\boldsymbol{x}$ can be observed for every object, but the true class label is unknown $\to$ $y$ is the **unobservable state of nature**.
- Consider an **estimator** $\delta(\mathcal{D})$, defined as a prediction function $\hat{y} = f_\mathcal{D}(\boldsymbol{x})$. Since the dataset is random, $\delta$ is a random variable with a Frequentist interpretation $\to$ distribution of $\delta$ over random datasets $\to$ **sample distribution of estimator**.
- Compare estimated class membership against the "true" label via a loss function $L(y, f(\boldsymbol{x}))$.
- Define the **expected risk** as the average loss with respect to the true joint distribution:

$$R(f, p^*) = \mathbb{E}_{p^*(y, \boldsymbol{x})} L(y, f(\boldsymbol{x})) = \mathbb{E}_{p^*(\boldsymbol{x})} \mathbb{E}_{p^*(y \mid \boldsymbol{x})} L(y, f(\boldsymbol{x})).$$

We will usually denote this by $R(f)$, but keep in mind that it depends on the unknown state of nature $p^*$.

## Slide 5: Empirical risk

- Problem: we usually do not know the true state of nature $p^*$.
- Frequentist solution: approximate it with the empirical distribution for the $n$ observed samples in $\mathcal{D}$:

$$p_\mathcal{D}(\boldsymbol{x}, y \mid \mathcal{D}) = \frac{1}{n} \sum_{(\boldsymbol{x}_i, y_i) \in \mathcal{D}} \delta(\boldsymbol{x} - \boldsymbol{x}_i)\, \delta(y, y_i).$$

- This defines the **empirical risk** as the sample average of the loss:

$$R_{\text{emp}}(f \mid \mathcal{D}) = \frac{1}{n} \sum_{i=1}^n L(y_i, f(\boldsymbol{x}_i)).$$

We usually just write this as $R_{\text{emp}}(f)$, but note that it depends on a specific sample.

## Slide 6: Hypothesis space

- The best possible risk is defined as $\inf_f R[f]$.
- ...but we just have a sample $\mathcal{D}$. To find "good" functions we typically have to restrict ourselves to a **hypothesis space** $\mathcal{H}$ containing functions with some property (smoothness, etc.).
- In a hypothesis space $\mathcal{H}$, denote by $f^*$ the **best possible function that can be implemented** by the learning machine:

$$f^* = \arg\min_{f \in \mathcal{H}} R(f).$$

- Denote by $f_\mathcal{D} \in \mathcal{H}$ the **empirical risk minimizer** on a sample $\mathcal{D}$:

$$f_\mathcal{D} = \arg\min_{f \in \mathcal{H}} R_{\text{emp}}(f \mid \mathcal{D}).$$

Assuming a sample of size $n$, we usually write this as $f_n$, but keep in mind that it is defined for a specific sample $\mathcal{D}$.

## Slide 7: Generalization

- SLT gives results for bounding the error on the **unseen** data, given only the training data.
- There needs to be a relation that **couples past and future**.

> **Sampling Assumption.** The only assumption of SLT is that all samples (past and future) are i.i.d.

Typical structure of a bound: with probability $1 - \delta$ it holds that

$$R[f_n] \leq \underbrace{R_{\text{emp}}[f_n]}_{\text{known}} + \underbrace{\sqrt{\frac{a}{n}\left(\operatorname{capacity}(\mathcal{H}) + \ln \frac{b}{\delta}\right)}}_{\text{confidence term}},$$

with some constants $a, b > 0$.

## Slide 8: Convergence of random variables

**Definition (Convergence in Probability).** Let $X_1, X_2, \dots$ be random variables. We say that $X_n$ **converges in probability** to the random variable $X$ as $n \to \infty$ iff, for all $\varepsilon > 0$,

$$P(|X_n - X| > \varepsilon) \to 0, \quad \text{as } n \to \infty.$$

We write $X_n \xrightarrow{p} X$ as $n \to \infty$.

## Slide 9: The simplest case — Binary classification

> **Binary classification with 0/1 loss.** Our analysis considers the case where
> $$f : X \to \{-1, 1\}, \quad L(y, f(\boldsymbol{x})) = \tfrac{1}{2} |1 - f(\boldsymbol{x}) y|.$$

- Note: we can use any hypothesis space and apply the signum function:
  $$\mathcal{H}' = \{f' = \operatorname{sign}(f) \mid f \in \mathcal{H}\}.$$
- Similar SLT results are also available for other classification loss functions and for regression (not discussed here).

## Slide 10: Consistency of ERM

> **Consistency of ERM.** The principle of empirical risk minimization is consistent if for any $\varepsilon > 0$,
> $$\lim_{n \to \infty} P(|R[f_n] - R[f^*]| > \varepsilon) = 0$$
> and
> $$\lim_{n \to \infty} P(|R_{\text{emp}}[f_n] - R[f_n]| > \varepsilon) = 0.$$

*[Figure: same convergence schematic as on Slide 2 — $R[f_n]$ (blue) decreasing toward the horizontal line $R[f^*]$ (black); $R_{\text{emp}}[f_n]$ (green) rising toward it from below; both with shrinking error bars as $n$ grows. Visualizes the two consistency conditions stated above.]*

## Slide 11: A counter example

Why is bounding $P(|R_{\text{emp}}[f_n] - R[f^*]| > \varepsilon)$ **not** sufficient?

*[Figure: 1D plot, $x \in [0, 2]$, output in $\{-1, +1\}$. The blue curve $f^*$ is a smooth step function descending from $+1$ on the left half to $-1$ on the right half (transition near $x = 1$). The black curve $f_n$ is a high-frequency square wave that mostly takes value $+1$ on the left half and $-1$ on the right half, but with many narrow excursions to the opposite value. Red dots mark the training samples; on the samples, $f_n$ agrees with $f^*$. Takeaway: $f_n$ can have very small empirical risk (it agrees with the labels at every sample) yet have very different behavior from $f^*$ on the unsampled regions, so $R_{\text{emp}}[f_n] \approx R[f^*]$ does **not** imply $R[f_n] \approx R[f^*]$.]*

## Slide 12: Hoeffding's inequality

**Theorem (Hoeffding).** Let $\xi_i$, $i \in [0, n]$, be $n$ independent instances of a bounded random variable $\xi$ with values in $[a, b]$. Denote their average by $Q_n = \frac{1}{n} \sum_i \xi_i$. Then for any $\varepsilon > 0$,

$$\left.\begin{array}{r}P(Q_n - \mathbb{E}(\xi) \geq \varepsilon) \\ P(\mathbb{E}(\xi) - Q_n \geq \varepsilon)\end{array}\right\} \leq \exp\!\left(-\frac{2 n \varepsilon^2}{(b - a)^2}\right) \tag{1}$$

and

$$P(|Q_n - \mathbb{E}(\xi)| \geq \varepsilon) \leq 2 \exp\!\left(-\frac{2 n \varepsilon^2}{(b - a)^2}\right). \tag{2}$$

## Slide 13: Hoeffding's inequality (applied to 0/1 loss)

Let $\xi$ be the 0/1 loss function:

$$\xi = \tfrac{1}{2}|1 - f(\boldsymbol{x}) y| = L(y, f(\boldsymbol{x})).$$

Then

$$Q_n[f] = \frac{1}{n} \sum_{i=1}^n \xi_i = \frac{1}{n} \sum_{i=1}^n L(y_i, f(\boldsymbol{x}_i)) = R_{\text{emp}}[f]$$

and

$$\mathbb{E}[\xi] = \mathbb{E}[L(y, f(\boldsymbol{x}))] = R[f].$$

I.i.d. sampling assumption: the $\xi_i$ are independent instances of a bounded random variable $\xi$ with values in $[0, 1]$.

> **Hoeffding's Inequality for fixed functions.**
> $$P(|R_{\text{emp}}[f] - R[f]| > \varepsilon) \leq 2 \exp(-2 n \varepsilon^2).$$

## Slide 14: Hoeffding's inequality — rates and a caveat

> Hoeffding's inequality gives us rates of convergence for any **fixed** function.

Example: let $f \in \mathcal{H}$ be an arbitrary fixed function.

- For $\varepsilon = 0.1$ and $n = 100$:
  $$P(|R_{\text{emp}}[f] - R[f]| > 0.1) \leq 0.28.$$
- For $\varepsilon = 0.1$ and $n = 200$:
  $$P(|R_{\text{emp}}[f] - R[f]| > 0.1) \leq 0.04.$$

> **IMPORTANT (Caution!):** Hoeffding's inequality does **not** tell us that
> $$P(|R_{\text{emp}}[f_n] - R[f_n]| > \varepsilon) \leq 2 \exp(-2 n \varepsilon^2),$$
> because $f_n$ is chosen to minimize $R_{\text{emp}}$. **It is not a fixed function.**

## Slide 15: Consistency

*[Figure: Risk vs. hypothesis space. Horizontal axis labeled $\mathcal{H}$ (the function class), vertical axis labeled "Risk". Two U-shaped curves are drawn: an upper curve $R$ (true risk) and a lower curve $R_{\text{emp}}$ (empirical risk). The minimizer of $R$ is marked $f^*$; the minimizer of $R_{\text{emp}}$ is marked $f_n$ at a slightly different location. A vertical downward arrow at some other fixed function $f$ shows that for that fixed function, $R_{\text{emp}}[f]$ converges down to $R[f]$ pointwise. Takeaway: pointwise convergence at each $f$ does not yet imply that the location of the empirical minimum $f_n$ matches the location of the true minimum $f^*$.]*

For each **fixed** function $f$, $R_{\text{emp}}[f] \xrightarrow[n \to \infty]{P} R[f]$ (downward arrow). This does not mean that the empirical risk minimizer $f_n$ will lead to a value of risk that is as good as possible, $R[f^*]$ (consistency).

## Slide 16: Conditions for consistency

Let $f_n := \arg\min_{f \in \mathcal{H}} R_{\text{emp}}[f]$ and $f^* := \arg\min_{f \in \mathcal{H}} R[f]$. Then two trivial inequalities hold:

$$R[f] - R[f^*] \geq 0, \quad \forall f \in \mathcal{H},$$

$$R_{\text{emp}}[f] - R_{\text{emp}}[f_n] \geq 0, \quad \forall f \in \mathcal{H}.$$

*(The slide is shown in three build states: the second instantiates the first inequality at $f = f_n$, giving $R[f_n] - R[f^*] \geq 0$; the third instantiates the second inequality at $f = f^*$, giving $R_{\text{emp}}[f^*] - R_{\text{emp}}[f_n] \geq 0$. These two specific facts feed into the chain of inequalities on the next slide.)*

## Slide 17: Conditions for consistency (cont'd)

Adding the two non-negative quantities and rearranging:

$$\begin{aligned}
0 &\leq \overbrace{R[f_n] - R[f^*]}^{\geq 0} + \overbrace{R_{\text{emp}}[f^*] - R_{\text{emp}}[f_n]}^{\geq 0} \\
  &= R[f_n] - R_{\text{emp}}[f_n] + R_{\text{emp}}[f^*] - R[f^*] \\
  &\leq \underbrace{\sup_{f \in \mathcal{H}}(R[f] - R_{\text{emp}}[f])}_{\text{Assumption: } \xrightarrow[n \to \infty]{P} 0} + \underbrace{R_{\text{emp}}[f^*] - R[f^*]}_{\text{Hoeffding: } \xrightarrow[n \to \infty]{P} 0}.
\end{aligned}$$

Assume

$$\sup_{f \in \mathcal{H}}(R[f] - R_{\text{emp}}[f]) \xrightarrow[n \to \infty]{P} 0.$$

This is **one-sided uniform convergence** over all functions in $\mathcal{H}$.

## Slide 18: Conditions for consistency (cont'd)

$$\begin{aligned}
0 &\leq \overbrace{R[f_n] - R[f^*]}^{\geq 0} + \overbrace{R_{\text{emp}}[f^*] - R_{\text{emp}}[f_n]}^{\geq 0} \xrightarrow[n \to \infty]{P} 0 \\
  & \quad\;\; - R[f^*] + R_{\text{emp}}[f^*] \xrightarrow[n \to \infty]{P} 0 \\
  & \quad\;\; R[f_n] - R_{\text{emp}}[f_n] \xrightarrow[n \to \infty]{P} 0.
\end{aligned}$$

> $\sup_{f \in \mathcal{H}}(R[f] - R_{\text{emp}}[f]) \xrightarrow[n \to \infty]{P} 0 \;\Rightarrow\;$ **consistency** of ERM. Thus, it is a **sufficient** condition for consistency.

*[Figure: same convergence schematic as on Slides 2 and 10 — three curves $R[f_n]$, $R_{\text{emp}}[f_n]$, $R[f^*]$ converging together as $n$ grows; included here to visualize that the chain of inequalities just derived produces precisely this behavior.]*

## Slide 19: The key theorem of learning theory

**Theorem (Vapnik & Chervonenkis '98).** Let $\mathcal{H}$ be a set of functions with bounded loss for the distribution $F(x, y)$,

$$A \leq R[f] \leq B, \quad \forall f \in \mathcal{H}.$$

For the ERM principle to be consistent, it is **necessary and sufficient** that

$$\lim_{n \to \infty} P\!\left(\sup_{f \in \mathcal{H}} (R[f] - R_{\text{emp}}[f]) > \varepsilon\right) = 0, \quad \forall \varepsilon > 0.$$

Note: here, we looked only at the sufficient condition for consistency. For the necessary condition see (Vapnik & Chervonenkis '98).

## Slide 20: The key theorem of learning theory (cont'd)

- The key theorem asserts that any analysis of the convergence of ERM must be a **worst case analysis**.
- We will show: **consistency depends on the capacity of the hypothesis space**.

But there are some open questions:

- How can we check the condition for the theorem (uniform one-sided convergence) in practice?
- Are there "simple" hypothesis classes with guaranteed consistency?
- Analysis is still asymptotic. What can we say about finite sample sizes?

## Slide 21: Finite hypothesis spaces (two functions)

Assume the set $\mathcal{H}$ contains only 2 functions: $\mathcal{H} = \{f_1, f_2\}$. Let

$$C_\varepsilon^i := \{(\boldsymbol{x}_1, y_1), \dots, (\boldsymbol{x}_n, y_n) \mid R[f_i] - R_{\text{emp}}[f_i] > \varepsilon\}$$

be the set of samples for which the risks of $f_i$ differ by more than $\varepsilon$.

**Hoeffding's inequality:** $P(C_\varepsilon^i) \leq \exp(-2 n \varepsilon^2).$

**Union bound:**

$$\begin{aligned}
P\!\left(\sup_{f \in \mathcal{H}} (R[f] - R_{\text{emp}}[f]) > \varepsilon\right) &= P(C_\varepsilon^1 \cup C_\varepsilon^2) = P(C_\varepsilon^1) + P(C_\varepsilon^2) - P(C_\varepsilon^1 \cap C_\varepsilon^2) \\
&\leq P(C_\varepsilon^1) + P(C_\varepsilon^2) \leq 2 \exp(-2 n \varepsilon^2).
\end{aligned}$$

## Slide 22: Finite hypothesis spaces (N functions)

> Assume $\mathcal{H}$ contains a finite number of functions: $\mathcal{H} = \{f_1, \dots, f_N\}$.
>
> $$C_\varepsilon^i := \{(\boldsymbol{x}_1, y_1), \dots, (\boldsymbol{x}_n, y_n) \mid R[f_i] - R_{\text{emp}}[f_i] > \varepsilon\}$$
>
> **Hoeffding's inequality:** $P(C_\varepsilon^i) \leq \exp(-2 n \varepsilon^2).$
> **Union bound:** $P\!\left(\bigcup_{i=1}^N C_\varepsilon^i\right) \leq \sum_{i=1}^N P(C_\varepsilon^i) \leq N \exp(-2 n \varepsilon^2).$
>
> $$P\!\left(\sup_{f \in \mathcal{H}} (R[f] - R_{\text{emp}}[f]) > \varepsilon\right) \leq N \exp(-2 n \varepsilon^2) = \exp(\ln N - 2 n \varepsilon^2).$$
>
> - For any finite hypothesis space, ERM is consistent.
> - The convergence is exponentially fast.

## Slide 23: Some consequences

$$P\!\left(\sup_{f \in \mathcal{H}} R[f] - R_{\text{emp}}[f] > \varepsilon\right) \leq \exp(\ln N - 2 n \varepsilon^2).$$

- Bound holds **uniformly** for all functions in $\mathcal{H}$ $\to$ can use it for the functions that minimize $R_{\text{emp}}$.
- $\to$ We can **bound the test error**:

$$P(R[f_n] - R_{\text{emp}}[f_n] > \varepsilon) \leq \exp(\ln N - 2 n \varepsilon^2).$$

## Slide 24: Some consequences (cont'd)

Derive a **confidence interval** by equating the right-hand side to $\delta$ and solving for $\varepsilon$:

$$P(R[f_n] - R_{\text{emp}}[f_n] > \varepsilon) \leq \exp(\ln N - 2 n \varepsilon^2) =: \delta(\varepsilon),$$

$$P(R[f_n] - R_{\text{emp}}[f_n] \leq \varepsilon) \geq 1 - \delta(\varepsilon).$$

With probability at least $1 - \delta$ it holds that

$$R[f_n] \leq R_{\text{emp}}[f_n] + \varepsilon(\delta),$$

$$R[f_n] \leq R_{\text{emp}}[f_n] + \sqrt{\frac{a}{n}\left(\underbrace{\ln N}_{\operatorname{capacity}(\mathcal{H})} + \ln \frac{b}{\delta}\right)}, \quad \text{with } a = \tfrac{1}{2},\, b = 1.$$

- Bound depends only on $\mathcal{H}$ and $n$.
- However: "simple" spaces (like the space of linear functions) contain **infinitely many functions**.

## Slide 25: Infinite to finite (?)

> **Observation:** $R_{\text{emp}}[f]$ effectively refers only to a **finite** function class: for $n$ sample points $\boldsymbol{x}_1, \dots, \boldsymbol{x}_n$, the functions $f \in \mathcal{H}$ can take at most $2^n$ different value-vectors $y_1, \dots, y_n$.

*[Figure: 9-panel grid (3 × 3 layout), each panel shows the same fixed configuration of points in 2D but with a different binary labeling (filled vs. open dots). Different panels exhibit different ways the point set can be split. Illustrates that on a fixed sample of size $n$, only finitely many label assignments — at most $2^n$ — can be realized by any function class.]*

But this does not yet solve our problem: the confidence term $\ln(2^n)/n = \ln 2$ does not converge to $0$ as $n \to \infty$. But let's formalize this idea first...

## Slide 26: Infinite case — Shattering Coefficient

Let a sample $Z_n := \{(\boldsymbol{x}_1, y_1), \dots, (\boldsymbol{x}_n, y_n)\}$ be given. Denote by $\mathcal{N}(\mathcal{H}, Z_n)$ the cardinality of $\mathcal{H}$ when restricted to $\{\boldsymbol{x}_1, \dots, \boldsymbol{x}_n\}$, i.e. $\mathcal{H} \mid Z_n$ — the **number of functions from $\mathcal{H}$ that can be distinguished on the given sample**.

Consider now the maximum (over all possible $n$-samples):

**Definition (Shattering Coefficient).** The shattering coefficient is the maximum number of ways into which $n$ points can be classified by the function class:

$$\mathcal{N}(\mathcal{H}, n) = \max_{Z_n} \mathcal{N}(\mathcal{H}, Z_n).$$

Since $f(x) \in \{-1, 1\}$, $\mathcal{N}(\mathcal{H}, n)$ is finite, and

$$\mathcal{N}(\mathcal{H}, Z_n) \leq \mathcal{N}(\mathcal{H}, n) \leq 2^n.$$

## Slide 27: Example — linear functions, n = 2

> **Linear functions.** $\mathcal{H} = \{\operatorname{sign}(\langle \boldsymbol{w}, \boldsymbol{x}\rangle + b) \mid \boldsymbol{w} \in \mathbb{R}^2,\, b \in \mathbb{R}\}.$

*[Figure: 4-panel grid showing all $4 = 2^2$ possible binary labelings of 2 points in $\mathbb{R}^2$. Each panel shows the same two-point configuration with a different labeling (filled/open) and a dashed line representing a linear separator that realizes that labeling. All four labelings are achievable by some hyperplane.]*

- $\mathcal{N}(\mathcal{H}, 2) = 4 = 2^2.$

## Slide 28: Example — linear functions, n = 3

*[Figure: 8-panel grid showing all $8 = 2^3$ possible binary labelings of 3 points in $\mathbb{R}^2$ in general position (i.e. not collinear). For each labeling, a dashed line shows a hyperplane that realizes it. All eight labelings are achievable.]*

- $\mathcal{N}(\mathcal{H}, 3) = 8 = 2^3.$

## Slide 29: Example — linear functions, n = 4

*[Figure: large grid showing 14 panels, each a different binary labeling of 4 points in $\mathbb{R}^2$ together with a dashed linear separator that realizes it. Two of the $16 = 2^4$ possible labelings — the XOR-like configurations where diagonally opposite points have the same label — cannot be realized by any hyperplane and are missing from the grid.]*

- $\mathcal{N}(\mathcal{H}, 4) = 14 < 2^4.$

## Slide 30: Capacity concepts (VC capacity theorem)

- Recall: we search for other capacity measures of $\mathcal{H}$ replacing $\ln N$.
- We know $\underbrace{\mathcal{N}(\mathcal{H}, Z_n)}_{\text{depends on sample}} \leq \mathcal{N}(\mathcal{H}, n) \leq \underbrace{2^n}_{\text{too loose}}.$
- Dependency on the sample can be removed by averaging over all samples: $\mathbb{E}[\mathcal{N}(\mathcal{H}, Z_n)]$. It turns out that this is a valid capacity measure:

**Theorem (Vapnik and Chervonenkis).** Let $Z_{2n} = ((\boldsymbol{x}_1, y_1), \dots, (\boldsymbol{x}_{2n}, y_{2n}))$ be a sample of size $2n$. For any $\varepsilon > 0$ it holds that

$$P\!\left(\sup_{f \in \mathcal{H}} R[f] - R_{\text{emp}}[f] > \varepsilon\right) \leq 4 \exp\!\left(\ln \mathbb{E}[\mathcal{N}(\mathcal{H}, Z_{2n})] - \frac{n \varepsilon^2}{8}\right).$$

If $\ln \mathbb{E}[\mathcal{N}(\mathcal{H}, Z_{2n})]$ grows **sublinearly**, we get a **nontrivial bound**.

## Slide 31: Some consequences (VC capacity bound)

$$P\!\left(\sup_{f \in \mathcal{H}} R[f] - R_{\text{emp}}[f] > \varepsilon\right) \leq 4 \exp\!\left(\ln \mathbb{E}[\mathcal{N}(\mathcal{H}, Z_{2n})] - \frac{n \varepsilon^2}{8}\right).$$

- Bound holds uniformly for all functions in $\mathcal{H}$ $\to$ can use it for the functions that minimize $R_{\text{emp}}$.
- $\to$ We can **bound the test error**:

$$P(R[f_n] - R_{\text{emp}}[f_n] > \varepsilon) \leq 4 \mathbb{E}[\mathcal{N}(\mathcal{H}, Z_{2n})]\, \exp\!\left(-\frac{n \varepsilon^2}{8}\right).$$

- Derive a **confidence interval** by equating the right-hand side to $\delta$ and solving for $\varepsilon$. With probability at least $1 - \delta$ it holds that

$$R[f_n] \leq R_{\text{emp}}[f_n] + \varepsilon(\delta),$$

$$R[f_n] \leq R_{\text{emp}}[f_n] + \sqrt{\frac{8}{n}\left(\ln \mathbb{E}[\mathcal{N}(\mathcal{H}, Z_{2n})] + \ln \frac{4}{\delta}\right)}.$$

- Bound depends on $\mathcal{H}$, $n$, and the **unknown probability** $P(Z)$.

## Slide 32: VC Dimension and other capacity concepts

- **Growth function:** upper bound the expectation by the maximum:
  $$\mathcal{G}_\mathcal{H}(n) = \ln\!\left[\max_{Z_n} \mathcal{N}(\mathcal{H}, Z_n)\right] = \ln \underbrace{\mathcal{N}(\mathcal{H}, n)}_{\text{shattering coeff.}}.$$
- **VC-Dimension:** recall that $\mathcal{N}(\mathcal{H}, n) \leq 2^n$. Vapnik & Chervonenkis showed that either $\mathcal{N}(\mathcal{H}, n) = 2^n$ for **all** $n$, or there exists some **maximal** $n$ for which this is the case.

**Definition.** The **VC dimension** $h$ of a class $\mathcal{H}$ is the largest $n$ such that

$$\mathcal{N}(\mathcal{H}, n) = 2^n, \quad \text{or, equivalently, } \mathcal{G}_\mathcal{H}(n) = n \ln 2.$$

> **Interpretation.** The VC dimension is the maximal number of samples that can be classified in all $2^n$ possible ways.

## Slide 33: VC Dimension — illustration (n = 2 and n = 3)

*[Figure: composite of the panels from Slides 27 and 28 — on the left, the 4-panel grid showing all $2^2 = 4$ labelings of 2 points realized by linear functions; on the right, the 8-panel grid showing all $2^3 = 8$ labelings of 3 points realized by linear functions. Together these show that linear functions in $\mathbb{R}^2$ can shatter any set of 2 or 3 points in general position.]*

## Slide 34: VC Dimension — failure at n = 4

*[Figure: same 14-panel grid as on Slide 29, showing that only 14 of the $16 = 2^4$ possible labelings of 4 points in $\mathbb{R}^2$ are realizable by linear functions. The two missing labelings are the XOR-style configurations.]*

> 4 points in 2D cannot be labeled in all possible ways by linear functions. The VC-Dimension is **3**!

## Slide 35: A remarkable property of the growth function

**Theorem (Vapnik & Chervonenkis).** Let $\mathcal{H}$ be a class of functions with finite VC-dimension $h$. Then for $n \leq h$, $\mathcal{G}_\mathcal{H}(n)$ grows linearly with the sample size, and for all $n > h$:

$$\mathcal{G}_\mathcal{H}(n) \leq h\!\left(\ln \frac{n}{h} + 1\right).$$

*[Figure: plot of the growth function $\mathcal{G}_\mathcal{H}(n)$ against $n$, with $h \approx 30$ marked by a vertical line. Two curves are shown:*

| Regime | Curve | Behavior |
|---|---|---|
| $n \leq h$ | Blue, linear | $\mathcal{G}_\mathcal{H}(n) = n \ln 2$ — grows linearly with $n$, reaching ≈30 at $n = h$ |
| $n > h$ | Green, sublinear | $h(\ln(n/h) + 1)$ — grows logarithmically, reaching ≈66 at $n = 100$ |

*The blue line continues straight beyond $n = h$ for visual reference, diverging from the green bound. Takeaway: once $n$ exceeds $h$, the growth function is logarithmic in $n$ — sublinear — which is exactly what is needed for the VC bound on Slide 30 to be nontrivial.]*

## Slide 36: Capacity concepts — relation and bound structure

Relation of capacity concepts:

$$\underbrace{\ln \mathbb{E}[\mathcal{N}(\mathcal{H}, Z_{2n})]}_{\text{distribution dependent}} \leq \mathcal{G}_\mathcal{H}(n) \leq \underbrace{\overbrace{h\!\left(\ln \frac{n}{h} + 1\right)}^{\text{(sometimes) easy to compute}}}_{\text{distribution independent}}.$$

> **Structure of bounds:**
> $$R[f_n] \leq R_{\text{emp}}[f_n] + \sqrt{\frac{a}{n}\left(\operatorname{capacity}(\mathcal{H}) + \ln \frac{b}{\delta}\right)}.$$

> **If the VC Dimension is finite, we get non-trivial bounds!**

## Slide 37: VC-Dimension for linear functions

**Theorem.** The VC dimension of linear functions in $d$-dimensional space is $d + 1$.

**Question.** Does the number of parameters coincide with the VC-Dimension? **No!** Counter example:

*[Figure: plot of $\sin(50 x)$ for $x \in [0, 1]$, in orange, showing many oscillations. Blue and green square markers placed along $y = 0$ at various $x$ positions illustrate two opposite labelings: by choosing the frequency $\alpha$ large enough, $\operatorname{sign}(\sin(\alpha x))$ can produce any binary labeling on any finite set of points — the function class has only one parameter but unbounded labeling power. Source: Figure 7.5 in Hastie et al., *The Elements of Statistical Learning*.]*

> The VC-Dimension of $\{\operatorname{sign}(\sin(\alpha x)) \mid \alpha \in \mathbb{R}\}$ is **infinite**.

## Slide 38: Linear functions — Role of the margin

- Recall: the VC dimension of linear functions on $\mathbb{R}^d$ is $d + 1$.
- We need finite VC dimension for "simple" nontrivial bounds.
- **Question:** is learning impossible in **infinite**-dimensional spaces (e.g. Gaussian RBF kernels)?
- **Not necessarily!** The capacity of the **subset of hyperplanes with large classification margin** can be much smaller than the general VC dimension of all hyperplanes.

## Slide 39: Recall — Decision hyperplanes

- $f(\boldsymbol{x}; \boldsymbol{w})$ defines distance $r$ from $\boldsymbol{x}$ to the hyperplane: $\boldsymbol{x} = \boldsymbol{x}_p + r \frac{\boldsymbol{w}}{\|\boldsymbol{w}\|}.$
- $f(\boldsymbol{x}_p) = 0 \;\Rightarrow\; f(\boldsymbol{x}) = r \|\boldsymbol{w}\| \;\Leftrightarrow\; r = f(\boldsymbol{x}) / \|\boldsymbol{w}\|.$

*[Figure: 3D geometric diagram of a decision hyperplane $H$ in $\mathbb{R}^3$ with coordinate axes $x_1, x_2, x_3$. The hyperplane $H$ where $g(\boldsymbol{x}) = \boldsymbol{w}^t \boldsymbol{x} + w_0 = 0$ separates two regions $\mathcal{R}_1$ and $\mathcal{R}_2$. A test point $\boldsymbol{x}$ (red) lies in $\mathcal{R}_1$; its perpendicular foot on the hyperplane is $\boldsymbol{x}_p$ (red), and the perpendicular distance from $\boldsymbol{x}$ to $H$ is labeled $r$. The normal vector $\boldsymbol{w}$ (black, bold) emerges from the origin, and the offset of the hyperplane from the origin along the normal is $w_0 / \|\boldsymbol{w}\|$. Source: Figure 5.2 in Duda, Hart & Stork, *Pattern Classification*, Wiley 2001.]*

## Slide 40: Canonical hyperplanes

- The definition of a hyperplane is not unique: the weight vector $\boldsymbol{w}$ can be multiplied by any nonzero constant.
- The definition of a **canonical** hyperplane overcomes this ambiguity by additionally requiring

$$\min_{i = 1, \dots, n} \left|\boldsymbol{w}^t \boldsymbol{x}_i + w_0\right| = 1.$$

- Distance between the canonical hyperplane and the closest point: **margin** $r = 1 / \|\boldsymbol{w}\|$.

## Slide 41: Structure on canonical hyperplanes

**Theorem (Vapnik, 1982).** Let $R$ be the radius of the smallest ball containing the points $\boldsymbol{x}_1, \dots, \boldsymbol{x}_n$:

$$B_R(\boldsymbol{a}) = \{\boldsymbol{x} \in \mathbb{R}^d : \|\boldsymbol{x} - \boldsymbol{a}\| < R,\, \boldsymbol{a} \in \mathbb{R}^d\}.$$

The set of canonical hyperplane decision functions $f(\boldsymbol{w}, w_0) = \operatorname{sign}\{\boldsymbol{w}^t \boldsymbol{x} + w_0\}$ satisfying $\|\boldsymbol{w}\| \leq A$ has VC dimension $h$ bounded by

$$h \leq R^2 A^2 + 1.$$

> **Intuitive interpretation.** Margin $= 1 / \|\boldsymbol{w}\|$ $\to$ **minimizing $\operatorname{capacity}(\mathcal{H})$ corresponds to maximizing the margin.**

> **Structure of bounds:**
> $$R[f_n] \leq R_{\text{emp}}[f_n] + \sqrt{\frac{a}{n}\left(\operatorname{capacity}(\mathcal{H}) + \ln \frac{b}{\delta}\right)}.$$
>
> $\to$ **Large margin classifiers.**
