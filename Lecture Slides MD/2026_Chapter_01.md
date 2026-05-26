---
course: Machine Learning
semester: Spring 2026
lecturer: Volker Roth
institution: University of Basel
document: Chapter 1 — Probabilities
slides: 29
topics:
  - Probability basics
  - Important probability distributions
  - Bayes rule and conditional inference
  - Bayesian vs. frequentist interpretation
references:
  - Russell & Norvig, Artificial Intelligence: A Modern Approach (3rd ed.)
---

# Chapter 1: Probabilities

## Slide 2: Chapter outline

- Probability basics
- Some important probability distributions
- Bayes rule and conditional inference
- Origins of probabilities: Bayesian and frequentist interpretation

---

## Slide 3: Probability space

**Definition (Probability Space).** A probability space is the triple
$$(\Omega, \mathcal{S}, P)$$
where:

- $\Omega$ is the **sample/outcome space**, $\omega \in \Omega$ is a **sample point** / **atomic event**.
  *Example:* six possible rolls of a die: $\Omega = \{1,2,3,4,5,6\}$.
- $\mathcal{S}$ is a collection of **events** to which we are willing to assign probabilities. An event $a \in \mathcal{S}$ is any subset of $\Omega$, e.g. die roll $< 4$: $a = \{1,2,3\}$.
- $P$ is a mapping from events in $\mathcal{S}$ to $\mathbb{R}$ that satisfies the probability axioms.

---

## Slide 4: Axioms of probability

1. $P(a) \geq 0 \;\; \forall a \in \mathcal{S}$ — probabilities are non-negative.
2. $P(\Omega) = 1$ — the trivial event has maximal probability $1$.
3. If $a, b \in \mathcal{S}$ and $a \cap b = \emptyset$, then $P(a \cup b) = P(a) + P(b)$ — probability of two mutually disjoint events is the sum of their probabilities.

**Example.** $P(\text{die roll} < 4) = P(1) + P(2) + P(3) = \tfrac{1}{6}+\tfrac{1}{6}+\tfrac{1}{6} = \tfrac{1}{2}$.

---

## Slide 5: Random variables

**Definition (Random Variable).** A random variable $X$ is a function from sample points to some range, e.g. the reals
$$X : \Omega \to \mathbb{R},$$
or booleans $X : \Omega \to \{\text{true}, \text{false}\}$.

Real random variables are characterized by their distribution function.

**Definition (Cumulative Distribution Function).** Let $X : \Omega \to \mathbb{R}$ be a real-valued random variable. Define
$$F_X(x) = P(X \leq x),$$
which is the probability of the event $\{\omega \in \Omega : X(\omega) \leq x\}$.

---

## Slide 6: Boolean RVs and propositional logic

- Dentistry example: Boolean random variable (dental) *Cavity*.
- *Proposition*: answer to the question "do I have a cavity?" — *Cavity* = true is a proposition, also written *cavity*.
- A proposition corresponds to the **event** (set of sample points) where the proposition is true.

Given Boolean RVs $A$ and $B$:
- event $a$ = set of atomic events where $A(\omega) = \text{true}$
- event $\neg a$ = set of atomic events where $A(\omega) = \text{false}$
- event $a \wedge b$ = atomic events where $A(\omega) = \text{true}$ and $B(\omega) = \text{true}$

With Boolean variables, **event = propositional logic model** (e.g. $A = \text{true}, B = \text{false}$, or $a \wedge \neg b$).

> **Proposition = disjunction of events in which it is true.**
> Example: $(a \vee b) = (\neg a \wedge b) \vee (a \wedge \neg b) \vee (a \wedge b)$,
> hence $P(a \vee b) = P(\neg a \wedge b) + P(a \wedge \neg b) + P(a \wedge b)$.

---

## Slide 7: Dentistry example — Cavity and Toothache

|                  | Toothache = true | Toothache = false |
|------------------|------------------|-------------------|
| Cavity = true    | 0.12             | 0.08              |
| Cavity = false   | 0.08             | 0.72              |

For any proposition $\varphi$, sum the atomic events where it is true:

$$P(\text{cavity}) = P(\text{cavity} \wedge \text{toothache}) + P(\text{cavity} \wedge \neg \text{toothache}) = 0.12 + 0.08 = 0.2$$

$$P(\neg \text{toothache}) = 0.08 + 0.72 = 0.8$$

$$P(\text{cavity} \vee \text{toothache}) = 0.08 + 0.08 + 0.12 = 0.28$$

---

## Slide 8: Syntax for propositions

- **Boolean** RVs — e.g. *Cavity*; *Cavity = true* is a proposition (also written *cavity*).
- **Discrete** RVs (finite or infinite) — e.g. *Weather* $\in \langle \text{sunny, rain, cloudy, snow} \rangle$; *Weather = rain* is a proposition. Values must be **exhaustive and mutually exclusive**.
- **Continuous** RVs (bounded or unbounded) — e.g. *Temp = 21.6*; also allow *Temp < 22.0*.

---

## Slide 9: Probability distribution

**Unconditional probabilities** of propositions, e.g. $P(\text{Weather} = \text{sunny}) = 0.72$.

> **Bayesian interpretation:** belief, prior to arrival of any (new) evidence.

A **probability distribution** gives values for all possible assignments:
$$\mathbf{P}(\text{Weather}) = \langle 0.72, 0.10, 0.08, 0.10 \rangle \quad \text{(normalized, sums to 1)}.$$

A **joint probability distribution** for a set of RVs gives the probability of every atomic event on those RVs. Example $\mathbf{P}(\text{Weather}, \text{Cavity})$ — a $4 \times 2$ matrix:

| Weather =        | sunny | rain | cloudy | snow |
|------------------|-------|------|--------|------|
| Cavity = true    | 0.144 | 0.02 | 0.016  | 0.02 |
| Cavity = false   | 0.576 | 0.08 | 0.064  | 0.08 |

---

## Slide 10: Probability for continuous variables

Let $X$ describe an uncertain continuous quantity. **What is $P(a < X \leq b)$?**

Define events $A = (X \leq a)$, $B = (X \leq b)$, $W = (a < X \leq b)$. Since $B = A \cup W$ with $A, W$ mutually exclusive:
$$P(B) = P(A) + P(W) \;\Longrightarrow\; P(W) = P(B) - P(A).$$

Define the **cumulative distribution function (cdf)**
$$F(q) := P(X \leq q), \qquad P(W) = F(b) - F(a).$$

Assuming $F$ is absolutely continuous, define the **probability density function (pdf)**
$$p(x) := \frac{d}{dx} F(x).$$

Probability of being in a finite interval:
$$P(a < X \leq b) = \int_a^b p(x)\, dx.$$

For small intervals: $P(x < X \leq x + dx) \approx p(x)\, dx$, so
$$p(x) = \lim_{dx \to 0} \frac{P(x < X \leq x + dx)}{dx}.$$

**Note.** $p(x) \geq 0$ and $\int_{-\infty}^{+\infty} p(x)\, dx = 1$, but $p(x) > 1$ is possible.

---

## Slide 11: Continuous variables — example: uniform distribution

$$\operatorname{Unif}(a, b) = \frac{1}{b - a}\,\mathbb{I}(a \leq x \leq b).$$

*[Figure: cdf of $U(18, 26)$ — piecewise-linear, rising from 0 at $x=18$ to 1 at $x=26$. Right: pdf — constant value $0.125$ on $[18, 26]$, zero elsewhere. A small slice of width $dx$ is highlighted.]*

$p(X = 20.5) = 0.125$ really means
$$\lim_{dx \to 0} \frac{P(20.5 < X \leq 20.5 + dx)}{dx} = 0.125.$$

---

## Slide 12: Mean and variance

**Mean / expected value**, denoted $\mu$ or $\mathbb{E}[X]$.

- Discrete RVs: $\;\mathbb{E}[X] = \sum_{x \in \mathcal{X}} x\, p(x)$
- Continuous RVs: $\;\mathbb{E}[X] = \int_{\mathcal{X}} x\, p(x)\, dx$

If the integral is not finite, the mean is not defined.

**Variance** — measure of spread:
$$\operatorname{var}[X] =: \sigma^2 = \mathbb{E}[(X - \mu)^2] = \mathbb{E}[X^2 - 2X\mu + \mu^2]$$
$$= \mathbb{E}[X^2] - 2\mu\,\mathbb{E}[X] + \mu^2 = \mathbb{E}[X^2] - 2\mu^2 + \mu^2 = \mathbb{E}[X^2] - \mu^2.$$

The square root $\sqrt{\operatorname{var}[X]}$ is the **standard deviation**.

---

## Slide 13: Conditional probability

**Conditional** probability, e.g. $P(\text{cavity} \mid \text{toothache}) = 0.8$ — "probability of cavity is 80%, **given that toothache is all I know**".

> NOT "if toothache then 80% chance of cavity".

Notation for conditional distributions: $\mathbf{P}(\text{Cavity} \mid \text{Toothache})$ = a 2-element vector of 2-element vectors.

If we **know more**, e.g. cavity is also given, then $P(\text{cavity} \mid \text{toothache}, \text{cavity}) = 1$. The less specific belief remains valid after more evidence arrives, **but is not always useful**.

New evidence may be **irrelevant**, allowing simplification:
$$P(\text{cavity} \mid \text{toothache}, \text{die roll} = 3) = P(\text{cavity} \mid \text{toothache}) = 0.8.$$

---

## Slide 14: Conditional probability — formal

**Definition of conditional probability:**
$$P(a \mid b) = \frac{P(a \wedge b)}{P(b)} \quad \text{if } P(b) \neq 0.$$

**Product rule** (alternative formulation):
$$P(a \wedge b) = P(a \mid b)\, P(b) = P(b \mid a)\, P(a).$$

A general version holds for whole distributions:
$$\mathbf{P}(\text{Weather}, \text{Cavity}) = \mathbf{P}(\text{Weather} \mid \text{Cavity})\, \mathbf{P}(\text{Cavity}).$$

**Chain rule** (successive application of the product rule):
$$P(X_1, \ldots, X_n) = P(X_1, \ldots, X_{n-1})\, P(X_n \mid X_1, \ldots, X_{n-1})$$
$$= \cdots = \prod_{i=1}^{n} P(X_i \mid X_1, \ldots, X_{i-1}).$$

---

## Slide 15: Bayes rule

**Theorem (Bayes Rule).**
$$P(B \mid A) = \frac{P(A \mid B)\, P(B)}{P(A)}.$$

*Proof.* $P(A \mid B)\, P(B) = P(A, B) = P(B \mid A)\, P(A)$. $\square$

*[Figure: portrait of Thomas Bayes (1701–1761).]*

---

## Slide 16: Bayes rule — diagnostic from causal

Useful for assessing **diagnostic** probability from **causal** probability:
$$P(\text{Cause} \mid \text{Effect}) = \frac{\overbrace{P(\text{Effect} \mid \text{Cause})}^{\text{Prob(symptoms)}} \overbrace{P(\text{Cause})}^{\text{Prevalence}}}{P(\text{Effect})}.$$

**Example.** Let $M$ = meningitis (acute inflammation of the protective membranes covering brain/spinal cord), $S$ = stiff neck. Suppose:

- prevalence of meningitis: $P(m) = 1/50000$
- prior probability of stiff neck: $P(s) = 0.01$
- the symptom stiff neck given meningitis: $P(s \mid m) = 0.7$

$$P(m \mid s) = \frac{P(s \mid m)\, P(m)}{P(s)} = \frac{0.7 \times 1/50000}{0.01} = 0.0014.$$

> The posterior is still very small (≈ 1 in 700)!

---

## Slide 17: Why estimate causal direction?

**Question.** Why should it be easier to estimate $P(\text{Effect} \mid \text{Cause})$ than $P(\text{Cause} \mid \text{Effect})$?

Two answers in a medical setting:

1. **Data availability.** We may have access to a collection of health records for patients having meningitis — we can estimate $P(s \mid m)$. To directly estimate $P(m \mid s)$ we would need a database of all cases of the very unspecific symptom *stiff neck*.

2. **Robustness.** Diagnostic knowledge is **more fragile** than causal knowledge.
   - If a doctor has directly estimated $P(m \mid s)$, then a sudden epidemic raises $P(m)$ — but how to update $P(m \mid s)$?
   - Another doctor using Bayes rule knows $P(m \mid s) \propto P(s \mid m)\, P(m)$ should go up proportionally with $P(m)$.
   - **Causal information $P(s \mid m)$ is unaffected by the epidemic** — it simply reflects how meningitis works.

---

## Slide 18: Origins of probabilities — Frequentist & Objectivist

Historically, probabilities have been viewed in several ways.

**Frequentist position** — probabilities come from **measurements**.
- The assertion $P(\text{cavity}) = 0.05$ means $0.05$ is the fraction that would be observed in the limit of infinitely many samples.
- From a finite sample, we estimate this true fraction and the accuracy of the estimate.

**Objectivist view** — probabilities are actual **properties of the universe**.
- An excellent example: quantum phenomena.
- A less clear example: coin flipping — uncertainty is probably due to our uncertainty about the initial conditions of the coin.

---

## Slide 19: Origins of probabilities — Subjectivist (Bayesian)

**Subjectivist view** — probabilities are an agent's **degrees of belief**, rather than having any external physical significance.

The **Bayesian view** allows any self-consistent ascription of prior probabilities to propositions, but then insists on proper **Bayesian updating** as evidence arrives.

For example, $P(\text{cavity}) = 0.05$ denotes the degree of belief that a random person has a cavity *before* any actual observation. Updating on evidence "person has a toothache":
$$P(\text{cavity} \mid \text{toothache}) = \alpha\, P(\text{toothache} \mid \text{cavity})\, P(\text{cavity}).$$

---

## Slide 20: The reference class problem

The Bayesian viewpoint is often criticized because of its use of subjective beliefs — but **even a strict frequentist position involves subjective analysis**.

**Example.** A doctor takes a frequentist approach: she examines a large number of people to establish the probability of heart disease. To be accurate she tries to measure "similar people" (e.g. she knows gender might be important) — this is the **reference class**.

- ...but other variables might also be important...
- Taken to an extreme, all people are different — the reference class is empty.
- Some subjective assumptions must be involved in the design of nonempty reference classes — a tricky problem in the philosophy of science.

---

## Slide 21: Common continuous distributions — Normal

The **pdf of the normal distribution**:
$$p(x \mid \mu, \sigma^2) = \frac{1}{\sqrt{2\pi \sigma^2}}\, \exp\!\left(-\frac{(x - \mu)^2}{2 \sigma^2}\right),$$
where $\mu$ is the mean, $\sigma^2$ is the variance. The **inverse variance** is sometimes called **precision**.

The **cdf of the standard normal** is the integral
$$\Phi(x) = \frac{1}{\sqrt{2\pi}} \int_{-\infty}^{x} e^{-t^2/2}\, dt,$$
which has **no closed-form expression**. It is sometimes expressed via the **error function**
$$\operatorname{erf}(x) = \frac{2}{\sqrt{\pi}} \int_0^x e^{-t^2}\, dt,$$
as
$$\Phi(x) = \frac{1}{2}\left[1 + \operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right].$$

---

## Slide 22: Standard normal — central interval

*[Figure: left panel — cdf of the standard normal $\mathcal{N}(0,1)$; right panel — corresponding pdf with two shaded tails of mass $\alpha/2$ each, marking cutoff points $\Phi^{-1}(\alpha/2)$ and $\Phi^{-1}(1 - \alpha/2)$.]*

- Shaded regions each contain $\alpha/2$ of the probability mass — the non-shaded central region contains $1 - \alpha$.
- Left cutoff: $\Phi^{-1}(\alpha/2)$. By symmetry, right cutoff: $\Phi^{-1}(1 - \alpha/2) = -\Phi^{-1}(\alpha/2)$.
- For $\alpha = 0.05$ the central interval is 95%; cutoffs are $-1.96$ and $+1.96$.

---

## Slide 23: Limit case — Dirac's delta

If $\sigma \to 0$, $p(x)$ tends to zero at any $x \neq \mu$ but grows without limit at $x = \mu$, while its integral remains $1$. This is defined via **Dirac's delta function** $\delta$, translated by the mean: $p(x) = \delta(x - \mu)$, where
$$\delta(x) = \begin{cases} +\infty, & x = 0 \\ 0, & x \neq 0 \end{cases},$$
constrained by
$$\int_{-\infty}^{\infty} \delta(x)\, dx = 1.$$

**Sifting property** — selects a single term out of an integral:
$$\int_{-\infty}^{\infty} f(x)\, \delta(x - z)\, dx = f(z),$$
since the integrand is non-zero only when $x - z = 0$.

---

## Slide 24: Central Limit Theorem

- Sums of independent normal RVs always have a normal distribution.
- Under fairly common conditions, the **sum of many i.i.d. RVs has an approximately normal distribution**.

Let $X_1, \ldots, X_n$ be i.i.d. RVs with the same (arbitrary) distribution, zero mean, and variance $\sigma^2$. Define
$$Z = \sqrt{n}\left(\frac{1}{n} \sum_{i=1}^{n} X_i\right).$$
Then as $n$ increases, the distribution of $Z$ tends to $\mathcal{N}(0, \sigma^2)$.

---

## Slide 25: Frequentist & Bayesian — a simple example (setup)

Assume $x_1, \ldots, x_n$ are drawn i.i.d. from $\mathcal{N}(\mu, \sigma^2)$ with **known** variance $\sigma^2$. **What can be said about $\mu$?**

**Frequentist view:** no further probabilistic assumptions — treat $\mu$ as an **unknown constant**.

**Theorem (sum of independent normals).** If $X \sim \mathcal{N}(\mu_X, \sigma_X^2)$, $Y \sim \mathcal{N}(\mu_Y, \sigma_Y^2)$ are independent and $Z = X + Y$, then $Z \sim \mathcal{N}(\mu_X + \mu_Y,\, \sigma_X^2 + \sigma_Y^2)$.

**Theorem (affine transformation).** If $Y = c + bX$ with $X \sim \mathcal{N}(\mu, \sigma^2)$, then $Y \sim \mathcal{N}(c + b\mu,\, b^2 \sigma^2)$.

The **sample mean** $\bar{x} = \sum_i x_i / n$ is the observed value of the RV
$$\bar{X} \sim \mathcal{N}(\mu, \bar{\sigma}^2), \qquad \bar{\sigma}^2 = \frac{n \sigma^2}{n^2} = \frac{\sigma^2}{n}.$$

---

## Slide 26: Frequentist confidence interval — derivation

Define the transformed random variable
$$B := \frac{\mu - \bar{X}}{\bar{\sigma}} \sim \mathcal{N}(0, 1) \quad \text{(standard normal)}.$$

Use the normal cdf $\Phi(k_c) = P(B < k_c)$ to derive an **upper limit for $\mu$**:
$$
\begin{aligned}
P(B < k_c) &= \Phi(k_c) = 1 - c \\
&= P(-\bar{\sigma} B > -\bar{\sigma} k_c) \\
&= P(\underbrace{\mu - \bar{\sigma} B}_{\bar{X}} > \mu - \bar{\sigma} k_c) \\
&= P(\bar{X} + \bar{\sigma} k_c > \mu).
\end{aligned}
$$
Hence
$$P(\mu < \bar{X} + \bar{\sigma} k_c) = 1 - c.$$

Defining $B' = -B$ gives a corresponding **lower limit** by symmetry.

---

## Slide 27: Frequentist coverage — illustration

*[Figure: standard-normal pdf (black) overlaid with cdf (red); a vertical line marks $k_c$ where the cdf reaches $1 - c = 0.95$. Highlights that $\Phi(k_c) = 0.95$ corresponds to the 95% one-sided cutoff.]*

---

## Slide 27 (cont'd): Interpretation of the frequentist statement

The statement $P(\mu < \bar{X} + \bar{\sigma} k_c) = 1 - c$ can be interpreted as specifying a **hypothetical long run of statements about the constant $\mu$, a portion $1 - c$ of which is correct**.

- $\bar{X}$ is a RV that takes one specific value $\bar{x}$ for one dataset of $n$ observations $\{x_1, \ldots, x_n\}$.
- For the actually observed $\bar{x}$, the statement $\mu < \bar{x} + \bar{\sigma} k_c$ is **one** of a long run of such statements about $\mu$.
- Arguments involving probability **only via its (hypothetical) long-run frequency interpretation** are called **frequentist**.
- In the frequentist world we define procedures for assessing evidence that are calibrated by how they would perform **were they used repeatedly**.

---

## Slides 27–28 (figures): Empirical frequentist coverage as $N$ grows

*[Figure series: same standard-normal pdf shown five times, each panel labelled with $N$ (number of repeated experiments) and the empirical % of intervals that contained the true $\mu$:]*

| $N$ (repetitions) | % true (intervals covering $\mu$) |
|-------------------|----------------------------------|
| 1                 | 100                              |
| 100               | 92                               |
| 200               | 93.5                             |
| 500               | 95.4                             |
| 1000              | 95.7                             |

*[Visual takeaway: as $N$ grows, the empirical coverage rate converges to the nominal $1 - c = 0.95$, illustrating exactly the long-run-frequency interpretation from slide 27.]*

---

## Slide 28: Bayesian view — same example

From the Bayesian viewpoint, we treat $\mu$ as having a probability distribution **both with and without the data** — i.e. $\mu$ is a **random variable**.

**Bayes' theorem:**
$$p(\mu \mid \bar{x}) \propto p(\bar{x} \mid \mu)\, p(\mu).$$

**Intuitive idea:**
- All relevant information about $\mu$ is in the conditional distribution given the data.
- This distribution is determined by the elementary formulae of probability theory.
- Remaining problems are purely computational.

**Worked example.** Choose prior $p(\mu) = \mathcal{N}(m, \nu^2)$ — then the posterior is $p(\mu \mid \bar{x}) = \mathcal{N}(\tilde{m}, \tilde{\nu}^2)$ with
$$\tilde{m} = \frac{\bar{x}/\bar{\sigma}^2 + m/\nu^2}{1/\bar{\sigma}^2 + 1/\nu^2}, \qquad \tilde{\nu}^2 = \frac{1}{1/\bar{\sigma}^2 + 1/\nu^2}.$$

> **"Normal likelihood times normal prior gives normal posterior."**

---

## Slide 29: Bayesian credible interval & comparison to frequentist

Same reasoning as before — define the transformed
$$\tilde{B} := \frac{\mu - \tilde{m}}{\tilde{\nu}} \sim \mathcal{N}(0, 1).$$

**Upper limit for $\mu$:** $P(\mu < \tilde{m} + k_c\, \tilde{\nu}) = 1 - c$.

**Asymptotic equivalence.** If the prior variance $\nu^2 \gg \bar{\sigma}^2$ and the prior mean $m$ is not too different from $\bar{X}$, this limit agrees closely with the frequentist one (because $\tilde{m} \approx \bar{x}$ and $\tilde{\nu} \approx \bar{\sigma}$). The approximation becomes **exact in the limit $n \to \infty$**, since then $\bar{\sigma}^2 = \sigma^2/n \to 0$.

This broad parallel is **not specific to the normal distribution** — it follows largely from the **central limit theorem**.

> **Warning:** there *are* situations with fundamental differences between Bayesian and frequentist analyses.

**Further reading:** the "likelihood principle" (<https://en.wikipedia.org/wiki/Likelihood_principle>); "The Interplay of Bayesian and Frequentist Analysis" by M. J. Bayarri & J. O. Berger; D. R. Cox, *Principles of Statistical Inference*, Cambridge, 2006.
