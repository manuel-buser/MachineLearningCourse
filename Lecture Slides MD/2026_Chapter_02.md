---
course: Machine Learning
semester: Spring 2026
lecturer: Volker Roth
institution: University of Basel
document: Chapter 2 — Generative models for discrete data
slides: 48
topics:
  - Foundations of Bayesian inference
  - Bayesian concept learning (the number game)
  - Beta-binomial model (tossing coins)
  - Dirichlet-multinomial model (rolling dice)
  - Simple language models (n-grams)
references:
  - Tenenbaum (1999) — number game
  - Murphy, "Machine Learning" (2012), Figures 3.1, 3.2, 3.4, 3.5
  - alvinntnu.github.io/python-notes/nlp/language-model.html
---

# Chapter 2: Generative models for discrete data

## Slide 2: Chapter outline

- Foundations of Bayesian inference
- Bayesian concept learning: the number game
- The beta-binomial model: tossing coins
- The Dirichlet-multinomial model: rolling dice
- Example: simple language models

---

## Slide 3: Bayesian concept learning — motivation

Consider how a child learns the meaning of the word *dog*.

- Presumably from **positive examples**, like "look at the cute dog!"
- Negative examples are much less likely — "look at that non-dog" (?)

*[Figure: three photographs side by side — two beagle puppies (positive examples of "dog") and a red fox (a near-miss / non-example), illustrating that a child receives only positive instances and must still learn the concept boundary.]*

- **Psychological research has shown that people can learn concepts from positive examples alone.**
- Learning the meaning of a word $=$ concept learning $=$ binary classification: $f(x) = 1$ if $x$ is an example of concept $C$, and $0$ otherwise.
- Standard classification requires positive *and* negative examples — but **Bayesian concept learning uses positive examples alone.**

---

## Slide 4: The number game (Tenenbaum 1999)

The instructor picks an arithmetical concept $C$, e.g. "prime number" or "powers of two", and gives a (random) series of positive examples
$$\mathcal{D} = \{x_1, \ldots, x_N\} \quad \text{drawn from } C.$$

**Question: does a new $\tilde{x}$ belong to $C$?**

This is a variation of a common type of elementary-school exercise (e.g. "*Übungsblatt: Zahlenfolgen bis 100*" — given a sequence like $87, 86, 85, 84, \ldots$, fill in the next four entries and state the rule).

---

## Slide 5: The number game — intuition

Consider integers in $[1, 100]$. **I tell you that $16$ is a positive example. What are other positive examples?**

With only one example, predictions are vague.

> **Intuition: numbers similar to $16$ are more likely.**

But what does *similar* mean? $17$ (close by), $6$ (one digit in common), $32$ (also even and a power of $2$), etc.

Represent this as a probability distribution:
$$p(\tilde{x} \mid \mathcal{D}) := \text{probability that } \tilde{x} \in C \text{ given } \mathcal{D},$$
the **posterior predictive distribution**.

- After seeing $\mathcal{D} = \{16, 8, 2, 64\}$ you may guess "powers of two".
- ...if instead $\mathcal{D} = \{16, 23, 19, 20\}$, the rule looks different.

How can we explain this behaviour and emulate it in a machine? Suppose we have a **hypothesis space** of concepts $\mathcal{H}$.

---

## Slide 6: The number game — empirical human predictions

*[Figure: stacked histograms of empirical $p(\tilde{x} \mid \mathcal{D})$ averaged over 8 humans (Murphy 2012, Fig. 3.1), one row per dataset. Pedagogical takeaway in three regimes:]*

- $\mathcal{D} = \{16\}$ and $\mathcal{D} = \{60\}$: **diffuse similarity** — broad spread, slight peaks at numerically/structurally related numbers.
- $\mathcal{D} = \{16, 8, 2, 64\}$: **rule-like behaviour** — sharp peaks at *all* powers of $2$.
- $\mathcal{D} = \{16, 23, 19, 20\}$ and $\{60, 80, 10, 30\}$: **focused similarity** — concentrated around the numerical neighbourhood (e.g. numbers near $20$).

---

## Slide 7: Version space — and its limits

**Version space:** the subset of $\mathcal{H}$ consistent with $\mathcal{D}$. As more examples are seen, the version space shrinks and we become increasingly certain about the concept.

**Example.** $\mathcal{H} = \{\text{even, odd, multiples of 4, powers of 2, prime, powers of 2 except for 32}\}$.

- $\mathcal{D} = \{16\}$ — consistent: {even, multiples of 4, powers of 2, powers of 2 except 32}; eliminated: {odd, prime}.
- $\mathcal{D} = \{16, 8, 2\}$ — consistent: {even, powers of 2, powers of 2 except 32}; further eliminated: {multiples of 4, prime}.

**But the version space is not the whole story.**

- After $\mathcal{D} = \{16\}$ many rules remain consistent — how do you combine them to predict whether $\tilde{x} \in C$?
- After $\mathcal{D} = \{16, 8, 2, 64\}$, why pick "powers of two" rather than "all even numbers" or "powers of two except 32" — all equally consistent with the evidence?

→ Need a **Bayesian explanation.**

---

## Slide 8: Likelihood — the size principle

Having seen $\mathcal{D} = \{16, 8, 2, 64\}$ we must explain why we choose
$$h_{\text{two}} = \text{"powers of two"}, \quad \text{and not} \quad h_{\text{even}} = \text{"even numbers"}.$$

**Key intuition: avoid suspicious coincidences.** If the true concept were $h_{\text{even}}$, why did we only see powers of two?

**Formalization.** Assume examples are sampled **uniformly at random** from the **extension** of a concept (the set of numbers belonging to it), e.g. $h_{\text{even}} = \{2, 4, 6, \ldots, 100\}$.

Probability of sampling $x$ from $h$:
$$P(x \mid h) = \frac{1}{|h|} = \frac{1}{50} \quad \text{for } h = h_{\text{even}}.$$

Probability of independently sampling $N$ items (with replacement):
$$p(\mathcal{D} \mid h) = \left[\frac{1}{|h|}\right]^N.$$

*[Figure: dice illustration with concept-specific faces showing uniform $1/50$ probability over even numbers $\{2, 4, 6, \ldots, 100\}$.]*

---

## Slide 9: Likelihood ratio and Occam's razor

Let $\mathcal{D} = \{16\}$:
$$p(\mathcal{D} \mid h_{\text{two}}) = 1/6 \quad \text{(6 powers of two below 100)}, \qquad p(\mathcal{D} \mid h_{\text{even}}) = 1/50.$$

So the likelihood favours $h_{\text{two}}$. After 4 examples,
$$p(\mathcal{D} \mid h_{\text{two}}) = (1/6)^4, \qquad p(\mathcal{D} \mid h_{\text{even}}) = (1/50)^4,$$
a **likelihood ratio of nearly 5000:1** in favour of $h_{\text{two}}$. This formalizes the intuition that $\mathcal{D} = \{16, 8, 2, 64\}$ would be a very suspicious coincidence under $h_{\text{even}}$.

> **Size principle:** the model favours the *"simplest"* (smallest-extension) hypothesis consistent with the data. Known as **Occam's razor**.

**William of Ockham (1287–1347):** when presented with competing hypotheses that make the same predictions, select the simplest one.

---

## Slide 10: Prior — handling "unnatural" hypotheses

Given $\mathcal{D} = \{16, 8, 2, 64\}$, the hypothesis
$$h' = \text{"powers of two except 32"}$$
is *even more likely* (by likelihood) than
$$h = \text{"powers of two"},$$
because $h'$ does not need to explain the coincidence that $32$ is missing. However, $h'$ seems *conceptually unnatural*.

→ Capture this by assigning **low prior probability** to "unnatural" concepts.

Your prior may differ from mine — this **subjective aspect** is a source of much controversy. But priors are useful:

- If told the numbers come from an arithmetic rule, then given $1200, 1500, 900$, you might think $400$ is likely but $1183$ is unlikely.
- If told they are healthy cholesterol levels, you would think $400$ is unlikely and $1183$ is likely.

---

## Slide 11: Prior — concrete example

> The prior is the mechanism to formalize background knowledge. **Without it, rapid learning is impossible.**

Example construction:
- Uniform probability across 30 simple arithmetical concepts.
- Boost "even" and "odd" a priori.
- Include two unnatural concepts, "powers of 2 plus 37" and "powers of 2 except 32", with low prior weight.

*[Figure: bar chart of the prior $p(h)$ across all 30 hypotheses (Murphy 2012, Fig. 3.2). Dominant bars on "even" and "odd"; uniform smaller bars on the rest; tiny bars on the two unnatural concepts.]*

---

## Slide 12: Bayes formula

$$\underbrace{P(h \mid \mathcal{D})}_{\text{a-posteriori (after observing data)}} \;\propto\; \underbrace{P(\mathcal{D} \mid h)}_{\text{Likelihood (how well does } h \text{ explain the data?)}} \;\cdot\; \underbrace{P(h)}_{\text{a-priori (before observing anything)}}$$

*[Figure: portrait of Thomas Bayes (1701–1761), English statistician, philosopher and Presbyterian minister.]*

---

## Slide 13: Posterior, MAP, and the Dirac measure

The posterior is likelihood $\times$ prior, normalized:
$$p(h \mid \mathcal{D}) = \frac{1}{p(\mathcal{D})} p(\mathcal{D} \mid h)\, p(h) = \frac{p(h)\, \mathbb{I}(\mathcal{D} \in h) / |h|^N}{\sum_{h' \in \mathcal{H}} p(h')\, \mathbb{I}(\mathcal{D} \in h') / |h'|^N},$$
where $\mathbb{I}(\mathcal{D} \in h) = 1$ iff the data lie in the extension of $h$.

After $\mathcal{D} = \{16, 8, 2, 64\}$ the likelihood is sharply peaked on *powers of two*, and this dominates the posterior.

In general, with enough data the posterior $p(h \mid \mathcal{D})$ becomes peaked on a single concept — the **MAP estimate**:
$$p(h \mid \mathcal{D}) \to \delta_{\hat{h}^{\text{MAP}}}(h), \qquad \hat{h}^{\text{MAP}} = \arg\max_h p(h \mid \mathcal{D}),$$
the posterior **mode**. Here $\delta$ is the **Dirac measure**:
$$\delta_x(A) = \begin{cases} 1, & x \in A, \\ 0, & \text{otherwise.} \end{cases}$$

---

## Slide 14: MAP, MLE, consistency

The MAP estimate can be written as
$$\hat{h}^{\text{MAP}} = \arg\max_h p(h \mid \mathcal{D}) = \arg\max_h\, \big[\log p(\mathcal{D} \mid h) + \log p(h)\big].$$

Likelihood depends **exponentially** on $N$, the prior stays constant — so as $N$ grows, MAP converges to the **maximum likelihood estimate (MLE)**:
$$\hat{h}^{\text{MLE}} = \arg\max_h p(\mathcal{D} \mid h) = \arg\max_h \log p(\mathcal{D} \mid h).$$

> **Enough data overwhelms the prior.**

If the true hypothesis lies in $\mathcal{H}$, MAP/MLE converge to it — Bayesian inference and ML estimation are **consistent estimators**. We say the hypothesis space is **identifiable in the limit** — we can recover the truth in the limit of infinite data.

---

## Slide 15: Visualizing prior, likelihood, posterior

*[Figure: two side-by-side panels (Murphy 2012, Fig. 3.2). Each panel shows three vertical bar charts — prior, likelihood, posterior — over the 30-hypothesis vocabulary. Left panel uses $\mathcal{D} = \{16\}$: prior weights "even"/"odd" highest; likelihood is high for many compatible rules including "powers of 4" and "powers of 2"; posterior spreads across several. Right panel uses $\mathcal{D} = \{16, 8, 2, 64\}$: likelihood is now extremely peaked on "powers of 2", and the posterior collapses almost entirely there. Demonstrates posterior peaking with more evidence and the dominance of likelihood as $N$ grows.]*

---

## Slide 16: Generating new numbers — two-stage sampling

*[Figure: two dice side-by-side. Left ("arithmetic concept" dice) — faces labelled with hypotheses, each weighted by posterior probability given the observation $\{16\}$: e.g. "powers of 4" 0.35, "powers of 2" 0.20, "even" 0.10. Right ("next number" dice) — faces are concept-specific (e.g. for "powers of 2": $\{2,4,8,16,32,64\}$) with uniform $1/6$ probabilities. The two-stage process: first sample a concept from the posterior, then sample a number uniformly from that concept's extension.]*

---

## Slide 17: Number game — posterior predictive distribution

What is the probability of sampling a new number $\tilde{x}$? The **posterior predictive distribution**:
$$p(\tilde{x} \mid \mathcal{D}) = \sum_h p(\tilde{x} \mid h)\, p(h \mid \mathcal{D}),$$
a weighted average of the predictions of each hypothesis — known as **Bayes model averaging**.

- Small dataset → vague posterior → broad predictive distribution.
- Once we have "figured things out", the posterior collapses to a delta function at the MAP estimate:
$$p(\tilde{x} \mid \mathcal{D}) = \sum_h p(\tilde{x} \mid h)\, \delta_{\hat{h}^{\text{MAP}}}(h) = p(\tilde{x} \mid \hat{h}).$$
This is the **plug-in approximation** — and **in general it under-represents uncertainty**.

Typically, plug-in and full-Bayesian predictions differ substantially for small $N$ (though they converge to the same answer as $N \to \infty$).

---

## Slide 18: Posterior predictive — version 2 (membership query)

In practice we may ask a slightly different question: **what is the probability that a given integer $\tilde{x}$ belongs to the unknown arithmetic concept $C$?**

$$p(\tilde{x} \in C \mid \mathcal{D}) = \sum_h p(\tilde{x} \in C \mid h)\, p(h \mid \mathcal{D}) = \sum_h \underbrace{\mathbb{I}(\tilde{x} \in h)}_{=\, 1 \text{ if } \tilde{x} \text{ is consistent with } h} p(h \mid \mathcal{D}).$$

---

## Slide 19: Bayes model averaging — visualized

*[Figure: Murphy 2012, Fig. 3.4. Bottom panel — a dot matrix with hypotheses as rows ("powers of 4", "powers of 2", "ends in 6", "squares", "even", "mult of 8", "mult of 4", "all", "powers of 2 − {32}", "powers of 2 + {37}") and integers 1–100 as columns; a dot marks $\mathbb{I}(\tilde{x} \in h) = 1$. Right panel — line plot of the posterior $p(h \mid \mathcal{D} = \{16\})$, sharply peaked on "powers of 4" and "powers of 2", with smaller mass on broader hypotheses ("even", "all"). Top panel — the predictive distribution $p(\tilde{x} \in C \mid \mathcal{D})$, computed as the column-wise weighted sum of dots times the posterior bars on the right. Pedagogical point: the predictive at each integer is literally a posterior-weighted vote across all consistent hypotheses.]*

---

## Slide 20: Machine predictions on the number game

*[Figure: Murphy 2012, Fig. 3.5. Four rows of histograms over integers 1–100, one per dataset, showing the model's predictive distribution $p(\tilde{x} \in C \mid \mathcal{D})$ using the full hypothesis space:]*

- $\mathcal{D} = \{16\}$ — broad, gentle peaks at numerically/structurally related numbers.
- $\mathcal{D} = \{60\}$ — broad, peak shifted to neighbours of 60.
- $\mathcal{D} = \{16, 8, 2, 64\}$ — sharp peaks on *all* powers of 2 (rule-like).
- $\mathcal{D} = \{16, 23, 19, 20\}$ — concentrated mass around 16–28 (focused similarity).

---

## Slide 21: Comparison with human predictions

*[Figure: Murphy 2012, Fig. 3.1 — same human-prediction histograms shown back on slide 6, now placed for direct visual comparison with slide 20. The pedagogical punchline: the Bayesian machine predictions track the empirical human distributions strikingly well across all four regimes (diffuse, rule-like, focused).]*

---

## Slide 22: From the number game to the beta-binomial model

So far the **number game** inferred a distribution over a *discrete* variable drawn from a *finite* hypothesis space $h \in \mathcal{H}$, given a series of discrete observations. Computations were just sums, products, and divisions.

Often, the $K$ unknown parameters are **continuous**, so the hypothesis space is some subset of $\mathbb{R}^K$. This complicates the math (replace sums with integrals) but the basic ideas are the same.

**Running example:** infer the probability that a coin shows heads, given a sequence of observed coin tosses.

---

## Slide 23: Common discrete distributions — Binomial and Bernoulli

**Binomial.** Toss a coin $n$ times; let $X \in \{0, 1, \ldots, n\}$ be the number of heads. If the probability of heads is $\theta$, then $X \sim \operatorname{Bin}(n, \theta)$:
$$\operatorname{Bin}(X = k \mid n, \theta) = \binom{n}{k} \theta^k (1 - \theta)^{n - k}.$$

**Bernoulli** is the special case $n = 1$. For binary $X \in \{0, 1\}$ with success probability $\theta$, write $X \sim \operatorname{Ber}(\theta)$:
$$\operatorname{Ber}(x \mid \theta) = \theta^{\mathbb{I}(x = 1)} (1 - \theta)^{\mathbb{I}(x = 0)} = \begin{cases} \theta, & x = 1, \\ 1 - \theta, & x = 0. \end{cases}$$

---

## Slide 24: Beta-binomial — likelihood and sufficient statistics

Suppose $X_i \sim \operatorname{Ber}(\theta)$, $X_i = 1$ representing heads, $\theta \in [0, 1]$. Assuming i.i.d. data $\mathcal{D} = \{x_1, \ldots, x_N\}$, the **Bernoulli likelihood** is
$$p(\mathcal{D} \mid \theta) = \prod_{i=1}^{N} \operatorname{Ber}(x_i \mid \theta) = \theta^{N_1} (1 - \theta)^{N_0},$$
$$N_1 = \sum_{i=1}^{N} \mathbb{I}(x_i = 1) \quad (\text{heads}), \qquad N_0 = \sum_{i=1}^{N} \mathbb{I}(x_i = 0) \quad (\text{tails}).$$

$\{N_1, N_0\}$ are **sufficient statistics** of the data — all we need to infer $\theta$.

> **Formal definition.** $s(\mathcal{D})$ is a sufficient statistic for $\mathcal{D}$ if $p(\theta \mid \mathcal{D}) = p(\theta \mid s(\mathcal{D}))$.

Two datasets with the same sufficient statistics yield the same estimated $\theta$.

---

## Slide 25: Bernoulli vs. binomial likelihood — same inferences

If we observe only the *count* $N_1$ in a fixed number $N = N_1 + N_0$ of trials — i.e. $\mathcal{D} = (N_1, N)$ — we have a **binomial sampling model** $N_1 \sim \operatorname{Bin}(N_1 \mid N, \theta)$:
$$\operatorname{Bin}(N_1 \mid N, \theta) = \binom{N}{N_1} \theta^{N_1} (1 - \theta)^{N - N_1}.$$

The factor $\binom{N}{N_1}$ is independent of $\theta$, so the **likelihood for binomial sampling = Bernoulli likelihood** (up to a constant). Any inferences we make about $\theta$ are the same whether we observe counts $\mathcal{D} = (N_1, N)$ or the full sequence $\mathcal{D} = \{x_1, \ldots, x_N\}$.

---

## Slide 26: Beta-binomial — conjugate prior

We need a prior over $[0, 1]$. It would be convenient if the prior had the same form as the likelihood:
$$p(\theta) \propto \theta^{\gamma_1} (1 - \theta)^{\gamma_2}.$$
Then the posterior would be
$$p(\theta \mid \mathcal{D}) \propto \theta^{N_1 + \gamma_1} (1 - \theta)^{N_0 + \gamma_2}.$$
Prior and posterior have the same form — this defines a **conjugate prior**.

For the Bernoulli likelihood the conjugate prior is the **beta distribution**:
$$\operatorname{Beta}(\theta \mid a, b) \propto \theta^{a - 1} (1 - \theta)^{b - 1}.$$

The parameters of the prior are called **hyper-parameters** — set them to encode prior beliefs. If we know "nothing" about $\theta$, use the **uniform prior**, represented as a beta distribution with $a = b = 1$.

---

## Slide 27: Common continuous distributions — Beta

Supported on the unit interval $[0, 1]$. For $0 \leq x \leq 1$ and shape parameters $\alpha, \beta > 0$:
$$p(x \mid \alpha, \beta) = \frac{1}{\mathrm{B}(\alpha, \beta)} x^{\alpha - 1} (1 - x)^{\beta - 1}.$$
The **beta function** $\mathrm{B}$ is the normalization constant.

**Mean:** $\;\mu[\operatorname{Beta}(\alpha, \beta)] = \dfrac{\alpha}{\alpha + \beta}.$

*[Figure: five overlaid pdfs on $[0, 1]$ illustrating the shapes:*
- *$\alpha = \beta = 0.5$ — bathtub-shaped, mass at the endpoints;*
- *$\alpha = 5, \beta = 1$ — monotone increasing, mass at $x = 1$;*
- *$\alpha = 1, \beta = 3$ — monotone decreasing, mass near $0$;*
- *$\alpha = \beta = 2$ — symmetric unimodal at $0.5$;*
- *$\alpha = 2, \beta = 5$ — unimodal skewed left, mode near $0.2$.]*

---

## Slide 28: Beta-binomial — posterior

Multiplying the binomial likelihood by the beta prior:
$$p(\theta \mid \mathcal{D}) \propto \operatorname{Bin}(N_1 \mid N, \theta) \cdot \operatorname{Beta}(\theta \mid a, b) \propto \operatorname{Beta}(\theta \mid N_1 + a,\, N_0 + b).$$

The posterior is obtained by **adding the prior hyper-parameters to the empirical counts** — so the hyper-parameters are known as **pseudo-counts**.

The **strength of the prior**, also called the **equivalent sample size**, is
$$\alpha_0 = a + b,$$
playing a role analogous to the dataset size $N = N_1 + N_0$.

---

## Slide 29: Beta-binomial — posterior predictive distribution

So far we focused on inference of unknown parameters. Turn now to **prediction of future observable data**. Consider predicting the probability of heads on a single future trial under a $\operatorname{Beta}(N_1 + a,\, N_0 + b)$ posterior — the **posterior predictive distribution**:
$$\begin{aligned}
p(\tilde{x} = 1 \mid \mathcal{D}) &= \int_0^1 p(\tilde{x} = 1 \mid \theta)\, p(\theta \mid \mathcal{D})\, d\theta \\
&= \int_0^1 \theta\, \underbrace{\operatorname{Beta}(\theta \mid N_1 + a,\, N_0 + b)}_{p(\theta \mid \mathcal{D})}\, d\theta \\
&= \mathbb{E}_{p(\theta \mid \mathcal{D})}[\theta] = \mu[\operatorname{Beta}(N_1 + a,\, N_0 + b)] \\
&= \frac{N_1 + a}{N_1 + N_0 + a + b}.
\end{aligned}$$

---

## Slide 30: Overfitting and the black swan paradox

Suppose we plug in the MLE — $p(\tilde{x} \mid \mathcal{D}) \approx \operatorname{Ber}(\tilde{x} \mid \hat{\theta}^{\text{MLE}})$. This can perform poorly with small samples: e.g. having seen $N = 3$ tails gives $\hat{\theta}^{\text{MLE}} = 0/3 = 0$ — **heads now seem to be impossible**.

This is the **zero count problem** (sparse data problem). It remains highly relevant in the era of "big data" — think of partitioning patient data by personalized criteria.

Analogous to the **black swan paradox** in philosophy: a black swan was once a metaphor for something that could not exist.

**Bayesian solution.** Use a uniform prior $a = b = 1$. Plugging into the predictive gives **Laplace's rule of succession**:
$$p(\tilde{x} = 1 \mid \mathcal{D}) = \frac{N_1 + 1}{N_1 + N_0 + 2}.$$
This justifies the common practice of adding $1$ to empirical counts.

---

## Slide 31: Common discrete distributions — Multinomial

Tossing a $K$-sided die — use the **multinomial distribution**.

Let $\mathbf{X} = (X_1, X_2, \ldots, X_K)$ be a random vector and $x_j$ the number of times side $j$ appears in $n$ trials:
$$\operatorname{Mu}(\mathbf{X} = \mathbf{x} \mid n, \boldsymbol{\theta}) = \binom{n}{x_1 \cdots x_K} \prod_{j=1}^{K} \theta_j^{x_j},$$
where $\theta_j$ is the probability that side $j$ shows up, and the **multinomial coefficient**
$$\binom{n}{x_1 \cdots x_K} = \frac{n!}{x_1!\, x_2! \cdots x_K!}$$
counts the number of ways to divide a set of size $n = \sum_{k=1}^{K} x_k$ into subsets of sizes $x_1, \ldots, x_K$.

**Special case $n = 1$:** the **multinoulli distribution** (categorical).

---

## Slide 32: The Dirichlet-multinomial model

So far we considered inferring the probability that a coin comes up heads. **Generalization:** the probability that a $K$-sided die comes up as face $k$.

**Multinomial sampling model.** Observe counts $\mathcal{D} = (N_1, \ldots, N_K)$, where $N_k$ is the number of times event $k$ occurred and $\sum_k N_k = N$:
$$p(\mathcal{D} \mid N, \boldsymbol{\theta}) \;\propto\; \prod_{k=1}^{K} \theta_k^{N_k}.$$

The counts are again the **sufficient statistics**. The normalization constant (multinomial coefficient) is irrelevant for estimating $\boldsymbol{\theta}$.

**Prior.** $\boldsymbol{\theta}$ lives on the **probability simplex**, i.e. $\sum_{k=1}^{K} \theta_k = 1$ and $\theta_k \geq 0$. The conjugate prior is the **Dirichlet distribution**:
$$p(\boldsymbol{\theta} \mid \boldsymbol{\alpha}) = \operatorname{Dir}(\boldsymbol{\theta} \mid \boldsymbol{\alpha}) = \frac{1}{\mathrm{B}(\boldsymbol{\alpha})} \prod_{k=1}^{K} \theta_k^{\alpha_k - 1}.$$

---

## Slide 33: Common continuous distributions — Dirichlet

The Dirichlet distribution of order $K \geq 2$ with parameters $\alpha_1, \ldots, \alpha_K > 0$ is the multivariate generalization of the beta distribution.

For the $K$-dimensional random vector $\mathbf{X}$, the distribution is supported on $\mathbb{R}^{K-1}$:
$$\operatorname{Dir}\big(\mathbf{X} = (x_1, \ldots, x_K) \mid \alpha_1, \ldots, \alpha_K\big) = \frac{1}{\mathrm{B}(\boldsymbol{\alpha})} \prod_{i=1}^{K} x_i^{\alpha_i - 1},$$
where $\{x_1, \ldots, x_K\}$ live on the **standard $(K - 1)$-simplex** (probability simplex):
$$\sum_{i=1}^{K} x_i = 1 \quad \text{and} \quad x_i \geq 0.$$

The vertices of this simplex are the $K$ standard unit vectors in $\mathbb{R}^K$. The normalizing constant $\mathrm{B}(\boldsymbol{\alpha})$ is the **multivariate beta function**.

**Mean:** $\;\mathbb{E}[X_i] = \dfrac{\alpha_i}{\sum_k \alpha_k}.$

---

## Slide 34: Dirichlet density — visual intuition ($K=3$)

*[Figure: six surface plots of $\operatorname{Dir}(x_1, x_2, x_3 \mid \boldsymbol{\alpha})$ over the 2-simplex (a triangle), for varying $\boldsymbol{\alpha}$. Top row: symmetric $\boldsymbol{\alpha} = (\alpha, \alpha, \alpha)$ with $\alpha$ increasing — density flattens (broad), then peaks centrally, then becomes sharp around the centroid as $\alpha$ grows. Bottom row: asymmetric $\boldsymbol{\alpha}$ — peaks shift toward the corner with the largest $\alpha_i$. Source: Wikimedia Commons (curid=49908662).]*

---

## Slide 35: Dirichlet-multinomial — posterior

$$\begin{aligned}
p(\boldsymbol{\theta} \mid \mathcal{D}) &\propto p(\mathcal{D} \mid \boldsymbol{\theta})\, p(\boldsymbol{\theta} \mid \boldsymbol{\alpha}) \\
&\propto \prod_{k=1}^{K} \theta_k^{N_k} \cdot \prod_{k=1}^{K} \theta_k^{\alpha_k - 1} \\
&\propto \prod_{k=1}^{K} \theta_k^{N_k + \alpha_k - 1} \\
&= \operatorname{Dir}(\boldsymbol{\theta} \mid \alpha_1 + N_1, \ldots, \alpha_K + N_K).
\end{aligned}$$

> Note: we again **add pseudo-counts $\alpha_k$ to empirical counts $N_k$** — a hallmark of conjugate Bayesian updating.

---

## Slide 36: Dirichlet-multinomial — posterior predictive

Compute the posterior predictive by writing $\boldsymbol{\theta} = (\boldsymbol{\theta}_{-j}, \theta_j)^\top$:

$$\begin{aligned}
p(\tilde{X} = j \mid \mathcal{D}) &= \int p(\tilde{X} = j \mid \boldsymbol{\theta})\, p(\boldsymbol{\theta} \mid \mathcal{D})\, d\boldsymbol{\theta} \\
&= \int \underbrace{p(\tilde{X} = j \mid \theta_j)}_{\theta_j} \underbrace{\Big[\int p(\boldsymbol{\theta}_{-j}, \theta_j \mid \mathcal{D})\, d\boldsymbol{\theta}_{-j}\Big]}_{p(\theta_j \mid \mathcal{D})}\, d\theta_j \\
&= \int \theta_j\, p(\theta_j \mid \mathcal{D})\, d\theta_j \\
&= \mathbb{E}_{p(\theta_j \mid \mathcal{D})}[\theta_j] = \mu_j\big[\operatorname{Dir}(\alpha_1 + N_1, \ldots, \alpha_K + N_K)\big] \\
&= \frac{N_j + \alpha_j}{\sum_k (N_k + \alpha_k)}.
\end{aligned}$$

> **Bayesian smoothing avoids the zero-count problem** — even more important in the multinomial case, since we partition the data into many categories.

**Application:** simple language models that predict the probability of the next word.

---

## Slides 37–39: Language models — motivation

*[Figures: three browser screenshots showing search-engine autocomplete suggestions for the prefix "what is the" — Google, DuckDuckGo, and Kiddle. Each lists ranked completions ("meaning of life", "speed of light", "American dream", etc.). Pedagogical point: every modern search/autocomplete UI is, at heart, a language model giving $P(\text{next words} \mid \text{prefix})$.]*

---

## Slide 40: Language models — definition and n-grams

**Language modelling** is the task of predicting what word comes next:

> *"the students opened their ......"*

Formally: given a sequence $x^{(1)}, \ldots, x^{(t)}$ and a vocabulary $\mathcal{V}$, compute
$$P\big(x^{(t+1)} \mid x^{(t)}, \ldots, x^{(1)}\big).$$

A simple approach: **n-gram models**. An **n-gram** is a sequence of $n$ consecutive words.

- **Mono-grams (unigrams):** "the", "students", "opened", "their"
- **Bi-grams:** "the students", "students opened", "opened their"
- **Tri-grams:** "the students opened", "students opened their"
- **4-grams:** "the students opened their"

---

## Slide 41: n-gram models — Markov assumption and the unigram case

**Idea:** observe the frequency of $(n-1)$-grams and estimate the probability of the next word.

> **Simplifying Markov assumption:** the next word depends only on the preceding $n - 1$ words.

**Mono-gram model:** choose words independently.

*Example.* "books" occurs 150 times out of 1000 words ⇒ $\hat{P}(\text{books}) = 0.15$. "laptops" occurs 100 times ⇒ $\hat{P}(\text{laptops}) = 0.1$.

If needed, add **pseudo-counts** to overcome the **sparsity problem** — i.e. **Bayesian inference for a multinomial-Dirichlet model**.

*[Figure: bar chart of the unigram distribution $\hat{P}(\text{word})$ across the vocabulary, with peaks labelled at "books", "laptops", and "exams"; the x-axis spans the alphabetical vocabulary from "a" to "zoo".]*

---

## Slide 42: Mono-gram model — generative view

*[Figure: a "next word" die with concept-specific faces — "books" $p_b = 0.15$, "laptops" $p_l = 0.10$, "exams" $p_e = 0.05$, etc.]*

> *the students opened their ......*

**Analogous to the number game.** Discrete observations $\mathcal{D} = $ a collection of words give the likelihood $P(\mathcal{D} \mid \text{hypothesis})$.

**New: continuous hypotheses.**
$$\mathbf{h} = \{\theta_1 = P_1, \theta_2 = P_2, \ldots, \theta_V = P_V\} \quad \text{for all } V \text{ words in vocabulary.}$$

Conceptually the same model as the number game, but with a more involved mathematical formalism (Multinomial-Dirichlet).

- **Bayesian updating:** a-priori → a-posteriori word probabilities given $\mathcal{D}$.
- **Generating new text:** draw from the posterior predictive distribution.

---

## Slide 43: n-gram models — context-conditioned counts

**Simplifying assumption:** the next word depends only on the preceding $n - 1$ words.

*Example.* The 3-gram "students opened their" occurs $1000$ times. Its 4-gram extensions:

- "students opened their **books**" — 400 times ⇒ $\hat{P}(\text{books} \mid \text{students opened their}) = 0.4$
- "students opened their **laptops**" — 300 times ⇒ $\hat{P}(\text{laptops} \mid \text{students opened their}) = 0.3$

*[Figure: bar chart of the conditional distribution $\hat{P}(\cdot \mid \text{students opened their})$ — peaks at "books" and "laptops", smaller at "exams", spread across the vocabulary "a"–"zoo".]*

---

## Slide 44: 3-gram model — two-dice picture and problems

*[Figure: two dice. Left ("context" dice) — faces are 2-word contexts, with the face "opened their" highlighted. Right ("next word" dice, context-specific to "opened their") — faces "laptops" 0.4, "books" 0.4, "exams" 0.2.]*

> Essentially, this is **still a variant of the number game!**

**Sparsity problem:** what if the context "opened their" never occurred in the corpus? Heuristic solution — condition on just "their" instead, called **"backoff"**.

**Storage problem:** must store counts for all $n$-grams, exploding with $n$.

---

## Slide 45: n-gram models — Bayesian interpretation

Vocabulary $\mathcal{V}$ of size $V$. Data: a document corpus $\mathcal{D}$. Prior $p(\boldsymbol{\theta} \mid \boldsymbol{\alpha})$: symmetric Dirichlet with $\alpha_i = \alpha\;\forall i$.

**Task.** Estimate the probability of the next word $X^{(t+1)}$ in a given **context** = preceding $n - 1$ words $\{x^{(t)}, \ldots, x^{(t-n+2)}\}$.

**Posterior** (likelihood $\times$ prior):
$$\begin{aligned}
p(\boldsymbol{\theta} \mid \{\text{context}\}, \mathcal{D}) &\propto P(\{\text{next words in } \mathcal{D}\} \mid \{\text{context}\}, \boldsymbol{\theta})\, p(\boldsymbol{\theta} \mid \boldsymbol{\alpha}) \\
&= \operatorname{Dir}\!\big(\boldsymbol{\theta} \mid N_1^{(\text{in context})} + \alpha, \ldots, N_V^{(\text{in context})} + \alpha\big).
\end{aligned}$$

**Posterior predictive:**
$$\begin{aligned}
P(X^{(t+1)} = j \mid \{\text{context}\}, \mathcal{D}) &= \int P(X^{(t+1)} = j \mid \boldsymbol{\theta})\, p(\boldsymbol{\theta} \mid \{\text{context}\}, \mathcal{D})\, d\boldsymbol{\theta} \\
&= \frac{N_j^{(\text{in context})} + \alpha}{\sum_{k=1}^{V}\!\left(N_k^{(\text{in context})} + \alpha\right)} \\
&= \frac{\operatorname{count}\{X^{(t+1)} = j,\, \text{context}\} + \alpha}{\operatorname{count}\{\text{context}\} + V \alpha}.
\end{aligned}$$

> A more **principled way of overcoming the sparsity problem** than backoff.

---

## Slide 46: Building a 3-gram model in code

A simple tri-gram language model can be built over the 1.7-million-word Reuters corpus in a few seconds. Reference: <https://alvinntnu.github.io/python-notes/nlp/language-model.html>

```python
# Count frequency of co-occurrence
for sentence in reuters.sents():
    for w1, w2, w3 in trigrams(sentence, pad_right=True, pad_left=True):
        model[(w1, w2)][w3] += 1

# Transform the counts to probabilities
for w1_w2 in model:
    total_count = float(sum(model[w1_w2].values()))
    for w3 in model[w1_w2]:
        model[w1_w2][w3] /= total_count
```

---

## Slide 47: Generative 3-gram model — sampling

**Idea.** Given two start words, choose the next word randomly from all words with 3-gram probability $> \epsilon$.

Start words: **"the news"** ......

| word         | prob   |
|--------------|--------|
| 'conference' | 0.250  |
| 'of'         | 0.125  |
| '.'          | 0.125  |
| 'with'       | 0.084  |
| 'agency'     | 0.083  |
| 'that'       | 0.083  |
| 'brought'    | 0.042  |
| 'about'      | 0.041  |
| 'broke'      | 0.041  |

> **Severe sparsity problem: not much granularity!**

3rd word (random choice): **"the news brought"**.

---

## Slide 48: Generative 3-gram model — continuing the sample

Next probability tables:

| context       | top continuation | prob |
|---------------|------------------|------|
| news brought  | 'by'             | 0.99 |

| context       | continuation | prob |
|---------------|--------------|------|
| brought by    | 'the'        | 0.27 |
|               | 'several'    | 0.09 |
|               | 'British'    | 0.09 |
|               | 'Pepsi'      | 0.09 |
|               | 'tax'        | 0.09 |
|               | 'groups'     | 0.09 |

**Generated sentence:**

> *"The news brought by Pepsi, which produced the reported negative inflation rates last year's Bureau of Statistics said."*

- **Surprisingly grammatical… but incoherent.**
- More context information is necessary, but increasing $n$ worsens the sparsity problem and increases model size.
- **We will discuss better models in the Neural Networks chapter!**
