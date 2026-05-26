# Solutions to Exercise Sheet 1

> Official worked solution for [Exercise Sheet 1](Exercise1.md). See also the code template [`01_sampling_template.py`](01_sampling_template.py).

## 1 Exercise 1.1

### 1.1 a) Definitions

- A **likelihood** function or likelihood model measures how well observed data matches an assumed underlying model.

$$p(x \mid \mu)$$

  In our problem, it can tell us given an observed human height how probable that is under our model. It is the main thing we can influence when modeling a real-world problem.

- The **prior** is a probability distribution with which we can specify our assumption about reasonable parameters of our model, *before having seen any data*.

$$p(\mu)$$

  In our problem, it encodes an assumption about how tall the average human is (and how confident we are about that).

- The **posterior** is a probability distribution that takes into account the prior assumption, the likelihood, the evidence and the data to specify how likely are our models given the observations.

$$p(\mu \mid x)$$

  In our problem, it would tell us which how probable are the model parameters, e.g. the average human height.

- The **posterior predictive** is a probability distribution that imitates the unknown process, incorporating the knowledge we gained from the posterior distribution. We can drawing a new sample $x'$ from the posterior predictive $p(x' \mid \mathcal{D})$. $\mathcal{D}$ is the dataset, after one observed human $\mathcal{D} = \{x_1\}$. In our problem setting, we could generate realistic values of human height.

### 1.2 b) Model and compute

**1)** Assuming a Gaussian distribution has several implications, for example:

- that the human heights around the mean $\mu$ are more likely than the ones far away from $\mu$
- that human heights are distributed symmetrically around $\mu$
- that 99.7 % of people fall within $\mu \pm 30$ cm ($= 3 \cdot \sigma_{\text{fixed}}$)
- Criticism: The Gaussian distribution might be too simple, e.g. maybe the real distribution is not symmetric. Also, the Gaussian distribution has never-vanishing tails, e.g. a 100m-sized human still has probability larger than zero. However, it seems a reasonable model overall. An alternative could be to choose a different standard deviation (smaller or larger) or to choose a different distribution altogether, e.g. a Laplace distribution that is more peaked or a uniform distribution that assigns the same likelihood to all heights (though probably not a good assumption).

**2)** Here, we make a statement about the probability of means $\mu$. We say that a model parameter $\mu = 170$ is the most probable, but the mean could also be 169 or 171. Even a *mean height* (not just height) of humans $\mu = 170 + 3 \times 8 = 194$ is not very unlikely. (A mean of 1000 however is unlikely.)

**3)** Let's start with the multiplication of the prior and the likelihood

$$
\begin{aligned}
&p(\mu) \cdot p(x_1 \mid \mu) \\
&= \mathcal{N}(\mu \mid \mu_{\text{prior}}, \sigma^2_{\text{prior}}) \cdot f(x_1 \mid \mu, \sigma^2_{\text{fixed}}) \\
&= \frac{1}{\sqrt{2\pi\sigma^2_{\text{prior}}}} \frac{1}{\sqrt{2\pi\sigma^2_{\text{fixed}}}} \exp\!\left[ -\frac{1}{2\sigma^2_{\text{prior}}}(\mu - \mu_{\text{prior}})^2 - \frac{1}{2\sigma^2_{\text{fixed}}}(x_1 - \mu)^2 \right]
\end{aligned}
$$

Let's focus on the contents of the exponential function for now and expand them:

$$-\frac{1}{2\sigma^2_{\text{prior}}}(\mu - \mu_{\text{prior}})^2 = -\frac{1}{2\sigma^2_{\text{prior}}}(\mu^2 - 2\mu\mu_{\text{prior}} + \mu^2_{\text{prior}}),$$

$$-\frac{1}{2\sigma^2_{\text{fixed}}}(x_1 - \mu)^2 = -\frac{1}{2\sigma^2_{\text{fixed}}}(\mu^2 - 2\mu x_1 + x_1^2).$$

We will add them, and not care about all terms that do not involve $\mu$, they become part of `const` (later we will explain why this is possible).

$$-\frac{1}{2}\left[ \left(\frac{1}{\sigma_p^2} + \frac{1}{\sigma_f^2}\right)\mu^2 - 2\left(\frac{\mu_p}{\sigma_p^2} + \frac{x_1}{\sigma_f^2}\right)\mu + \text{const} \right]$$

This seems to follow the form of

$$(a - b)^2 = a^2 + 2ab + b^2.$$

Let's put this in a form that is more convenient for us:

$$-\frac{1}{2\sigma^2_{\text{post}}}\left[\mu - \mu_{\text{post}}\right]^2 = \frac{1}{2}\left[ \frac{1}{\sigma^2_{\text{post}}}\mu^2 - \frac{1}{\sigma^2_{\text{post}}}2\mu_{\text{post}}\mu + \text{const} \right],$$

where `const` is independent of $\mu$. Comparing the terms, we can identify

$$\sigma^2_{\text{post}} = \left(\frac{1}{\sigma^2_{\text{prior}}} + \frac{1}{\sigma^2_{\text{fixed}}}\right)^{-1}$$

and

$$\frac{\mu_{\text{post}}}{\sigma^2_{\text{post}}} = \frac{\mu_{\text{prior}}}{\sigma^2_{\text{prior}}} + \frac{x_1}{\sigma^2_{\text{fixed}}},$$

which leads to

$$\mu_{\text{post}} = \sigma^2_{\text{post}}\left( \frac{\mu_{\text{prior}}}{\sigma^2_{\text{prior}}} + \frac{x_1}{\sigma^2_{\text{fixed}}} \right).$$

We see that the general form of the prior times the likelihood is that of a Gaussian

$$\mathcal{N}(\mu \mid \mu_p, \sigma_p^2) \cdot f(x_1 \mid \mu, \sigma_f^2) \propto \mathcal{N}(\mu \mid \mu_{\text{post}}, \sigma^2_{\text{post}}) \propto \exp\!\left[ -\frac{1}{2\sigma^2_{\text{post}}}(\mu - \mu_{\text{post}})^2 \right].$$

Now, how about those constants that we put aside earlier?

[…]

*The exercise class stopped here. The next exercise class will pick up at this point cover the missing part of the solution.*

## 2 Random sampling

**1.** Let $X : \Omega \to \mathbb{R}$ be a random variable, with CDF $F_X(x)$ defined as

$$F_X(x) \equiv \Pr(X \le x). \tag{1}$$

A function of a random variable is itself a random variable[^1], so we can consider the distribution of $Y \equiv F_X(X)$. From the definition of a CDF, we have

$$
\begin{aligned}
F_Y(y) \equiv \Pr(Y \le y) &= \\
&= \Pr(F_X(X) \le y) = \\
&= \Pr(F_X^{-1}(F_X(X)) \le F_X^{-1}(y)) = \\
&= \Pr(X \le F_X^{-1}(y)) = \\
&= F_X(F_X^{-1}(y)) = \\
&= y
\end{aligned}
\tag{2}
$$

which is the cumulative distribution function of a uniform distribution. So, regardless of the initial distribution of $X$, the random variable obtained by mapping it through its CDF will always be uniformly distributed! This result is known as *probability integral transform* or *universality of the uniform*.

**2.** Now, if you have access to a random uniform generator, you can generate samples $U \sim \mathrm{Unif}(0, 1)$. For any random variable $X$, you can define $Z \equiv F_X^{-1}(U)$ and it holds

$$
\begin{aligned}
F_Z(z) = \Pr(Z \le z) &= \\
&= \Pr(F_X^{-1}(U) \le z) = \\
&= \Pr(U \le F_X(z)) = \\
&= F_U(F_X(z)) = \\
&= F_X(z),
\end{aligned}
\tag{3}
$$

where we used the fact that the uniform CDF has the property $F_U(x) = x$. So $F_X^{-1}(U)$ has the same distribution as $X$, which means that if you can generate uniform samples and know the inverse cdf of a random variable $X$, than you can generate samples with the same distribution as $X$. This is known as the *inverse transform method*.

**3.** The exponential CDF is defined as

$$F(x; \lambda) \equiv \begin{cases} 1 - e^{-\lambda x}, & x \ge 0, \\ 0, & x < 0, \end{cases} \qquad \lambda > 0. \tag{4}$$

The probability density function (PDF) can be found as the derivative of the CDF, so we obtain

$$p(x; \lambda) = \begin{cases} \lambda e^{-\lambda x}, & x \ge 0, \\ 0, & x < 0, \end{cases} \qquad \lambda > 0. \tag{5}$$

To be a valid PDF, it must be non-negative and normalized to 1: the first property is trivial, since $\lambda > 0$ and the exponential is always positive. For the normalization, we can calculate

$$\int_0^\infty \lambda e^{-\lambda x} \, \mathrm{d}x = \lambda \int_0^\infty e^{-\lambda x} \, \mathrm{d}x = \lambda \left[ -\frac{1}{\lambda} e^{-\lambda x} \right]_0^\infty = \lambda \left( 0 + \frac{1}{\lambda} \right) = 1, \tag{6}$$

as it should be.

**4.** The inverse of the CDF can be calculated by inverting the relationship in (4): for $p \in [0, 1]$, we have

$$1 - e^{-\lambda x} = p \implies e^{-\lambda x} = 1 - p \implies -\lambda x = \log(1 - p) \implies x = \frac{1}{\lambda} \log(1 - p), \tag{7}$$

from which we can find, for a given probability $p$, the value of $x$ such that the CDF outputs $p$ (this is also called *quantile function*).

[^1]: If you consider a function $f : \mathbb{R} \to \mathbb{R}$, then the composition $(X \circ f) : \Omega \to \mathbb{R}$ is also a function from the event space $\Omega$ to the real numbers $\mathbb{R}$, and thus it still fulfills the definition of a random variable.
