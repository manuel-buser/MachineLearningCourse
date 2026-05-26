# 17165: Machine Learning — FS 2026

| Professor | Teaching Assistants | Institute |
|---|---|---|
| Prof. Dr. Volker Roth<br>volker.roth@unibas.ch | giovanni.abati@unibas.ch<br>manuel.jahn@unibas.ch<br>kumar.shashwat@stud.unibas.ch | Department of Mathematics<br>and Computer Science<br>Spiegelgasse 1, 4051 Basel |

# Exercise Sheet 1

**Due date: Tuesday, March 3rd 2026, 14:00**

## About the Exercise Sheets

- We prepare this exercise sheets with the hope that you find them useful for deepening your understanding of the lecture and maybe learn something beyond.
- Submission is *not mandatory*. The exercises are meant for your own learning benefit. They will not have any influence on the grade of the course.
- We will not be able to provide individual feedback to your submissions. However, if you submit, it can give us a general idea of how you are dealing with the exercises and what is easy or difficult for you. Like this, we can adjust the exercise classes to your needs.
- You can submit on ADAM.
- Please submit your own solution only; in particular, do not submit purely AI-generated answers.
- We encourage you to work in teams because it makes the learning experience more pleasant. If you work in teams, please submit only one solution per team.
- As usual, write down your solutions in a way that your reasoning and solution path is understandable. For coding exercises, make sure that your code is executable and that your implementation works. If you encounter problems and cannot solve them, add additional notes and comments to your solution about where you think the error is or what you have tried and tested so far.

## 1.1 The Posterior of a Gaussian Likelihood and Prior

Let's assume that we would like to model the distribution of human height in centimeters.

**a)** Briefly define the following concepts and what they mean with regard to our problem:

- Prior
- Likelihood
- Posterior
- Posterior predictive (*optional, if the lecture advanced sufficiently*)

**b)** It's time to model and compute!

1. As our likelihood model, we assume a Gaussian distribution with learnable mean $\mu$ and a fixed standard deviation $\sigma_{\text{fixed}} = 10$ (our assumed population standard deviation of human height). Briefly, explain in natural language what this choice means. Do you think this choice of model is justified? If you were to choose a different model, which one would it be?

2. As our prior $p(\mu)$, we assume a Gaussian distribution with mean $\mu_{\text{prior}} = 170$ and a standard deviation $\sigma_{\text{prior}} = 8$. Briefly, explain in natural language what this choice means.

3. Data has arrived! It turns out that we have measured one human being: their height is $x_1 = 160$ cm. Calculate the posterior distribution given this new information, using the definitions and hints. We recommend you derive the general formula for $x_1$ and plug in the value at the end.

4. What's the (simpler) Frequentist's approach to finding $\mu$?

5. We measured our second test person and would like to calculate the new posterior. Without doing the calculation, in a few words, explain how could we do so reusing our result derived in the previous step. (This is called an *online* update of the posterior.)

### Definitions and Hints

- The **probability density function** of a Gaussian distribution is given by

$$\mathcal{N}\!\left(x \mid \mu, \sigma^2\right) := \frac{1}{\sqrt{2\pi\sigma^2}} \, e^{-\frac{1}{2\sigma^2}(x-\mu)^2},$$

  where $\mu$ is the mean and $\sigma^2$ is the variance. For the prior, however, you'll want to work with $\mathcal{N}\!\left(\mu \mid \mu_{\text{prior}}, \sigma^2_{\text{prior}}\right)$.

- The **likelihood function** is defined as

$$f\!\left(x_1, x_2, \dots, x_n \mid \mu, \sigma^2\right) := \left(\frac{1}{\sqrt{2\pi\sigma^2}}\right)^n \exp\!\left(-\frac{1}{2\sigma^2} \sum_{i=1}^{n} (x_i - \mu)^2\right),$$

  given observations $\boldsymbol{x}$ and fixed model parameters $\mu$ and $\sigma^2$.

## 1.2 Random sampling

During this course, in various occasions you will sample random variables from different distributions, e.g. the Gaussian distribution. More in general, in generative machine learning the goal is to produce new samples $\mathbf{x} \sim p_{\text{data}}$, where $p_{\text{data}}$ can be very complicated and high-dimensional (think e.g. of images). On this first exercise sheet, we would like to show you how one can sample from any distribution, given one has access to uniformly distributed numbers, and how to implement this in Python.

Let $X : \Omega \to \mathbb{R}$ be a random variable with the cumulative distribution function ("cdf") $F_X(x)$, defined as

$$F_X(x) := \Pr(X \le x). \tag{1}$$

Then we can use the cdf to define a new random variable $Y := F_X(X)$. In what follows, suppose that the inverse $F_X^{-1}$ always exists.

1. Find the cumulative distribution function of $Y$, i.e. $F_Y(y)$. *[Hint: start from the definition of a cdf and use $F_X^{-1}$]*

2. Suppose you can generate samples from a uniform distribution $U \sim \mathrm{Unif}(0, 1)$. How is $F_X^{-1}(U)$ distributed? (This is a simple way of generating numbers distributed according to a given distribution, provided you know the inverse cdf, known as *inverse transform method*.)

3. Consider the exponential distribution, with cdf

$$F(x; \lambda) = \begin{cases} 1 - e^{-\lambda x} & x \ge 0, \\ 0 & x < 0, \end{cases} \qquad \lambda > 0.$$

   (a) Calculate the corresponding probability distribution function ("pdf") and check if it is a valid pdf.

   (b) Calculate the inverse cdf, and complete the provided Python template to implement the inverse transform method for generating sampled distributed according to the exponential distribution.

---

*Code template for §1.2: [`01_sampling_template.py`](01_sampling_template.py). A worked solution is also provided as `Exercise1_solution.pdf`.*
