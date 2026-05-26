# NumPy is the numerical computing library that gives us fast array operations,
# vectorised math (exp, log, ...), and a high-quality random number generator.
import numpy as np
# Matplotlib's pyplot is the plotting module — we use it to draw the CDF curve
# and the scatter of our sampled points so we can visually verify the sampler.
import matplotlib.pyplot as plt


def exp_cdf(x, l):
    """
    Value of the exponential cumulative distribution function for the provided values of x and lambda.

    The exponential distribution with rate parameter lambda (l) has:
        - probability density function (PDF):  f(x) = l * exp(-l*x)   for x >= 0
        - cumulative distribution function (CDF): F(x) = 1 - exp(-l*x)
    The CDF F(x) tells us the probability that a random draw from the
    distribution is less than or equal to x, i.e. P(X <= x).

    Parameters
    ----------
    x : float or np.ndarray
        Point(s) at which to evaluate the CDF. Should be >= 0 for the
        exponential distribution (the distribution has no mass on negatives).
    l : float
        The rate parameter lambda > 0. A larger lambda means the distribution
        is more concentrated near zero (events happen faster on average).

    Returns
    -------
    float or np.ndarray
        The value(s) F(x) in the interval [0, 1).
    """
    # np.exp computes the element-wise exponential e^(...). Because NumPy
    # broadcasts, this single expression works whether x is a scalar or an
    # array — the same formula 1 - exp(-l*x) is applied to every element.
    return 1 - np.exp(-l * x)


def exp_quantile(p, l):
    """
    Value of the exponential quantile function for the provided values of x and lambda.

    The quantile function is the inverse of the CDF: given a probability p in
    [0, 1), it returns the x such that F(x) = p. For the exponential it is
    derived algebraically:
            p = 1 - exp(-l*x)
        =>  exp(-l*x) = 1 - p
        =>  -l*x     = ln(1 - p)
        =>  x        = -ln(1 - p) / l
    This is the key formula that powers inverse-CDF sampling below.

    Parameters
    ----------
    p : float or np.ndarray
        Probability/probabilities in [0, 1). Values at or above 1 would map to
        +infinity (or NaN) because ln(0) is -infinity.
    l : float
        The rate parameter lambda > 0.

    Returns
    -------
    float or np.ndarray
        The corresponding quantile(s) x in [0, +inf).
    """
    # np.log is the natural logarithm (base e). We compute -ln(1-p)/l
    # element-wise; the negative sign flips the sign of the (negative) log so
    # the result is non-negative, matching the support of the exponential.
    return -np.log(1 - p) / l


def inverse_cdf_sampling(n, l, rng=None):
    """
    Implements the inverse CDF sampling by drawing n uniform numbers and then applying the inverse CDF.

    Inverse-CDF (a.k.a. inverse-transform) sampling is a general recipe to
    generate samples from any 1D distribution whose CDF F we can invert:

        1. Draw u ~ Uniform(0, 1).
        2. Set x = F^{-1}(u).
        Then x is distributed according to F.

    Intuition: the CDF maps the distribution's support to [0, 1] in a way that
    "stretches" regions of high probability mass. Inverting it therefore takes
    a uniformly chosen probability slice and translates it back into the right
    x value — so points naturally cluster where the PDF is largest.

    Parameters
    ----------
    n : int
        Number of samples to draw.
    l : float
        Rate parameter lambda > 0 of the exponential distribution.
    rng : np.random.Generator, optional
        A NumPy random Generator. Passing one in lets the caller fix the seed
        for reproducible experiments. If None, we create a fresh, OS-seeded
        Generator so each call produces different samples.

    Returns
    -------
    x : np.ndarray of shape (n,)
        The samples drawn from Exponential(lambda).
    u : np.ndarray of shape (n,)
        The underlying uniform draws — returned alongside x so the caller can
        visualise the (x, u) pairs lying exactly on the CDF curve.
    """
    # If no Generator was provided we create one with default_rng(); without a
    # seed it is initialised from fresh OS entropy, so different runs produce
    # different samples. Using a Generator (rather than the legacy np.random.*
    # functions) is the modern, recommended API since NumPy 1.17.
    if rng is None:
        rng = np.random.default_rng()

    # Step 1 of the inverse-CDF recipe: draw n independent samples from the
    # uniform distribution on [0, 1). These are our "random probability
    # slices" — each one will be mapped through the inverse CDF.
    u = rng.uniform(0, 1, size=n)
    # Step 2: apply the inverse CDF (the quantile function) to every uniform.
    # Because exp_quantile is fully vectorised, this is a single fast
    # element-wise operation rather than a Python loop. The output x now
    # follows Exponential(lambda).
    x = exp_quantile(u, l)
    # Return both x and u. We return u as well so the plot below can show
    # each sample as a dot at height u on the CDF curve, visually confirming
    # that x = F^{-1}(u) i.e. F(x) = u (the points should land on the curve).
    return x, u


def plot_inverse_cdf(n, l):
    # Generate n samples from Exponential(l) via inverse-CDF sampling, and
    # also capture the underlying uniforms u so we can plot the (x, u) pairs.
    x, u = inverse_cdf_sampling(n, l)
    # Build a dense grid of x-values spanning [0, max(x)] for plotting the
    # theoretical CDF as a smooth curve. 1000 points is plenty for a smooth
    # look without being expensive. We stop at max(x) so the curve covers
    # exactly the range where our samples live.
    x_theory = np.linspace(0, max(x), 1000)
    # Evaluate the true CDF at every grid point. This is the red reference
    # curve our sampled points should lie on.
    y = exp_cdf(x_theory, l)

    # Create a new figure with a wide aspect ratio (10 in by 6 in) so the
    # curve and the scattered samples are easy to read.
    plt.figure(figsize=(10, 6))
    # Plot the theoretical CDF as a solid red line. zorder=1 puts it below the
    # scatter so the sample dots sit visually on top of the curve.
    plt.plot(x_theory, y, "r-", label="True CDF", zorder=1)
    # Scatter each sampled x at height u. By construction u = F(x), so every
    # dot must lie exactly on the red curve — this is the visual sanity check
    # that the inverse-CDF sampler is implemented correctly. s=12 sets a small
    # marker size, alpha=0.5 makes them semi-transparent so overlapping dots
    # are visible, and zorder=2 puts them above the curve.
    plt.scatter(x, u, s=12, alpha=0.5, label="Inverse CDF samples", zorder=2)

    # Add the legend so the two series ("True CDF" and "Inverse CDF samples")
    # are labelled in the figure.
    plt.legend()


# The standard Python idiom for "only run this when the file is executed
# directly, not when it is imported as a module". Lets us reuse the functions
# above in a notebook or another script without triggering the plot.
if __name__=="__main__":
    # Draw 100 samples from Exponential(lambda=1) and prepare the figure.
    plot_inverse_cdf(n=100, l=1.)
    # Render the matplotlib window. In a script this blocks until the window
    # is closed; in a notebook %matplotlib inline would display it inline.
    plt.show()
