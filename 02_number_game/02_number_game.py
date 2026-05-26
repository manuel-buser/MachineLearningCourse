import textwrap

import matplotlib.pyplot as plt

hypotheses = {
    "multiples of eight": {
        "values": [8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96],
        "prior_probability": None,  # todo fill in
    },
    # ... todo complete further hypotheses here
}


def prior(name_of_hypothesis: str) -> float:
    if name_of_hypothesis not in hypotheses:
        raise ValueError(f"Hypothesis {name_of_hypothesis} not found.")

    return hypotheses[name_of_hypothesis]["prior_probability"]


def calculate_likelihood(name_of_hypothesis: str, data_points: list[int]) -> float:
    if name_of_hypothesis not in hypotheses:
        raise ValueError(f"Hypothesis {name_of_hypothesis} not found.")

    # todo implement


def calculate_posterior(data_points: list[int]) -> dict[str, float]:
    # todo implement
    pass


def calculate_posterior_predictive(posterior_: dict[str, float]) -> dict[int, float]:
    # todo implement
    pass


### == Do not change anything below this line (with the exception of `all_data`) ==


def sanity_check() -> None:
    sum_of_prior_probabilities = sum(
        properties["prior_probability"] for properties in hypotheses.values()
    )
    if sum_of_prior_probabilities != 1.0:
        raise ValueError("Prior probabilities are not normalized.")


def create_posterior_figure():
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14, 6),
        gridspec_kw={"width_ratios": [1, 1.2]},
    )
    return fig, ax1, ax2


def plot_posterior(
    hypothesis_and_probabilities: dict[str, float],
    observed_data: list[int],
    ax,
    max_label_width: int = 40,
):
    labels = list(hypothesis_and_probabilities.keys())
    values = list(hypothesis_and_probabilities.values())

    wrapped_labels = [
        "\n".join(textwrap.wrap(label, max_label_width)) for label in labels
    ]

    bars = ax.barh(range(len(values)), values)

    ax.set_yticks(range(len(values)))
    ax.set_yticklabels(wrapped_labels)
    ax.invert_yaxis()

    ax.set_xlabel("Posterior probability")
    ax.set_title(f"Posterior\nObserved data: {observed_data}")

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f"{value*100:.1f}%",
            va="center",
            ha="left",
            fontsize=9,
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.5)


def plot_posterior_predictive(
    posterior_predictive_dist: dict[int, float],
    ax,
):
    xs = list(posterior_predictive_dist.keys())
    ps = list(posterior_predictive_dist.values())

    ax.bar(xs, ps)

    ax.set_xlabel("Number")
    ax.set_ylabel("Probability")
    ax.set_title("Posterior predictive")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.5)


if __name__ == "__main__":
    # feel free to modify `all_data` and provide different numbers to see how that changes
    # the posterior and the posterior predictive
    # all_data = [16, 8, 40, 50]
    all_data = [16, 8, 2, 64, 32]
    sanity_check()

    observed_data = []
    for new_datapoint in all_data:
        observed_data.append(new_datapoint)

        posterior = calculate_posterior(observed_data)
        posterior_predictive = calculate_posterior_predictive(posterior)

        fig, ax1, ax2 = create_posterior_figure()
        plot_posterior(posterior, observed_data, ax=ax1)
        if posterior_predictive is not None:
            plot_posterior_predictive(posterior_predictive, ax=ax2)

        plt.tight_layout()
        plt.show()
