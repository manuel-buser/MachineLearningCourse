# Imports

import argparse

import matplotlib
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


def imshow(img):
    """Plot images"""

    plt.title(args.title)
    plt.imshow(np.transpose(img.numpy(), (1, 2, 0)))
    plt.show()


def init():

    # Variables

    n = int(args.n)
    k = int(args.k)

    # Load data

    X, Y = get_data(n)

    # PCA

    # TODO: Compute SVD of X

    U, S, V = ...

    # TODO: Choose k (= 2) principal components with largest eigenvalues and compute projected X_encoded

    X_encoded = ...

    # TODO: Decode X_encoded back to the input space, i.e compute X_decoded

    X_decoded = ...

    # Plot

    plot_encoded_data(X_encoded, Y)
    plot_decoded_data(X_decoded, Y)


def get_data(n):
    """Get data"""

    transform = transforms.Compose([transforms.ToTensor()])
    dataset = torchvision.datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=n, shuffle=False)

    X = next(iter(dataloader))[0].numpy()
    Y = next(iter(dataloader))[1].numpy()

    X = np.reshape(X, (n, 28, 28))

    return X, Y


def plot_encoded_data(X, Y):
    """Plot data"""

    # scatter plot of the first two principal components

    plt.title("PCA on MNIST for k = 2 dimension")

    plt.scatter(X[:, 0], X[:, 1], s=12, c=Y)

    for i, txt in enumerate(Y):
        plt.annotate(txt, (X[i, 0], X[i, 1]))

    plt.show()


def plot_decoded_data(X, Y):
    """Plot data"""

    # plot of the first 25 images
    n_row = 5
    n_col = 5
    n = n_row * n_col

    plt.title("Decoded MNIST from k = 2 dimensions")
    fig, axes = plt.subplots(n_row, n_col, figsize=(1.5 * n_col, 2 * n_row))

    for i in range(n):
        ax = axes[i // n_col, i % n_col]
        # reshaping into square images
        ax.imshow(np.reshape(X[i], (28, 28)), cmap="gray")
        ax.set_title("Label: {}".format(Y[i]))

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Input Arguments

    parser.add_argument("--title", default="Ex 12", required=False)

    parser.add_argument("--n", default=200, required=False)
    parser.add_argument("--k", default=2, required=False)

    args = parser.parse_args()

    init()
