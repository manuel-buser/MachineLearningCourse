import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchvision
import torch.utils.data as torch_data
import torchvision.transforms as transforms
from tqdm import tqdm


class NetSeq(nn.Module):
    def __init__(self) -> None:
        super(NetSeq, self).__init__()

        # TODO: Initialize convolutional layer section using a sequential container.

        self.cnn_layers = nn.Sequential()

        # TODO: Initialize fully connected layer section using a sequential container.

        self.fc_layers = nn.Sequential(
            # TODO:
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: Forward the input x through cnn_layers, flatten, then fc_layers.
        # Note: do NOT apply softmax here — CrossEntropyLoss handles that internally.

        return x


def save_misclasification_plot(img: torch.Tensor, title: str) -> None:
    """Save misclassification grid to file."""

    plt.figure()
    plt.title(title)
    plt.imshow(np.transpose(img.numpy(), (1, 2, 0)))
    plt.savefig("false_classifications.png")
    plt.close()


def get_indices(dataset: torchvision.datasets.MNIST, class_name: int) -> list[int]:
    indices = []
    for i in range(len(dataset.targets)):
        if dataset.targets[i] == class_name:
            indices.append(i)
    return indices


def init() -> None:

    # Variables

    classes = (
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
    )
    lr = float(args.learning_rate)
    epochs = int(args.epochs)
    batch_size = int(args.batch_size)
    device = torch.device(args.device)

    # Load data

    transform = transforms.Compose([transforms.ToTensor()])

    train_dataset = torchvision.datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    train_data_loader = torch_data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )

    val_dataset = torchvision.datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )
    val_data_loader = torch_data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False
    )

    # Train model or load a trained model

    if not args.model_path:
        network = train_nn(
            train_data_loader, val_data_loader, classes, lr, epochs, device
        )
    else:
        network = NetSeq().to(device)
        network.load_state_dict(torch.load(args.model_path, weights_only=True))

    # Classify

    classify(network, val_dataset, classes, batch_size, device)


def train_nn(
    train_data_loader: torch_data.DataLoader,
    val_data_loader: torch_data.DataLoader,
    classes: tuple[str, ...],
    lr: float,
    epochs: int,
    device: torch.device,
) -> NetSeq:
    """Train neural network model."""

    network = NetSeq().to(device)

    # TODO: Initialize cross entropy loss function.
    # Hint: CrossEntropyLoss combines log_softmax and NLLLoss — do not apply
    # softmax separately in forward().

    criterion = None

    # TODO: Initialize Adam optimizer.

    optimizer = None

    # Lists to collect per-epoch metrics for plotting.

    train_losses: list[float] = []
    val_losses: list[float] = []
    train_accuracies: list[float] = []
    val_accuracies: list[float] = []

    print("Start training")

    for epoch in range(epochs):

        print(f"Epoch: {epoch + 1}")

        # Training pass

        network.train()

        for inputs, labels in tqdm(train_data_loader, desc="Training"):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = network(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        # TODO: Compute and record average training loss and training accuracy
        # for this epoch. Append to train_losses and train_accuracies.

        # Validate all classes

        network.eval()
        correct = 0
        total = 0

        # TODO: Validate the model on the validation data using torch.no_grad().
        # Compute overall accuracy and validation loss.
        # Append val_loss to val_losses and accuracy to val_accuracies.
        # Print the overall validation accuracy.

        # Validate each class

        # TODO: Validate the model on the validation data.
        # Print out the network accuracy for each class separately.

        # Save the model

        torch.save(
            network.state_dict(),
            f"./mnist_epoch_{epoch + 1}_acc_{correct / total:.4f}.pth",
        )

    # TODO: Plot train_losses, val_losses, train_accuracies, val_accuracies over epochs
    # and save the figure as "training_curves.png".

    return network


def classify(
    network: NetSeq,
    data: torchvision.datasets.MNIST,
    classes: tuple[str, ...],
    batch_size: int,
    device: torch.device,
) -> None:
    """Plot a grid of misclassified examples, one row per class."""

    network.eval()
    with torch.no_grad():
        stack_tot = torch.tensor([])
        for i in range(0, 10):
            stack_label = torch.tensor([])
            stack_predicted = torch.tensor([], dtype=torch.int64)
            idx = get_indices(data, i)
            dataloader = torch.utils.data.DataLoader(
                data,
                batch_size=batch_size,
                shuffle=False,
                sampler=torch_data.SubsetRandomSampler(idx),
            )

            for inputs, _ in dataloader:
                inputs = inputs.to(device)
                outputs = network(inputs)
                _, predicted = torch.max(outputs.data, 1)

                wrong_mask = predicted.cpu() != i
                stack_label = torch.cat((stack_label, inputs.cpu()[wrong_mask]), 0)
                stack_predicted = torch.cat(
                    (stack_predicted, predicted.cpu()[wrong_mask]), 0
                )

                if len(stack_label) >= 10:
                    stack_label = stack_label[:10]
                    stack_predicted = stack_predicted[:10]
                    stack_tot = torch.cat((stack_tot, stack_label), 0)
                    print(
                        "False classifications for class {}: ".format(i)
                        + " ".join(
                            classes[stack_predicted[j]]
                            for j in range(len(stack_predicted))
                        )
                    )
                    break

        save_misclasification_plot(
            torchvision.utils.make_grid(stack_tot, nrow=10), args.title
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Input Arguments

    parser.add_argument(
        "--title", default="False Classifications for each Class", required=False
    )

    parser.add_argument("--learning-rate", default=0.001, required=False)

    parser.add_argument("--epochs", default=8, required=False)

    parser.add_argument("--model-path", default=None, required=False)

    parser.add_argument("--batch-size", default=64, required=False)

    parser.add_argument(
        "--device",
        default="cpu",
        required=False,
        help="Device to train on, e.g. 'cpu' or 'cuda' (default: cpu).",
    )

    args = parser.parse_args()

    init()
