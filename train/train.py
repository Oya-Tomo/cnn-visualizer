import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import numpy as np
import os
from typing import Tuple, Optional, Iterator


class CNNModel(nn.Module):
    def __init__(self, num_classes: int = 10):
        super(CNNModel, self).__init__()

        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)

        # Pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Dropout layers
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)

        # Fully connected layers
        self.fc1 = nn.Linear(128 * 3 * 3, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.dropout1(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)

        return x

    def get_predict_flow(self, x: torch.Tensor) -> Iterator[torch.Tensor]:
        x = self.pool(F.relu(self.conv1(x)))
        yield x.clone()
        x = self.pool(F.relu(self.conv2(x)))
        yield x.clone()
        x = self.pool(F.relu(self.conv3(x)))
        yield x.clone()
        x = self.dropout1(x)
        yield x.clone()
        x = x.view(x.size(0), -1)
        yield x.clone()
        x = F.relu(self.fc1(x))
        yield x.clone()
        x = self.dropout2(x)
        yield x.clone()
        x = self.fc2(x)
        yield x.clone()


def get_data_loaders(
    batch_size: int = 64, data_dir: str = "./data/datasets"
) -> Tuple[DataLoader, DataLoader]:
    """Get MNIST data loaders using sklearn"""

    print("Loading MNIST dataset from sklearn...")
    mnist = fetch_openml(
        "mnist_784", version=1, as_frame=False, cache=True, data_home=data_dir
    )

    X: np.ndarray = mnist.data
    Y: np.ndarray = mnist.target

    X = X.astype(np.float32) / 255.0
    X = (X - 0.1307) / 0.3081  # normalization
    X = X.reshape((-1, 1, 28, 28))
    Y = Y.astype(np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=10000, random_state=42
    )

    X_train_tensor = torch.from_numpy(X_train)
    y_train_tensor = torch.from_numpy(y_train)
    X_test_tensor = torch.from_numpy(X_test)
    y_test_tensor = torch.from_numpy(y_test)

    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=2
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=2
    )

    return train_loader, test_loader


def train_epoch(
    model: nn.Module,
    device: torch.device,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    epoch: int,
) -> float:
    """Train one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output = model(data)
        loss = F.cross_entropy(output, target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        predicted = torch.argmax(output, dim=1)
        total += target.size(0)
        correct += (predicted == target).sum().item()

        if batch_idx % 100 == 0:
            print(
                f"Epoch: {epoch}, Batch: {batch_idx}, "
                f"Loss: {loss.item():.4f}, "
                f"Accuracy: {100. * correct / total:.2f}%"
            )

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100.0 * correct / total

    return epoch_loss, epoch_acc


def test_model(
    model: nn.Module,
    device: torch.device,
    test_loader: DataLoader,
) -> Tuple[float, float]:
    """Test the model"""
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.cross_entropy(output, target).item()

            predicted = torch.argmax(output, dim=1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

    test_loss /= len(test_loader)
    test_acc = 100.0 * correct / total

    return test_loss, test_acc


def train_mnist_model(
    num_epochs: int = 10,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    save_path: Optional[str] = None,
) -> nn.Module:
    """Train MNIST model"""

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Get data loaders
    print("Loading data...")
    train_loader, test_loader = get_data_loaders(batch_size)
    print(f"Train loader size: {len(train_loader.dataset)} samples")

    # Initialize model
    print("Initializing model...")
    model = CNNModel().to(device)

    # Loss function and optimizer
    print("Setting up loss function and optimizer...")
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    best_acc = 0.0

    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        print("-" * 30)

        # Training
        train_loss, train_acc = train_epoch(
            model, device, train_loader, optimizer, epoch
        )

        # Testing
        test_loss, test_acc = test_model(model, device, test_loader)

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")

        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            if save_path:
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "loss": test_loss,
                        "accuracy": test_acc,
                    },
                    save_path,
                )
                print(f"Best model saved with accuracy: {test_acc:.2f}%")

    print(f"\nTraining completed! Best accuracy: {best_acc:.2f}%")

    return model


if __name__ == "__main__":
    # Create model save directory
    os.makedirs("data", exist_ok=True)
    os.makedirs("data/models", exist_ok=True)

    # Run training
    model = train_mnist_model(
        num_epochs=20,
        batch_size=64,
        learning_rate=0.001,
        save_path="data/models/mnist_cnn_best.pth",
    )
