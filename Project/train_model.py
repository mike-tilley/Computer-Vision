from pathlib import Path

import torch
from matplotlib import pyplot as plt
from torch import optim, nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets

from autoencoder import Autoencoder, visualize_samples
from constants import MODEL_WEIGHTS, LATENT_FEATURE_SIZE, OUTPUT_BASE_PATH, LOGS_BASE_PATH
import logging

logging.basicConfig(
    filename=LOGS_BASE_PATH / f'training_{LATENT_FEATURE_SIZE}.log',
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filemode='w'
)

def train_autoencoder(model, train_loader, test_loader, num_epochs=30, lr=0.001):
    """Train the autoencoder model.

    Args:
        model: Autoencoder model
        train_loader: Training data loader
        test_loader: Test data loader
        num_epochs: Number of training epochs
        lr: Learning rate

    Returns:
        train_losses: List of training losses
        test_losses: List of test losses
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device: {device}')
    # Train with adam
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # Means Square Error for loss
    criterion = nn.MSELoss()

    train_losses = []
    test_losses = []

    model.to(device)

    for epoch in range(num_epochs):
        # Train the model
        model.train()
        train_loss = 0

        for batch_idx, (data, _) in enumerate(train_loader):
            data = data.to(device)

            optimizer.zero_grad()
            # forward pass of autoencoder
            decoded_batch, encoded_batch = model(data)
            # check loss
            loss = criterion(decoded_batch, data)
            # back prop
            loss.backward()
            # update weights
            optimizer.step()

            # update losses
            train_loss += loss.item()

        # Test the model
        model.eval()
        test_loss = 0

        with torch.no_grad():
            for data, _ in test_loader:
                data = data.to(device)
                # forward pass of autoencoder
                decoded_batch, encoded_batch = model(data)
                # check loss
                loss = criterion(decoded_batch, data)
                # update losses
                test_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        avg_test_loss = test_loss / len(test_loader)

        train_losses.append(avg_train_loss)
        test_losses.append(avg_test_loss)

        logging.info(f'Epoch {epoch}: Train Loss: {avg_train_loss:.4f}, Test Loss: {avg_test_loss:.4f}')
        print(f'Epoch {epoch}: Train Loss: {avg_train_loss:.4f}, Test Loss: {avg_test_loss:.4f}')

    return train_losses, test_losses


def main():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))  # Normalize to [-1, 1]
    ])

    # grab training data
    train_dataset = datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )

    # grab testing data
    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    # Create data loaders
    batch_size = 128
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    visualize_samples(train_loader, filename=f'train_samples_{LATENT_FEATURE_SIZE}.png')

    # Create and train autoencoder
    ae = Autoencoder(input_dim=784, hidden_dim=400)
    training_losses, testing_losses = train_autoencoder(
        ae, train_loader, test_loader, num_epochs=30
    )

    torch.save(ae.state_dict(), MODEL_WEIGHTS)

    # visualize loss
    plt.figure(figsize=(10, 8))
    plt.plot(range(1, len(training_losses) + 1), training_losses, label='Training Loss')
    plt.plot(range(1, len(testing_losses) + 1), testing_losses, label='Testing Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Model Loss Latent Feature size {LATENT_FEATURE_SIZE}')
    plt.legend()
    plt.grid(True)
    file_path = OUTPUT_BASE_PATH / f"Model_Loss_{LATENT_FEATURE_SIZE}.png"
    plt.savefig(file_path)
    plt.clf()


if __name__ == '__main__':
    main()