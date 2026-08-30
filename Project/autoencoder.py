import torch.nn as nn
from matplotlib import pyplot as plt

from constants import LATENT_FEATURE_SIZE, OUTPUT_BASE_PATH


def visualize_samples(loader, sample_size=10, filename='training_samples.png'):
    sample = next(iter(loader))
    """Visualize samples from data loader."""
    data_iter = iter(loader)
    images, labels = next(data_iter)

    fig, axes = plt.subplots(1, sample_size, figsize=(12, 4))
    for i in range(sample_size):
        axes[i].imshow(images[i].squeeze(), cmap='gray')
        axes[i].set_title(f'Label: {labels[i].item()}')
        axes[i].axis('off')
    plt.tight_layout()
    plt.savefig(OUTPUT_BASE_PATH / filename)
    plt.clf()


class Encoder(nn.Module):
    """Encoder network for autoencoder."""

    def __init__(self, input_dim=784, hidden_dim=400):
        super(Encoder, self).__init__()

        # FC layers
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, LATENT_FEATURE_SIZE)
        self.relu = nn.ReLU()

    def forward(self, x):
        """Forward pass through encoder.

        Args:
            x: Input tensor

        Returns:
            features: Latent representation of shape (batch_size, latent_feature_size)
        """

        flat_x = x.view(x.size(0), -1)  # Flatten
        activation_one = self.relu(self.fc1(flat_x))
        activation_two = self.fc2(activation_one)
        return activation_two


class Decoder(nn.Module):
    """Decoder network for autoencoder."""

    def __init__(self, hidden_dim=400, output_dim=784):
        super(Decoder, self).__init__()

        # FC layers
        self.fc1 = nn.Linear(LATENT_FEATURE_SIZE, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()  # Output normalized to [-1, 1]

    def forward(self, x):
        """Forward pass through decoder.
        Args:
            x: Input tensor

        Returns:
            decoded: Reconstructed image of shape (batch_size, 1, 28, 28)
        """

        activation_one = self.relu(self.fc1(x))
        activation_two = self.tanh(self.fc2(activation_one))
        decoded = activation_two.view(-1, 1, 28, 28)  # Reshape to batchsize, channel, h, w
        return decoded


class Autoencoder(nn.Module):
    """Complete autoencoder."""

    def __init__(self, input_dim=784, hidden_dim=400):
        super(Autoencoder, self).__init__()

        self.encoder = Encoder(input_dim, hidden_dim)
        self.decoder = Decoder(hidden_dim, input_dim)

    def forward(self, x, encode=True, decode=True):
        """Forward pass through autoencoder.

        Args:
            x: Input tensor or latent feature
            encode: True if x is input image of running full autoencoder
            decode: True if x is latent feature or running full autoencoder

        Returns:
            decoded: Reconstructed tensor
            encoded: Latent features
        """
        encoded = None
        decoded = None
        if encode and decode:
            encoded = self.encoder(x)
            decoded = self.decoder(encoded)
        elif encode:
            encoded = self.encoder(x)
        elif decode:
            decoded = self.decoder(x)
        else:
            print(f"No encoding or decoding occurred.")
        return decoded, encoded




