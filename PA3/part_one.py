import numpy as np
import torch
from matplotlib import pyplot as plt

from models import FCAE
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

"""Implement an autoencoder using fully connected layers. The encoder will have 2 layers (with 256, and 128
neurons) and the decoder will also have two layers (with 256 and 784 neurons). Train this network using MSE
loss for 10 epochs. Compare the number of parameters in the encoder and the decoder. Show 20 sample
reconstructed images from testing data in the report (2 image for each class) along with the original images.

NOTE: You are free to choose any optimizer, but use the same optimizer for both the variations. Feel free to use
the code shared in the first assignment for data loader and other base classes."""

def train(model, device, train_loader,optimizer, criterion, batch_size):
    model.train()

    # Empty list to store losses
    losses = []
    correct = 0
    for batch_idx, batch_sample in enumerate(train_loader):
        data, target = batch_sample
        target = target.float()

        # Push data/label to correct device
        data, target = data.to(device), target.to(device)
        # data shape torch.Size([10, 1, 28, 28])

        # Reset optimizer gradients. Avoids grad accumulation (accumulation used in RNN).
        optimizer.zero_grad()

        # Do forward pass for current set of data
        output = model(data)

        # ======================================================================
        # Compute loss based on criterion
        loss = criterion(output, target)

        # Computes gradient based on final loss
        loss.backward()

        # Store loss
        losses.append(loss.item())

        # Optimize model parameters based on learning rate and gradient
        optimizer.step()

        # Get predicted index by selecting maximum log-probability
        pred = output.argmax(dim=1, keepdim=True)

        # ======================================================================
        # Count correct predictions overall
        for p, t in zip(pred, target):
            # check if model prediction matches target
            if p.item() == t.item():
                correct += 1

    train_loss = float(np.mean(losses))
    train_acc = correct / ((batch_idx+1) * batch_size)
    print('\tTrain set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)'.format(
        float(np.mean(losses)), correct, (batch_idx+1) * batch_size,
        100. * correct / ((batch_idx+1) * batch_size)))
    return train_loss, train_acc


def test(model, device, test_loader):
    model.eval()

    losses = []
    correct = 0

    # Set torch.no_grad() to disable gradient computation and backpropagation
    with torch.no_grad():
        for batch_idx, sample in enumerate(test_loader):
            data, target = sample
            target = target.float()
            data, target = data.to(device), target.to(device)

            # Predict for data by doing forward pass
            output = model(data)

            test_criterion = nn.MSELoss() # same loss function as training
            loss = test_criterion(output, target)

            # Append loss to overall test loss
            losses.append(loss.item())

            # Get predicted index by selecting maximum log-probability
            pred = output.argmax(dim=1, keepdim=True)

            # ======================================================================
            # Count correct predictions overall
            for p, t in zip(pred, target):
                # check if model prediction matches target
                if p.item() == t.item():
                    correct += 1

    test_loss = float(np.mean(losses))
    accuracy = 100. * correct / len(test_loader.dataset)

    print('\tTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)'.format(
        test_loss, correct, len(test_loader.dataset), accuracy))

    return test_loss, accuracy


def show_images(model, loader, device):
    model.eval()
    dataiter = iter(loader)
    images, _ = next(dataiter)

    images = images.view(-1, 28 * 28).to(device)
    reconstructed = model(images)
    for _image in reconstructed:
        print("SHOWING IMAGE")
        plt.imshow(_image.cpu().detach().numpy().reshape(28, 28), cmap='gray')
        plt.show()

    # fig, axes = plt.subplots(nrows=2, ncols=10, figsize=(10, 3))
    # for i in range(10):
    #     axes[0, i].imshow(images[i].cpu().detach().numpy().reshape(28, 28), cmap='gray')
    #     axes[0, i].axis('off')
    #     axes[1, i].imshow(reconstructed[i].cpu().detach().numpy().reshape(28, 28), cmap='gray')
    #     axes[1, i].axis('off')
    # plt.show()


def main():
    epochs = 10
    learning_rate = 0.0001
    batch_size = 64
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(device)
    autoencoder = FCAE()
    autoencoder.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.SGD(autoencoder.parameters(), lr=learning_rate)

    # from assignment PA2
    # transform = transforms.Compose([
    #     transforms.ToTensor(),
    #     transforms.Normalize((0.1307,), (0.3081,))
    # ])
    transform = transforms.ToTensor()

    # Load datasets for training and testing
    dataset1 = datasets.MNIST('./data/', train=True, download=True, transform=transform)
    dataset2 = datasets.MNIST('./data/', train=False, transform=transform)
    train_loader = DataLoader(dataset1,shuffle=True, num_workers=4)
    test_loader = DataLoader(dataset2, shuffle=False, num_workers=4)

    for epoch in range(1, epochs + 1):
        print(f'Epoch: {epoch}')
        train_loss, train_accuracy = train(
            model=autoencoder, device=device, train_loader=train_loader, optimizer=optimizer, criterion=criterion, batch_size=batch_size,
        )
        print(f"Train Loss: {train_loss}, Train Accuracy: {train_accuracy}")

        test_loss, test_accuracy = test(
            model=autoencoder, device=device, test_loader=test_loader
        )
        print(f"Test Loss: {test_loss}, Test Accuracy: {test_accuracy}")

    show_images(autoencoder, test_loader, device )

if __name__ == '__main__':
    main()