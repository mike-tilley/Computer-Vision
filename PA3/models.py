
import torch
import torch.nn as nn
import torch.optim as optim

# Define Fully Connected Encoder
class FCAE(nn.Module):
    def __init__(self):
        super(FCAE, self).__init__()
        self.efc1 = nn.Linear(784, 256)
        self.efc2 = nn.Linear(256, 128)
        self.dfc1 = nn.Linear(128, 256)
        self.dfc2 = nn.Linear(256, 784)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        flat_x = x.view(-1, 28 * 28)  # flatten X
        e_step = self.relu(self.efc1(flat_x))
        encoded = self.relu(self.efc2(e_step))
        d_step =self.relu(self.dfc1(encoded))
        decoded = self.sigmoid(self.dfc2(d_step))
        return decoded