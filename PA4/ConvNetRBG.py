import time
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvNetRBG(nn.Module):
    def __init__(self, mode):
        super(ConvNetRBG, self).__init__()
        # activations
        self.relu = nn.ReLU()  # ReLU activation

        # fully connected
        self.fc1 = nn.Linear(32*32, 100)  # shape of images, output shape
        self.fc2 = nn.Linear(100,100) # 100 hidden layer, 100 out
        self.fc_out1 = nn.Linear(100,10)  # matches fc1 and fc2

        # conv layers and pooling
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=1)
        # RGB 3 channel in, and 40 out
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=40, kernel_size=3, padding=2)
        self.conv2 = nn.Conv2d(in_channels=40, out_channels=20, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(in_channels=20, out_channels=10, kernel_size=3, padding=1)
        self.conv4a = nn.Conv2d(in_channels=10, out_channels=1, kernel_size=3, padding=2)
        self.conv4b = nn.Conv2d(in_channels=10, out_channels=32, kernel_size=3, padding=2)
        self.conv5 = nn.Conv2d(in_channels=32, out_channels=16, kernel_size=3, padding=1)
        self.conv6 = nn.Conv2d(in_channels=16, out_channels=1, kernel_size=3, padding=2)

        if mode == 1:
            self.forward = self.model_1
        elif mode == 2:
            self.forward = self.model_2
        else: 
            print("Invalid mode ", mode, "selected. Select between 1, 2")
            exit(0)


    def model_1(self, X):
        # ======================================================================
        # 4 convolutional layers + 2 fully connected layers, with ReLU.
        first_activation = self.relu(self.max_pool(self.conv1(X)))  # conv -> pool -> activation
        second_activation = self.relu(self.max_pool(self.conv2(first_activation))) # conv -> pool -> activation
        third_activation = self.relu(self.max_pool(self.conv3(second_activation)))  # conv -> pool -> activation
        fourth_activation = self.relu(self.max_pool(self.conv4a(third_activation)))
        flat_x = fourth_activation.view(-1, 32 * 32)  # flatten convolution layer
        # 100 neuron hidden layer
        hidden_layer_1 = self.relu(self.fc1(flat_x))
        # 100 neuron hidden layer
        hidden_layer_2 = self.relu(self.fc2(hidden_layer_1))
        # shape for classification
        activation = self.relu(self.fc_out1(hidden_layer_2))
        return activation

    # Add some additional convolutional layers.
    def model_2(self, X):
        # ======================================================================
        # 6 convolutional layers + 2 fully connected layers, with ReLU.
        first_activation = self.relu(self.max_pool(self.conv1(X)))  # conv -> pool -> activation
        second_activation = self.relu(self.max_pool(self.conv2(first_activation)))  # conv -> pool -> activation
        third_activation = self.relu(self.max_pool(self.conv3(second_activation)))  # conv -> pool -> activation
        fourth_activation = self.relu(self.max_pool(self.conv4b(third_activation))) # conv -> pool -> activation
        fifth_activation = self.relu(self.max_pool(self.conv5(fourth_activation)))  # conv -> pool -> activation
        six_activation = self.relu(self.max_pool(self.conv6(fifth_activation))) # conv -> pool -> activation

        flat_x = six_activation.view(-1, 32 * 32)  # flatten convolution layer
        # 100 neuron hidden layer
        hidden_layer_1 = self.relu(self.fc1(flat_x))
        # 100 neuron hidden layer
        hidden_layer_2 = self.relu(self.fc2(hidden_layer_1))
        # shape for classification
        activation = self.relu(self.fc_out1(hidden_layer_2))
        return activation

    
    
