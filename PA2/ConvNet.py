import time
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvNet(nn.Module):
    def __init__(self, mode):
        super(ConvNet, self).__init__()
        # activations
        self.relu = nn.ReLU()  # ReLU activation
        self.sigmoid = nn.Sigmoid()  # sigmoid activation

        # dropout with 50 percent probability
        self.dropout = nn.Dropout(0.5)

        # fully connected
        self.fc1 = nn.Linear(28*28, 100)  # shape of images, output shape
        self.fc2 = nn.Linear(100,100) # 100 hidden layer, 100 out
        self.fc3 = nn.Linear(28*28,1000)
        self.fc4 = nn.Linear(1000,1000)  # matches fc3
        self.fc_out1 = nn.Linear(100,10)  # matches fc1 and fc2
        self.fc_out2 = nn.Linear(1000, 10) # matches fc4

        # conv layers and pooling
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=1, )
        # greyscale so 1 in channel, and 40 out
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=40, kernel_size=3, padding=1)
         # 40 in and 1 out
        self.conv2 = nn.Conv2d(in_channels=40, out_channels=1, kernel_size=3, padding=2)
        
        # This will select the forward pass function based on mode for the ConvNet.
        # Based on the question, you have 5 modes available for step 1 to 5.
        # During creation of each ConvNet model, you will assign one of the valid mode.
        # This will fix the forward function (and the network graph) for the entire training/testing
        if mode == 1:
            self.forward = self.model_1
        elif mode == 2:
            self.forward = self.model_2
        elif mode == 3:
            self.forward = self.model_3
        elif mode == 4:
            self.forward = self.model_4
        elif mode == 5:
            self.forward = self.model_5
        else: 
            print("Invalid mode ", mode, "selected. Select between 1-5")
            exit(0)
        
        
    # Baseline model. step 1
    def model_1(self, X):
        # ======================================================================
        # One fully connected layer.
        flat_x = X.view(-1, 28*28)  # flatten X
        # 100 neuron hidden layer
        hidden_layer = self.sigmoid(self.fc1(flat_x))
        # shape for classification
        activation = self.sigmoid(self.fc_out1(hidden_layer))
        return activation

    # Use two convolutional layers.
    def model_2(self, X):
        # ======================================================================
        # Two convolutional layers + one fully connnected layer.
        first_activation = self.sigmoid(self.max_pool(self.conv1(X)))  # conv -> pool -> activation
        second_activation = self.sigmoid(self.max_pool(self.conv2(first_activation))) # conv -> pool -> activation
        flat_x = second_activation.view(-1, 28*28)  # flatten convolution layer
        # 100 neuron hidden layer
        hidden_layer = self.sigmoid(self.fc1(flat_x))
        # shape for classification
        activation = self.sigmoid(self.fc_out1(hidden_layer))
        return activation

    # Replace sigmoid with ReLU.
    def model_3(self, X):
        # ======================================================================
        # Two convolutional layers + one fully connected layer, with ReLU.
        first_activation = self.relu(self.max_pool(self.conv1(X)))  # conv -> pool -> activation
        second_activation = self.relu(self.max_pool(self.conv2(first_activation)))  # conv -> pool -> activation
        flat_x = second_activation.view(-1, 28*28)  # flatten convolution layer
        # 100 neuron hidden layer
        hidden_layer = self.relu(self.fc1(flat_x))
        # shape for classification
        activation = self.relu(self.fc_out1(hidden_layer))
        return activation

    # Add one extra fully connected layer.
    def model_4(self, X):
        # ======================================================================
        # Two convolutional layers + two fully connected layers, with ReLU.
        first_activation = self.relu(self.max_pool(self.conv1(X)))  # conv -> pool -> activation
        second_activation = self.relu(self.max_pool(self.conv2(first_activation)))  # conv -> pool -> activation
        flat_x = second_activation.view(-1, 28 * 28)  # flatten convolution layer
        # 100 neuron hidden layer
        hidden_layer_1 = self.relu(self.fc1(flat_x))
        # 100 neuron hidden layer
        hidden_layer_2 = self.relu(self.fc2(hidden_layer_1))
        # shape for classification
        activation = self.relu(self.fc_out1(hidden_layer_2))
        return activation

    # Use Dropout now.
    def model_5(self, X):
        # ======================================================================
        # Two convolutional layers + two fully connected layers, with ReLU.
        # and  + Dropout.
        first_activation = self.relu(self.max_pool(self.conv1(X)))  # conv -> pool -> activation
        second_activation = self.relu(self.max_pool(self.conv2(first_activation)))  # conv -> pool -> activation
        flat_x = second_activation.view(-1, 28 * 28)  # flatten convolution layer
        # 1000 neuron hidden layer
        hidden_layer_1 = self.relu(self.fc3(flat_x))
        drop_1 = self.dropout(hidden_layer_1)
        # 1000 neuron hidden layer
        hidden_layer_2 = self.relu(self.fc4(drop_1))
        # shape for classification
        drop_2 = self.dropout(hidden_layer_2)
        activation = self.relu(self.fc_out2(drop_2))
        return activation
    
    
