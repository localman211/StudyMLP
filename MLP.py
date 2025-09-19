import torch
import torch.nn as nn

class four_layer_perceptron(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.fc2 = nn.Linear(hidden_size1, hidden_size2)
        self.fc3 = nn.Linear(hidden_size2, output_size)

    def forward(self, X):
        X = torch.tanh(self.fc1(X))
        X = torch.tanh(self.fc2(X))
        X = self.fc3(X)
        return X