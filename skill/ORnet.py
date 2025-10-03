import torch
import torch.nn as nn
from torch import optim


class ORNet(nn.Module):
    def __init__(self):
        super(ORNet, self).__init__()
        self.fc1 = nn.Linear(2, 4)
        self.fc2 = nn.Linear(4, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x=torch.tanh(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x

def train_OR():
    model = ORNet()
    criterion = nn.BCELoss
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    inputs = torch.tensor([[0.0 , 0.0] , [0.0 , 1.0] , [1.0 , 0.0] , [1.0 , 1.0]] , dtype=torch.float32 )
    outputs = torch.tensor([[0.0] , [1] , [1] , [1]] , dtype=torch.float32 )
