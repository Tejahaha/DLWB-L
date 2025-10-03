import torch
import torch.nn as nn

class ANDnet(nn.Module):
    def __init__(self):
        super(ANDnet, self).__init__()
        self.fc1 = nn.Linear(2, 4)
        self.fc2 = nn.Linear(4, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = torch.tanh(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x

def training_model():
    model = ANDnet()
    criterion = nn.BCELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    inputs = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    outputs = torch.tensor([[0.0], [0.0], [0.0], [1.0]])

    for epoch in range(10000):
        optimizer.zero_grad()
        preds = model(inputs)
        loss = criterion(preds, outputs)
        loss.backward()
        optimizer.step()

    return model
