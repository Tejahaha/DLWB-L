import torch
import torch.nn as nn
import torch.optim as optim


def run_trained_model_XOR():
    # XOR inputs and outputs
    x_train = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.float32)
    y_test = torch.tensor([[0], [1], [1], [0]], dtype=torch.float32)

    # Neural Network Definition
    class XORNet(nn.Module):
        def __init__(self):
            super(XORNet, self).__init__()
            self.fc1 = nn.Linear(2, 4)
            self.fc2 = nn.Linear(4, 1)
            self.sigmoid = nn.Sigmoid()

        def forward(self, x):
            x = torch.tanh(self.fc1(x))
            x = self.sigmoid(self.fc2(x))
            return x

    # Model instance
    xorDemo = XORNet()

    # Weight initialization
    def reset_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            m.bias.data.fill_(0.01)

    xorDemo.apply(reset_weights)

    # Loss & Optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(xorDemo.parameters(), lr=0.1)

    # Training loop
    for epoch in range(10000):
        optimizer.zero_grad()
        output = xorDemo(x_train)
        loss = criterion(output, y_test)
        loss.backward()
        optimizer.step()

    # Testing the trained model
    with torch.no_grad():
        output = xorDemo(x_train)
        predicted = output.round()

        # Accuracy
        correct = (predicted == y_test).sum().item()
        accuracy = correct / len(y_test) * 100

        # Extracting final layer weights and bias (fc2)
        weights = xorDemo.fc2.weight[0].tolist()
        bias = xorDemo.fc2.bias.tolist()

        outputs = [int(p.item()) for p in predicted]

        result_json = {
            "title": "Trained Model (Gradient Descent)",
            "results": {
                "type": "PyTorch Gradient Descent",
                "gate": "XOR (trained)",  # Changed from AND to XOR since this is XOR
                "outputs": outputs,
                "weights": weights,
                "bias": bias,
                "accuracy": f"{accuracy:.0f}%"
            }
        }

    return result_json


# Running and printing the result
if __name__ == "__main__":
    results = run_trained_model_XOR()
    print(results)
