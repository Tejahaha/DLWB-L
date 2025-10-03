import torch
import torch.nn as nn
import torch.optim as optim

class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(4, 2)
        self.fc2 = nn.Linear(2, 2)
        self.fc3 = nn.Linear(2, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)  # No activation at the output (regression style)
        return x


def train(model, criterion, optimizer, X_train, Y_train, epochs=10):
    for epoch in range(epochs):
        model.train()

        # Forward pass
        outputs = model(X_train)
        loss = criterion(outputs, Y_train)

        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")


def evaluate(model, criterion, X_test, Y_test):
    model.eval()
    with torch.no_grad():
        outputs = model(X_test)
        loss = criterion(outputs, Y_test)
        print(f"Eval Loss: {loss.item():.4f}")
        return loss.item()


def main():
    # Create model
    model = SimpleNN()

    # Loss function (MSE for regression style output)
    criterion = nn.MSELoss()

    # Optimizer (Stochastic Gradient Descent)
    optimizer = optim.SGD(model.parameters(), lr=0.01)

    # Generate training and test data
    X_train = torch.randn(100, 4)
    Y_train = torch.randn(100, 2)
    X_test = torch.randn(20, 4)
    Y_test = torch.randn(20, 2)

    # Train the model
    train(model, criterion, optimizer, X_train, Y_train, epochs=10)

    # Evaluate the model
    evaluate(model, criterion, X_test, Y_test)


if __name__ == '__main__':
    main()