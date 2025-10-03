import torch
import torch.nn.functional as F

class GradientDescent:
    def __init__(self, learning_rate):
        self.learning_rate = learning_rate

    def update(self, weights, gradients):
        return [w - self.learning_rate * g if g is not None else w
                for w, g in zip(weights, gradients)]

class NeuralNetwork:
    def __init__(self, num_layers, num_nodes_per_layer, learning_rate):
        self.num_layers = num_layers
        self.num_nodes_per_layer = num_nodes_per_layer
        self.weights = []
        self.biases = []
        for i in range(num_layers):
            w = torch.nn.Parameter(
                torch.randn(num_nodes_per_layer[i], num_nodes_per_layer[i+1]) *
                (2 / num_nodes_per_layer[i]) ** 0.5
            )
            b = torch.nn.Parameter(torch.zeros(num_nodes_per_layer[i+1]))
            self.weights.append(w)
            self.biases.append(b)
        self.weights = torch.nn.ParameterList(self.weights)
        self.biases = torch.nn.ParameterList(self.biases)
        self.optimizer = GradientDescent(learning_rate)

    def forward(self, X):
        Y_pred = X
        for l in range(self.num_layers):
            Y_pred = torch.matmul(Y_pred, self.weights[l]) + self.biases[l]
            Y_pred = F.relu(Y_pred)
        return Y_pred

    def train(self, X_train, Y_train, epochs):
        for epoch in range(epochs):
            for w in self.weights:
                w.requires_grad = True
            for b in self.biases:
                b.requires_grad = True
            Y_pred = self.forward(X_train)
            loss = torch.mean((Y_train - Y_pred) ** 2)
            loss.backward()
            weight_grads = [w.grad for w in self.weights]
            bias_grads = [b.grad for b in self.biases]
            with torch.no_grad():
                updated_weights = self.optimizer.update(self.weights, weight_grads)
                updated_biases = self.optimizer.update(self.biases, bias_grads)
                for i in range(self.num_layers):
                    self.weights[i].copy_(updated_weights[i])
                    self.biases[i].copy_(updated_biases[i])
            for w in self.weights:
                w.grad.zero_()
            for b in self.biases:
                b.grad.zero_()
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")
