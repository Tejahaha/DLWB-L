import torch

from GradDesc.GradientDescent import NeuralNetwork


def main():
    nn = NeuralNetwork(num_layers=3, num_nodes_per_layer=[4, 2, 2, 2], learning_rate=0.01)
    X_train = torch.randn(100, 4)
    Y_train = torch.randn(100, 2)
    nn.train(X_train, Y_train, epochs=10)

if __name__ == "__main__":
    main()