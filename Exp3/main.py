import torch
from torch.utils.data import DataLoader
from torch import nn, optim


from Exp3.data_loader import load_and_preprocess_data
from Exp3.evaluate import evaluate_model
from Exp3.model import LinearRegressionModel
from Exp3.plot_utils import plot_predictions
from Exp3.train_model import train_model


def main():
    path = 'supermarket_sales.csv'  # adjust path if needed
    features = ['Unit price', 'Quantity']
    target = 'Total'

    dataset, x_tensor, y_tensor = load_and_preprocess_data(path, features, target)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = LinearRegressionModel(input_dim=x_tensor.shape[1])
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001)

    train_model(model, train_loader, criterion, optimizer, epochs=100,
                x_tensor=x_tensor, y_tensor=y_tensor)

    y_pred, final_loss = evaluate_model(model, x_tensor, y_tensor, criterion)
    print(f"\nFinal Loss: {final_loss:.4f}")

    plot_predictions(y_tensor.numpy(), y_pred.numpy())

if __name__ == "__main__":
    main()
