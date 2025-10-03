import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler


def load_data(file_path, lookback=24, resample_rule="h", batch_size=64):
    df = pd.read_csv(
        file_path,
        sep=';',
        low_memory=False,
        na_values=['?', 'nan', 'NaN']
    )

    # Combine Date + Time
    df['dt'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format="%d/%m/%Y %H:%M:%S")
    df.drop(columns=['Date', 'Time'], inplace=True)

    # Fill missing values
    df.ffill(inplace=True)

    # Set index
    df.set_index('dt', inplace=True)

    # Resample to hourly averages
    values = df["Global_active_power"].resample(resample_rule).mean().values.reshape(-1, 1)

    # Normalize
    scaler = MinMaxScaler()
    sm_scaled = scaler.fit_transform(values)

    # Create sequences
    X, y = [], []
    for i in range(len(sm_scaled) - lookback):
        X.append(sm_scaled[i:i+lookback])
        y.append(sm_scaled[i+lookback])
    X, y = np.array(X), np.array(y)

    # Split train/test
    split_idx = int(len(X) * 0.8)
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_test, y_test = X[split_idx:], y[split_idx:]

    # Torch datasets
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    test_dataset = TensorDataset(torch.FloatTensor(X_test), torch.FloatTensor(y_test))

    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, scaler


class RNNPredictor(nn.Module):
    def __init__(self, input_size=1, hidden_size=64):
        super(RNNPredictor, self).__init__()
        self.rnn = nn.RNN(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = out[:, -1, :]   # take last timestep
        out = self.fc(out)
        return out


def train(model, train_loader, optimizer, criterion, device, num_epochs=10):
    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            output = model(X_batch)
            loss = criterion(output, y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        train_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{num_epochs}, Train loss: {train_loss:.4f}")
    return train_loss


def evaluate(model, test_loader, criterion, device):
    model.eval()
    epoch_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            output = model(X_batch)
            loss = criterion(output, y_batch)
            epoch_loss += loss.item()
        val_loss = epoch_loss / len(test_loader)
        print(f"Validation Loss: {val_loss:.6f}")
    return val_loss


def predict(model, input_sequence, device):
    model.eval()
    with torch.no_grad():
        # Remove extra unsqueeze, assume input_sequence is already (1, lookback, 1)
        input_tensor = input_sequence.to(device)
        output = model(input_tensor)
    return output.cpu().numpy()



def main():
    DATA_PATH = "C:\pyProjects\household_power_consumption.txt"  # change to your file
    LOOKBACK = 24
    EPOCHS = 10
    BATCH_SIZE = 64
    LR = 0.001

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader, scaler = load_data(DATA_PATH, lookback=LOOKBACK, batch_size=BATCH_SIZE)

    model = RNNPredictor(input_size=1, hidden_size=64).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    train(model, train_loader, optimizer, criterion, device, EPOCHS)
    evaluate(model, test_loader, criterion, device)

    # Example prediction
    new_sequence = np.array([
        0.3, 0.25, 0.28, 0.31, 0.29, 0.26, 0.32,
        0.35, 0.24, 0.28, 0.31, 0.29, 0.28, 0.27,
        0.26, 0.25, 0.24, 0.28, 0.30, 0.32, 0.31,
        0.29, 0.28
    ]).reshape(-1, 1)

    scaled_sequence = scaler.transform(new_sequence)
    inp_tensor = torch.FloatTensor(scaled_sequence).unsqueeze(0)
    prediction = predict(model, inp_tensor, device)
    pred_full=np.zeros((1,1))
    pred_full[:,0]=prediction
    pred_org = scaler.inverse_transform(pred_full)[:,0]
    print("Next value prediction (original scale):", pred_org[0])


if __name__ == "__main__":
    main()
