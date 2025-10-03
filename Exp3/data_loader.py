import pandas as pd
import torch
from torch.utils.data import TensorDataset
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(path, feature_cols, target_col):
    data = pd.read_csv(path)
    print("Data Sample:\n", data.head())

    x = data[feature_cols].values
    y = data[target_col].values

    scaler = StandardScaler()
    x_normalized = scaler.fit_transform(x)
    y_normalized = y / max(y)

    x_tensor = torch.tensor(x_normalized, dtype=torch.float32)
    y_tensor = torch.tensor(y_normalized, dtype=torch.float32).view(-1, 1)

    dataset = TensorDataset(x_tensor, y_tensor)
    return dataset, x_tensor, y_tensor
