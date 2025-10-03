import torch

def train_model(model, dataloader, criterion, optimizer, epochs, x_tensor, y_tensor):
    for epoch in range(epochs):
        for batch_x, batch_y in dataloader:
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            epoch_loss = criterion(model(x_tensor), y_tensor).item()
        print(f'Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss:.4f}')
