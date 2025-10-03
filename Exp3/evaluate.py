import torch

def evaluate_model(model, x_tensor, y_tensor, criterion=None):
    model.eval()
    with torch.no_grad():
        predictions = model(x_tensor)
        if criterion:
            final_loss = criterion(predictions, y_tensor).item()
            return predictions, final_loss
        return predictions, None
