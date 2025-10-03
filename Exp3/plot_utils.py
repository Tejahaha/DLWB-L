import matplotlib.pyplot as plt

def plot_predictions(y_true, y_pred, title='Actual vs Predicted Values'):
    plt.figure(figsize=(10, 6))
    plt.scatter(range(len(y_true)), y_true, label='Actual', color='blue')
    plt.scatter(range(len(y_pred)), y_pred, label='Predicted', color='red')
    plt.legend()
    plt.title(title)
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.show()
