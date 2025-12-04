import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

def calculate_metrics(y_true, y_pred):
    """
    Calculates MAE, RMSE, and MAPE.
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # Avoid division by zero for MAPE
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape
    }

def plot_predictions(y_true, y_pred, save_path='predictions.png', title='Actual vs Predicted'):
    plt.figure(figsize=(12, 6))
    plt.plot(y_true, label='Actual', alpha=0.7)
    plt.plot(y_pred, label='Predicted', alpha=0.7)
    plt.title(title)
    plt.xlabel('Time Step')
    plt.ylabel('Energy Usage')
    plt.legend()
    plt.savefig(save_path)
    plt.close()

def plot_residuals(y_true, y_pred, save_path='residuals.png'):
    residuals = y_true - y_pred
    plt.figure(figsize=(12, 6))
    plt.plot(residuals)
    plt.title('Residuals (Actual - Predicted)')
    plt.xlabel('Time Step')
    plt.ylabel('Error')
    plt.axhline(y=0, color='r', linestyle='--')
    plt.savefig(save_path)
    plt.close()
