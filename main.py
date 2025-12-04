import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

from data_loader import load_data
from preprocessing import DataPreprocessor
from model import build_lstm_model
from train import train_model, plot_training_history
from evaluate import calculate_metrics, plot_predictions, plot_residuals

# Define dataset path
DATASET_PATH = '/Users/trushshashank/Documents/Coding/Project_1/ETDataset-main/ETT-small/ETTh1.csv'

def main():
    # 1. Load Data
    print("Loading data...")
    try:
        df = load_data(DATASET_PATH)
    except FileNotFoundError:
        print(f"Error: Dataset not found at {DATASET_PATH}")
        return

    # Select features - using all columns for multivariate input
    # Target: OT (Oil Temperature) as requested
    target_col = 'OT'
    print(f"Target column: {target_col}")
    
    # 2. Preprocess Data
    print("Preprocessing data...")
    sequence_length = 96 # Increased sequence length for better pattern capture
    preprocessor = DataPreprocessor(sequence_length=sequence_length, target_col=target_col)
    
    # Split data
    train_df, test_df = preprocessor.train_test_split(df, train_ratio=0.8)
    
    # Fit scaler on training data only
    train_scaled, target_idx = preprocessor.fit_transform(train_df)
    test_scaled = preprocessor.transform(test_df)
    
    # Create sequences
    X_train, y_train = preprocessor.create_sequences(train_scaled, target_idx)
    X_test, y_test = preprocessor.create_sequences(test_scaled, target_idx)
    
    print(f"Training shape: {X_train.shape}, {y_train.shape}")
    print(f"Testing shape: {X_test.shape}, {y_test.shape}")
    
    # 3. Build Model
    print("Building model...")
    # Input shape: (sequence_length, num_features)
    # Using 3 layers as requested
    model = build_lstm_model(input_shape=(X_train.shape[1], X_train.shape[2]), num_layers=3)
    model.summary()
    
    # 4. Train Model
    print("Training model...")
    history = train_model(model, X_train, y_train, X_test, y_test, epochs=20, batch_size=64)
    plot_training_history(history)
    
    # 5. Evaluate Model
    print("Evaluating model...")
    # Predict
    y_pred_scaled = model.predict(X_test)
    
    # Inverse transform
    y_test_inv = preprocessor.inverse_transform_target(y_test.reshape(-1, 1))
    y_pred_inv = preprocessor.inverse_transform_target(y_pred_scaled)
    
    # Metrics
    metrics = calculate_metrics(y_test_inv, y_pred_inv)
    print("\nEvaluation Metrics:")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
        
    # Visualizations
    # Plot a subset for better visibility
    plot_len = 500
    plot_predictions(y_test_inv[:plot_len], y_pred_inv[:plot_len], title=f'Actual vs Predicted ({target_col}) - First {plot_len} hours')
    plot_residuals(y_test_inv[:plot_len], y_pred_inv[:plot_len])
    
    print("\nPipeline completed successfully! Check the generated PNG files for plots.")

if __name__ == "__main__":
    main()
