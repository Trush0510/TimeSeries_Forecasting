import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

class DataPreprocessor:
    def __init__(self, sequence_length=24, target_col='value'):
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler = MinMaxScaler(feature_range=(0, 1)) # Added target_scaler
        self.target_col = target_col # Added target_col
        
    def add_time_features(self, df):
        """
        Adds cyclical time features based on the dataframe index.
        """
        df = df.copy()
        
        # Hour of day
        df['hour_sin'] = np.sin(2 * np.pi * df.index.hour / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df.index.hour / 24)
        
        # Day of week
        df['day_sin'] = np.sin(2 * np.pi * df.index.dayofweek / 7)
        df['day_cos'] = np.cos(2 * np.pi * df.index.dayofweek / 7)
        
        # Month of year
        df['month_sin'] = np.sin(2 * np.pi * df.index.month / 12)
        df['month_cos'] = np.cos(2 * np.pi * df.index.month / 12)
        
        return df

    def fit_transform(self, df):
        """
        Fits the scaler and transforms the data.
        """
        # Add time features
        df_with_features = self.add_time_features(df)
        
        # Scale all columns
        scaled_data = self.scaler.fit_transform(df_with_features.values)
        
        # Fit target scaler separately for inverse transform later
        self.target_scaler.fit(df[[self.target_col]])
        
        # Find the index of the target column in the new dataframe with features
        target_idx = df_with_features.columns.get_loc(self.target_col)
        
        return scaled_data, target_idx
    
    def transform(self, df):
        df_with_features = self.add_time_features(df)
        return self.scaler.transform(df_with_features.values)
        
    def inverse_transform(self, scaled_data):
        return self.scaler.inverse_transform(scaled_data)

    def inverse_transform_target(self, scaled_target):
        return self.target_scaler.inverse_transform(scaled_target)
    
    def create_sequences(self, data, target_idx):
        """
        Creates sequences for LSTM training.
        X: (samples, sequence_length, features)
        y: (samples, ) -> Target column value at the next step
        """
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i : i + self.sequence_length])
            # Predict the target column at the next time step
            y.append(data[i + self.sequence_length, target_idx]) 
        return np.array(X), np.array(y)

    def train_test_split(self, df, train_ratio=0.8):
        train_size = int(len(df) * train_ratio)
        train_data = df.iloc[:train_size]
        test_data = df.iloc[train_size:]
        return train_data, test_data
