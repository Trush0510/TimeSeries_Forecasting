import pandas as pd
import os

def load_data(file_path='../ETDataset-main/ETT-small/ETTh1.csv'):
    """
    Loads the ETT dataset from CSV.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    df = pd.read_csv(file_path)
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    
    print(f"Loaded data from {file_path}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Shape: {df.shape}")
    
    return df
