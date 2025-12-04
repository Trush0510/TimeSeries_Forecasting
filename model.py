import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

def build_lstm_model(input_shape, units=50, dropout_rate=0.2, learning_rate=0.001, num_layers=2):
    """
    Builds and compiles an LSTM model with dynamic number of layers.
    """
    model = Sequential()
    
    # First layer
    model.add(LSTM(units, return_sequences=True if num_layers > 1 else False, input_shape=input_shape))
    model.add(Dropout(dropout_rate))
    
    # Hidden layers
    for i in range(1, num_layers):
        return_sequences = (i < num_layers - 1) # True for all except the last LSTM layer
        model.add(LSTM(units, return_sequences=return_sequences))
        model.add(Dropout(dropout_rate))
        
    model.add(Dense(25))
    model.add(Dense(1))
    
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='mean_squared_error')
    
    return model
