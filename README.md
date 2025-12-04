# Time-Series Forecasting with LSTM

A deep learning project for time-series forecasting using LSTM networks, featuring advanced feature engineering and error analysis.

## Features

- **LSTM Architecture**: Configurable multi-layer LSTM model with dropout regularization
- **Feature Engineering**: Cyclical time features (hour, day, month) for improved seasonality capture
- **Multivariate Input**: Supports multiple input features for forecasting
- **Error Analysis**: Comprehensive evaluation with MAE, RMSE, MAPE metrics and visualizations
- **Hyperparameter Tuning**: Easy configuration of sequence length, model depth, and target variables

## Dataset

This project uses the **ETT (Electricity Transformer Temperature)** dataset from [ETDataset](https://github.com/zhouhaoyi/ETDataset).

**Dataset Details:**
- Hourly electricity transformer data
- 7 features: HUFL, HULL, MUFL, MULL, LUFL, LULL, OT (Oil Temperature)
- Ideal for time-series forecasting research

**Download:**
```bash
# Clone the dataset repository
git clone https://github.com/zhouhaoyi/ETDataset.git
```

Then update the `DATASET_PATH` in `main.py` to point to your downloaded dataset location.

## Project Structure

```
├── data_loader.py       # ETT dataset loader
├── preprocessing.py     # Data preprocessing & feature engineering
├── model.py            # LSTM model architecture
├── train.py            # Training loop with callbacks
├── evaluate.py         # Evaluation metrics & visualization
├── main.py             # Main pipeline orchestrator
├── requirements.txt    # Python dependencies
└── README.md
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/TimeSeries_Forecasting.git
cd TimeSeries_Forecasting
```

2. Create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download the ETT dataset and place it in the appropriate directory (or update the path in `main.py`)

## Usage

Run the forecasting pipeline:
```bash
python3 main.py
```

### Configuration

Edit `main.py` to customize:
- **Target Variable**: Change `target_col` (e.g., 'HUFL', 'OT', 'MUFL')
- **Sequence Length**: Modify `sequence_length` (default: 96 hours)
- **Model Depth**: Adjust `num_layers` (default: 3 LSTM layers)
- **Training Epochs**: Set `epochs` parameter
- **Batch Size**: Configure `batch_size`

## Results

Current performance on **OT (Oil Temperature)** prediction:
- **MAE**: 0.6279
- **RMSE**: 0.8409
- **MAPE**: 11.59%

## Model Architecture

- **Input**: Multivariate sequences (96 timesteps × 13 features)
- **LSTM Layers**: 3 stacked LSTM layers with 50 units each
- **Regularization**: Dropout (0.2) after each LSTM layer
- **Output**: Single value prediction

## Feature Engineering

The model incorporates cyclical time features:
- Hour sin/cos (24-hour cycle)
- Day sin/cos (7-day cycle)
- Month sin/cos (12-month cycle)

These features help the model capture daily, weekly, and seasonal patterns.

## Outputs

The pipeline generates:
1. **training_history.png** - Training and validation loss curves
2. **predictions.png** - Actual vs predicted values
3. **residuals.png** - Error distribution analysis
4. **best_model.keras** - Saved model checkpoint

## Requirements

- Python 3.8+
- TensorFlow 2.x
- pandas
- numpy
- scikit-learn
- matplotlib

## License

MIT License

## Acknowledgments

This project uses the **ETT (Electricity Transformer Temperature)** dataset:
- **Dataset Repository**: [ETDataset](https://github.com/zhouhaoyi/ETDataset) by [zhouhaoyi](https://github.com/zhouhaoyi)
- **Paper**: Zhou, H., et al. "Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting." AAAI 2021.

If you use this dataset in your research, please cite the original work:
```bibtex
@inproceedings{zhou2021informer,
  title={Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting},
  author={Zhou, Haoyi and Zhang, Shanghang and Peng, Jieqi and Zhang, Shuai and Li, Jianxin and Xiong, Hui and Zhang, Wancai},
  booktitle={AAAI},
  year={2021}
}
```
