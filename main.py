import argparse
from datetime import datetime, timedelta
import os
import numpy as np

from src.data_fetcher import download_stock_data
from src.feature_engineering import add_features
from src.models import build_lstm_model
from src.trainer import train_model
from src.predictor import inverse_transform_predictions
from src.visualization import plot_predictions, save_metrics


def parse_args():
    parser = argparse.ArgumentParser(description='Stock Prediction CLI')
    parser.add_argument('--symbol', type=str, default='AAPL', help='ticker symbol')
    parser.add_argument('--years', type=int, default=3, help='years of historical data')
    parser.add_argument('--seq_len', type=int, default=60, help='sequence length for LSTM')
    parser.add_argument('--epochs', type=int, default=25, help='training epochs')
    parser.add_argument('--batch', type=int, default=32, help='batch size')
    parser.add_argument('--out', type=str, default='models', help='output folder for models')
    return parser.parse_args()


def main():
    args = parse_args()
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=365 * args.years)

    print(f"Downloading {args.symbol} data from {start_date} to {end_date}")
    df = download_stock_data(args.symbol, start_date.isoformat(), end_date.isoformat())
    df = add_features(df)
    data = df[['Close', 'SMA_10', 'SMA_50', 'EMA_20', 'Volatility']].values

    model = build_lstm_model(n_timesteps=args.seq_len, n_features=data.shape[1])
    out_dir = os.path.abspath(args.out)
    model_path = os.path.join(out_dir, f"{args.symbol}_lstm.h5")

    model, scaler, X_test, y_test, preds, metrics = train_model(
        model=model,
        data=data,
        seq_length=args.seq_len,
        epochs=args.epochs,
        batch_size=args.batch,
        model_path=model_path,
    )

    y_test_inv = inverse_transform_predictions(y_test, scaler, data.shape[1])
    pred_inv = inverse_transform_predictions(preds, scaler, data.shape[1])

    dates = df.index[args.seq_len + int(0.8 * len(df)) : args.seq_len + int(0.8 * len(df)) + len(y_test_inv)]
    plot_file = plot_predictions(dates, y_test_inv, pred_inv, args.symbol)
    metrics_file = save_metrics(metrics, 'metrics.txt')

    print(f"Trained model saved to: {model_path}")
    print(f"Plot saved to: {plot_file}")
    print(f"Metrics saved to: {metrics_file}")
    print('Done.')


if __name__ == '__main__':
    main()
