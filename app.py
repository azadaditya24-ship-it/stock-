import streamlit as st
from datetime import datetime, timedelta
from src.data_fetcher import download_stock_data
from src.feature_engineering import add_features
from src.models import build_lstm_model
from src.trainer import train_model
from src.predictor import inverse_transform_predictions
from src.visualization import plot_predictions

st.title('Stock Price Prediction Dashboard')

symbol = st.text_input('Symbol', 'AAPL')
years = st.slider('Years of history', 1, 10, 3)
seq_len = st.slider('Sequence length', 10, 120, 60)
epochs = st.slider('Epochs', 5, 100, 25)
batch = st.selectbox('Batch size', [16, 32, 64, 128], index=1)

if st.button('Run Prediction'):
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=365 * years)

    df = download_stock_data(symbol, start_date.isoformat(), end_date.isoformat())
    df = add_features(df)
    data = df[['Close', 'SMA_10', 'SMA_50', 'EMA_20', 'Volatility']].values

    model = build_lstm_model(n_timesteps=seq_len, n_features=data.shape[1])
    model, scaler, X_test, y_test, preds, metrics = train_model(model, data, seq_length=seq_len, epochs=epochs, batch_size=batch)

    y_test_inv = inverse_transform_predictions(y_test, scaler, data.shape[1])
    pred_inv = inverse_transform_predictions(preds, scaler, data.shape[1])

    st.write('Metrics')
    st.json(metrics)

    dates = df.index[seq_len + int(0.8 * len(df)): seq_len + int(0.8 * len(df)) + len(y_test_inv)]
    plot_path = plot_predictions(dates, y_test_inv, pred_inv, symbol)
    st.image(plot_path, caption='Actual vs Predicted', use_column_width=True)
