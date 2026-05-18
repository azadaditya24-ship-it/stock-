# Stock Prediction

Project structure:

```
stock-prediction/
├── data/
│   ├── raw/            # Original, unedited CSV files
│   └── processed/      # Data after feature engineering/cleaning
├── models/
│   └── (saved trained models)
├── src/
│   ├── data_fetcher.py
│   ├── feature_engineering.py
│   ├── models.py
│   ├── trainer.py
│   ├── predictor.py
│   └── visualization.py
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

## Setup

```bash
cd "c:\\Users\\Dell\\OneDrive\\Desktop\\data science project\\stock-prediction"
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Run CLI

```bash
python main.py --symbol AAPL --years 3 --seq_len 60 --epochs 25 --batch 32
```

## Run dashboard

```bash
streamlit run app.py
```

## Notes

- local `models/` folder is auto-created by training function.
- The model currently predicts close price using engineered indicators. Expand with additional features and backtesting for production.
