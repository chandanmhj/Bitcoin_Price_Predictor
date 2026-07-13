import os
import json
import logging
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from binance.client import Client
import ta
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import joblib

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────────
SYMBOL        = 'BTCUSDT'
INTERVAL      = Client.KLINE_INTERVAL_5MINUTE
LOOKBACK      = '30 day ago UTC'
MODEL_DIR     = './model'
SCALER_PATH   = f'{MODEL_DIR}/scaler.pkl'
MODEL_PATH    = f'{MODEL_DIR}/xgboost_model.json'
FEATURES_PATH = f'{MODEL_DIR}/feature_names.json'

os.makedirs(MODEL_DIR, exist_ok=True)

# ── Fetch Historical Data ────────────────────────────────────────
def fetch_historical_data():
    logger.info(f"Fetching {LOOKBACK} of {SYMBOL} {INTERVAL} klines from Binance...")
    client = Client()
    klines = client.get_historical_klines(SYMBOL, INTERVAL, LOOKBACK)
    df = pd.DataFrame(klines, columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume',
        'close_time', 'quote_volume', 'trades', 'taker_buy_base',
        'taker_buy_quote', 'ignore'
    ])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    for col in ['open', 'high', 'low', 'close', 'volume']:
        df[col] = df[col].astype(float)
    logger.info(f"Fetched {len(df)} candles")
    return df

# ── Feature Engineering ──────────────────────────────────────────
def engineer_features(df):
    logger.info("Engineering features...")

    # Price features
    df['returns']       = df['close'].pct_change()
    df['log_returns']   = np.log(df['close'] / df['close'].shift(1))
    df['price_range']   = (df['high'] - df['low']) / df['close']
    df['close_open']    = (df['close'] - df['open']) / df['open']

    # Volume features
    df['volume_change'] = df['volume'].pct_change()
    df['volume_ma']     = df['volume'].rolling(10).mean()
    df['volume_ratio']  = df['volume'] / df['volume_ma']

    # RSI
    df['rsi'] = ta.momentum.RSIIndicator(
        close=df['close'], window=14
    ).rsi()

    # EMA cross
    df['ema_9']     = ta.trend.EMAIndicator(df['close'], window=9).ema_indicator()
    df['ema_21']    = ta.trend.EMAIndicator(df['close'], window=21).ema_indicator()
    df['ema_cross'] = df['ema_9'] - df['ema_21']

    # MACD
    macd              = ta.trend.MACD(df['close'])
    df['macd']        = macd.macd()
    df['macd_signal'] = macd.macd_signal()
    df['macd_hist']   = macd.macd_diff()

    # Bollinger Bands
    bb                = ta.volatility.BollingerBands(df['close'], window=20)
    df['bb_upper']    = bb.bollinger_hband()
    df['bb_lower']    = bb.bollinger_lband()
    df['bb_width']    = (df['bb_upper'] - df['bb_lower']) / df['close']
    df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])

    # Volatility
    df['volatility'] = df['returns'].rolling(20).std()

    # ATR
    df['atr'] = ta.volatility.AverageTrueRange(
        high=df['high'], low=df['low'], close=df['close'], window=14
    ).average_true_range()

    # Z-Score
    rolling_mean = df['close'].rolling(12).mean()
    rolling_std  = df['close'].rolling(12).std()
    df['zscore'] = (df['close'] - rolling_mean) / rolling_std

    # Lag features
    for lag in [1, 2, 3, 5]:
        df[f'returns_lag_{lag}'] = df['returns'].shift(lag)
        df[f'volume_lag_{lag}']  = df['volume_change'].shift(lag)

    # Target — 1 if next candle closes higher, 0 if lower
    df['target'] = (df['close'].shift(-1) > df['close']).astype(int)

    df.dropna(inplace=True)
    logger.info(f"Feature engineering complete. Shape: {df.shape}")
    return df

# ── Train Model ──────────────────────────────────────────────────
def train_model(df):
    feature_cols = [
        'returns', 'log_returns', 'price_range', 'close_open',
        'volume_change', 'volume_ratio',
        'rsi', 'ema_cross', 'macd', 'macd_signal', 'macd_hist',
        'bb_width', 'bb_position',
        'volatility', 'atr', 'zscore',
        'returns_lag_1', 'returns_lag_2', 'returns_lag_3', 'returns_lag_5',
        'volume_lag_1', 'volume_lag_2', 'volume_lag_3', 'volume_lag_5'
    ]

    X = df[feature_cols]
    y = df['target']

    # Time-series safe split — no shuffle
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    logger.info(f"Training on {len(X_train)} samples, testing on {len(X_test)} samples...")

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50
    )

    y_pred   = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    logger.info(f"\nAccuracy: {accuracy:.4f}")
    logger.info(f"\n{classification_report(y_test, y_pred, target_names=['Down', 'Up'])}")

    model.save_model(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    with open(FEATURES_PATH, 'w') as f:
        json.dump(feature_cols, f)

    logger.info(f"Model saved    → {MODEL_PATH}")
    logger.info(f"Scaler saved   → {SCALER_PATH}")
    logger.info(f"Features saved → {FEATURES_PATH}")

    return model, scaler, feature_cols, accuracy

# ── Main ─────────────────────────────────────────────────────────
if __name__ == '__main__':
    logger.info("Starting SentinelStream Model Training...")
    df = fetch_historical_data()
    df = engineer_features(df)
    model, scaler, features, accuracy = train_model(df)
    logger.info(f"Training complete! Accuracy: {accuracy:.4f}")
    logger.info("Model ready for live predictions in stream_processor.py")