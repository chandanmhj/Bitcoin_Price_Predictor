import json
import logging
import os
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# ── Set Java & Hadoop BEFORE Spark imports ───────────────────────
os.environ['JAVA_HOME']   = os.getenv('JAVA_HOME', r'C:\Program Files\Java\JDK-21~1.11')
os.environ['HADOOP_HOME'] = os.getenv('HADOOP_HOME', r'C:\hadoop')
os.environ['PATH']        = (
    os.environ['JAVA_HOME'] + r'\bin;' +
    os.environ['HADOOP_HOME'] + r'\bin;' +
    os.environ.get('PATH', '')
)

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    from_json, col, window, avg, stddev,
    to_timestamp, sum as spark_sum
)
from pyspark.sql.types import (
    StructType, StructField, StringType,
    FloatType, LongType, BooleanType
)
from kafka import KafkaProducer
from transformers import pipeline

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────────
KAFKA_BROKER     = os.getenv('KAFKA_BROKER',    '127.0.0.1:9092')
PRICE_TOPIC      = os.getenv('PRICE_TOPIC',     'crypto-prices')
NEWS_TOPIC       = os.getenv('NEWS_TOPIC',      'crypto-news')
RESULTS_TOPIC    = os.getenv('RESULTS_TOPIC',   'crypto-results')
ZSCORE_THRESHOLD = float(os.getenv('ZSCORE_THRESHOLD', 3.0))
WINDOW_DURATION  = os.getenv('WINDOW_DURATION', '60')
SLIDE_DURATION   = os.getenv('SLIDE_DURATION',  '5')
CHECKPOINT_DIR   = os.getenv('CHECKPOINT_DIR',  './checkpoints')
MODEL_DIR        = '../ml/model'

# ── Load XGBoost Model ───────────────────────────────────────────
logger.info("Loading XGBoost model...")
xgb_model = xgb.XGBClassifier()
xgb_model.load_model(f'{MODEL_DIR}/xgboost_model.json')
scaler = joblib.load(f'{MODEL_DIR}/scaler.pkl')
logger.info("XGBoost model loaded ✅")

# ── Schemas ──────────────────────────────────────────────────────
price_schema = StructType([
    StructField('symbol',                StringType(),  True),
    StructField('price',                 FloatType(),   True),
    StructField('quantity',              FloatType(),   True),
    StructField('trade_time',            LongType(),    True),
    StructField('timestamp',             StringType(),  True),
    StructField('is_buyer_market_maker', BooleanType(), True),
])

news_schema = StructType([
    StructField('title',     StringType(), True),
    StructField('source',    StringType(), True),
    StructField('url',       StringType(), True),
    StructField('published', StringType(), True),
    StructField('timestamp', StringType(), True),
    StructField('content',   StringType(), True),
])

# ── FinBERT ──────────────────────────────────────────────────────
logger.info("Loading FinBERT model...")
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="ProsusAI/finbert",
    tokenizer="ProsusAI/finbert"
)
logger.info("FinBERT loaded ✅")

# Shared sentiment state
latest_sentiment = {'score': 0.0, 'label': 'neutral'}

def analyze_sentiment(text):
    try:
        if not text or len(text.strip()) == 0:
            return 0.0
        result = sentiment_pipeline(text[:512])[0]
        label  = result['label'].lower()
        score  = result['score']
        if label == 'positive':
            return float(score)
        elif label == 'negative':
            return float(-score)
        else:
            return 0.0
    except Exception as e:
        logger.error(f"FinBERT error: {e}")
        return 0.0

# ── XGBoost Prediction ───────────────────────────────────────────
def predict_price_direction(features: dict) -> dict:
    try:
        avg_price     = features.get('avg_price', 0)
        std_price     = features.get('std_price', 1) or 1
        zscore        = features.get('zscore', 0)
        returns       = features.get('returns', 0)
        volume_change = features.get('volume_change', 0)
        volume_ratio  = features.get('volume_ratio', 1)
        sentiment     = latest_sentiment.get('score', 0.0)

        log_returns  = np.log1p(abs(returns)) * np.sign(returns) if returns else 0
        price_range  = std_price / avg_price if avg_price else 0
        close_open   = returns
        rsi          = max(0, min(100, 50 + (zscore * 10)))
        ema_cross    = zscore * std_price
        macd         = returns * 100
        macd_signal  = macd * 0.9
        macd_hist    = macd - macd_signal
        bb_width     = (std_price * 2) / avg_price if avg_price else 0
        bb_position  = max(0, min(1, 0.5 + (zscore * 0.1)))
        volatility   = std_price / avg_price if avg_price else 0
        atr          = std_price * 1.5

        feature_names = [
            'returns', 'log_returns', 'price_range', 'close_open',
            'volume_change', 'volume_ratio',
            'rsi', 'ema_cross', 'macd', 'macd_signal', 'macd_hist',
            'bb_width', 'bb_position',
            'volatility', 'atr', 'zscore',
            'returns_lag_1', 'returns_lag_2', 'returns_lag_3', 'returns_lag_5',
            'volume_lag_1', 'volume_lag_2', 'volume_lag_3', 'volume_lag_5'
        ]

        feature_vector = [
            returns, log_returns, price_range, close_open,
            volume_change, volume_ratio,
            rsi, ema_cross, macd, macd_signal, macd_hist,
            bb_width, bb_position,
            volatility, atr, zscore,
            returns, returns * 0.9, returns * 0.8, returns * 0.6,
            volume_change, volume_change * 0.9,
            volume_change * 0.8, volume_change * 0.6
        ]

        X          = pd.DataFrame([feature_vector], columns=feature_names)
        X_scaled   = scaler.transform(X)
        proba      = xgb_model.predict_proba(X_scaled)[0]
        confidence = float(max(proba))

        sentiment_bias = sentiment * 0.1
        adjusted_proba = float(proba[1]) + sentiment_bias
        final_pred     = 1 if adjusted_proba > 0.5 else 0

        return {
            'prediction':        'UP' if final_pred == 1 else 'DOWN',
            'confidence':        round(confidence, 4),
            'proba_up':          round(float(proba[1]), 4),
            'proba_down':        round(float(proba[0]), 4),
            'sentiment_adjusted':round(adjusted_proba, 4)
        }
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return {
            'prediction':        'UNKNOWN',
            'confidence':        0.0,
            'proba_up':          0.5,
            'proba_down':        0.5,
            'sentiment_adjusted':0.5
        }

# ── Result Producer ──────────────────────────────────────────────
logger.info("Connecting to Kafka...")
result_producer = KafkaProducer(
    bootstrap_servers=KAFKA_BROKER,
    value_serializer=lambda v: json.dumps(v).encode('utf-8'),
    acks='all',
    retries=3
)
logger.info("Kafka producer connected ✅")

def send_result(row, prediction):
    result = {
        'type':               'price',
        'symbol':             row['symbol'],
        'avg_price':          row['avg_price'],
        'zscore':             row['zscore'],
        'anomaly':            row['anomaly'],
        'anomaly_type':       row['anomaly_type'],
        'total_volume':       row['total_volume'],
        'window_start':       str(row['window_start']),
        'window_end':         str(row['window_end']),
        'prediction':         prediction['prediction'],
        'confidence':         prediction['confidence'],
        'proba_up':           prediction['proba_up'],
        'proba_down':         prediction['proba_down'],
        'sentiment_adjusted': prediction['sentiment_adjusted'],
        'timestamp':          datetime.utcnow().isoformat()
    }
    result_producer.send(RESULTS_TOPIC, value=result)
    logger.info(
        f"Result → Price: ${result['avg_price']:.2f} | "
        f"Z-Score: {result['zscore']:.3f} | "
        f"Prediction: {result['prediction']} ({result['confidence']*100:.1f}%) | "
        f"Anomaly: {result['anomaly_type']}"
    )

def send_sentiment_result(title, score):
    try:
        latest_sentiment['score'] = score
        latest_sentiment['label'] = (
            'bullish' if score > 0.1 else
            'bearish' if score < -0.1 else
            'neutral'
        )
        result = {
            'type':      'sentiment',
            'title':     title,
            'sentiment': score,
            'label':     latest_sentiment['label'],
            'timestamp': datetime.utcnow().isoformat()
        }
        result_producer.send(RESULTS_TOPIC, value=result)
        logger.info(
            f"Sentiment → {result['label'].upper()} "
            f"({score:.3f}): {title[:50]}..."
        )
    except Exception as e:
        logger.error(f"Error sending sentiment: {e}")

# ── Spark Session ────────────────────────────────────────────────
def create_spark_session():
    return (
        SparkSession.builder
        .appName("SentinelStream")
        .config("spark.jars.packages",
                "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.streaming.checkpointLocation", CHECKPOINT_DIR)
        .getOrCreate()
    )

# ── Price Stream ─────────────────────────────────────────────────
def process_price_stream(spark):
    raw = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BROKER)
        .option("subscribe", PRICE_TOPIC)
        .option("startingOffsets", "latest")
        .option("failOnDataLoss", "false")
        .load()
    )

    prices = (
        raw.select(
            from_json(col("value").cast("string"), price_schema).alias("data")
        )
        .select("data.*")
        .withColumn("event_time", to_timestamp(col("timestamp")))
    )

    windowed = (
        prices
        .withWatermark("event_time", "10 seconds")
        .groupBy(
            window(col("event_time"), f"{WINDOW_DURATION} seconds", f"{SLIDE_DURATION} seconds"),
            col("symbol")
        )
        .agg(
            avg("price").alias("avg_price"),
            stddev("price").alias("std_price"),
            avg("quantity").alias("total_volume"),
            spark_sum("quantity").alias("total_qty")
        )
    )

    price_history = []

    def process_price_batch(df, epoch_id):
        try:
            rows = df.collect()
            for row in rows:
                avg_p  = row['avg_price'] or 0.0
                std_p  = row['std_price'] or 0.0
                zscore = 0.0

                anomaly      = abs(zscore) > ZSCORE_THRESHOLD
                anomaly_type = 'none'
                if anomaly:
                    anomaly_type = 'flash_crash' if zscore < -ZSCORE_THRESHOLD else 'pump'

                returns       = 0.0
                volume_change = 0.0
                volume_ratio  = 1.0
                if len(price_history) > 0:
                    prev_price    = price_history[-1]['price']
                    prev_volume   = price_history[-1]['volume']
                    returns       = (avg_p - prev_price) / prev_price if prev_price else 0.0
                    volume_change = ((row['total_volume'] or 0) - prev_volume) / prev_volume if prev_volume else 0.0
                    avg_vol       = sum(h['volume'] for h in price_history[-10:]) / len(price_history[-10:])
                    volume_ratio  = (row['total_volume'] or 0) / avg_vol if avg_vol else 1.0

                price_history.append({
                    'price':  avg_p,
                    'volume': row['total_volume'] or 0.0
                })
                if len(price_history) > 50:
                    price_history.pop(0)

                features = {
                    'avg_price':     avg_p,
                    'std_price':     std_p,
                    'total_volume':  row['total_volume'] or 0.0,
                    'zscore':        zscore,
                    'returns':       returns,
                    'volume_change': volume_change,
                    'volume_ratio':  volume_ratio,
                }

                prediction = predict_price_direction(features)

                send_result({
                    'symbol':       row['symbol'],
                    'avg_price':    avg_p,
                    'zscore':       zscore,
                    'anomaly':      anomaly,
                    'anomaly_type': anomaly_type,
                    'total_volume': row['total_volume'] or 0.0,
                    'window_start': row['window']['start'],
                    'window_end':   row['window']['end'],
                }, prediction)
        except Exception as e:
            logger.error(f"Price batch error: {e}")

    return (
        windowed.writeStream
        .foreachBatch(process_price_batch)
        .outputMode("update")
        .trigger(processingTime="5 seconds")
        .start()
    )

# ── News Stream ──────────────────────────────────────────────────
def process_news_stream(spark):
    raw = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BROKER)
        .option("subscribe", NEWS_TOPIC)
        .option("startingOffsets", "earliest")
        .option("failOnDataLoss", "false")
        .load()
    )

    # NO UDF — plain JSON parse only, FinBERT runs in foreachBatch
    news = (
        raw.select(
            from_json(col("value").cast("string"), news_schema).alias("data")
        )
        .select("data.*")
    )

    def process_news_batch(df, epoch_id):
        try:
            rows = df.collect()
            if not rows:
                return
            logger.info(f"Processing {len(rows)} news articles in batch {epoch_id}")
            for row in rows:
                try:
                    title = row['title'] or ''
                    if not title.strip():
                        continue
                    # FinBERT runs directly in Python — no Spark UDF worker
                    score = analyze_sentiment(title)
                    send_sentiment_result(title, score)
                except Exception as e:
                    logger.error(f"Error on article: {e}")
        except Exception as e:
            logger.error(f"News batch error: {e}")

    return (
        news.writeStream
        .foreachBatch(process_news_batch)
        .outputMode("append")
        .trigger(processingTime="15 seconds")
        .start()
    )

# ── Main ─────────────────────────────────────────────────────────
if __name__ == '__main__':
    import threading

    logger.info("Starting SentinelStream Spark Processor...")
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")
    logger.info("Spark session created ✅")

    price_query = process_price_stream(spark)
    news_query  = process_news_stream(spark)

    logger.info("Both streams running ✅ Waiting for data...")

    def await_query(query, name):
        try:
            query.awaitTermination()
        except Exception as e:
            logger.error(f"{name} stream error: {e}")

    price_thread = threading.Thread(target=await_query, args=(price_query, "price"), daemon=True)
    news_thread  = threading.Thread(target=await_query, args=(news_query,  "news"),  daemon=True)

    price_thread.start()
    news_thread.start()

    price_thread.join()
    news_thread.join()