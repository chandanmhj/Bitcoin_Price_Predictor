import json
import time
import logging
import os
from datetime import datetime
from kafka import KafkaProducer
import websocket
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

KAFKA_BROKER    = os.getenv('KAFKA_BROKER', '127.0.0.1:9092')
KAFKA_TOPIC     = os.getenv('PRICE_TOPIC', 'crypto-prices')
BINANCE_WS_URL  = os.getenv('BINANCE_WS_URL', 'wss://stream.binance.com:9443/ws/btcusdt@trade')

producer = KafkaProducer(
    bootstrap_servers=KAFKA_BROKER,
    value_serializer=lambda v: json.dumps(v).encode('utf-8'),
    acks='all',
    retries=3
)

def on_message(ws, message):
    try:
        data  = json.loads(message)
        trade = {
            'symbol':                data['s'],
            'price':                 float(data['p']),
            'quantity':              float(data['q']),
            'trade_time':            data['T'],
            'timestamp':             datetime.utcnow().isoformat(),
            'is_buyer_market_maker': data['m']
        }
        producer.send(KAFKA_TOPIC, value=trade)
        logger.info(f"Trade sent → Price: {trade['price']} | Qty: {trade['quantity']}")
    except Exception as e:
        logger.error(f"Error processing message: {e}")

def on_error(ws, error):
    logger.error(f"WebSocket error: {error}")

def on_close(ws, close_status_code, close_msg):
    logger.warning("WebSocket closed — reconnecting in 5s...")
    time.sleep(5)
    start()

def on_open(ws):
    logger.info("Connected to Binance WebSocket stream ✅")

def start():
    ws = websocket.WebSocketApp(
        BINANCE_WS_URL,
        on_open=on_open,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close
    )
    ws.run_forever()

if __name__ == '__main__':
    logger.info("Starting Price Producer...")
    start()