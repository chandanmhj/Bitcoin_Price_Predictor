import json
import time
import logging
import os
import requests
from datetime import datetime
from kafka import KafkaProducer
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

KAFKA_BROKER = os.getenv('KAFKA_BROKER', '127.0.0.1:9092')
KAFKA_TOPIC  = os.getenv('NEWS_TOPIC', 'crypto-news')
NEWSAPI_KEY  = os.getenv('NEWSAPI_KEY')
NEWSAPI_URL  = 'https://newsapi.org/v2/everything'

producer = KafkaProducer(
    bootstrap_servers=KAFKA_BROKER,
    value_serializer=lambda v: json.dumps(v).encode('utf-8'),
    acks='all',
    retries=3
)

def fetch_news():
    try:
        params = {
            'q':        'bitcoin AND (price OR market OR crypto OR BTC)',
            'language': 'en',
            'sortBy':   'publishedAt',
            'pageSize': 100,
            'apiKey':   NEWSAPI_KEY
        }
        response = requests.get(NEWSAPI_URL, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        articles = data.get('articles', [])
        logger.info(f"Fetched {len(articles)} articles")
        return articles
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to fetch news: {e}")
        return []

def process_and_send(articles):
    if not articles:
        logger.warning("No articles to send")
        return
    for article in articles:
        try:
            news_item = {
                'title':     article.get('title', ''),
                'source':    article.get('source', {}).get('name', 'unknown'),
                'url':       article.get('url', ''),
                'published': article.get('publishedAt', ''),
                'timestamp': datetime.utcnow().isoformat(),
                'content':   article.get('description', '')
            }
            producer.send(KAFKA_TOPIC, value=news_item)
            logger.info(f"News sent → {news_item['title'][:60]}...")
        except Exception as e:
            logger.error(f"Error sending article: {e}")

if __name__ == '__main__':
    logger.info("Starting News Producer — continuous mode...")
    logger.info(f"Kafka: {KAFKA_BROKER} → {KAFKA_TOPIC}")

    cycle = 0
    while True:
        cycle += 1
        logger.info(f"─── Cycle {cycle} ───")
        try:
            articles = fetch_news()
            process_and_send(articles)
        except Exception as e:
            logger.error(f"Cycle {cycle} error: {e}")
        # Small delay to respect NewsAPI rate limit (5 req/sec)
        # We fetch 100 articles per request so 30s is plenty
        time.sleep(30)