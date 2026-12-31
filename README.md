<h1 align="center">Bitcoin Price Predictor</h1>

Follow Bitcoin market data from Binance through Kafka and Spark to a price prediction model.

<p align="center">
  Live Bitcoin prices from Binance, streamed through Kafka, processed in Spark, and shown on a Streamlit dashboard with a price prediction.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Apache%20Kafka-231F20?logo=apachekafka&logoColor=white" alt="Apache Kafka">
  <img src="https://img.shields.io/badge/Apache%20Spark-E25A1C?logo=apachespark&logoColor=white" alt="Apache Spark">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Binance%20API-F0B90B?logo=binance&logoColor=black" alt="Binance API">
</p>

<!-- Add a screenshot of the dashboard here:
<p align="center"><img src="./assets/dashboard.png" alt="Dashboard" width="800"></p>
-->

> [!NOTE]
> This is a learning project. Predictions are not financial advice.

## Contents

- [About](#about)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Tech stack](#tech-stack)
- [Running it locally](#running-it-locally)
- [Author](#author)

## About

I built this to learn how a real-time data pipeline fits together, from a raw WebSocket stream to something you can actually look at. Every price update from Binance goes through the whole chain: Kafka, Spark, a prediction model, and a dashboard.

## How it works

```mermaid
flowchart LR
    A[Binance WebSocket] --> B[Producer]
    B --> C[(Kafka)]
    C --> D[Spark]
    D --> E[ML model]
    E --> F[Backend]
    F --> G[Streamlit dashboard]
```

1. A producer connects to the Binance WebSocket and publishes each price update to a Kafka topic.
2. Spark reads the stream from Kafka and processes it.
3. The model in `ml/` predicts the next price.
4. The backend passes the results to the dashboard.
5. The Streamlit dashboard shows the live price and the prediction.

## Project structure

| Folder | What it holds |
| :--- | :--- |
| [`producers/`](./producers) | Connects to the Binance WebSocket and publishes prices to Kafka |
| [`kafka/`](./kafka) | Kafka setup |
| [`spark/`](./spark) | Spark code that processes the stream |
| [`ml/`](./ml) | The price prediction model |
| [`backend/`](./backend) | Connects the pipeline to the dashboard |
| [`dashboard/`](./dashboard) | Streamlit app |

## Tech stack

| Part | Tool |
| :--- | :--- |
| Data source | Binance WebSocket API |
| Streaming | Apache Kafka |
| Processing | Apache Spark |
| Dashboard | Streamlit |
| Language | Python |

## Running it locally

**Prerequisites:** Python 3.9+, Java (needed by Spark), Kafka and Spark installed.

```bash
git clone https://github.com/chandanmhj/bitcoin_price_predictor.git
cd bitcoin_price_predictor
```

<details>
<summary><b>Step-by-step</b></summary>

<br>

Run each step in its own terminal, in this order.

**1. Start Kafka**

```bash
# start Zookeeper and Kafka, then create the topic
```

**2. Start the producer**

```bash
python producers/<producer_file>.py
```

**3. Start the Spark job**

```bash
spark-submit spark/<spark_file>.py
```

**4. Start the dashboard**

```bash
streamlit run dashboard/<app_file>.py
```

</details>

> [!TIP]
> If the dashboard is empty, check that the producer is running and that the Kafka topic name is the same in the producer and the Spark job.

> [!WARNING]
> Crypto prices are very hard to predict. A model that looks good on past data can still be wrong on live data.

## Author

**Chandan MHJ**

[![GitHub](https://img.shields.io/badge/GitHub-chandanmhj-181717?logo=github&logoColor=white)](https://github.com/chandanmhj)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-chandanmhj-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/chandanmhj)
[![Website](https://img.shields.io/badge/Website-chandanmhj.in-000000?logo=googlechrome&logoColor=white)](https://chandanmhj.in)
