require('dotenv').config({ path: '../.env' });
const express    = require('express');
const http       = require('http');
const { Server } = require('socket.io');
const { Kafka }  = require('kafkajs');

const app    = express();
const server = http.createServer(app);
const io     = new Server(server, {
    cors: {
        origin: 'http://localhost:3000',
        methods: ['GET', 'POST']
    }
});

// ── Config ───────────────────────────────────────────────────────
const PORT          = process.env.BACKEND_PORT || 4000;
const KAFKA_BROKER  = process.env.KAFKA_BROKER  || '127.0.0.1:9092';
const RESULTS_TOPIC = process.env.RESULTS_TOPIC || 'crypto-results';

// ── In-memory state ──────────────────────────────────────────────
let latestPrice     = null;
let latestSentiment = null;
let priceHistory    = [];
let alerts          = [];

// ── Kafka Consumer ───────────────────────────────────────────────
const kafka    = new Kafka({
    clientId: 'sentinelstream-backend',
    brokers:  [KAFKA_BROKER]
});
const consumer = kafka.consumer({ groupId: 'sentinelstream-backend-group' });

async function startKafkaConsumer() {
    await consumer.connect();
    console.log('✅ Kafka consumer connected');

    await consumer.subscribe({
        topic:         RESULTS_TOPIC,
        fromBeginning: false
    });

    await consumer.run({
        eachMessage: async ({ message }) => {
            try {
                const data = JSON.parse(message.value.toString());

                if (data.type === 'price') {
                    latestPrice = data;

                    priceHistory.push({
                        time:   data.timestamp,
                        price:  data.avg_price,
                        zscore: data.zscore
                    });
                    if (priceHistory.length > 100) priceHistory.shift();

                    io.emit('price_update', {
                        price:             data.avg_price,
                        zscore:            data.zscore,
                        anomaly:           data.anomaly,
                        anomalyType:       data.anomaly_type,
                        volume:            data.total_volume,
                        timestamp:         data.timestamp,
                        history:           priceHistory,
                        prediction:        data.prediction,
                        confidence:        data.confidence,
                        probaUp:           data.proba_up,
                        probaDown:         data.proba_down,
                        sentimentAdjusted: data.sentiment_adjusted
                    });

                    if (data.anomaly) {
                        const alert = {
                            type:      data.anomaly_type,
                            price:     data.avg_price,
                            zscore:    data.zscore,
                            timestamp: data.timestamp,
                            message:   data.anomaly_type === 'pump'
                                ? `🚀 PUMP detected! Price: $${data.avg_price.toFixed(2)} | Z-Score: ${data.zscore.toFixed(3)}`
                                : `💥 FLASH CRASH detected! Price: $${data.avg_price.toFixed(2)} | Z-Score: ${data.zscore.toFixed(3)}`
                        };
                        alerts.unshift(alert);
                        if (alerts.length > 20) alerts.pop();
                        io.emit('anomaly_alert', alert);
                        console.log(`⚠️  Anomaly: ${alert.message}`);
                    }

                } else if (data.type === 'sentiment') {
                    latestSentiment = data;
                    io.emit('sentiment_update', {
                        label:     data.label,
                        score:     data.sentiment,
                        title:     data.title,
                        timestamp: data.timestamp
                    });
                    console.log(`📰 Sentiment: ${data.label.toUpperCase()} (${data.sentiment.toFixed(3)}) — ${data.title?.slice(0, 50)}...`);
                }

            } catch (err) {
                console.error('Error processing message:', err);
            }
        }
    });
}

// ── REST Endpoints ───────────────────────────────────────────────
app.use(require('cors')());
app.use(express.json());

app.get('/health', (req, res) => {
    res.json({ status: 'ok', timestamp: new Date().toISOString() });
});

app.get('/state', (req, res) => {
    res.json({ latestPrice, latestSentiment, priceHistory, alerts });
});

// ── Socket.io ────────────────────────────────────────────────────
io.on('connection', (socket) => {
    console.log(`🔌 Client connected: ${socket.id}`);
    socket.emit('initial_state', {
        latestPrice,
        latestSentiment,
        priceHistory,
        alerts
    });
    socket.on('disconnect', () => {
        console.log(`❌ Client disconnected: ${socket.id}`);
    });
});

// ── Start ────────────────────────────────────────────────────────
async function start() {
    try {
        await startKafkaConsumer();
        server.listen(PORT, () => {
            console.log(`🚀 SentinelStream backend running on http://localhost:${PORT}`);
            console.log(`📡 Listening to Kafka topic: ${RESULTS_TOPIC}`);
        });
    } catch (err) {
        console.error('Failed to start server:', err);
        process.exit(1);
    }
}

start();