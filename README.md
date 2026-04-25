# NEXUS — Industrial WiFi/RF Anomaly Detection System

## Overview

Full-stack AI anomaly detection system for industrial WiFi and RF environments.
Uses an ensemble of 4 ML models to classify and alert on signal anomalies in real-time.

---

## Architecture

```
app.py                   ← Flask server + all ML models + sensor simulator
templates/index.html     ← Full dashboard UI (Chart.js, SSE live alerts)
requirements.txt         ← Python dependencies
```

---

## ML Models (Ensemble)

| Model                | Type         | Purpose                              |
|----------------------|--------------|--------------------------------------|
| Isolation Forest     | Unsupervised | Anomaly detection via isolation trees|
| One-Class SVM        | Unsupervised | Boundary-based novelty detection     |
| Local Outlier Factor | Unsupervised | Density-based anomaly scoring        |
| Random Forest        | Supervised   | Anomaly type classification          |

**Ensemble voting:** A reading is flagged as anomalous when ≥ 2 of the 3 unsupervised
models vote anomaly. The Random Forest then classifies the type.

---

## Anomaly Types Detected

| Type              | Description                                          |
|-------------------|------------------------------------------------------|
| `interference`    | Channel congestion, jamming, co-channel interference |
| `hardware_failure`| NIC/AP failure, cable damage, power instability      |
| `intrusion`       | Rogue AP, deauth attack, unexpected strong signal    |
| `rf_pollution`    | Frequency drift, industrial RF noise, EMI            |

---

## Features Used (12 RF/WiFi metrics)

- `rssi`            — Received Signal Strength Indicator (dBm)
- `snr`             — Signal-to-Noise Ratio (dB)
- `frequency`       — Operating frequency (MHz)
- `channel`         — WiFi channel number
- `packet_loss`     — Packet loss rate (%)
- `latency`         — Round-trip latency (ms)
- `throughput`      — Data throughput (Mbps)
- `interference`    — Interference level (dB)
- `noise_floor`     — Background noise floor (dBm)
- `signal_power`    — Transmit power (dBm)
- `retry_rate`      — Frame retry rate (%)
- `beacon_interval` — Beacon interval (ms)

---

## Installation & Running

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the server
python app.py

# 3. Open browser
http://localhost:5000
```

---

## API Endpoints

| Endpoint                          | Method | Description                            |
|-----------------------------------|--------|----------------------------------------|
| `/`                               | GET    | Dashboard UI                           |
| `/api/status`                     | GET    | System status, model readiness         |
| `/api/readings?n=100&device=ID`   | GET    | Recent sensor readings with predictions|
| `/api/alerts?severity=critical`   | GET    | Alert list (filterable by severity)    |
| `/api/alerts/acknowledge/<id>`    | POST   | Acknowledge an alert                   |
| `/api/inject`                     | POST   | Inject synthetic anomaly for testing   |
| `/api/predict`                    | POST   | Predict on custom feature vector       |
| `/api/stats`                      | GET    | Aggregated stats + training report     |
| `/api/model/info`                 | GET    | Model metadata, feature importances    |
| `/stream/alerts`                  | GET    | SSE stream for real-time alerts        |

---

## Inject Anomaly (Testing)

```bash
# Turn on interference injection
curl -X POST http://localhost:5000/api/inject \
  -H "Content-Type: application/json" \
  -d '{"active": true, "type": "interference"}'

# Available types: interference, hardware_failure, intrusion, rf_pollution

# Turn off
curl -X POST http://localhost:5000/api/inject \
  -H "Content-Type: application/json" \
  -d '{"active": false}'
```

---

## Custom Prediction

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "rssi": -78, "snr": 9, "frequency": 2437, "channel": 6,
    "packet_loss": 18, "latency": 95, "throughput": 14,
    "interference": 62, "noise_floor": -72, "signal_power": 4,
    "retry_rate": 22, "beacon_interval": 100
  }'
```

---

## Alert Severity Levels

| Severity   | Anomaly Score | Action                              |
|------------|---------------|-------------------------------------|
| `normal`   | 0             | No action                           |
| `info`     | 1–49          | Log only                            |
| `warning`  | 50–75         | Notify engineer                     |
| `critical` | 76–100        | Immediate intervention              |

---

## Simulated Devices

- `AP-PROD-01` — WiFi AP, 2.4 GHz, Floor 1
- `AP-PROD-02` — WiFi AP, 5 GHz, Floor 2
- `RF-SENS-01` — RF Sensor, 433 MHz, Assembly
- `RF-SENS-02` — RF Sensor, 868 MHz, Warehouse
- `IOT-GW-01`  — IoT Gateway, 2.4 GHz, Control Room
