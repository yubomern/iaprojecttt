"""
Industrial Anomaly Detection System
WiFi + RF Signal Analysis with ML Classification & Alerts
"""

from flask import Flask, render_template, jsonify, request, Response
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import json
import time
import threading
import queue
import random
import datetime
import os
import joblib

app = Flask(__name__)

# ─── Global State ─────────────────────────────────────────────────────────────
alert_queue = queue.Queue()
sensor_data_store = []
alert_store = []
model_trained = False
STORE_MAX = 500

# ─── Models ───────────────────────────────────────────────────────────────────
class AnomalyDetectionSystem:
    def __init__(self):
        self.scaler = StandardScaler()
        self.isolation_forest = IsolationForest(
            n_estimators=150,
            contamination=0.08,
            random_state=42,
            max_features=1.0
        )
        self.ocsvm = OneClassSVM(kernel='rbf', nu=0.08, gamma='scale')
        self.lof = LocalOutlierFactor(n_neighbors=20, contamination=0.08, novelty=True)
        self.rf_classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            random_state=42,
            class_weight='balanced'
        )
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        self.feature_names = [
            'rssi', 'snr', 'frequency', 'channel',
            'packet_loss', 'latency', 'throughput',
            'interference', 'noise_floor', 'signal_power',
            'retry_rate', 'beacon_interval'
        ]

    def generate_training_data(self, n_samples=3000):
        """Simulate realistic WiFi/RF industrial sensor data"""
        np.random.seed(42)
        data = []
        labels = []
        anomaly_types = []

        # Normal operation (70%)
        n_normal = int(n_samples * 0.70)
        for _ in range(n_normal):
            data.append({
                'rssi': np.random.normal(-55, 5),
                'snr': np.random.normal(30, 4),
                'frequency': np.random.choice([2412, 2437, 2462, 5180, 5200, 5220]) + np.random.normal(0, 0.5),
                'channel': np.random.choice([1, 6, 11, 36, 40, 44]),
                'packet_loss': np.random.exponential(0.5),
                'latency': np.random.normal(12, 3),
                'throughput': np.random.normal(85, 10),
                'interference': np.random.normal(10, 3),
                'noise_floor': np.random.normal(-95, 3),
                'signal_power': np.random.normal(20, 4),
                'retry_rate': np.random.exponential(1),
                'beacon_interval': np.random.normal(100, 5),
            })
            labels.append('normal')
            anomaly_types.append('none')

        # Anomaly 1: Interference Attack (10%)
        n_interference = int(n_samples * 0.10)
        for _ in range(n_interference):
            data.append({
                'rssi': np.random.normal(-75, 8),
                'snr': np.random.normal(10, 5),
                'frequency': np.random.choice([2412, 2437, 2462]) + np.random.normal(0, 2),
                'channel': np.random.choice([1, 6, 11]),
                'packet_loss': np.random.exponential(15) + 10,
                'latency': np.random.normal(80, 20),
                'throughput': np.random.normal(20, 10),
                'interference': np.random.normal(60, 10),
                'noise_floor': np.random.normal(-70, 5),
                'signal_power': np.random.normal(5, 3),
                'retry_rate': np.random.exponential(20) + 15,
                'beacon_interval': np.random.normal(100, 2),
            })
            labels.append('anomaly')
            anomaly_types.append('interference')

        # Anomaly 2: Hardware Failure (8%)
        n_failure = int(n_samples * 0.08)
        for _ in range(n_failure):
            data.append({
                'rssi': np.random.normal(-90, 10),
                'snr': np.random.normal(5, 3),
                'frequency': np.random.choice([2412, 2437, 2462, 5180]) + np.random.normal(0, 5),
                'channel': np.random.choice([1, 6, 11, 36]),
                'packet_loss': np.random.exponential(25) + 20,
                'latency': np.random.normal(200, 50),
                'throughput': np.random.normal(5, 3),
                'interference': np.random.normal(20, 5),
                'noise_floor': np.random.normal(-88, 4),
                'signal_power': np.random.normal(2, 2),
                'retry_rate': np.random.exponential(30) + 25,
                'beacon_interval': np.random.normal(110, 15),
            })
            labels.append('anomaly')
            anomaly_types.append('hardware_failure')

        # Anomaly 3: Security Intrusion / Rogue AP (7%)
        n_intrusion = int(n_samples * 0.07)
        for _ in range(n_intrusion):
            data.append({
                'rssi': np.random.normal(-45, 3),
                'snr': np.random.normal(40, 5),
                'frequency': np.random.uniform(2400, 2500),
                'channel': np.random.randint(1, 14),
                'packet_loss': np.random.exponential(3),
                'latency': np.random.normal(5, 2),
                'throughput': np.random.normal(95, 5),
                'interference': np.random.normal(35, 5),
                'noise_floor': np.random.normal(-92, 3),
                'signal_power': np.random.normal(35, 5),
                'retry_rate': np.random.exponential(0.5),
                'beacon_interval': np.random.normal(50, 10),
            })
            labels.append('anomaly')
            anomaly_types.append('intrusion')

        # Anomaly 4: Frequency Drift / RF Pollution (5%)
        n_drift = int(n_samples * 0.05)
        for _ in range(n_drift):
            data.append({
                'rssi': np.random.normal(-65, 15),
                'snr': np.random.normal(18, 8),
                'frequency': np.random.uniform(2400, 5900),
                'channel': np.random.randint(1, 50),
                'packet_loss': np.random.exponential(8),
                'latency': np.random.normal(40, 15),
                'throughput': np.random.normal(45, 20),
                'interference': np.random.normal(45, 15),
                'noise_floor': np.random.normal(-80, 8),
                'signal_power': np.random.normal(12, 6),
                'retry_rate': np.random.exponential(8),
                'beacon_interval': np.random.normal(100, 30),
            })
            labels.append('anomaly')
            anomaly_types.append('rf_pollution')

        df = pd.DataFrame(data)
        return df, labels, anomaly_types

    def train(self):
        """Train all models on generated data"""
        print("[AI] Generating training data...")
        df, labels, anomaly_types = self.generate_training_data(3000)

        X = df[self.feature_names].values
        X_scaled = self.scaler.fit_transform(X)

        # Train unsupervised models on normal data only
        X_normal = X_scaled[np.array(labels) == 'normal']
        print(f"[AI] Training Isolation Forest on {len(X_normal)} normal samples...")
        self.isolation_forest.fit(X_normal)

        print("[AI] Training One-Class SVM...")
        self.ocsvm.fit(X_normal)

        print("[AI] Training Local Outlier Factor...")
        self.lof.fit(X_normal)

        # Train supervised classifier on all labeled data
        print("[AI] Training Random Forest classifier...")
        y_encoded = self.label_encoder.fit_transform(anomaly_types)
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        self.rf_classifier.fit(X_train, y_train)

        # Evaluate
        y_pred = self.rf_classifier.predict(X_test)
        report = classification_report(
            y_test, y_pred,
            target_names=self.label_encoder.classes_,
            output_dict=True
        )
        print("[AI] Training complete!")
        self.is_trained = True
        return report

    def predict(self, features: dict):
        """Run ensemble prediction on a single sample"""
        if not self.is_trained:
            return None

        X = np.array([[features[f] for f in self.feature_names]])
        X_scaled = self.scaler.transform(X)

        # Ensemble voting
        if_score = self.isolation_forest.score_samples(X_scaled)[0]
        if_pred = self.isolation_forest.predict(X_scaled)[0]  # 1=normal, -1=anomaly

        ocsvm_pred = self.ocsvm.predict(X_scaled)[0]
        ocsvm_score = self.ocsvm.score_samples(X_scaled)[0]

        lof_pred = self.lof.predict(X_scaled)[0]
        lof_score = self.lof.score_samples(X_scaled)[0]

        # Majority vote: -1 = anomaly
        votes = [if_pred, ocsvm_pred, lof_pred]
        is_anomaly = votes.count(-1) >= 2

        # RF classification for anomaly type
        rf_pred = self.rf_classifier.predict(X_scaled)[0]
        rf_proba = self.rf_classifier.predict_proba(X_scaled)[0]
        anomaly_type = self.label_encoder.inverse_transform([rf_pred])[0]
        confidence = float(np.max(rf_proba))

        # Normalized anomaly score (0–100)
        anomaly_score = max(0, min(100, int((-if_score + 0.3) * 180)))

        # Determine severity
        if not is_anomaly:
            severity = 'normal'
        elif anomaly_score > 75:
            severity = 'critical'
        elif anomaly_score > 50:
            severity = 'warning'
        else:
            severity = 'info'

        return {
            'is_anomaly': bool(is_anomaly),
            'anomaly_type': anomaly_type if is_anomaly else 'none',
            'severity': severity,
            'anomaly_score': anomaly_score,
            'confidence': round(confidence * 100, 1),
            'if_score': round(float(if_score), 4),
            'ocsvm_score': round(float(ocsvm_score), 4),
            'lof_score': round(float(lof_score), 4),
            'votes': {'isolation_forest': int(if_pred), 'ocsvm': int(ocsvm_pred), 'lof': int(lof_pred)},
            'feature_importances': dict(zip(
                self.feature_names,
                [round(float(v), 4) for v in self.rf_classifier.feature_importances_]
            ))
        }


# ─── Sensor Simulator ─────────────────────────────────────────────────────────
class SensorSimulator:
    """Simulates real-time WiFi/RF industrial sensor readings"""

    DEVICES = [
        {'id': 'AP-PROD-01', 'type': 'wifi_ap',    'band': '2.4GHz', 'location': 'Floor 1'},
        {'id': 'AP-PROD-02', 'type': 'wifi_ap',    'band': '5GHz',   'location': 'Floor 2'},
        {'id': 'RF-SENS-01', 'type': 'rf_sensor',  'band': '433MHz', 'location': 'Assembly'},
        {'id': 'RF-SENS-02', 'type': 'rf_sensor',  'band': '868MHz', 'location': 'Warehouse'},
        {'id': 'IOT-GW-01',  'type': 'iot_gateway','band': '2.4GHz', 'location': 'Control Room'},
    ]

    def __init__(self):
        self.inject_anomaly = False
        self.anomaly_type = 'interference'
        self.running = False

    def get_reading(self, device):
        base = {
            'rssi':           random.gauss(-55, 4),
            'snr':            random.gauss(30, 3),
            'frequency':      random.choice([2412, 2437, 2462, 5180, 5200]) + random.gauss(0, 0.3),
            'channel':        random.choice([1, 6, 11, 36, 40]),
            'packet_loss':    abs(random.gauss(0.5, 0.3)),
            'latency':        abs(random.gauss(12, 2)),
            'throughput':     random.gauss(85, 8),
            'interference':   abs(random.gauss(10, 3)),
            'noise_floor':    random.gauss(-95, 2),
            'signal_power':   random.gauss(20, 3),
            'retry_rate':     abs(random.gauss(1, 0.5)),
            'beacon_interval':random.gauss(100, 2),
        }

        if self.inject_anomaly:
            if self.anomaly_type == 'interference':
                base.update({'rssi': random.gauss(-78, 6), 'snr': random.gauss(8, 4),
                             'packet_loss': random.gauss(18, 5), 'interference': random.gauss(65, 10),
                             'latency': random.gauss(90, 20), 'throughput': random.gauss(15, 8),
                             'retry_rate': random.gauss(22, 5)})
            elif self.anomaly_type == 'hardware_failure':
                base.update({'rssi': random.gauss(-92, 8), 'snr': random.gauss(4, 2),
                             'packet_loss': random.gauss(30, 8), 'latency': random.gauss(220, 60),
                             'throughput': random.gauss(4, 2), 'retry_rate': random.gauss(35, 8)})
            elif self.anomaly_type == 'intrusion':
                base.update({'rssi': random.gauss(-42, 3), 'snr': random.gauss(42, 4),
                             'interference': random.gauss(38, 5), 'signal_power': random.gauss(38, 4),
                             'beacon_interval': random.gauss(48, 8), 'throughput': random.gauss(96, 3)})
            elif self.anomaly_type == 'rf_pollution':
                base.update({'frequency': random.uniform(2400, 5900), 'channel': random.randint(1, 50),
                             'interference': random.gauss(48, 12), 'noise_floor': random.gauss(-78, 6),
                             'snr': random.gauss(14, 6)})

        return base


# ─── Initialize ───────────────────────────────────────────────────────────────
detector = AnomalyDetectionSystem()
simulator = SensorSimulator()
training_report = {}


def train_models():
    global model_trained, training_report
    report = detector.train()
    training_report = report
    model_trained = True
    print("[AI] Models ready.")


# Train in background on startup
threading.Thread(target=train_models, daemon=True).start()


# ─── Background Data Collection ───────────────────────────────────────────────
def data_collection_loop():
    while True:
        for device in SensorSimulator.DEVICES:
            reading = simulator.get_reading(device)
            ts = datetime.datetime.now().isoformat()

            record = {
                'timestamp': ts,
                'device_id': device['id'],
                'device_type': device['type'],
                'band': device['band'],
                'location': device['location'],
                **{k: round(v, 3) for k, v in reading.items()}
            }

            if model_trained:
                prediction = detector.predict(reading)
                if prediction:
                    record['prediction'] = prediction
                    if prediction['is_anomaly']:
                        alert = {
                            'id': f"ALT-{int(time.time()*1000)}",
                            'timestamp': ts,
                            'device_id': device['id'],
                            'location': device['location'],
                            'anomaly_type': prediction['anomaly_type'],
                            'severity': prediction['severity'],
                            'score': prediction['anomaly_score'],
                            'confidence': prediction['confidence'],
                            'acknowledged': False
                        }
                        alert_store.append(alert)
                        alert_queue.put(alert)
                        if len(alert_store) > 200:
                            alert_store.pop(0)

            sensor_data_store.append(record)
            if len(sensor_data_store) > STORE_MAX:
                sensor_data_store.pop(0)

        time.sleep(1.5)


threading.Thread(target=data_collection_loop, daemon=True).start()


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/status')
def api_status():
    recent = sensor_data_store[-50:] if sensor_data_store else []
    anomaly_count = sum(1 for r in recent if r.get('prediction', {}).get('is_anomaly'))
    return jsonify({
        'model_ready': model_trained,
        'total_readings': len(sensor_data_store),
        'recent_anomalies': anomaly_count,
        'active_alerts': sum(1 for a in alert_store if not a['acknowledged']),
        'devices': len(SensorSimulator.DEVICES),
        'inject_anomaly': simulator.inject_anomaly,
        'anomaly_type': simulator.anomaly_type,
        'uptime': int(time.time())
    })


@app.route('/api/readings')
def api_readings():
    n = int(request.args.get('n', 100))
    device = request.args.get('device', None)
    data = sensor_data_store[-n:]
    if device:
        data = [r for r in data if r['device_id'] == device]
    return jsonify(data)


@app.route('/api/alerts')
def api_alerts():
    severity = request.args.get('severity', None)
    alerts = list(reversed(alert_store[-100:]))
    if severity:
        alerts = [a for a in alerts if a['severity'] == severity]
    return jsonify(alerts)


@app.route('/api/alerts/acknowledge/<alert_id>', methods=['POST'])
def ack_alert(alert_id):
    for a in alert_store:
        if a['id'] == alert_id:
            a['acknowledged'] = True
            return jsonify({'ok': True})
    return jsonify({'ok': False}), 404


@app.route('/api/inject', methods=['POST'])
def inject_anomaly():
    data = request.json
    simulator.inject_anomaly = data.get('active', False)
    simulator.anomaly_type = data.get('type', 'interference')
    return jsonify({'ok': True, 'active': simulator.inject_anomaly, 'type': simulator.anomaly_type})


@app.route('/api/predict', methods=['POST'])
def predict():
    if not model_trained:
        return jsonify({'error': 'Model not ready yet'}), 503
    features = request.json
    result = detector.predict(features)
    return jsonify(result)


@app.route('/api/stats')
def api_stats():
    if not sensor_data_store:
        return jsonify({})
    recent = sensor_data_store[-200:]
    df = pd.DataFrame(recent)
    anomaly_types_count = {}
    severities_count = {'normal': 0, 'info': 0, 'warning': 0, 'critical': 0}
    for r in recent:
        pred = r.get('prediction', {})
        if pred.get('is_anomaly'):
            t = pred.get('anomaly_type', 'unknown')
            anomaly_types_count[t] = anomaly_types_count.get(t, 0) + 1
        sev = pred.get('severity', 'normal') if pred else 'normal'
        severities_count[sev] = severities_count.get(sev, 0) + 1

    return jsonify({
        'anomaly_types': anomaly_types_count,
        'severities': severities_count,
        'avg_rssi': round(df['rssi'].mean(), 2),
        'avg_snr': round(df['snr'].mean(), 2),
        'avg_latency': round(df['latency'].mean(), 2),
        'avg_packet_loss': round(df['packet_loss'].mean(), 3),
        'training_report': training_report,
    })


@app.route('/api/model/info')
def model_info():
    if not model_trained:
        return jsonify({'ready': False})
    return jsonify({
        'ready': True,
        'models': ['Isolation Forest', 'One-Class SVM', 'Local Outlier Factor', 'Random Forest'],
        'features': detector.feature_names,
        'anomaly_classes': list(detector.label_encoder.classes_),
        'feature_importances': dict(zip(
            detector.feature_names,
            [round(float(v), 4) for v in detector.rf_classifier.feature_importances_]
        )),
        'contamination': 0.08,
        'training_samples': 3000
    })


@app.route('/stream/alerts')
def stream_alerts():
    """SSE stream for real-time alerts"""
    def generate():
        yield "data: {\"type\": \"connected\"}\n\n"
        while True:
            try:
                alert = alert_queue.get(timeout=2)
                yield f"data: {json.dumps(alert)}\n\n"
            except queue.Empty:
                yield "data: {\"type\": \"heartbeat\"}\n\n"
    return Response(generate(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


if __name__ == '__main__':
    print("Starting Industrial Anomaly Detection System...")
    print("Open http://localhost:5000")
    app.run(debug=True, threaded=True, use_reloader=False)
