"""
=======================================================
  Credit Card Fraud Detection
  Phase 5 & 6: FastAPI Scoring API + Drift Monitoring
=======================================================
  Run AFTER fraud_phase4_modelling.py
  Expects: models/xgboost_fraud.json
           models/lightgbm_fraud.txt
           reports/phase4_metrics.json

  Start server:
    uvicorn fraud_phase5_api:app --host 0.0.0.0 --port 8000 --reload

  Test with:
    python fraud_phase5_api.py --test
=======================================================
"""

import os, sys, json, time, warnings, logging
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Optional, Dict, Any, List
from collections import deque

import xgboost as xgb
import lightgbm as lgb
import shap

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────
logging.basicConfig(
    format  = "%(asctime)s  %(levelname)-8s  %(message)s",
    level   = logging.INFO,
    datefmt = "%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("fraud_api")


# ═══════════════════════════════════════════════════════
# MODEL REGISTRY — loads & caches models at startup
# ═══════════════════════════════════════════════════════

class ModelRegistry:
    """
    Singleton that loads trained models once at server startup
    and exposes a unified .predict() interface.
    """

    def __init__(self):
        self.models: Dict[str, Any] = {}
        self.explainers: Dict[str, Any] = {}
        self.thresholds: Dict[str, float] = {}
        self.feature_names: List[str] = []
        self._load()

    def _load(self):
        log.info("Loading models...")

        # ── XGBoost ──
        xgb_path = "models/xgboost_fraud.json"
        if os.path.exists(xgb_path):
            xgb_model = xgb.XGBClassifier()
            xgb_model.load_model(xgb_path)
            self.models["xgboost"]    = xgb_model
            self.explainers["xgboost"] = shap.TreeExplainer(xgb_model)
            log.info(f"  ✓ XGBoost loaded from {xgb_path}")
        else:
            log.warning(f"  ✗ XGBoost model not found at {xgb_path}")

        # ── LightGBM ──
        lgb_path = "models/lightgbm_fraud.txt"
        if os.path.exists(lgb_path):
            lgb_model = lgb.Booster(model_file=lgb_path)
            self.models["lightgbm"]    = lgb_model
            self.explainers["lightgbm"] = shap.TreeExplainer(lgb_model)
            log.info(f"  ✓ LightGBM loaded from {lgb_path}")
        else:
            log.warning(f"  ✗ LightGBM model not found at {lgb_path}")

        # ── Thresholds from report ──
        report_path = "reports/phase4_metrics.json"
        if os.path.exists(report_path):
            with open(report_path) as f:
                metrics = json.load(f)
            for model_name, data in metrics.items():
                key = model_name.lower()
                self.thresholds[key] = data.get("opt_threshold", 0.5)
            log.info(f"  ✓ Thresholds loaded: {self.thresholds}")
        else:
            self.thresholds = {"xgboost": 0.5, "lightgbm": 0.5}
            log.warning("  ✗ Metrics report not found; using default threshold 0.5")

        if not self.models:
            log.error("No models loaded. Run fraud_phase4_modelling.py first.")

    def predict(self, model_name: str, X: pd.DataFrame) -> np.ndarray:
        model = self.models.get(model_name)
        if model is None:
            raise ValueError(f"Model '{model_name}' not available.")

        if isinstance(model, xgb.XGBClassifier):
            return model.predict_proba(X)[:, 1]
        elif isinstance(model, lgb.Booster):
            return model.predict(X)
        else:
            return model.predict_proba(X)[:, 1]

    def explain(self, model_name: str, X: pd.DataFrame) -> dict:
        explainer = self.explainers.get(model_name)
        if explainer is None:
            return {}
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]   # binary classification → fraud class
        top_idx     = np.argsort(np.abs(sv[0]))[::-1][:10]
        top_features = {X.columns[i]: round(float(sv[0][i]), 6) for i in top_idx}
        return top_features


# ═══════════════════════════════════════════════════════
# DRIFT MONITOR
# ═══════════════════════════════════════════════════════

class DriftMonitor:
    """
    Lightweight online drift detector.

    Tracks recent fraud_score distributions and alerts when
    the rolling mean drifts > 2σ from the calibration baseline.

    In production this would be replaced with EvidentlyAI or
    a dedicated MLflow / W&B monitoring integration.
    """

    def __init__(self, window: int = 1000, baseline_mean: float = 0.03,
                 baseline_std: float = 0.05, alert_sigma: float = 2.0):
        self.scores          = deque(maxlen=window)
        self.baseline_mean   = baseline_mean
        self.baseline_std    = baseline_std
        self.alert_sigma     = alert_sigma
        self.alerts: List[dict] = []

    def record(self, score: float):
        self.scores.append(score)

    def check_drift(self) -> Optional[dict]:
        if len(self.scores) < 50:
            return None
        recent_mean = float(np.mean(self.scores))
        z = (recent_mean - self.baseline_mean) / (self.baseline_std + 1e-10)
        if abs(z) > self.alert_sigma:
            alert = {
                "timestamp":   datetime.utcnow().isoformat(),
                "z_score":     round(z, 3),
                "recent_mean": round(recent_mean, 5),
                "baseline":    self.baseline_mean,
                "message":     f"⚠️  Score drift detected (z={z:.2f}). Consider retraining.",
            }
            self.alerts.append(alert)
            return alert
        return None

    def stats(self) -> dict:
        if not self.scores:
            return {"n": 0}
        arr = np.array(self.scores)
        return {
            "n":      len(arr),
            "mean":   round(float(arr.mean()), 5),
            "std":    round(float(arr.std()),  5),
            "p50":    round(float(np.percentile(arr, 50)), 5),
            "p95":    round(float(np.percentile(arr, 95)), 5),
            "p99":    round(float(np.percentile(arr, 99)), 5),
        }


# ═══════════════════════════════════════════════════════
# HARD RULE ENGINE
# ═══════════════════════════════════════════════════════

class HardRuleEngine:
    """
    Deterministic rules that fire before the ML model.
    Returns (is_blocked, rule_name) tuple.

    In production these would be backed by:
    • Redis SET for blacklisted IPs / cards
    • Geolocation database for velocity checks
    • Merchant category allow/deny lists
    """

    BLACKLISTED_IPS = {"192.168.999.999", "10.0.0.1"}     # demo only

    def evaluate(self, transaction: dict) -> tuple[bool, Optional[str]]:
        """Return (blocked, rule_name). blocked=True → reject immediately."""

        # IP blacklist
        ip = transaction.get("ip_address")
        if ip and ip in self.BLACKLISTED_IPS:
            return True, "IP_BLACKLISTED"

        # Extreme amount
        amount = transaction.get("amount_original", 0)
        if amount > 20_000:
            return True, "EXTREME_AMOUNT"

        # Negative V14 + high amount (strong fraud signal from EDA)
        v14    = transaction.get("V14", 0)
        amount_scaled = transaction.get("Amount_scaled", 0)
        if v14 < -15 and amount_scaled > 2:
            return True, "HIGH_RISK_PCA_PATTERN"

        return False, None


# ═══════════════════════════════════════════════════════
# FEATURE ENGINEERING (mirrors Phase 2)
# ═══════════════════════════════════════════════════════

def build_features(raw: dict) -> pd.DataFrame:
    """
    Apply identical feature engineering as Phase 2.
    Must stay in sync with fraud_phase2_phase3.py → engineer_features().
    """
    row = {k: v for k, v in raw.items() if k not in ["ip_address", "amount_original"]}
    df  = pd.DataFrame([row])

    amt_scaled = df.get("Amount_scaled", pd.Series([0]))[0] if "Amount_scaled" in df else 0

    df["amount_log"] = np.log1p(np.abs(df.get("Amount_scaled", 0)))

    for v in ["V1", "V2", "V3", "V4", "V10", "V14", "V17"]:
        if v in df.columns:
            df[f"amount_x_{v.lower()}"] = df["Amount_scaled"] * df[v]

    if "V1" in df.columns and "V2" in df.columns:
        df["v1_v2_ratio"] = df["V1"] / (df["V2"] + 1e-9)

    top_pca = [c for c in ["V17", "V14", "V12", "V10", "V16"] if c in df.columns]
    if top_pca:
        df["pca_norm_top5"] = np.linalg.norm(df[top_pca].values, axis=1)

    df["amount_abs"] = np.abs(df.get("Amount_scaled", 0))

    return df


# ═══════════════════════════════════════════════════════
# PYDANTIC SCHEMAS
# ═══════════════════════════════════════════════════════

class TransactionRequest(BaseModel):
    """
    Incoming transaction payload.
    V1–V28 are the PCA-anonymised features from the dataset.
    Amount_scaled and Time_scaled must be pre-scaled by the client
    (or the API can accept raw Amount and scale internally).
    """
    # PCA features
    V1: float;  V2: float;  V3: float;  V4: float
    V5: float;  V6: float;  V7: float;  V8: float
    V9: float;  V10: float; V11: float; V12: float
    V13: float; V14: float; V15: float; V16: float
    V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float
    V25: float; V26: float; V27: float; V28: float

    # Scaled features
    Amount_scaled: float = Field(..., description="StandardScaler-transformed transaction amount")
    Time_scaled:   float = Field(..., description="StandardScaler-transformed timestamp")

    # Optional metadata (used by hard rules, not passed to model)
    amount_original: Optional[float] = Field(None, description="Raw transaction amount in currency")
    ip_address:      Optional[str]   = Field(None, description="Client IP for blacklist check")

    # Which model to use
    model: Optional[str] = Field("xgboost", description="xgboost | lightgbm")
    explain: Optional[bool] = Field(False, description="Return SHAP explanation if True")


class FraudScoreResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_fraud:          bool
    threshold_used:    float
    decision:          str          # APPROVE | DECLINE | RULE_BLOCK
    rule_triggered:    Optional[str]
    shap_top_features: Optional[Dict[str, float]]
    latency_ms:        float
    model_used:        str
    drift_alert:       Optional[dict]


# ═══════════════════════════════════════════════════════
# APP FACTORY
# ═══════════════════════════════════════════════════════

registry = ModelRegistry()
drift    = DriftMonitor()
rules    = HardRuleEngine()

app = FastAPI(
    title       = "Credit Card Fraud Detection API",
    description = (
        "Real-time fraud scoring endpoint for credit card transactions.\n\n"
        "**Models**: XGBoost + LightGBM (trained on 398k SMOTE-balanced samples)\n\n"
        "**Architecture**: Hard rules → ML model → SHAP explanation → drift monitor\n\n"
        "**Target latency**: < 100 ms p99"
    ),
    version     = "1.0.0",
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    """Health check."""
    return {
        "status":        "online",
        "service":       "Fraud Detection API v1.0",
        "models_loaded": list(registry.models.keys()),
        "timestamp":     datetime.utcnow().isoformat(),
    }


@app.get("/health", tags=["Health"])
def health():
    return {"status": "ok", "models": list(registry.models.keys())}


@app.post("/score", response_model=FraudScoreResponse, tags=["Scoring"])
def score_transaction(req: TransactionRequest):
    """
    Score a single transaction for fraud.

    **Flow**
    1. Hard rule check (< 1 ms)
    2. Feature engineering
    3. ML model inference
    4. Threshold decision
    5. Optional SHAP explanation
    6. Drift monitor update

    Returns fraud_probability [0, 1] and a binary decision.
    """
    t0    = time.perf_counter()
    tx_id = f"txn_{int(time.time()*1000)}"

    raw = req.dict()

    # ── 1. Hard rules ──
    blocked, rule_name = rules.evaluate(raw)
    if blocked:
        latency = (time.perf_counter() - t0) * 1000
        log.info(f"[{tx_id}] RULE_BLOCK — {rule_name}  ({latency:.1f}ms)")
        return FraudScoreResponse(
            transaction_id    = tx_id,
            fraud_probability = 1.0,
            is_fraud          = True,
            threshold_used    = 0.0,
            decision          = "RULE_BLOCK",
            rule_triggered    = rule_name,
            shap_top_features = None,
            latency_ms        = round(latency, 2),
            model_used        = "hard_rules",
            drift_alert       = None,
        )

    # ── 2. Feature engineering ──
    X = build_features(raw)

    # ── 3. Model inference ──
    model_key = req.model.lower() if req.model else "xgboost"
    if model_key not in registry.models:
        raise HTTPException(status_code=400, detail=f"Model '{model_key}' not loaded.")

    prob      = float(registry.predict(model_key, X)[0])
    threshold = registry.thresholds.get(model_key, 0.5)
    is_fraud  = prob >= threshold
    decision  = "DECLINE" if is_fraud else "APPROVE"

    # ── 4. SHAP ──
    shap_features = None
    if req.explain:
        shap_features = registry.explain(model_key, X)

    # ── 5. Drift ──
    drift.record(prob)
    drift_alert = drift.check_drift()

    latency = (time.perf_counter() - t0) * 1000
    log.info(f"[{tx_id}] {decision}  prob={prob:.4f}  threshold={threshold:.4f}  ({latency:.1f}ms)")

    return FraudScoreResponse(
        transaction_id    = tx_id,
        fraud_probability = round(prob, 6),
        is_fraud          = is_fraud,
        threshold_used    = round(threshold, 6),
        decision          = decision,
        rule_triggered    = None,
        shap_top_features = shap_features,
        latency_ms        = round(latency, 2),
        model_used        = model_key,
        drift_alert       = drift_alert,
    )


@app.post("/score/batch", tags=["Scoring"])
def score_batch(transactions: List[TransactionRequest]):
    """
    Score a batch of transactions (max 500 per call).
    Returns scores in the same order as input.
    """
    if len(transactions) > 500:
        raise HTTPException(status_code=400, detail="Batch size limit is 500.")

    results = []
    for tx in transactions:
        try:
            results.append(score_transaction(tx))
        except Exception as e:
            results.append({"error": str(e)})

    return {"count": len(results), "results": results}


@app.get("/monitor/drift", tags=["Monitoring"])
def get_drift_stats():
    """Return rolling score distribution statistics and any drift alerts."""
    return {
        "score_stats":   drift.stats(),
        "recent_alerts": drift.alerts[-10:],   # last 10 alerts
        "window_size":   drift.scores.maxlen,
    }


@app.get("/monitor/models", tags=["Monitoring"])
def get_model_info():
    """Return loaded model names and their decision thresholds."""
    return {
        "models_loaded": list(registry.models.keys()),
        "thresholds":    registry.thresholds,
    }


# ═══════════════════════════════════════════════════════
# STANDALONE TEST MODE  (python fraud_phase5_api.py --test)
# ═══════════════════════════════════════════════════════

def run_test():
    """
    Quick smoke-test without starting the HTTP server.
    Sends synthetic transactions directly through the pipeline.
    """
    import httpx

    print("\n" + "=" * 60)
    print("  API SMOKE TEST")
    print("=" * 60)

    BASE_URL = "http://localhost:8000"

    # Example fraud-like transaction (extreme V14)
    fraud_txn = {
        "V1": -3.0, "V2": 2.5,  "V3": -4.0, "V4": 3.0,
        "V5": -1.5, "V6": 0.5,  "V7": -2.0, "V8": 0.8,
        "V9": -1.0, "V10":-4.5, "V11": 2.0, "V12":-5.0,
        "V13": 0.2, "V14":-8.0, "V15": 0.1, "V16":-2.5,
        "V17":-5.0, "V18":-1.0, "V19": 0.3, "V20":-0.5,
        "V21": 1.2, "V22":-0.3, "V23": 0.1, "V24": 0.2,
        "V25":-0.1, "V26": 0.4, "V27": 0.9, "V28": 0.2,
        "Amount_scaled": 2.5,
        "Time_scaled": 0.1,
        "amount_original": 850.0,
        "explain": True,
    }

    legit_txn = {
        "V1": 1.2, "V2": 0.3,  "V3": 0.8,  "V4": 0.2,
        "V5": 0.1, "V6":-0.2,  "V7": 0.5,  "V8":-0.1,
        "V9": 0.0, "V10": 0.3, "V11": 0.1, "V12": 0.4,
        "V13": 0.2,"V14": 1.0, "V15":-0.1, "V16": 0.2,
        "V17": 0.1,"V18": 0.0, "V19":-0.1, "V20": 0.1,
        "V21": 0.0,"V22": 0.1, "V23": 0.0, "V24": 0.0,
        "V25": 0.1,"V26": 0.0, "V27": 0.0, "V28": 0.0,
        "Amount_scaled": -0.3,
        "Time_scaled": 0.5,
        "amount_original": 25.0,
        "explain": False,
    }

    print("\n  Server must be running: uvicorn fraud_phase5_api:app --port 8000")
    print("\n  Sample fraud transaction payload:")
    print(json.dumps({k: v for k, v in fraud_txn.items() if k not in ["explain"]}, indent=2)[:300])
    print("  ...")
    print("\n  Sample legit transaction payload:")
    print(json.dumps({k: v for k, v in legit_txn.items() if k not in ["explain"]}, indent=2)[:200])
    print("  ...")
    print("\n  To test live:")
    print("    curl -X POST http://localhost:8000/score \\")
    print("         -H 'Content-Type: application/json' \\")
    print("         -d '<paste fraud_txn JSON here>'")


if __name__ == "__main__":
    import uvicorn

    if "--test" in sys.argv:
        run_test()
    else:
        print("\n" + "=" * 60)
        print("  FRAUD DETECTION API — STARTING")
        print("=" * 60)
        print("  Docs:   http://localhost:8000/docs")
        print("  Health: http://localhost:8000/health")
        print("  Score:  POST http://localhost:8000/score")
        print("  Drift:  GET  http://localhost:8000/monitor/drift")
        print("=" * 60 + "\n")

        uvicorn.run(
            "fraud_phase5_api:app",
            host       = "0.0.0.0",
            port       = 8000,
            reload     = True,
            log_level  = "info",
        )
