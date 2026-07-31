import os
import sqlite3
import joblib
import pandas as pd
import numpy as np
import requests as http_requests
from datetime import datetime
from fastapi import FastAPI, HTTPException, status, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional

# Define directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Paths
BUG_MODEL_PATH = os.path.join(MODELS_DIR, 'bug_classifier.pkl')
SEVERITY_MODEL_PATH = os.path.join(MODELS_DIR, 'severity_classifier.pkl')
COMPONENT_MODEL_PATH = os.path.join(MODELS_DIR, 'component_classifier.pkl')
DATASET_PATH = os.path.join(DATA_DIR, 'bug_dataset.csv')
DB_PATH = os.path.join(DATA_DIR, 'predictions_log.db')

app = FastAPI(
    title="Bug Prediction System - AI REST API",
    description="Software Quality Intelligence Platform API for automatic bug triage, severity assessment, and component mapping.",
    version="2.0.0"
)

# Allow CORS for dashboard
app.add_middleware(
    CORSMiddleware,
    
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model references
models = {
    "bug_classifier": None,
    "severity_classifier": None,
    "component_classifier": None
}

# ---------------------------------------------------------
# Database Setup
# ---------------------------------------------------------
def init_db():
    """Initialize SQLite database for prediction logging."""
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            title TEXT,
            description TEXT,
            priority TEXT,
            reporter_experience TEXT,
            is_bug INTEGER,
            bug_probability REAL,
            severity TEXT,
            component TEXT
        )
    ''')
    conn.commit()
    conn.close()

def log_prediction(title, description, priority, reporter_experience, is_bug, bug_prob, severity, component):
    """Log a single prediction to the SQLite database."""
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''
            INSERT INTO predictions
            (timestamp, title, description, priority, reporter_experience, is_bug, bug_probability, severity, component)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            title[:200],
            description[:500],
            priority,
            reporter_experience,
            is_bug,
            bug_prob,
            severity,
            component
        ))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Warning: Could not log prediction: {e}")

# ---------------------------------------------------------
# Model Loading
# ---------------------------------------------------------
def load_models():
    """Attempt to load the pre-trained model pipelines."""
    try:
        if os.path.exists(BUG_MODEL_PATH):
            models["bug_classifier"] = joblib.load(BUG_MODEL_PATH)
        if os.path.exists(SEVERITY_MODEL_PATH):
            models["severity_classifier"] = joblib.load(SEVERITY_MODEL_PATH)
        if os.path.exists(COMPONENT_MODEL_PATH):
            models["component_classifier"] = joblib.load(COMPONENT_MODEL_PATH)
    except Exception as e:
        print(f"Error loading models: {e}")

@app.on_event("startup")
def startup_event():
    init_db()
    load_models()

# ---------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------
class PredictionRequest(BaseModel):
    title: str = Field(..., example="App crashes on login screen")
    description: str = Field(..., example="Steps: 1. Click login. 2. NullPointerException appears.")
    priority: str = Field(default="P3", example="P2")
    reporter_experience: str = Field(default="Intermediate", example="Expert")
    comments_count: int = Field(default=0, example=2)
    attachments_count: int = Field(default=0, example=1)

class PredictionResponse(BaseModel):
    is_bug: int
    bug_probability: float
    severity: str
    severity_probabilities: dict
    component: str
    component_probabilities: dict

class BatchPredictionResponse(BaseModel):
    total: int
    results: List[dict]

# ---------------------------------------------------------
# Helper: Run Prediction Pipeline
# ---------------------------------------------------------
def run_prediction(title: str, description: str):
    text_payload = f"{title} {description}"
    bug_clf = models["bug_classifier"]
    severity_clf = models["severity_classifier"]
    component_clf = models["component_classifier"]

    is_bug = int(bug_clf.predict([text_payload])[0])
    bug_prob = float(bug_clf.predict_proba([text_payload])[0][1])
    severity_pred = str(severity_clf.predict([text_payload])[0])
    severity_probs = {str(c): float(p) for c, p in zip(severity_clf.classes_, severity_clf.predict_proba([text_payload])[0])}
    component_pred = str(component_clf.predict([text_payload])[0])
    component_probs = {str(c): float(p) for c, p in zip(component_clf.classes_, component_clf.predict_proba([text_payload])[0])}

    return is_bug, bug_prob, severity_pred, severity_probs, component_pred, component_probs

# ---------------------------------------------------------
# Endpoints
# ---------------------------------------------------------
@app.get("/", tags=["General"])
def index():
    return {
        "message": "Welcome to the Bug Prediction System API v2.0",
        "version": "2.0.0",
        "documentation": "/docs",
        "endpoints": ["/health", "/predict", "/batch_predict", "/stats", "/history", "/github_issues"]
    }

@app.get("/health", tags=["General"])
def health():
    if None in models.values():
        load_models()
    status_info = {}
    all_loaded = True
    for name, model in models.items():
        loaded = model is not None
        status_info[name] = "Loaded" if loaded else "Missing (Run models/train_model.py)"
        if not loaded:
            all_loaded = False
    dataset_exists = os.path.exists(DATASET_PATH)
    db_exists = os.path.exists(DB_PATH)
    return {
        "status": "healthy" if all_loaded and dataset_exists else "degraded",
        "models": status_info,
        "dataset_exists": dataset_exists,
        "prediction_log_db": db_exists
    }

@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
def predict(request: PredictionRequest):
    if None in models.values():
        load_models()
        if None in models.values():
            raise HTTPException(status_code=503, detail="ML models not loaded. Run models/train_model.py first.")
    try:
        is_bug, bug_prob, severity, severity_probs, component, component_probs = run_prediction(
            request.title, request.description
        )
        # Log to SQLite
        log_prediction(
            request.title, request.description, request.priority,
            request.reporter_experience, is_bug, bug_prob, severity, component
        )
        return PredictionResponse(
            is_bug=is_bug, bug_probability=bug_prob,
            severity=severity, severity_probabilities=severity_probs,
            component=component, component_probabilities=component_probs
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/batch_predict", response_model=BatchPredictionResponse, tags=["Predictions"])
def batch_predict(requests_list: List[PredictionRequest]):
    """Predict for a list of bug reports at once."""
    if None in models.values():
        load_models()
        if None in models.values():
            raise HTTPException(status_code=503, detail="ML models not loaded. Run models/train_model.py first.")
    if len(requests_list) > 500:
        raise HTTPException(status_code=400, detail="Maximum 500 reports per batch request.")
    results = []
    for req in requests_list:
        try:
            is_bug, bug_prob, severity, severity_probs, component, component_probs = run_prediction(
                req.title, req.description
            )
            log_prediction(req.title, req.description, req.priority, req.reporter_experience,
                           is_bug, bug_prob, severity, component)
            results.append({
                "title": req.title,
                "is_bug": is_bug,
                "bug_probability": round(bug_prob, 3),
                "severity": severity,
                "component": component,
                "priority": req.priority
            })
        except Exception as e:
            results.append({"title": req.title, "error": str(e)})
    return BatchPredictionResponse(total=len(results), results=results)

@app.get("/history", tags=["Analytics"])
def get_history(limit: int = Query(default=50, le=500, description="Number of recent predictions to return")):
    """Return recent predictions from the SQLite log."""
    if not os.path.exists(DB_PATH):
        return {"records": [], "total": 0}
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query(
            f"SELECT * FROM predictions ORDER BY id DESC LIMIT {limit}", conn
        )
        conn.close()
        return {"records": df.to_dict(orient="records"), "total": len(df)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DB read error: {str(e)}")

@app.get("/github_issues", tags=["Integrations"])
def fetch_github_issues(
    owner: str = Query(..., example="microsoft"),
    repo: str = Query(..., example="vscode"),
    limit: int = Query(default=10, le=30)
):
    """
    Fetch open issues from a public GitHub repository and run AI predictions on them.
    """
    if None in models.values():
        load_models()
        if None in models.values():
            raise HTTPException(status_code=503, detail="ML models not loaded.")
    try:
        github_url = f"https://api.github.com/repos/{owner}/{repo}/issues"
        params = {"state": "open", "per_page": limit, "sort": "created"}
        headers = {"Accept": "application/vnd.github.v3+json", "User-Agent": "BugPredictionSystem/2.0"}
        response = http_requests.get(github_url, params=params, headers=headers, timeout=10)

        if response.status_code == 404:
            raise HTTPException(status_code=404, detail=f"GitHub repo '{owner}/{repo}' not found or is private.")
        if response.status_code == 403:
            raise HTTPException(status_code=429, detail="GitHub API rate limit exceeded. Try again in a minute.")
        if response.status_code != 200:
            raise HTTPException(status_code=response.status_code, detail="GitHub API error.")

        issues = response.json()
        # Filter out pull requests (GitHub includes PRs in issues endpoint)
        issues = [i for i in issues if "pull_request" not in i]

        results = []
        for issue in issues[:limit]:
            title = issue.get("title", "")
            body = issue.get("body", "") or ""
            is_bug, bug_prob, severity, severity_probs, component, component_probs = run_prediction(title, body)
            results.append({
                "github_issue_number": issue.get("number"),
                "github_url": issue.get("html_url"),
                "title": title,
                "github_labels": [l["name"] for l in issue.get("labels", [])],
                "created_at": issue.get("created_at"),
                "ai_is_bug": is_bug,
                "ai_bug_probability": round(bug_prob, 3),
                "ai_severity": severity,
                "ai_component": component
            })
        return {"repo": f"{owner}/{repo}", "total_fetched": len(results), "issues": results}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching GitHub issues: {str(e)}")

@app.get("/stats", tags=["Analytics"])
def get_stats():
    if not os.path.exists(DATASET_PATH):
        raise HTTPException(status_code=404, detail="Dataset CSV not found. Train models first.")
    try:
        df = pd.read_csv(DATASET_PATH)
        total_reports = len(df)
        bug_count = int(df['is_bug'].sum())
        non_bug_count = total_reports - bug_count
        bug_rate = float(bug_count / total_reports) if total_reports > 0 else 0.0
        component_dist = df['component'].value_counts().to_dict()
        severity_dist = df['severity'].value_counts().to_dict()
        priority_dist = df['priority'].value_counts().to_dict()
        experience_dist = df['reporter_experience'].value_counts().to_dict()
        bug_metrics = df.groupby('is_bug')[['comments_count', 'attachments_count']].mean().to_dict()
        formatted_metrics = {
            "average_comments": {
                "non_bugs": float(bug_metrics["comments_count"].get(0, 0.0)),
                "bugs": float(bug_metrics["comments_count"].get(1, 0.0))
            },
            "average_attachments": {
                "non_bugs": float(bug_metrics["attachments_count"].get(0, 0.0)),
                "bugs": float(bug_metrics["attachments_count"].get(1, 0.0))
            }
        }
        priority_bug_rate = {}
        for p in df['priority'].unique():
            sub = df[df['priority'] == p]
            priority_bug_rate[p] = float(sub['is_bug'].mean())
        return {
            "total_reports": total_reports,
            "bug_count": bug_count,
            "non_bug_count": non_bug_count,
            "bug_rate": bug_rate,
            "distributions": {
                "component": component_dist,
                "severity": severity_dist,
                "priority": priority_dist,
                "reporter_experience": experience_dist
            },
            "metrics": formatted_metrics,
            "priority_bug_rate": priority_bug_rate
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Stats error: {str(e)}")
