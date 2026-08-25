import os
import json
import uuid
from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from sqlalchemy.orm import Session
import pandas as pd
import numpy as np

from database import get_db, UserDB, ExecutionDB, DatasetDB
from schemas import (
    UserCreate, UserLogin, UserResponse, Token,
    PreprocessConfig, PreprocessResult, TrainConfig, SVMExecution
)
from auth import (
    get_password_hash, verify_password, create_access_token,
    get_current_user, oauth2_scheme
)
from services.dataset_service import DatasetService
from services.multi_svm_service import MultiSVMService
from services.svm_service import SVMService  # solo para generate_export

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(
    title="IMARPE SVM API",
    description="Backend multi-algoritmo SVM (SVM1-SVM5 + scikit-learn)",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost", "http://localhost:4200"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

dataset_service = DatasetService()
multi_svm = MultiSVMService()

# Cache en memoria: file_id -> {"df": DataFrame, "processed": dict|None}
# Si el servidor se reinicia, se reconstruye desde disco + BD.
datasets_cache = {}

ALLOWED_EXT = [".csv", ".xlsx", ".json", ".data", ".txt"]

# ==================== HELPERS ====================

def _get_dataset_record(file_id: str, db: Session) -> DatasetDB:
    rec = db.query(DatasetDB).filter(DatasetDB.id == file_id).first()
    if not rec:
        raise HTTPException(404, "Dataset no encontrado. Subalo primero.")
    return rec

def _get_df(file_id: str, db: Session) -> pd.DataFrame:
    entry = datasets_cache.get(file_id)
    if entry is not None:
        return entry["df"]
    rec = _get_dataset_record(file_id, db)
    if not os.path.exists(rec.stored_path):
        raise HTTPException(404, "El archivo del dataset ya no existe en el servidor")
    df = dataset_service.load(rec.stored_path)
    datasets_cache[file_id] = {"df": df, "processed": None}
    return df

def _get_processed(file_id: str, db: Session) -> dict:
    entry = datasets_cache.get(file_id)
    if entry and entry.get("processed"):
        return entry["processed"]
    rec = _get_dataset_record(file_id, db)
    df = _get_df(file_id, db)
    if rec.preprocess_config:
        cfg = json.loads(rec.preprocess_config)
    else:
        profile = dataset_service.profile(df)
        cfg = {"target_column": profile["suggested_target"]}
    processed = dataset_service.preprocess(df, cfg)
    datasets_cache.setdefault(file_id, {"df": df})["processed"] = processed
    return processed

# ==================== AUTH ====================

@app.post("/register", response_model=UserResponse)
def register(user: UserCreate, db: Session = Depends(get_db)):
    db_user = db.query(UserDB).filter(
        (UserDB.username == user.username) | (UserDB.email == user.email)
    ).first()
    if db_user:
        raise HTTPException(status_code=400, detail="Usuario o email ya existe")
    hashed = get_password_hash(user.password)
    new_user = UserDB(email=user.email, username=user.username, hashed_password=hashed)
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    return new_user

@app.post("/login", response_model=Token)
def login(credentials: UserLogin, db: Session = Depends(get_db)):
    user = db.query(UserDB).filter(UserDB.username == credentials.username).first()
    if not user or not verify_password(credentials.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Credenciales incorrectas")
    token = create_access_token(data={"sub": user.username})
    return {"access_token": token, "token_type": "bearer"}

@app.get("/me", response_model=UserResponse)
def get_me(current_user: UserDB = Depends(get_current_user)):
    return current_user

# ==================== DATASETS ====================

@app.post("/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    current_user: UserDB = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Recibe un dataset (CSV/XLSX/JSON/.data/.txt UCI), lo perfila y lo
    registra en BD. No asume nombre de columna objetivo."""
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, "Formato no soportado. Use CSV, XLSX, JSON o .data/.txt de UCI")

    file_id = str(uuid.uuid4())
    filepath = os.path.join(UPLOAD_DIR, f"{file_id}{ext}")
    with open(filepath, "wb") as f:
        f.write(await file.read())

    try:
        df = dataset_service.load(filepath)
        profile = dataset_service.profile(df)
    except Exception as e:
        os.remove(filepath)
        raise HTTPException(400, f"No se pudo leer el archivo: {e}")

    rec = DatasetDB(
        id=file_id, user_id=current_user.id, filename=file.filename,
        stored_path=filepath, rows=profile["rows"], columns=profile["columns"]
    )
    db.add(rec)
    db.commit()

    datasets_cache[file_id] = {"df": df, "processed": None}

    return {"file_id": file_id, "filename": file.filename, "profile": profile}

@app.post("/datasets/{file_id}/preprocess", response_model=PreprocessResult)
def preprocess_dataset(
    file_id: str,
    config: PreprocessConfig,
    current_user: UserDB = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Aplica preprocesamiento con la configuracion elegida por el usuario
    (columna objetivo, faltantes, escalado) y devuelve clases, distribucion
    y ranking de features para seleccion manual o automatica."""
    df = _get_df(file_id, db)
    try:
        processed = dataset_service.preprocess(df, config.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e))

    rec = _get_dataset_record(file_id, db)
    rec.target_column = config.target_column
    rec.preprocess_config = config.model_dump_json()
    rec.classes = json.dumps(processed["classes"])
    db.commit()

    datasets_cache.setdefault(file_id, {"df": df})["processed"] = processed

    from sklearn.model_selection import train_test_split
    n = processed["rows"]
    n_test = max(1, int(round(n * config.test_size)))
    n_train = n - n_test
    if n_train > config.max_train_samples:
        n_train = config.max_train_samples

    return {
        "target_column": config.target_column,
        "classes": processed["classes"],
        "class_distribution": processed["class_distribution"],
        "features": processed["features"],
        "feature_ranking": processed["ranking"],
        "total_rows": n,
        "train_rows": n_train,
        "test_rows": n_test,
        "missing_handled": processed["missing_handled"],
        "dropped_rows": processed["dropped_rows"],
    }

@app.get("/descriptives/{file_id}")
def get_descriptives(
    file_id: str,
    current_user: UserDB = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Datos para graficos descriptivos. Usa la columna objetivo configurada
    en el preprocesamiento (o la sugerida si aun no se preprocesa)."""
    df = _get_df(file_id, db)
    rec = _get_dataset_record(file_id, db)
    target = rec.target_column or dataset_service.profile(df)["suggested_target"]

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target in numeric_cols:
        numeric_cols.remove(target)

    charts = []

    if numeric_cols:
        col = numeric_cols[0]
        hist, bins = np.histogram(df[col].dropna(), bins=6)
        charts.append({
            "title": f"Distribucion de {col}",
            "type": "bar",
            "labels": [f"{bins[i]:.1f}-{bins[i+1]:.1f}" for i in range(len(bins)-1)],
            "values": hist.tolist()
        })

    if target in df.columns:
        class_counts = df[target].value_counts().head(12)
        charts.append({
            "title": f"Distribucion de Clases ({target})",
            "type": "pie",
            "labels": [str(i) for i in class_counts.index],
            "values": class_counts.values.tolist()
        })

        if numeric_cols and df[target].nunique() <= 12:
            means = df.groupby(target)[numeric_cols[:5]].mean().mean(axis=1)
            charts.append({
                "title": "Promedios por Clase",
                "type": "bar",
                "labels": [str(i) for i in means.index],
                "values": [round(float(v), 2) for v in means.values]
            })

    return {"charts": charts, "stats": {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isnull().sum().sum())
    }}

# ==================== ALGORITMOS ====================

@app.get("/algorithms")
def get_algorithms(current_user: UserDB = Depends(get_current_user)):
    """Catalogo de algoritmos disponibles con sus hiperparametros."""
    return {"algorithms": multi_svm.get_algorithms()}

# ==================== SVM ====================

@app.post("/svm/train")
def train_svm(
    config: TrainConfig,
    file_id: str,
    current_user: UserDB = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Entrena el algoritmo seleccionado y guarda la ejecucion completa
    (metricas reales, matriz de confusion y curvas ROC por clase)."""
    rec = _get_dataset_record(file_id, db)
    processed = _get_processed(file_id, db)

    feature_names = processed["features"]
    sel = [f for f in config.features if f in feature_names]
    if not sel:
        sel = feature_names
    idx = [feature_names.index(f) for f in sel]

    X = processed["X"][:, idx]
    y = processed["y"]
    classes = processed["classes"]

    cfg_for_split = json.loads(rec.preprocess_config) if rec.preprocess_config else {}
    test_size = cfg_for_split.get("test_size", 0.2)
    max_train = cfg_for_split.get("max_train_samples", 1500)

    try:
        metrics = multi_svm.train(X, y, classes, config,
                                  test_size=test_size,
                                  max_train_samples=max_train)
    except Exception as e:
        raise HTTPException(500, f"Error al entrenar {config.algorithm}: {e}")

    variant = config.variant or ""
    model_name = f"{config.algorithm}-{variant.upper()}" if variant else config.algorithm
    if config.algorithm.upper() in ("SKLEARN", "SVM1"):
        model_name += f" ({config.kernel})"

    exec_id = f"EXEC-{uuid.uuid4().hex[:8].upper()}"
    execution = ExecutionDB(
        id=exec_id,
        user_id=current_user.id,
        model=model_name,
        algorithm=config.algorithm.upper(),
        variant=variant,
        kernel=config.kernel,
        c=config.C,
        gamma=config.gamma,
        accuracy=metrics["accuracy"],
        precision=metrics["precision"],
        recall=metrics["recall"],
        f1_score=metrics["f1_score"],
        balanced_acc=metrics["balanced_acc"],
        iterations=metrics["iterations"],
        train_time=metrics["train_time"],
        status="Completado",
        confusion_matrix=json.dumps(metrics["confusion_matrix"]),
        roc_auc=metrics["roc_auc"],
        roc_data=json.dumps(metrics["roc_curves"]),
        classes=json.dumps(classes),
        features_used=json.dumps(sel),
        dataset_name=rec.filename or file_id
    )
    db.add(execution)
    db.commit()

    return {
        "execution_id": exec_id,
        "model": model_name,
        "metrics": metrics,
        "features_used": sel
    }

@app.get("/svm/execution/{execution_id}")
def get_execution(
    execution_id: str,
    current_user: UserDB = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    exec = db.query(ExecutionDB).filter(
        ExecutionDB.id == execution_id,
        ExecutionDB.user_id == current_user.id
    ).first()
    if not exec:
        raise HTTPException(404, "Ejecucion no encontrada")

    return {
        "id": exec.id,
        "date": exec.date.strftime("%Y-%m-%d %H:%M:%S"),
        "model": exec.model,
        "algorithm": exec.algorithm,
        "variant": exec.variant,
        "kernel": exec.kernel,
        "c": exec.c,
        "gamma": exec.gamma,
        "accuracy": exec.accuracy,
        "precision": exec.precision,
        "recall": exec.recall,
        "f1_score": exec.f1_score,
        "balanced_acc": exec.balanced_acc,
        "iterations": exec.iterations,
        "train_time": exec.train_time,
        "status": exec.status,
        "roc_auc": exec.roc_auc,
        "roc_curves": json.loads(exec.roc_data) if exec.roc_data else [],
        "classes": json.loads(exec.classes) if exec.classes else [],
        "confusion_matrix": json.loads(exec.confusion_matrix) if exec.confusion_matrix else None,
        "features_used": json.loads(exec.features_used) if exec.features_used else []
    }

@app.get("/svm/export/{execution_id}", response_class=PlainTextResponse)
def export_results(
    execution_id: str,
    current_user: UserDB = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    exec = db.query(ExecutionDB).filter(
        ExecutionDB.id == execution_id,
        ExecutionDB.user_id == current_user.id
    ).first()
    if not exec:
        raise HTTPException(404, "Ejecucion no encontrada")

    config = {
        "algorithm": exec.algorithm or "SVM",
        "variant": exec.variant or "",
        "kernel": exec.kernel,
        "C": exec.c,
        "gamma": exec.gamma,
        "features": json.loads(exec.features_used) if exec.features_used else []
    }
    metrics = {
        "accuracy": exec.accuracy,
        "precision": exec.precision,
        "recall": exec.recall,
        "f1_score": exec.f1_score,
        "balanced_acc": exec.balanced_acc or 0,
        "roc_auc": exec.roc_auc or 0,
        "iterations": exec.iterations,
        "train_time": exec.train_time or 0,
        "confusion_matrix": json.loads(exec.confusion_matrix) if exec.confusion_matrix else [],
        "classes": json.loads(exec.classes) if exec.classes else []
    }
    svm = SVMService()
    return svm.generate_export(execution_id, config, metrics)

# ==================== HISTORY ====================

@app.get("/history", response_model=List[SVMExecution])
def get_history(
    current_user: UserDB = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    executions = db.query(ExecutionDB).filter(
        ExecutionDB.user_id == current_user.id
    ).order_by(ExecutionDB.date.desc()).all()

    return [{
        "id": e.id,
        "date": e.date.strftime("%Y-%m-%d %H:%M:%S"),
        "model": e.model,
        "algorithm": e.algorithm,
        "variant": e.variant,
        "kernel": e.kernel,
        "c": e.c,
        "gamma": e.gamma,
        "accuracy": e.accuracy,
        "precision": e.precision,
        "recall": e.recall,
        "f1_score": e.f1_score,
        "balanced_acc": e.balanced_acc,
        "iterations": e.iterations,
        "train_time": e.train_time,
        "status": e.status,
        "roc_auc": e.roc_auc,
        "confusion_matrix": json.loads(e.confusion_matrix) if e.confusion_matrix else None
    } for e in executions]

@app.get("/")
def root():
    return {
        "message": "IMARPE SVM API",
        "version": "2.0.0",
        "endpoints": {
            "auth": ["/register", "/login", "/me"],
            "data": ["/upload", "/datasets/{file_id}/preprocess", "/descriptives/{file_id}"],
            "algorithms": ["/algorithms"],
            "svm": ["/svm/train", "/svm/execution/{id}", "/svm/export/{id}"],
            "history": ["/history"]
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
