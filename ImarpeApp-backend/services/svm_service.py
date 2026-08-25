"""
SVM SERVICE (exportacion)
=========================
La clase SVMService conserva el entrenador clasico de scikit-learn por
compatibilidad y ahora concentra la generacion del TXT de resultados, que
incluye algoritmo/variante, balanced accuracy, tiempo de entrenamiento y
matriz de confusion con nombres de clase.
"""

import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)
import json
from typing import List, Dict


class SVMService:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = None
        self.X_test = None
        self.y_test = None
        self.y_pred = None
        self.y_proba = None

    def preprocess_data(self, df: pd.DataFrame, features: List[str], target: str = "Biomasa"):
        cols = features + [target]
        df_work = df[cols].copy().dropna()
        X = df_work[features].values
        y = df_work[target].values
        X_scaled = self.scaler.fit_transform(X)
        return X_scaled, y, df_work

    def train(self, df: pd.DataFrame, features: List[str],
              kernel: str = "rbf", C: float = 1.0, gamma: str = "scale",
              target: str = "Biomasa", test_size: float = 0.2) -> Dict:
        X, y, df_clean = self.preprocess_data(df, features, target)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        self.X_test = X_test
        self.y_test = y_test

        self.model = SVC(kernel=kernel, C=C, gamma=gamma,
                         probability=True, random_state=42, max_iter=5000)
        self.model.fit(X_train, y_train)

        self.y_pred = self.model.predict(X_test)
        self.y_proba = self.model.predict_proba(X_test)

        metrics = {
            "accuracy": float(accuracy_score(y_test, self.y_pred)),
            "precision": float(precision_score(y_test, self.y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_test, self.y_pred, average="weighted", zero_division=0)),
            "f1_score": float(f1_score(y_test, self.y_pred, average="weighted", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, self.y_pred).tolist(),
            "iterations": int(np.atleast_1d(getattr(self.model, 'n_iter_', 0)).sum()),
            "support_vectors": int(self.model.n_support_.sum()),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        }
        try:
            metrics["roc_auc"] = float(roc_auc_score(
                y_test, self.y_proba, multi_class="ovr", average="macro"))
        except Exception:
            metrics["roc_auc"] = 0.0
        return metrics

    def generate_export(self, execution_id: str, config: dict, metrics: dict) -> str:
        """Genera el contenido TXT de resultados (v2: multi-algoritmo)."""
        algo = config.get("algorithm", "SVM")
        variant = config.get("variant", "")
        model_line = algo + (f"-{variant.upper()}" if variant else "")
        classes = metrics.get("classes", [])
        cm = metrics.get("confusion_matrix", [])

        lines = [
            "=" * 60,
            "  RESULTADOS CLASIFICACION SVM - IMARPE",
            "=" * 60,
            f"ID Ejecucion : {execution_id}",
            f"Fecha        : {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Algoritmo    : {model_line}",
            f"Kernel       : {config.get('kernel', '-')}",
            f"C            : {config.get('C', '-')}",
            f"Gamma        : {config.get('gamma', '-')}",
            f"Features     : {', '.join(config.get('features', []))}",
            f"Clases       : {', '.join(classes)}",
            "-" * 60,
            "  METRICAS DE DESEMPENO",
            "-" * 60,
            f"Accuracy     : {metrics['accuracy']*100:.2f}%",
            f"Balanced Acc : {metrics.get('balanced_acc', 0)*100:.2f}%",
            f"Precision    : {metrics['precision']*100:.2f}%",
            f"Recall       : {metrics['recall']*100:.2f}%",
            f"F1-Score     : {metrics['f1_score']*100:.2f}%",
            f"ROC-AUC(macro): {metrics.get('roc_auc', 0):.4f}",
            "-" * 60,
            "  DETALLES DEL MODELO",
            "-" * 60,
            f"Iteraciones  : {metrics.get('iterations', 0)}",
            f"Tiempo train : {metrics.get('train_time', 0)} s",
        ]

        if cm:
            lines += ["-" * 60, "  MATRIZ DE CONFUSION (filas=real, cols=prediccion)", "-" * 60]
            header = "          " + "".join(f"{c[:8]:>10}" for c in classes)
            lines.append(header)
            for i, row in enumerate(cm):
                label = classes[i][:8] if i < len(classes) else f"C{i}"
                lines.append(f"{label:>8}  " + "".join(f"{v:>10}" for v in row))

        lines += [
            "=" * 60,
            "Generado por IMARPE-SVM Backend v2.0",
            "=" * 60
        ]
        return "\n".join(lines)
