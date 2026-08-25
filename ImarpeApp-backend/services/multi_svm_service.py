"""
MULTI SVM SERVICE
=================
Orquestador unificado de las 5 familias de algoritmos SVM (traducidas de
MATLAB) mas el SVC clasico de scikit-learn. Estrategia multiclase:

  SKLEARN : SVC (libsvm, multiclase interno)
  SVM1    : svm_dual_qp        -> One-vs-Rest
  SVM2    : ITWSVM_cvx         -> One-vs-Rest
  SVM3    : MultiSVM_WW_cvx / MultiSVM_CS_cvx -> multiclase nativo
  SVM4    : NPSVM_prim_cvx     -> One-vs-Rest
  SVM5    : TWSVM_prim_cvx     -> One-vs-Rest

Todos producen una matriz de scores (n_test, n_clases) de la que se derivan
metricas unificadas: accuracy, balanced accuracy, precision/recall/F1
ponderados, matriz de confusion real y curvas ROC por clase (OvR).

Los modulos svm1..svm5 deben estar en services/algorithms/ (ver
patch_algorithms.py).
"""

import time
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_curve, auc
)

# Importacion tolerante: si faltan los modulos, /algorithms lo reporta
try:
    from services.algorithms import svm1, svm2, svm3, svm4, svm5
    ALGO_IMPORT_ERROR = None
except Exception as e:  # noqa
    svm1 = svm2 = svm3 = svm4 = svm5 = None
    ALGO_IMPORT_ERROR = str(e)


ALGORITHMS_INFO = [
    {
        "id": "SKLEARN",
        "name": "SVM Clasico (scikit-learn)",
        "description": "SVC estandar de libsvm con kernels. Multiclase interno.",
        "multiclass": "interno",
        "available": True,
        "variants": [],
        "params": [
            {"name": "C", "label": "C (Regularizacion)", "type": "number", "default": 1.0, "min": 0.01, "step": 0.1},
            {"name": "kernel", "label": "Kernel", "type": "select", "default": "rbf", "options": ["rbf", "linear", "poly", "sigmoid"]},
            {"name": "gamma", "label": "Gamma", "type": "select", "default": "scale", "options": ["scale", "auto"]},
        ],
    },
    {
        "id": "SVM1",
        "name": "SVM1 - Soft-Margin Dual QP",
        "description": "SVM soft-margin formulacion dual con kernel, resuelto por QP (cvxpy). Multiclase por One-vs-Rest.",
        "multiclass": "ovr",
        "available": True,
        "variants": [],
        "params": [
            {"name": "C", "label": "C (Regularizacion)", "type": "number", "default": 1.0, "min": 0.01, "step": 0.1},
            {"name": "kernel", "label": "Kernel", "type": "select", "default": "lin", "options": ["lin", "rbf", "poly"]},
            {"name": "sigma2", "label": "Sigma^2 (RBF)", "type": "number", "default": 1.0, "min": 0.01, "step": 0.1},
            {"name": "degree", "label": "Grado (Poly)", "type": "number", "default": 2, "min": 2, "step": 1},
        ],
    },
    {
        "id": "SVM2",
        "name": "SVM2 - ITWSVM",
        "description": "Improved Twin SVM (dual, cvxpy). Dos hiperplanos no paralelos. Multiclase por One-vs-Rest.",
        "multiclass": "ovr",
        "available": True,
        "variants": [],
        "params": [
            {"name": "c1", "label": "c1", "type": "number", "default": 0.1, "min": 0.001, "step": 0.05},
            {"name": "c2", "label": "c2", "type": "number", "default": 0.1, "min": 0.001, "step": 0.05},
            {"name": "c3", "label": "c3 (reg. modelo 1)", "type": "number", "default": 0.1, "min": 0.001, "step": 0.05},
            {"name": "c4", "label": "c4 (reg. modelo 2)", "type": "number", "default": 0.1, "min": 0.001, "step": 0.05},
        ],
    },
    {
        "id": "SVM3",
        "name": "SVM3 - MultiSVM Nativo",
        "description": "Formulaciones multiclase directas (un solo problema de optimizacion).",
        "multiclass": "nativo",
        "available": True,
        "variants": [
            {"id": "ww", "name": "Weston-Watkins (1999)"},
            {"id": "cs", "name": "Crammer-Singer (2001)"},
        ],
        "params": [
            {"name": "C", "label": "C (Regularizacion)", "type": "number", "default": 1.0, "min": 0.01, "step": 0.1},
        ],
    },
    {
        "id": "SVM4",
        "name": "SVM4 - NPSVM",
        "description": "Nonparallel SVM (primal, cvxpy) con epsilon-insensitive. Multiclase por One-vs-Rest.",
        "multiclass": "ovr",
        "available": True,
        "variants": [],
        "params": [
            {"name": "c1", "label": "c1", "type": "number", "default": 0.1, "min": 0.001, "step": 0.05},
            {"name": "c2", "label": "c2", "type": "number", "default": 0.1, "min": 0.001, "step": 0.05},
            {"name": "c3", "label": "c3", "type": "number", "default": 0.1, "min": 0.001, "step": 0.05},
            {"name": "c4", "label": "c4", "type": "number", "default": 0.1, "min": 0.001, "step": 0.05},
            {"name": "epsilon", "label": "Epsilon", "type": "number", "default": 0.1, "min": 0.0, "step": 0.05},
        ],
    },
    {
        "id": "SVM5",
        "name": "SVM5 - TWSVM",
        "description": "Twin SVM (primal, cvxpy). Dos hiperplanos no paralelos. Multiclase por One-vs-Rest.",
        "multiclass": "ovr",
        "available": True,
        "variants": [],
        "params": [
            {"name": "c1", "label": "c1", "type": "number", "default": 0.1, "min": 0.001, "step": 0.05},
            {"name": "c2", "label": "c2", "type": "number", "default": 0.1, "min": 0.001, "step": 0.05},
            {"name": "c3", "label": "c3 (reg. modelo 1)", "type": "number", "default": 0.1, "min": 0.001, "step": 0.05},
            {"name": "c4", "label": "c4 (reg. modelo 2)", "type": "number", "default": 0.1, "min": 0.001, "step": 0.05},
        ],
    },
]


class MultiSVMService:

    # ------------------------------------------------------------------
    def get_algorithms(self):
        info = []
        for a in ALGORITHMS_INFO:
            item = dict(a)
            if item["id"] != "SKLEARN" and ALGO_IMPORT_ERROR:
                item["available"] = False
            info.append(item)
        return info

    # ------------------------------------------------------------------
    # ENTRADA PRINCIPAL
    # ------------------------------------------------------------------
    def train(self, X, y, classes, cfg, test_size=0.2, max_train_samples=1500) -> dict:
        algo = cfg.algorithm.upper()
        K = len(classes)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        # Tope de muestras: los solvers QP de cvxpy crecen ~O(n^2)-O(n^3)
        subsampled = False
        if len(X_train) > max_train_samples:
            max_train_samples = max(max_train_samples, K * 5)
            X_train, _, y_train, _ = train_test_split(
                X_train, y_train, train_size=max_train_samples,
                random_state=42, stratify=y_train
            )
            subsampled = True

        t0 = time.time()
        iterations = 0
        support_vectors = 0

        if algo == "SKLEARN":
            scores, iterations, support_vectors = self._train_sklearn(X_train, y_train, X_test, cfg)
        elif algo == "SVM1":
            scores, support_vectors = self._train_svm1(X_train, y_train, X_test, K, cfg)
        elif algo == "SVM2":
            scores = self._train_twin(svm2.ITWSVM_cvx, X_train, y_train, X_test, K, cfg, mode="svm2")
        elif algo == "SVM3":
            scores = self._train_svm3(X_train, y_train, X_test, y_test, K, cfg)
        elif algo == "SVM4":
            scores = self._train_twin(svm4.NPSVM_prim_cvx, X_train, y_train, X_test, K, cfg, mode="svm4")
        elif algo == "SVM5":
            scores = self._train_twin(svm5.TWSVM_prim_cvx, X_train, y_train, X_test, K, cfg, mode="svm5")
        else:
            raise ValueError(f"Algoritmo no reconocido: {cfg.algorithm}")

        train_time = time.time() - t0
        y_pred = np.argmax(scores, axis=1)

        # ---------------- Metricas unificadas ----------------
        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "balanced_acc": float(balanced_accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
            "f1_score": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, y_pred, labels=list(range(K))).tolist(),
            "iterations": int(iterations),
            "support_vectors": int(support_vectors),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "train_time": round(train_time, 3),
            "subsampled": subsampled,
            "classes": list(classes),
        }

        # ---------------- Curvas ROC por clase (OvR) ----------------
        roc_curves = []
        aucs = []
        for k in range(K):
            try:
                fpr, tpr, _ = roc_curve((y_test == k).astype(int), scores[:, k])
                class_auc = float(auc(fpr, tpr))
            except Exception:
                fpr, tpr, class_auc = np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.0
            aucs.append(class_auc)
            # Reducir puntos para no inflar el JSON / la BD
            if len(fpr) > 120:
                idx = np.linspace(0, len(fpr) - 1, 120).astype(int)
                fpr, tpr = fpr[idx], tpr[idx]
            roc_curves.append({
                "class": str(classes[k]),
                "fpr": [round(float(v), 5) for v in fpr],
                "tpr": [round(float(v), 5) for v in tpr],
                "auc": round(class_auc, 4),
            })
        metrics["roc_curves"] = roc_curves
        metrics["roc_auc"] = float(np.mean(aucs))  # macro OvR
        return metrics

    # ------------------------------------------------------------------
    # SKLEARN
    # ------------------------------------------------------------------
    def _train_sklearn(self, X_train, y_train, X_test, cfg):
        from sklearn.svm import SVC
        kernel = {"lin": "linear"}.get(cfg.kernel.lower(), cfg.kernel.lower())
        model = SVC(kernel=kernel, C=cfg.C, gamma=cfg.gamma,
                    probability=True, random_state=42, max_iter=5000)
        model.fit(X_train, y_train)
        scores = model.predict_proba(X_test)
        raw_iter = getattr(model, "n_iter_", 0)
        iterations = int(np.atleast_1d(raw_iter).sum()) if raw_iter is not None else 0
        return scores, iterations, int(model.n_support_.sum())

    # ------------------------------------------------------------------
    # SVM1: dual QP con kernel, One-vs-Rest
    # ------------------------------------------------------------------
    def _train_svm1(self, X_train, y_train, X_test, K, cfg):
        scores = np.zeros((X_test.shape[0], K))
        sv_total = 0
        ktype = cfg.kernel.lower()
        if ktype == "rbf":
            pars = [cfg.sigma2]
        elif ktype == "poly":
            pars = [1.0, int(cfg.degree)]
        else:
            ktype, pars = "lin", [1.0]

        for k in range(K):
            A = X_train[y_train == k]
            B = X_train[y_train != k]
            X_bin = np.vstack([A, B])
            Y_bin = np.hstack([np.ones(len(A)), -np.ones(len(B))])
            _, _, Sol = svm1.svm_dual_qp(
                X_bin, Y_bin, X_test,
                {"c": cfg.C, "kerfPara": {"type": ktype, "pars": pars}}
            )
            scores[:, k] = Sol["Val_Xt"].flatten()
            sv_total += len(Sol.get("sv_index", []))
        return scores, sv_total

    # ------------------------------------------------------------------
    # SVM2 / SVM4 / SVM5: familias Twin, One-vs-Rest
    # ------------------------------------------------------------------
    def _train_twin(self, fn, X_train, y_train, X_test, K, cfg, mode):
        scores = np.zeros((X_test.shape[0], K))
        funpara = {
            "c1": cfg.c1, "c2": cfg.c2, "c3": cfg.c3, "c4": cfg.c4,
            "kerfPara": {"type": "lin", "pars": [1.0]},
        }
        if mode == "svm4":
            funpara["epsilon"] = cfg.epsilon

        for k in range(K):
            DataTrain = {"A": X_train[y_train == k], "B": X_train[y_train != k]}
            if mode == "svm2":
                _, Sol, _, y1, _ = fn(X_test, DataTrain, funpara)
                w11 = np.linalg.norm(Sol.get("w1", np.ones(1))) + 1e-10
                scores[:, k] = (y1 / w11).flatten()
            else:  # NPSVM / TWSVM primal
                _, Sol = fn(X_test, DataTrain, funpara)
                w1, b1 = Sol["w1"], Sol["b1"]
                dist = (X_test @ w1 + b1) / (np.linalg.norm(w1) + 1e-10)
                scores[:, k] = dist.flatten()
        return scores

    # ------------------------------------------------------------------
    # SVM3: multiclase nativo
    # ------------------------------------------------------------------
    def _train_svm3(self, X_train, y_train, X_test, y_test, K, cfg):
        Yot_test = np.zeros((len(y_test), K))
        Yot_test[np.arange(len(y_test)), y_test] = 1
        if (cfg.variant or "ww").lower() == "cs":
            _, _, Sol = svm3.MultiSVM_CS_cvx(X_test, Yot_test, X_train, y_train + 1, {"c": cfg.C})
        else:
            _, _, Sol = svm3.MultiSVM_WW_cvx(X_test, Yot_test, X_train, y_train + 1, {"c": cfg.C})
        return np.asarray(Sol["scores"])
