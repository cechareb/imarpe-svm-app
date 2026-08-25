"""
MULTISVM_MATLAB_TO_PYTHON
=========================
Traduccion fiel a Python de los algoritmos SVM Multiclase
Weston-Watkins y Crammer-Singer, originalmente en MATLAB.

Archivos cubiertos:
  1. MultiSVM_WW_cvx.m  (Weston-Watkins, 1999)
  2. MultiSVM_CS_cvx.m  (Crammer-Singer, 2001)

Dependencias: numpy, cvxpy
  pip install numpy cvxpy

Referencias:
  Weston, J. & Watkins, C. (1999). Support vector machines for multi-class
  pattern recognition. ESANN.

  Crammer, K. & Singer, Y. (2001). On the algorithmic implementation of
  multiclass kernel-based vector machines. JMLR.
"""

import numpy as np
import time

# --- Compatibilidad de solver (ECOS fue retirado de cvxpy>=1.6) ---
def _default_solver(cp):
    for s in ('ECOS', 'CLARABEL', 'SCS'):
        if s in cp.installed_solvers():
            return getattr(cp, s)
    return None




def _check_cvxpy():
    try:
        import cvxpy as cp
        return cp
    except ImportError:
        raise ImportError("cvxpy no esta instalado. Ejecuta:  pip install cvxpy")


def medidas_multi(Prediction, Yot, K):
    """
    Funcion auxiliar de metricas (adaptada del MATLAB original).

    Parametros:
    -----------
    Prediction : ndarray (mt, K)  - predicciones en one-hot (WW: -1/1, CS: 0/1)
    Yot        : ndarray (mt, K)  - ground truth one-hot
    K          : int              - numero de clases

    Retorna:
    --------
    Loss      : float - tasa de error (0-1 loss)
    Bal_accu  : float - accuracy balanceado promedio
    """
    mt = Prediction.shape[0]

    # Convertir one-hot a indices de clase
    y_pred = np.argmax(Prediction, axis=1)
    y_true = np.argmax(Yot, axis=1)

    # Loss (error rate)
    Loss = np.mean(y_pred != y_true)

    # Balanced accuracy
    recalls = []
    for k in range(K):
        idx_k = np.where(y_true == k)[0]
        if len(idx_k) > 0:
            recall_k = np.mean(y_pred[idx_k] == k)
            recalls.append(recall_k)
    Bal_accu = np.mean(recalls) if recalls else 0.0

    return Loss, Bal_accu


# ===========================================================================
# 1. MultiSVM_WW_cvx  (Weston-Watkins Multiclass SVM)
# ===========================================================================
def MultiSVM_WW_cvx(Xtest, Yot, X, Y, FunPara):
    """
    Weston-Watkins Multiclass SVM.

    Modelo:
        min_{W,b,xi}  (1/2)||W||_F^2 + C * sum_{i,k} xi_{ik}
    s.a.
        w_{y_i}^T x_i + b_{y_i} - (w_k^T x_i + b_k) >= delta - xi_{ik},  k != y_i
        xi_{ik} >= 0

    donde delta = 2 (reescalado respecto al clasico delta = 1).

    Parametros:
    -----------
    Xtest : ndarray (mt, n)  - datos de test
    Yot   : ndarray (mt, K)  - etiquetas de test en one-hot
    X     : ndarray (m, n)   - datos de entrenamiento
    Y     : ndarray (m,)     - etiquetas de entrenamiento (valores arbitrarios)
    FunPara : dict           - {'c': float} parametro de regularizacion

    Retorna:
    --------
    Loss, Bal_accu, Sol
    """
    cp = _check_cvxpy()

    m, n = X.shape

    # Mapear etiquetas a 1,...,K
    classes = np.unique(Y)
    K = len(classes)

    Yidx = np.zeros(m, dtype=int)
    for i in range(m):
        Yidx[i] = np.where(classes == Y[i])[0][0]  # 0-indexed

    C = FunPara['c']
    delta = 2.0  # margen reescalado

    # ===== Entrenamiento =====
    W = cp.Variable((n, K))
    b = cp.Variable(K)
    Xi = cp.Variable((m, K), nonneg=True)

    objective = 0.5 * cp.sum_squares(W) + C * cp.sum(Xi)

    constraints = []
    for i in range(m):
        yi = Yidx[i]  # 0-indexed
        constraints.append(Xi[i, yi] == 0)
        for k in range(K):
            if k != yi:
                constraints.append(
                    X[i, :] @ W[:, yi] + b[yi] - X[i, :] @ W[:, k] - b[k] >= delta - Xi[i, k]
                )

    prob = cp.Problem(cp.Minimize(objective), constraints)
    t0 = time.time()
    prob.solve(solver=_default_solver(cp))
    Tf = time.time() - t0

    # ===== Guardar solucion =====
    Sol = {
        'W': W.value,
        'Bias': b.value,
        'Xi': Xi.value,
        'Tf': Tf,
        'cvx_status': prob.status,
        'cvx_optval': prob.value
    }

    # ===== Scores y prediccion =====
    scores = Xtest @ W.value + b.value
    ypred_idx = np.argmax(scores, axis=1)
    ypred = classes[ypred_idx]
    Sol['Ypred'] = ypred
    Sol['scores'] = scores

    # ===== Codificacion one-hot (WW usa -1/1) =====
    mt = Xtest.shape[0]
    Prediction = -np.ones((mt, K))
    for j in range(mt):
        Prediction[j, ypred_idx[j]] = 1

    # ===== Medidas =====
    Loss, Bal_accu = medidas_multi(Prediction, Yot, K)

    return Loss, Bal_accu, Sol


# ===========================================================================
# 2. MultiSVM_CS_cvx  (Crammer-Singer Multiclass SVM)
# ===========================================================================
def MultiSVM_CS_cvx(Xtest, Yot, X, Y, FunPara):
    """
    Crammer-Singer Multiclass SVM.

    Modelo:
        min_{W,b,xi}  (1/2)||W||_F^2 + C * sum_{i=1}^m xi_i
    s.a.
        w_{y_i}^T x_i + b_{y_i} - (w_k^T x_i + b_k) >= 1 - xi_i,   forall k != y_i
        xi_i >= 0

    Parametros:
    -----------
    Xtest : ndarray (mt, n)  - datos de test
    Yot   : ndarray (mt, K)  - etiquetas de test en one-hot
    X     : ndarray (m, n)   - datos de entrenamiento
    Y     : ndarray (m,)     - etiquetas de entrenamiento (valores arbitrarios)
    FunPara : dict           - {'c': float} parametro de regularizacion

    Retorna:
    --------
    Loss, Bal_accu, Sol
    """
    cp = _check_cvxpy()

    m, n = X.shape

    # Mapear etiquetas a 1,...,K
    classes = np.unique(Y)
    K = len(classes)

    Yidx = np.zeros(m, dtype=int)
    for i in range(m):
        Yidx[i] = np.where(classes == Y[i])[0][0]  # 0-indexed

    C = FunPara['c']

    # ===== Entrenamiento =====
    W = cp.Variable((n, K))
    b = cp.Variable(K)
    Xi = cp.Variable(m, nonneg=True)

    objective = 0.5 * cp.sum_squares(W) + C * cp.sum(Xi)

    constraints = []
    for i in range(m):
        yi = Yidx[i]  # 0-indexed
        for k in range(K):
            if k != yi:
                constraints.append(
                    X[i, :] @ W[:, yi] + b[yi] - X[i, :] @ W[:, k] - b[k] >= 1 - Xi[i]
                )

    prob = cp.Problem(cp.Minimize(objective), constraints)
    t0 = time.time()
    prob.solve(solver=_default_solver(cp))
    Tf = time.time() - t0

    # ===== Guardar solucion =====
    Sol = {
        'W': W.value,
        'b': b.value,
        'Xi': Xi.value,
        'Tf': Tf,
        'cvx_status': prob.status,
        'cvx_optval': prob.value
    }

    # ===== Scores y prediccion =====
    scores = Xtest @ W.value + b.value
    ypred_idx = np.argmax(scores, axis=1)
    ypred = classes[ypred_idx]
    Sol['Ypred'] = ypred
    Sol['scores'] = scores

    # ===== Codificacion one-hot (CS usa 0/1) =====
    mt = Xtest.shape[0]
    Prediction = np.zeros((mt, K))
    for j in range(mt):
        Prediction[j, ypred_idx[j]] = 1

    # ===== Medidas =====
    Loss, Bal_accu = medidas_multi(Prediction, Yot, K)

    return Loss, Bal_accu, Sol


# ===========================================================================
# DEMO
# ===========================================================================
