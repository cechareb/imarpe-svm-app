# EN REVISION
"""
ITWSVM_MATLAB_TO_PYTHON
=======================
Traduccion fiel a Python de los algoritmos ITWSVM (Improved Twin SVM),
One-Problem TWSVM y One-Problem Birth SVM, originalmente en MATLAB.

Archivos cubiertos:
  1. kernelfun.m
  2. qpSOR_m.m
  3. ITWSVM.m          (SOR)
  4. ITWSVM_cvx.m      (CVX dual)
  5. ITWSVM_osqp.m     (OSQP dual)
  6. ITWSVM_qp.m       (quadprog dual)
  7. ITWSVM_prim_cvx.m (primal CVX)
  8. OneP_Imp_TWSVM.m       + cvx + osqp
  9. OneP_Imp_Birth_SVM.m   + cvx + osqp + qp

Dependencias: numpy, cvxpy
  pip install numpy cvxpy

Referencia:
  Y.J. Tian et al. "Improved twin support vector machine."
  Science China Mathematics, 57:417-432, 2014.

  X. Ju et al. "Nonparallel Hyperplanes Support Vector Machine for
  Multi-class Classification." Neural Computing and Applications, 2015.
"""

import numpy as np
import time
import cvxpy as cp

# --- Compatibilidad de solver (ECOS fue retirado de cvxpy>=1.6) ---
def _default_solver(cp):
    for s in ('ECOS', 'CLARABEL', 'SCS'):
        if s in cp.installed_solvers():
            return getattr(cp, s)
    return None



# ===========================================================================
# 1. kernelfun
# ===========================================================================
def kernelfun(Xtrain, kerfPara, Xt=None):
    """
    Construye la matriz de kernel.
    """
    kernel_type = kerfPara['type']
    kernel_pars = kerfPara['pars']
    nb_data = Xtrain.shape[0]

    if kernel_type == 'rbf':
        if Xt is None:
            XXh = np.sum(Xtrain ** 2, axis=1).reshape(-1, 1) * np.ones((1, nb_data))
            omega = XXh + XXh.T - 2.0 * (Xtrain @ Xtrain.T)
            omega = np.exp(-omega / (2.0 * kernel_pars[0]))
        else:
            omega = -2.0 * Xtrain @ Xt.T
            Xtrain_sq = np.sum(Xtrain ** 2, axis=1).reshape(-1, 1) * np.ones((1, Xt.shape[0]))
            Xt_sq = np.sum(Xt ** 2, axis=1).reshape(-1, 1) * np.ones((1, nb_data))
            omega = omega + Xtrain_sq + Xt_sq.T
            omega = np.exp(-omega / (2.0 * kernel_pars[0]))

    elif kernel_type == 'lin':
        if Xt is None:
            omega = Xtrain @ Xtrain.T
        else:
            omega = Xtrain @ Xt.T

    elif kernel_type == 'poly':
        if Xt is None:
            omega = (Xtrain @ Xtrain.T + kernel_pars[0]) ** kernel_pars[1]
        else:
            omega = (Xtrain @ Xt.T + kernel_pars[0]) ** kernel_pars[1]
    else:
        raise ValueError(f"Tipo de kernel desconocido: {kernel_type}")

    return omega


# ===========================================================================
# 2. qpSOR_m  (SOR modificado para QP con caja)
# ===========================================================================
def qpSOR_m(Q, b, t, mh, C, smallvalue):
    """
    Resuelve:
        min 0.5*alpha^T*Q*alpha - b^T*alpha
        s.t. alpha[mh:] tiene restricciones 0 <= alpha <= C
             alpha[:mh] son libres

    Parametros:
    -----------
    Q : ndarray (m, m)  - Hessiana (simetrica, definida positiva)
    b : ndarray (m,)    - vector lineal
    t : float           - parametro de relajacion (0, 2)
    mh : int            - numero de variables libres (sin caja)
    C : float           - cota superior para variables con restriccion
    smallvalue : float  - tolerancia de convergencia
    """
    m, n = Q.shape
    alpha0 = np.zeros((m, 1))
    L = np.tril(Q)
    E = np.diag(Q).reshape(-1, 1)
    twinalpha = alpha0.copy()

    # Primera iteracion
    for j in range(n):
        q_dot = float(Q[j, :].reshape(1, -1) @ twinalpha)
        l_dot = float(L[j, :].reshape(1, -1) @ (twinalpha - alpha0))
        twinalpha[j, 0] = alpha0[j, 0] - (t / E[j, 0]) * (q_dot - b[j] + l_dot)
        if j >= mh:
            if twinalpha[j, 0] < 0:
                twinalpha[j, 0] = 0
            elif twinalpha[j, 0] > C:
                twinalpha[j, 0] = C

    alpha = np.hstack([alpha0, twinalpha])

    while np.linalg.norm(alpha[:, 1] - alpha[:, 0]) > smallvalue:
        for j in range(n):
            q_dot = float(Q[j, :].reshape(1, -1) @ twinalpha)
            l_dot = float(L[j, :].reshape(1, -1) @ (twinalpha - alpha[:, 1].reshape(-1, 1)))
            twinalpha[j, 0] = alpha[j, 1] - (t / E[j, 0]) * (q_dot - b[j] + l_dot)
            if j >= mh:
                if twinalpha[j, 0] < 0:
                    twinalpha[j, 0] = 0
                elif twinalpha[j, 0] > C:
                    twinalpha[j, 0] = C
        alpha = np.hstack([alpha[:, 1].reshape(-1, 1), twinalpha])

    return alpha[:, 1]


# ===========================================================================
# 3. ITWSVM  (completo con SOR)
# ===========================================================================
def ITWSVM(TestX, DataTrain, FunPara):
    """
    Improved Twin SVM completo con solver SOR modificado.
    """
    A = DataTrain['A']
    B = DataTrain['B']
    c1 = FunPara['c1']
    c2 = FunPara['c2']
    c3 = FunPara['c3']
    c4 = FunPara['c4']
    kerfPara = FunPara['kerfPara']

    m1 = A.shape[0]
    m2 = B.shape[0]
    m = m1 + m2

    if kerfPara['type'] == 'lin':
        A11 = A @ A.T
        A12 = A @ B.T
        A22 = B @ B.T
        H = np.block([[A11 + c3 * np.eye(m1), A12],
                      [A12.T, A22]]) + np.ones((m, m))
        G = np.block([[A22 + c4 * np.eye(m2), -A12.T],
                      [-A12, A11]]) + np.block(
            [[np.ones((m2, m2)), -np.ones((m2, m1))],
             [-np.ones((m1, m2)), np.ones((m1, m1))]])
    else:
        K11 = kernelfun(A, kerfPara, A)
        K22 = kernelfun(B, kerfPara, B)
        K12 = kernelfun(A, kerfPara, B)
        KH = np.block([[K11, K12], [K12.T, K22]])
        KG = np.block([[K22, -K12.T], [-K12, K11]])
        H = KH + np.block([[c3 * np.eye(m1), np.zeros((m1, m2))],
                           [np.zeros((m2, m1 + m2))]]) + np.ones((m, m))
        G = KG + np.block([[c4 * np.eye(m2), np.zeros((m2, m1))],
                           [np.zeros((m1, m2 + m1))]]) + np.block(
            [[np.ones((m2, m2)), -np.ones((m2, m1))],
             [-np.ones((m1, m2)), np.ones((m1, m1))]])

    # Problema 1
    vec1 = np.hstack([np.zeros(m1), c3 * np.ones(m2)])
    t0 = time.time()
    alpha = qpSOR_m(H, vec1, 0.5, m1, c1, 0.0007)
    tf1 = time.time() - t0

    # Problema 2
    vec2 = np.hstack([np.zeros(m2), c4 * np.ones(m1)])
    t0 = time.time()
    gamma = qpSOR_m(G, vec2, 0.5, m2, c2, 0.0005)
    tf = tf1 + time.time() - t0

    Sol = {}
    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        w1 = -(A.T @ alpha[:m1] + B.T @ alpha[m1:]) / c3
        b1 = -np.sum(alpha) / c3
        w2 = (-B.T @ gamma[:m2] + A.T @ gamma[m2:]) / c4
        b2 = (-np.sum(gamma[:m2]) + np.sum(gamma[m2:])) / c4

        Sol['w1'] = w1
        Sol['b1'] = b1
        Sol['w2'] = w2
        Sol['b2'] = b2

        w11 = np.sqrt(w1.T @ w1)
        w22 = np.sqrt(w2.T @ w2)
        y1 = TestX @ w1 + b1
        y2 = TestX @ w2 + b2
    else:
        Cmat = np.vstack([A, B])
        Ht = kernelfun(TestX, kerfPara, Cmat)
        y1 = Ht @ alpha + np.sum(alpha)

        H1 = kernelfun(TestX, kerfPara, A)
        H2 = kernelfun(TestX, kerfPara, B)
        y2 = (H2 @ gamma[:m2] - H1 @ gamma[m2:] +
              np.sum(gamma[:m2]) - np.sum(gamma[m2:]))

        w11 = np.sqrt(alpha.T @ KH @ alpha)
        w22 = np.sqrt(gamma.T @ KG @ gamma)

    Sol['time'] = tf
    m1_val = y1 / w11
    m2_val = y2 / w22
    Predict_Y = np.sign(np.abs(m2_val) - np.abs(m1_val))
    Predict_Y[Predict_Y == 0] = 1
    return Predict_Y, Sol, tf, y1, y2


# ===========================================================================
# 4. ITWSVM_cvx  (dual con CVXPY)
# ===========================================================================

def _make_psd(M, eps=1e-8):
    """Fuerza una matriz simetrica a ser semidefinida positiva."""
    M = (M + M.T) / 2
    eigvals, eigvecs = np.linalg.eigh(M)
    eigvals = np.maximum(eigvals, eps)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


def _quad_form_robust(x, Q, eps=1e-8):
    """
    Retorna una expresion CVXPY equivalente a 0.5*x'*Q*x
    que funciona incluso si Q no es estrictamente PSD.
    Usa descomposicion espectral con valores propios truncados.
    """
    Q_psd = _make_psd(Q, eps)
    # Descomposicion de Cholesky (o raiz cuadrada)
    try:
        L = np.linalg.cholesky(Q_psd + eps * np.eye(Q_psd.shape[0]))
        return 0.5 * cp.sum_squares(L.T @ x)
    except np.linalg.LinAlgError:
        # Fallback: usar sqrtm
        from scipy.linalg import sqrtm
        S = sqrtm(Q_psd + eps * np.eye(Q_psd.shape[0]))
        S = np.real(S)  # eliminar parte imaginaria numerica
        return 0.5 * cp.sum_squares(S @ x)

def ITWSVM_cvx(TestX, DataTrain, FunPara):
    A = DataTrain['A']
    B = DataTrain['B']
    c1 = FunPara['c1']
    c2 = FunPara['c2']
    c3 = FunPara['c3']
    c4 = FunPara['c4']
    kerfPara = FunPara['kerfPara']

    m1 = A.shape[0]
    m2 = B.shape[0]
    m = m1 + m2

    if kerfPara['type'] == 'lin':
        A11 = A @ A.T
        A12 = A @ B.T
        A22 = B @ B.T
        H = np.block([[A11 + c3 * np.eye(m1), A12],
                      [A12.T, A22]]) + np.ones((m, m))
        G = np.block([[A22 + c4 * np.eye(m2), -A12.T],
                      [-A12, A11]]) + np.block(
            [[np.ones((m2, m2)), -np.ones((m2, m1))],
             [-np.ones((m1, m2)), np.ones((m1, m1))]])
    else:
        K11 = kernelfun(A, kerfPara, A)
        K22 = kernelfun(B, kerfPara, B)
        K12 = kernelfun(A, kerfPara, B)
        KH = np.block([[K11, K12], [K12.T, K22]])
        KG = np.block([[K22, -K12.T], [-K12, K11]])
        H = KH + np.block([[c3 * np.eye(m1), np.zeros((m1, m2))],
                           [np.zeros((m2, m1 + m2))]]) + np.ones((m, m))
        G = KG + np.block([[c4 * np.eye(m2), np.zeros((m2, m1))],
                           [np.zeros((m1, m2 + m1))]]) + np.block(
            [[np.ones((m2, m2)), -np.ones((m2, m1))],
             [-np.ones((m1, m2)), np.ones((m1, m1))]])

    # Problema 1
    s = cp.Variable(m)
    obj1 = _quad_form_robust(s, H) - c3 * cp.sum(s[m1:])
    cons1 = [s[m1:] >= 0, s[m1:] <= c1]
    prob1 = cp.Problem(cp.Minimize(obj1), cons1)
    t0 = time.time()
    prob1.solve(solver=_default_solver(cp))
    tf1 = time.time() - t0
    alpha = s.value

    # Problema 2
    ss = cp.Variable(m)
    obj2 = _quad_form_robust(ss, G) - c4 * cp.sum(ss[m2:])
    cons2 = [ss[m2:] >= 0, ss[m2:] <= c2]
    prob2 = cp.Problem(cp.Minimize(obj2), cons2)
    t0 = time.time()
    prob2.solve(solver=_default_solver(cp))
    tf = tf1 + time.time() - t0
    gamma = ss.value

    Sol = {}
    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        w1 = -(A.T @ alpha[:m1] + B.T @ alpha[m1:]) / c3
        b1 = -np.sum(alpha) / c3
        w2 = (-B.T @ gamma[:m2] + A.T @ gamma[m2:]) / c4
        b2 = (-np.sum(gamma[:m2]) + np.sum(gamma[m2:])) / c4
        Sol['w1'] = w1
        Sol['b1'] = b1
        Sol['w2'] = w2
        Sol['b2'] = b2
        w11 = np.sqrt(w1.T @ w1)
        w22 = np.sqrt(w2.T @ w2)
        y1 = TestX @ w1 + b1
        y2 = TestX @ w2 + b2
    else:
        Cmat = np.vstack([A, B])
        Ht = kernelfun(TestX, kerfPara, Cmat)
        y1 = Ht @ alpha + np.sum(alpha)
        H1 = kernelfun(TestX, kerfPara, A)
        H2 = kernelfun(TestX, kerfPara, B)
        y2 = (H2 @ gamma[:m2] - H1 @ gamma[m2:] +
              np.sum(gamma[:m2]) - np.sum(gamma[m2:]))
        w11 = np.sqrt(alpha.T @ KH @ alpha)
        w22 = np.sqrt(gamma.T @ KG @ gamma)

    Sol['time'] = tf
    m1_val = y1 / w11
    m2_val = y2 / w22
    Predict_Y = np.sign(np.abs(m2_val) - np.abs(m1_val))
    Predict_Y[Predict_Y == 0] = 1
    return Predict_Y, Sol, tf, y1, y2


# ===========================================================================
# 5. ITWSVM_osqp  (dual con CVXPY usando solver OSQP)
# ===========================================================================
def ITWSVM_osqp(TestX, DataTrain, FunPara):
    A = DataTrain['A']
    B = DataTrain['B']
    c1 = FunPara['c1']
    c2 = FunPara['c2']
    c3 = FunPara['c3']
    c4 = FunPara['c4']
    kerfPara = FunPara['kerfPara']

    m1 = A.shape[0]
    m2 = B.shape[0]
    m = m1 + m2

    if kerfPara['type'] == 'lin':
        A11 = A @ A.T
        A12 = A @ B.T
        A22 = B @ B.T
        H = np.block([[A11 + c3 * np.eye(m1), A12],
                      [A12.T, A22]]) + np.ones((m, m))
        G = np.block([[A22 + c4 * np.eye(m2), -A12.T],
                      [-A12, A11]]) + np.block(
            [[np.ones((m2, m2)), -np.ones((m2, m1))],
             [-np.ones((m1, m2)), np.ones((m1, m1))]])
    else:
        K11 = kernelfun(A, kerfPara, A)
        K22 = kernelfun(B, kerfPara, B)
        K12 = kernelfun(A, kerfPara, B)
        KH = np.block([[K11, K12], [K12.T, K22]])
        KG = np.block([[K22, -K12.T], [-K12, K11]])
        H = KH + np.block([[c3 * np.eye(m1), np.zeros((m1, m2))],
                           [np.zeros((m2, m1 + m2))]]) + np.ones((m, m))
        G = KG + np.block([[c4 * np.eye(m2), np.zeros((m2, m1))],
                           [np.zeros((m1, m2 + m1))]]) + np.block(
            [[np.ones((m2, m2)), -np.ones((m2, m1))],
             [-np.ones((m1, m2)), np.ones((m1, m1))]])

    # Problema 1
    s = cp.Variable(m)
    obj1 = _quad_form_robust(s, H) - c3 * cp.sum(s[m1:])
    cons1 = [s[m1:] >= 0, s[m1:] <= c1]
    prob1 = cp.Problem(cp.Minimize(obj1), cons1)
    t0 = time.time()
    prob1.solve(solver=cp.OSQP, verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=15000)
    tf1 = time.time() - t0
    alpha = s.value

    # Problema 2
    ss = cp.Variable(m)
    obj2 = _quad_form_robust(ss, G) - c4 * cp.sum(ss[m2:])
    cons2 = [ss[m2:] >= 0, ss[m2:] <= c2]
    prob2 = cp.Problem(cp.Minimize(obj2), cons2)
    t0 = time.time()
    prob2.solve(solver=cp.OSQP, verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=15000)
    tf = tf1 + time.time() - t0
    gamma = ss.value

    Sol = {}
    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        w1 = -(A.T @ alpha[:m1] + B.T @ alpha[m1:]) / c3
        b1 = -np.sum(alpha) / c3
        w2 = (-B.T @ gamma[:m2] + A.T @ gamma[m2:]) / c4
        b2 = (-np.sum(gamma[:m2]) + np.sum(gamma[m2:])) / c4
        Sol['w1'] = w1
        Sol['b1'] = b1
        Sol['w2'] = w2
        Sol['b2'] = b2
        w11 = np.sqrt(w1.T @ w1)
        w22 = np.sqrt(w2.T @ w2)
        y1 = TestX @ w1 + b1
        y2 = TestX @ w2 + b2
    else:
        Cmat = np.vstack([A, B])
        Ht = kernelfun(TestX, kerfPara, Cmat)
        y1 = Ht @ alpha + np.sum(alpha)
        H1 = kernelfun(TestX, kerfPara, A)
        H2 = kernelfun(TestX, kerfPara, B)
        y2 = (H2 @ gamma[:m2] - H1 @ gamma[m2:] +
              np.sum(gamma[:m2]) - np.sum(gamma[m2:]))
        w11 = np.sqrt(alpha.T @ KH @ alpha)
        w22 = np.sqrt(gamma.T @ KG @ gamma)

    Sol['time'] = tf
    m1_val = y1 / w11
    m2_val = y2 / w22
    Predict_Y = np.sign(np.abs(m2_val) - np.abs(m1_val))
    Predict_Y[Predict_Y == 0] = 1
    return Predict_Y, Sol, tf, y1, y2


# ===========================================================================
# 6. ITWSVM_qp  (dual estilo quadprog con CVXPY)
# ===========================================================================
def ITWSVM_qp(TestX, DataTrain, FunPara):
    A = DataTrain['A']
    B = DataTrain['B']
    c1 = FunPara['c1']
    c2 = FunPara['c2']
    c3 = FunPara['c3']
    c4 = FunPara['c4']
    kerfPara = FunPara['kerfPara']

    m1 = A.shape[0]
    m2 = B.shape[0]
    m = m1 + m2

    if kerfPara['type'] == 'lin':
        A11 = A @ A.T
        A12 = A @ B.T
        A22 = B @ B.T
        H = np.block([[A11 + c3 * np.eye(m1), A12],
                      [A12.T, A22]]) + np.ones((m, m))
        G = np.block([[A22 + c4 * np.eye(m2), -A12.T],
                      [-A12, A11]]) + np.block(
            [[np.ones((m2, m2)), -np.ones((m2, m1))],
             [-np.ones((m1, m2)), np.ones((m1, m1))]])
    else:
        K11 = kernelfun(A, kerfPara, A)
        K22 = kernelfun(B, kerfPara, B)
        K12 = kernelfun(A, kerfPara, B)
        KH = np.block([[K11, K12], [K12.T, K22]])
        KG = np.block([[K22, -K12.T], [-K12, K11]])
        H = KH + np.block([[c3 * np.eye(m1), np.zeros((m1, m2))],
                           [np.zeros((m2, m1 + m2))]]) + np.ones((m, m))
        G = KG + np.block([[c4 * np.eye(m2), np.zeros((m2, m1))],
                           [np.zeros((m1, m2 + m1))]]) + np.block(
            [[np.ones((m2, m2)), -np.ones((m2, m1))],
             [-np.ones((m1, m2)), np.ones((m1, m1))]])

    # Ridge para estabilidad (como en el original)
    ridge = 1e-10
    H = (H + H.T) / 2 + ridge * np.eye(m)
    G = (G + G.T) / 2 + ridge * np.eye(m)

    # Problema 1
    s = cp.Variable(m)
    obj1 = _quad_form_robust(s, H) - c3 * cp.sum(s[m1:])
    cons1 = [s[m1:] >= 0, s[m1:] <= c1]
    prob1 = cp.Problem(cp.Minimize(obj1), cons1)
    t0 = time.time()
    prob1.solve(solver=_default_solver(cp))
    tf1 = time.time() - t0
    alpha = s.value

    # Problema 2
    ss = cp.Variable(m)
    obj2 = _quad_form_robust(ss, G) - c4 * cp.sum(ss[m2:])
    cons2 = [ss[m2:] >= 0, ss[m2:] <= c2]
    prob2 = cp.Problem(cp.Minimize(obj2), cons2)
    t0 = time.time()
    prob2.solve(solver=_default_solver(cp))
    tf = tf1 + time.time() - t0
    gamma = ss.value

    Sol = {}
    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        w1 = -(A.T @ alpha[:m1] + B.T @ alpha[m1:]) / c3
        b1 = -np.sum(alpha) / c3
        w2 = (-B.T @ gamma[:m2] + A.T @ gamma[m2:]) / c4
        b2 = (-np.sum(gamma[:m2]) + np.sum(gamma[m2:])) / c4
        Sol['w1'] = w1
        Sol['b1'] = b1
        Sol['w2'] = w2
        Sol['b2'] = b2
        w11 = np.sqrt(w1.T @ w1)
        w22 = np.sqrt(w2.T @ w2)
        y1 = TestX @ w1 + b1
        y2 = TestX @ w2 + b2
    else:
        Cmat = np.vstack([A, B])
        Ht = kernelfun(TestX, kerfPara, Cmat)
        y1 = Ht @ alpha + np.sum(alpha)
        H1 = kernelfun(TestX, kerfPara, A)
        H2 = kernelfun(TestX, kerfPara, B)
        y2 = (H2 @ gamma[:m2] - H1 @ gamma[m2:] +
              np.sum(gamma[:m2]) - np.sum(gamma[m2:]))
        w11 = np.sqrt(alpha.T @ KH @ alpha)
        w22 = np.sqrt(gamma.T @ KG @ gamma)

    Sol['time'] = tf
    m1_val = y1 / w11
    m2_val = y2 / w22
    Predict_Y = np.sign(np.abs(m2_val) - np.abs(m1_val))
    Predict_Y[Predict_Y == 0] = 1
    return Predict_Y, Sol, tf, y1, y2


# ===========================================================================
# 7. ITWSVM_prim_cvx  (formulacion primal con CVXPY)
# ===========================================================================
def ITWSVM_prim_cvx(TestX, DataTrain, P):
    A = DataTrain['A']
    B = DataTrain['B']

    mA, n = A.shape
    mB = B.shape[0]
    mT = TestX.shape[0]

    c1 = P['c1']
    c2 = P['c2']
    c3 = P['c3']
    c4 = P['c4']

    eA = np.ones(mA)
    eB = np.ones(mB)

    t0 = time.time()

    # Modelo 1: (w1, b1)
    w1 = cp.Variable(n)
    b1 = cp.Variable()
    xi2 = cp.Variable(mB, nonneg=True)
    Eta1 = cp.Variable(mA)
    obj1 = 0.5 * cp.sum_squares(Eta1) + 0.5 * c3 * cp.sum_squares(cp.hstack([w1, b1])) + c1 * cp.sum(xi2)
    cons1 = [A @ w1 + b1 * eA == Eta1,
             -B @ w1 - b1 * eB >= eB - xi2]
    prob1 = cp.Problem(cp.Minimize(obj1), cons1)
    prob1.solve(solver=_default_solver(cp))
    obj1_val = prob1.value
    status1 = prob1.status

    # Modelo 2: (w2, b2)
    w2 = cp.Variable(n)
    b2 = cp.Variable()
    xi1 = cp.Variable(mA, nonneg=True)
    Eta2 = cp.Variable(mB)
    obj2 = 0.5 * cp.sum_squares(Eta2) + 0.5 * c4 * cp.sum_squares(cp.hstack([w2, b2])) + c2 * cp.sum(xi1)
    cons2 = [B @ w2 + b2 * eB == Eta2,
             A @ w2 + b2 * eA >= eA - xi1]
    prob2 = cp.Problem(cp.Minimize(obj2), cons2)
    prob2.solve(solver=_default_solver(cp))
    obj2_val = prob2.value
    status2 = prob2.status

    tf = time.time() - t0

    f1 = TestX @ w1.value + float(b1.value)
    f2 = TestX @ w2.value + float(b2.value)

    norm1 = np.linalg.norm(w1.value)
    norm2 = np.linalg.norm(w2.value)
    tol = 1e-10
    if norm1 < tol:
        norm1 = tol
    if norm2 < tol:
        norm2 = tol

    dist1 = np.abs(f1) / norm1
    dist2 = np.abs(f2) / norm2

    Predict_Y = np.ones(mT)
    Predict_Y[dist2 < dist1] = -1

    Sol = {
        'w1': w1.value, 'b1': float(b1.value), 'obj1': obj1_val, 'status1': status1,
        'w2': w2.value, 'b2': float(b2.value), 'obj2': obj2_val, 'status2': status2,
        'dist1': dist1, 'dist2': dist2, 'time': tf
    }
    return Predict_Y, Sol


# ===========================================================================
# 8. OneP_Imp_TWSVM  (un solo problema con SOR)
# ===========================================================================
def OneP_Imp_TWSVM(TestX, DataTrain, FunPara):
    A = DataTrain['A']
    B = DataTrain['B']
    c1 = FunPara['c1']
    c3 = FunPara['c2']
    kerfPara = FunPara['kerfPara']

    m1 = A.shape[0]
    m2 = B.shape[0]
    m = m1 + m2

    if kerfPara['type'] == 'lin':
        A11 = A @ A.T
        A12 = A @ B.T
        A22 = B @ B.T
        H = np.block([[A11 + c3 * np.eye(m1), A12],
                      [A12.T, A22]]) + np.ones((m, m))
    else:
        K11 = kernelfun(A, kerfPara, A)
        K22 = kernelfun(B, kerfPara, B)
        K12 = kernelfun(A, kerfPara, B)
        KH = np.block([[K11, K12], [K12.T, K22]])
        H = KH + np.block([[c3 * np.eye(m1), np.zeros((m1, m2))],
                             [np.zeros((m2, m1 + m2))]]) + np.ones((m, m))

    vec1 = np.hstack([np.zeros(m1), c3 * np.ones(m2)])
    t0 = time.time()
    alpha = qpSOR_m(H, vec1, 0.5, m1, c1, 0.0004)
    Tf = time.time() - t0

    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        w1 = -(A.T @ alpha[:m1] + B.T @ alpha[m1:]) / c3
        b1 = -np.sum(alpha) / c3
        w11 = np.sqrt(w1.T @ w1)
        y1 = TestX @ w1 + b1
    else:
        Cmat = np.vstack([A, B])
        Ht = kernelfun(TestX, kerfPara, Cmat)
        y1 = Ht @ alpha + np.sum(alpha)
        w11 = np.sqrt(alpha.T @ KH @ alpha)

    Predic_y1 = y1
    Predic_y2 = y1 / w11
    return Predic_y1, Predic_y2, Tf


# ===========================================================================
# 9. OneP_Imp_TWSVM_cvx
# ===========================================================================
def OneP_Imp_TWSVM_cvx(TestX, DataTrain, FunPara):
    A = DataTrain['A']
    B = DataTrain['B']
    c1 = FunPara['c1']
    c3 = FunPara['c2']
    kerfPara = FunPara['kerfPara']

    m1 = A.shape[0]
    m2 = B.shape[0]
    m = m1 + m2

    if kerfPara['type'] == 'lin':
        A11 = A @ A.T
        A12 = A @ B.T
        A22 = B @ B.T
        H = np.block([[A11 + c3 * np.eye(m1), A12],
                      [A12.T, A22]]) + np.ones((m, m))
    else:
        K11 = kernelfun(A, kerfPara, A)
        K22 = kernelfun(B, kerfPara, B)
        K12 = kernelfun(A, kerfPara, B)
        KH = np.block([[K11, K12], [K12.T, K22]])
        H = KH + np.block([[c3 * np.eye(m1), np.zeros((m1, m2))],
                             [np.zeros((m2, m1 + m2))]]) + np.ones((m, m))

    s = cp.Variable(m)
    obj = _quad_form_robust(s, H) - c3 * cp.sum(s[m1:])
    cons = [s[m1:] >= 0, s[m1:] <= c1]
    prob = cp.Problem(cp.Minimize(obj), cons)
    t0 = time.time()
    prob.solve(solver=_default_solver(cp))
    Tf = time.time() - t0
    alpha = s.value

    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        w1 = -(A.T @ alpha[:m1] + B.T @ alpha[m1:]) / c3
        b1 = -np.sum(alpha) / c3
        w11 = np.sqrt(w1.T @ w1)
        y1 = TestX @ w1 + b1
    else:
        Cmat = np.vstack([A, B])
        Ht = kernelfun(TestX, kerfPara, Cmat)
        y1 = Ht @ alpha + np.sum(alpha)
        w11 = np.sqrt(alpha.T @ KH @ alpha)

    Predic_y1 = y1
    Predic_y2 = y1 / w11
    return Predic_y1, Predic_y2, Tf


# ===========================================================================
# 10. OneP_Imp_TWSVM_osqp
# ===========================================================================
def OneP_Imp_TWSVM_osqp(TestX, DataTrain, FunPara):
    A = DataTrain['A']
    B = DataTrain['B']
    c1 = FunPara['c1']
    c3 = FunPara['c2']
    kerfPara = FunPara['kerfPara']

    m1 = A.shape[0]
    m2 = B.shape[0]
    m = m1 + m2

    if kerfPara['type'] == 'lin':
        A11 = A @ A.T
        A12 = A @ B.T
        A22 = B @ B.T
        H = np.block([[A11 + c3 * np.eye(m1), A12],
                      [A12.T, A22]]) + np.ones((m, m))
    else:
        K11 = kernelfun(A, kerfPara, A)
        K22 = kernelfun(B, kerfPara, B)
        K12 = kernelfun(A, kerfPara, B)
        KH = np.block([[K11, K12], [K12.T, K22]])
        H = KH + np.block([[c3 * np.eye(m1), np.zeros((m1, m2))],
                             [np.zeros((m2, m1 + m2))]]) + np.ones((m, m))

    s = cp.Variable(m)
    obj = _quad_form_robust(s, H) - c3 * cp.sum(s[m1:])
    cons = [s[m1:] >= 0, s[m1:] <= c1]
    prob = cp.Problem(cp.Minimize(obj), cons)
    t0 = time.time()
    prob.solve(solver=cp.OSQP, verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=15000)
    Tf = time.time() - t0
    alpha = s.value

    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        w1 = -(A.T @ alpha[:m1] + B.T @ alpha[m1:]) / c3
        b1 = -np.sum(alpha) / c3
        w11 = np.sqrt(w1.T @ w1)
        y1 = TestX @ w1 + b1
    else:
        Cmat = np.vstack([A, B])
        Ht = kernelfun(TestX, kerfPara, Cmat)
        y1 = Ht @ alpha + np.sum(alpha)
        w11 = np.sqrt(alpha.T @ KH @ alpha)

    Predic_y1 = y1
    Predic_y2 = y1 / w11
    return Predic_y1, Predic_y2, Tf


# ===========================================================================
# 11. OneP_Imp_Birth_SVM  (un solo problema con SOR)
# ===========================================================================
def OneP_Imp_Birth_SVM(TestX, DataTrain, FunPara):
    A = DataTrain['A']
    B = DataTrain['B']
    c2 = FunPara['c1']
    c4 = FunPara['c2']
    kerfPara = FunPara['kerfPara']

    m1 = A.shape[0]
    m2 = B.shape[0]
    m = m1 + m2

    if kerfPara['type'] == 'lin':
        A11 = A @ A.T
        A12 = A @ B.T
        A22 = B @ B.T
        G = np.block([[A22 + c4 * np.eye(m2), -A12.T],
                      [-A12, A11]]) + np.block(
            [[np.ones((m2, m2)), -np.ones((m2, m1))],
             [-np.ones((m1, m2)), np.ones((m1, m1))]])
    else:
        K11 = kernelfun(A, kerfPara, A)
        K22 = kernelfun(B, kerfPara, B)
        K12 = kernelfun(A, kerfPara, B)
        KG = np.block([[K22, -K12.T], [-K12, K11]])
        G = KG + np.block([[c4 * np.eye(m2), np.zeros((m2, m1))],
                           [np.zeros((m1, m2 + m1))]]) + np.block(
            [[np.ones((m2, m2)), -np.ones((m2, m1))],
             [-np.ones((m1, m2)), np.ones((m1, m1))]])

    vec2 = np.hstack([np.zeros(m2), c4 * np.ones(m1)])
    t0 = time.time()
    gamma = qpSOR_m(G, vec2, 0.5, m2, c2, 0.0004)
    Tf = time.time() - t0

    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        w2 = (-B.T @ gamma[:m2] + A.T @ gamma[m2:]) / c4
        b2 = (-np.sum(gamma[:m2]) + np.sum(gamma[m2:])) / c4
        w22 = np.sqrt(w2.T @ w2)
        y2 = TestX @ w2 + b2
    else:
        H1 = kernelfun(TestX, kerfPara, A)
        H2 = kernelfun(TestX, kerfPara, B)
        y2 = (H2 @ gamma[:m2] - H1 @ gamma[m2:] +
              np.sum(gamma[:m2]) - np.sum(gamma[m2:]))
        w22 = np.sqrt(gamma.T @ KG @ gamma)

    Predic_y = y2 / w22
    return Predic_y, Tf


# ===========================================================================
# 12. OneP_Imp_Birth_SVM_cvx
# ===========================================================================
def OneP_Imp_Birth_SVM_cvx(TestX, DataTrain, FunPara):
    A = DataTrain['A']
    B = DataTrain['B']
    c2 = FunPara['c1']
    c4 = FunPara['c2']
    kerfPara = FunPara['kerfPara']

    m1 = A.shape[0]
    m2 = B.shape[0]
    m = m1 + m2

    if kerfPara['type'] == 'lin':
        A11 = A @ A.T
        A12 = A @ B.T
        A22 = B @ B.T
        G = np.block([[A22 + c4 * np.eye(m2), -A12.T],
                      [-A12, A11]]) + np.block(
            [[np.ones((m2, m2)), -np.ones((m2, m1))],
             [-np.ones((m1, m2)), np.ones((m1, m1))]])
    else:
        K11 = kernelfun(A, kerfPara, A)
        K22 = kernelfun(B, kerfPara, B)
        K12 = kernelfun(A, kerfPara, B)
        KG = np.block([[K22, -K12.T], [-K12, K11]])
        G = KG + np.block([[c4 * np.eye(m2), np.zeros((m2, m1))],
                           [np.zeros((m1, m2 + m1))]]) + np.block(
            [[np.ones((m2, m2)), -np.ones((m2, m1))],
             [-np.ones((m1, m2)), np.ones((m1, m1))]])

    ss = cp.Variable(m)
    obj = _quad_form_robust(ss, G) - c4 * cp.sum(ss[m2:])
    cons = [ss[m2:] >= 0, ss[m2:] <= c2]
    prob = cp.Problem(cp.Minimize(obj), cons)
    t0 = time.time()
    prob.solve(solver=_default_solver(cp))
    Tf = time.time() - t0
    gamma = ss.value

    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        w2 = (-B.T @ gamma[:m2] + A.T @ gamma[m2:]) / c4
        b2 = (-np.sum(gamma[:m2]) + np.sum(gamma[m2:])) / c4
        w22 = np.sqrt(w2.T @ w2)
        y2 = TestX @ w2 + b2
    else:
        H1 = kernelfun(TestX, kerfPara, A)
        H2 = kernelfun(TestX, kerfPara, B)
        y2 = (H2 @ gamma[:m2] - H1 @ gamma[m2:] +
              np.sum(gamma[:m2]) - np.sum(gamma[m2:]))
        w22 = np.sqrt(gamma.T @ KG @ gamma)

    Predic_y = y2 / w22
    return Predic_y, Tf


# ===========================================================================
# 13. OneP_Imp_Birth_SVM_osqp
# ===========================================================================
def OneP_Imp_Birth_SVM_osqp(TestX, DataTrain, FunPara):
    A = DataTrain['A']
    B = DataTrain['B']
    c2 = FunPara['c1']
    c4 = FunPara['c2']
    kerfPara = FunPara['kerfPara']

    m1 = A.shape[0]
    m2 = B.shape[0]
    m = m1 + m2

    if kerfPara['type'] == 'lin':
        A11 = A @ A.T
        A12 = A @ B.T
        A22 = B @ B.T
        G = np.block([[A22 + c4 * np.eye(m2), -A12.T],
                      [-A12, A11]]) + np.block(
            [[np.ones((m2, m2)), -np.ones((m2, m1))],
             [-np.ones((m1, m2)), np.ones((m1, m1))]])
    else:
        K11 = kernelfun(A, kerfPara, A)
        K22 = kernelfun(B, kerfPara, B)
        K12 = kernelfun(A, kerfPara, B)
        KG = np.block([[K22, -K12.T], [-K12, K11]])
        G = KG + np.block([[c4 * np.eye(m2), np.zeros((m2, m1))],
                           [np.zeros((m1, m2 + m1))]]) + np.block(
            [[np.ones((m2, m2)), -np.ones((m2, m1))],
             [-np.ones((m1, m2)), np.ones((m1, m1))]])

    ss = cp.Variable(m)
    obj = _quad_form_robust(ss, G) - c4 * cp.sum(ss[m2:])
    cons = [ss[m2:] >= 0, ss[m2:] <= c2]
    prob = cp.Problem(cp.Minimize(obj), cons)
    t0 = time.time()
    prob.solve(solver=cp.OSQP, verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=15000)
    Tf = time.time() - t0
    gamma = ss.value

    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        w2 = (-B.T @ gamma[:m2] + A.T @ gamma[m2:]) / c4
        b2 = (-np.sum(gamma[:m2]) + np.sum(gamma[m2:])) / c4
        w22 = np.sqrt(w2.T @ w2)
        y2 = TestX @ w2 + b2
    else:
        H1 = kernelfun(TestX, kerfPara, A)
        H2 = kernelfun(TestX, kerfPara, B)
        y2 = (H2 @ gamma[:m2] - H1 @ gamma[m2:] +
              np.sum(gamma[:m2]) - np.sum(gamma[m2:]))
        w22 = np.sqrt(gamma.T @ KG @ gamma)

    Predic_y = y2 / w22
    return Predic_y, Tf


# ===========================================================================
# 14. OneP_Imp_Birth_SVM_qp  (estilo quadprog con CVXPY)
# ===========================================================================
def OneP_Imp_Birth_SVM_qp(TestX, DataTrain, FunPara):
    A = DataTrain['A']
    B = DataTrain['B']
    c2 = FunPara['c1']
    c4 = FunPara['c2']
    kerfPara = FunPara['kerfPara']

    m1 = A.shape[0]
    m2 = B.shape[0]
    m = m1 + m2

    if kerfPara['type'] == 'lin':
        A11 = A @ A.T
        A12 = A @ B.T
        A22 = B @ B.T
        G = np.block([[A22 + c4 * np.eye(m2), -A12.T],
                      [-A12, A11]]) + np.block(
            [[np.ones((m2, m2)), -np.ones((m2, m1))],
             [-np.ones((m1, m2)), np.ones((m1, m1))]])
    else:
        K11 = kernelfun(A, kerfPara, A)
        K22 = kernelfun(B, kerfPara, B)
        K12 = kernelfun(A, kerfPara, B)
        KG = np.block([[K22, -K12.T], [-K12, K11]])
        G = KG + np.block([[c4 * np.eye(m2), np.zeros((m2, m1))],
                           [np.zeros((m1, m2 + m1))]]) + np.block(
            [[np.ones((m2, m2)), -np.ones((m2, m1))],
             [-np.ones((m1, m2)), np.ones((m1, m1))]])

    ridge = 1e-10
    G = (G + G.T) / 2 + ridge * np.eye(m)

    ss = cp.Variable(m)
    obj = _quad_form_robust(ss, G) - c4 * cp.sum(ss[m2:])
    cons = [ss[m2:] >= 0, ss[m2:] <= c2]
    prob = cp.Problem(cp.Minimize(obj), cons)
    t0 = time.time()
    prob.solve(solver=_default_solver(cp))
    Tf = time.time() - t0
    gamma = ss.value

    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        w2 = (-B.T @ gamma[:m2] + A.T @ gamma[m2:]) / c4
        b2 = (-np.sum(gamma[:m2]) + np.sum(gamma[m2:])) / c4
        w22 = np.sqrt(w2.T @ w2)
        y2 = TestX @ w2 + b2
    else:
        H1 = kernelfun(TestX, kerfPara, A)
        H2 = kernelfun(TestX, kerfPara, B)
        y2 = (H2 @ gamma[:m2] - H1 @ gamma[m2:] +
              np.sum(gamma[:m2]) - np.sum(gamma[m2:]))
        w22 = np.sqrt(gamma.T @ KG @ gamma)

    Predic_y = y2 / w22
    return Predic_y, Tf


# ===========================================================================
# DEMO
# ===========================================================================
