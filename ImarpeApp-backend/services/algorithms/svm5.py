"""
TWSVM_MATLAB_TO_PYTHON
======================
Traduccion fiel a Python de los algoritmos TWSVM (Twin SVM),
TWSVM One-Problem, Birth SVM y TBSVM, originalmente en MATLAB.

Archivos cubiertos:
  1. kernelfun.m
  2. qpSOR.m
  3. TWSVM_sor.m           (completo con SOR)
  4. TWSVM_cvx.m           (completo con CVX)
  5. TWSVM_qp.m            (completo con quadprog)
  6. TWSVM_osqp.m          (completo con OSQP)
  7. TWSVM_prim_cvx.m      (primal con CVX)
  8. TWSVM_OneP.m          (One-Problem con SOR)
  9. TWSVM_OneP_qp.m       (One-Problem con quadprog)
  10. TWSVM_OneP_osqp.m    (One-Problem con OSQP)
  11. Birth_SVM_OneP.m     (Birth One-Problem con SOR)
  12. Birth_SVM_OneP_osqp.m (Birth One-Problem con OSQP)
  13. TBSVM_OvA_primal_cvx.m (TBSVM primal con CVX)

Dependencias: numpy, cvxpy
  pip install numpy cvxpy

Referencias:
  Jayadeva et al. (2007). Twin support vector machines for pattern
  classification. IEEE TPAMI.

  Shao et al. (2011). Improvements on twin support vector machines.
  IEEE TNN.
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


# ===========================================================================
# 1. kernelfun
# ===========================================================================
def kernelfun(Xtrain, kerfPara, Xt=None):
    """Construye la matriz de kernel."""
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
        omega = Xtrain @ Xtrain.T if Xt is None else Xtrain @ Xt.T
    elif kernel_type == 'poly':
        if Xt is None:
            omega = (Xtrain @ Xtrain.T + kernel_pars[0]) ** kernel_pars[1]
        else:
            omega = (Xtrain @ Xt.T + kernel_pars[0]) ** kernel_pars[1]
    else:
        raise ValueError(f"Tipo de kernel desconocido: {kernel_type}")
    return omega


# ===========================================================================
# 2. qpSOR  (SOR para QP con caja 0 <= alpha <= C)
# ===========================================================================
def qpSOR(Q, t, C, smallvalue):
    """
    Resuelve: min 0.5*alpha^T*Q*alpha - e^T*alpha
              s.t. 0 <= alpha <= C*e
    """
    m, n = Q.shape
    alpha0 = np.zeros((m, 1))
    L = np.tril(Q)
    E = np.diag(Q).reshape(-1, 1)
    twinalpha = alpha0.copy()

    for j in range(n):
        q_dot = float(Q[j, :].reshape(1, -1) @ twinalpha)
        l_dot = float(L[j, :].reshape(1, -1) @ (twinalpha - alpha0))
        twinalpha[j, 0] = alpha0[j, 0] - (t / E[j, 0]) * (q_dot - 1.0 + l_dot)
        if twinalpha[j, 0] < 0:
            twinalpha[j, 0] = 0
        elif twinalpha[j, 0] > C:
            twinalpha[j, 0] = C

    alpha = np.hstack([alpha0, twinalpha])
    while np.linalg.norm(alpha[:, 1] - alpha[:, 0]) > smallvalue:
        for j in range(n):
            q_dot = float(Q[j, :].reshape(1, -1) @ twinalpha)
            l_dot = float(L[j, :].reshape(1, -1) @ (twinalpha - alpha[:, 1].reshape(-1, 1)))
            twinalpha[j, 0] = alpha[j, 1] - (t / E[j, 0]) * (q_dot - 1.0 + l_dot)
            if twinalpha[j, 0] < 0:
                twinalpha[j, 0] = 0
            elif twinalpha[j, 0] > C:
                twinalpha[j, 0] = C
        alpha = np.hstack([alpha[:, 1].reshape(-1, 1), twinalpha])

    return alpha[:, 1]


# ===========================================================================
# 3. TWSVM_sor  (completo con SOR)
# ===========================================================================
def TWSVM_sor(TestX, DataTrain, FunPara):
    Xpos = DataTrain['A']
    Xneg = DataTrain['B']
    cpos = FunPara['c1']
    cneg = FunPara['c2']
    eps1 = FunPara['c3']
    eps2 = FunPara['c4']
    kerfPara = FunPara['kerfPara']
    m1, m2 = Xpos.shape[0], Xneg.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)

    if kerfPara['type'] == 'lin':
        H = np.hstack([Xpos, e1.reshape(-1, 1)])
        G = np.hstack([Xneg, e2.reshape(-1, 1)])
    else:
        X = np.vstack([Xpos, Xneg])
        H = np.hstack([kernelfun(Xpos, kerfPara, X), e1.reshape(-1, 1)])
        G = np.hstack([kernelfun(Xneg, kerfPara, X), e2.reshape(-1, 1)])

    HH = H.T @ H + eps1 * np.eye(H.shape[1])
    HHG = np.linalg.solve(HH, G.T)
    kerG1 = G @ HHG
    kerG1 = (kerG1 + kerG1.T) / 2

    t0 = time.time()
    alpha = qpSOR(kerG1, 0.5, cpos, 0.0003)
    tf1 = time.time() - t0
    vpos = -HHG @ alpha

    QQ = G.T @ G + eps2 * np.eye(G.shape[1])
    QQP = np.linalg.solve(QQ, H.T)
    kerH1 = H @ QQP
    kerH1 = (kerH1 + kerH1.T) / 2

    t0 = time.time()
    gamma = qpSOR(kerH1, 0.5, cneg, 0.0003)
    tf = tf1 + time.time() - t0
    vneg = QQP @ gamma

    w1 = vpos[:-1]
    b1 = float(vpos[-1])
    w2 = vneg[:-1]
    b2 = float(vneg[-1])

    m = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        Ht = TestX
        w11 = np.sqrt(float(w1.T @ w1))
        w22 = np.sqrt(float(w2.T @ w2))
    else:
        C = np.vstack([Xpos, Xneg])
        Ht = kernelfun(TestX, kerfPara, C)
        KCC = kernelfun(C, kerfPara, C)
        w11 = np.sqrt(max(float(w1.T @ KCC @ w1), 0))
        w22 = np.sqrt(max(float(w2.T @ KCC @ w2), 0))

    y1 = Ht @ w1 + b1
    y2 = Ht @ w2 + b2
    Predict_Y = np.sign(np.abs(y2) / w22 - np.abs(y1) / w11)
    Predict_Y[Predict_Y == 0] = 1
    return Predict_Y, w1, w2, b1, b2, tf, alpha, gamma


# ===========================================================================
# 4. TWSVM_cvx  (completo con CVX)
# ===========================================================================
def TWSVM_cvx(TestX, DataTrain, FunPara):
    cp = _check_cvxpy()
    Xpos = DataTrain['A']
    Xneg = DataTrain['B']
    cpos = FunPara['c1']
    cneg = FunPara['c2']
    eps1 = FunPara['c3']
    eps2 = FunPara['c4']
    kerfPara = FunPara['kerfPara']
    m1, m2 = Xpos.shape[0], Xneg.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)
    nTest = TestX.shape[0]

    if kerfPara['type'] == 'lin':
        H = np.hstack([Xpos, e1.reshape(-1, 1)])
        G = np.hstack([Xneg, e2.reshape(-1, 1)])
        Xall = None
    else:
        Xall = np.vstack([Xpos, Xneg])
        H = np.hstack([kernelfun(Xpos, kerfPara, Xall), e1.reshape(-1, 1)])
        G = np.hstack([kernelfun(Xneg, kerfPara, Xall), e2.reshape(-1, 1)])

    HH = H.T @ H + eps1 * np.eye(H.shape[1])
    HHG = np.linalg.solve(HH, G.T)
    kerG1 = G @ HHG
    kerG1 = (kerG1 + kerG1.T) / 2

    s2 = cp.Variable(m2)
    obj1 = 0.5 * cp.quad_form(s2, kerG1) - cp.sum(s2)
    cons1 = [s2 >= 0, s2 <= cpos]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj1), cons1).solve(solver=_default_solver(cp))
    tf1 = time.time() - t0
    alpha = s2.value
    vpos = -HHG @ alpha

    QQ = G.T @ G + eps2 * np.eye(G.shape[1])
    QQP = np.linalg.solve(QQ, H.T)
    kerH1 = H @ QQP
    kerH1 = (kerH1 + kerH1.T) / 2

    s1 = cp.Variable(m1)
    obj2 = 0.5 * cp.quad_form(s1, kerH1) - cp.sum(s1)
    cons2 = [s1 >= 0, s1 <= cneg]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj2), cons2).solve(solver=_default_solver(cp))
    tf2 = time.time() - t0
    gamma = s1.value
    vneg = QQP @ gamma
    tf = tf1 + tf2

    w1 = vpos[:-1]
    b1 = float(vpos[-1])
    w2 = vneg[:-1]
    b2 = float(vneg[-1])

    if kerfPara['type'] == 'lin':
        F1 = TestX @ w1 + b1
        F2 = TestX @ w2 + b2
        nw1 = np.linalg.norm(w1)
        nw2 = np.linalg.norm(w2)
    else:
        Ktest = kernelfun(TestX, kerfPara, Xall)
        Kref = kernelfun(Xall, kerfPara, Xall)
        Kref = (Kref + Kref.T) / 2
        F1 = Ktest @ w1 + b1
        F2 = Ktest @ w2 + b2
        nw1 = np.sqrt(max(float(w1.T @ Kref @ w1), 0))
        nw2 = np.sqrt(max(float(w2.T @ Kref @ w2), 0))

    tol = 1e-10
    nw1 = max(nw1, tol)
    nw2 = max(nw2, tol)
    dist1 = np.abs(F1) / nw1
    dist2 = np.abs(F2) / nw2
    Predict_Y = np.ones(nTest)
    Predict_Y[dist2 < dist1] = -1

    W1_alp = -alpha.T @ G @ vpos if kerfPara['type'] == 'rbf' else []
    W2_gam = gamma.T @ H @ vneg if kerfPara['type'] == 'rbf' else []

    Sol = {'w1': w1, 'b1': b1, 'w2': w2, 'b2': b2,
           's1': gamma, 's2': alpha, 'dist1': dist1, 'dist2': dist2, 'time': tf}
    return Predict_Y, Sol, tf, W1_alp, W2_gam


# ===========================================================================
# 5. TWSVM_qp  (completo con quadprog)
# ===========================================================================
def TWSVM_qp(TestX, DataTrain, FunPara):
    cp = _check_cvxpy()
    Xpos = DataTrain['A']
    Xneg = DataTrain['B']
    cpos = FunPara['c1']
    cneg = FunPara['c2']
    eps1 = FunPara['c3']
    eps2 = FunPara['c4']
    kerfPara = FunPara['kerfPara']
    m1, m2 = Xpos.shape[0], Xneg.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)
    mTest = TestX.shape[0]

    if kerfPara['type'] == 'lin':
        Htr = np.hstack([Xpos, e1.reshape(-1, 1)])
        Gtr = np.hstack([Xneg, e2.reshape(-1, 1)])
        Cref = None
    else:
        Cref = np.vstack([Xpos, Xneg])
        Htr = np.hstack([kernelfun(Xpos, kerfPara, Cref), e1.reshape(-1, 1)])
        Gtr = np.hstack([kernelfun(Xneg, kerfPara, Cref), e2.reshape(-1, 1)])

    HH = Htr.T @ Htr + eps1 * np.eye(Htr.shape[1])
    HHG = np.linalg.solve(HH, Gtr.T)
    K1 = Gtr @ HHG
    K1 = (K1 + K1.T) / 2

    alpha_var = cp.Variable(m2)
    obj1 = 0.5 * cp.quad_form(alpha_var, K1) - np.ones(m2) @ alpha_var
    cons1 = [alpha_var >= 0, alpha_var <= cpos]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj1), cons1).solve(solver=_default_solver(cp))
    tf1 = time.time() - t0
    alpha = alpha_var.value
    vpos = -HHG @ alpha

    QQ = Gtr.T @ Gtr + eps2 * np.eye(Gtr.shape[1])
    QQH = np.linalg.solve(QQ, Htr.T)
    K2 = Htr @ QQH
    K2 = (K2 + K2.T) / 2

    gamma_var = cp.Variable(m1)
    obj2 = 0.5 * cp.quad_form(gamma_var, K2) - np.ones(m1) @ gamma_var
    cons2 = [gamma_var >= 0, gamma_var <= cneg]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj2), cons2).solve(solver=_default_solver(cp))
    tf2 = time.time() - t0
    gamma = gamma_var.value
    vneg = QQH @ gamma
    tf = tf1 + tf2

    w1 = vpos[:-1]
    b1 = float(vpos[-1])
    w2 = vneg[:-1]
    b2 = float(vneg[-1])

    if kerfPara['type'] == 'lin':
        y1 = TestX @ w1 + b1
        y2 = TestX @ w2 + b2
        n1 = np.linalg.norm(w1)
        n2 = np.linalg.norm(w2)
    else:
        Kte = kernelfun(TestX, kerfPara, Cref)
        Kref = kernelfun(Cref, kerfPara, Cref)
        Kref = (Kref + Kref.T) / 2
        y1 = Kte @ w1 + b1
        y2 = Kte @ w2 + b2
        n1 = np.sqrt(max(float(w1.T @ Kref @ w1), 0))
        n2 = np.sqrt(max(float(w2.T @ Kref @ w2), 0))

    tol = 1e-10
    n1 = max(n1, tol)
    n2 = max(n2, tol)
    dist1 = np.abs(y1) / n1
    dist2 = np.abs(y2) / n2
    Predict_Y = np.ones(mTest)
    Predict_Y[dist2 < dist1] = -1

    Sol = {'w1': w1, 'b1': b1, 'w2': w2, 'b2': b2,
           'alpha': alpha, 'gamma': gamma, 'dist1': dist1, 'dist2': dist2, 'time': tf}
    return Predict_Y, Sol, tf, alpha, gamma


# ===========================================================================
# 6. TWSVM_osqp  (completo con OSQP)
# ===========================================================================
def TWSVM_osqp(TestX, DataTrain, FunPara):
    cp = _check_cvxpy()
    Xpos = DataTrain['A']
    Xneg = DataTrain['B']
    cpos = FunPara['c1']
    cneg = FunPara['c2']
    reg1 = FunPara['c3']
    reg2 = FunPara['c4']
    kerfPara = FunPara['kerfPara']
    m1, m2 = Xpos.shape[0], Xneg.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)
    nTest = TestX.shape[0]

    if kerfPara['type'] == 'lin':
        Htr = np.hstack([Xpos, e1.reshape(-1, 1)])
        Gtr = np.hstack([Xneg, e2.reshape(-1, 1)])
        Cref = None
    else:
        Cref = np.vstack([Xpos, Xneg])
        Htr = np.hstack([kernelfun(Xpos, kerfPara, Cref), e1.reshape(-1, 1)])
        Gtr = np.hstack([kernelfun(Xneg, kerfPara, Cref), e2.reshape(-1, 1)])

    HH = Htr.T @ Htr + reg1 * np.eye(Htr.shape[1])
    HHG = np.linalg.solve(HH, Gtr.T)
    K1 = Gtr @ HHG
    K1 = (K1 + K1.T) / 2

    alpha_var = cp.Variable(m2)
    obj1 = 0.5 * cp.quad_form(alpha_var, K1) - np.ones(m2) @ alpha_var
    cons1 = [alpha_var >= 0, alpha_var <= cpos]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj1), cons1).solve(solver=cp.OSQP, verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=20000)
    tf1 = time.time() - t0
    alpha = alpha_var.value
    vpos = -HHG @ alpha

    QQ = Gtr.T @ Gtr + reg2 * np.eye(Gtr.shape[1])
    QQH = np.linalg.solve(QQ, Htr.T)
    K2 = Htr @ QQH
    K2 = (K2 + K2.T) / 2

    gamma_var = cp.Variable(m1)
    obj2 = 0.5 * cp.quad_form(gamma_var, K2) - np.ones(m1) @ gamma_var
    cons2 = [gamma_var >= 0, gamma_var <= cneg]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj2), cons2).solve(solver=cp.OSQP, verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=20000)
    tf2 = time.time() - t0
    gamma = gamma_var.value
    vneg = QQH @ gamma
    tf = tf1 + tf2

    w1 = vpos[:-1]
    b1 = float(vpos[-1])
    w2 = vneg[:-1]
    b2 = float(vneg[-1])

    if kerfPara['type'] == 'lin':
        y1 = TestX @ w1 + b1
        y2 = TestX @ w2 + b2
        n1 = np.linalg.norm(w1)
        n2 = np.linalg.norm(w2)
    else:
        Kte = kernelfun(TestX, kerfPara, Cref)
        Kref = kernelfun(Cref, kerfPara, Cref)
        Kref = (Kref + Kref.T) / 2
        y1 = Kte @ w1 + b1
        y2 = Kte @ w2 + b2
        n1 = np.sqrt(max(float(w1.T @ Kref @ w1), 0))
        n2 = np.sqrt(max(float(w2.T @ Kref @ w2), 0))

    tol = 1e-10
    n1 = max(n1, tol)
    n2 = max(n2, tol)
    dist1 = np.abs(y1) / n1
    dist2 = np.abs(y2) / n2
    Predict_Y = np.ones(nTest)
    Predict_Y[dist2 < dist1] = -1

    W1_alp = -alpha.T @ Gtr @ vpos if kerfPara['type'] == 'rbf' else []
    W2_gam = gamma.T @ Htr @ vneg if kerfPara['type'] == 'rbf' else []

    Sol = {'w1': w1, 'b1': b1, 'w2': w2, 'b2': b2,
           'alpha': alpha, 'gamma': gamma, 'dist1': dist1, 'dist2': dist2, 'time': tf}
    return Predict_Y, Sol, tf, W1_alp, W2_gam


# ===========================================================================
# 7. TWSVM_prim_cvx  (Primal, 2 problemas)
# ===========================================================================
def TWSVM_prim_cvx(TestX, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    c1, c2, c3, c4 = P['c1'], P['c2'], P['c3'], P['c4']
    mA, n = A.shape
    mB = B.shape[0]
    mT = TestX.shape[0]
    eA = np.ones(mA)
    eB = np.ones(mB)

    t0 = time.time()
    w1 = cp.Variable(n)
    b1 = cp.Variable()
    xi2 = cp.Variable(mB, nonneg=True)
    obj1 = 0.5 * cp.sum_squares(A @ w1 + b1 * eA) + 0.5 * c3 * cp.sum_squares(cp.hstack([w1, b1])) + c1 * cp.sum(xi2)
    cons1 = [-B @ w1 - b1 * eB >= eB - xi2]
    cp.Problem(cp.Minimize(obj1), cons1).solve(solver=_default_solver(cp))

    w2 = cp.Variable(n)
    b2 = cp.Variable()
    xi1 = cp.Variable(mA, nonneg=True)
    obj2 = 0.5 * cp.sum_squares(B @ w2 + b2 * eB) + 0.5 * c4 * cp.sum_squares(cp.hstack([w2, b2])) + c2 * cp.sum(xi1)
    cons2 = [A @ w2 + b2 * eA >= eA - xi1]
    cp.Problem(cp.Minimize(obj2), cons2).solve(solver=_default_solver(cp))
    tf = time.time() - t0

    f1 = TestX @ w1.value + float(b1.value)
    f2 = TestX @ w2.value + float(b2.value)
    norm1 = np.linalg.norm(w1.value)
    norm2 = np.linalg.norm(w2.value)
    tol = 1e-10
    norm1 = max(norm1, tol)
    norm2 = max(norm2, tol)
    dist1 = np.abs(f1) / norm1
    dist2 = np.abs(f2) / norm2
    Predict_Y = np.ones(mT)
    Predict_Y[dist2 < dist1] = -1

    Sol = {'w1': w1.value, 'b1': float(b1.value), 'w2': w2.value, 'b2': float(b2.value),
           'dist1': dist1, 'dist2': dist2, 'time': tf}
    return Predict_Y, Sol


# ===========================================================================
# 8. TWSVM_OneP  (One-Problem con SOR)
# ===========================================================================
def TWSVM_OneP(Xtest, DataTrain, FunPara):
    Xpos = DataTrain['A']
    Xneg = DataTrain['B']
    c = FunPara['c1']
    epsi = FunPara['c2']
    kerfPara = FunPara['kerfPara']
    m1, m2 = Xpos.shape[0], Xneg.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)

    if kerfPara['type'] == 'lin':
        H = np.hstack([Xpos, e1.reshape(-1, 1)])
        G = np.hstack([Xneg, e2.reshape(-1, 1)])
    else:
        X = np.vstack([Xpos, Xneg])
        H = np.hstack([kernelfun(Xpos, kerfPara, X), e1.reshape(-1, 1)])
        G = np.hstack([kernelfun(Xneg, kerfPara, X), e2.reshape(-1, 1)])

    HH = H.T @ H + epsi * np.eye(H.shape[1])
    HHG = np.linalg.solve(HH, G.T)
    kerG1 = G @ HHG
    kerG1 = (kerG1 + kerG1.T) / 2

    t0 = time.time()
    alpha = qpSOR(kerG1, 0.5, c, 0.0001)
    Tf = time.time() - t0
    vpos = -HHG @ alpha

    w1 = vpos[:-1]
    b1 = float(vpos[-1])
    mt = Xtest.shape[0]

    if kerfPara['type'] == 'lin':
        Ht = Xtest
        w11 = np.sqrt(float(w1.T @ w1))
    else:
        C = np.vstack([Xpos, Xneg])
        Ht = kernelfun(Xtest, kerfPara, C)
        KCC = kernelfun(C, kerfPara, C)
        w11 = np.sqrt(max(float(w1.T @ KCC @ w1), 0))

    Predic_y1 = Ht @ w1 + b1
    Predic_y2 = Predic_y1 / w11 if w11 > 0 else Predic_y1
    return Predic_y1, Predic_y2, Tf


# ===========================================================================
# 9. TWSVM_OneP_qp  (One-Problem con quadprog)
# ===========================================================================
def TWSVM_OneP_qp(Xtest, DataTrain, FunPara):
    cp = _check_cvxpy()
    Xpos = DataTrain['A']
    Xneg = DataTrain['B']
    c = FunPara['c1']
    epsi = FunPara['c2']
    kerfPara = FunPara['kerfPara']
    m1, m2 = Xpos.shape[0], Xneg.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)

    if kerfPara['type'] == 'lin':
        H = np.hstack([Xpos, e1.reshape(-1, 1)])
        G = np.hstack([Xneg, e2.reshape(-1, 1)])
    else:
        Xall = np.vstack([Xpos, Xneg])
        H = np.hstack([kernelfun(Xpos, kerfPara, Xall), e1.reshape(-1, 1)])
        G = np.hstack([kernelfun(Xneg, kerfPara, Xall), e2.reshape(-1, 1)])

    HH = H.T @ H + epsi * np.eye(H.shape[1])
    HHG = np.linalg.solve(HH, G.T)
    K = G @ HHG
    K = (K + K.T) / 2 + 1e-12 * np.eye(m2)

    alpha_var = cp.Variable(m2)
    obj = 0.5 * cp.quad_form(alpha_var, K) - np.ones(m2) @ alpha_var
    cons = [alpha_var >= 0, alpha_var <= c]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj), cons).solve(solver=_default_solver(cp))
    Tf = time.time() - t0
    alpha = alpha_var.value
    vpos = -HHG @ alpha

    w1 = vpos[:-1]
    b1 = float(vpos[-1])
    Sol = {'w': w1, 'b': b1, 'alpha': alpha}

    mt = Xtest.shape[0]
    if kerfPara['type'] == 'lin':
        Phi = Xtest
        wnorm = np.sqrt(max(float(w1.T @ w1), 0))
    else:
        C = np.vstack([Xpos, Xneg])
        Phi = kernelfun(Xtest, kerfPara, C)
        KCC = kernelfun(C, kerfPara, C)
        wnorm = np.sqrt(max(float(w1.T @ KCC @ w1), 0))

    Predic_y1 = Phi @ w1 + b1
    Predic_y2 = Predic_y1 / wnorm if wnorm > 0 else Predic_y1
    return Predic_y1, Predic_y2, Tf, Sol


# ===========================================================================
# 10. TWSVM_OneP_osqp  (One-Problem con OSQP)
# ===========================================================================
def TWSVM_OneP_osqp(Xtest, DataTrain, FunPara):
    cp = _check_cvxpy()
    Xpos = DataTrain['A']
    Xneg = DataTrain['B']
    c = FunPara['c1']
    epsi = FunPara['c2']
    kerfPara = FunPara['kerfPara']
    m1, m2 = Xpos.shape[0], Xneg.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)

    if kerfPara['type'] == 'lin':
        H = np.hstack([Xpos, e1.reshape(-1, 1)])
        G = np.hstack([Xneg, e2.reshape(-1, 1)])
    else:
        X = np.vstack([Xpos, Xneg])
        H = np.hstack([kernelfun(Xpos, kerfPara, X), e1.reshape(-1, 1)])
        G = np.hstack([kernelfun(Xneg, kerfPara, X), e2.reshape(-1, 1)])

    HH = H.T @ H + epsi * np.eye(H.shape[1])
    HHG = np.linalg.solve(HH, G.T)
    kerG1 = G @ HHG
    kerG1 = (kerG1 + kerG1.T) / 2

    alpha_var = cp.Variable(m2)
    obj = 0.5 * cp.quad_form(alpha_var, kerG1) - np.ones(m2) @ alpha_var
    cons = [alpha_var >= 0, alpha_var <= c]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj), cons).solve(solver=cp.OSQP, verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=15000)
    Tf = time.time() - t0
    alpha = alpha_var.value
    vpos = -HHG @ alpha

    w1 = vpos[:-1]
    b1 = float(vpos[-1])
    Sol = {'w': w1, 'b': b1}

    mt = Xtest.shape[0]
    if kerfPara['type'] == 'lin':
        Ht = Xtest
        w11 = np.sqrt(float(w1.T @ w1))
    else:
        C = np.vstack([Xpos, Xneg])
        Ht = kernelfun(Xtest, kerfPara, C)
        KCC = kernelfun(C, kerfPara, C)
        w11 = np.sqrt(max(float(w1.T @ KCC @ w1), 0))

    Predic_y1 = Ht @ w1 + b1
    Predic_y2 = Predic_y1 / w11 if w11 > 0 else Predic_y1
    return Predic_y1, Predic_y2, Tf, Sol


# ===========================================================================
# 11. Birth_SVM_OneP  (Birth One-Problem con SOR)
# ===========================================================================
def Birth_SVM_OneP(Xtest, DataTrain, FunPara):
    Xpos = DataTrain['A']
    Xneg = DataTrain['B']
    c = FunPara['c1']
    epsi = FunPara['c2']
    kerfPara = FunPara['kerfPara']
    m1, m2 = Xpos.shape[0], Xneg.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)

    if kerfPara['type'] == 'lin':
        H = np.hstack([Xpos, e1.reshape(-1, 1)])
        G = np.hstack([Xneg, e2.reshape(-1, 1)])
    else:
        X = np.vstack([Xpos, Xneg])
        H = np.hstack([kernelfun(Xpos, kerfPara, X), e1.reshape(-1, 1)])
        G = np.hstack([kernelfun(Xneg, kerfPara, X), e2.reshape(-1, 1)])

    QQ = G.T @ G + epsi * np.eye(G.shape[1])
    QQP = np.linalg.solve(QQ, H.T)
    kerH1 = H @ QQP
    kerH1 = (kerH1 + kerH1.T) / 2

    t0 = time.time()
    gamma = qpSOR(kerH1, 0.5, c, 0.0003)
    Tf = time.time() - t0
    vneg = QQP @ gamma

    w2 = vneg[:-1]
    b2 = float(vneg[-1])
    Sol = {'w': w2, 'b': b2}

    mt = Xtest.shape[0]
    if kerfPara['type'] == 'lin':
        Ht = Xtest
        w22 = np.sqrt(float(w2.T @ w2)) + np.finfo(float).eps
    else:
        C = np.vstack([Xpos, Xneg])
        Ht = kernelfun(Xtest, kerfPara, C)
        KCC = kernelfun(C, kerfPara, C)
        w22 = np.sqrt(max(float(w2.T @ KCC @ w2), 0)) + np.finfo(float).eps

    Predic_y1 = Ht @ w2 + b2
    Predic_y2 = Predic_y1 / w22
    return Predic_y1, Predic_y2, Tf, Sol


# ===========================================================================
# 12. Birth_SVM_OneP_osqp  (Birth One-Problem con OSQP)
# ===========================================================================
def Birth_SVM_OneP_osqp(Xtest, DataTrain, FunPara):
    cp = _check_cvxpy()
    Xpos = DataTrain['A']
    Xneg = DataTrain['B']
    c = FunPara['c1']
    epsi = FunPara['c2']
    kerfPara = FunPara['kerfPara']
    m1, m2 = Xpos.shape[0], Xneg.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)

    if kerfPara['type'] == 'lin':
        H = np.hstack([Xpos, e1.reshape(-1, 1)])
        G = np.hstack([Xneg, e2.reshape(-1, 1)])
    else:
        X = np.vstack([Xpos, Xneg])
        H = np.hstack([kernelfun(Xpos, kerfPara, X), e1.reshape(-1, 1)])
        G = np.hstack([kernelfun(Xneg, kerfPara, X), e2.reshape(-1, 1)])

    QQ = G.T @ G + epsi * np.eye(G.shape[1])
    QQP = np.linalg.solve(QQ, H.T)
    kerH1 = H @ QQP
    kerH1 = (kerH1 + kerH1.T) / 2

    gamma_var = cp.Variable(m1)
    obj = 0.5 * cp.quad_form(gamma_var, kerH1) - np.ones(m1) @ gamma_var
    cons = [gamma_var >= 0, gamma_var <= c]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj), cons).solve(solver=cp.OSQP, verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=15000)
    Tf = time.time() - t0
    gamma = gamma_var.value
    vneg = QQP @ gamma

    w2 = vneg[:-1]
    b2 = float(vneg[-1])
    Sol = {'w': w2, 'b': b2}

    mt = Xtest.shape[0]
    if kerfPara['type'] == 'lin':
        Ht = Xtest
        w22 = np.sqrt(float(w2.T @ w2))
    else:
        C = np.vstack([Xpos, Xneg])
        Ht = kernelfun(Xtest, kerfPara, C)
        KCC = kernelfun(C, kerfPara, C)
        w22 = np.sqrt(max(float(w2.T @ KCC @ w2), 0))

    Predic_y1 = Ht @ w2 + b2
    Predic_y2 = Predic_y1 / w22 if w22 > 0 else Predic_y1
    return Predic_y1, Predic_y2, Tf, Sol


# ===========================================================================
# 13. TBSVM_OvA_primal_cvx  (TBSVM primal con CVX)
# ===========================================================================
def TBSVM_OvA_primal_cvx(Xt, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    C1, C2 = P['c1'], P['c2']
    m1, m2 = A.shape[0], B.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)
    n = A.shape[1]

    w = cp.Variable(n)
    b = cp.Variable()
    Xi2 = cp.Variable(m2, nonneg=True)
    obj = 0.5 * cp.sum_squares(A @ w + e1 * b) + 0.5 * C1 * cp.sum_squares(cp.hstack([w, b])) + C2 * cp.sum(Xi2)
    cons = [-B @ w - b * e2 >= e2 - Xi2]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj), cons).solve(solver=_default_solver(cp))
    Tf = time.time() - t0

    Sol = {'w': w.value, 'b': float(b.value)}
    nrm = np.linalg.norm(w.value) + np.finfo(float).eps
    Predic_Y1 = Xt @ w.value + float(b.value)
    Predic_Y2 = Predic_Y1 / nrm
    return Predic_Y1, Predic_Y2, Tf, Sol


# ===========================================================================
# DEMO
# ===========================================================================
