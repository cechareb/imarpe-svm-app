# EN REVISION
"""
NPSVM_MATLAB_TO_PYTHON
======================
Traduccion fiel a Python de los algoritmos NPSVM (Nonparallel SVM)
y NPSVM_mod (Nonparallel SVM Modificado), originalmente en MATLAB.

Archivos cubiertos:
  1. kernelfun.m
  2. NPSVM_prim_cvx.m          (primal original, 2 problemas)
  3. NPSVM_quadp_kernel.m      (dual original, 2 problemas, quadprog)
  4. NPSVM_osqp.m              (dual original, 2 problemas, OSQP)
  5. NPSVM_OvA_primal_cvx.m    (primal OvA, problema 1)
  6. NPSVM_OvA_quadprog.m      (dual OvA, problema 1)
  7. NPSVM_Birth_primal_cvx.m  (primal Birth, problema 2)
  8. NPSVM_Birth_qp.m          (dual Birth, problema 2)
  9. NPSVM_Birth_osqp.m        (dual Birth, problema 2, OSQP)
  10. NPSVM_mod_prim_cvx.m      (primal modificado, 2 problemas)
  11. NPSVM_mod_qp.m            (dual modificado, 2 problemas, quadprog)
  12. NPSVM_mod_osqp.m          (dual modificado, 2 problemas, OSQP)
  13. NPSVM_mod_OvA_primal_cvx.m (primal mod OvA)
  14. NPSVM_mod_OvA_qp.m        (dual mod OvA)
  15. NPSVM_mod_OvA_osqp.m      (dual mod OvA, OSQP)
  16. NPSVM_mod_Birth_primal_cvx.m (primal mod Birth)
  17. NPSVM_mod_Birth_qp.m      (dual mod Birth)
  18. NPSVM_mod_Birth_osqp.m    (dual mod Birth, OSQP)

Dependencias: numpy, cvxpy
  pip install numpy cvxpy

Referencia:
  Y.J. Tian et al. "Nonparallel support vector machine for pattern
  classification." IEEE Transactions on Cybernetics, 2014.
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


def _make_psd(M, eps=1e-8):
    """
    Proyecta una matriz simetrica al cono semidefinido positivo (PSD).
    Reemplaza eigenvalores negativos por 'eps' para evitar errores DCP en CVXPY.
    """
    M = (M + M.T) / 2.0
    eigvals, eigvecs = np.linalg.eigh(M)
    eigvals = np.maximum(eigvals, eps)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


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
# 2. NPSVM_prim_cvx  (Primal original, 2 problemas)
# ===========================================================================
def NPSVM_prim_cvx(TestX, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    C1, C2, C3, C4 = P['c1'], P['c2'], P['c3'], P['c4']
    epsilon = P['epsilon']
    m1, m2 = A.shape[0], B.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)
    n = A.shape[1]

    t0 = time.time()
    # Modelo 1
    w1 = cp.Variable(n)
    b1 = cp.Variable()
    Et1 = cp.Variable(m1, nonneg=True)
    Et2 = cp.Variable(m1, nonneg=True)
    Xi2 = cp.Variable(m2, nonneg=True)
    obj1 = 0.5 * cp.sum_squares(w1) + C1 * (cp.sum(Et1) + cp.sum(Et2)) + C3 * cp.sum(Xi2)
    cons1 = [
        A @ w1 + b1 * e1 <= epsilon * e1 + Et1,
        -A @ w1 - b1 * e1 <= epsilon * e1 + Et2,
        -B @ w1 - b1 * e2 >= e2 - Xi2
    ]
    cp.Problem(cp.Minimize(obj1), cons1).solve(solver=_default_solver(cp))

    # Modelo 2
    w2 = cp.Variable(n)
    b2 = cp.Variable()
    Et1b = cp.Variable(m2, nonneg=True)
    Et2b = cp.Variable(m2, nonneg=True)
    Xi1 = cp.Variable(m1, nonneg=True)
    obj2 = 0.5 * cp.sum_squares(w2) + C2 * (cp.sum(Et1b) + cp.sum(Et2b)) + C4 * cp.sum(Xi1)
    cons2 = [
        B @ w2 + b2 * e2 <= epsilon * e2 + Et1b,
        -B @ w2 - b2 * e2 <= epsilon * e2 + Et2b,
        A @ w2 + b2 * e1 >= e1 - Xi1
    ]
    cp.Problem(cp.Minimize(obj2), cons2).solve(solver=_default_solver(cp))
    Tf = time.time() - t0

    w11 = np.sqrt(float(w1.value.T @ w1.value)) + np.finfo(float).eps
    w22 = np.sqrt(float(w2.value.T @ w2.value)) + np.finfo(float).eps
    y1 = TestX @ w1.value + float(b1.value)
    y2 = TestX @ w2.value + float(b2.value)
    m1n = y1 / w11
    m2n = y2 / w22
    Predict_Y = np.sign(np.abs(m2n) - np.abs(m1n))
    Predict_Y[Predict_Y == 0] = 1

    Sol = {'w1': w1.value, 'b1': float(b1.value), 'w2': w2.value, 'b2': float(b2.value),
           'Time': Tf}
    return Predict_Y, Sol


# ===========================================================================
# 3. NPSVM_quadp_kernel  (Dual original, 2 problemas, quadprog-style)
# ===========================================================================
def NPSVM_quadp_kernel(TestX, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    m1, m2 = A.shape[0], B.shape[0]
    epsilon = P['epsilon']
    kerfPara = P['kerfPara']
    C1, C2, C3, C4 = P['c1'], P['c2'], P['c3'], P['c4']

    if kerfPara['type'] == 'lin':
        Ka = A @ A.T; Kb = B @ B.T; Kab = A @ B.T; Kba = B @ A.T
    else:
        Ka = kernelfun(A, kerfPara); Kb = kernelfun(B, kerfPara)
        Kab = kernelfun(A, kerfPara, B); Kba = kernelfun(B, kerfPara, A)

    nvar1, nvar2 = 2 * m1 + m2, 2 * m2 + m1

    # Problema 1
    H1 = np.block([[Ka, -Ka], [-Ka, Ka]])
    H2 = np.block([[-Kab], [Kab]])
    Mat1 = np.block([[H1, H2], [H2.T, Kb]])
    vc1 = np.hstack([epsilon * np.ones(m1), epsilon * np.ones(m1), -np.ones(m2)])
    E1 = np.hstack([-np.ones(m1), np.ones(m1), np.ones(m2)])
    Cota1 = np.hstack([C1 * np.ones(m1), C1 * np.ones(m1), C3 * np.ones(m2)])
    lb1, ub1 = np.zeros(nvar1), Cota1

    # Problema 2
    G1 = np.block([[Kb, -Kb], [-Kb, Kb]])
    G2 = np.block([[Kba], [-Kba]])
    Mat2 = np.block([[G1, G2], [G2.T, Ka]])
    vc2 = np.hstack([epsilon * np.ones(m2), epsilon * np.ones(m2), -np.ones(m1)])
    E2 = np.hstack([-np.ones(m2), np.ones(m2), -np.ones(m1)])
    Cota2 = np.hstack([C2 * np.ones(m2), C2 * np.ones(m2), C4 * np.ones(m1)])
    lb2, ub2 = np.zeros(nvar2), Cota2

    # CORRECCION: proyectar al cono PSD para evitar DCPError
    Mat1 = _make_psd(Mat1)
    Mat2 = _make_psd(Mat2)

    s1_var = cp.Variable(nvar1)
    obj1 = 0.5 * cp.quad_form(s1_var, Mat1) + vc1 @ s1_var
    cons1 = [E1 @ s1_var == 0, s1_var >= 0, s1_var <= Cota1]
    t0 = time.time()
    prob1 = cp.Problem(cp.Minimize(obj1), cons1)
    prob1.solve(solver=_default_solver(cp))
    t1 = time.time() - t0
    s1 = s1_var.value
    b1 = -float(cons1[0].dual_value) if hasattr(cons1[0], 'dual_value') else 0.0

    s2_var = cp.Variable(nvar2)
    obj2 = 0.5 * cp.quad_form(s2_var, Mat2) + vc2 @ s2_var
    cons2 = [E2 @ s2_var == 0, s2_var >= 0, s2_var <= Cota2]
    t0 = time.time()
    prob2 = cp.Problem(cp.Minimize(obj2), cons2)
    prob2.solve(solver=_default_solver(cp))
    t2 = time.time() - t0
    s2 = s2_var.value
    b2 = -float(cons2[0].dual_value) if hasattr(cons2[0], 'dual_value') else 0.0

    Sol = {}
    if kerfPara['type'] == 'lin':
        a1p, a1n, g1 = s1[:m1], s1[m1:2*m1], s1[2*m1:]
        w1 = A.T @ (a1p - a1n) - B.T @ g1
        a2p, a2n, g2 = s2[:m2], s2[m2:2*m2], s2[2*m2:]
        w2 = B.T @ (a2p - a2n) + A.T @ g2
        nrm1 = np.linalg.norm(w1) + np.finfo(float).eps
        nrm2 = np.linalg.norm(w2) + np.finfo(float).eps
        fxt1 = TestX @ w1 + b1
        fxt2 = TestX @ w2 + b2
        Sol['w1'], Sol['w2'] = w1, w2
    else:
        Ht1 = kernelfun(TestX, kerfPara, A)
        Ht2 = kernelfun(TestX, kerfPara, B)
        a1p, a1n, g1 = s1[:m1], s1[m1:2*m1], s1[2*m1:]
        fxt1 = Ht1 @ (a1p - a1n) - Ht2 @ g1 + b1
        a2p, a2n, g2 = s2[:m2], s2[m2:2*m2], s2[2*m2:]
        fxt2 = Ht2 @ (a2p - a2n) + Ht1 @ g2 + b2
        nrm1 = np.sqrt(max(float(s1.T @ Mat1 @ s1), 0)) + np.finfo(float).eps
        nrm2 = np.sqrt(max(float(s2.T @ Mat2 @ s2), 0)) + np.finfo(float).eps

    Dt1 = fxt1 / nrm1
    Dt2 = fxt2 / nrm2
    Predict_Y = np.sign(np.abs(Dt2) - np.abs(Dt1))
    Predict_Y[Predict_Y == 0] = 1

    Sol.update({'s1': s1, 's2': s2, 'b1': b1, 'b2': b2,
                'time1': t1, 'time2': t2, 'time_total': t1 + t2})
    return Predict_Y, Sol


# ===========================================================================
# 4. NPSVM_osqp  (Dual original, 2 problemas, OSQP-style)
# ===========================================================================
def NPSVM_osqp(TestX, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    m1, m2 = A.shape[0], B.shape[0]
    epsilon = P['epsilon']
    kerfPara = P['kerfPara']
    C1, C2, C3, C4 = P['c1'], P['c2'], P['c3'], P['c4']

    if kerfPara['type'] == 'lin':
        Ka = A @ A.T; Kb = B @ B.T; Kab = A @ B.T; Kba = B @ A.T
    else:
        Ka = kernelfun(A, kerfPara); Kb = kernelfun(B, kerfPara)
        Kab = kernelfun(A, kerfPara, B); Kba = kernelfun(B, kerfPara, A)

    nvar1, nvar2 = 2 * m1 + m2, 2 * m2 + m1

    H1 = np.block([[Ka, -Ka], [-Ka, Ka]])
    H2 = np.block([[-Kab], [Kab]])
    Mat1 = np.block([[H1, H2], [H2.T, Kb]])
    vc1 = np.hstack([epsilon * np.ones(m1), epsilon * np.ones(m1), -np.ones(m2)])
    E1 = np.hstack([-np.ones(m1), np.ones(m1), np.ones(m2)])
    Cota1 = np.hstack([C1 * np.ones(m1), C1 * np.ones(m1), C3 * np.ones(m2)])

    G1 = np.block([[Kb, -Kb], [-Kb, Kb]])
    G2 = np.block([[Kba], [-Kba]])
    Mat2 = np.block([[G1, G2], [G2.T, Ka]])
    vc2 = np.hstack([epsilon * np.ones(m2), epsilon * np.ones(m2), -np.ones(m1)])
    E2 = np.hstack([-np.ones(m2), np.ones(m2), -np.ones(m1)])
    Cota2 = np.hstack([C2 * np.ones(m2), C2 * np.ones(m2), C4 * np.ones(m1)])

    # CORRECCION: proyectar al cono PSD
    Mat1 = _make_psd(Mat1)
    Mat2 = _make_psd(Mat2)

    s1_var = cp.Variable(nvar1)
    obj1 = 0.5 * cp.quad_form(s1_var, Mat1) + vc1 @ s1_var
    cons1 = [E1 @ s1_var == 0, s1_var >= 0, s1_var <= Cota1]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj1), cons1).solve(solver=cp.OSQP, verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=15000)
    t1 = time.time() - t0
    s1 = s1_var.value
    b1 = -float(cons1[0].dual_value) if hasattr(cons1[0], 'dual_value') else 0.0

    s2_var = cp.Variable(nvar2)
    obj2 = 0.5 * cp.quad_form(s2_var, Mat2) + vc2 @ s2_var
    cons2 = [E2 @ s2_var == 0, s2_var >= 0, s2_var <= Cota2]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj2), cons2).solve(solver=cp.OSQP, verbose=False, eps_abs=1e-4, eps_rel=1e-4, max_iter=15000)
    t2 = time.time() - t0
    s2 = s2_var.value
    b2 = -float(cons2[0].dual_value) if hasattr(cons2[0], 'dual_value') else 0.0

    Sol = {}
    if kerfPara['type'] == 'lin':
        a1p, a1n, g1 = s1[:m1], s1[m1:2*m1], s1[2*m1:]
        w1 = A.T @ (a1p - a1n) - B.T @ g1
        a2p, a2n, g2 = s2[:m2], s2[m2:2*m2], s2[2*m2:]
        w2 = B.T @ (a2p - a2n) + A.T @ g2
        nrm1 = np.linalg.norm(w1) + np.finfo(float).eps
        nrm2 = np.linalg.norm(w2) + np.finfo(float).eps
        fxt1 = TestX @ w1 + b1
        fxt2 = TestX @ w2 + b2
        Sol['w1'], Sol['w2'] = w1, w2
    else:
        Ht1 = kernelfun(TestX, kerfPara, A)
        Ht2 = kernelfun(TestX, kerfPara, B)
        a1p, a1n, g1 = s1[:m1], s1[m1:2*m1], s1[2*m1:]
        fxt1 = Ht1 @ (a1p - a1n) - Ht2 @ g1 + b1
        a2p, a2n, g2 = s2[:m2], s2[m2:2*m2], s2[2*m2:]
        fxt2 = Ht2 @ (a2p - a2n) + Ht1 @ g2 + b2
        nrm1 = np.sqrt(max(float(s1.T @ Mat1 @ s1), 0)) + np.finfo(float).eps
        nrm2 = np.sqrt(max(float(s2.T @ Mat2 @ s2), 0)) + np.finfo(float).eps

    Dt1 = fxt1 / nrm1
    Dt2 = fxt2 / nrm2
    Predict_Y = np.sign(np.abs(Dt2) - np.abs(Dt1))
    Predict_Y[Predict_Y == 0] = 1

    Sol.update({'s1': s1, 's2': s2, 'b1': b1, 'b2': b2,
                'time1': t1, 'time2': t2, 'time_total': t1 + t2})
    return Predict_Y, Sol


# ===========================================================================
# 5. NPSVM_OvA_primal_cvx  (One-vs-All Primal, problema 1)
# ===========================================================================
def NPSVM_OvA_primal_cvx(Xt, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    C1, C3 = P['c1'], P['c3']
    epsilon = P['epsilon']
    m1, m2 = A.shape[0], B.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)
    n = A.shape[1]

    w = cp.Variable(n)
    b = cp.Variable()
    Et1 = cp.Variable(m1, nonneg=True)
    Et2 = cp.Variable(m1, nonneg=True)
    Xi2 = cp.Variable(m2, nonneg=True)
    obj = 0.5 * cp.sum_squares(w) + C1 * (cp.sum(Et1) + cp.sum(Et2)) + C3 * cp.sum(Xi2)
    cons = [
        A @ w + b * e1 <= epsilon * e1 + Et1,
        -A @ w - b * e1 <= epsilon * e1 + Et2,
        -B @ w - b * e2 >= e2 - Xi2
    ]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj), cons).solve(solver=_default_solver(cp))
    Tf = time.time() - t0

    nrm = np.linalg.norm(w.value) + np.finfo(float).eps
    Predic_Y = (Xt @ w.value + float(b.value)) / nrm
    Sol = {'w': w.value, 'b': float(b.value)}
    return Predic_Y, Tf, Sol


# ===========================================================================
# 6. NPSVM_OvA_quadprog  (One-vs-All Dual, problema 1)
# ===========================================================================
def NPSVM_OvA_quadprog(TestX, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    C1, C3 = P['c1'], P['c3']
    epsilon = P['epsilon']
    kerfPara = P['kerfPara']
    m1, m2 = A.shape[0], B.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)
    m = m1 + m2

    if kerfPara['type'] == 'lin':
        Ka = A @ A.T; Kb = B @ B.T; Kab = A @ B.T; Kba = B @ A.T
    else:
        Ka = kernelfun(A, kerfPara); Kb = kernelfun(B, kerfPara)
        Kab = kernelfun(A, kerfPara, B); Kba = kernelfun(B, kerfPara, A)

    H1 = np.block([[Ka, -Ka], [-Ka, Ka]])
    H2 = np.block([[-Kab], [Kab]])
    Mat1 = np.block([[H1, H2], [H2.T, Kb]])
    vc1 = np.hstack([epsilon * e1, epsilon * e1, -e2])
    E1 = np.hstack([-e1, e1, e2])
    Cota1 = np.hstack([C1 * e1, C1 * e1, C3 * e2])

    # CORRECCION: proyectar al cono PSD
    Mat1 = _make_psd(Mat1)

    s1_var = cp.Variable(2 * m1 + m2)
    obj = 0.5 * cp.quad_form(s1_var, Mat1) + vc1 @ s1_var
    cons = [E1 @ s1_var == 0, s1_var >= 0, s1_var <= Cota1]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj), cons).solve(solver=_default_solver(cp))
    Tf = time.time() - t0
    s1 = s1_var.value
    b1 = -float(cons[0].dual_value) if hasattr(cons[0], 'dual_value') else 0.0

    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        a1p, a1n, g1 = s1[:m1], s1[m1:2*m1], s1[2*m1:]
        w1 = A.T @ (a1p - a1n) - B.T @ g1
        nrm1 = np.linalg.norm(w1) + np.finfo(float).eps
        fxt1 = TestX @ w1 + b1
    else:
        Ht1 = kernelfun(TestX, kerfPara, A)
        Ht2 = kernelfun(TestX, kerfPara, B)
        a1p, a1n, g1 = s1[:m1], s1[m1:2*m1], s1[2*m1:]
        fxt1 = Ht1 @ (a1p - a1n) - Ht2 @ g1 + b1
        nrm1 = np.sqrt(max(float(s1.T @ Mat1 @ s1), 0)) + np.finfo(float).eps

    Predict_Y = fxt1 / nrm1
    return Predict_Y, Tf, w1 if kerfPara['type'] == 'lin' else None, b1


# ===========================================================================
# 7. NPSVM_Birth_primal_cvx  (Birth Primal, problema 2)
# ===========================================================================
def NPSVM_Birth_primal_cvx(Xt, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    C2, C4 = P['c2'], P['c4']
    epsilon = P['epsilon']
    m1, m2 = A.shape[0], B.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)
    n = A.shape[1]

    w = cp.Variable(n)
    b = cp.Variable()
    Et1 = cp.Variable(m2, nonneg=True)
    Et2 = cp.Variable(m2, nonneg=True)
    Xi1 = cp.Variable(m1, nonneg=True)
    obj = 0.5 * cp.sum_squares(w) + C2 * (cp.sum(Et1) + cp.sum(Et2)) + C4 * cp.sum(Xi1)
    cons = [
        B @ w + b * e2 <= epsilon * e2 + Et1,
        -B @ w - b * e2 <= epsilon * e2 + Et2,
        -A @ w - b * e1 >= e1 - Xi1
    ]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj), cons).solve(solver=_default_solver(cp))
    Tf = time.time() - t0

    nrm = np.linalg.norm(w.value) + np.finfo(float).eps
    distance_H = np.abs(Xt @ w.value + float(b.value)) / nrm
    Sol = {'w': w.value, 'b': float(b.value)}
    return distance_H, Tf, Sol


# ===========================================================================
# 8. NPSVM_Birth_qp  (Birth Dual, problema 2)
# ===========================================================================
def NPSVM_Birth_qp(TestX, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    C2, C4 = P['c2'], P['c4']
    epsilon = P['epsilon']
    kerfPara = P['kerfPara']
    m1, m2 = A.shape[0], B.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)

    if kerfPara['type'] == 'lin':
        Ka = A @ A.T; Kb = B @ B.T; Kab = A @ B.T; Kba = B @ A.T
    else:
        Ka = kernelfun(A, kerfPara); Kb = kernelfun(B, kerfPara)
        Kab = kernelfun(A, kerfPara, B); Kba = kernelfun(B, kerfPara, A)

    G1 = np.block([[Kb, -Kb], [-Kb, Kb]])
    G2 = np.block([[Kba], [-Kba]])
    Mat2 = np.block([[G1, G2], [G2.T, Ka]])
    vc2 = np.hstack([epsilon * e2, epsilon * e2, -e1])
    E2 = np.hstack([-e2, e2, -e1])
    Cota2 = np.hstack([C2 * e2, C2 * e2, C4 * e1])
    nvar2 = 2 * m2 + m1

    # CORRECCION: proyectar al cono PSD
    Mat2 = _make_psd(Mat2)

    s2_var = cp.Variable(nvar2)
    obj = 0.5 * cp.quad_form(s2_var, Mat2) + vc2 @ s2_var
    cons = [E2 @ s2_var == 0, s2_var >= 0, s2_var <= Cota2]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj), cons).solve(solver=_default_solver(cp))
    Tf = time.time() - t0
    s2 = s2_var.value
    b2 = -float(cons[0].dual_value) if hasattr(cons[0], 'dual_value') else 0.0

    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        a2p, a2n, g2 = s2[:m2], s2[m2:2*m2], s2[2*m2:]
        w2 = B.T @ (a2p - a2n) + A.T @ g2
        nrm2 = np.linalg.norm(w2) + np.finfo(float).eps
        fxt2 = TestX @ w2 + b2
    else:
        Ht2 = kernelfun(TestX, kerfPara, B)
        Ht1 = kernelfun(TestX, kerfPara, A)
        a2p, a2n, g2 = s2[:m2], s2[m2:2*m2], s2[2*m2:]
        fxt2 = Ht2 @ (a2p - a2n) + Ht1 @ g2 + b2
        nrm2 = np.sqrt(max(float(s2.T @ Mat2 @ s2), 0)) + np.finfo(float).eps

    distance_Xt = np.abs(fxt2) / nrm2
    Sol = {'s2': s2, 'b2': b2, 'nrm2': nrm2, 'Tf': Tf}
    if kerfPara['type'] == 'lin':
        Sol['w2'] = w2
    return distance_Xt, Tf, Sol


# ===========================================================================
# 9. NPSVM_Birth_osqp  (Birth Dual, OSQP)
# ===========================================================================
def NPSVM_Birth_osqp(TestX, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    C2, C4 = P['c2'], P['c4']
    epsilon = P['epsilon']
    kerfPara = P['kerfPara']
    m1, m2 = A.shape[0], B.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)

    if kerfPara['type'] == 'lin':
        Ka = A @ A.T; Kb = B @ B.T; Kab = A @ B.T; Kba = B @ A.T
    else:
        Ka = kernelfun(A, kerfPara); Kb = kernelfun(B, kerfPara)
        Kab = kernelfun(A, kerfPara, B); Kba = kernelfun(B, kerfPara, A)

    G1 = np.block([[Kb, -Kb], [-Kb, Kb]])
    G2 = np.block([[Kba], [-Kba]])
    Mat2 = np.block([[G1, G2], [G2.T, Ka]])
    vc2 = np.hstack([epsilon * e2, epsilon * e2, -e1])
    E2 = np.hstack([-e2, e2, -e1])
    Cota2 = np.hstack([C2 * e2, C2 * e2, C4 * e1])
    nvar2 = 2 * m2 + m1

    # CORRECCION: proyectar al cono PSD
    Mat2 = _make_psd(Mat2)

    s2_var = cp.Variable(nvar2)
    obj = 0.5 * cp.quad_form(s2_var, Mat2) + vc2 @ s2_var
    cons = [E2 @ s2_var == 0, s2_var >= 0, s2_var <= Cota2]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj), cons).solve(solver=cp.OSQP, verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=15000)
    Tf = time.time() - t0
    s2 = s2_var.value
    b2 = -float(cons[0].dual_value) if hasattr(cons[0], 'dual_value') else 0.0

    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        a2p, a2n, g2 = s2[:m2], s2[m2:2*m2], s2[2*m2:]
        w2 = B.T @ (a2p - a2n) + A.T @ g2
        nrm2 = np.linalg.norm(w2) + np.finfo(float).eps
        fxt2 = TestX @ w2 + b2
    else:
        Ht2 = kernelfun(TestX, kerfPara, B)
        Ht1 = kernelfun(TestX, kerfPara, A)
        a2p, a2n, g2 = s2[:m2], s2[m2:2*m2], s2[2*m2:]
        fxt2 = Ht2 @ (a2p - a2n) + Ht1 @ g2 + b2
        nrm2 = np.sqrt(max(float(s2.T @ Mat2 @ s2), 0)) + np.finfo(float).eps

    distance_Xt = np.abs(fxt2) / nrm2
    Sol = {'s2': s2, 'b2': b2, 'nrm2': nrm2, 'Tf': Tf}
    if kerfPara['type'] == 'lin':
        Sol['w2'] = w2
    return distance_Xt, Tf, Sol


# ===========================================================================
# 10. NPSVM_mod_prim_cvx  (Primal modificado, 2 problemas)
# ===========================================================================
def NPSVM_mod_prim_cvx(TestX, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    C1, C2, C3, C4 = P['c1'], P['c2'], P['c3'], P['c4']
    epsilon = P['epsilon']
    m1, m2 = A.shape[0], B.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)
    n = A.shape[1]

    t0 = time.time()
    # Modelo 1 (regulariza b1)
    w1 = cp.Variable(n)
    b1 = cp.Variable()
    Et1 = cp.Variable(m1, nonneg=True)
    Et2 = cp.Variable(m1, nonneg=True)
    Xi2 = cp.Variable(m2, nonneg=True)
    obj1 = 0.5 * cp.sum_squares(cp.hstack([w1, b1])) + C1 * (cp.sum(Et1) + cp.sum(Et2)) + C3 * cp.sum(Xi2)
    cons1 = [
        A @ w1 + b1 * e1 <= epsilon * e1 + Et1,
        -A @ w1 - b1 * e1 <= epsilon * e1 + Et2,
        -B @ w1 - b1 * e2 >= e2 - Xi2
    ]
    cp.Problem(cp.Minimize(obj1), cons1).solve(solver=_default_solver(cp))

    # Modelo 2 (regulariza b2)
    w2 = cp.Variable(n)
    b2 = cp.Variable()
    Et1b = cp.Variable(m2, nonneg=True)
    Et2b = cp.Variable(m2, nonneg=True)
    Xi1 = cp.Variable(m1, nonneg=True)
    obj2 = 0.5 * cp.sum_squares(cp.hstack([w2, b2])) + C2 * (cp.sum(Et1b) + cp.sum(Et2b)) + C4 * cp.sum(Xi1)
    cons2 = [
        B @ w2 + b2 * e2 <= epsilon * e2 + Et1b,
        -B @ w2 - b2 * e2 <= epsilon * e2 + Et2b,
        A @ w2 + b2 * e1 >= e1 - Xi1
    ]
    cp.Problem(cp.Minimize(obj2), cons2).solve(solver=_default_solver(cp))
    Tf = time.time() - t0

    nrm1 = np.linalg.norm(w1.value) + np.finfo(float).eps
    nrm2 = np.linalg.norm(w2.value) + np.finfo(float).eps
    y1 = TestX @ w1.value + float(b1.value)
    y2 = TestX @ w2.value + float(b2.value)
    m1n = y1 / nrm1
    m2n = y2 / nrm2
    Predict_Y = np.sign(np.abs(m2n) - np.abs(m1n))
    Predict_Y[Predict_Y == 0] = 1

    Sol = {'w1': w1.value, 'b1': float(b1.value), 'w2': w2.value, 'b2': float(b2.value),
           'Time': Tf}
    return Predict_Y, Sol


# ===========================================================================
# 11. NPSVM_mod_qp  (Dual modificado, 2 problemas, quadprog)
# ===========================================================================
def NPSVM_mod_qp(TestX, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    m1, m2 = A.shape[0], B.shape[0]
    epsilon = P['epsilon']
    kerfPara = P['kerfPara']
    C1, C2, C3, C4 = P['c1'], P['c2'], P['c3'], P['c4']
    e1, e2 = np.ones(m1), np.ones(m2)

    if kerfPara['type'] == 'lin':
        Ka = A @ A.T; Kb = B @ B.T; Kab = A @ B.T; Kba = B @ A.T
    else:
        Ka = kernelfun(A, kerfPara); Kb = kernelfun(B, kerfPara)
        Kab = kernelfun(A, kerfPara, B); Kba = kernelfun(B, kerfPara, A)

    # Problema 1
    Math1 = np.block([[Ka, -Ka, Kab], [-Ka, Ka, -Kab], [Kba, -Kba, Kb]])
    One1 = np.block([[np.ones((m1, m1)), -np.ones((m1, m1)), np.ones((m1, m2))],
                     [-np.ones((m1, m1)), np.ones((m1, m1)), -np.ones((m1, m2))],
                     [np.ones((m2, m1)), -np.ones((m2, m1)), np.ones((m2, m2))]])
    Mat1 = Math1 + One1
    vc1 = np.hstack([epsilon * e1, epsilon * e1, -e2])
    Cota1 = np.hstack([C1 * e1, C1 * e1, C3 * e2])
    nvar1 = 2 * m1 + m2

    # Problema 2
    Math2 = np.block([[Kb, -Kb, -Kba], [-Kb, Kb, Kba], [-Kab, Kab, Ka]])
    One2 = np.block([[np.ones((m2, m2)), -np.ones((m2, m2)), -np.ones((m2, m1))],
                     [-np.ones((m2, m2)), np.ones((m2, m2)), np.ones((m2, m1))],
                     [-np.ones((m1, m2)), np.ones((m1, m2)), np.ones((m1, m1))]])
    Mat2 = Math2 + One2
    vc2 = np.hstack([epsilon * e2, epsilon * e2, -e1])
    Cota2 = np.hstack([C2 * e2, C2 * e2, C4 * e1])
    nvar2 = 2 * m2 + m1

    # CORRECCION: proyectar al cono PSD
    Mat1 = _make_psd(Mat1)
    Mat2 = _make_psd(Mat2)

    s1_var = cp.Variable(nvar1)
    obj1 = 0.5 * cp.quad_form(s1_var, Mat1) + vc1 @ s1_var
    cons1 = [s1_var >= 0, s1_var <= Cota1]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj1), cons1).solve(solver=_default_solver(cp))
    t1 = time.time() - t0
    s1 = s1_var.value
    b1 = -np.sum(s1[:m1]) + np.sum(s1[m1:2*m1]) - np.sum(s1[2*m1:])

    s2_var = cp.Variable(nvar2)
    obj2 = 0.5 * cp.quad_form(s2_var, Mat2) + vc2 @ s2_var
    cons2 = [s2_var >= 0, s2_var <= Cota2]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj2), cons2).solve(solver=_default_solver(cp))
    t2 = time.time() - t0
    s2 = s2_var.value
    b2 = -np.sum(s2[:m2]) + np.sum(s2[m2:2*m2]) + np.sum(s2[2*m2:])

    Sol = {}
    if kerfPara['type'] == 'lin':
        w1 = -A.T @ (s1[:m1] - s1[m1:2*m1]) - B.T @ s1[2*m1:]
        w2 = -B.T @ (s2[:m2] - s2[m2:2*m2]) + A.T @ s2[2*m2:]
        nrm1 = np.linalg.norm(w1) + np.finfo(float).eps
        nrm2 = np.linalg.norm(w2) + np.finfo(float).eps
        fxt1 = TestX @ w1 + b1
        fxt2 = TestX @ w2 + b2
        Sol['w1'], Sol['w2'] = w1, w2
    else:
        Ht1 = kernelfun(TestX, kerfPara, A)
        Ht2 = kernelfun(TestX, kerfPara, B)
        fxt1 = -Ht1 @ (s1[:m1] - s1[m1:2*m1]) - Ht2 @ s1[2*m1:] + b1
        fxt2 = -Ht2 @ (s2[:m2] - s2[m2:2*m2]) + Ht1 @ s2[2*m2:] + b2
        nrm1 = np.sqrt(max(float(s1.T @ Math1 @ s1), 0)) + np.finfo(float).eps
        nrm2 = np.sqrt(max(float(s2.T @ Math2 @ s2), 0)) + np.finfo(float).eps

    Dt1 = fxt1 / nrm1
    Dt2 = fxt2 / nrm2
    Predict_Y = np.sign(np.abs(Dt2) - np.abs(Dt1))
    Predict_Y[Predict_Y == 0] = 1

    Sol.update({'s1': s1, 's2': s2, 'b1': b1, 'b2': b2,
                'time1': t1, 'time2': t2, 'time_total': t1 + t2})
    return Predict_Y, Sol


# ===========================================================================
# 12. NPSVM_mod_osqp  (Dual modificado, 2 problemas, OSQP)
# ===========================================================================
def NPSVM_mod_osqp(TestX, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    m1, m2 = A.shape[0], B.shape[0]
    epsilon = P['epsilon']
    kerfPara = P['kerfPara']
    C1, C2, C3, C4 = P['c1'], P['c2'], P['c3'], P['c4']
    e1, e2 = np.ones(m1), np.ones(m2)

    if kerfPara['type'] == 'lin':
        Ka = A @ A.T; Kb = B @ B.T; Kab = A @ B.T; Kba = B @ A.T
    else:
        Ka = kernelfun(A, kerfPara); Kb = kernelfun(B, kerfPara)
        Kab = kernelfun(A, kerfPara, B); Kba = kernelfun(B, kerfPara, A)

    Math1 = np.block([[Ka, -Ka, Kab], [-Ka, Ka, -Kab], [Kba, -Kba, Kb]])
    One1 = np.block([[np.ones((m1, m1)), -np.ones((m1, m1)), np.ones((m1, m2))],
                     [-np.ones((m1, m1)), np.ones((m1, m1)), -np.ones((m1, m2))],
                     [np.ones((m2, m1)), -np.ones((m2, m1)), np.ones((m2, m2))]])
    Mat1 = Math1 + One1
    vc1 = np.hstack([epsilon * e1, epsilon * e1, -e2])
    Cota1 = np.hstack([C1 * e1, C1 * e1, C3 * e2])
    nvar1 = 2 * m1 + m2

    Math2 = np.block([[Kb, -Kb, -Kba], [-Kb, Kb, Kba], [-Kab, Kab, Ka]])
    One2 = np.block([[np.ones((m2, m2)), -np.ones((m2, m2)), -np.ones((m2, m1))],
                     [-np.ones((m2, m2)), np.ones((m2, m2)), np.ones((m2, m1))],
                     [-np.ones((m1, m2)), np.ones((m1, m2)), np.ones((m1, m1))]])
    Mat2 = Math2 + One2
    vc2 = np.hstack([epsilon * e2, epsilon * e2, -e1])
    Cota2 = np.hstack([C2 * e2, C2 * e2, C4 * e1])
    nvar2 = 2 * m2 + m1

    # CORRECCION: proyectar al cono PSD
    Mat1 = _make_psd(Mat1)
    Mat2 = _make_psd(Mat2)

    s1_var = cp.Variable(nvar1)
    obj1 = 0.5 * cp.quad_form(s1_var, Mat1) + vc1 @ s1_var
    cons1 = [s1_var >= 0, s1_var <= Cota1]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj1), cons1).solve(solver=cp.OSQP, verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=15000)
    t1 = time.time() - t0
    s1 = s1_var.value
    b1 = -np.sum(s1[:m1]) + np.sum(s1[m1:2*m1]) - np.sum(s1[2*m1:])

    s2_var = cp.Variable(nvar2)
    obj2 = 0.5 * cp.quad_form(s2_var, Mat2) + vc2 @ s2_var
    cons2 = [s2_var >= 0, s2_var <= Cota2]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj2), cons2).solve(solver=cp.OSQP, verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=15000)
    t2 = time.time() - t0
    s2 = s2_var.value
    b2 = -np.sum(s2[:m2]) + np.sum(s2[m2:2*m2]) + np.sum(s2[2*m2:])

    Sol = {}
    if kerfPara['type'] == 'lin':
        w1 = -A.T @ (s1[:m1] - s1[m1:2*m1]) - B.T @ s1[2*m1:]
        w2 = -B.T @ (s2[:m2] - s2[m2:2*m2]) + A.T @ s2[2*m2:]
        nrm1 = np.linalg.norm(w1) + np.finfo(float).eps
        nrm2 = np.linalg.norm(w2) + np.finfo(float).eps
        fxt1 = TestX @ w1 + b1
        fxt2 = TestX @ w2 + b2
        Sol['w1'], Sol['w2'] = w1, w2
    else:
        Ht1 = kernelfun(TestX, kerfPara, A)
        Ht2 = kernelfun(TestX, kerfPara, B)
        fxt1 = -Ht1 @ (s1[:m1] - s1[m1:2*m1]) - Ht2 @ s1[2*m1:] + b1
        fxt2 = -Ht2 @ (s2[:m2] - s2[m2:2*m2]) + Ht1 @ s2[2*m2:] + b2
        nrm1 = np.sqrt(max(float(s1.T @ Math1 @ s1), 0)) + np.finfo(float).eps
        nrm2 = np.sqrt(max(float(s2.T @ Math2 @ s2), 0)) + np.finfo(float).eps

    Dt1 = fxt1 / nrm1
    Dt2 = fxt2 / nrm2
    Predict_Y = np.sign(np.abs(Dt2) - np.abs(Dt1))
    Predict_Y[Predict_Y == 0] = 1

    Sol.update({'s1': s1, 's2': s2, 'b1': b1, 'b2': b2,
                'time1': t1, 'time2': t2, 'time_total': t1 + t2})
    return Predict_Y, Sol


# ===========================================================================
# 13. NPSVM_mod_OvA_primal_cvx  (Mod OvA Primal, problema 1)
# ===========================================================================
def NPSVM_mod_OvA_primal_cvx(Xt, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    C1, C3 = P['c1'], P['c3']
    epsilon = P['epsilon']
    m1, m2 = A.shape[0], B.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)
    n = A.shape[1]

    w = cp.Variable(n)
    b = cp.Variable()
    Et1 = cp.Variable(m1, nonneg=True)
    Et2 = cp.Variable(m1, nonneg=True)
    Xi2 = cp.Variable(m2, nonneg=True)
    obj = 0.5 * cp.sum_squares(cp.hstack([w, b])) + C1 * (cp.sum(Et1) + cp.sum(Et2)) + C3 * cp.sum(Xi2)
    cons = [
        A @ w + b * e1 <= epsilon * e1 + Et1,
        -A @ w - b * e1 <= epsilon * e1 + Et2,
        -B @ w - b * e2 >= e2 - Xi2
    ]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj), cons).solve(solver=_default_solver(cp))
    Tf = time.time() - t0

    nrm = np.linalg.norm(w.value) + np.finfo(float).eps
    distance_H = np.abs(Xt @ w.value + float(b.value)) / nrm
    Sol = {'w': w.value, 'b': float(b.value)}
    return distance_H, Tf, Sol


# ===========================================================================
# 14. NPSVM_mod_OvA_qp  (Mod OvA Dual, problema 1)
# ===========================================================================
def NPSVM_mod_OvA_qp(TestX, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    C1, C3 = P['c1'], P['c3']
    epsilon = P['epsilon']
    kerfPara = P['kerfPara']
    m1, m2 = A.shape[0], B.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)

    if kerfPara['type'] == 'lin':
        Ka = A @ A.T; Kb = B @ B.T; Kab = A @ B.T; Kba = B @ A.T
    else:
        Ka = kernelfun(A, kerfPara); Kb = kernelfun(B, kerfPara)
        Kab = kernelfun(A, kerfPara, B); Kba = kernelfun(B, kerfPara, A)

    Math1 = np.block([[Ka, -Ka, Kab], [-Ka, Ka, -Kab], [Kba, -Kba, Kb]])
    One1 = np.block([[np.ones((m1, m1)), -np.ones((m1, m1)), np.ones((m1, m2))],
                     [-np.ones((m1, m1)), np.ones((m1, m1)), -np.ones((m1, m2))],
                     [np.ones((m2, m1)), -np.ones((m2, m1)), np.ones((m2, m2))]])
    Mat1 = Math1 + One1
    vc1 = np.hstack([epsilon * e1, epsilon * e1, -e2])
    Cota1 = np.hstack([C1 * e1, C1 * e1, C3 * e2])
    nvar1 = 2 * m1 + m2

    # CORRECCION: proyectar al cono PSD
    Mat1 = _make_psd(Mat1)

    s1_var = cp.Variable(nvar1)
    obj = 0.5 * cp.quad_form(s1_var, Mat1) + vc1 @ s1_var
    cons = [s1_var >= 0, s1_var <= Cota1]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj), cons).solve(solver=_default_solver(cp))
    Tf = time.time() - t0
    s1 = s1_var.value
    b1 = -np.sum(s1[:m1]) + np.sum(s1[m1:2*m1]) - np.sum(s1[2*m1:])

    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        w1 = -A.T @ (s1[:m1] - s1[m1:2*m1]) - B.T @ s1[2*m1:]
        nrm1 = np.linalg.norm(w1) + np.finfo(float).eps
        fxt1 = TestX @ w1 + b1
    else:
        Ht1 = kernelfun(TestX, kerfPara, A)
        Ht2 = kernelfun(TestX, kerfPara, B)
        fxt1 = -Ht1 @ (s1[:m1] - s1[m1:2*m1]) - Ht2 @ s1[2*m1:] + b1
        nrm1 = np.sqrt(max(float(s1.T @ Math1 @ s1), 0)) + np.finfo(float).eps

    distance_H = np.abs(fxt1) / nrm1
    Sol = {'w1': w1 if kerfPara['type'] == 'lin' else None, 'b1': b1, 's1': s1, 'Tf': Tf}
    return distance_H, Tf, Sol


# ===========================================================================
# 15. NPSVM_mod_OvA_osqp  (Mod OvA Dual, OSQP)
# ===========================================================================
def NPSVM_mod_OvA_osqp(TestX, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    C1, C3 = P['c1'], P['c3']
    epsilon = P['epsilon']
    kerfPara = P['kerfPara']
    m1, m2 = A.shape[0], B.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)

    if kerfPara['type'] == 'lin':
        Ka = A @ A.T; Kb = B @ B.T; Kab = A @ B.T; Kba = B @ A.T
    else:
        Ka = kernelfun(A, kerfPara); Kb = kernelfun(B, kerfPara)
        Kab = kernelfun(A, kerfPara, B); Kba = kernelfun(B, kerfPara, A)

    Math1 = np.block([[Ka, -Ka, Kab], [-Ka, Ka, -Kab], [Kba, -Kba, Kb]])
    One1 = np.block([[np.ones((m1, m1)), -np.ones((m1, m1)), np.ones((m1, m2))],
                     [-np.ones((m1, m1)), np.ones((m1, m1)), -np.ones((m1, m2))],
                     [np.ones((m2, m1)), -np.ones((m2, m1)), np.ones((m2, m2))]])
    Mat1 = Math1 + One1
    vc1 = np.hstack([epsilon * e1, epsilon * e1, -e2])
    Cota1 = np.hstack([C1 * e1, C1 * e1, C3 * e2])
    nvar1 = 2 * m1 + m2

    # CORRECCION: proyectar al cono PSD
    Mat1 = _make_psd(Mat1)

    s1_var = cp.Variable(nvar1)
    obj = 0.5 * cp.quad_form(s1_var, Mat1) + vc1 @ s1_var
    cons = [s1_var >= 0, s1_var <= Cota1]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj), cons).solve(solver=cp.OSQP, verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=15000)
    Tf = time.time() - t0
    s1 = s1_var.value
    b1 = -np.sum(s1[:m1]) + np.sum(s1[m1:2*m1]) - np.sum(s1[2*m1:])

    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        w1 = -A.T @ (s1[:m1] - s1[m1:2*m1]) - B.T @ s1[2*m1:]
        nrm1 = np.linalg.norm(w1) + np.finfo(float).eps
        fxt1 = TestX @ w1 + b1
    else:
        Ht1 = kernelfun(TestX, kerfPara, A)
        Ht2 = kernelfun(TestX, kerfPara, B)
        fxt1 = -Ht1 @ (s1[:m1] - s1[m1:2*m1]) - Ht2 @ s1[2*m1:] + b1
        nrm1 = np.sqrt(max(float(s1.T @ Math1 @ s1), 0)) + np.finfo(float).eps

    distance_H = np.abs(fxt1) / nrm1
    Sol = {'w1': w1 if kerfPara['type'] == 'lin' else None, 'b1': b1, 's1': s1, 'Tf': Tf}
    return distance_H, Tf, Sol


# ===========================================================================
# 16. NPSVM_mod_Birth_primal_cvx  (Mod Birth Primal, problema 2)
# ===========================================================================
def NPSVM_mod_Birth_primal_cvx(Xt, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    C2, C4 = P['c2'], P['c4']
    epsilon = P['epsilon']
    m1, m2 = A.shape[0], B.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)
    n = A.shape[1]

    w = cp.Variable(n)
    b = cp.Variable()
    Et1 = cp.Variable(m2, nonneg=True)
    Et2 = cp.Variable(m2, nonneg=True)
    Xi1 = cp.Variable(m1, nonneg=True)
    obj = 0.5 * cp.sum_squares(cp.hstack([w, b])) + C2 * (cp.sum(Et1) + cp.sum(Et2)) + C4 * cp.sum(Xi1)
    cons = [
        B @ w + b * e2 <= epsilon * e2 + Et1,
        -B @ w - b * e2 <= epsilon * e2 + Et2,
        -A @ w - b * e1 >= e1 - Xi1
    ]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj), cons).solve(solver=_default_solver(cp))
    Tf = time.time() - t0

    nrm = np.linalg.norm(w.value) + np.finfo(float).eps
    distance_H = np.abs(Xt @ w.value + float(b.value)) / nrm
    Sol = {'w': w.value, 'b': float(b.value)}
    return distance_H, Tf, Sol


# ===========================================================================
# 17. NPSVM_mod_Birth_qp  (Mod Birth Dual, problema 2)
# ===========================================================================
def NPSVM_mod_Birth_qp(TestX, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    C2, C4 = P['c2'], P['c4']
    epsilon = P['epsilon']
    kerfPara = P['kerfPara']
    m1, m2 = A.shape[0], B.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)

    if kerfPara['type'] == 'lin':
        Ka = A @ A.T; Kb = B @ B.T; Kab = A @ B.T; Kba = B @ A.T
    else:
        Ka = kernelfun(A, kerfPara); Kb = kernelfun(B, kerfPara)
        Kab = kernelfun(A, kerfPara, B); Kba = kernelfun(B, kerfPara, A)

    Math2 = np.block([[Kb, -Kb, -Kba], [-Kb, Kb, Kba], [-Kab, Kab, Ka]])
    One2 = np.block([[np.ones((m2, m2)), -np.ones((m2, m2)), -np.ones((m2, m1))],
                     [-np.ones((m2, m2)), np.ones((m2, m2)), np.ones((m2, m1))],
                     [-np.ones((m1, m2)), np.ones((m1, m2)), np.ones((m1, m1))]])
    Mat2 = Math2 + One2
    vc2 = np.hstack([epsilon * e2, epsilon * e2, -e1])
    Cota2 = np.hstack([C2 * e2, C2 * e2, C4 * e1])
    nvar2 = 2 * m2 + m1

    # CORRECCION: proyectar al cono PSD
    Mat2 = _make_psd(Mat2)

    s2_var = cp.Variable(nvar2)
    obj = 0.5 * cp.quad_form(s2_var, Mat2) + vc2 @ s2_var
    cons = [s2_var >= 0, s2_var <= Cota2]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj), cons).solve(solver=_default_solver(cp))
    Tf = time.time() - t0
    s2 = s2_var.value
    b2 = -np.sum(s2[:m2]) + np.sum(s2[m2:2*m2]) + np.sum(s2[2*m2:])

    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        w2 = -B.T @ (s2[:m2] - s2[m2:2*m2]) + A.T @ s2[2*m2:]
        nrm2 = np.linalg.norm(w2) + np.finfo(float).eps
        fxt2 = TestX @ w2 + b2
    else:
        Ht2 = kernelfun(TestX, kerfPara, B)
        Ht1 = kernelfun(TestX, kerfPara, A)
        fxt2 = -Ht2 @ (s2[:m2] - s2[m2:2*m2]) + Ht1 @ s2[2*m2:] + b2
        nrm2 = np.sqrt(max(float(s2.T @ Math2 @ s2), 0)) + np.finfo(float).eps

    distance_H = np.abs(fxt2) / nrm2
    Sol = {'w2': w2 if kerfPara['type'] == 'lin' else None, 'b2': b2, 's2': s2, 'Tf': Tf}
    return distance_H, Tf, Sol


# ===========================================================================
# 18. NPSVM_mod_Birth_osqp  (Mod Birth Dual, OSQP)
# ===========================================================================
def NPSVM_mod_Birth_osqp(TestX, DataTrain, P):
    cp = _check_cvxpy()
    A = DataTrain['A']
    B = DataTrain['B']
    C2, C4 = P['c2'], P['c4']
    epsilon = P['epsilon']
    kerfPara = P['kerfPara']
    m1, m2 = A.shape[0], B.shape[0]
    e1, e2 = np.ones(m1), np.ones(m2)

    if kerfPara['type'] == 'lin':
        Ka = A @ A.T; Kb = B @ B.T; Kab = A @ B.T; Kba = B @ A.T
    else:
        Ka = kernelfun(A, kerfPara); Kb = kernelfun(B, kerfPara)
        Kab = kernelfun(A, kerfPara, B); Kba = kernelfun(B, kerfPara, A)

    Math2 = np.block([[Kb, -Kb, -Kba], [-Kb, Kb, Kba], [-Kab, Kab, Ka]])
    One2 = np.block([[np.ones((m2, m2)), -np.ones((m2, m2)), -np.ones((m2, m1))],
                     [-np.ones((m2, m2)), np.ones((m2, m2)), np.ones((m2, m1))],
                     [-np.ones((m1, m2)), np.ones((m1, m2)), np.ones((m1, m1))]])
    Mat2 = Math2 + One2
    vc2 = np.hstack([epsilon * e2, epsilon * e2, -e1])
    Cota2 = np.hstack([C2 * e2, C2 * e2, C4 * e1])
    nvar2 = 2 * m2 + m1

    # CORRECCION: proyectar al cono PSD
    Mat2 = _make_psd(Mat2)

    s2_var = cp.Variable(nvar2)
    obj = 0.5 * cp.quad_form(s2_var, Mat2) + vc2 @ s2_var
    cons = [s2_var >= 0, s2_var <= Cota2]
    t0 = time.time()
    cp.Problem(cp.Minimize(obj), cons).solve(solver=cp.OSQP, verbose=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=15000)
    Tf = time.time() - t0
    s2 = s2_var.value
    b2 = -np.sum(s2[:m2]) + np.sum(s2[m2:2*m2]) + np.sum(s2[2*m2:])

    mt = TestX.shape[0]
    if kerfPara['type'] == 'lin':
        w2 = -B.T @ (s2[:m2] - s2[m2:2*m2]) + A.T @ s2[2*m2:]
        nrm2 = np.linalg.norm(w2) + np.finfo(float).eps
        fxt2 = TestX @ w2 + b2
    else:
        Ht2 = kernelfun(TestX, kerfPara, B)
        Ht1 = kernelfun(TestX, kerfPara, A)
        fxt2 = -Ht2 @ (s2[:m2] - s2[m2:2*m2]) + Ht1 @ s2[2*m2:] + b2
        nrm2 = np.sqrt(max(float(s2.T @ Math2 @ s2), 0)) + np.finfo(float).eps

    distance_H = np.abs(fxt2) / nrm2
    Sol = {'w2': w2 if kerfPara['type'] == 'lin' else None, 'b2': b2, 's2': s2, 'Tf': Tf}
    return distance_H, Tf, Sol


# ===========================================================================
# DEMO
# ===========================================================================
