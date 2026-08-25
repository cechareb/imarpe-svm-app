"""
SVM_MATLAB_TO_PYTHON
====================
Traducción fiel a Python de los algoritmos SVM Soft-Margin y auxiliares
originalmente escritos en MATLAB (.m).

Archivos cubiertos:
  1. kernelfun.m
  2. quadsolve.m
  3. SVM_softcvx.m
  4. SVM_softprim_cvx.m
  5. SVM_dual_qp.m
  6. SVM_soft_quadsolve.m
  7. L1_LogRegression_cvx.m

Dependencias: numpy, cvxpy
  pip install numpy cvxpy
"""

import numpy as np
import time

# --- Compatibilidad de solver (ECOS fue retirado de cvxpy>=1.6) ---
def _default_solver(cp):
    for s in ('ECOS', 'CLARABEL', 'SCS'):
        if s in cp.installed_solvers():
            return getattr(cp, s)
    return None



# ---------------------------------------------------------------------------
# Opcional: cvxpy se importa dentro de cada función para dar mensajes claros
# si no está instalado.
# ---------------------------------------------------------------------------


def _check_cvxpy():
    try:
        import cvxpy as cp
        return cp
    except ImportError:
        raise ImportError(
            "cvxpy no está instalado. Ejecuta:  pip install cvxpy"
        )


# ===========================================================================
# 1. kernelfun  (Funciones de kernel)
# ===========================================================================
def kernelfun(Xtrain, kerfPara, Xt=None):
    """
    Construye la matriz de kernel.

    Parametros
    ----------
    Xtrain : ndarray (N, d)
        Datos de entrenamiento.
    kerfPara : dict
        {'type': 'rbf'|'lin'|'poly', 'pars': [...]}
        - rbf  : pars[0] = sigma^2 (ancho de banda)
        - lin  : sin parametros extra
        - poly : pars[0] = offset, pars[1] = grado
    Xt : ndarray (Nt, d), opcional
        Datos de test. Si es None, devuelve K(Xtrain, Xtrain).

    Retorna
    -------
    omega : ndarray
        Matriz de kernel N x N  o  N x Nt.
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
# 2. quadsolve  (Solver QP primal-dual interior-point)
# ===========================================================================
def quadsolve(Q, c, A, b, C):
    """
    Resuelve:
        minimize    c'*x + 0.5*x'*Q*x
        subject to  A*x = b
                    0 <= x <= C

    Metodo: primal-dual predictor-corrector con barrera logaritmica.
    Traduccion fiel del codigo MATLAB de Elisseeff (1999).

    Parametros
    ----------
    Q : ndarray (n, n)   simetrica definida positiva
    c : ndarray (n, 1)
    A : ndarray (m, n)   restricciones de igualdad
    b : ndarray (m, 1)
    C : float            caja superior (use np.inf si no hay caja)

    Retorna
    -------
    x, y, z, s, w, flag
        x -> variables primales (n,1)
        y -> multiplicadores de igualdad (m,1)
        z -> variables duales de x (n,1)
        s -> variable de holgura (n,1)  (vacio si C==inf)
        w -> variable dual de s (n,1)   (vacio si C==inf)
        flag -> 0 = optimo, 1 = problema/no convergio
    """
    verbose = 0
    n = Q.shape[0]
    m = A.shape[0] if A.size > 0 else 0
    flag = 1

    # Constantes del metodo (HOPDM / LOQO)
    dinf = 1e-14
    smallz = 1e-14
    smallt = 2.3e-16
    opttol = 1e-6
    itref = 1
    mu = 1.0
    maxiter = 50

    # Inicializacion
    x = np.ones((n, 1))
    z = np.ones((n, 1))
    y = np.ones((m, 1)) if m > 0 else np.empty((0, 1))
    if C < np.inf:
        s = np.ones((n, 1))
        w = np.ones((n, 1))
    else:
        s = np.empty((0, 1))
        w = np.empty((0, 1))

    # Analisis de dependencia de restricciones (QR de A')
    if m > 0:
        QQ, RR = np.linalg.qr(A.T, mode='reduced')
        mm, nb = QQ.shape
        ind = np.arange(nb)
        for i in range(nb):
            if abs(RR[i, i]) < 1e-10:
                ind[i] = -1
        indice = np.where(ind >= 0)[0]
        if len(indice) == 0:
            A = np.empty((0, n))
            m = 0
            y = np.empty((0, 1))
        else:
            A = A[indice, :]
            b = b[indice].reshape(-1, 1)
            if y.size > 0:
                y = y[indice].reshape(-1, 1)
            m = len(indice)
    else:
        A = np.empty((0, n))

    # Escalamiento si hay caja
    if C < np.inf:
        u = np.ones((n, 1))
        Q = Q * C
        b = b / C
        c = c.copy()
        opttol = opttol / C

    cont = 1
    objQ = 0.5 * float(x.T @ Q @ x)
    pobjo = abs(float(c.T @ x) + objQ) + 1.0

    if C < np.inf:
        if m > 0:
            dobj = float(b.T @ y - u.T @ w) - objQ
        else:
            dobj = float(-u.T @ w) - objQ
    else:
        if m > 0:
            dobj = float(b.T @ y) - objQ
        else:
            dobj = -objQ
    dobjo = abs(dobj)

    # -------------------- BUCLE PRINCIPAL --------------------
    while cont and (itref <= maxiter):
        objQ = 0.5 * float(x.T @ Q @ x)
        pobj = float(c.T @ x) + objQ

        if C < np.inf:
            if m > 0:
                dobj = float(b.T @ y - u.T @ w) - objQ
            else:
                dobj = float(-u.T @ w) - objQ
        else:
            if m > 0:
                dobj = float(b.T @ y) - objQ
            else:
                dobj = -objQ

        dlgap = pobj - dobj
        dp = abs(pobj) / (abs(pobjo) + 1.0)
        dd = abs(dobj) / (abs(dobjo) + 1.0)
        dobjo = dobj
        pobjo = pobj

        if verbose:
            print(f"{itref} - pobj : {pobj:.6f} - dobj : {dobj:.6f}")

        if dp > 1e6:
            print("Solucion no acotada en el primal. Saliendo.")
            return x, y, z, s, w, flag
        if dd > 1e6:
            print("Solucion no acotada en el dual. Saliendo.")
            return x, y, z, s, w, flag

        oldgap = dlgap
        dp = abs(dobj) + 1.0
        if (abs(dlgap) / dp) <= opttol and itref > 1:
            if verbose:
                print("Solucion optima encontrada. Saliendo.")
            cont = 0
            break

        dp = dp + abs(pobj)
        T = abs(dlgap) / dp

        # Heuristica de alejamiento de cero (HOPDM)
        if itref <= 3:
            ax = 2e-3
            az = 1e-3
        elif T >= 0.8:
            ax = 2e-4
            az = 1e-4
        elif T >= 0.1:
            ax = 2e-5
            az = 1e-5
        elif T >= 0.01:
            ax = 2e-6
            az = 1e-6
        elif T >= 0.001:
            ax = 2e-7
            az = 1e-7
        elif T >= 0.0001:
            ax = 2e-8
            az = 1e-7
        elif T >= 0.00001:
            ax = 2e-9
            az = 1e-9
        else:
            ax = T * 1e-5
            az = ax

        x = x + ax
        z = z + az
        if C < np.inf:
            s = s + ax
            w = w + az

        # Residuos
        if m > 0:
            xi_b = -A @ x + b
            xi_c = c - A.T @ y - z + Q @ x
        else:
            xi_b = np.empty((0, 1))
            xi_c = c - z + Q @ x

        xi_z = -x * z
        if C < np.inf:
            xi_c = xi_c + w
            xi_u = u - x - s
            xi_w = -s * w

        # Theta
        if C < np.inf:
            dp = x
            if np.max(np.abs(dp)) <= smallz:
                print("Problema de condicionamiento para invertir theta. Abortar.")
                return x, y, z, s, w, flag
            dpp = s
            if np.max(np.abs(dpp)) <= smallz:
                print("Problema de condicionamiento para invertir theta. Abortar.")
                return x, y, z, s, w, flag
            theta = z / dp + w / dpp
        else:
            dp = x
            if np.max(np.abs(dp)) <= smallz:
                print("Problema de condicionamiento para invertir theta. Abortar.")
                return x, y, z, s, w, flag
            theta = z / dp

        neglect = np.where(theta < smallt)[0]
        if len(neglect) > 0:
            theta[neglect] = 0.0

        neglect = np.where(theta >= 1e8)[0]
        if len(neglect) > 0:
            theta[neglect] = 1e4 * np.sqrt(theta[neglect])

        # Factorizar H
        H = np.zeros((n + m, n + m))
        H[0:n, 0:n] = -Q - np.diag(theta.flatten())
        if m > 0:
            H[n:n + m, 0:n] = A
            H[0:n, n:n + m] = A.T

        # Predictor
        if C < np.inf:
            f = xi_c - xi_z / x + (xi_w - xi_u * w) / s
            h = xi_b
        else:
            f = xi_c - xi_z / x
            h = xi_b

        rhs = np.vstack([f, h]) if m > 0 else f
        delta = np.linalg.solve(H, rhs)
        dx = delta[0:n]
        dy = delta[n:n + m] if m > 0 else np.empty((0, 1))
        dz = (xi_z - z * dx) / x
        if C < np.inf:
            ds = xi_u - dx
            dw = (xi_w - w * ds) / s

        # Paso maximo predictor
        indz = np.where(dz < 0)[0]
        indx = np.where(dx < 0)[0]
        inds = np.array([], dtype=int)
        mins = 1.0
        indw = np.array([], dtype=int)
        minw = 1.0

        if C < np.inf:
            inds = np.where(ds < 0)[0]
            indw = np.where(dw < 0)[0]
            if len(inds) > 0:
                mins = np.min(-(s[inds] - dinf) / ds[inds])
            if len(indw) > 0:
                minw = np.min(-(w[indw] - dinf) / dw[indw])

        if len(indx) > 0:
            minx = np.min(-(x[indx] - dinf) / dx[indx])
        else:
            minx = 1.0

        apk = min([minx, mins, 1.0])

        if len(indz) > 0:
            minz = np.min(-(z[indz] - dinf) / dz[indz])
        else:
            minz = 1.0

        adk = min([minw, minz, 1.0])

        ax_sum = float(np.sum(x * z))
        as_sum = float(np.sum((x + apk * dx) * (z + adk * dz)))
        az_sum = float(np.sum(dx ** 2 + dz ** 2))

        if C < np.inf:
            ax_sum += float(np.sum(s * w))
            as_sum += float(np.sum((s + apk * ds) * (w + adk * dw)))
            az_sum += float(np.sum(ds ** 2 + dw ** 2))

        if as_sum <= opttol:
            if verbose:
                print(f"Gap complementario menor que {opttol}")
            cont = 0
            x = x + apk * dx
            y = y + adk * dy
            z = z + adk * dz
            if C < np.inf:
                s = s + apk * ds
                w = w + adk * dw
            break

        ap = min(apk, adk)
        mu = (ax_sum / (2.0 * n)) * ((0.95 * (1.0 / ap) - 1.0) ** 2) / ((0.95 * (1.0 / ap) + 10.0) ** 2)

        # Corrector (Mehrotra)
        xi_z = -x * z + mu * np.ones_like(x) - dx * dz
        f = xi_c - xi_z / x
        if C < np.inf:
            xi_w = -s * w + mu * np.ones_like(s) - ds * dw
            f = f + xi_w / s - (w * xi_u) / s
        h = xi_b

        rhs = np.vstack([f, h]) if m > 0 else f
        delta = np.linalg.solve(H, rhs)
        dx = delta[0:n]
        dy = delta[n:n + m] if m > 0 else np.empty((0, 1))
        dz = (xi_z - z * dx) / x
        if C < np.inf:
            ds = xi_u - dx
            dw = (xi_w - w * ds) / s

        indz = np.where(dz < 0)[0]
        indx = np.where(dx < 0)[0]
        if C < np.inf:
            inds = np.where(ds < 0)[0]
            indw = np.where(dw < 0)[0]
            if len(inds) > 0:
                mins = np.min(-s[inds] / ds[inds])
            else:
                mins = 1.0
            if len(indw) > 0:
                minw = np.min(-w[indw] / dw[indw])
            else:
                minw = 1.0

        if len(indx) > 0:
            minx = np.min(-x[indx] / dx[indx])
        else:
            minx = 1.0

        alpha_p = min([minx, mins, 1.0])

        if len(indz) > 0:
            minz = np.min(-z[indz] / dz[indz])
        else:
            minz = 1.0

        alpha_d = min([minw, minz, 1.0])

        fp = 0.9 * min(alpha_p, alpha_d)
        fd = 0.9 * min(alpha_d, alpha_p)

        x = x + fp * dx
        y = y + fd * dy
        z = z + fd * dz
        if C < np.inf:
            w = w + fd * dw
            s = s + fp * ds

        itref += 1

    if cont == 0:
        if verbose:
            print(f"Solucion optima encontrada tras {itref} iteraciones.")
        flag = 0

    # Rescalar
    if C < np.inf:
        x = C * x

    return x, y, z, s, w, flag


# ===========================================================================
# 3. SVM_softcvx  (Primal soft-margin con CVX)
# ===========================================================================
def svm_soft_cvx(X, Y, TestX, FunPara):
    """
    SVM Soft Margin - Formulacion PRIMAL (lineal).
    Min 0.5*||w||^2 + C*(sum(Xi1)+sum(Xi2))
    s.t.  A*w + b*e1 >= e1 - Xi1
         -B*w - b*e2 >= e2 - Xi2
    """
    cp = _check_cvxpy()

    fin1 = np.where(Y == 1)[0]
    fin2 = np.where(Y == -1)[0]
    A = X[fin1, :]
    B = X[fin2, :]
    c = FunPara['c']

    m1 = A.shape[0]
    m2 = B.shape[0]
    e1 = np.ones(m1)
    e2 = np.ones(m2)
    n = A.shape[1]

    w = cp.Variable(n)
    b = cp.Variable()
    Xi1 = cp.Variable(m1, nonneg=True)
    Xi2 = cp.Variable(m2, nonneg=True)

    objective = 0.5 * cp.sum_squares(w) + c * (cp.sum(Xi2) + cp.sum(Xi1))
    constraints = [
        A @ w + b * e1 >= e1 - Xi1,
        -B @ w - b * e2 >= e2 - Xi2
    ]

    prob = cp.Problem(cp.Minimize(objective), constraints)
    t0 = time.time()
    prob.solve(solver=_default_solver(cp))
    Tf = time.time() - t0

    m = TestX.shape[0]
    Val_TestX = TestX @ w.value + float(b.value) * np.ones(m)
    Ytest = np.sign(Val_TestX)
    Ytest[Ytest == 0] = 1
    return Ytest, Tf, Val_TestX


# ===========================================================================
# 4. SVM_softprim_cvx  (Primal + metadatos de vectores soporte)
# ===========================================================================
def svm_soft_prim_cvx(X, Y, TestX, FunPara):
    """
    Igual que svm_soft_cvx pero retorna Sol con w, b y sv_index.
    """
    cp = _check_cvxpy()

    fin1 = np.where(Y == 1)[0]
    fin2 = np.where(Y == -1)[0]
    A = X[fin1, :]
    B = X[fin2, :]
    c = FunPara['c']

    m1 = A.shape[0]
    m2 = B.shape[0]
    e1 = np.ones(m1)
    e2 = np.ones(m2)
    n = A.shape[1]

    w = cp.Variable(n)
    b = cp.Variable()
    Xi1 = cp.Variable(m1, nonneg=True)
    Xi2 = cp.Variable(m2, nonneg=True)

    objective = 0.5 * cp.sum_squares(w) + c * (cp.sum(Xi2) + cp.sum(Xi1))
    constraints = [
        A @ w + b * e1 >= e1 - Xi1,
        -B @ w - b * e2 >= e2 - Xi2
    ]

    prob = cp.Problem(cp.Minimize(objective), constraints)
    t0 = time.time()
    prob.solve(solver=_default_solver(cp))
    Tf = time.time() - t0

    Sol = {}
    Sol['w'] = w.value
    Sol['b'] = float(b.value)

    f = X @ w.value + float(b.value)
    margin = Y * f
    tol = 1e-5
    Sol['sv_index'] = np.where(margin <= 1 + tol)[0]

    m = TestX.shape[0]
    Val_TestX = TestX @ w.value + float(b.value) * np.ones(m)
    Ytest = np.sign(Val_TestX)
    Ytest[Ytest == 0] = 1
    return Ytest, Tf, Sol


# ===========================================================================
# 5. SVM_dual_qp  (Dual soft-margin con solver QP tipo quadprog)
# ===========================================================================
def svm_dual_qp(X, Y, Xt, FunPara):
    """
    SVM Soft Margin - Formulacion DUAL con kernel.
    minimize  0.5*alpha'*K*alpha - e'*alpha
    s.t.      Y'*alpha = 0
              0 <= alpha <= C
    """
    cp = _check_cvxpy()

    C = FunPara['c']
    kerfPara = FunPara['kerfPara']
    m = X.shape[0]
    e = np.ones(m)

    if kerfPara['type'] == 'lin':
        K = X @ X.T
    else:
        K = kernelfun(X, kerfPara)

    K = K * (Y[:, None] * Y[None, :])
    K = (K + K.T) / 2.0  # simetrizar por estabilidad numerica
    eps = 1e-8
    K = K + eps * np.eye(m)
    _mineig = np.linalg.eigvalsh(K).min()
    if _mineig < eps:
        K = K + (eps - _mineig + 1e-9) * np.eye(m)

    alpha_var = cp.Variable(m)
    objective = 0.5 * cp.quad_form(alpha_var, cp.psd_wrap(K)) - cp.sum(alpha_var)
    constraints = [Y @ alpha_var == 0, alpha_var >= 0, alpha_var <= C]

    prob = cp.Problem(cp.Minimize(objective), constraints)
    t0 = time.time()
    prob.solve(solver=_default_solver(cp))
    Tf = time.time() - t0

    alpha = alpha_var.value
    Sol = {}
    Sol['alpha'] = alpha
    alphaY = alpha * Y
    # dual de la restriccion de igualdad
    bias = float(constraints[0].dual_value)
    Sol['b'] = bias

    if kerfPara['type'] == 'lin':
        w = X.T @ alphaY
        Sol['w'] = w
        Val_Xt = Xt @ w + bias
    else:
        Kt = kernelfun(X, kerfPara, Xt)
        Val_Xt = Kt.T @ alphaY + bias

    Sol['Val_Xt'] = Val_Xt
    Ytest = np.ones_like(Val_Xt)
    Ytest[Val_Xt < 0] = -1

    tol = 1e-4
    sv_index = np.where(alpha > tol)[0]
    free_sv_index = np.where((alpha > tol) & (alpha < C - tol))[0]
    Sol['sv_index'] = sv_index
    Sol['free_sv_index'] = free_sv_index
    return Ytest, Tf, Sol


# ===========================================================================
# 6. SVM_soft_quadsolve  (Dual soft-margin con quadsolve propio)
# ===========================================================================
def svm_soft_quadsolve(X, Y, Xt, FunPara):
    """
    SVM Soft Margin Dual usando el solver quadsolve implementado en Python.
    """
    C = FunPara['c']
    kerfPara = FunPara['kerfPara']

    if kerfPara['type'] == 'lin':
        K = X @ X.T
    else:
        K = kernelfun(X, kerfPara)

    K = K * (Y[:, None] * Y[None, :])

    t0 = time.time()
    alpha, b_out, _, _, _, flag = quadsolve(
        K,
        -np.ones((K.shape[0], 1)),
        Y.reshape(1, -1),
        np.array([[0.0]]),
        C
    )
    Tf = time.time() - t0

    bias = -float(b_out)
    Sol = {}
    Sol['alpha'] = alpha.flatten()
    alphaY = alpha.flatten() * Y
    Sol['b'] = bias

    if kerfPara['type'] == 'lin':
        w = X.T @ alphaY
        Sol['w'] = w
        Val_Xt = Xt @ w + bias
    else:
        Kt = kernelfun(X, kerfPara, Xt)
        Val_Xt = Kt.T @ alphaY + bias

    Sol['Val_Xt'] = Val_Xt
    Ytest = np.ones_like(Val_Xt)
    Ytest[Val_Xt < 0] = -1

    tol = 1e-4
    sv_index = np.where(alpha.flatten() > tol)[0]
    free_sv_index = np.where((alpha.flatten() > tol) & (alpha.flatten() < C - tol))[0]
    Sol['sv_index'] = sv_index
    Sol['free_sv_index'] = free_sv_index
    Sol['flag'] = flag
    return Ytest, Tf, Sol


# ===========================================================================
# 7. L1_LogRegression_cvx  (Regresion Logistica L1, no es SVM)
# ===========================================================================
def l1_logregression_cvx(data, labels, TestX, C):
    """
    Regresion logistica con regularizacion L1.
    minimize  ||w||_1 + C * sum( log(1 + exp(-labels .* (data*w))) )
    """
    cp = _check_cvxpy()

    num, dim = data.shape
    w = cp.Variable(dim)
    objective = cp.norm(w, 1) + C * cp.sum(cp.logistic(cp.multiply(-labels, data @ w)))
    prob = cp.Problem(cp.Minimize(objective))
    prob.solve(solver=_default_solver(cp))

    Sol = {'w': w.value}
    Val_TestX = TestX @ w.value
    Ytest = np.sign(Val_TestX)
    Ytest[Ytest == 0] = 1
    return Ytest, Sol


# ===========================================================================
# DEMO
# ===========================================================================
