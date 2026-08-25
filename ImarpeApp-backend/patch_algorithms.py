#!/usr/bin/env python3
"""
PATCH_ALGORITHMS.PY
===================
Adapta los 5 archivos de algoritmos originales (SVM1, SVM2_corregido, SVM3,
SVM4_corregido, SVM5) para usar dentro del backend FastAPI:

  1. Elimina los bloques de demo (__main__).
  2. Reemplaza solver=cp.ECOS por _default_solver(cp) con fallback
     ECOS -> CLARABEL -> SCS (ECOS fue retirado de cvxpy >= 1.6).
  3. En SVM1.svm_dual_qp: jitter adaptativo + cp.psd_wrap para que la
     matriz del dual pase la certificacion PSD de cvxpy 1.9 (con datos
     escalados el kernel puede tener autovalores ~ -1e-13).
  4. Genera services/algorithms/svm1.py ... svm5.py + __init__.py.

Uso (desde la carpeta raiz del backend):
    python patch_algorithms.py /ruta/a/los/archivos/originales

donde esa ruta contiene SVM1.py, SVM2_corregido.py, SVM3.py,
SVM4_corregido.py y SVM5.py
"""

import os
import re
import sys

SOLVER_HELPER = '''
# --- Compatibilidad de solver (ECOS fue retirado de cvxpy>=1.6) ---
def _default_solver(cp):
    for s in ('ECOS', 'CLARABEL', 'SCS'):
        if s in cp.installed_solvers():
            return getattr(cp, s)
    return None

'''

SRC_MAP = {
    "SVM1.py": "svm1.py",
    "SVM2_corregido.py": "svm2.py",
    "SVM3.py": "svm3.py",
    "SVM4_corregido.py": "svm4.py",
    "SVM5.py": "svm5.py",
}

# Refuerzo numerico para svm_dual_qp (SVM1)
OLD_JITTER = "    eps = 1e-8\n    K = K + eps * np.eye(m)"
NEW_JITTER = (
    "    eps = 1e-8\n"
    "    K = K + eps * np.eye(m)\n"
    "    _mineig = np.linalg.eigvalsh(K).min()\n"
    "    if _mineig < eps:\n"
    "        K = K + (eps - _mineig + 1e-9) * np.eye(m)"
)
OLD_QUADFORM = "objective = 0.5 * cp.quad_form(alpha_var, K)"
NEW_QUADFORM = "objective = 0.5 * cp.quad_form(alpha_var, cp.psd_wrap(K))"


def patch_file(src_path: str) -> str:
    with open(src_path, encoding="utf-8") as f:
        code = f.read()

    # 1. Quitar demo __main__
    code = code.split('if __name__ == "__main__":')[0].rstrip() + "\n"

    # 2. Solver dinamico
    code = re.sub(r"solver=cp\.ECOS", "solver=_default_solver(cp)", code)

    # 3. Refuerzo numerico SVM1
    if os.path.basename(src_path) == "SVM1.py":
        if OLD_JITTER in code:
            code = code.replace(OLD_JITTER, NEW_JITTER)
        if OLD_QUADFORM in code:
            code = code.replace(OLD_QUADFORM, NEW_QUADFORM)

    # 4. Insertar helper despues del ultimo import del encabezado
    lines = code.split("\n")
    insert_at = 0
    for i, line in enumerate(lines[:60]):
        if line.startswith("import ") or line.startswith("from "):
            insert_at = i + 1
    lines.insert(insert_at, SOLVER_HELPER)
    return "\n".join(lines)


def main():
    src_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    out_dir = os.path.join("services", "algorithms")
    os.makedirs(out_dir, exist_ok=True)

    for src_name, dst_name in SRC_MAP.items():
        src_path = os.path.join(src_dir, src_name)
        if not os.path.exists(src_path):
            print(f"[ERROR] No se encontro {src_path}")
            sys.exit(1)
        patched = patch_file(src_path)
        with open(os.path.join(out_dir, dst_name), "w", encoding="utf-8") as f:
            f.write(patched)
        n_solver = patched.count("_default_solver(cp)")
        print(f"[OK] {src_name} -> {out_dir}/{dst_name} ({n_solver} solvers adaptados)")

    init_path = os.path.join(out_dir, "__init__.py")
    open(init_path, "a").close()
    print(f"[OK] {init_path} creado")
    print("\nListo. Verifique con:  python -c \"from services.algorithms import svm1, svm2, svm3, svm4, svm5\"")


if __name__ == "__main__":
    main()
