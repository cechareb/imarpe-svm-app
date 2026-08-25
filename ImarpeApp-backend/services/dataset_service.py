"""
DATASET SERVICE
===============
Carga, perfilado y preprocesamiento generico de datasets para clasificacion.
Soporta CSV (cualquier delimitador, con o sin encabezado), XLSX, JSON y
archivos .data/.txt de UCI.

Responsabilidades:
  - Deteccion de delimitador y de archivos sin encabezado
  - Codigos de faltantes: -999, -9999, ?, NA, vacios
  - Expansion de columnas temporales (Fecha YYYYMMDD, Hora HH:MM:SS)
  - Codificacion de features categoricas
  - Imputacion (mediana/media/moda) o eliminacion de filas
  - Escalado StandardScaler
  - Ranking de features (ANOVA F) para seleccion automatica
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import f_classif

MISSING_CODES = [-999, -9999, -999.0, -9999.0]
NA_STRINGS = ['?', 'NA', 'N/A', 'na', '']

# Nombres tipicos de columna objetivo (en orden de prioridad)
TARGET_HINTS = ['class', 'target', 'region', 'biomasa', 'label', 'tipo', 'clase', 'y']


class DatasetService:

    # ------------------------------------------------------------------
    # CARGA
    # ------------------------------------------------------------------
    def load(self, filepath: str) -> pd.DataFrame:
        ext = os.path.splitext(filepath)[1].lower()
        if ext in ('.csv', '.data', '.txt'):
            try:
                df = pd.read_csv(filepath, sep=None, engine='python', na_values=NA_STRINGS)
            except Exception:
                df = pd.read_csv(filepath, na_values=NA_STRINGS)
            # Archivo sin encabezado: la mayoria de los "nombres" de columna
            # son en realidad valores de datos (iris: 4/5 numericos + nombre
            # de clase; glass/statlog/waveform: todos numericos)
            if len(df.columns) > 0:
                frac_values = np.mean([self._looks_like_value(c) for c in df.columns])
                if frac_values >= 0.5:
                    df = pd.read_csv(filepath, sep=None, engine='python',
                                     header=None, na_values=NA_STRINGS)
                    df.columns = [f'col_{i}' for i in range(df.shape[1])]
        elif ext == '.xlsx':
            df = pd.read_excel(filepath, na_values=NA_STRINGS)
        elif ext == '.json':
            df = pd.read_json(filepath)
        else:
            raise ValueError(f"Formato no soportado: {ext}")

        df = df.replace(MISSING_CODES, np.nan)
        return df

    @staticmethod
    def _looks_like_value(col) -> bool:
        try:
            float(str(col))
            return True
        except ValueError:
            return False

    # ------------------------------------------------------------------
    # PERFILADO (lo que ve el usuario en la pantalla de preprocesamiento)
    # ------------------------------------------------------------------
    def profile(self, df: pd.DataFrame) -> dict:
        columns_info = []
        for col in df.columns:
            s = df[col]
            if self._is_temporal(s):
                dtype = "Fecha/Hora"
            elif pd.api.types.is_numeric_dtype(s):
                dtype = "Numerica"
            else:
                dtype = "Categorica"
            columns_info.append({
                "name": str(col),
                "dtype": dtype,
                "missing": int(s.isnull().sum()),
                "unique": int(s.nunique(dropna=True))
            })
        return {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "missing_total": int(df.isnull().sum().sum()),
            "columns_info": columns_info,
            "suggested_target": self._suggest_target(df)
        }

    def _suggest_target(self, df: pd.DataFrame) -> str:
        cols = [str(c) for c in df.columns]
        lowered = {c.lower(): c for c in cols}
        for hint in TARGET_HINTS:
            if hint in lowered:
                return lowered[hint]
        for c in cols:  # coincidencia parcial (ej. "Class", "target_col")
            for hint in TARGET_HINTS:
                if c.lower().startswith(hint):
                    return c
        return cols[-1] if cols else ""

    # ------------------------------------------------------------------
    # DETECCION / EXPANSION TEMPORAL
    # ------------------------------------------------------------------
    def _is_temporal(self, s: pd.Series) -> bool:
        nn = s.dropna()
        if len(nn) == 0:
            return False
        if pd.api.types.is_numeric_dtype(s):
            return nn.astype('Int64', errors='ignore').astype(str).str.match(r'^\d{8}$').mean() > 0.9
        return nn.astype(str).str.match(r'^\d{1,2}:\d{2}(:\d{2})?$').mean() > 0.9

    def _expand_temporal(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        s = df[col]
        nn = s.dropna()
        if len(nn) == 0:
            return df
        # Fecha tipo YYYYMMDD -> year / month / day
        if pd.api.types.is_numeric_dtype(s) and \
           nn.astype('Int64', errors='ignore').astype(str).str.match(r'^\d{8}$').mean() > 0.9:
            ss = s.astype('Int64', errors='ignore').astype(str)
            df[f'{col}_year'] = pd.to_numeric(ss.str[:4], errors='coerce')
            df[f'{col}_month'] = pd.to_numeric(ss.str[4:6], errors='coerce')
            df[f'{col}_day'] = pd.to_numeric(ss.str[6:8], errors='coerce')
            return df.drop(columns=[col])
        # Hora tipo HH:MM[:SS] -> hora decimal
        if s.dtype == object and nn.astype(str).str.match(r'^\d{1,2}:\d{2}(:\d{2})?$').mean() > 0.9:
            def to_dec(v):
                if pd.isna(v):
                    return np.nan
                p = str(v).split(':')
                sec = float(p[2]) / 3600 if len(p) > 2 else 0.0
                return float(p[0]) + float(p[1]) / 60 + sec
            df[f'{col}_dec'] = s.apply(to_dec)
            return df.drop(columns=[col])
        return df

    # ------------------------------------------------------------------
    # PREPROCESAMIENTO
    # ------------------------------------------------------------------
    def preprocess(self, df: pd.DataFrame, cfg: dict) -> dict:
        target = cfg['target_column']
        strategy = cfg.get('missing_strategy', 'median')
        scale = cfg.get('scale', True)

        if target not in df.columns:
            raise ValueError(f"La columna objetivo '{target}' no existe en el dataset")

        work = df.copy()
        for col in list(work.columns):
            if col != target:
                work = self._expand_temporal(work, col)

        work = work.dropna(subset=[target])
        y_raw = work[target]
        X = work.drop(columns=[target])

        # Eliminar columnas completamente vacias
        X = X.dropna(axis=1, how='all')

        # Codificar features categoricas (NaN se conserva para imputar luego)
        for c in X.select_dtypes(exclude=[np.number]).columns:
            codes, _ = pd.factorize(X[c])
            X[c] = pd.Series(codes, index=X.index).replace(-1, np.nan).astype(float)

        missing_before = int(X.isnull().sum().sum())
        dropped = 0

        if strategy == 'drop':
            mask = X.notna().all(axis=1)
            dropped = int((~mask).sum())
            X = X[mask]
            y_raw = y_raw[mask]
        else:
            for c in X.columns:
                if X[c].isnull().any():
                    if strategy == 'mean':
                        v = X[c].mean()
                    elif strategy == 'mode':
                        m = X[c].mode()
                        v = m.iloc[0] if len(m) else 0.0
                    else:  # median
                        v = X[c].median()
                    X[c] = X[c].fillna(0.0 if pd.isna(v) else v)

        if len(X) == 0:
            raise ValueError("El preprocesamiento elimino todas las filas del dataset")

        le = LabelEncoder()
        y = le.fit_transform(y_raw.values)
        classes = [str(c) for c in le.classes_]
        if len(classes) < 2:
            raise ValueError("La columna objetivo tiene una sola clase; se necesitan al menos 2")

        features = X.columns.tolist()
        Xv = X.values.astype(float)

        # Ranking de features (ANOVA F) para seleccion automatica
        try:
            f_scores, _ = f_classif(Xv, y)
            # Features casi constantes producen inf/NaN -> se marcan con 0
            f_scores = np.nan_to_num(f_scores, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            f_scores = np.zeros(len(features))
        ranking = sorted(
            [{"feature": f, "score": float(s)} for f, s in zip(features, f_scores)],
            key=lambda r: r["score"], reverse=True
        )

        scaler = StandardScaler()
        X_final = scaler.fit_transform(Xv) if scale else Xv

        return {
            "X": X_final,
            "y": y,
            "classes": classes,
            "features": features,
            "ranking": ranking,
            "rows": int(len(X_final)),
            "missing_handled": missing_before,
            "dropped_rows": dropped,
            "class_distribution": {
                classes[i]: int((y == i).sum()) for i in range(len(classes))
            }
        }
