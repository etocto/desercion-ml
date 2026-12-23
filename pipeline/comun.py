# -*- coding: utf-8 -*-
"""
comun.py — funciones compartidas por los scripts r00-r11.

Nada de este modulo toca el hold-out por si mismo: cada script decide
cuando y para que lo usa (ver README_CODIGO.md).
"""
from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import config_revision as C

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- utilidades
def banner(texto: str) -> None:
    print("\n" + "=" * 78 + "\n" + texto + "\n" + "=" * 78, flush=True)


class Cronometro:
    def __init__(self, etiqueta: str):
        self.etiqueta = etiqueta

    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *a):
        print(f"  [{self.etiqueta}] {time.time() - self.t0:,.1f} s", flush=True)


def norm_txt(s) -> str:
    """Mayusculas sin tildes ni espacios extremos."""
    s = "" if s is None or (isinstance(s, float) and np.isnan(s)) else str(s)
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).upper().strip()


def canon_nivel(texto) -> str:
    """Nivel academico canonico (matriculado y egresado pueden rotularlo distinto)."""
    t = norm_txt(texto)
    if "CARRERA" in t or "PREGRADO" in t or "BACHILLER" in t:
        return "PREGRADO"
    if "MAESTR" in t:
        return "MAESTRIA"
    if "DOCTOR" in t:
        return "DOCTORADO"
    if "SEGUNDA" in t or "ESPECIALIDAD" in t:
        return "SEGUNDA_ESPECIALIDAD"
    return t or "SIN_DATO"


def norm_id(serie: pd.Series) -> pd.Series:
    """GUID sin llaves, en mayusculas (matriculado y egresado usan formatos
    que pueden diferir solo en llaves/mayusculas)."""
    return (serie.astype(str).str.strip().str.upper()
            .str.replace("{", "", regex=False).str.replace("}", "", regex=False))


def a_json(obj):
    """Convierte tipos numpy/pandas a tipos JSON."""
    if isinstance(obj, dict):
        return {str(k): a_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [a_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float) and np.isnan(obj):
        return None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.DataFrame):
        return a_json(obj.to_dict("records"))
    return obj


def _con_nivel(nombre: str, nivel: str | None = None) -> str:
    """Todas las salidas (salvo r00) llevan el nivel: r03_modelo_final_pregrado."""
    nivel = nivel or C.NIVEL
    return nombre if nombre.startswith("r00") or nombre.endswith(nivel) else f"{nombre}_{nivel}"


def guardar_json(nombre: str, datos: dict) -> Path:
    C.asegurar_carpetas()
    ruta = C.SALIDAS / f"{_con_nivel(nombre)}.json"
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(a_json(datos), f, indent=2, ensure_ascii=False)
    print(f"  -> {ruta}")
    return ruta


def leer_json(nombre: str, nivel: str | None = None, obligatorio: bool = True):
    ruta = C.SALIDAS / f"{_con_nivel(nombre, nivel)}.json"
    if not ruta.exists():
        if not obligatorio:
            return None
        sys.exit(f"[ERROR] Falta {ruta}. Corre antes el script que lo genera.")
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------- semestres / periodo
def indice_periodo(texto) -> float:
    """'2020-I'/'2020_I'/'2020-1' -> 1 ... '2025-II'/'2025-2' -> 12.
    '2025-3' (periodo de verano) se asigna al semestre II de ese anio.
    Devuelve NaN si no se reconoce."""
    t = norm_txt(texto)
    m = re.search(r"(20\d{2})\s*[-_ ]?\s*(III|II|I|3|2|1)\b", t)
    if not m:
        return np.nan
    anio = int(m.group(1))
    sem = {"I": 1, "1": 1, "II": 2, "2": 2, "III": 2, "3": 2}[m.group(2)]
    return float((anio - 2020) * 2 + sem)


# ------------------------------------------------------ datos persona-periodo
def cargar_pp(nivel: str | None = None, columnas=None) -> pd.DataFrame:
    ruta = C.pp_path(nivel)
    if not ruta.exists():
        sys.exit(f"[ERROR] Falta {ruta}. Corre r01_construir_person_period.py")
    pp = pd.read_parquet(ruta, columns=columnas)
    if C.SUBMUESTRA_ESTUDIANTES:
        ids = pp["GUID_PERSONA"].drop_duplicates()
        if len(ids) > C.SUBMUESTRA_ESTUDIANTES:
            ids = ids.sample(C.SUBMUESTRA_ESTUDIANTES, random_state=C.SEMILLA)
            pp = pp[pp["GUID_PERSONA"].isin(set(ids))].copy()
            print(f"  [modo rapido] submuestra de {C.SUBMUESTRA_ESTUDIANTES:,} estudiantes")
    return pp


def particion(pp: pd.DataFrame, H: int = 2):
    """Filas con etiqueta completa para H; desarrollo = cohortes != 2020;
    hold-out = cohorte 2020; pliegues GroupKFold por estudiante."""
    from sklearn.model_selection import GroupKFold
    ycol, ccol = f"y_h{H}", f"complete_h{H}"
    d = pp[pp[ccol]].copy()
    d[ycol] = d[ycol].astype(int)
    es_ho = d["cohort_year"] == C.COHORTE_HOLDOUT
    dev = d[~es_ho].reset_index(drop=True)
    hold = d[es_ho].reset_index(drop=True)

    def pliegues():
        gkf = GroupKFold(n_splits=C.N_PLIEGUES)
        for tr, va in gkf.split(dev, groups=dev["GUID_PERSONA"].values):
            yield tr, va

    return dev, hold, pliegues


# ---------------------------------------------------------- preprocesamiento
def preprocesador(features=None):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    feats = features or C.FEATURES
    cont = [c for c in C.CONTINUAS if c in feats]
    nom = [c for c in C.NOMINALES if c in feats]
    binr = [c for c in C.BINARIAS if c in feats]
    num = Pipeline([("imp", SimpleImputer(strategy="median")),
                    ("esc", StandardScaler())])
    return ColumnTransformer([
        ("num", num, cont),
        ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nom),
        ("bin", "passthrough", binr),
    ], remainder="drop", verbose_feature_names_out=False)


def modelo(nombre: str, class_weight, spw: float):
    """Fabrica de clasificadores con los hiperparametros de la Tabla S5."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    if nombre == "RandomForest":
        return RandomForestClassifier(class_weight=class_weight, **C.HP_RF)
    if nombre == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(scale_pos_weight=(spw if class_weight else 1.0), **C.HP_XGB)
    if nombre == "LogisticRegression":
        return LogisticRegression(class_weight=class_weight, **C.HP_LR)
    if nombre == "MLP":
        return MLPClassifier(**C.HP_MLP)          # sin ponderacion nativa
    raise ValueError(nombre)


def pipeline(nombre: str, class_weight, spw: float, features=None):
    from sklearn.pipeline import Pipeline
    return Pipeline([("prep", preprocesador(features)),
                     ("clf", modelo(nombre, class_weight, spw))])


def ajustar(pipe, X, y, nombre: str):
    """Ajuste con submuestra solo para el MLP (tiempo de computo)."""
    if nombre == "MLP" and len(X) > C.MLP_MAX_FILAS:
        rng = np.random.default_rng(C.SEMILLA)
        idx = rng.choice(len(X), C.MLP_MAX_FILAS, replace=False)
        return pipe.fit(X.iloc[idx], np.asarray(y)[idx])
    return pipe.fit(X, y)


def predicciones_oof(fabrica, dev: pd.DataFrame, ycol: str, pliegues, nombre="",
                     features=None):
    """Probabilidades fuera de pliegue (OOF) en desarrollo."""
    feats = features or C.FEATURES
    X, y = dev[feats], dev[ycol].values
    oof = np.full(len(dev), np.nan)
    for k, (tr, va) in enumerate(pliegues(), 1):
        with Cronometro(f"{nombre} pliegue {k}"):
            pipe = ajustar(fabrica(), X.iloc[tr], y[tr], nombre)
            oof[va] = pipe.predict_proba(X.iloc[va])[:, 1]
    return oof


# --------------------------------------------------------------- calibracion
def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def ajustar_platt(p_oof, y):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression().fit(_logit(p_oof), np.asarray(y))


def aplicar_platt(platt, p):
    return platt.predict_proba(_logit(p))[:, 1]


def ajustar_isotonica(p_oof, y):
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(out_of_bounds="clip").fit(np.asarray(p_oof), np.asarray(y))


# ------------------------------------------------------------------ metricas
def ece_uniforme(y, p, n_bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.clip(np.digitize(p, np.linspace(0, 1, n_bins + 1)) - 1, 0, n_bins - 1)
    tot = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def ece_cuantiles(y, p, n_bins: int = 10) -> float:
    """ECE con bins de igual frecuencia (no lo domina la masa de p bajas)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    orden = np.argsort(p, kind="stable")
    tot = 0.0
    for b in np.array_split(orden, n_bins):
        if len(b):
            tot += len(b) / len(p) * abs(y[b].mean() - p[b].mean())
    return float(tot)


def tabla_confiabilidad(y, p, n_bins: int = 10, cuantiles: bool = True) -> pd.DataFrame:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if cuantiles:
        grupos = np.array_split(np.argsort(p, kind="stable"), n_bins)
    else:
        idx = np.clip(np.digitize(p, np.linspace(0, 1, n_bins + 1)) - 1, 0, n_bins - 1)
        grupos = [np.where(idx == b)[0] for b in range(n_bins)]
    filas = [dict(bin=b + 1, n=len(g), p_media=float(p[g].mean()),
                  y_obs=float(y[g].mean())) for b, g in enumerate(grupos) if len(g)]
    return pd.DataFrame(filas)


def pendiente_intercepto(y, p):
    import statsmodels.api as sm
    r = sm.Logit(np.asarray(y, float), sm.add_constant(_logit(p).ravel())).fit(disp=0)
    return float(r.params[0]), float(r.params[1])


def umbral_max_f1(y, p) -> float:
    from sklearn.metrics import f1_score
    y = np.asarray(y)
    mejor_t, mejor = 0.5, -1.0
    for t in np.unique(np.quantile(p, np.linspace(0.01, 0.99, 99))):
        f = f1_score(y, (p >= t).astype(int), zero_division=0)
        if f > mejor:
            mejor, mejor_t = f, t
    return float(mejor_t)


def evaluar(y, p, umbral: float) -> dict:
    from sklearn.metrics import (average_precision_score, brier_score_loss,
                                 confusion_matrix, f1_score, matthews_corrcoef,
                                 roc_auc_score)
    y = np.asarray(y).astype(int)
    yh = (np.asarray(p) >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(AUC=float(roc_auc_score(y, p)), PR_AUC=float(average_precision_score(y, p)),
                F1=float(f1_score(y, yh, zero_division=0)),
                MCC=float(matthews_corrcoef(y, yh)),
                Sens=tp / max(tp + fn, 1), Spec=tn / max(tn + fp, 1),
                FNR=fn / max(tp + fn, 1), FPR=fp / max(fp + tn, 1),
                Brier=float(brier_score_loss(y, p)),
                ECE=ece_uniforme(y, p), ECE_q=ece_cuantiles(y, p),
                TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn),
                prevalencia=float(y.mean()), N=int(len(y)))


def topk(y, p, k: float) -> dict:
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    n_flag = max(1, int(round(k * len(y))))
    marcado = np.zeros(len(y), bool)
    marcado[np.argsort(-p, kind="stable")[:n_flag]] = True
    tp = int((marcado & (y == 1)).sum())
    fp = int((marcado & (y == 0)).sum())
    fn = int(((~marcado) & (y == 1)).sum())
    return dict(k=k, marcados=n_flag, TP=tp, FP=fp, FN=fn,
                precision=tp / n_flag, recall=tp / max(int(y.sum()), 1),
                p_media_banda=float(p[marcado].mean()),
                y_obs_banda=float(y[marcado].mean()))


# ------------------------------------------------- bootstrap por conglomerado
def remuestreador(grupos):
    """Remuestreo vectorizado de ESTUDIANTES (conglomerados) con reemplazo."""
    grupos = np.asarray(grupos)
    orden = np.argsort(grupos, kind="stable")
    _, inicio, cuenta = np.unique(grupos[orden], return_index=True, return_counts=True)
    inicio, cuenta = inicio.astype(np.int64), cuenta.astype(np.int64)
    G = len(inicio)

    def remuestrear(rng):
        pick = rng.integers(0, G, size=G)
        lens, st = cuenta[pick], inicio[pick]
        acum = np.zeros(G + 1, np.int64)
        np.cumsum(lens, out=acum[1:])
        rep = np.repeat(st - acum[:-1], lens)
        return orden[rep + np.arange(int(lens.sum()), dtype=np.int64)]

    return remuestrear, G


def bootstrap_ic(funciones: dict, y, p, grupos, n_boot: int, semilla: int = C.SEMILLA):
    """IC 95 % (percentiles) por bootstrap de estudiantes para varias metricas.
    funciones: {'AUC': f(y, p), ...}. Devuelve {'AUC': [lo, hi], ...}."""
    y, p = np.asarray(y), np.asarray(p)
    res, G = remuestreador(grupos)
    rng = np.random.default_rng(semilla)
    acum = {k: [] for k in funciones}
    for _ in range(n_boot):
        idx = res(rng)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        for k, f in funciones.items():
            acum[k].append(f(yy, p[idx]))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            if len(v) else [None, None] for k, v in acum.items()}


def bootstrap_pareado(y, p1, p2, grupos, n_boot: int, semilla: int = C.SEMILLA):
    from sklearn.metrics import roc_auc_score
    y, p1, p2 = np.asarray(y), np.asarray(p1), np.asarray(p2)
    res, G = remuestreador(grupos)
    rng = np.random.default_rng(semilla)
    d = []
    for _ in range(n_boot):
        idx = res(rng)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        d.append(roc_auc_score(yy, p1[idx]) - roc_auc_score(yy, p2[idx]))
    d = np.array(d)
    return dict(auc1=float(roc_auc_score(y, p1)), auc2=float(roc_auc_score(y, p2)),
                dif=float(roc_auc_score(y, p1) - roc_auc_score(y, p2)),
                dif_ic=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                p_boot=float(min(1.0, 2 * min((d > 0).mean(), (d < 0).mean()))),
                n_conglomerados=int(G), n_boot=int(len(d)))


def auc_seguro(y, p):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


# ------------------------------------------------------- registro (log) de corrida
class _Tee:
    """Duplica lo que se imprime en pantalla hacia el archivo de log."""

    def __init__(self, *flujos):
        self.flujos = flujos

    def write(self, s):
        for f in self.flujos:
            f.write(s)
        return len(s)

    def flush(self):
        for f in self.flujos:
            f.flush()

    def isatty(self):
        return False


def _md5(ruta: Path, bloque: int = 1 << 22) -> str:
    import hashlib
    h = hashlib.md5()
    with open(ruta, "rb") as f:
        for trozo in iter(lambda: f.read(bloque), b""):
            h.update(trozo)
    return h.hexdigest()


class registro:
    """Log de una corrida: salidas/logs/<script>_<nivel>_<fecha>.log

    Guarda lo que el script imprime (stdout y stderr), el entorno (Python y
    versiones de paquetes), la configuracion relevante, el tamano, la fecha y
    el md5 de cada archivo de entrada, el tiempo total y, si falla, la traza
    del error. Uso:

        with registro("v02_sensibilidades", entradas=[ruta1, ruta2]):
            main()
    """

    def __init__(self, nombre: str, entradas=()):
        self.nombre, self.entradas = nombre, [Path(e) for e in entradas]

    def __enter__(self):
        import platform
        from datetime import datetime
        carpeta = C.SALIDAS / "logs"
        carpeta.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        sello = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.ruta = carpeta / f"{self.nombre}_{C.NIVEL}_{sello}.log"
        self.f = open(self.ruta, "w", encoding="utf-8")
        self._out, self._err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(self._out, self.f), _Tee(self._err, self.f)
        print(f"# LOG {self.nombre} | nivel={C.NIVEL} | inicio {datetime.now():%Y-%m-%d %H:%M:%S}")
        print(f"# Python {platform.python_version()} ({platform.system()} {platform.machine()})")
        vers = []
        for paq in ("numpy", "pandas", "sklearn", "scipy", "statsmodels", "matplotlib", "xgboost", "pyarrow"):
            try:
                vers.append(f"{paq} {__import__(paq).__version__}")
            except Exception:
                vers.append(f"{paq} (no instalado)")
        print("# " + " | ".join(vers))
        print(f"# config: SEMILLA={C.SEMILLA} N_BOOT={C.N_BOOT} N_BOOT_SUBGRUPO={C.N_BOOT_SUBGRUPO} "
              f"RAPIDO={C.RAPIDO} INTERIM={C.INTERIM} SALIDAS={C.SALIDAS}")
        for e in self.entradas:
            if e.exists():
                st = e.stat()
                print(f"# entrada {e.name}: {st.st_size:,} bytes | "
                      f"{datetime.fromtimestamp(st.st_mtime):%Y-%m-%d %H:%M} | md5 {_md5(e)}")
            else:
                print(f"# entrada {e.name}: NO EXISTE ({e})")
        print("#" + "-" * 77, flush=True)
        return self

    def __exit__(self, tipo, valor, tb):
        import traceback
        from datetime import datetime
        estado = "OK"
        if tipo is not None and not (tipo is SystemExit and valor.code in (0, None)):
            estado = f"ERROR: {tipo.__name__}: {valor}"
            print("\n# TRAZA DEL ERROR")
            traceback.print_exception(tipo, valor, tb)
        print("#" + "-" * 77)
        print(f"# fin {datetime.now():%Y-%m-%d %H:%M:%S} | duracion {(time.time() - self.t0) / 60:.1f} min | {estado}",
              flush=True)
        sys.stdout, sys.stderr = self._out, self._err
        self.f.close()
        print(f"  log -> {self.ruta}")
        return False
