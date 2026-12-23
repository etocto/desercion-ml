# -*- coding: utf-8 -*-
"""
config_revision.py
============================================================================
Configuracion central del pipeline.

Todas las rutas se resuelven a partir de la ubicacion de esta carpeta:

    desercion-ml/                      <- RAIZ_REPO
        data/raw/                      <- matriculado_*.csv y egresado_*.csv (SUNEDU)
        data/interim/                  <- intermedios (parquet/joblib; no se versionan)
        src/student_semester_redesign.py
        pipeline/                      <- ESTA carpeta
            salidas/                   <- json y figuras de cada script
        manuscript_outputs/            <- macros, cuerpos de tabla y figuras del manuscrito

Variables de entorno opcionales (para pruebas):
    REV_RAIZ_REPO   : fuerza la raiz del repo
    REV_CRUDOS      : fuerza la carpeta de CSV crudos
    REV_SALIDAS     : fuerza la carpeta de salidas (json/figuras)
    REV_OVERLEAF    : fuerza la carpeta que recibe macros/tablas/figuras
    REV_NIVEL       : "pregrado" (principal) o "todos" (sensibilidad)
    REV_RAPIDO=1    : modo rapido (submuestra de estudiantes, menos bootstrap)
============================================================================
"""
from __future__ import annotations

import os
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ_REPO = Path(os.environ.get("REV_RAIZ_REPO", AQUI.parent)).resolve()

# ---------------------------------------------------------------- rutas ----
CARPETAS_CRUDOS = [Path(os.environ["REV_CRUDOS"])] if os.environ.get("REV_CRUDOS") else [
    RAIZ_REPO / "data" / "raw",
]
INTERIM = RAIZ_REPO / "data" / "interim"
SALIDAS = Path(os.environ.get("REV_SALIDAS", AQUI / "salidas"))
FIGURAS = SALIDAS / f"figuras_{os.environ.get('REV_NIVEL', 'pregrado')}"
OVERLEAF = Path(os.environ.get("REV_OVERLEAF", RAIZ_REPO / "manuscript_outputs"))
SRC_REPO = RAIZ_REPO / "src"        # para importar student_semester_redesign

# intermedios nuevos (no pisan los de la version anterior)
MATRICULAS_PARQUET = INTERIM / "rev_matriculas.parquet"      # largo: id x semestre
COVARIABLES_PARQUET = INTERIM / "rev_covariables.parquet"    # 1 fila por estudiante
EGRESOS_PARQUET = INTERIM / "rev_egresos.parquet"            # 1 fila por egreso
TRAYECTORIAS_PARQUET = INTERIM / "rev_trayectorias.parquet"  # 1 fila por estudiante, con desenlace
PP_PARQUET = INTERIM / "rev_person_period_{nivel}.parquet"   # persona-periodo

# ------------------------------------------------------------- poblacion ----
# "pregrado" = NIVEL_ACADEMICO de la primera matricula es Carrera Profesional.
# "todos"    = replica la poblacion de la version anterior (analisis de sensibilidad).
NIVEL = os.environ.get("REV_NIVEL", "pregrado")
COHORTE_MIN, COHORTE_MAX = 2020, 2024      # ingresantes reales 2020-2024
COHORTE_HOLDOUT = 2020
T_ESTRELLA = 12                            # 2020-I=1 ... 2025-II=12
T_MAX = 8                                  # tope de landmarks
VENTANA_NO_RETORNO = 2                     # dos semestres sin matricula

# --------------------------------------------------------- modelado ---------
SEMILLA = 42
N_PLIEGUES = 3                             # GroupKFold por estudiante (verificado)
N_BOOT = 1000                              # bootstrap por conglomerado (global)
N_BOOT_SUBGRUPO = 500                      # bootstrap por subgrupo (equidad)
TOPK = (0.05, 0.10, 0.20)
TOPK_EQUIDAD = 0.10
UMBRAL_AUC_OPERATIVO = 0.78                # criterio fijado por los autores (no citado)
UMBRAL_BRECHA_AUC = 0.05                   # un solo criterio en todo el paper
MLP_MAX_FILAS = 1_500_000                  # MLP se entrena en submuestra (tiempo)

# Variables del modelo (pregrado). En "todos" se agrega ACADEMIC_LEVEL nominal.
CONTINUAS = ["ENTRY_AGE", "n_semesters_t"]
NOMINALES = ["FIELD_OF_STUDY", "DEPARTMENT"]
BINARIAS = ["COVID_COHORT", "IS_PRIVATE", "LICENSED", "gap_t"]
if NIVEL == "todos":
    NOMINALES = NOMINALES + ["ACADEMIC_LEVEL"]
FEATURES = CONTINUAS + NOMINALES + BINARIAS

# Atributos auditables (no son predictores)
ATRIBUTOS_EQUIDAD = {
    "AUD_SEXO": "Sex",
    "AUD_DISCAPACIDAD": "Disability",
    "AUD_EXTRANJERO": "Nationality",
    "AUD_EDAD_GRUPO": "Age group",
    "IS_PRIVATE": "Sector",
}

# Hiperparametros fijados a priori (SM Tabla S5)
HP_RF = dict(n_estimators=200, max_depth=16, min_samples_leaf=50,
             max_features="sqrt", n_jobs=-1, random_state=SEMILLA)
HP_XGB = dict(n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.8,
              colsample_bytree=0.8, tree_method="hist", eval_metric="logloss",
              n_jobs=-1, random_state=SEMILLA)
HP_LR = dict(C=1.0, max_iter=500)
HP_MLP = dict(hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-4,
              max_iter=40, early_stopping=True, random_state=SEMILLA)

# ------------------------------------------------------------ modo rapido --
RAPIDO = os.environ.get("REV_RAPIDO", "0") == "1"
SUBMUESTRA_ESTUDIANTES = 60_000 if RAPIDO else None
if RAPIDO:
    N_BOOT, N_BOOT_SUBGRUPO = 100, 50
    HP_RF = {**HP_RF, "n_estimators": 60}
    HP_XGB = {**HP_XGB, "n_estimators": 80}


def pp_path(nivel: str | None = None) -> Path:
    return Path(str(PP_PARQUET).format(nivel=nivel or NIVEL))


def tray_path(nivel: str | None = None) -> Path:
    return Path(str(TRAYECTORIAS_PARQUET).replace(".parquet", f"_{nivel or NIVEL}.parquet"))


def asegurar_carpetas() -> None:
    for p in (INTERIM, SALIDAS, FIGURAS, OVERLEAF / "tablas", OVERLEAF / "figures"):
        p.mkdir(parents=True, exist_ok=True)
