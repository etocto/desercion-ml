# -*- coding: utf-8 -*-
"""
r22_auc_intrainstitucional_landmark.py     (revision independiente v4, obs. 1)
============================================================================
No reentrena nada. Calcula, en el hold-out 2020 y por landmark, el AUC del
modelo principal DENTRO de cada institucion y lo combina con el mismo
metaanalisis de efectos aleatorios de r17 (DerSimonian-Laird sobre logit(AUC),
error estandar de Hanley-McNeil, intervalo de prediccion de Higgins 2009).

Para que sirve: el AUC del landmark 1 (0.714) mezcla dos cosas, ordenar a los
estudiantes dentro de una universidad y separar universidades con tasas de
desercion distintas. Un modelo de una sola universidad (Letelier-Sanz et al.,
2026: 0.61-0.69 entre cohortes) solo puede hacer lo primero. La cifra
comparable es el AUC intrainstitucional del landmark 1.

Por cada landmark (y, en el landmark 1, tambien por sector) reporta:
  - registros, eventos y AUC conjunto (todas las instituciones);
  - AUC conjunto restringido a las instituciones que entran al metaanalisis;
  - k instituciones con >= MIN_EVENTOS eventos y no eventos;
  - AUC intrainstitucional combinado, IC 95 %, intervalo de prediccion 95 %,
    I2 y cuartiles del AUC por institucion.
Sensibilidad: el landmark 1 se repite con MIN_EVENTOS = 10.

Entradas : 03_datos/intermedios/rev_pred_holdout_<nivel>.parquet (r03)
Salida   : 04_resultados/r22_auc_intrainstitucional_landmark_<nivel>.json
Log      : 04_resultados/logs/r22_auc_intrainstitucional_landmark_<nivel>_<fecha>.log
Tiempo   : < 1 min.
USO      : python r22_auc_intrainstitucional_landmark.py
============================================================================
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config_revision as C
from comun import banner, guardar_json, registro
from r17_heterogeneidad_institucional import dersimonian_laird, hanley_mcneil

COL_P = "p_cal_RandomForest"
MIN_EVENTOS = 20            # igual que r17
MIN_EVENTOS_SENS = 10


def ruta_hold():
    return C.INTERIM / f"rev_pred_holdout_{C.NIVEL}.parquet"


def intra(d: pd.DataFrame, min_ev: int) -> dict:
    """AUC por institucion y metaanalisis de logit(AUC)."""
    filas, incluidas = [], []
    for i, s in d.groupby("inst"):
        n1 = int(s["y"].sum()); n0 = int(len(s) - n1)
        if n1 >= min_ev and n0 >= min_ev:
            a = float(roc_auc_score(s["y"], s["p"]))
            a = min(max(a, 1e-4), 1 - 1e-4)
            se = hanley_mcneil(a, n1, n0)
            filas.append((a, np.log(a / (1 - a)), (se / (a * (1 - a))) ** 2))
            incluidas.append(i)
    base = dict(registros=int(len(d)), eventos=int(d["y"].sum()),
                AUC_conjunto=float(roc_auc_score(d["y"], d["p"])) if d["y"].nunique() == 2 else None,
                min_eventos=min_ev, k=len(filas))
    if len(filas) < 3:
        return base
    sub = d[d["inst"].isin(incluidas)]
    a, la, v = map(np.array, zip(*filas))
    r = dersimonian_laird(la, v)
    expit = lambda z: float(1 / (1 + np.exp(-z)))  # noqa: E731
    base.update(
        AUC_conjunto_incluidas=float(roc_auc_score(sub["y"], sub["p"])),
        registros_incluidos=int(len(sub)), eventos_incluidos=int(sub["y"].sum()),
        AUC_combinado=expit(r["media"]), AUC_ic95=[expit(x) for x in r["ic95"]],
        AUC_intervalo_prediccion95=[expit(x) for x in r["intervalo_prediccion95"]],
        I2=r["I2"], tau2=r["tau2"],
        AUC_institucional_cuartiles=[float(x) for x in np.percentile(a, [25, 50, 75])])
    return base


def linea(nom: str, r: dict) -> str:
    if "AUC_combinado" not in r:
        return f"  {nom:14s} reg={r['registros']:>9,} k={r['k']:>3} (insuficiente)"
    return (f"  {nom:14s} reg={r['registros']:>9,} ev={r['eventos']:>7,} AUC conjunto={r['AUC_conjunto']:.3f} "
            f"| k={r['k']:>3} intra={r['AUC_combinado']:.3f} "
            f"[{r['AUC_ic95'][0]:.3f}, {r['AUC_ic95'][1]:.3f}] PI95=[{r['AUC_intervalo_prediccion95'][0]:.3f}, "
            f"{r['AUC_intervalo_prediccion95'][1]:.3f}] I2={r['I2']:.2f}")


def main():
    C.asegurar_carpetas()
    banner(f"r22 · AUC DENTRO DE LAS INSTITUCIONES POR LANDMARK ({C.NIVEL})")
    h = pd.read_parquet(ruta_hold(), columns=["AUD_INSTITUCION", "IS_PRIVATE", "landmark_t", "y_h2", COL_P])
    d = pd.DataFrame({"inst": h["AUD_INSTITUCION"].astype(str), "sector": h["IS_PRIVATE"].astype(int),
                      "lm": h["landmark_t"].astype(int), "y": h["y_h2"].astype(int),
                      "p": h[COL_P].astype(float)})
    out = dict(min_eventos=MIN_EVENTOS, todos_los_landmarks=intra(d, MIN_EVENTOS), por_landmark=[])
    print(linea("Todos", out["todos_los_landmarks"]))
    for lm, s in d.groupby("lm"):
        r = intra(s, MIN_EVENTOS); r["landmark_t"] = int(lm)
        out["por_landmark"].append(r)
        print(linea(f"Landmark {lm}", r))
    uno = d[d["lm"] == 1]
    out["landmark1_por_sector"] = {nom: intra(uno[uno["sector"] == v], MIN_EVENTOS)
                                   for nom, v in (("Public", 0), ("Private", 1))}
    for nom, r in out["landmark1_por_sector"].items():
        print(linea(f"LM1 {nom}", r))
    out["landmark1_sensibilidad"] = intra(uno, MIN_EVENTOS_SENS)
    print(linea(f"LM1 min_ev={MIN_EVENTOS_SENS}", out["landmark1_sensibilidad"]))
    out["nota"] = ("AUC intrainstitucional: metaanalisis DerSimonian-Laird de logit(AUC) por institucion con "
                   "error estandar de Hanley-McNeil; solo instituciones con al menos min_eventos eventos y no "
                   "eventos en el landmark. Comparable con modelos de una sola universidad.")
    guardar_json("r22_auc_intrainstitucional_landmark", out)


if __name__ == "__main__":
    with registro("r22_auc_intrainstitucional_landmark", entradas=[ruta_hold()]):
        main()
