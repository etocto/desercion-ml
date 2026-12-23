# -*- coding: utf-8 -*-
"""
r17_heterogeneidad_institucional.py        (plan v4: revisor externo, rigor)
============================================================================
No reentrena nada. Cuantifica cuanto varian la calibracion y la
discriminacion del modelo principal ENTRE instituciones en el hold-out 2020,
como alternativa viable a un GLMM con 1.5 millones de registros
(estudiantes anidados en instituciones; Bouwmeester et al., 2013).

1. Calibracion por institucion: O/E = eventos observados / esperados
   (suma de probabilidades calibradas). Metaanalisis de efectos aleatorios
   (DerSimonian-Laird) de log(O/E) con varianza 1/(O + 0.5):
   media combinada, tau^2, I^2 e intervalo de prediccion 95 % para una
   institucion nueva. Global y por sector.
   ICC aproximado en escala latente: tau^2 / (tau^2 + pi^2/3), que es la
   varianza de un intercepto aleatorio por institucion sobre logit(p)
   (aproximacion valida para eventos poco frecuentes).
2. Discriminacion por institucion: AUC con error estandar de
   Hanley-McNeil, metaanalisis de efectos aleatorios de logit(AUC).
Solo entran instituciones con E >= E_MIN eventos esperados (calibracion) y con
al menos MIN_EVENTOS eventos y no eventos (discriminacion).

Entradas : 03_datos/intermedios/rev_pred_holdout_<nivel>.parquet (r03)
Salida   : 04_resultados/r17_heterogeneidad_institucional_<nivel>.json
Log      : 04_resultados/logs/r17_heterogeneidad_institucional_<nivel>_<fecha>.log
Tiempo   : < 1 min.
USO      : python r17_heterogeneidad_institucional.py
============================================================================
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config_revision as C
from comun import banner, guardar_json, registro

COL_P = "p_cal_RandomForest"
E_MIN = 10                 # igual que r15
MIN_EVENTOS = 20           # eventos y no eventos minimos para el AUC por institucion
PI2_3 = np.pi ** 2 / 3


def ruta_hold():
    return C.INTERIM / f"rev_pred_holdout_{C.NIVEL}.parquet"


def dersimonian_laird(est, var):
    est, var = np.asarray(est, float), np.asarray(var, float)
    w = 1 / var
    fija = np.sum(w * est) / np.sum(w)
    Q = float(np.sum(w * (est - fija) ** 2))
    gl = len(est) - 1
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - gl) / c) if c > 0 else 0.0
    wr = 1 / (var + tau2)
    media = float(np.sum(wr * est) / np.sum(wr))
    se = float(np.sqrt(1 / np.sum(wr)))
    i2 = max(0.0, (Q - gl) / Q) if Q > 0 else 0.0
    from scipy.stats import t as tdist
    tq = float(tdist.ppf(0.975, max(gl - 1, 1)))
    pi = [media - tq * np.sqrt(tau2 + se ** 2), media + tq * np.sqrt(tau2 + se ** 2)]
    return dict(k=int(len(est)), media=media, ic95=[media - 1.959964 * se, media + 1.959964 * se],
                tau2=float(tau2), tau=float(np.sqrt(tau2)), I2=float(i2), Q=Q, gl=int(gl),
                intervalo_prediccion95=[float(v) for v in pi])


def hanley_mcneil(auc, n1, n0):
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    return float(np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n1 * n0)))


def calibracion(d):
    g = d.groupby("inst").agg(O=("y", "sum"), E=("p", "sum"), n=("y", "size"))
    g = g[g["E"] >= E_MIN]
    est = np.log((g["O"] + 0.5) / (g["E"] + 0.5))
    var = 1 / (g["O"] + 0.5)
    r = dersimonian_laird(est.values, var.values)
    r.update(OE_combinado=float(np.exp(r["media"])), OE_ic95=[float(np.exp(v)) for v in r["ic95"]],
             OE_intervalo_prediccion95=[float(np.exp(v)) for v in r["intervalo_prediccion95"]],
             ICC_latente_aprox=float(r["tau2"] / (r["tau2"] + PI2_3)),
             OE_institucional_cuartiles=[float(v) for v in np.percentile(g["O"] / g["E"], [25, 50, 75])],
             registros_cubiertos=int(g["n"].sum()))
    return r


def discriminacion(d):
    filas = []
    for i, s in d.groupby("inst"):
        n1 = int(s["y"].sum()); n0 = int(len(s) - n1)
        if n1 >= MIN_EVENTOS and n0 >= MIN_EVENTOS:
            a = float(roc_auc_score(s["y"], s["p"]))
            a = min(max(a, 1e-4), 1 - 1e-4)
            se = hanley_mcneil(a, n1, n0)
            filas.append((a, np.log(a / (1 - a)), (se / (a * (1 - a))) ** 2))
    if len(filas) < 3:
        return dict(k=len(filas))
    a, la, v = map(np.array, zip(*filas))
    r = dersimonian_laird(la, v)
    expit = lambda z: float(1 / (1 + np.exp(-z)))  # noqa: E731
    r.update(AUC_combinado=expit(r["media"]), AUC_ic95=[expit(x) for x in r["ic95"]],
             AUC_intervalo_prediccion95=[expit(x) for x in r["intervalo_prediccion95"]],
             AUC_institucional_cuartiles=[float(x) for x in np.percentile(a, [25, 50, 75])])
    return r


def main():
    C.asegurar_carpetas()
    banner(f"r17 · HETEROGENEIDAD ENTRE INSTITUCIONES ({C.NIVEL})")
    h = pd.read_parquet(ruta_hold(), columns=["AUD_INSTITUCION", "IS_PRIVATE", "y_h2", COL_P])
    d = pd.DataFrame({"inst": h["AUD_INSTITUCION"].astype(str), "sector": h["IS_PRIVATE"].astype(int),
                      "y": h["y_h2"].astype(int), "p": h[COL_P].astype(float)})
    out = dict(e_min=E_MIN, min_eventos_auc=MIN_EVENTOS, n_instituciones=int(d["inst"].nunique()))
    for nom, s in (("Global", d), ("Public", d[d["sector"] == 0]), ("Private", d[d["sector"] == 1])):
        cal, dis = calibracion(s), discriminacion(s)
        out[nom] = dict(calibracion=cal, discriminacion=dis)
        print(f"  {nom:8s} cal: k={cal['k']} O/E={cal['OE_combinado']:.3f} PI95={['%.2f' % v for v in cal['OE_intervalo_prediccion95']]} "
              f"tau2={cal['tau2']:.3f} I2={cal['I2']:.2f} ICC~{cal['ICC_latente_aprox']:.3f}")
        if "AUC_combinado" in dis:
            print(f"  {'':8s} AUC: k={dis['k']} {dis['AUC_combinado']:.3f} PI95={['%.3f' % v for v in dis['AUC_intervalo_prediccion95']]} "
                  f"I2={dis['I2']:.2f}")
    out["nota"] = ("Metaanalisis DerSimonian-Laird; intervalo de prediccion con t de k-2 gl (Higgins et al., 2009). "
                   "ICC latente aproximado con tau^2 de log(O/E) como varianza del intercepto institucional.")
    guardar_json("r17_heterogeneidad_institucional", out)


if __name__ == "__main__":
    with registro("r17_heterogeneidad_institucional", entradas=[ruta_hold()]):
        main()
