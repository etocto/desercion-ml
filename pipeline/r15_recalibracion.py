# -*- coding: utf-8 -*-
"""
r15_recalibracion.py                       (revisores externos: D09 y D10)
============================================================================
No reentrena nada. Usa las probabilidades SIN calibrar de la validacion
rolling-origin de r04 (modelo entrenado con las cohortes < k y aplicado a la
cohorte k) para ilustrar el protocolo de recalibracion que se propone para el
despliegue. Dos esquemas:

  1. DENTRO DE LA COHORTE (k = 2021, 2022, 2023). Se ajusta con los registros
     de los landmarks 1-2 de la cohorte k y se evalua en los landmarks >= 3 de
     la misma cohorte:
       S0  sin calibrar
       S1  Platt congelado (coeficientes de r03, OOF de desarrollo)
       S2  recalibracion "in the large" (solo intercepto, pendiente 1)
       S3  recalibracion logistica (intercepto y pendiente)
       S4  S2 + intercepto por institucion con contraccion
           (delta_i = w_i log((O_i + 0.5)/(E_i + 0.5)), w_i = E_i/(E_i + TAU))
  2. HACIA ADELANTE (k = 2022, 2023, 2024). Recalibracion logistica ajustada
     con los landmarks 1-2 de la cohorte k-1 (predicciones del modelo de su
     origen) y aplicada a todos los registros de la cohorte k:
       S0, S1 y S5 = recalibracion arrastrada desde la cohorte anterior.

Metricas: O/E, ECE (bins iguales y por cuantiles), pendiente e intercepto de
calibracion, Brier, AUC; por sector O/E y ECE por cuantiles; por institucion
(E >= E_MIN) la mediana de |log O/E| y el % fuera de los limites del embudo
de 95 % y 99.8 % (aproximacion de Poisson).

Aviso para el texto: es una ILUSTRACION retrospectiva. En operacion, las
etiquetas de los landmarks 1-2 de una cohorte (H = 2 mas dos semestres sin
retorno) solo estan completas unos dos anios despues; el esquema 2 es el
mas cercano a lo que podria hacerse en la practica.

Entradas : data/interim/rev_pred_rolling_<nivel>.parquet (r04)
           salidas/r03_modelo_final_<nivel>.json (coeficientes de Platt)
Salida   : salidas/r15_recalibracion_<nivel>.json
Log      : salidas/logs/r15_recalibracion_<nivel>_<fecha>.log
Tiempo   : corto.
USO      : python r15_recalibracion.py
============================================================================
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

import config_revision as C
from comun import (auc_seguro, banner, ece_cuantiles, ece_uniforme, guardar_json, leer_json,
                   pendiente_intercepto, registro)

TAU = 50.0                    # eventos esperados que pesan igual que la media global
E_MIN = 10                    # eventos esperados minimos para el embudo por institucion
LANDMARKS_AJUSTE = (1, 2)
EPS = 1e-6


def ruta_rolling():
    return C.INTERIM / f"rev_pred_rolling_{C.NIVEL}.parquet"


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expit(z):
    return 1 / (1 + np.exp(-z))


def ajustar_intercepto(y, z):
    def perdida(d):
        q = np.clip(expit(z + d), EPS, 1 - EPS)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
    return float(minimize_scalar(perdida, bounds=(-5, 5), method="bounded").x)


def ajustar_logistica(y, z):
    m = LogisticRegression(C=1e6, max_iter=1000).fit(z.reshape(-1, 1), y)
    return float(m.intercept_[0]), float(m.coef_[0][0])


def offsets_institucion(y, p, inst):
    d = pd.DataFrame({"i": inst, "y": y, "p": p}).groupby("i").agg(O=("y", "sum"), E=("p", "sum"))
    w = d["E"] / (d["E"] + TAU)
    return (w * np.log((d["O"] + 0.5) / (d["E"] + 0.5))).to_dict()


def evaluar(y, p, sector, inst):
    a, b = pendiente_intercepto(y, p)
    out = dict(N=int(len(y)), prevalencia=float(y.mean()), p_media=float(p.mean()), OE=float(y.mean() / p.mean()),
               ECE=ece_uniforme(y, p), ECE_q=ece_cuantiles(y, p), cal_intercepto=a, cal_pendiente=b,
               Brier=float(brier_score_loss(y, p)), AUC=auc_seguro(y, p))
    for s, nom in ((0, "Public"), (1, "Private")):
        m = sector == s
        if m.sum() > 0 and 0 < y[m].mean() < 1:
            out[f"OE_{nom}"] = float(y[m].mean() / p[m].mean())
            out[f"ECE_q_{nom}"] = ece_cuantiles(y[m], p[m])
    d = pd.DataFrame({"i": inst, "y": y, "p": p}).groupby("i").agg(O=("y", "sum"), E=("p", "sum"))
    d = d[d["E"] >= E_MIN]
    if len(d):
        oe = d["O"] / d["E"]
        out.update(inst_n=int(len(d)),
                   inst_mediana_abs_log_OE=float(np.median(np.abs(np.log(np.maximum(oe, EPS))))),
                   inst_pct_fuera_95=float((np.abs(oe - 1) > 1.959964 / np.sqrt(d["E"])).mean()),
                   inst_pct_fuera_998=float((np.abs(oe - 1) > 3.090232 / np.sqrt(d["E"])).mean()))
    return out


def main():
    C.asegurar_carpetas()
    banner(f"r15 · ILUSTRACION DEL PROTOCOLO DE RECALIBRACION ({C.NIVEL})")
    r3 = leer_json("r03_modelo_final")
    pa, pb = r3["platt_coef"]                         # pendiente e intercepto de Platt (OOF de desarrollo)
    ro = pd.read_parquet(ruta_rolling())
    ro["y"] = ro["y"].astype(int)
    ro["z"] = logit(ro["p"].values)
    ro["sector"] = ro["IS_PRIVATE"].astype(float).astype(int)
    ro["inst"] = ro["AUD_INSTITUCION"].astype(str)
    print(f"  rolling: {len(ro):,} registros | cohortes de prueba {sorted(int(x) for x in ro['test'].unique())}")
    print(f"  Platt congelado (r03): pendiente {pa:.4f}, intercepto {pb:.4f}")

    dentro, adelante = [], []
    for k in sorted(ro["test"].unique()):
        d = ro[ro["test"] == k]
        aj = d[d["landmark_t"].isin(LANDMARKS_AJUSTE)]
        ev = d[~d["landmark_t"].isin(LANDMARKS_AJUSTE)]
        if len(ev) and ev["y"].nunique() == 2 and aj["y"].nunique() == 2:
            delta = ajustar_intercepto(aj["y"].values, aj["z"].values)
            a3, b3 = ajustar_logistica(aj["y"].values, aj["z"].values)
            p2_aj = expit(aj["z"].values + delta)
            off = offsets_institucion(aj["y"].values, p2_aj, aj["inst"].values)
            z = ev["z"].values
            estr = {"S0 raw": expit(z), "S1 frozen Platt": expit(pb + pa * z), "S2 recalibration-in-the-large":
                    expit(z + delta), "S3 logistic recalibration": expit(a3 + b3 * z),
                    "S4 S2 + institution intercepts": expit(z + delta + ev["inst"].map(off).fillna(0).values)}
            fila = dict(test=int(k), n_ajuste=int(len(aj)), n_eval=int(len(ev)), delta=delta, a=a3, b=b3,
                        landmarks_eval=sorted(int(t) for t in ev["landmark_t"].unique()),
                        estrategias={n: evaluar(ev["y"].values, p, ev["sector"].values, ev["inst"].values)
                                     for n, p in estr.items()})
            dentro.append(fila)
            for n, m in fila["estrategias"].items():
                print(f"  [dentro {k}] {n:32s} O/E={m['OE']:.3f} ECE_q={m['ECE_q']:.4f} "
                      f"pend={m['cal_pendiente']:.3f} inst|logOE|={m.get('inst_mediana_abs_log_OE', float('nan')):.3f}")
        previa = ro[(ro["test"] == k - 1) & ro["landmark_t"].isin(LANDMARKS_AJUSTE)]
        if len(previa) and previa["y"].nunique() == 2:
            a5, b5 = ajustar_logistica(previa["y"].values, previa["z"].values)
            z = d["z"].values
            estr = {"S0 raw": expit(z), "S1 frozen Platt": expit(pb + pa * z),
                    "S5 carried forward from cohort k-1": expit(a5 + b5 * z)}
            fila = dict(test=int(k), ajustada_con=int(k - 1), n_ajuste=int(len(previa)), n_eval=int(len(d)),
                        a=a5, b=b5,
                        estrategias={n: evaluar(d["y"].values, p, d["sector"].values, d["inst"].values)
                                     for n, p in estr.items()})
            adelante.append(fila)
            for n, m in fila["estrategias"].items():
                print(f"  [adelante {k}] {n:32s} O/E={m['OE']:.3f} ECE_q={m['ECE_q']:.4f} "
                      f"pend={m['cal_pendiente']:.3f}")
    guardar_json("r15_recalibracion", dict(
        platt_congelado=dict(pendiente=pa, intercepto=pb), tau=TAU, e_min=E_MIN,
        landmarks_ajuste=list(LANDMARKS_AJUSTE), dentro_de_cohorte=dentro, hacia_adelante=adelante,
        nota=("Ilustracion retrospectiva sobre la validacion rolling-origin (r04). Las probabilidades de "
              "partida no estan calibradas: r04 no ajusta Platt por origen. S1 aplica los coeficientes de "
              "r03 a modelos de otro origen, como referencia de una calibracion que no se actualiza.")))


if __name__ == "__main__":
    with registro("r15_recalibracion",
                  entradas=[ruta_rolling(), C.SALIDAS / f"r03_modelo_final_{C.NIVEL}.json"]):
        main()
