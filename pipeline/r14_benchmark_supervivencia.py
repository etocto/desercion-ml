# -*- coding: utf-8 -*-
"""
r14_benchmark_supervivencia.py                 (revisores externos: D03)
============================================================================
Compara el modelo principal (Random Forest persona-periodo, r03) con dos
modelos clasicos de analisis de supervivencia en tiempo discreto, ajustados
con los MISMOS registros de desarrollo y evaluados en el MISMO hold-out:

  A. Riesgo discreto de tiempo agrupado con enlace cloglog
         cloglog P(salir despues de t | en riesgo en t) = a_t + x'b
     (Prentice y Gloeckler 1978): es el analogo semestral del modelo de Cox;
     exp(b) son razones de riesgos (hazard ratios). Se ajusta con H = 1 y la
     prediccion a dos semestres se obtiene como
         P2 = 1 - (1 - h_t)(1 - h_{t+1}),
     suponiendo que el estudiante sigue matriculado en t+1 (n+1, gap igual).
  B. Riesgo discreto logistico con ventana H = 2 (Singer y Willett 2003):
     la misma ventana del modelo principal, con efectos fijos de landmark.

Covariables de A y B: efectos fijos de landmark, edad de ingreso (mediana
de desarrollo si falta), gap_t, IS_PRIVATE, LICENSED, COVID_COHORT, area y
departamento (categorias con < 200 registros agrupadas en OTRAS).
n_semesters_t no entra: con efectos de landmark es casi colineal con t.

Metricas en el hold-out (H = 2): AUC, PR-AUC, Brier, ECE (bins iguales y por
cuantiles), pendiente e intercepto de calibracion; diferencia de AUC frente
al RF con bootstrap pareado de estudiantes (N_BOOT replicas); tiempo de
ajuste y numero de parametros; razones de riesgos del modelo A.

Entradas : data/interim/rev_person_period_<nivel>.parquet (r01)
           data/interim/rev_pred_holdout_<nivel>.parquet (r03)
           salidas/r03_modelo_final_<nivel>.json
Salida   : salidas/r14_supervivencia_<nivel>.json
Log      : salidas/logs/r14_benchmark_supervivencia_<nivel>_<fecha>.log
Tiempo   : moderado. Ajuste parecido a r07 y bootstrap pareado (1000 replicas x
           2 comparaciones sobre ~1.6 M registros: del orden de 20-40 min).
           Por defecto ajusta en una muestra de REV_R14_MAX_EST = 300 000
           estudiantes de desarrollo (todos sus registros); 0 = todos.
USO      : python r14_benchmark_supervivencia.py
============================================================================
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

import config_revision as CFG          # no usar "C": choca con C() de las formulas
from comun import (Cronometro, auc_seguro, banner, bootstrap_pareado, ece_cuantiles, ece_uniforme,
                   guardar_json, leer_json, pendiente_intercepto, registro)
from sklearn.metrics import average_precision_score, brier_score_loss

MAX_EST = int(os.environ.get("REV_R14_MAX_EST", 20_000 if CFG.RAPIDO else 300_000)) or None
MIN_CAT = 200
COVARIABLES = "ENTRY_AGE + gap_t + IS_PRIVATE + LICENSED + COVID_COHORT + C(FIELD_OF_STUDY) + C(DEPARTMENT)"
COLS = ["GUID_PERSONA", "cohort_year", "landmark_t", "gap_t", "n_semesters_t", "ENTRY_AGE", "COVID_COHORT",
        "IS_PRIVATE", "LICENSED", "DEPARTMENT", "FIELD_OF_STUDY", "y_h1", "complete_h1", "y_h2", "complete_h2"]


def ruta_hold():
    return CFG.INTERIM / f"rev_pred_holdout_{CFG.NIVEL}.parquet"


def preparar(d: pd.DataFrame, mediana_edad: float, cats: dict) -> pd.DataFrame:
    d = d.copy()
    d["ENTRY_AGE"] = d["ENTRY_AGE"].astype(float).fillna(mediana_edad)
    for c in ("FIELD_OF_STUDY", "DEPARTMENT"):
        d[c] = d[c].astype(str).where(d[c].astype(str).isin(cats[c]), "OTRAS")
    for c in ("gap_t", "IS_PRIVATE", "LICENSED", "COVID_COHORT"):
        d[c] = d[c].astype(float)
    return d


def ajustar_glm(formula, d, enlace, robusto=True):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    fam = sm.families.Binomial(link=sm.families.links.CLogLog() if enlace == "cloglog"
                               else sm.families.links.Logit())
    t0 = time.time()
    modelo = smf.glm(formula, data=d, family=fam)
    res = (modelo.fit(maxiter=100, cov_type="cluster", cov_kwds={"groups": d["gid"].values})
           if robusto else modelo.fit(maxiter=100))
    return res, time.time() - t0


def metricas(y, p):
    a, b = pendiente_intercepto(y, p)
    return dict(AUC=auc_seguro(y, p), PR_AUC=float(average_precision_score(y, p)),
                Brier=float(brier_score_loss(y, p)), ECE=ece_uniforme(y, p), ECE_q=ece_cuantiles(y, p),
                cal_intercepto=a, cal_pendiente=b)


def main():
    CFG.asegurar_carpetas()
    banner(f"r14 · COMPARACION CON MODELOS DE SUPERVIVENCIA EN TIEMPO DISCRETO ({CFG.NIVEL})")
    r3 = leer_json("r03_modelo_final")
    pp = pd.read_parquet(CFG.pp_path(), columns=COLS)
    dev = pp[pp["cohort_year"] != CFG.COHORTE_HOLDOUT]
    hold = pp[(pp["cohort_year"] == CFG.COHORTE_HOLDOUT) & pp["complete_h2"]].copy()
    del pp
    if MAX_EST and dev["GUID_PERSONA"].nunique() > MAX_EST:
        ids = dev["GUID_PERSONA"].drop_duplicates().sample(MAX_EST, random_state=CFG.SEMILLA)
        dev = dev[dev["GUID_PERSONA"].isin(set(ids))]
        print(f"  muestra de desarrollo: {MAX_EST:,} estudiantes")
    mediana_edad = float(dev["ENTRY_AGE"].median())
    cats = {c: set(dev[c].astype(str).value_counts().loc[lambda s: s >= MIN_CAT].index)
            for c in ("FIELD_OF_STUDY", "DEPARTMENT")}
    dev = preparar(dev, mediana_edad, cats)
    dev["gid"] = pd.factorize(dev["GUID_PERSONA"])[0]
    hold = preparar(hold, mediana_edad, cats)
    for c in ("FIELD_OF_STUDY", "DEPARTMENT"):         # niveles que no existen en desarrollo -> la moda
        hold[c] = hold[c].where(hold[c].isin(set(dev[c])), dev[c].mode()[0])
    landmarks_dev = sorted(dev["landmark_t"].unique())

    # ---------------- A: cloglog H = 1 (tiempo agrupado, analogo de Cox)
    dA = dev[dev["complete_h1"]].copy()
    dA["y"] = dA["y_h1"].astype(int)
    print(f"  A (cloglog, H=1): {len(dA):,} registros | {dA['gid'].nunique():,} estudiantes | tasa {dA['y'].mean():.4f}")
    with Cronometro("ajuste A"):
        mA, tA = ajustar_glm(f"y ~ C(landmark_t) + {COVARIABLES}", dA, "cloglog")
    # ---------------- B: logit H = 2 con efectos fijos de landmark
    dB = dev[dev["complete_h2"]].copy()
    dB["y"] = dB["y_h2"].astype(int)
    print(f"  B (logit, H=2): {len(dB):,} registros | {dB['gid'].nunique():,} estudiantes | tasa {dB['y'].mean():.4f}")
    with Cronometro("ajuste B"):
        mB, tB = ajustar_glm(f"y ~ C(landmark_t) + {COVARIABLES}", dB, "logit", robusto=False)

    # ---------------- prediccion en el hold-out
    tmax_A, tmax_B = int(dA["landmark_t"].max()), int(dB["landmark_t"].max())
    lm = hold["landmark_t"].values
    h_t = mA.predict(hold.assign(landmark_t=np.minimum(lm, tmax_A)))
    h_t1 = mA.predict(hold.assign(landmark_t=np.minimum(lm + 1, tmax_A)))
    hold["p_A"] = 1 - (1 - np.asarray(h_t)) * (1 - np.asarray(h_t1))
    hold["p_B"] = np.asarray(mB.predict(hold.assign(landmark_t=np.minimum(lm, tmax_B))))
    tope = dict(A_ultimo_landmark=tmax_A, B_ultimo_landmark=tmax_B,
                hold_registros_con_tope_A=int((lm + 1 > tmax_A).sum()),
                hold_registros_con_tope_B=int((lm > tmax_B).sum()))
    print(f"  tope de landmark: {tope}")
    pred = pd.read_parquet(ruta_hold())
    principal = r3["principal"]
    cols_pred = ["GUID_PERSONA", "landmark_t", "y_h2", f"p_cal_{principal}", f"p_raw_{principal}"] + \
                [c for c in ("p_cal_LogisticRegression",) if c in pred]
    m = hold[["GUID_PERSONA", "landmark_t", "p_A", "p_B"]].merge(pred[cols_pred], on=["GUID_PERSONA", "landmark_t"],
                                                                  how="inner")
    print(f"  hold-out: person-period {len(hold):,} | predicciones r03 {len(pred):,} | cruce {len(m):,}")
    if len(m) != len(pred):
        print("  [AVISO] el cruce no reproduce exactamente los registros del hold-out de r03")
    y = m["y_h2"].values.astype(int)
    g = m["GUID_PERSONA"].values
    modelos = {f"{principal} (calibrated)": m[f"p_cal_{principal}"].values,
               f"{principal} (raw)": m[f"p_raw_{principal}"].values,
               "Grouped-time hazard, cloglog (A)": m["p_A"].values,
               "Discrete-time logistic, H=2 (B)": m["p_B"].values}
    if "p_cal_LogisticRegression" in m:
        modelos["Logistic regression (r03, calibrated)"] = m["p_cal_LogisticRegression"].values
    res = {}
    for nom, p in modelos.items():
        res[nom] = metricas(y, p)
        print(f"  {nom:40s} AUC={res[nom]['AUC']:.4f} PR-AUC={res[nom]['PR_AUC']:.4f} "
              f"ECE_q={res[nom]['ECE_q']:.4f} pendiente={res[nom]['cal_pendiente']:.3f}")
    # sensibilidad al tope de landmark: AUC sin los registros cuyo landmark no tiene efecto propio en B
    lm_hold = m["landmark_t"].values
    sin_tope = lm_hold <= tope["B_ultimo_landmark"]
    auc_sin_tope = dict(ultimo_landmark=int(tope["B_ultimo_landmark"]), n=int(sin_tope.sum()),
                        RF=auc_seguro(y[sin_tope], m[f"p_cal_{principal}"].values[sin_tope]),
                        A=auc_seguro(y[sin_tope], m["p_A"].values[sin_tope]),
                        B=auc_seguro(y[sin_tope], m["p_B"].values[sin_tope]))
    print(f"  AUC sin landmarks > {tope['B_ultimo_landmark']}: {auc_sin_tope}")
    auc_landmark = {int(t): {k: auc_seguro(y[lm_hold == t], v[lm_hold == t]) for k, v in
                             (("RF", m[f"p_cal_{principal}"].values), ("A", m["p_A"].values), ("B", m["p_B"].values))}
                    for t in sorted(np.unique(lm_hold))}
    for t_, v_ in auc_landmark.items():
        print(f"  landmark {t_}: " + " ".join(f"{k}={x:.4f}" for k, x in v_.items()))
    comparaciones = {}
    with Cronometro(f"bootstrap pareado ({CFG.N_BOOT})"):
        for nom in ("Grouped-time hazard, cloglog (A)", "Discrete-time logistic, H=2 (B)"):
            comparaciones[nom] = bootstrap_pareado(y, m[f"p_cal_{principal}"].values, modelos[nom], g, CFG.N_BOOT)
            c = comparaciones[nom]
            print(f"  RF - {nom}: {c['dif']:+.4f} [{c['dif_ic'][0]:+.4f}, {c['dif_ic'][1]:+.4f}]")

    ci = np.exp(mA.conf_int())
    hr = [dict(termino=t, HR=float(np.exp(mA.params[t])), lo=float(ci.loc[t, 0]), hi=float(ci.loc[t, 1]))
          for t in mA.params.index if t in ("ENTRY_AGE", "gap_t", "IS_PRIVATE", "LICENSED", "COVID_COHORT")
          or t.startswith("C(landmark_t)")]
    out = dict(
        modelo_principal=principal, n_hold=int(len(m)), n_hold_r03=int(len(pred)),
        muestra_estudiantes_desarrollo=MAX_EST, mediana_edad_desarrollo=mediana_edad,
        landmarks_desarrollo=[int(t) for t in landmarks_dev], tope_landmark=tope,
        ajuste=dict(A=dict(registros=int(len(dA)), estudiantes=int(dA["gid"].nunique()), eventos=int(dA["y"].sum()),
                           parametros=int(len(mA.params)), segundos=tA, enlace="cloglog", horizonte=1),
                    B=dict(registros=int(len(dB)), estudiantes=int(dB["gid"].nunique()), eventos=int(dB["y"].sum()),
                           parametros=int(len(mB.params)), segundos=tB, enlace="logit", horizonte=2)),
        metricas=res, comparacion_auc_vs_principal=comparaciones, razones_de_riesgo_A=hr,
        auc_sin_tope=auc_sin_tope, auc_por_landmark=auc_landmark,
        nota=("A: P2 = 1 - (1 - h_t)(1 - h_{t+1}) supone que el estudiante sigue matriculado en t+1; para "
              "t+1 sin efecto estimado se usa el ultimo landmark con etiqueta completa en desarrollo (ver tope_landmark). Las metricas de A y B no llevan "
              "Platt: son las probabilidades del propio modelo."))
    guardar_json("r14_supervivencia", out)


if __name__ == "__main__":
    with registro("r14_benchmark_supervivencia",
                  entradas=[CFG.pp_path(), ruta_hold(), CFG.SALIDAS / f"r03_modelo_final_{CFG.NIVEL}.json"]):
        main()
