# -*- coding: utf-8 -*-
"""
r03_modelo_final_holdout.py               (Obs. 2, 6, 8, 9, 12 del reporte)
============================================================================
Entrena los cuatro clasificadores con la estrategia de desbalance elegida en
r02 (la MISMA para los cuatro, comparacion homogenea), calibra con Platt y
fija el umbral F1 sobre predicciones OOF de desarrollo, y evalua el hold-out
2020 UNA sola vez.

Produce:
  * Tabla de modelos (AUC, PR-AUC, ECE cruda/calibrada, Brier) con IC por
    bootstrap de estudiantes para el modelo principal (RF).
  * Metricas en el umbral (sens., espec., F1, MCC, FNR, pendiente/intercepto).
  * Puntos de operacion top-5/10/20 % (con calibracion dentro de la banda).
  * Desempeno por landmark (incluye ECE por cuantiles).
  * Comparacion pareada RF vs XGBoost (H=2 y H=1).
  * Predicciones guardadas para r05 (equidad), r06 (calibracion), r09 (SHAP).

Salidas
  codigo/salidas/r03_modelo_final.json
  data/interim/rev_pred_holdout_<nivel>.parquet
  data/interim/rev_oof_principal_<nivel>.parquet
  data/interim/rev_modelo_rf_<nivel>.joblib

Tiempo estimado: 1-3 h (4 modelos x 3 pliegues + ajuste final + bootstrap).
USO:  python r03_modelo_final_holdout.py
============================================================================
"""
from __future__ import annotations

import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import config_revision as C
from comun import (Cronometro, ajustar, ajustar_platt, aplicar_platt, banner,
                   bootstrap_ic, bootstrap_pareado, cargar_pp, ece_cuantiles,
                   ece_uniforme, evaluar, guardar_json, leer_json, particion,
                   pendiente_intercepto, pipeline, predicciones_oof, topk,
                   umbral_max_f1)

MODELOS = ["LogisticRegression", "RandomForest", "XGBoost", "MLP"]
PRINCIPAL = "RandomForest"           # fijado a priori (empate RF-XGB, Sec. 2.7)
CORRER_H1 = True                     # sensibilidad H=1 (solo RF y XGB)


def main():
    C.asegurar_carpetas()
    dec = leer_json("r02_desbalance")
    if dec["elegido"] == "smote":
        sys.exit("[ERROR] r02 eligio SMOTE; este script no lo implementa en el ajuste final.")
    cw = dec["class_weight"]
    banner(f"r03 · MODELO FINAL (class_weight = {cw}) · nivel {C.NIVEL}")

    pp = cargar_pp()
    dev, hold, pliegues = particion(pp, H=2)
    y_dev, y_ho = dev["y_h2"].values, hold["y_h2"].values
    spw = (len(y_dev) - y_dev.sum()) / max(y_dev.sum(), 1)
    g_ho = hold["GUID_PERSONA"].values
    print(f"  dev {len(dev):,} filas | hold-out {len(hold):,} filas "
          f"({hold['GUID_PERSONA'].nunique():,} estudiantes)")

    res, preds = {}, {}
    for nom in MODELOS:
        banner(f"  {nom}")
        ruta_oof = C.INTERIM / f"rev_oof_rf_{dec['elegido']}_{C.NIVEL}.parquet"
        if nom == PRINCIPAL and ruta_oof.exists() and len(pd.read_parquet(ruta_oof)) == len(dev):
            oof = pd.read_parquet(ruta_oof)["oof"].values
            print("  (OOF de RF reutilizado desde r02)")
        else:
            oof = predicciones_oof(lambda nom=nom: pipeline(nom, cw, spw), dev, "y_h2",
                                   pliegues, nombre=nom)
        platt = ajustar_platt(oof, y_dev)
        p_oof_cal = aplicar_platt(platt, oof)
        umbral = umbral_max_f1(y_dev, p_oof_cal)
        with Cronometro(f"{nom} ajuste final"):
            pipe = ajustar(pipeline(nom, cw, spw), dev[C.FEATURES], y_dev, nom)
        p_raw = pipe.predict_proba(hold[C.FEATURES])[:, 1]
        p_cal = aplicar_platt(platt, p_raw)
        preds[nom] = (p_raw, p_cal)
        res[nom] = dict(AUC_oof=float(roc_auc_score(y_dev, oof)), umbral=umbral,
                        AUC=float(roc_auc_score(y_ho, p_cal)),
                        PR_AUC=float(average_precision_score(y_ho, p_cal)),
                        ECE_cruda=ece_uniforme(y_ho, p_raw), ECE_cal=ece_uniforme(y_ho, p_cal),
                        ECE_q_cal=ece_cuantiles(y_ho, p_cal),
                        Brier=float(brier_score_loss(y_ho, p_cal)))
        print(f"  AUC={res[nom]['AUC']:.4f} PR-AUC={res[nom]['PR_AUC']:.3f} "
              f"ECE cruda={res[nom]['ECE_cruda']:.3f} cal={res[nom]['ECE_cal']:.3f}")
        if nom == PRINCIPAL:
            joblib.dump(pipe, C.INTERIM / f"rev_modelo_rf_{C.NIVEL}.joblib", compress=3)
            pd.DataFrame({"oof": oof, "y": y_dev, "landmark_t": dev["landmark_t"].values}
                         ).to_parquet(C.INTERIM / f"rev_oof_principal_{C.NIVEL}.parquet", index=False)
            platt_principal, umbral_principal = platt, umbral

    # ------------------------------------------------ modelo principal en detalle
    banner("  Modelo principal: IC, umbral, top-k, landmarks")
    p_raw, p_cal = preds[PRINCIPAL]
    with Cronometro("bootstrap global"):
        ic = bootstrap_ic({"AUC": roc_auc_score, "PR_AUC": average_precision_score,
                           "ECE": ece_uniforme, "ECE_q": ece_cuantiles,
                           "Brier": brier_score_loss},
                          y_ho, p_cal, g_ho, n_boot=C.N_BOOT)
    en_umbral = evaluar(y_ho, p_cal, umbral_principal)
    inter, pend = pendiente_intercepto(y_ho, p_cal)
    bandas = [topk(y_ho, p_cal, k) for k in C.TOPK]
    filas_lm = []
    for t, sub in hold.assign(_p=p_cal).groupby("landmark_t"):
        if sub["y_h2"].nunique() == 2:
            m = evaluar(sub["y_h2"].values, sub["_p"].values, umbral_principal)
            filas_lm.append(dict(landmark_t=int(t), **m))
    for nom in MODELOS:
        print(f"  {nom:18s} AUC {res[nom]['AUC']:.4f}")

    # ------------------------------------------------ RF vs XGB pareado
    comp = {"H2": bootstrap_pareado(y_ho, preds["RandomForest"][1], preds["XGBoost"][1],
                                    g_ho, n_boot=C.N_BOOT)}
    print(f"  RF-XGB (H2) = {comp['H2']['dif']:+.4f} IC {comp['H2']['dif_ic']}")
    if CORRER_H1:
        dev1, hold1, _ = particion(pp, H=1)
        y1, yh1 = dev1["y_h1"].values, hold1["y_h1"].values
        spw1 = (len(y1) - y1.sum()) / max(y1.sum(), 1)
        p1 = {}
        for nom in ("RandomForest", "XGBoost"):
            with Cronometro(f"{nom} H1"):
                pipe = ajustar(pipeline(nom, cw, spw1), dev1[C.FEATURES], y1, nom)
                p1[nom] = pipe.predict_proba(hold1[C.FEATURES])[:, 1]   # AUC invariante a Platt
        comp["H1"] = bootstrap_pareado(yh1, p1["RandomForest"], p1["XGBoost"],
                                       hold1["GUID_PERSONA"].values, n_boot=C.N_BOOT)
        print(f"  RF-XGB (H1) = {comp['H1']['dif']:+.4f} IC {comp['H1']['dif_ic']}")

    # ------------------------------------------------ guardar
    cols = ["GUID_PERSONA", "landmark_t", "cohort_year", "y_h2", "ENTRY_AGE", "IS_PRIVATE",
            "LICENSED", "DEPARTMENT", "FIELD_OF_STUDY"] + \
           [c for c in hold.columns if c.startswith("AUD_")]
    out = hold[cols].copy()
    for nom in MODELOS:
        out[f"p_raw_{nom}"], out[f"p_cal_{nom}"] = preds[nom]
    out.to_parquet(C.INTERIM / f"rev_pred_holdout_{C.NIVEL}.parquet", index=False)

    guardar_json("r03_modelo_final", dict(
        nivel=C.NIVEL, class_weight=cw, n_dev=len(dev), n_hold=len(hold),
        n_hold_estudiantes=int(hold["GUID_PERSONA"].nunique()),
        prevalencia_dev=float(y_dev.mean()), prevalencia_hold=float(y_ho.mean()),
        modelos=res, principal=PRINCIPAL, umbral=umbral_principal,
        ic_principal=ic, en_umbral=en_umbral, calib_intercepto=inter, calib_pendiente=pend,
        topk=bandas, por_landmark=filas_lm, rf_vs_xgb=comp,
        platt_coef=[float(platt_principal.coef_[0][0]), float(platt_principal.intercept_[0])]))


if __name__ == "__main__":
    main()
