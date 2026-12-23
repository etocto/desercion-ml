# -*- coding: utf-8 -*-
"""
r04_robustez.py                                       (Obs. 6 del reporte)
============================================================================
Bateria de robustez con separacion explicita de DERIVA y COMPOSICION:

  A. Rolling-origin hacia adelante (entrena cohortes <= k-1, prueba cohorte k,
     k = 2021..2024). NOTA para el paper: este analisis es independiente del
     hold-out principal y SI usa la cohorte 2020 como entrenamiento.
     - AUC global por origen (lo que reportaba la version anterior)
     - AUC por landmark en cada cohorte de prueba
     - AUC en landmarks comunes (t = 1-2), comparable entre origenes:
       si la caida persiste aqui, es deriva y no solo composicion.
  B. Hold-out institucional: 5 particiones con 20 % de instituciones fuera.
  C. Ablacion de COVID_COHORT (CV de desarrollo, donde el indicador varia).
  D. Sensibilidad al tope de landmarks (t_max = 6 vs 8) en CV de desarrollo.

Salidas: codigo/salidas/r04_robustez.json
Tiempo estimado: 1-2 h.
USO:  python r04_robustez.py
============================================================================
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config_revision as C
from comun import (Cronometro, ajustar, auc_seguro, banner, cargar_pp,
                   guardar_json, leer_json, particion, pipeline, predicciones_oof)

MODELOS_RO = ["RandomForest", "XGBoost"]
LANDMARKS_COMUNES = (1, 2)
N_PARTICIONES_INST, FRAC_INST = 5, 0.20


def spw_de(y):
    y = np.asarray(y)
    return (len(y) - y.sum()) / max(y.sum(), 1)


def main():
    C.asegurar_carpetas()
    cw = leer_json("r02_desbalance")["class_weight"]
    pp = cargar_pp()
    comp = pp[pp["complete_h2"]].copy()
    comp["y_h2"] = comp["y_h2"].astype(int)
    out = {"class_weight": cw}

    # ------------------------------------------------ A. rolling-origin
    banner("r04 · A. ROLLING-ORIGIN HACIA ADELANTE")
    ro, ro_lm, comp_lm, pred_ro = [], [], [], []
    aud = [c for c in ("IS_PRIVATE", "AUD_EDAD_GRUPO", "AUD_SEXO", "AUD_INSTITUCION") if c in comp]
    for k in range(C.COHORTE_MIN + 1, C.COHORTE_MAX + 1):
        tr = comp[comp["cohort_year"] < k]
        te = comp[comp["cohort_year"] == k]
        comp_lm.append(dict(test=k, **{f"t{int(t)}": int(n) for t, n in
                                       te.groupby("landmark_t").size().items()}))
        for nom in MODELOS_RO:
            with Cronometro(f"{nom} {tr['cohort_year'].min()}-{k-1} -> {k}"):
                pipe = ajustar(pipeline(nom, cw, spw_de(tr["y_h2"])), tr[C.FEATURES],
                               tr["y_h2"].values, nom)
                p = pipe.predict_proba(te[C.FEATURES])[:, 1]
            comun = te["landmark_t"].isin(LANDMARKS_COMUNES).values
            a0 = int(tr["cohort_year"].min())
            etiqueta_tr = f"{a0}" if a0 == k - 1 else f"{a0}--{k-1}"
            fila = dict(modelo=nom, train=etiqueta_tr, test=k,
                        n_test=len(te), AUC=float(roc_auc_score(te["y_h2"], p)),
                        AUC_landmarks_comunes=auc_seguro(te["y_h2"].values[comun], p[comun]),
                        prevalencia=float(te["y_h2"].mean()))
            ro.append(fila)
            if nom == "RandomForest":   # para r12 (IC, equidad en el tiempo)
                pred_ro.append(pd.DataFrame({"GUID_PERSONA": te["GUID_PERSONA"].values, "test": k,
                                             "landmark_t": te["landmark_t"].values,
                                             "y": te["y_h2"].values, "p": p,
                                             **{c: te[c].values for c in aud}}))
            for t, idx in te.groupby("landmark_t").indices.items():
                ro_lm.append(dict(modelo=nom, test=k, landmark_t=int(t), n=len(idx),
                                  AUC=auc_seguro(te["y_h2"].values[idx], p[idx])))
            print(f"    AUC={fila['AUC']:.4f} | AUC t∈{LANDMARKS_COMUNES}="
                  f"{fila['AUC_landmarks_comunes']:.4f}")
    out["rolling_origin"], out["rolling_origin_por_landmark"] = ro, ro_lm
    if pred_ro:
        ruta = C.INTERIM / f"rev_pred_rolling_{C.NIVEL}.parquet"
        pd.concat(pred_ro, ignore_index=True).to_parquet(ruta, index=False)
        print(f"  -> {ruta}")
    out["composicion_landmarks_test"] = comp_lm

    # ------------------------------------------------ B. institucional
    banner("r04 · B. HOLD-OUT INSTITUCIONAL")
    if "AUD_INSTITUCION" in comp:
        inst = np.array(sorted(comp["AUD_INSTITUCION"].dropna().unique()))
        n_out = max(1, int(round(FRAC_INST * len(inst))))
        filas = []
        for s in range(N_PARTICIONES_INST):
            rng = np.random.default_rng(C.SEMILLA + s)
            fuera = set(rng.choice(inst, n_out, replace=False))
            m = comp["AUD_INSTITUCION"].isin(fuera).values
            tr, te = comp[~m], comp[m]
            with Cronometro(f"particion {s+1}"):
                pipe = ajustar(pipeline("RandomForest", cw, spw_de(tr["y_h2"])),
                               tr[C.FEATURES], tr["y_h2"].values, "RandomForest")
                p = pipe.predict_proba(te[C.FEATURES])[:, 1]
            filas.append(dict(particion=s + 1, instituciones_fuera=n_out,
                              n_test=len(te), AUC=float(roc_auc_score(te["y_h2"], p))))
            print(f"    AUC={filas[-1]['AUC']:.4f}")
        aucs = [f["AUC"] for f in filas]
        out["institucional"] = dict(particiones=filas, n_instituciones=len(inst),
                                    instituciones_fuera=n_out, AUC_media=float(np.mean(aucs)),
                                    AUC_min=float(np.min(aucs)), AUC_max=float(np.max(aucs)))

    # ------------------------------------------------ C. ablacion COVID y D. t_max
    banner("r04 · C/D. ABLACION COVID y SENSIBILIDAD t_max (CV de desarrollo)")
    dev, _, pliegues = particion(pp, H=2)
    y = dev["y_h2"].values
    feats_sin = [f for f in C.FEATURES if f != "COVID_COHORT"]
    oof_con = predicciones_oof(lambda: pipeline("RandomForest", cw, spw_de(y)),
                               dev, "y_h2", pliegues, "RF con COVID")
    oof_sin = predicciones_oof(lambda: pipeline("RandomForest", cw, spw_de(y), feats_sin),
                               dev, "y_h2", pliegues, "RF sin COVID", features=feats_sin)
    out["ablacion_covid"] = dict(AUC_con=float(roc_auc_score(y, oof_con)),
                                 AUC_sin=float(roc_auc_score(y, oof_sin)))
    out["ablacion_covid"]["delta"] = out["ablacion_covid"]["AUC_con"] - out["ablacion_covid"]["AUC_sin"]
    print(f"    con={out['ablacion_covid']['AUC_con']:.4f} sin={out['ablacion_covid']['AUC_sin']:.4f}")

    dev6 = dev[dev["landmark_t"] <= 6].reset_index(drop=True)
    from sklearn.model_selection import GroupKFold

    def pl6():
        yield from GroupKFold(n_splits=C.N_PLIEGUES).split(dev6, groups=dev6["GUID_PERSONA"])
    oof6 = predicciones_oof(lambda: pipeline("RandomForest", cw, spw_de(dev6["y_h2"])),
                            dev6, "y_h2", pl6, "RF t<=6")
    m6 = (dev["landmark_t"] <= 6).values
    out["sensibilidad_tmax"] = dict(AUC_tmax6=float(roc_auc_score(dev6["y_h2"], oof6)),
                                    AUC_tmax8_en_t_le_6=float(roc_auc_score(y[m6], oof_con[m6])),
                                    AUC_tmax8=out["ablacion_covid"]["AUC_con"])
    guardar_json("r04_robustez", out)


if __name__ == "__main__":
    main()
