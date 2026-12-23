# -*- coding: utf-8 -*-
"""
r02_seleccion_desbalance_oof.py                         (Obs. 2 del reporte)
============================================================================
Elige la estrategia de desbalance USANDO SOLO DESARROLLO (predicciones fuera
de pliegue, GroupKFold por estudiante). La version anterior la eligio
mirando el hold-out 2020 (SM S3.1), lo que contradecia el protocolo.

Regla de decision (fijada antes de mirar resultados; se reporta en el paper):
  1. Mayor AUC OOF.
  2. Si la diferencia con el mejor es < 0.002, gana el de menor ECE cruda
     (bins de igual frecuencia).
  3. Empate restante -> la opcion mas simple (sin ponderar).

Variantes: "balanced" (class_weight), "none" (sin ponderar) y, si
USAR_SMOTE=True e imblearn esta instalado, "smote" (solo en train).

Salidas
  codigo/salidas/r02_desbalance.json      metricas OOF y decision
  data/interim/rev_oof_rf_<variante>.parquet   (r03 las reutiliza)

Tiempo estimado: 3 variantes x 3 pliegues de Random Forest (~20-60 min).
USO:  python r02_seleccion_desbalance_oof.py
============================================================================
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import config_revision as C
from comun import (Cronometro, banner, cargar_pp, ece_cuantiles, ece_uniforme,
                   guardar_json, particion, pipeline, preprocesador)

USAR_SMOTE = False          # True para incluir SMOTE (requiere imbalanced-learn)
TOLERANCIA_AUC = 0.002


def oof_smote(dev, pliegues):
    from imblearn.over_sampling import SMOTE
    from sklearn.ensemble import RandomForestClassifier
    X, y = dev[C.FEATURES], dev["y_h2"].values
    oof = np.full(len(dev), np.nan)
    for tr, va in pliegues():
        prep = preprocesador()
        Xtr, Xva = prep.fit_transform(X.iloc[tr]), prep.transform(X.iloc[va])
        Xs, ys = SMOTE(random_state=C.SEMILLA).fit_resample(Xtr, y[tr])
        m = RandomForestClassifier(class_weight=None, **C.HP_RF).fit(Xs, ys)
        oof[va] = m.predict_proba(Xva)[:, 1]
    return oof


def main():
    C.asegurar_carpetas()
    banner("r02 · SELECCION DE LA ESTRATEGIA DE DESBALANCE (solo desarrollo)")
    pp = cargar_pp()
    dev, _, pliegues = particion(pp, H=2)
    del pp
    y = dev["y_h2"].values
    print(f"  desarrollo: {len(dev):,} filas | {dev['GUID_PERSONA'].nunique():,} estudiantes "
          f"| prevalencia {y.mean():.3f}")
    spw = (len(y) - y.sum()) / max(y.sum(), 1)

    variantes = {"balanced": "balanced", "none": None}
    res, oofs = {}, {}
    for nom, cw in variantes.items():
        with Cronometro(f"RF {nom}"):
            from comun import predicciones_oof
            oofs[nom] = predicciones_oof(lambda cw=cw: pipeline("RandomForest", cw, spw),
                                         dev, "y_h2", pliegues, nombre=f"RF-{nom}")
    if USAR_SMOTE:
        with Cronometro("RF smote"):
            oofs["smote"] = oof_smote(dev, pliegues)

    for nom, p in oofs.items():
        res[nom] = dict(AUC_oof=float(roc_auc_score(y, p)),
                        PR_AUC_oof=float(average_precision_score(y, p)),
                        ECE_cruda=ece_uniforme(y, p), ECE_cruda_q=ece_cuantiles(y, p),
                        Brier_crudo=float(brier_score_loss(y, p)))
        print(f"  {nom:9s} AUC={res[nom]['AUC_oof']:.4f} PR-AUC={res[nom]['PR_AUC_oof']:.3f} "
              f"ECE cruda={res[nom]['ECE_cruda']:.3f} (q {res[nom]['ECE_cruda_q']:.3f})")
        pd.DataFrame({"oof": p}).to_parquet(C.INTERIM / f"rev_oof_rf_{nom}_{C.NIVEL}.parquet", index=False)

    mejor = max(res, key=lambda k: res[k]["AUC_oof"])
    candidatos = [k for k in res if res[mejor]["AUC_oof"] - res[k]["AUC_oof"] < TOLERANCIA_AUC]
    orden_simplicidad = {"none": 0, "balanced": 1, "smote": 2}
    elegido = sorted(candidatos, key=lambda k: (round(res[k]["ECE_cruda_q"], 3),
                                                orden_simplicidad[k]))[0]
    print(f"\n  >>> estrategia elegida con datos de desarrollo: {elegido}")
    guardar_json("r02_desbalance", dict(
        nivel=C.NIVEL, n_dev=len(dev), prevalencia_dev=float(y.mean()), metricas=res,
        regla="max AUC OOF; |dAUC|<0.002 -> menor ECE cruda (cuantiles); empate -> mas simple",
        elegido=elegido, class_weight=("balanced" if elegido == "balanced" else None)))


if __name__ == "__main__":
    main()
