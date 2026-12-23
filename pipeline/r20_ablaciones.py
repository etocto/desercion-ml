# -*- coding: utf-8 -*-
"""
r20_ablaciones.py                          (plan v4: obs. 2 y revisor externo)
============================================================================
REENTRENA el Random Forest principal (mismos hiperparametros, misma
ponderacion elegida en r02, mismas cohortes de desarrollo) con dos cambios,
uno a la vez, y compara en el hold-out 2020 contra el modelo principal:

  A. sin_LICENSED: se quita LICENSED de los predictores. Motivo: en los 12
     archivos de matricula el estado de licencia de cada institucion es
     constante (estado final del licenciamiento), de modo que para quienes
     ingresaron antes de una denegatoria la variable contiene informacion
     posterior al ingreso.
  B. edad_indicador: ENTRY_AGE se imputa con la mediana y se agrega un
     indicador de dato faltante (en lugar de solo la mediana).

Para cada variante: AUC y PR-AUC del hold-out, diferencia pareada de AUC con
IC 95 % por bootstrap de estudiantes, precision y recall de la banda top 10 %,
y AUC por sector. El AUC no depende de la calibracion de Platt, asi que se
compara con las probabilidades sin calibrar.

Entradas : 03_datos/intermedios/rev_person_period_<nivel>.parquet (r01)
           03_datos/intermedios/rev_pred_holdout_<nivel>.parquet (r03)
           04_resultados/r02_desbalance_<nivel>.json (ponderacion elegida)
Salida   : 04_resultados/r20_ablaciones_<nivel>.json
           03_datos/intermedios/rev_pred_ablaciones_<nivel>.parquet
Log      : 04_resultados/logs/r20_ablaciones_<nivel>_<fecha>.log
Tiempo   : 1-2 h (dos ajustes del Random Forest con todo el desarrollo).
USO      : python r20_ablaciones.py            (las dos variantes)
           python r20_ablaciones.py A          (solo una)
           REV_RAPIDO=1 python r20_ablaciones.py   (prueba en minutos; cifras NO validas)
============================================================================
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config_revision as C
from comun import (Cronometro, ajustar, banner, bootstrap_pareado, cargar_pp, guardar_json,
                   leer_json, modelo, particion, pipeline, registro, topk)

COL_REF = "p_raw_RandomForest"


def ruta_hold():
    return C.INTERIM / f"rev_pred_holdout_{C.NIVEL}.parquet"


def pipeline_edad_indicador(cw, spw):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    num = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                    ("esc", StandardScaler())])
    prep = ColumnTransformer([
        ("num", num, list(C.CONTINUAS)),
        ("nom", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(C.NOMINALES)),
        ("bin", "passthrough", list(C.BINARIAS)),
    ], remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("prep", prep), ("clf", modelo("RandomForest", cw, spw))])


def variantes(cw, spw):
    sin_lic = [f for f in C.FEATURES if f != "LICENSED"]
    return {
        "A": ("sin_LICENSED", lambda: pipeline("RandomForest", cw, spw, features=sin_lic), sin_lic),
        "B": ("edad_indicador", lambda: pipeline_edad_indicador(cw, spw), list(C.FEATURES)),
    }


def main():
    C.asegurar_carpetas()
    pedidas = [a for a in sys.argv[1:] if a in ("A", "B")] or ["A", "B"]
    dec = leer_json("r02_desbalance")
    cw = dec["class_weight"]
    banner(f"r20 · ABLACIONES {pedidas} (class_weight = {cw}) · nivel {C.NIVEL}")

    pp = cargar_pp()
    dev, hold, _ = particion(pp, H=2)
    y_dev = dev["y_h2"].values
    spw = (len(y_dev) - y_dev.sum()) / max(y_dev.sum(), 1)
    print(f"  dev {len(dev):,} | hold-out {len(hold):,} | faltan edad en hold-out: {hold['ENTRY_AGE'].isna().mean():.4%}")

    ref = pd.read_parquet(ruta_hold(), columns=["GUID_PERSONA", "landmark_t", COL_REF])
    h = hold[["GUID_PERSONA", "landmark_t", "y_h2", "IS_PRIVATE"]].merge(
        ref, on=["GUID_PERSONA", "landmark_t"], how="left", validate="one_to_one")
    if h[COL_REF].isna().any():
        if C.RAPIDO:
            print("  [modo rapido] se compara solo con los registros presentes en el hold-out de r03")
        else:
            sys.exit("[ERROR] El hold-out de r01 no coincide con el de r03: corre r03 primero.")
    ok = h[COL_REF].notna().values
    y = h["y_h2"].values.astype(int)
    g = h["GUID_PERSONA"].values
    p_ref = h[COL_REF].values

    out = dict(class_weight=cw, n_dev=int(len(dev)), n_hold=int(len(hold)), n_boot=C.N_BOOT,
               referencia=dict(AUC=float(roc_auc_score(y[ok], p_ref[ok])),
                               PR_AUC=float(average_precision_score(y[ok], p_ref[ok])),
                               top10=topk(y[ok], p_ref[ok], 0.10)),
               variantes={})
    preds = h[["GUID_PERSONA", "landmark_t"]].copy()
    for clave in pedidas:
        nombre, fabrica, feats = variantes(cw, spw)[clave]
        banner(f"  {clave}: {nombre}")
        with Cronometro(f"ajuste {nombre}"):
            pipe = ajustar(fabrica(), dev[feats], y_dev, "RandomForest")
        p = pipe.predict_proba(hold[feats])[:, 1]
        preds[f"p_raw_{nombre}"] = p
        comp = bootstrap_pareado(y[ok], p[ok], p_ref[ok], g[ok], n_boot=C.N_BOOT)
        sector = {}
        for s, nom in ((0, "Public"), (1, "Private")):
            m = ok & (h["IS_PRIVATE"].values == s)
            sector[nom] = dict(AUC_variante=float(roc_auc_score(y[m], p[m])),
                               AUC_referencia=float(roc_auc_score(y[m], p_ref[m])))
        out["variantes"][nombre] = dict(
            predictores=feats, AUC=comp["auc1"], AUC_referencia=comp["auc2"],
            dif_AUC=comp["dif"], dif_AUC_ic95=comp["dif_ic"], p_boot=comp["p_boot"],
            PR_AUC=float(average_precision_score(y[ok], p[ok])), top10=topk(y[ok], p[ok], 0.10),
            por_sector=sector)
        print(f"  AUC {comp['auc1']:.4f} vs principal {comp['auc2']:.4f} | dif {comp['dif']:+.5f} "
              f"IC {['%+.5f' % v for v in comp['dif_ic']]}")
    preds.to_parquet(C.INTERIM / f"rev_pred_ablaciones_{C.NIVEL}.parquet", index=False)
    guardar_json("r20_ablaciones", out)


if __name__ == "__main__":
    with registro("r20_ablaciones", entradas=[C.pp_path(), ruta_hold(),
                                              C.SALIDAS / f"r02_desbalance_{C.NIVEL}.json"]):
        main()
