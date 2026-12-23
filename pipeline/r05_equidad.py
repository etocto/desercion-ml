# -*- coding: utf-8 -*-
"""
r05_equidad.py                                        (Obs. 7 del reporte)
============================================================================
Auditoria de equidad ampliada sobre las predicciones calibradas del hold-out
(modelo principal de r03). Corrige lo senalado en la revision:

  * IC 95 % por bootstrap de estudiantes para el AUC de cada grupo y para la
    BRECHA de AUC de cada atributo (un mismo remuestreo para todos los grupos).
  * UN solo criterio de brecha (config.UMBRAL_BRECHA_AUC = 0.05) y marca de
    grupos bajo el umbral operativo (config.UMBRAL_AUC_OPERATIVO = 0.78).
  * Se reporta el AUC de cada grupo FRENTE al global y el AUC de la edad
    sola, para explicar por que todos los grupos de edad caen ~0.10.
  * ECE por grupo con bins uniformes y por cuantiles; brecha de ECE
    (max - min), no el ECE maximo.
  * Analisis interseccional sector x grupo de edad.

Salidas: codigo/salidas/r05_equidad.json (+ csv)
Tiempo estimado: 20-40 min (bootstrap conjunto).
USO:  python r05_equidad.py
============================================================================
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config_revision as C
from comun import (Cronometro, auc_seguro, banner, ece_cuantiles, ece_uniforme,
                   guardar_json, leer_json, remuestreador)

ETIQUETAS = {
    "AUD_SEXO": {"F": "Female", "M": "Male", "FEMENINO": "Female", "MASCULINO": "Male",
                 "MUJER": "Female", "HOMBRE": "Male"},
    "AUD_DISCAPACIDAD": {0: "No", 1: "Yes"},
    "AUD_EXTRANJERO": {0: "Peruvian", 1: "Foreign"},
    "AUD_EDAD_GRUPO": {"<=20": "<=20", "21-25": "21-25", "26+": "26+"},
    "IS_PRIVATE": {0: "Public", 1: "Private"},
}


def metricas_grupo(y, p, umbral, sel_global, k):
    n = len(y)
    yh = p >= umbral
    tp, fn = int((yh & (y == 1)).sum()), int((~yh & (y == 1)).sum())
    fp, tn = int((yh & (y == 0)).sum()), int((~yh & (y == 0)).sum())
    n_k = max(1, int(round(k * n)))
    dentro = np.zeros(n, bool)
    dentro[np.argsort(-p, kind="stable")[:n_k]] = True
    return dict(n=n, prevalencia=float(y.mean()), AUC=auc_seguro(y, p),
                FNR=fn / max(tp + fn, 1), TPR=tp / max(tp + fn, 1), FPR=fp / max(fp + tn, 1),
                ECE=ece_uniforme(y, p), ECE_q=ece_cuantiles(y, p),
                p_media=float(p.mean()),
                sel=float(sel_global.mean()),                       # en top-k global
                exh_dentro=float((dentro & (y == 1)).sum() / max(y.sum(), 1)),
                prec_global=float(y[sel_global].mean()) if sel_global.any() else float("nan"))


def main():
    C.asegurar_carpetas()
    banner("r05 · AUDITORIA DE EQUIDAD AMPLIADA")
    r3 = leer_json("r03_modelo_final")
    umbral, k = r3["umbral"], C.TOPK_EQUIDAD
    df = pd.read_parquet(C.INTERIM / f"rev_pred_holdout_{C.NIVEL}.parquet")
    y, p = df["y_h2"].values.astype(int), df[f"p_cal_{r3['principal']}"].values
    g = df["GUID_PERSONA"].values
    n_k = int(round(k * len(p)))
    sel = np.zeros(len(p), bool)
    sel[np.argsort(-p, kind="stable")[:n_k]] = True
    auc_global = float(roc_auc_score(y, p))
    edad = df["ENTRY_AGE"].fillna(df["ENTRY_AGE"].median()).values
    auc_edad = float(roc_auc_score(y, edad))
    auc_edad = max(auc_edad, 1 - auc_edad)

    filas, grupos_idx = [], {}
    for attr, nombre in C.ATRIBUTOS_EQUIDAD.items():
        if attr not in df:
            print(f"  [aviso] falta {attr}")
            continue
        for val, idx in df.groupby(attr).indices.items():
            if attr == "AUD_EDAD_GRUPO" and val == "SIN_DATO":
                continue
            etiqueta = ETIQUETAS.get(attr, {}).get(val, str(val))
            m = metricas_grupo(y[idx], p[idx], umbral, sel[idx], k)
            filas.append(dict(atributo=nombre, grupo=etiqueta, **m,
                              AUC_menos_global=m["AUC"] - auc_global,
                              bajo_umbral_operativo=bool(m["AUC"] < C.UMBRAL_AUC_OPERATIVO)))
            grupos_idx[(nombre, etiqueta)] = idx
    orden_attr = {v: i for i, v in enumerate(C.ATRIBUTOS_EQUIDAD.values())}
    orden_grupo = {"Female": 0, "Male": 1, "No": 0, "Yes": 1, "Peruvian": 0, "Foreign": 1,
                   "<=20": 0, "21-25": 1, "26+": 2, "Public": 0, "Private": 1}
    filas.sort(key=lambda f: (orden_attr.get(f["atributo"], 9), orden_grupo.get(f["grupo"], 9)))
    tab = pd.DataFrame(filas)

    # ---------------- bootstrap conjunto: IC por grupo y de las brechas
    banner("  bootstrap conjunto (estudiantes)")
    claves = list(grupos_idx)
    res, G = remuestreador(g)
    rng = np.random.default_rng(C.SEMILLA)
    boot = {c: [] for c in claves}
    # pertenencia de cada fila a cada grupo como mascaras booleanas
    mascaras = {c: np.zeros(len(df), bool) for c in claves}
    for c, idx in grupos_idx.items():
        mascaras[c][idx] = True
    with Cronometro("bootstrap equidad"):
        for _ in range(C.N_BOOT_SUBGRUPO):
            ii = res(rng)
            yy, pp_ = y[ii], p[ii]
            for c in claves:
                mk = mascaras[c][ii]
                boot[c].append(auc_seguro(yy[mk], pp_[mk]))
    tab["AUC_ic_lo"] = [np.nanpercentile(boot[(a, b)], 2.5) for a, b in zip(tab.atributo, tab.grupo)]
    tab["AUC_ic_hi"] = [np.nanpercentile(boot[(a, b)], 97.5) for a, b in zip(tab.atributo, tab.grupo)]

    brechas = []
    for attr in tab["atributo"].unique():
        cl = [c for c in claves if c[0] == attr]
        mat = np.array([boot[c] for c in cl])
        dif = np.nanmax(mat, axis=0) - np.nanmin(mat, axis=0)
        sub = tab[tab["atributo"] == attr]
        brecha = float(sub["AUC"].max() - sub["AUC"].min())
        lo, hi = float(np.nanpercentile(dif, 2.5)), float(np.nanpercentile(dif, 97.5))
        # Conclusión según el IC, no según la estimación puntual: con grupos
        # pequeños (discapacidad, extranjeros) el IC es muy ancho.
        conclusion = ("above" if lo > C.UMBRAL_BRECHA_AUC else
                      "below" if hi < C.UMBRAL_BRECHA_AUC else "inconclusive")
        brechas.append(dict(atributo=attr, brecha_AUC=brecha, ic=[lo, hi],
                            conclusion=conclusion,
                            supera_criterio=conclusion == "above",
                            brecha_ECE=float(sub["ECE"].max() - sub["ECE"].min()),
                            ECE_max=float(sub["ECE"].max()),
                            brecha_sel=float(sub["sel"].max() - sub["sel"].min()),
                            brecha_FNR=float(sub["FNR"].max() - sub["FNR"].min())))
        print(f"  {attr:12s} brecha AUC={brecha:.3f} IC {brechas[-1]['ic']}")

    # ---------------- interseccional sector x edad
    inter = []
    orden_edad = {"<=20": 0, "21-25": 1, "26+": 2}
    if "AUD_EDAD_GRUPO" in df:
        for (s, e), idx in df.groupby(["IS_PRIVATE", "AUD_EDAD_GRUPO"]).indices.items():
            if e == "SIN_DATO":
                continue
            m = metricas_grupo(y[idx], p[idx], umbral, sel[idx], k)
            inter.append(dict(sector=ETIQUETAS["IS_PRIVATE"][s], edad=e, **m))
        inter.sort(key=lambda f: (f["sector"] != "Public", orden_edad.get(f["edad"], 9)))

    tab.to_csv(C.SALIDAS / "r05_equidad_grupos.csv", index=False)
    guardar_json("r05_equidad", dict(
        umbral=umbral, topk=k, auc_global=auc_global, auc_solo_edad=auc_edad,
        criterio_brecha=C.UMBRAL_BRECHA_AUC, umbral_operativo=C.UMBRAL_AUC_OPERATIVO,
        grupos=tab, brechas=brechas, interseccional=inter, n_boot=C.N_BOOT_SUBGRUPO))


if __name__ == "__main__":
    main()
