# -*- coding: utf-8 -*-
"""
r21_etiqueta_convencional.py               (plan v4: revisor externo, novedad)
============================================================================
¿Cuanto aporta la regla de etiquetado persona-periodo frente al etiquetado
convencional por cortes semestrales? REENTRENA el Random Forest principal
(mismos hiperparametros, ponderacion de r02, mismos registros de desarrollo
y mismos predictores) cambiando SOLO la etiqueta de entrenamiento, y lo
evalua en el hold-out 2020 con la etiqueta valida de la regla propuesta.

Etiqueta valida (y_h2, r01): el estudiante deja de matricularse dentro de
los dos semestres siguientes al registro y no vuelve (dos semestres sin
matricula confirmados), y no egresa.

Etiquetas convencionales, para el registro del semestre calendario c (misma
ventana de dos semestres y misma frontera de observacion, c + 3 <= T*):
  A. conv_ausencia: positivo si el estudiante falta dos semestres seguidos
     empezando en c+1 o en c+2 (sin matricula en c+1 y c+2, o matriculado en
     c+1 y sin matricula en c+2 y c+3). No mira si despues vuelve ni si
     egresa: es la definicion de la Tabla 4 (r10) llevada al registro.
  B. conv_sin_egresados: igual que A, pero los estudiantes con egreso
     registrado hasta c+3 quedan como negativos (un analista con el archivo
     de egresados, pero sin seguir la trayectoria).
Las filas son exactamente las del modelo principal; solo cambia la etiqueta.

Resultados (hold-out 2020):
  - contaminacion a nivel de registro: % de positivos convencionales que no
    son positivos validos (desarrollo y hold-out)
  - AUC, PR-AUC y banda top 10 % de cada modelo evaluado con la etiqueta
    VALIDA, con diferencia pareada frente al modelo principal (bootstrap de
    estudiantes)
  - AUC "aparente": cada modelo evaluado con la etiqueta convencional, que es
    lo que reportaria un estudio que usa esa etiqueta tambien para evaluar
  - probabilidad media predicha frente a tasa valida observada

Entradas : 03_datos/intermedios/rev_person_period_<nivel>.parquet (r01)
           03_datos/intermedios/rev_matriculas.parquet (r00)
           03_datos/intermedios/rev_trayectorias_<nivel>.parquet (r01)
           03_datos/intermedios/rev_pred_holdout_<nivel>.parquet (r03)
           04_resultados/r02_desbalance_<nivel>.json
Salida   : 04_resultados/r21_etiqueta_convencional_<nivel>.json
Log      : 04_resultados/logs/r21_etiqueta_convencional_<nivel>_<fecha>.log
Tiempo   : 20-30 min (dos ajustes del Random Forest y bootstrap).
USO      : python r21_etiqueta_convencional.py
           REV_RAPIDO=1 python r21_etiqueta_convencional.py   (prueba; cifras NO validas)
============================================================================
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import config_revision as C
from comun import (Cronometro, ajustar, banner, bootstrap_ic, bootstrap_pareado, cargar_pp,
                   guardar_json, leer_json, particion, pipeline, registro, topk)

COL_REF = "p_raw_RandomForest"
VARIANTES = {"conv_ausencia": "Absence at a semester cut-off",
             "conv_sin_egresados": "Absence at a semester cut-off, completions removed"}


def ruta_hold():
    return C.INTERIM / f"rev_pred_holdout_{C.NIVEL}.parquet"


def matriz_matricula(ids: np.ndarray) -> tuple[np.ndarray, pd.Series]:
    """M[i, s] = el estudiante i tiene matricula de pregrado en el semestre s (1..T*)."""
    mat = pd.read_parquet(C.MATRICULAS_PARQUET, columns=["id", "sem_idx", "nivel"])
    mat["nivel"] = mat["nivel"].astype(str)
    if C.NIVEL == "pregrado":
        mat = mat[mat["nivel"] == "PREGRADO"]
    pos = pd.Series(np.arange(len(ids)), index=ids)
    mat = mat[mat["id"].isin(pos.index)]
    M = np.zeros((len(ids), C.T_ESTRELLA + 4), dtype=bool)         # columnas 0..T*+3 (las ultimas, vacias)
    M[pos.loc[mat["id"].values].values, mat["sem_idx"].astype(int).values] = True
    return M, pos


def etiquetas_convencionales(df: pd.DataFrame, M: np.ndarray, pos: pd.Series, grad: pd.Series) -> dict:
    i = pos.loc[df["GUID_PERSONA"].values].values
    c = df["calendar_semester"].values.astype(int)
    if (c + 3 > C.T_ESTRELLA).any():
        sys.exit("[ERROR] hay registros fuera de la frontera de observacion (c + 3 > T*)")
    m1, m2, m3 = M[i, c + 1], M[i, c + 2], M[i, c + 3]
    a = (~m1 & ~m2) | (m1 & ~m2 & ~m3)
    g = grad.reindex(df["GUID_PERSONA"].values).values
    egreso_hasta = ~np.isnan(g) & (g <= c + 3)
    return {"conv_ausencia": a.astype(int), "conv_sin_egresados": (a & ~egreso_hasta).astype(int)}


def contaminacion(y_valida, y_conv) -> dict:
    pos = y_conv == 1
    return dict(positivos_convencionales=int(pos.sum()), positivos_validos=int((y_valida == 1).sum()),
                tasa_convencional=float(y_conv.mean()), tasa_valida=float(y_valida.mean()),
                pct_falsos_positivos=float((y_valida[pos] == 0).mean()) if pos.any() else None,
                pct_validos_perdidos=float((y_conv[y_valida == 1] == 0).mean()))


def main():
    C.asegurar_carpetas()
    dec = leer_json("r02_desbalance")
    cw = dec["class_weight"]
    banner(f"r21 · ENTRENAR CON LA ETIQUETA CONVENCIONAL, EVALUAR CON LA VALIDA (class_weight = {cw})")

    pp = cargar_pp()
    dev, hold, _ = particion(pp, H=2)
    tr = pd.read_parquet(C.tray_path(), columns=["GUID_PERSONA", "grad_semester"])
    grad = tr.set_index("GUID_PERSONA")["grad_semester"].astype(float)
    ids = pd.unique(pd.concat([dev["GUID_PERSONA"], hold["GUID_PERSONA"]]))
    with Cronometro("matriz de matricula"):
        M, pos = matriz_matricula(ids)
    lab_dev = etiquetas_convencionales(dev, M, pos, grad)
    lab_ho = etiquetas_convencionales(hold, M, pos, grad)
    y_dev, y_ho = dev["y_h2"].values.astype(int), hold["y_h2"].values.astype(int)
    if (y_dev[lab_dev["conv_ausencia"] == 0] == 1).any() or (y_ho[lab_ho["conv_ausencia"] == 0] == 1).any():
        print("  [aviso] hay positivos validos que la etiqueta convencional no marca; se reportan abajo")

    ref = pd.read_parquet(ruta_hold(), columns=["GUID_PERSONA", "landmark_t", COL_REF])
    h = hold[["GUID_PERSONA", "landmark_t"]].merge(ref, on=["GUID_PERSONA", "landmark_t"], how="left",
                                                   validate="one_to_one")
    ok = h[COL_REF].notna().values
    if not ok.all() and not C.RAPIDO:
        sys.exit("[ERROR] El hold-out de r01 no coincide con el de r03: corre r03 primero.")
    p_ref = h[COL_REF].values
    g = hold["GUID_PERSONA"].values

    out = dict(class_weight=cw, n_dev=int(len(dev)), n_hold=int(len(hold)), n_boot=C.N_BOOT,
               definiciones=VARIANTES, contaminacion={}, variantes={})
    out["referencia"] = dict(AUC_valida=float(roc_auc_score(y_ho[ok], p_ref[ok])),
                             PR_AUC_valida=float(average_precision_score(y_ho[ok], p_ref[ok])),
                             top10_valida=topk(y_ho[ok], p_ref[ok], 0.10),
                             p_media=float(p_ref[ok].mean()), tasa_valida=float(y_ho[ok].mean()))
    for nom in VARIANTES:
        out["contaminacion"][nom] = dict(desarrollo=contaminacion(y_dev, lab_dev[nom]),
                                         holdout=contaminacion(y_ho, lab_ho[nom]))
        cd = out["contaminacion"][nom]
        print(f"  {nom}: positivos convencionales que no son validos: desarrollo "
              f"{cd['desarrollo']['pct_falsos_positivos']:.1%}, hold-out {cd['holdout']['pct_falsos_positivos']:.1%} | "
              f"tasa conv {cd['desarrollo']['tasa_convencional']:.3f} vs valida {cd['desarrollo']['tasa_valida']:.3f}")

    spw_ref = (len(y_dev) - y_dev.sum()) / max(y_dev.sum(), 1)
    out["referencia"]["AUC_aparente"] = {n2: float(roc_auc_score(lab_ho[n2][ok], p_ref[ok])) for n2 in VARIANTES}
    for nom, etiq in VARIANTES.items():
        banner(f"  {nom}: {etiq}")
        yc = lab_dev[nom]
        spw = (len(yc) - yc.sum()) / max(yc.sum(), 1)
        with Cronometro(f"ajuste {nom}"):
            pipe = ajustar(pipeline("RandomForest", cw, spw), dev[C.FEATURES], yc, "RandomForest")
        p = pipe.predict_proba(hold[C.FEATURES])[:, 1]
        comp = bootstrap_pareado(y_ho[ok], p[ok], p_ref[ok], g[ok], n_boot=C.N_BOOT)
        ic = bootstrap_ic({"AUC_aparente": roc_auc_score}, lab_ho[nom][ok], p[ok], g[ok], n_boot=200)
        out["variantes"][nom] = dict(
            etiqueta=etiq, spw=float(spw),
            AUC_valida=comp["auc1"], AUC_referencia=comp["auc2"], dif_AUC=comp["dif"], dif_AUC_ic95=comp["dif_ic"],
            p_boot=comp["p_boot"], PR_AUC_valida=float(average_precision_score(y_ho[ok], p[ok])),
            top10_valida=topk(y_ho[ok], p[ok], 0.10),
            AUC_aparente=float(roc_auc_score(lab_ho[nom][ok], p[ok])), AUC_aparente_ic95=ic["AUC_aparente"],
            p_media=float(p[ok].mean()), tasa_valida=float(y_ho[ok].mean()),
            tasa_convencional_holdout=float(lab_ho[nom][ok].mean()))
        v = out["variantes"][nom]
        print(f"  con etiqueta valida: AUC {v['AUC_valida']:.4f} vs principal {v['AUC_referencia']:.4f} "
              f"(dif {v['dif_AUC']:+.4f}, IC {['%+.4f' % x for x in v['dif_AUC_ic95']]}) | top10 prec "
              f"{v['top10_valida']['precision']:.3f} rec {v['top10_valida']['recall']:.3f}")
        print(f"  aparente (etiqueta convencional): AUC {v['AUC_aparente']:.4f} | p media {v['p_media']:.3f} "
              f"vs tasa valida {v['tasa_valida']:.3f}")
    out["spw_referencia"] = float(spw_ref)
    out["nota"] = ("Mismas filas, predictores e hiperparametros que el modelo principal; solo cambia la etiqueta de "
                   "entrenamiento. Probabilidades sin calibrar (el AUC no depende de Platt).")
    guardar_json("r21_etiqueta_convencional", out)


if __name__ == "__main__":
    with registro("r21_etiqueta_convencional",
                  entradas=[C.pp_path(), C.MATRICULAS_PARQUET, C.tray_path(), ruta_hold(),
                            C.SALIDAS / f"r02_desbalance_{C.NIVEL}.json"]):
        main()
