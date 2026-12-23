# -*- coding: utf-8 -*-
"""
r16_asignacion_landmark.py                 (plan v4: obs. 3 de la revision v3)
============================================================================
No reentrena nada. Pregunta: con la banda global del 10 % y con el umbral
t*, ¿a que semestres desde el ingreso (landmarks) van las alertas? Y ¿que
pasa si la banda del 10 % se aplica DENTRO de cada landmark, como haria un
servicio que recibe una lista al final de cada semestre?

Para cada landmark del hold-out 2020 (modelo principal calibrado):
  - registros, tasa de desercion observada
  - banda global top 10 %: alertas, % del total de alertas, precision, recall
  - umbral t* (r03): alertas, precision, recall (= sensibilidad de la Tabla 7)
  - banda del 10 % dentro del landmark: alertas, precision, recall
Totales de los dos esquemas de banda (precision y recall globales) con IC 95 %
por bootstrap de estudiantes, y su diferencia pareada.

Entradas : 03_datos/intermedios/rev_pred_holdout_<nivel>.parquet (r03)
           04_resultados/r03_modelo_final_<nivel>.json (umbral t*)
Salida   : 04_resultados/r16_asignacion_landmark_<nivel>.json
Log      : 04_resultados/logs/r16_asignacion_landmark_<nivel>_<fecha>.log
Tiempo   : 2-5 min (bootstrap de 1000 replicas).
USO      : python r16_asignacion_landmark.py
============================================================================
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config_revision as C
from comun import banner, guardar_json, leer_json, registro, remuestreador

K = C.TOPK_EQUIDAD                     # 0.10
COL_P = "p_cal_RandomForest"


def ruta_hold():
    return C.INTERIM / f"rev_pred_holdout_{C.NIVEL}.parquet"


def marcar_global(p, k):
    n = max(1, int(round(k * len(p))))
    m = np.zeros(len(p), bool)
    m[np.argsort(-p, kind="stable")[:n]] = True
    return m


def marcar_por_grupo(p, grupo, k):
    m = np.zeros(len(p), bool)
    for g in np.unique(grupo):
        idx = np.flatnonzero(grupo == g)
        n = max(1, int(round(k * len(idx))))
        m[idx[np.argsort(-p[idx], kind="stable")[:n]]] = True
    return m


def resumen(y, m):
    tp = int((m & (y == 1)).sum())
    return dict(alertas=int(m.sum()), TP=tp, precision=tp / max(int(m.sum()), 1),
                recall=tp / max(int(y.sum()), 1))


def main():
    C.asegurar_carpetas()
    banner(f"r16 · ASIGNACION DE ALERTAS POR LANDMARK ({C.NIVEL})")
    h = pd.read_parquet(ruta_hold(), columns=["GUID_PERSONA", "landmark_t", "y_h2", COL_P])
    y = h["y_h2"].values.astype(int)
    p = h[COL_P].values.astype(float)
    t = h["landmark_t"].values.astype(int)
    umbral = float(leer_json("r03_modelo_final")["umbral"])
    print(f"  hold-out: {len(h):,} registros | umbral t* = {umbral:.4f}")

    m_glob = marcar_global(p, K)
    m_lm = marcar_por_grupo(p, t, K)
    m_tst = p >= umbral

    filas = []
    for lm in sorted(np.unique(t)):
        s = t == lm
        fila = dict(landmark_t=int(lm), registros=int(s.sum()), eventos=int(y[s].sum()),
                    tasa=float(y[s].mean()))
        for nom, m in (("banda_global", m_glob), ("umbral_t_estrella", m_tst), ("banda_por_landmark", m_lm)):
            r = resumen(y[s], m[s])
            r["pct_de_todas_las_alertas"] = r["alertas"] / max(int(m.sum()), 1)
            fila[nom] = r
        filas.append(fila)
        print(f"  t={lm}: n={fila['registros']:>8,} tasa={fila['tasa']:.3f} | global: alertas "
              f"{fila['banda_global']['alertas']:>7,} ({fila['banda_global']['pct_de_todas_las_alertas']:.1%}) "
              f"rec={fila['banda_global']['recall']:.3f} | por landmark: rec={fila['banda_por_landmark']['recall']:.3f} "
              f"prec={fila['banda_por_landmark']['precision']:.3f}")

    tot = {nom: resumen(y, m) for nom, m in (("banda_global", m_glob), ("banda_por_landmark", m_lm),
                                                ("umbral_t_estrella", m_tst))}
    # IC por bootstrap de estudiantes (las marcas se mantienen fijas: se remuestrean estudiantes)
    res, G = remuestreador(h["GUID_PERSONA"].values)
    rng = np.random.default_rng(C.SEMILLA)
    acum = {k: [] for k in ("prec_global", "rec_global", "prec_lm", "rec_lm", "dif_prec", "dif_rec")}
    for _ in range(C.N_BOOT):
        idx = res(rng)
        yy, a, b = y[idx], m_glob[idx], m_lm[idx]
        rg, rl = resumen(yy, a), resumen(yy, b)
        acum["prec_global"].append(rg["precision"]); acum["rec_global"].append(rg["recall"])
        acum["prec_lm"].append(rl["precision"]); acum["rec_lm"].append(rl["recall"])
        acum["dif_prec"].append(rl["precision"] - rg["precision"]); acum["dif_rec"].append(rl["recall"] - rg["recall"])
    ic = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in acum.items()}
    print(f"  TOTAL banda global : prec {tot['banda_global']['precision']:.3f} {ic['prec_global']} "
          f"rec {tot['banda_global']['recall']:.3f} {ic['rec_global']}")
    print(f"  TOTAL por landmark : prec {tot['banda_por_landmark']['precision']:.3f} {ic['prec_lm']} "
          f"rec {tot['banda_por_landmark']['recall']:.3f} {ic['rec_lm']}")
    print(f"  diferencia (por landmark - global): prec {ic['dif_prec']} rec {ic['dif_rec']}")

    guardar_json("r16_asignacion_landmark", dict(
        k=K, umbral_t_estrella=umbral, n_registros=int(len(h)), n_estudiantes=int(G), n_boot=C.N_BOOT,
        por_landmark=filas, totales=tot, ic95=ic,
        nota=("Banda global = 10 % de todos los registros del hold-out ordenados por riesgo calibrado. "
              "Banda por landmark = 10 % de los registros de cada landmark. El umbral t* reproduce la "
              "sensibilidad por landmark de la Tabla 7. IC por bootstrap de estudiantes con marcas fijas.")))


if __name__ == "__main__":
    with registro("r16_asignacion_landmark", entradas=[ruta_hold(), C.SALIDAS / f"r03_modelo_final_{C.NIVEL}.json"]):
        main()
