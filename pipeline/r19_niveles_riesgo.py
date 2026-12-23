# -*- coding: utf-8 -*-
"""
r19_niveles_riesgo.py                      (plan v4: revisor externo, impacto)
============================================================================
No reentrena nada. Traduce el ranking del modelo principal (hold-out 2020,
probabilidad calibrada) a lo que ve un servicio de tutoria:

1. Niveles de riesgo por el ranking global de registros:
   muy alto (top 5 %), alto (5-10 %), moderado (10-20 %), resto (80 %).
   Por nivel: registros, estudiantes distintos, desertores observados,
   tasa observada (precision del nivel), recall acumulado, alertas por
   1,000 estudiantes de la cohorte. Global y por sector.
2. Matriz de confusion (TP, FP, FN, TN) en los cortes top 5 %, 10 %, 20 %
   y en el umbral t* de r03. En lugar de kappa de Cohen, que depende de la
   prevalencia y no se recomienda para clasificadores con desenlace raro
   (Delgado y Tibau, 2019), se reportan precision, recall, especificidad,
   lift y numero de contactos por desertor alcanzado (1/precision).
3. Figura: tasa observada y alertas por 1,000 estudiantes por nivel y sector.

Entradas : 03_datos/intermedios/rev_pred_holdout_<nivel>.parquet (r03)
           04_resultados/r03_modelo_final_<nivel>.json (umbral t*)
Salidas  : 04_resultados/r19_niveles_riesgo_<nivel>.json
           04_resultados/figuras_<nivel>/fig_niveles_riesgo.png
Log      : 04_resultados/logs/r19_niveles_riesgo_<nivel>_<fecha>.log
Tiempo   : < 1 min.
USO      : python r19_niveles_riesgo.py
============================================================================
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config_revision as C  # noqa: E402
from comun import banner, guardar_json, leer_json, registro  # noqa: E402

COL_P = "p_cal_RandomForest"
NIVELES = [("Very high (top 5%)", 0.00, 0.05), ("High (5-10%)", 0.05, 0.10),
           ("Moderate (10-20%)", 0.10, 0.20), ("Rest (80%)", 0.20, 1.00)]


def ruta_hold():
    return C.INTERIM / f"rev_pred_holdout_{C.NIVEL}.parquet"


def confusion(y, m):
    tp = int((m & (y == 1)).sum()); fp = int((m & (y == 0)).sum())
    fn = int((~m & (y == 1)).sum()); tn = int((~m & (y == 0)).sum())
    prec = tp / max(tp + fp, 1)
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, alertas=tp + fp, precision=prec,
                recall=tp / max(tp + fn, 1), especificidad=tn / max(tn + fp, 1),
                lift=prec / max(y.mean(), 1e-12), contactos_por_desertor=(1 / prec) if prec > 0 else None)


def tabla_niveles(d, n_est_total):
    filas, acum_tp = [], 0
    tot_ev = int(d["y"].sum())
    for nom, lo, hi in NIVELES:
        s = d[(d["rango"] >= lo) & (d["rango"] < hi)]
        tp = int(s["y"].sum()); acum_tp += tp
        filas.append(dict(nivel=nom, registros=int(len(s)), estudiantes=int(s["GUID_PERSONA"].nunique()),
                          desertores=tp, tasa_observada=float(s["y"].mean()) if len(s) else None,
                          recall_acumulado=acum_tp / max(tot_ev, 1),
                          pct_registros=len(s) / max(len(d), 1),
                          alertas_por_1000_estudiantes=1000 * len(s) / max(n_est_total, 1)))
    return filas


def figura(res, ruta):
    """(A) tasa observada por nivel; (B) % de los registros de cada sector en los tres niveles altos."""
    fig, ejes = plt.subplots(1, 2, figsize=(9, 3.4))
    ancho = 0.38
    for j, (sector, col) in enumerate((("Public", "#1f4e79"), ("Private", "#c55a11"))):
        f = res[sector]["niveles"]
        xa = np.arange(len(NIVELES)) + (j - 0.5) * ancho
        ejes[0].bar(xa, [r["tasa_observada"] or 0 for r in f], ancho, label=sector, color=col)
        altos = f[:3]
        xb = np.arange(3) + (j - 0.5) * ancho
        vals = [100 * r["pct_registros"] for r in altos]
        ejes[1].bar(xb, vals, ancho, label=sector, color=col)
        for x, v in zip(xb, vals):
            ejes[1].text(x, v + 0.2, f"{v:.1f}" if v >= 0.1 else f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ejes[0].set_xticks(np.arange(len(NIVELES)))
    ejes[0].set_xticklabels([nm for nm, _, _ in NIVELES], fontsize=7, rotation=15)
    ejes[0].set_title("(A) Observed dropout rate by risk tier", fontsize=9)
    ejes[1].set_xticks(np.arange(3))
    ejes[1].set_xticklabels([nm for nm, _, _ in NIVELES[:3]], fontsize=7, rotation=15)
    ejes[1].set_title("(B) Share of the sector's records in each tier (%)", fontsize=9)
    for ax in ejes:
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    ejes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(ruta, dpi=300)
    plt.close(fig)


def main():
    C.asegurar_carpetas()
    banner(f"r19 · NIVELES DE RIESGO Y MATRIZ DE CONFUSION ({C.NIVEL})")
    h = pd.read_parquet(ruta_hold(), columns=["GUID_PERSONA", "IS_PRIVATE", "y_h2", COL_P])
    d = pd.DataFrame({"GUID_PERSONA": h["GUID_PERSONA"].values, "sector": h["IS_PRIVATE"].astype(int).values,
                      "y": h["y_h2"].astype(int).values, "p": h[COL_P].astype(float).values})
    orden = np.argsort(-d["p"].values, kind="stable")
    rango = np.empty(len(d)); rango[orden] = np.arange(len(d)) / len(d)    # 0 = mayor riesgo (ranking global)
    d["rango"] = rango
    umbral = float(leer_json("r03_modelo_final")["umbral"])
    y = d["y"].values
    out = dict(umbral_t_estrella=umbral, n_registros=int(len(d)), n_estudiantes=int(d["GUID_PERSONA"].nunique()))
    for nom, s in (("Global", d), ("Public", d[d["sector"] == 0]), ("Private", d[d["sector"] == 1])):
        ys = s["y"].values
        cortes = {f"top {int(k * 100)}%": confusion(ys, s["rango"].values < k) for k in C.TOPK}
        cortes["t*"] = confusion(ys, s["p"].values >= umbral)
        out[nom] = dict(registros=int(len(s)), estudiantes=int(s["GUID_PERSONA"].nunique()),
                        tasa_base=float(ys.mean()), niveles=tabla_niveles(s, s["GUID_PERSONA"].nunique()),
                        cortes=cortes)
        print(f"  {nom:8s} n={len(s):>9,} base={ys.mean():.3f}")
        for r in out[nom]["niveles"]:
            print(f"     {r['nivel']:20s} reg={r['registros']:>8,} tasa={r['tasa_observada'] or 0:.3f} "
                  f"recall acum={r['recall_acumulado']:.3f} por 1000 est={r['alertas_por_1000_estudiantes']:.0f}")
        for c, m in cortes.items():
            print(f"     {c:8s} TP={m['TP']:>7,} FP={m['FP']:>8,} FN={m['FN']:>7,} prec={m['precision']:.3f} "
                  f"rec={m['recall']:.3f} contactos/desertor={m['contactos_por_desertor'] or 0:.1f}")
    assert np.isclose(sum(r["registros"] for r in out["Global"]["niveles"]), len(y))
    ruta_fig = C.FIGURAS / "fig_niveles_riesgo.png"
    figura(out, ruta_fig)
    out["figura"] = ruta_fig.name
    out["nota"] = ("Niveles definidos por el ranking GLOBAL de registros (el mismo de la banda top 10 %); por eso "
                   "el reparto por sector refleja la asignacion real que recibiria cada sector.")
    guardar_json("r19_niveles_riesgo", out)


if __name__ == "__main__":
    with registro("r19_niveles_riesgo", entradas=[ruta_hold(), C.SALIDAS / f"r03_modelo_final_{C.NIVEL}.json"]):
        main()
