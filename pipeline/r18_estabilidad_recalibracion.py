# -*- coding: utf-8 -*-
"""
r18_estabilidad_recalibracion.py           (plan v4: revisor externo, rigor)
============================================================================
No reentrena nada. Complementa r15 con incertidumbre: ¿cuanto cambian la
calibracion global (calibration-in-the-large) y la pendiente de calibracion
de una cohorte de prueba a otra en la validacion rolling-origin, y cuanto
estabiliza las cosas una recalibracion arrastrada desde la cohorte anterior?

Para cada cohorte de prueba k (2021-2024), con las probabilidades SIN
calibrar del modelo entrenado con las cohortes < k (r04):
  S0  sin recalibrar
  S5  recalibracion logistica ajustada en los landmarks 1-2 de la cohorte
      k-1 (predicciones de su propio origen) y aplicada a la cohorte k
      (k = 2022-2024; es el esquema "hacia adelante" de r15)
Metricas, en todos los landmarks y solo en los landmarks 1-2 (comparables
entre cohortes): O/E, intercepto de calibracion con offset
(calibration-in-the-large), pendiente de calibracion, con IC 95 % por
bootstrap de estudiantes. Variacion entre cohortes (DE de log O/E y de la
pendiente) como insumo para fijar umbrales de recalibracion (Davis et al.,
2019). Figura tipo forest plot.

Entradas : 03_datos/intermedios/rev_pred_rolling_<nivel>.parquet (r04)
Salidas  : 04_resultados/r18_estabilidad_recalibracion_<nivel>.json
           04_resultados/figuras_<nivel>/fig_recalibracion_estabilidad.png
Log      : 04_resultados/logs/r18_estabilidad_recalibracion_<nivel>_<fecha>.log
Tiempo   : 5-15 min (N_BOOT_R18 replicas por cohorte y esquema).
USO      : python r18_estabilidad_recalibracion.py
============================================================================
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config_revision as C  # noqa: E402
from comun import banner, guardar_json, registro, remuestreador  # noqa: E402

N_BOOT_R18 = 100 if C.RAPIDO else 500
EPS = 1e-6
LM_AJUSTE = (1, 2)


def ruta_rolling():
    return C.INTERIM / f"rev_pred_rolling_{C.NIVEL}.parquet"


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def expit(z):
    return 1 / (1 + np.exp(-z))


def logistica(y, z, iters=25):
    """Intercepto y pendiente de logit(P(y=1)) = a + b z (Newton-Raphson)."""
    a, b = 0.0, 1.0
    for _ in range(iters):
        q = expit(a + b * z)
        w = q * (1 - q)
        g = np.array([np.sum(y - q), np.sum((y - q) * z)])
        Hm = np.array([[np.sum(w), np.sum(w * z)], [np.sum(w * z), np.sum(w * z * z)]])
        paso = np.linalg.solve(Hm, g)
        a, b = a + paso[0], b + paso[1]
        if np.max(np.abs(paso)) < 1e-8:
            break
    return float(a), float(b)


def citl(y, z, iters=25):
    """Calibration-in-the-large: intercepto con z como offset (pendiente fija en 1)."""
    d = 0.0
    for _ in range(iters):
        q = expit(z + d)
        paso = np.sum(y - q) / np.sum(q * (1 - q))
        d += paso
        if abs(paso) < 1e-10:
            break
    return float(d)


def metricas(y, p):
    z = logit(p)
    a, b = logistica(y, z)
    return dict(N=int(len(y)), OE=float(y.mean() / p.mean()), citl=citl(y, z), cal_intercepto=a, cal_pendiente=b)


def con_ic(y, p, grupos, semilla):
    base = metricas(y, p)
    res, _ = remuestreador(grupos)
    rng = np.random.default_rng(semilla)
    acum = {k: [] for k in ("OE", "citl", "cal_pendiente")}
    for _ in range(N_BOOT_R18):
        idx = res(rng)
        m = metricas(y[idx], p[idx])
        for k in acum:
            acum[k].append(m[k])
    for k, v in acum.items():
        base[f"{k}_ic95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return base


def figura(filas, ruta):
    fig, ejes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    etiquetas, ypos = [], []
    for j, f in enumerate(filas):
        etiquetas.append(f"{f['test']} · not recalibrated" if f["esquema"] == "S0"
                         else f"{f['test']} · recalibrated on {f['test'] - 1}")
        ypos.append(-j)
    for ax, clave, ref, titulo in ((ejes[0], "citl", 0.0, "Calibration-in-the-large (logit scale)"),
                                   (ejes[1], "cal_pendiente", 1.0, "Calibration slope")):
        for j, f in enumerate(filas):
            lo, hi = f[f"{clave}_ic95"]
            col = "#1f4e79" if f["esquema"] == "S0" else "#c55a11"
            ax.errorbar(f[clave], -j, xerr=[[f[clave] - lo], [hi - f[clave]]], fmt="o", color=col, ms=4, capsize=2)
        ax.axvline(ref, color="grey", lw=0.8, ls="--")
        ax.set_title(titulo, fontsize=9)
        ax.set_xlabel("Estimate with 95% CI (landmarks 1-2)", fontsize=8)
        ax.tick_params(labelsize=8)
    ejes[0].set_yticks(ypos)
    ejes[0].set_yticklabels(etiquetas, fontsize=7)
    fig.tight_layout()
    fig.savefig(ruta, dpi=300)
    plt.close(fig)


def main():
    C.asegurar_carpetas()
    banner(f"r18 · ESTABILIDAD DE LA CALIBRACION ENTRE COHORTES ({C.NIVEL})")
    ro = pd.read_parquet(ruta_rolling(), columns=["GUID_PERSONA", "test", "landmark_t", "y", "p"])
    ro["y"] = ro["y"].astype(int)
    filas = []
    for k in sorted(ro["test"].unique()):
        d = ro[ro["test"] == k]
        esquemas = {"S0": d["p"].values}
        previa = ro[(ro["test"] == k - 1) & ro["landmark_t"].isin(LM_AJUSTE)]
        if len(previa) and previa["y"].nunique() == 2:
            a5, b5 = logistica(previa["y"].values.astype(float), logit(previa["p"].values))
            esquemas["S5"] = expit(a5 + b5 * logit(d["p"].values))
        for nom, p in esquemas.items():
            for lms, m in (("all landmarks", np.ones(len(d), bool)),
                           ("landmarks 1-2", d["landmark_t"].isin(LM_AJUSTE).values)):
                if m.sum() == 0 or d["y"].values[m].min() == d["y"].values[m].max():
                    continue
                r = con_ic(d["y"].values[m].astype(float), p[m], d["GUID_PERSONA"].values[m], C.SEMILLA + int(k))
                r.update(test=int(k), esquema=nom, landmarks=lms)
                filas.append(r)
                print(f"  {k} {nom} {lms:14s} O/E={r['OE']:.3f} {['%.3f' % v for v in r['OE_ic95']]} "
                      f"CITL={r['citl']:+.3f} pend={r['cal_pendiente']:.3f} {['%.3f' % v for v in r['cal_pendiente_ic95']]}")
    var = {}
    for nom in ("S0", "S5"):
        for lms in ("all landmarks", "landmarks 1-2"):
            sel = [f for f in filas if f["esquema"] == nom and f["landmarks"] == lms]
            if len(sel) >= 2:
                var[f"{nom} | {lms}"] = dict(
                    cohortes=[f["test"] for f in sel],
                    de_log_OE=float(np.std([np.log(f["OE"]) for f in sel], ddof=1)),
                    de_pendiente=float(np.std([f["cal_pendiente"] for f in sel], ddof=1)),
                    rango_OE=[float(min(f["OE"] for f in sel)), float(max(f["OE"] for f in sel))],
                    rango_pendiente=[float(min(f["cal_pendiente"] for f in sel)), float(max(f["cal_pendiente"] for f in sel))])
    ruta_fig = C.FIGURAS / "fig_recalibracion_estabilidad.png"
    figura([f for f in filas if f["landmarks"] == "landmarks 1-2"], ruta_fig)
    print(f"  figura: {ruta_fig}")
    guardar_json("r18_estabilidad_recalibracion", dict(
        n_boot=N_BOOT_R18, landmarks_ajuste=list(LM_AJUSTE), filas=filas, variacion_entre_cohortes=var,
        figura=str(ruta_fig.name),
        nota=("Probabilidades de partida sin calibrar (r04 no ajusta Platt por origen). CITL = intercepto con "
              "logit(p) como offset; pendiente e intercepto de la regresion logistica sobre logit(p). "
              "IC 95 % por bootstrap de estudiantes. S5 se ajusta con los landmarks 1-2 de la cohorte k-1.")))


if __name__ == "__main__":
    with registro("r18_estabilidad_recalibracion", entradas=[ruta_rolling()]):
        main()
