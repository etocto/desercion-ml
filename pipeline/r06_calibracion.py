# -*- coding: utf-8 -*-
"""
r06_calibracion.py                                    (Obs. 8 del reporte)
============================================================================
Calibracion del modelo principal donde importa para la intervencion:

  * Curva de confiabilidad con bins de IGUAL FRECUENCIA (y uniforme, para
    comparar con la version anterior).
  * ECE uniforme y por cuantiles.
  * Calibracion dentro de las bandas top-5/10/20 % (probabilidad media
    predicha frente a tasa observada).
  * Calibracion por landmark (ECE por cuantiles, calibracion en lo grande).
  * Sensibilidad: regresion isotonica ajustada en OOF de desarrollo y
    aplicada al hold-out (sin fuga).
  * Figura para el texto principal: fig_confiabilidad.png

Salidas: codigo/salidas/r06_calibracion.json, figuras/fig_confiabilidad.png
Tiempo estimado: < 5 min.
USO:  python r06_calibracion.py
============================================================================
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config_revision as C  # noqa: E402
from comun import (ajustar_isotonica, banner, ece_cuantiles, ece_uniforme,  # noqa: E402
                   guardar_json, leer_json, tabla_confiabilidad, topk)


def main():
    C.asegurar_carpetas()
    banner("r06 · CALIBRACION")
    r3 = leer_json("r03_modelo_final")
    nom = r3["principal"]
    df = pd.read_parquet(C.INTERIM / f"rev_pred_holdout_{C.NIVEL}.parquet")
    oof = pd.read_parquet(C.INTERIM / f"rev_oof_principal_{C.NIVEL}.parquet")
    y = df["y_h2"].values.astype(int)
    p_platt, p_raw = df[f"p_cal_{nom}"].values, df[f"p_raw_{nom}"].values
    iso = ajustar_isotonica(oof["oof"].values, oof["y"].values)
    p_iso = iso.predict(p_raw)

    out = {}
    for etiqueta, p in (("platt", p_platt), ("isotonica", p_iso), ("cruda", p_raw)):
        out[etiqueta] = dict(
            ECE=ece_uniforme(y, p), ECE_q=ece_cuantiles(y, p),
            confiabilidad_cuantiles=tabla_confiabilidad(y, p, 10, True),
            confiabilidad_uniforme=tabla_confiabilidad(y, p, 10, False),
            bandas=[topk(y, p, k) for k in C.TOPK])
        b10 = out[etiqueta]["bandas"][1]
        print(f"  {etiqueta:9s} ECE={out[etiqueta]['ECE']:.4f} ECE_q={out[etiqueta]['ECE_q']:.4f} "
              f"| top10%: predicha {b10['p_media_banda']:.3f} vs observada {b10['y_obs_banda']:.3f}")
    filas = []
    for t, sub in df.assign(_p=p_platt).groupby("landmark_t"):
        filas.append(dict(landmark_t=int(t), n=len(sub), y_obs=float(sub["y_h2"].mean()),
                          p_media=float(sub["_p"].mean()),
                          ECE=ece_uniforme(sub["y_h2"], sub["_p"]),
                          ECE_q=ece_cuantiles(sub["y_h2"], sub["_p"])))
    out["por_landmark"] = filas

    # ---------------- figura: confiabilidad por cuantiles (Platt e isotonica)
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=300)
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#888888", label="Perfect calibration")
    for etiqueta, color, marca in (("platt", "#1f4e79", "o"), ("isotonica", "#c55a11", "s")):
        tb = out[etiqueta]["confiabilidad_cuantiles"]
        ax.plot(tb["p_media"], tb["y_obs"], marker=marca, color=color, lw=1.5,
                label=f"{'Platt' if etiqueta == 'platt' else 'Isotonic'} "
                      f"(ECE$_q$ = {out[etiqueta]['ECE_q']:.3f})")
    ax.set_xlabel("Mean predicted probability (decile of risk)")
    ax.set_ylabel("Observed within-horizon dropout rate")
    lim = max(0.05, float(max(out["platt"]["confiabilidad_cuantiles"]["p_media"].max(),
                              out["platt"]["confiabilidad_cuantiles"]["y_obs"].max())) * 1.1)
    ax.set_xlim(0, min(1, lim)); ax.set_ylim(0, min(1, lim))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    ruta = C.FIGURAS / "fig_confiabilidad.png"
    fig.savefig(ruta)
    print(f"  -> {ruta}")
    guardar_json("r06_calibracion", out)


if __name__ == "__main__":
    main()
