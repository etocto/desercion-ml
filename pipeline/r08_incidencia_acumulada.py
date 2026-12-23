# -*- coding: utf-8 -*-
"""
r08_incidencia_acumulada.py                          (Obs. 4 del reporte)
============================================================================
Reemplaza la Figura 4 (Kaplan-Meier) de la version anterior, que mezclaba
el censo completo (incluidos ingresantes previos a 2020, con truncamiento
por la izquierda) y daba ~70 % de "desercion" al semestre 2.

Aqui: incidencia acumulada (Aalen-Johansen, tiempo discreto) con eventos
COMPETITIVOS abandono y egreso, sobre la poblacion analitica
(ingresantes 2020-2024 del nivel elegido), con tiempo = semestres desde el
ingreso, por sector y global. IC por bootstrap de estudiantes.

Definiciones de tiempo (en semestres calendario desde el ingreso, t = 1..):
  abandono  : t = ultimo semestre matriculado - ingreso + 1
  egreso    : t = semestre de egreso - ingreso + 1
  censura   : t = ultimo semestre observado sin desenlace

Salidas: codigo/salidas/r08_cif.json, figuras/fig_cif.png
Tiempo estimado: < 5 min.
USO:  python r08_incidencia_acumulada.py
============================================================================
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config_revision as C  # noqa: E402
from comun import banner, guardar_json  # noqa: E402

N_BOOT_CIF = 200
T_MAX_CIF = 10


def tiempos(tr: pd.DataFrame) -> pd.DataFrame:
    e0 = tr["entry_idx"].astype(int)
    t = np.where(tr["outcome"] == "completion", tr["grad_semester"] - e0 + 1,
                 tr["last_idx"] - e0 + 1)
    ev = tr["outcome"].map({"dropout": 1, "completion": 2, "censored": 0}).values
    return pd.DataFrame({"t": t.astype(int), "ev": ev, "IS_PRIVATE": tr["IS_PRIVATE"].values})


def aalen_johansen(t, ev, tmax=T_MAX_CIF):
    """CIF discreta para eventos 1 y 2. Devuelve matriz (tmax, 2)."""
    t, ev = np.asarray(t), np.asarray(ev)
    S, cif = 1.0, np.zeros((tmax, 2))
    acum = np.zeros(2)
    for k in range(1, tmax + 1):
        n = (t >= k).sum()
        if n == 0:
            cif[k - 1] = acum
            continue
        d1, d2 = ((t == k) & (ev == 1)).sum(), ((t == k) & (ev == 2)).sum()
        acum = acum + S * np.array([d1, d2]) / n
        S *= 1 - (d1 + d2) / n
        cif[k - 1] = acum
    return cif


def con_ic(d, rng):
    base = aalen_johansen(d["t"], d["ev"])
    boots = np.stack([aalen_johansen(*(d.iloc[rng.integers(0, len(d), len(d))][["t", "ev"]].T.values))
                      for _ in range(N_BOOT_CIF)])
    return base, np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)


def main():
    C.asegurar_carpetas()
    banner("r08 · INCIDENCIA ACUMULADA CON EVENTOS COMPETITIVOS")
    tr = pd.read_parquet(C.tray_path())
    d = tiempos(tr)
    rng = np.random.default_rng(C.SEMILLA)
    out, curvas = {"n": len(d), "eventos": d["ev"].value_counts().to_dict()}, {}
    for etiqueta, sub in (("Overall", d), ("Public", d[d["IS_PRIVATE"] == 0]),
                          ("Private", d[d["IS_PRIVATE"] == 1])):
        base, lo, hi = con_ic(sub.reset_index(drop=True), rng)
        curvas[etiqueta] = (base, lo, hi)
        out[etiqueta] = [dict(t=k + 1, dropout=float(base[k, 0]), dropout_lo=float(lo[k, 0]),
                              dropout_hi=float(hi[k, 0]), completion=float(base[k, 1]),
                              completion_lo=float(lo[k, 1]), completion_hi=float(hi[k, 1]))
                         for k in range(T_MAX_CIF)]
        print(f"  {etiqueta:8s} CIF abandono t=2: {base[1,0]:.3f} | t=4: {base[3,0]:.3f} "
              f"| t=10: {base[-1,0]:.3f} ; egreso t=10: {base[-1,1]:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), dpi=300, sharey=False)
    colores = {"Public": "#2a78d6", "Private": "#eb6834"}  # paleta validada (CVD); igual en r12
    for j, (titulo, col) in enumerate((("(A) Dropout", 0), ("(B) Completion", 1))):
        ax = axes[j]
        for et in ("Public", "Private"):
            base, lo, hi = curvas[et]
            x = np.arange(1, T_MAX_CIF + 1)
            ax.step(x, base[:, col], where="post", color=colores[et], lw=1.6, label=et)
            ax.fill_between(x, lo[:, col], hi[:, col], step="post", color=colores[et], alpha=0.2)
        ax.set_title(titulo, loc="left", fontsize=10)
        ax.set_xlabel("Semesters since entry")
        ax.set_xticks(range(1, T_MAX_CIF + 1))
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Cumulative incidence")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    ruta = C.FIGURAS / "fig_cif.png"
    fig.savefig(ruta)
    print(f"  -> {ruta}")
    guardar_json("r08_cif", out)


if __name__ == "__main__":
    main()
