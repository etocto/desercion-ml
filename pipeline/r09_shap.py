# -*- coding: utf-8 -*-
"""
r09_shap.py                                         (Obs. 9 y 12 del reporte)
============================================================================
Interpretabilidad del modelo principal, regenerada desde la MISMA corrida que
las tablas (la Fig. 3b anterior venia de otra corrida y no coincidia con la
Tabla 12).

Se declara en el paper lo que antes faltaba (TRIPOD+AI):
  * conjunto: muestra del HOLD-OUT 2020, estratificada por landmark
  * escala: salida del Random Forest SIN calibrar (probabilidad cruda);
    Platt es monotona, no cambia el orden de importancias
  * agregacion: suma de |SHAP| de las columnas one-hot de cada variable

Ademas: importancia por permutacion (caida de AUC, 5 repeticiones) en la
misma muestra, como contraste robusto a la agregacion de one-hot.

Salidas: codigo/salidas/r09_shap.json, figuras/fig_shap.png
Tiempo estimado: 10-30 min.
USO:  python r09_shap.py
============================================================================
"""
from __future__ import annotations

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import config_revision as C  # noqa: E402
from comun import Cronometro, banner, cargar_pp, guardar_json, particion  # noqa: E402

N_MUESTRA = 30_000
N_PERM = 5
DESCRIPCION = {
    "ENTRY_AGE": "Entry age", "n_semesters_t": "Current enrolment count $n_i^{(t)}$",
    "FIELD_OF_STUDY": "Field of study", "DEPARTMENT": "Department",
    "COVID_COHORT": "COVID-19 cohort", "IS_PRIVATE": "Private university",
    "LICENSED": "SUNEDU-licensed", "gap_t": "Stop-out with return",
    "ACADEMIC_LEVEL": "Academic level",
}


def original_de(nombre_col: str) -> str:
    for f in C.FEATURES:
        if nombre_col == f or nombre_col.startswith(f + "_"):
            return f
    return nombre_col


def main():
    C.asegurar_carpetas()
    banner("r09 · SHAP E IMPORTANCIA POR PERMUTACION")
    pipe = joblib.load(C.INTERIM / f"rev_modelo_rf_{C.NIVEL}.joblib")
    pp = cargar_pp()
    _, hold, _ = particion(pp, H=2)
    del pp
    frac = min(1.0, N_MUESTRA / len(hold))
    m = (hold.groupby("landmark_t", group_keys=False)
         .apply(lambda s: s.sample(frac=frac, random_state=C.SEMILLA)))
    prep, rf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    X = np.asarray(prep.transform(m[C.FEATURES]), dtype=float)
    nombres = list(prep.get_feature_names_out())

    import shap
    with Cronometro("TreeExplainer"):
        sv = shap.TreeExplainer(rf).shap_values(X, check_additivity=False)
    sv = sv[1] if isinstance(sv, list) else np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    imp_col = np.abs(sv).mean(axis=0)
    agg = pd.Series(imp_col, index=[original_de(n) for n in nombres]).groupby(level=0).sum()
    agg = agg.sort_values(ascending=False)
    tabla = [dict(variable=v, descripcion=DESCRIPCION.get(v, v), shap=float(s),
                  pct=float(100 * s / agg.sum())) for v, s in agg.items()]
    for f in tabla:
        print(f"  {f['variable']:16s} {f['shap']:.4f}  {f['pct']:5.1f}%")

    # ---------------- permutacion (caida de AUC)
    y = m["y_h2"].values.astype(int)
    base = roc_auc_score(y, pipe.predict_proba(m[C.FEATURES])[:, 1])
    rng = np.random.default_rng(C.SEMILLA)
    perm = []
    for f in C.FEATURES:
        caidas = []
        for _ in range(N_PERM):
            mm = m[C.FEATURES].copy()
            mm[f] = rng.permutation(mm[f].values)
            caidas.append(base - roc_auc_score(y, pipe.predict_proba(mm)[:, 1]))
        perm.append(dict(variable=f, delta_auc=float(np.mean(caidas)), sd=float(np.std(caidas))))
    perm.sort(key=lambda r: -r["delta_auc"])

    # ---------------- figura
    fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=300)
    t = pd.DataFrame(tabla).iloc[::-1]
    ax.barh([d.replace("$n_i^{(t)}$", "n(t)") for d in t["descripcion"]], t["pct"], color="#1f4e79")
    for i, v in enumerate(t["pct"]):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=7)
    ax.set_xlabel("Share of total mean |SHAP| (%)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    ruta = C.FIGURAS / "fig_shap.png"
    fig.savefig(ruta)
    print(f"  -> {ruta}")
    guardar_json("r09_shap", dict(n_muestra=len(m), conjunto="hold-out 2020 (estratificado por landmark)",
                                  escala="probabilidad cruda del RF", tabla=tabla,
                                  permutacion=perm, auc_muestra=float(base)))


if __name__ == "__main__":
    main()
