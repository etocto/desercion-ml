# -*- coding: utf-8 -*-
"""
r07_riesgo_discreto_cohorte.py                        (Obs. 3 del reporte)
============================================================================
Reemplaza la logistica a nivel trayectoria (Tabla 11 anterior), que se
estimaba SOLO con trayectorias "clasificables" (seleccion por el desenlace)
e incluia el conteo terminal de semestres (proxy del desenlace).

Modelo de riesgo discreto (person-period, Singer y Willett 2003):
    logit P(Y_h1 = 1 | en riesgo en t) =
        efectos fijos de landmark t + efectos de cohorte + covariables de ingreso
  * Y_h1 = la matricula en t es la ultima (abandono inmediatamente despues).
  * Filas con etiqueta completa (H=1); landmarks 1-4; cohortes 2020-2023
    (las cuatro tienen etiquetas completas en t = 1-4: soporte comun).
  * Errores estandar robustos por conglomerado de estudiante.
  * n_semesters_t NO entra (con efectos de landmark es casi colineal con t);
    gap_t si entra.
  * Especificacion principal: efectos de cohorte (referencia 2022).
    Alternativa: indicador COVID_COHORT (2020-2021 vs 2022-2023).

Aviso para el texto: la cohorte se confunde con el calendario (2020 en t=1
es 2020-I; 2022 en t=1 es 2022-I). Es una asociacion ajustada, no causal.

Salidas: codigo/salidas/r07_riesgo_discreto.json
Tiempo estimado: 5-20 min (submuestra por defecto de 500 000 estudiantes).
USO:  python r07_riesgo_discreto_cohorte.py
============================================================================
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config_revision as CFG   # no usar "C": choca con C() de las formulas
from comun import Cronometro, banner, cargar_pp, guardar_json

LANDMARKS = (1, 2, 3, 4)
COHORTES = (2020, 2021, 2022, 2023)
MAX_ESTUDIANTES = 500_000          # None = todos (mas lento; IC ya son estrechos)


def ajustar(formula, d):
    import statsmodels.formula.api as smf
    m = smf.logit(formula, data=d)
    try:
        return m.fit(disp=0, cov_type="cluster", cov_kwds={"groups": d["gid"].values},
                     maxiter=200)
    except Exception:
        return m.fit(disp=0, method="bfgs", maxiter=500, cov_type="cluster",
                     cov_kwds={"groups": d["gid"].values})


def tabla_or(res, terminos):
    ci = np.exp(res.conf_int())
    filas = []
    for t in terminos:
        if t in res.params.index:
            filas.append(dict(termino=t, OR=float(np.exp(res.params[t])),
                              lo=float(ci.loc[t, 0]), hi=float(ci.loc[t, 1]),
                              p=float(res.pvalues[t])))
    return filas


def main():
    CFG.asegurar_carpetas()
    banner("r07 · MODELO DE RIESGO DISCRETO (asociacion de cohorte)")
    cols = ["GUID_PERSONA", "cohort_year", "landmark_t", "y_h1", "complete_h1", "ENTRY_AGE",
            "IS_PRIVATE", "LICENSED", "gap_t", "FIELD_OF_STUDY", "DEPARTMENT", "COVID_COHORT"]
    pp = cargar_pp(columnas=cols)
    d = pp[pp["complete_h1"] & pp["landmark_t"].isin(LANDMARKS)
           & pp["cohort_year"].isin(COHORTES)].copy()
    del pp
    if MAX_ESTUDIANTES and d["GUID_PERSONA"].nunique() > MAX_ESTUDIANTES:
        ids = d["GUID_PERSONA"].drop_duplicates().sample(MAX_ESTUDIANTES, random_state=CFG.SEMILLA)
        d = d[d["GUID_PERSONA"].isin(set(ids))]
    d["y"] = d["y_h1"].astype(int)
    d["gid"] = pd.factorize(d["GUID_PERSONA"])[0]
    d["ENTRY_AGE"] = d["ENTRY_AGE"].fillna(d["ENTRY_AGE"].median())
    for c in ("FIELD_OF_STUDY", "DEPARTMENT"):
        vc = d[c].value_counts()
        d[c] = d[c].where(d[c].isin(vc[vc >= 200].index), "OTRAS")
    ref_dep = d["DEPARTMENT"].value_counts().index[0]
    ref_fld = d["FIELD_OF_STUDY"].value_counts().index[0]
    print(f"  filas {len(d):,} | estudiantes {d['gid'].nunique():,} | tasa {d['y'].mean():.4f}")
    print("  filas por cohorte x landmark:")
    print(d.pivot_table(index="cohort_year", columns="landmark_t", values="y", aggfunc="size"))

    base = (f"y ~ C(landmark_t) + ENTRY_AGE + IS_PRIVATE + LICENSED + gap_t"
            f" + C(FIELD_OF_STUDY, Treatment('{ref_fld}'))"
            f" + C(DEPARTMENT, Treatment('{ref_dep}'))")
    with Cronometro("modelo principal (cohortes)"):
        m1 = ajustar(base + " + C(cohort_year, Treatment(2022))", d)
    with Cronometro("modelo alternativo (COVID_COHORT)"):
        m2 = ajustar(base + " + COVID_COHORT", d)

    t_coh = [f"C(cohort_year, Treatment(2022))[T.{c}]" for c in (2020, 2021, 2023)]
    t_cov = ["ENTRY_AGE", "IS_PRIVATE", "LICENSED", "gap_t"] + \
            [f"C(landmark_t)[T.{t}]" for t in LANDMARKS[1:]]
    out = dict(
        n_filas=len(d), n_estudiantes=int(d["gid"].nunique()), tasa=float(d["y"].mean()),
        landmarks=list(LANDMARKS), cohortes=list(COHORTES), referencia_cohorte=2022,
        referencia_departamento=ref_dep, referencia_area=ref_fld,
        cohortes_or=tabla_or(m1, t_coh), covariables_or=tabla_or(m1, t_cov),
        covid_or=tabla_or(m2, ["COVID_COHORT"])[0], aic_principal=float(m1.aic),
        prevalencia_cohorte_landmark=d.pivot_table(index="cohort_year", columns="landmark_t",
                                                   values="y", aggfunc="mean").round(4).to_dict())
    for f in out["cohortes_or"] + [out["covid_or"]]:
        print(f"  {f['termino']:45s} OR={f['OR']:.3f} [{f['lo']:.3f}, {f['hi']:.3f}]")
    guardar_json("r07_riesgo_discreto", out)


if __name__ == "__main__":
    main()
