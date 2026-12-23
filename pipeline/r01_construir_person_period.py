# -*- coding: utf-8 -*-
"""
r01_construir_person_period.py                    (Obs. 1, 9 del reporte)
============================================================================
Reconstruye la poblacion y el dataset persona-periodo con las correcciones
de la revision:

  1. POBLACION: solo pregrado (NIVEL_ACADEMICO de la primera matricula =
     Carrera Profesional), ingresantes 2020-2024. Las matriculas de posgrado
     posteriores NO cuentan como permanencia en pregrado.
     (REV_NIVEL=todos reproduce la poblacion anterior para sensibilidad.)
  2. DESENLACE "completion" (egreso): aparicion en egresado_*.csv del MISMO
     nivel con semestre de egreso >= semestre de ingreso. Se descartan los
     egresos previos al ingreso (grado anterior), que antes convertian en
     "graduado" a quien entraba a un posgrado.
  3. LICENSED: 1 solo si la licencia es "Licenciada" ("Licencia Denegada" y
     "Ley de Creacion" quedan en 0; el estado completo va en LICENSE_STATUS).
  4. DEPARTMENT: departamento del local (25 categorias, one-hot). Reemplaza a
     la variable que el paper llamaba MACROREGION y que en realidad era el
     departamento codificado como entero arbitrario.
  5. ENTRY_AGE: se deja con NaN; la imputacion por mediana se hace dentro del
     pipeline con datos de desarrollo (sin fuga).

Reutiliza src/student_semester_redesign.build_person_period (Algoritmo 1).

Salidas
  data/interim/rev_trayectorias.parquet
  data/interim/rev_person_period_<nivel>.parquet
  codigo/salidas/r01_poblacion_<nivel>.json

Tiempo estimado: 20-45 min (bucle por estudiante del Algoritmo 1).
USO:  python r01_construir_person_period.py          # pregrado (principal)
      REV_NIVEL=todos python r01_construir_person_period.py   # sensibilidad
============================================================================
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import config_revision as C
from comun import Cronometro, banner, guardar_json, norm_txt
from r00_diagnostico_poblacion import codificar_licencia

sys.path.insert(0, str(C.SRC_REPO))
from student_semester_redesign import Config, build_person_period  # noqa: E402

ESTATICAS = ["ENTRY_AGE", "COVID_COHORT", "IS_PRIVATE", "LICENSED",
             "DEPARTMENT", "FIELD_OF_STUDY"]


def _mapa_txt(s: pd.Series, vacio: str) -> pd.Series:
    vals = {v: (norm_txt(v) or vacio) for v in s.dropna().unique()}
    return s.map(vals).fillna(vacio)


def preparar(nivel: str):
    banner(f"r01 · POBLACION (nivel = {nivel})")
    mat = pd.read_parquet(C.MATRICULAS_PARQUET)
    prim = pd.read_parquet(C.COVARIABLES_PARQUET)
    eg = pd.read_parquet(C.EGRESOS_PARQUET)
    mat["nivel"] = mat["nivel"].astype(str)
    prim["nivel"] = prim["nivel"].astype(str)

    if nivel == "pregrado":
        mat = mat[mat["nivel"] == "PREGRADO"]
        prim = prim[prim["nivel"] == "PREGRADO"]
    # entrada = primer semestre observado (en el nivel elegido)
    entrada = mat.groupby("id")["sem_idx"].min().rename("entry_idx")
    cov = (prim.sort_values(["id", "sem_idx"]).drop_duplicates("id")
           .merge(entrada, left_on="id", right_index=True))
    cov["ingreso"] = pd.to_numeric(cov.get("ingreso"), errors="coerce")
    cov["cohort_year"] = 2020 + (cov["entry_idx"].astype(int) - 1) // 2
    n0 = len(cov)
    cov = cov[(cov["ingreso"] >= C.COHORTE_MIN) & (cov["ingreso"] <= C.COHORTE_MAX)
              & (cov["cohort_year"] <= C.COHORTE_MAX)].copy()
    print(f"  ingresantes {C.COHORTE_MIN}-{C.COHORTE_MAX}: {n0:,} -> {len(cov):,}")

    # ---------------- covariables ----------------
    out = pd.DataFrame({"GUID_PERSONA": cov["id"].values,
                        "entry_idx": cov["entry_idx"].astype(int).values,
                        "cohort_year": cov["cohort_year"].astype(int).values})
    g = cov["gestion"].map(lambda x: norm_txt(x)) if "gestion" in cov else pd.Series("", index=cov.index)
    out["IS_PRIVATE"] = g.str.contains("PRIV").astype(int).values
    estado, lic = codificar_licencia(cov["licencia"])
    out["LICENSE_STATUS"] = estado.values
    out["LICENSED"] = lic.values
    out["DEPARTMENT"] = _mapa_txt(cov["departamento"], "SIN_DATO").values \
        if "departamento" in cov else "SIN_DATO"
    out["FIELD_OF_STUDY"] = _mapa_txt(cov["area"], "SIN_INFORMACION").values \
        if "area" in cov else "SIN_INFORMACION"
    if nivel == "todos":
        out["ACADEMIC_LEVEL"] = cov["nivel"].values
    edad = pd.to_numeric(cov.get("edad"), errors="coerce")
    if "nacimiento" in cov:
        alt = out["cohort_year"].values - pd.to_numeric(cov["nacimiento"], errors="coerce").values
        edad = edad.fillna(pd.Series(alt, index=edad.index))
    edad = edad.where((edad >= 14) & (edad <= 80))
    out["ENTRY_AGE"] = edad.values                     # NaN se imputa en el pipeline
    out["COVID_COHORT"] = out["cohort_year"].isin([2020, 2021]).astype(int)
    # atributos auditables (no predictores)
    if "institucion" in cov:
        out["AUD_INSTITUCION"] = cov["institucion"].astype(str).values
    if "sexo" in cov:
        out["AUD_SEXO"] = _mapa_txt(cov["sexo"], "SIN_DATO").values
    if "discapacidad" in cov:
        t = _mapa_txt(cov["discapacidad"], "")
        out["AUD_DISCAPACIDAD"] = (~t.isin(["", "NO", "NAN", "NONE", "0"])).astype(int).values
    if "nacionalidad" in cov:
        t = _mapa_txt(cov["nacionalidad"], "")
        out["AUD_EXTRANJERO"] = ((t != "") & ~t.str.contains("PERU")).astype(int).values
    ea = out["ENTRY_AGE"]
    out["AUD_EDAD_GRUPO"] = np.select([ea <= 20, (ea > 20) & (ea <= 25), ea > 25],
                                      ["<=20", "21-25", "26+"], default="SIN_DATO")

    # ---------------- egresos (completion) ----------------
    eg = eg.dropna(subset=["grad_idx"])
    if nivel == "pregrado":
        eg = eg[eg["nivel"] == "PREGRADO"]
    eg = eg.merge(out[["GUID_PERSONA", "entry_idx"]], left_on="id", right_on="GUID_PERSONA")
    previos = int((eg["grad_idx"] < eg["entry_idx"]).sum())
    eg = eg[(eg["grad_idx"] >= eg["entry_idx"]) & (eg["grad_idx"] <= C.T_ESTRELLA)]
    grad = eg.groupby("GUID_PERSONA")["grad_idx"].min().astype(int).rename("grad_semester").reset_index()
    print(f"  egresos validos: {len(grad):,} | descartados por fecha previa al ingreso: {previos:,}")

    ids = set(out["GUID_PERSONA"])
    enr = mat[mat["id"].isin(ids)][["id", "sem_idx"]].rename(
        columns={"id": "GUID_PERSONA", "sem_idx": "semester"})
    enr["semester"] = enr["semester"].astype(int)
    return out, enr, grad, previos


def trayectorias(cov, enr, grad):
    """Una fila por estudiante con su desenlace (mismas reglas que el Alg. 1)."""
    agg = enr.groupby("GUID_PERSONA")["semester"].agg(["min", "max", "nunique"])
    agg.columns = ["entry_idx_obs", "last_idx", "n_enrolled"]
    t = cov.merge(agg, left_on="GUID_PERSONA", right_index=True, how="inner")
    t = t.merge(grad, on="GUID_PERSONA", how="left")
    # no matriculado en e+1 ni e+2 se cumple por definicion de e = max(S)
    drop = t["grad_semester"].isna() & (t["last_idx"] + C.VENTANA_NO_RETORNO <= C.T_ESTRELLA)
    t["outcome"] = np.select([t["grad_semester"].notna(), drop], ["completion", "dropout"],
                             default="censored")
    t["censor_reason"] = np.where(
        t["outcome"] != "censored", "",
        np.where(t["last_idx"] == C.T_ESTRELLA, "active_2025II", "insufficient_window"))
    return t


def resumen(t, pp, nivel, previos):
    from comun import a_json  # noqa
    r = {"nivel": nivel}
    r["n_estudiantes"] = len(t)
    r["n_dev"] = int((t["cohort_year"] != C.COHORTE_HOLDOUT).sum())
    r["n_hold"] = int((t["cohort_year"] == C.COHORTE_HOLDOUT).sum())
    r["por_cohorte"] = t["cohort_year"].value_counts().sort_index().to_dict()
    r["egresos_descartados_fecha_previa"] = previos
    for nom, sub in (("dev", t[t["cohort_year"] != C.COHORTE_HOLDOUT]),
                     ("hold", t[t["cohort_year"] == C.COHORTE_HOLDOUT]),
                     ("total", t)):
        oc = sub["outcome"].value_counts()
        clas = int(oc.get("dropout", 0) + oc.get("completion", 0))
        r[f"{nom}_dropout"] = int(oc.get("dropout", 0))
        r[f"{nom}_completion"] = int(oc.get("completion", 0))
        r[f"{nom}_censored"] = int(oc.get("censored", 0))
        r[f"{nom}_clasificables"] = clas
        r[f"{nom}_pct_dropout_clas"] = oc.get("dropout", 0) / max(clas, 1)
        r[f"{nom}_pct_censura"] = oc.get("censored", 0) / max(len(sub), 1)
    cen = t[t["outcome"] == "censored"]["censor_reason"].value_counts()
    r["censura_activos_2025II"] = int(cen.get("active_2025II", 0))
    r["censura_ventana_insuficiente"] = int(cen.get("insufficient_window", 0))
    # comparacion censurados vs clasificables (Tabla S3)
    cl = t["outcome"] != "censored"
    r["edad_media_censurados"] = float(t.loc[~cl, "ENTRY_AGE"].mean())
    r["edad_media_clasificables"] = float(t.loc[cl, "ENTRY_AGE"].mean())
    r["covid_censurados"] = float(t.loc[~cl, "COVID_COHORT"].mean())
    r["covid_clasificables"] = float(t.loc[cl, "COVID_COHORT"].mean())
    r["privada_censurados"] = float(t.loc[~cl, "IS_PRIVATE"].mean())
    r["privada_clasificables"] = float(t.loc[cl, "IS_PRIVATE"].mean())
    r["licenciada_censurados"] = float(t.loc[~cl, "LICENSED"].mean())
    r["licenciada_clasificables"] = float(t.loc[cl, "LICENSED"].mean())
    # faltantes de edad (estudiante y fila persona-periodo)
    r["edad_faltante_estudiantes"] = int(t["ENTRY_AGE"].isna().sum())
    r["edad_faltante_pct_estudiantes"] = float(t["ENTRY_AGE"].isna().mean())
    c2 = pp[pp["complete_h2"]]
    r["edad_faltante_filas_h2"] = int(c2["ENTRY_AGE"].isna().sum())
    r["edad_faltante_pct_filas_h2"] = float(c2["ENTRY_AGE"].isna().mean())
    # licencia, sector, phi
    r["licencia_estado"] = t["LICENSE_STATUS"].value_counts().to_dict()
    r["pct_licenciada"] = float(t["LICENSED"].mean())
    r["pct_privada"] = float(t["IS_PRIVATE"].mean())
    a, b = t["LICENSED"].astype(float), t["IS_PRIVATE"].astype(float)
    r["phi_licensed_private"] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None
    if "AUD_INSTITUCION" in t:
        inst = t.groupby("AUD_INSTITUCION")["IS_PRIVATE"].max()
        r["instituciones_total"] = int(len(inst))
        r["instituciones_privadas"] = int(inst.sum())
        r["instituciones_publicas"] = int((inst == 0).sum())
    # persona-periodo
    for H in (1, 2):
        c = pp[pp[f"complete_h{H}"]]
        dv, ho = c[c["cohort_year"] != C.COHORTE_HOLDOUT], c[c["cohort_year"] == C.COHORTE_HOLDOUT]
        r[f"pp_h{H}_dev_filas"], r[f"pp_h{H}_hold_filas"] = len(dv), len(ho)
        r[f"pp_h{H}_dev_tasa"] = float(dv[f"y_h{H}"].mean())
        r[f"pp_h{H}_hold_tasa"] = float(ho[f"y_h{H}"].mean())
        r[f"pp_h{H}_total_tasa"] = float(c[f"y_h{H}"].mean())
    c = pp[pp["complete_h2"] & (pp["cohort_year"] != C.COHORTE_HOLDOUT)]
    r["en_riesgo_por_landmark_dev"] = c.groupby("landmark_t").size().to_dict()
    r["prevalencia_h2_por_landmark_dev"] = c.groupby("landmark_t")["y_h2"].mean().round(4).to_dict()
    r["pp_filas_totales"] = len(pp)
    r["n_categorias_department"] = int(t["DEPARTMENT"].nunique())
    r["n_categorias_field"] = int(t["FIELD_OF_STUDY"].nunique())
    return r


def main():
    C.asegurar_carpetas()
    nivel = C.NIVEL
    cov, enr, grad, previos = preparar(nivel)
    t = trayectorias(cov, enr, grad)
    t.to_parquet(C.tray_path(nivel), index=False)

    banner("r01 · EXPANSION PERSONA-PERIODO (Algoritmo 1)")
    estat = ESTATICAS + (["ACADEMIC_LEVEL"] if nivel == "todos" else [])
    cfg = Config(static_covariates=tuple(estat), t_star=C.T_ESTRELLA,
                 max_landmark=C.T_MAX, confirm_semesters=C.VENTANA_NO_RETORNO)
    with Cronometro("build_person_period"):
        pp = build_person_period(enr, grad, cov[["GUID_PERSONA"] + estat], cfg)
    aud = [c for c in cov.columns if c.startswith("AUD_")] + ["LICENSE_STATUS"]
    pp = pp.merge(cov[["GUID_PERSONA"] + aud], on="GUID_PERSONA", how="left")
    pp["cohort_year"] = pp["cohort_year"].astype(int)
    pp = pp[pp["cohort_year"].between(C.COHORTE_MIN, C.COHORTE_MAX)]

    # Frontera de censura UNIFORME (independiente del desenlace).
    # build_person_period marca como completa una fila cercana al cierre si el
    # estudiante egresó o ya salió en c, pero la descarta si salió en c+1 (sin
    # poder confirmar los dos semestres de no retorno). Eso selecciona por el
    # desenlace y baja la tasa de positivos en los últimos semestres observables.
    # Regla: (i, t) es completa solo si c + H - 1 + w <= T*, para todo estudiante.
    frontera = {}
    for H in cfg.horizons:
        lim = C.T_ESTRELLA - C.VENTANA_NO_RETORNO - H + 1
        fuera = pp[f"complete_h{H}"] & (pp["calendar_semester"] > lim)
        dev_f = fuera & (pp["cohort_year"] != C.COHORTE_HOLDOUT)
        frontera[H] = dict(ultimo_semestre_calendario=int(lim), filas_excluidas=int(fuera.sum()),
                           filas_excluidas_dev=int(dev_f.sum()),
                           tasa_excluidas=float(pp.loc[fuera, f"y_h{H}"].mean()) if fuera.any() else None)
        pp.loc[fuera, f"complete_h{H}"] = False
        pp.loc[fuera, f"y_h{H}"] = np.nan
        print(f"  frontera H={H}: c <= {lim}; se excluyen {fuera.sum():,} filas "
              f"(tasa de positivos en ellas {frontera[H]['tasa_excluidas']})")

    pp.to_parquet(C.pp_path(nivel), index=False)
    print(f"  -> {C.pp_path(nivel)}  ({len(pp):,} filas)")

    r = resumen(t, pp, nivel, previos)
    r["frontera"] = {f"h{H}": v for H, v in frontera.items()}
    guardar_json("r01_poblacion", r)
    print(f"\n  estudiantes: {r['n_estudiantes']:,} | dev {r['n_dev']:,} | hold {r['n_hold']:,}")
    print(f"  filas H2 dev/hold: {r['pp_h2_dev_filas']:,} / {r['pp_h2_hold_filas']:,}")
    print(f"  tasa H2 dev/hold: {r['pp_h2_dev_tasa']:.3f} / {r['pp_h2_hold_tasa']:.3f}")
    print(f"  % licenciada: {r['pct_licenciada']:.3f} | phi(LICENSED, IS_PRIVATE) = {r['phi_licensed_private']}")


if __name__ == "__main__":
    main()
