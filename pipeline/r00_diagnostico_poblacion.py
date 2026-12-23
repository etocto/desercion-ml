# -*- coding: utf-8 -*-
"""
r00_diagnostico_poblacion.py                      (Obs. 1 y 9 del reporte)
============================================================================
Lee UNA sola vez los CSV crudos de SUNEDU (matriculado_*.csv, egresado_*.csv),
guarda tablas intermedias compactas y produce el diagnostico de poblacion
que pide la observacion 1:

  * nivel academico de los ingresantes 2020-2024 (pregrado vs posgrado)
  * edad de ingreso por nivel
  * tiempo desde el ingreso hasta el egreso, por nivel
  * egresos FECHADOS ANTES del ingreso (grado previo -> falso "graduado")
  * valores crudos de licencia, gestion, departamento y area (para verificar
    las codificaciones; la version anterior marcaba "Licencia Denegada"
    como licenciada porque contiene "lic")

Salidas
  data/interim/rev_matriculas.parquet   largo: GUID x semestre x nivel
  data/interim/rev_covariables.parquet  1a matricula por GUID x nivel
  data/interim/rev_egresos.parquet      egresos con semestre y nivel
  codigo/salidas/r00_diagnostico.json   + csv de apoyo

Tiempo estimado: 10-25 min (lectura de ~6.6 GB de CSV). Correr una sola vez.
USO:  python r00_diagnostico_poblacion.py
============================================================================
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

import config_revision as C
from comun import (Cronometro, banner, canon_nivel, guardar_json, indice_periodo,
                   norm_id, norm_txt)

# Nombres candidatos de columnas (se acepta el primero que exista)
COLS_MATRIC = {
    "id": ["GUID_PERSONA", "IDENTIFICADOR_PERSONA"],
    "gestion": ["TIPO_GESTION"],
    "licencia": ["LICENCIA", "LICENCIADO", "ESTADO_LICENCIAMIENTO"],
    "departamento": ["DEPARTAMENTO_LOCAL", "DEPARTAMENTO_FILIAL"],
    "area": ["NOMBRE_GRUPO_1"],
    "nivel": ["NIVEL_ACADEMICO"],
    "edad": ["EDAD"],
    "nacimiento": ["ANIO_NACIMIENTO"],
    "ingreso": ["ANIO_PERIODO_INGRESO", "ANIO_INGRESO"],
    "institucion": ["CODIGO_INEI"],
    "institucion_nom": ["NOMBRE_ENTIDAD"],
    "tipo_entidad": ["TIPO_ENTIDAD"],
    "programa": ["CODIGO_SIU_PROGRAMA", "NOMBRE_PROGRAMA"],
    "sexo": ["SEXO"],
    "discapacidad": ["CERT_GRAVEDAD", "DISCAPACITADO"],
    "nacionalidad": ["NACIONALIDAD"],
}
COLS_EGRESO = {
    "id": ["IDENTIFICADOR_PERSONA", "GUID_PERSONA"],
    "nivel": ["NIVEL_ACADEMICO"],
    "periodo": ["PERIODO_EGRESO"],
    "fecha": ["FECHA_EGRESO"],
    "anio": ["ANIO"],
    "programa": ["CODIGO_SIU_PROGRAMA", "NOMBRE_PROGRAMA"],
    "institucion": ["CODIGO_INEI"],
}


# ------------------------------------------------------------------ lectura
def ubicar(patron: str) -> list[str]:
    for carpeta in C.CARPETAS_CRUDOS:
        hits = sorted(glob.glob(str(carpeta / patron)))
        if hits:
            return hits
    return []


def sep_enc(ruta: str):
    for enc in ("utf-8", "latin-1"):
        try:
            with open(ruta, "r", encoding=enc) as f:
                linea = f.readline()
            sep = max(["|", ";", "\t", ","], key=linea.count)
            cols = pd.read_csv(ruta, nrows=0, sep=sep, encoding=enc).columns.tolist()
            if len(cols) > 1:
                return sep, enc, cols
        except Exception:
            continue
    return "|", "latin-1", []


def mapear(cols: list[str], candidatos: dict) -> dict:
    normal = {norm_txt(c): c for c in cols}
    out = {}
    for k, opciones in candidatos.items():
        out[k] = next((normal[norm_txt(o)] for o in opciones if norm_txt(o) in normal), None)
    return out


def periodo_desde_nombre(nombre: str) -> float:
    return indice_periodo(os.path.basename(nombre).replace("matriculado_", ""))


def leer_matriculas():
    archivos = sorted((a for a in ubicar("matriculado_*.csv")
                       if not np.isnan(periodo_desde_nombre(a))), key=periodo_desde_nombre)
    if not archivos:
        sys.exit("[ERROR] No se encontraron matriculado_*.csv en " +
                 ", ".join(map(str, C.CARPETAS_CRUDOS)))
    print(f"  {len(archivos)} archivos matriculado_*: {os.path.dirname(archivos[0])}")
    sep, enc, cols0 = sep_enc(archivos[0])
    M = mapear(cols0, COLS_MATRIC)
    print("  mapeo de columnas:", M)
    faltan = [k for k in ("id", "nivel", "gestion", "licencia") if M[k] is None]
    if faltan:
        sys.exit(f"[ERROR] faltan columnas esenciales en matriculado: {faltan}")
    usar = set(v for v in M.values() if v)
    largo, primeros = [], None
    for ruta in archivos:
        s = int(periodo_desde_nombre(ruta))
        with Cronometro(os.path.basename(ruta)):
            df = pd.read_csv(ruta, sep=sep, encoding=enc, usecols=lambda c: c in usar,
                             dtype=str, on_bad_lines="skip", low_memory=True)
        ren = {v: k for k, v in M.items() if v}
        df = df.rename(columns=ren)
        df["id"] = norm_id(df["id"])
        df["sem_idx"] = np.int8(s)
        df["nivel_crudo"] = df["nivel"]
        df["nivel"] = df["nivel"].map({v: canon_nivel(v) for v in df["nivel"].unique()})
        largo.append(df[["id", "sem_idx", "nivel"]].drop_duplicates())
        df = df.drop_duplicates(["id", "nivel"], keep="first")
        primeros = df if primeros is None else pd.concat([primeros, df], ignore_index=True)
        primeros = primeros.drop_duplicates(["id", "nivel"], keep="first")  # 1a matricula por nivel
        print(f"    sem={s:2d} filas={len(df):>9,} pares id-nivel acumulados={len(primeros):>9,}")
    largo = pd.concat(largo, ignore_index=True)
    largo["id"] = largo["id"].astype("string[pyarrow]")
    largo["nivel"] = largo["nivel"].astype("category")
    return largo, primeros


def leer_egresos():
    archivos = ubicar("egresado_*.csv")
    if not archivos:
        print("  [aviso] no hay egresado_*.csv; no habra egresos")
        return pd.DataFrame(columns=["id", "nivel", "grad_idx"])
    sep, enc, cols0 = sep_enc(archivos[0])
    E = mapear(cols0, COLS_EGRESO)
    print("  mapeo de columnas egresado:", E)
    partes = []
    for ruta in archivos:
        df = pd.read_csv(ruta, sep=sep, encoding=enc,
                         usecols=[v for v in E.values() if v], dtype=str,
                         on_bad_lines="skip")
        df = df.rename(columns={v: k for k, v in E.items() if v})
        partes.append(df)
        print(f"    {os.path.basename(ruta)}: {len(df):,}")
    eg = pd.concat(partes, ignore_index=True)
    eg["id"] = norm_id(eg["id"])
    eg["nivel"] = eg["nivel"].map({v: canon_nivel(v) for v in eg["nivel"].unique()})
    if "periodo" in eg:
        g = eg["periodo"].map({v: indice_periodo(v) for v in eg["periodo"].unique()})
    else:
        g = pd.Series(np.nan, index=eg.index)
    if "fecha" in eg:                          # respaldo: mes de la fecha de egreso
        f = pd.to_datetime(eg["fecha"].str[:10], errors="coerce")
        g2 = (f.dt.year - 2020) * 2 + np.where(f.dt.month <= 7, 1, 2)
        g = g.fillna(pd.Series(g2, index=eg.index))
    eg["grad_idx"] = g
    return eg


# ---------------------------------------------------------- codificaciones
def es_pregrado(nivel: pd.Series) -> pd.Series:
    return nivel.astype(str) == "PREGRADO"


def codificar_licencia(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Devuelve (estado, LICENSED). Solo 'Licenciada' cuenta como licenciada.
    'Licencia Denegada' y 'Ley de Creacion' quedan en 0 y se conservan como
    categorias en LICENSE_STATUS."""
    t = s.map(norm_txt)
    estado = np.select(
        [t.str.contains("DENEG"), t.str.contains("CREACION"),
         t.str.startswith("LICENCIAD") | (t == "SI") | t.str.contains("OTORG")],
        ["DENEGADA", "LEY_CREACION", "LICENCIADA"], default="OTRO/SIN_DATO")
    return pd.Series(estado, index=s.index), pd.Series((estado == "LICENCIADA").astype(int), index=s.index)


# ------------------------------------------------------------------- main
def main():
    C.asegurar_carpetas()
    banner("r00 · LECTURA DE CSV CRUDOS")
    largo, primeros = leer_matriculas()
    eg = leer_egresos()

    banner("r00 · GUARDAR INTERMEDIOS")
    largo.to_parquet(C.MATRICULAS_PARQUET, index=False)
    primeros.to_parquet(C.COVARIABLES_PARQUET, index=False)
    eg.to_parquet(C.EGRESOS_PARQUET, index=False)
    print(f"  matriculas: {len(largo):,} filas | covariables: {len(primeros):,} | egresos: {len(eg):,}")

    banner("r00 · DIAGNOSTICO DE POBLACION")
    out = {}
    # primera matricula por estudiante (cualquier nivel) y su nivel
    cov = primeros.sort_values(["id", "sem_idx"]).drop_duplicates("id").copy()
    cov["ingreso"] = pd.to_numeric(cov.get("ingreso"), errors="coerce")
    ent = cov[(cov["ingreso"] >= C.COHORTE_MIN) & (cov["ingreso"] <= C.COHORTE_MAX)].copy()
    out["n_ingresantes_2020_2024_todos_niveles"] = len(ent)
    out["nivel_ingresantes"] = ent["nivel"].value_counts().to_dict()
    if "nivel_crudo" in ent:
        out["nivel_crudo_ingresantes"] = ent["nivel_crudo"].value_counts().head(20).to_dict()
    out["pct_pregrado"] = float(es_pregrado(ent["nivel"]).mean())
    ent["edad"] = pd.to_numeric(ent.get("edad"), errors="coerce")
    out["edad_por_nivel"] = (ent.groupby("nivel")["edad"]
                             .describe()[["count", "mean", "50%"]].round(2).to_dict("index"))

    # egreso relativo al ingreso, mismo nivel
    e = eg.dropna(subset=["grad_idx"]).merge(ent[["id", "nivel", "sem_idx"]], on=["id", "nivel"], how="inner")
    e["semestres_hasta_egreso"] = e["grad_idx"] - e["sem_idx"] + 1
    out["egresos_mismo_nivel"] = len(e)
    out["egresos_antes_del_ingreso_mismo_nivel"] = int((e["semestres_hasta_egreso"] < 1).sum())
    out["semestres_hasta_egreso_por_nivel"] = (
        e[e["semestres_hasta_egreso"] >= 1].groupby("nivel")["semestres_hasta_egreso"]
        .describe()[["count", "min", "25%", "50%", "75%"]].round(1).to_dict("index"))
    # egreso de OTRO nivel (p. ej. bachiller previo de un ingresante a maestria)
    e_otro = eg.merge(ent[["id", "nivel"]].rename(columns={"nivel": "nivel_ingreso"}), on="id")
    e_otro = e_otro[e_otro["nivel"] != e_otro["nivel_ingreso"]]
    out["ingresantes_con_egreso_de_otro_nivel"] = int(e_otro["id"].nunique())
    # pregrado: egresos en <= 8 semestres (inusual para carreras de 10)
    ep = e[es_pregrado(e["nivel"]) & (e["semestres_hasta_egreso"] >= 1)]
    out["pregrado_egreso_en_8_semestres_o_menos"] = int((ep["semestres_hasta_egreso"] <= 8).sum())

    # codificaciones
    if "licencia" in primeros:
        est, lic = codificar_licencia(primeros["licencia"])
        out["licencia_valores_crudos"] = primeros["licencia"].value_counts(dropna=False).head(20).to_dict()
        out["licencia_estado_nuevo"] = est.value_counts().to_dict()
        viejo = primeros["licencia"].astype(str).str.lower().apply(
            lambda x: int(any(t in x for t in ("lic", "si", "1", "habil", "otorg"))))
        out["licencia_discrepancias_viejo_vs_nuevo"] = int((viejo.values != lic.values).sum())
    for k in ("gestion", "tipo_entidad", "area", "departamento"):
        if k in primeros:
            out[f"valores_{k}"] = primeros[k].value_counts(dropna=False).head(40).to_dict()
    out["estudiantes_con_mas_de_un_nivel"] = int(largo.groupby("id")["nivel"].nunique().gt(1).sum())

    pd.DataFrame(out["nivel_ingresantes"].items(), columns=["nivel", "n"]).to_csv(
        C.SALIDAS / "r00_nivel_ingresantes.csv", index=False)
    guardar_json("r00_diagnostico", out)
    print("\nResumen:")
    print(f"  ingresantes 2020-2024 (todos los niveles): {out['n_ingresantes_2020_2024_todos_niveles']:,}")
    print(f"  % pregrado: {out['pct_pregrado']:.1%}")
    print(f"  egresos antes del ingreso (mismo nivel): {out['egresos_antes_del_ingreso_mismo_nivel']:,}")
    print(f"  ingresantes con egreso de otro nivel: {out['ingresantes_con_egreso_de_otro_nivel']:,}")


if __name__ == "__main__":
    main()
