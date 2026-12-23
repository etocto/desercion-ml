# -*- coding: utf-8 -*-
"""
v04_licencia_constante.py                  (plan v4: obs. 2, medicion de LICENSED)
============================================================================
No reentrena nada. Verifica si el estado de licencia que reportan los
archivos de matricula de SUNEDU es el vigente en cada semestre o el estado
final del licenciamiento. Usa los registros de primera matricula de cada
estudiante (rev_covariables, de r00), que provienen de los 12 archivos
semestrales (2020-I a 2025-II): si el estado fuera el vigente, una
universidad denegada en 2021 apareceria como licenciada o en tramite en los
archivos anteriores y como denegada despues.

Salida: numero de instituciones, cuantas cambian de estado entre archivos,
y estudiantes de pregrado del hold-out 2020 en universidades no licenciadas.

Entradas : 03_datos/intermedios/rev_covariables.parquet (r00)
           03_datos/intermedios/rev_pred_holdout_<nivel>.parquet (r03)
Salida   : 04_resultados/v04_licencia_constante_<nivel>.json
Tiempo   : segundos.
USO      : python v04_licencia_constante.py
============================================================================
"""
from __future__ import annotations

import pandas as pd

import config_revision as C
from comun import banner, guardar_json, registro
from r00_diagnostico_poblacion import codificar_licencia


def main():
    C.asegurar_carpetas()
    banner("v04 · ¿EL ESTADO DE LICENCIA CAMBIA ENTRE ARCHIVOS SEMESTRALES?")
    cov = pd.read_parquet(C.COVARIABLES_PARQUET, columns=["institucion", "licencia", "sem_idx"])
    estado, _ = codificar_licencia(cov["licencia"])
    cov = cov.assign(estado=estado.values)
    por_inst = cov.groupby("institucion").agg(estados=("estado", "nunique"), semestres=("sem_idx", "nunique"),
                                              estado=("estado", "first"))
    cambian = int((por_inst["estados"] > 1).sum())
    multi = por_inst[por_inst["semestres"] >= 2]
    h = pd.read_parquet(C.INTERIM / f"rev_pred_holdout_{C.NIVEL}.parquet", columns=["GUID_PERSONA", "LICENSED"])
    est_no_lic = int(h.loc[h["LICENSED"] == 0, "GUID_PERSONA"].nunique())
    out = dict(instituciones=int(len(por_inst)), instituciones_con_2_o_mas_semestres=int(len(multi)),
               instituciones_que_cambian_de_estado=cambian,
               semestres_cubiertos=sorted(int(s) for s in cov["sem_idx"].dropna().unique()),
               instituciones_por_estado=por_inst["estado"].value_counts().to_dict(),
               holdout_estudiantes=int(h["GUID_PERSONA"].nunique()),
               holdout_estudiantes_no_licenciada=est_no_lic,
               nota=("Si ninguna institucion cambia de estado entre los 12 archivos, el campo de licencia es el "
                     "estado final del licenciamiento y no el vigente en cada semestre."))
    print(f"  instituciones: {out['instituciones']} (con >= 2 semestres de ingreso: {len(multi)}) | "
          f"cambian de estado: {cambian}")
    print(f"  hold-out: {est_no_lic:,} de {out['holdout_estudiantes']:,} estudiantes en universidades no licenciadas")
    guardar_json("v04_licencia_constante", out)


if __name__ == "__main__":
    with registro("v04_licencia_constante", entradas=[C.COVARIABLES_PARQUET]):
        main()
