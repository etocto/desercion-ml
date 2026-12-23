"""
v01 · Verificación de trazabilidad (auditoría del 20-10-2026)
==============================================================
No reentrena nada. Lee los intermedios ya generados por r00-r12 y deja en
salidas/v01_trazabilidad_<nivel>.json las cifras que el manuscrito necesita
para que el flujo de participantes y las unidades cuadren:

  * Flujo de participantes: definición de r00 (primera matrícula en cualquier
    nivel) frente a la de r01 (primera matrícula de pregrado + año de ingreso
    registrado + cohorte observada <= 2024), con la descomposición de la
    diferencia.
  * Desertores del hold-out: trayectorias con desenlace "dropout" frente a
    estudiantes con al menos un registro positivo (H = 2) y número de registros
    positivos; motivo de la diferencia (salida después del landmark 8).
  * Licencias: estudiantes de la población cuyo LICENSED cambia con la
    codificación corregida.
  * Registros del hold-out sin grupo de edad (excluidos de la comparación por
    edad en la auditoría de equidad).

Tiempo: menos de un minuto (solo lectura de parquet).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config_revision as C
from comun import banner, guardar_json


def flujo_pregrado() -> dict:
    cov = pd.read_parquet(C.COVARIABLES_PARQUET, columns=["id", "nivel", "sem_idx", "ingreso"])
    cov["sem_idx"] = cov["sem_idx"].astype(int)
    cov["nivel"] = cov["nivel"].astype(str)
    cov["ingreso"] = pd.to_numeric(cov["ingreso"], errors="coerce")
    # r00: primera matrícula del estudiante en cualquier nivel
    prim_any = cov.sort_values(["id", "sem_idx"]).drop_duplicates("id")
    r00 = prim_any[(prim_any["ingreso"] >= C.COHORTE_MIN) & (prim_any["ingreso"] <= C.COHORTE_MAX)]
    a = set(r00.loc[r00["nivel"] == "PREGRADO", "id"])
    # r01: población final (trayectorias de pregrado)
    tr = pd.read_parquet(str(C.INTERIM / "rev_trayectorias_pregrado.parquet"), columns=["GUID_PERSONA"])
    b = set(tr["GUID_PERSONA"])
    # motivos de A - B
    pre = cov[cov["nivel"] == "PREGRADO"].sort_values(["id", "sem_idx"]).drop_duplicates("id").set_index("id")
    solo_a = pd.Index(sorted(a - b))
    sub = pre.reindex(solo_a)
    cohorte = 2020 + (sub["sem_idx"] - 1) // 2
    motivo_a = np.where(cohorte > C.COHORTE_MAX, "first undergraduate enrolment in 2025",
                        np.where((sub["ingreso"] < C.COHORTE_MIN) | (sub["ingreso"] > C.COHORTE_MAX),
                                 "recorded entry year of the undergraduate record outside 2020-2024",
                                 "other"))
    # motivos de B - A
    solo_b = pd.Index(sorted(b - a))
    sub_b = prim_any.set_index("id").reindex(solo_b)
    motivo_b = np.where(sub_b["nivel"] != "PREGRADO", "first enrolment at another level",
                        np.where((sub_b["ingreso"] < C.COHORTE_MIN) | (sub_b["ingreso"] > C.COHORTE_MAX),
                                 "recorded entry year of the first record outside 2020-2024", "other"))
    return dict(r00_todos_niveles=int(len(r00)), r00_pregrado=len(a), r01_poblacion=len(b),
                solo_r00=int(len(solo_a)), solo_r01=int(len(solo_b)),
                motivos_solo_r00=pd.Series(motivo_a).value_counts().to_dict(),
                motivos_solo_r01=pd.Series(motivo_b).value_counts().to_dict(),
                solo_r01_nivel_primera_matricula=sub_b["nivel"].astype(str).value_counts().astype(int).to_dict(),
                solo_r01_semestre_primera_matricula=sub_b["sem_idx"].astype(int).value_counts().sort_index()
                .astype(int).to_dict())


def flujo_todos() -> dict | None:
    f = C.INTERIM / "rev_trayectorias_todos.parquet"
    if not f.exists():
        return None
    cov = pd.read_parquet(C.COVARIABLES_PARQUET, columns=["id", "sem_idx", "ingreso"])
    cov["sem_idx"] = cov["sem_idx"].astype(int)
    cov["ingreso"] = pd.to_numeric(cov["ingreso"], errors="coerce")
    p = cov.sort_values(["id", "sem_idx"]).drop_duplicates("id")
    a = p[(p["ingreso"] >= C.COHORTE_MIN) & (p["ingreso"] <= C.COHORTE_MAX)]
    b = set(pd.read_parquet(f, columns=["GUID_PERSONA"])["GUID_PERSONA"])
    sa = a[~a["id"].isin(b)]
    return dict(r00_todos=int(len(a)), r01_todos=int(len(b)), solo_r00=int(len(sa)),
                solo_r00_primera_matricula_2025=int(((2020 + (sa["sem_idx"] - 1) // 2) > C.COHORTE_MAX).sum()),
                solo_r01=int(len(b - set(a["id"]))))


def desertores_holdout() -> dict:
    tr = pd.read_parquet(str(C.INTERIM / "rev_trayectorias_pregrado.parquet"),
                         columns=["GUID_PERSONA", "cohort_year", "outcome", "entry_idx", "last_idx"])
    h = tr[tr["cohort_year"] == 2020]
    d = h[h["outcome"] == "dropout"].copy()
    pp = pd.read_parquet(C.pp_path("pregrado"), columns=["GUID_PERSONA", "cohort_year", "landmark_t",
                                                          "y_h2", "complete_h2"])
    pp = pp[(pp["cohort_year"] == 2020) & pp["complete_h2"]]
    pos = pp[pp["y_h2"] == 1]
    con_pos = set(pos["GUID_PERSONA"])
    d["con_registro_positivo"] = d["GUID_PERSONA"].isin(con_pos)
    d["semestre_ultima"] = d["last_idx"].astype(int) - d["entry_idx"].astype(int) + 1      # semestre calendario de la última matrícula
    sin = d[~d["con_registro_positivo"]]
    return dict(trayectorias_dropout=int(len(d)),
                estudiantes_con_registro_positivo=int(d["con_registro_positivo"].sum()),
                sin_registro_positivo=int(len(sin)),
                sin_registro_positivo_por_semestre_ultima=sin["semestre_ultima"].value_counts().sort_index()
                .astype(int).to_dict(),
                registros_positivos=int(len(pos)),
                registros_hold=int(len(pp)),
                registros_por_estudiante_positivo=pos.groupby("GUID_PERSONA").size().value_counts()
                .sort_index().astype(int).to_dict())


def licencias() -> dict:
    tr = pd.read_parquet(str(C.INTERIM / "rev_trayectorias_pregrado.parquet"), columns=["LICENSE_STATUS"])
    vc = tr["LICENSE_STATUS"].value_counts().astype(int).to_dict()
    # la codificación antigua marcaba 1 todo texto con "lic": cambia solo DENEGADA
    return dict(estado=vc, estudiantes_que_cambian=int(vc.get("DENEGADA", 0)))


def edad_faltante_holdout() -> dict:
    f = C.INTERIM / "rev_pred_holdout_pregrado.parquet"
    h = pd.read_parquet(f, columns=["AUD_EDAD_GRUPO"])
    g = h["AUD_EDAD_GRUPO"].astype(str)
    return dict(registros_hold=int(len(h)),
                sin_grupo_edad=int((~g.isin(["<=20", "21-25", "26+"])).sum()),
                valores=g.value_counts().astype(int).to_dict())


def main():
    banner("v01 · TRAZABILIDAD")
    out = dict(flujo_pregrado=flujo_pregrado(), flujo_todos=flujo_todos(),
               desertores_holdout=desertores_holdout(), licencias=licencias(),
               edad_faltante_holdout=edad_faltante_holdout())
    import json
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    guardar_json("v01_trazabilidad", out)


if __name__ == "__main__":
    main()
