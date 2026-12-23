# -*- coding: utf-8 -*-
"""
r10_contaminacion_y_consistencia.py          (Obs. 9, 10, 17 del reporte)
============================================================================
A. Tabla de contaminacion de etiquetas por cortes semestrales, recalculada
   SOLO sobre las cohortes de desarrollo (2021-2024) de la poblacion
   analitica. (La tabla anterior incluia ingresantes previos a 2020 y todos
   los niveles, aunque el titulo decia "development cohorts 2021-2024".)
     - etiqueta "desercion" en el corte k: ingreso <= k-2, sin matricula en
       k-1 ni k (ultima matricula visible <= k-2)
     - tasa stop-out: de esos, % que vuelve a matricularse despues de k
     - tasa espuria verificada: de esos, % cuyo desenlace final (2025-II)
       NO es abandono (egreso, activo o censurado)
B. Sensibilidad de la ventana de no retorno (1, 2, 3 semestres).
C. Figura de la poblacion (reemplaza Fig. 2; el pie anterior no
   correspondia al panel A).
D. Lista de chequeo de consistencia entre salidas (mismos N y tasas en
   todas partes).

Salidas: codigo/salidas/r10_contaminacion.json, figuras/fig_poblacion.png
Tiempo estimado: < 10 min.
USO:  python r10_contaminacion_y_consistencia.py
============================================================================
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config_revision as C  # noqa: E402
from comun import banner, guardar_json, leer_json  # noqa: E402

CAMPOS_EN = {
    "CIENCIAS ADMINISTRATIVAS Y DERECHO": "Business, administration and law",
    "INGENIERIA, INDUSTRIA Y CONSTRUCCION": "Engineering, manufacturing, construction",
    "CIENCIAS SOCIALES, PERIODISMO E INFORMACION": "Social sciences, journalism, information",
    "SALUD Y BIENESTAR": "Health and welfare",
    "EDUCACION": "Education",
    "SIN INFORMACION": "Not reported",
    "TECNOLOGIA DE LA INFORMACION Y LA COMUNICACION": "Information and communication technologies",
    "CIENCIAS NATURALES, MATEMATICAS Y ESTADISTICA": "Natural sciences, mathematics, statistics",
    "ARTE Y HUMANIDADES": "Arts and humanities",
    "AGRICULTURA, SILVICULTURA, PESCA Y VETERINARIA": "Agriculture, forestry, fisheries, veterinary",
    "SERVICIOS": "Services",
}
ETIQ_SEM = {i: f"{2020 + (i - 1) // 2}-{'I' if i % 2 else 'II'}" for i in range(1, 13)}


def matriz_matricula(tr: pd.DataFrame) -> np.ndarray:
    mat = pd.read_parquet(C.MATRICULAS_PARQUET)
    mat["nivel"] = mat["nivel"].astype(str)
    if C.NIVEL == "pregrado":
        mat = mat[mat["nivel"] == "PREGRADO"]
    pos = pd.Series(np.arange(len(tr)), index=tr["GUID_PERSONA"].values)
    mat = mat[mat["id"].isin(pos.index)]
    M = np.zeros((len(tr), 13), dtype=bool)               # columnas 1..12
    M[pos.loc[mat["id"].values].values, mat["sem_idx"].astype(int).values] = True
    return M


def contaminacion(tr: pd.DataFrame, M: np.ndarray) -> list[dict]:
    entrada = tr["entry_idx"].values.astype(int)
    final_no_abandono = (tr["outcome"] != "dropout").values
    egreso = (tr["outcome"] == "completion").values
    filas = []
    for k in range(3, C.T_ESTRELLA - 1):                  # cortes con >= 2 semestres futuros
        visible = entrada <= k - 2
        ausente = ~M[:, k] & ~M[:, k - 1]
        historia = M[:, 1:k - 1].any(axis=1)              # matricula en <= k-2
        etiq = visible & ausente & historia
        if etiq.sum() == 0:
            continue
        vuelve = M[:, k + 1:].any(axis=1)
        filas.append(dict(corte=ETIQ_SEM[k], k=k, etiquetados=int(etiq.sum()),
                          tasa_stopout=float(vuelve[etiq].mean()),
                          tasa_espuria_verificada=float(final_no_abandono[etiq].mean()),
                          de_ellos_egresados=int((egreso & etiq).sum())))
    return filas


def ventanas(tr: pd.DataFrame) -> dict:
    out = {}
    for w in (1, 2, 3):
        drop = tr["grad_semester"].isna() & (tr["last_idx"] + w <= C.T_ESTRELLA)
        comp = tr["grad_semester"].notna()
        out[f"w{w}"] = float(drop.sum() / max((drop | comp).sum(), 1))
    return out


def figura_poblacion(tr: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), dpi=300,
                             gridspec_kw={"width_ratios": [1.1, 1, 1.3]})
    coh = tr["cohort_year"].value_counts().sort_index()
    col = ["#c55a11" if c == C.COHORTE_HOLDOUT else "#1f4e79" for c in coh.index]
    axes[0].bar(coh.index.astype(str), coh.values / 1e3, color=col)
    axes[0].set_title("(A) Entrants by cohort (thousands)", loc="left", fontsize=9)
    axes[0].set_xlabel("Entry cohort")
    oc = tr["outcome"].value_counts(normalize=True).reindex(["dropout", "completion", "censored"]).fillna(0)
    axes[1].bar(["Dropout", "Completion", "Censored"], 100 * oc.values,
                color=["#c55a11", "#2e7d32", "#9e9e9e"])
    for i, v in enumerate(100 * oc.values):
        axes[1].text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=7)
    axes[1].set_title("(B) Trajectory outcome by 2025-II (%)", loc="left", fontsize=9)
    fld = tr["FIELD_OF_STUDY"].value_counts(normalize=True).head(10).iloc[::-1] * 100
    axes[2].barh([CAMPOS_EN.get(s, s.capitalize())[:44] for s in fld.index], fld.values, color="#1f4e79")
    axes[2].set_title("(C) Field of study (%)", loc="left", fontsize=9)
    axes[2].tick_params(axis="y", labelsize=6)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    ruta = C.FIGURAS / "fig_poblacion.png"
    fig.savefig(ruta)
    print(f"  -> {ruta}")
    return dict(por_cohorte=coh.to_dict(), desenlace_pct=oc.to_dict())


def chequeos() -> list[str]:
    """Compara cifras repetidas entre salidas; devuelve avisos."""
    avisos = []
    r1 = leer_json("r01_poblacion", obligatorio=False)
    r3 = leer_json("r03_modelo_final", obligatorio=False)
    if r1 and r3:
        if r1["pp_h2_hold_filas"] != r3["n_hold"] and not C.SUBMUESTRA_ESTUDIANTES:
            avisos.append(f"filas hold-out difieren: r01={r1['pp_h2_hold_filas']} r03={r3['n_hold']}")
        if abs(r1["pp_h2_hold_tasa"] - r3["prevalencia_hold"]) > 1e-6 and not C.SUBMUESTRA_ESTUDIANTES:
            avisos.append("tasa base del hold-out difiere entre r01 y r03")
    return avisos


def main():
    C.asegurar_carpetas()
    banner("r10 · CONTAMINACION DE ETIQUETAS Y CONSISTENCIA")
    tr = pd.read_parquet(C.tray_path())
    out = {"figura_poblacion": figura_poblacion(tr)}
    dev = tr[tr["cohort_year"] != C.COHORTE_HOLDOUT].reset_index(drop=True)
    M = matriz_matricula(dev)
    filas = contaminacion(dev, M)
    for f in filas:
        print(f"  corte {f['corte']:8s} etiquetados={f['etiquetados']:>9,} "
              f"stop-out={f['tasa_stopout']:.1%} espuria={f['tasa_espuria_verificada']:.1%}")
    out["contaminacion"] = filas
    if filas:
        so = [f["tasa_stopout"] for f in filas]
        ve = [f["tasa_espuria_verificada"] for f in filas]
        out["contaminacion_resumen"] = dict(
            stopout_min=min(so), stopout_max=max(so), stopout_mediana=float(np.median(so)),
            verif_min=min(ve), verif_max=max(ve), verif_mediana=float(np.median(ve)),
            n_cortes=len(filas), primer_corte=filas[0]["corte"], ultimo_corte=filas[-1]["corte"])
    out["ventanas_no_retorno"] = ventanas(tr)
    out["avisos_consistencia"] = chequeos()
    for a in out["avisos_consistencia"]:
        print("  [AVISO]", a)
    guardar_json("r10_contaminacion", out)


if __name__ == "__main__":
    main()
