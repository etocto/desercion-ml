# -*- coding: utf-8 -*-
"""
r12_complementos.py           (recomendaciones de los articulos semilla, 19-10)
============================================================================
Analisis complementarios que NO reentrenan modelos: leen las predicciones y
salidas ya guardadas por r03, r04, r08 y r09.

  A1. Alcance del sistema (Masci 2023; Cai 2024): % de desertores del hold-out
      que nunca reciben alerta (umbral t* o top 10 %), por sector; % que sale
      dentro de los dos primeros semestres.
  A2. Equidad en el tiempo (Deho 2024): AUC por sector y por grupo de edad en
      el hold-out 2020 y en cada cohorte de prueba del rolling-origin, con la
      brecha y su IC (bootstrap conjunto de estudiantes). ABROCA en el hold-out.
  A3. Heterogeneidad institucional (Masci 2023; TRIPOD+AI 12d/23b): razon
      observado/esperado por institucion en el hold-out, grafico de embudo con
      limites de Poisson al 95 % y 99,8 %, por sector.  -> fig_instituciones.png
  A4. SHAP agrupado en bloques (Cai 2024), a partir de r09.
  A5. Incidencia acumulada de abandono: cohorte 2020 frente a 2022 (Colpo 2024).
  A6. IC por bootstrap de estudiantes para el AUC por landmark (hold-out) y
      para el AUC de cada origen del rolling-origin, con n y eventos.

Requiere: rev_pred_holdout_*.parquet (r03), rev_pred_rolling_*.parquet (r04,
version del 19-10 o posterior), rev_trayectorias_*.parquet (r01), r03 y r09.
Salidas: salidas/r12_complementos_<nivel>.json, figuras_<nivel>/fig_instituciones.png
Tiempo estimado: 10-30 min (bootstrap).
USO:  python r12_complementos.py      (despues: python r11_exportar_latex.py)
============================================================================
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.ticker  # noqa: E402
from sklearn.metrics import average_precision_score, roc_curve  # noqa: E402

import config_revision as C  # noqa: E402
from comun import (Cronometro, auc_seguro, banner, bootstrap_ic, guardar_json,  # noqa: E402
                   leer_json, remuestreador)
from r08_incidencia_acumulada import aalen_johansen, tiempos  # noqa: E402

NB = min(200, C.N_BOOT_SUBGRUPO)          # 200 en la corrida completa; 50 en modo rapido
COLORES = {"Public": "#2a78d6", "Private": "#eb6834"}   # paleta validada (CVD), igual que fig_cif
MARCAS = {"Public": "o", "Private": "^"}
E_MIN = 10                                # instituciones con >= 10 eventos esperados (sin celdas chicas)
PCOL = "p_cal_RandomForest"
SECTOR = {0: "Public", 1: "Private"}


def sexo(v):
    v = str(v).strip().upper()
    return {"F": "Female", "FEMENINO": "Female", "M": "Male", "MASCULINO": "Male"}.get(v)


# ---------------------------------------------------------------- A1
def alcance(h: pd.DataFrame, umbral: float) -> dict:
    q90 = float(np.quantile(h[PCOL], 0.90))
    h = h.assign(alerta_t=h[PCOL] >= umbral, alerta_k=h[PCOL] >= q90)
    pos = h[h["y_h2"] == 1]
    est = h.groupby("GUID_PERSONA").agg(desertor=("y_h2", "max"), privado=("IS_PRIVATE", "first"),
                                        nunca_t=("alerta_t", lambda s: not s.any()),
                                        nunca_k=("alerta_k", lambda s: not s.any()))
    a_tiempo = pos.groupby("GUID_PERSONA").agg(t_ok=("alerta_t", "any"), k_ok=("alerta_k", "any"),
                                               primer=("landmark_t", "min"))
    d = est[est["desertor"] == 1].join(a_tiempo)
    out = {"umbral": umbral, "corte_top10": q90}
    for nom, sub in (("Overall", d), ("Public", d[d["privado"] == 0]), ("Private", d[d["privado"] == 1])):
        if len(sub) == 0:
            continue
        out[nom] = dict(n_desertores=int(len(sub)),
                        nunca_alerta_umbral=float(sub["nunca_t"].mean()),
                        nunca_alerta_top10=float(sub["nunca_k"].mean()),
                        alerta_a_tiempo_umbral=float(sub["t_ok"].mean()),
                        alerta_a_tiempo_top10=float(sub["k_ok"].mean()),
                        salida_en_dos_primeros_semestres=float((sub["primer"] == 1).mean()))
        print(f"  {nom:8s} desertores={len(sub):,} | sin alerta (top10)={out[nom]['nunca_alerta_top10']:.3f} "
              f"| a tiempo (top10)={out[nom]['alerta_a_tiempo_top10']:.3f}")
    return out


# ---------------------------------------------------------------- A2
def brechas_en(df: pd.DataFrame, y: str, p: str, etiqueta: str, rng) -> list[dict]:
    """AUC por sector y por edad en un conjunto, con brechas e IC (bootstrap conjunto)."""
    yv, pv = df[y].values.astype(int), df[p].values
    atributos = {"Sector": df["IS_PRIVATE"].map(SECTOR).values}
    if "AUD_EDAD_GRUPO" in df:
        atributos["Age group"] = df["AUD_EDAD_GRUPO"].astype(str).values
    res, _ = remuestreador(df["GUID_PERSONA"].values)
    excluir = {"nan", "None", "", "SIN_DATO", "SIN DATO", "NA"}   # sin dato: no es un grupo
    grupos = {attr: [x for x in pd.unique(g) if str(x) not in excluir] for attr, g in atributos.items()}
    boot = {attr: [] for attr in atributos}
    for _ in range(NB):                      # un solo remuestreo por replica para todos los atributos
        ii = res(rng)
        yy, pp_ = yv[ii], pv[ii]
        for attr, g in atributos.items():
            gg = g[ii]
            a = [auc_seguro(yy[gg == x], pp_[gg == x]) for x in grupos[attr]]
            a = [v for v in a if not np.isnan(v)]
            if len(a) >= 2:
                boot[attr].append(max(a) - min(a))
    filas = []
    for attr, g in atributos.items():
        base = {x: auc_seguro(yv[g == x], pv[g == x]) for x in grupos[attr]}
        boot_a = boot[attr]
        vals = [v for v in base.values() if not np.isnan(v)]
        brecha = max(vals) - min(vals) if len(vals) >= 2 else None
        lo, hi = (np.percentile(boot_a, [2.5, 97.5]).tolist() if boot_a else [None, None])
        concl = (None if lo is None else "above" if lo > C.UMBRAL_BRECHA_AUC
                 else "below" if hi < C.UMBRAL_BRECHA_AUC else "inconclusive")
        filas.append(dict(conjunto=etiqueta, atributo=attr, auc_por_grupo=base, brecha=brecha,
                          ic=[lo, hi], conclusion=concl, n=int(len(df)), eventos=int(yv.sum())))
        print(f"  {etiqueta:26s} {attr:9s} brecha={brecha} IC [{lo}, {hi}] {concl}")
    return filas


def abroca(y, p, g, a, b) -> float | None:
    """Area absoluta entre las curvas ROC de los grupos a y b (Gardner et al., 2019)."""
    malla = np.linspace(0, 1, 1001)
    curvas = []
    for x in (a, b):
        m = g == x
        if m.sum() == 0 or len(np.unique(y[m])) < 2:
            return None
        fpr, tpr, _ = roc_curve(y[m], p[m])
        curvas.append(np.interp(malla, fpr, tpr))
    integrar = getattr(np, "trapezoid", None) or np.trapz
    return float(integrar(np.abs(curvas[0] - curvas[1]), malla))


# ---------------------------------------------------------------- A3
def instituciones(h: pd.DataFrame) -> dict:
    if "AUD_INSTITUCION" not in h:
        return {}
    t = (h.groupby("AUD_INSTITUCION")
           .agg(O=("y_h2", "sum"), E=(PCOL, "sum"), n=("y_h2", "size"), privado=("IS_PRIVATE", "max"))
           .reset_index())
    t = t[t["E"] >= E_MIN].copy()
    t["OE"] = t["O"] / t["E"]
    t["sector"] = t["privado"].map(SECTOR)
    # limites del embudo (Spiegelhalter, 2005): aproximacion normal suave a la Poisson, 1 +/- z / sqrt(E)
    for nivel, z in (("95", 1.96), ("998", 3.09)):
        t[f"lo{nivel}"] = 1 - z / np.sqrt(t["E"])
        t[f"hi{nivel}"] = 1 + z / np.sqrt(t["E"])
    t["sobre95"] = t["OE"] > t["hi95"]
    t["bajo95"] = t["OE"] < t["lo95"]
    t["sobre998"] = t["OE"] > t["hi998"]
    t["bajo998"] = t["OE"] < t["lo998"]
    resumen = {"n_instituciones": int(len(t)), "E_min": E_MIN}
    for s in ("Public", "Private"):
        sub = t[t["sector"] == s]
        if len(sub):
            resumen[s] = dict(n=int(len(sub)), OE_mediana=float(sub["OE"].median()),
                              OE_agregada=float(sub["O"].sum() / sub["E"].sum()),
                              pct_sobre95=float(sub["sobre95"].mean()), pct_bajo95=float(sub["bajo95"].mean()),
                              pct_sobre998=float(sub["sobre998"].mean()), pct_bajo998=float(sub["bajo998"].mean()))
    # grafico de embudo
    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=300)
    piso = 0.1                     # escala log: O/E = 0 se dibuja en el borde inferior
    xs = np.logspace(np.log10(t["E"].min() * 0.9), np.log10(t["E"].max() * 1.1), 300)
    for z, estilo, etiqueta in ((1.96, "--", "95% limits"), (3.09, ":", "99.8% limits")):
        ax.plot(xs, np.clip(1 - z / np.sqrt(xs), piso, None), estilo, color="#6b6b6b", lw=1.0, label=etiqueta)
        ax.plot(xs, 1 + z / np.sqrt(xs), estilo, color="#6b6b6b", lw=1.0)
    ax.axhline(1, color="#3d3d3d", lw=0.8)
    for s in ("Public", "Private"):
        sub = t[t["sector"] == s]
        if not len(sub):
            continue
        ax.scatter(sub["E"], sub["OE"].clip(lower=piso), s=36, marker=MARCAS[s], color=COLORES[s],
                   edgecolor="white", linewidth=0.6, label=f"{s} ({len(sub)})", zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(piso * 0.9, max(3.0, float(t["OE"].max()) * 1.2))
    ax.set_yticks([0.1, 0.25, 0.5, 1, 2, 4, 8])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Expected within-horizon dropouts in the 2020 hold-out (log scale)")
    ax.set_ylabel("Observed / expected (log scale)")
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    fig.tight_layout()
    C.FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURAS / "fig_instituciones.png")
    plt.close(fig)
    print(f"  {len(t)} instituciones con E >= {E_MIN} -> fig_instituciones.png")
    return resumen


# ---------------------------------------------------------------- A4
BLOQUES = {"Enrolment trajectory": ("n_semesters_t", "gap_t"),
           "Entry age": ("ENTRY_AGE",),
           "Institution, programme and location": ("IS_PRIVATE", "LICENSED", "FIELD_OF_STUDY",
                                                   "DEPARTMENT", "ACADEMIC_LEVEL"),
           "Entry cohort": ("COVID_COHORT",)}


def shap_bloques(h: pd.DataFrame) -> dict:
    r9 = leer_json("r09_shap", obligatorio=False)
    if not r9:
        return {}
    pct = {f["variable"]: f["pct"] for f in r9["tabla"]}
    out = {b: float(sum(pct.get(v, 0.0) for v in vs)) for b, vs in BLOQUES.items()}
    covid_constante = bool(h["cohort_year"].nunique() == 1)
    print("  " + " | ".join(f"{b}: {v:.1f}%" for b, v in out.items()))
    return {"pct_por_bloque": out, "covid_constante_en_holdout": covid_constante}


# ---------------------------------------------------------------- A5
def cif_cohortes(rng) -> dict:
    tr = pd.read_parquet(C.tray_path())
    d = tiempos(tr).assign(cohort=tr["cohort_year"].values)
    out = {}
    for coh in (2020, 2022):
        sub = d[d["cohort"] == coh]
        if not len(sub):
            continue
        base = aalen_johansen(sub["t"], sub["ev"], tmax=6)
        boots = np.stack([aalen_johansen(*(sub.iloc[rng.integers(0, len(sub), len(sub))][["t", "ev"]].T.values), tmax=6)
                          for _ in range(NB)])
        lo, hi = np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)
        out[str(coh)] = [dict(t=k + 1, dropout=float(base[k, 0]), lo=float(lo[k, 0]), hi=float(hi[k, 0]))
                         for k in range(6)]
        print(f"  cohorte {coh}: CIF abandono t=2 {base[1, 0]:.3f}, t=4 {base[3, 0]:.3f}")
    return out


# ---------------------------------------------------------------- A7
def comparar_conjuntos() -> dict:
    """TRIPOD+AI 20c: distribucion de predictores en desarrollo frente al hold-out (por estudiante)."""
    tr = pd.read_parquet(C.tray_path())
    out = {}
    for nom, sub in (("dev", tr[tr["cohort_year"] != C.COHORTE_HOLDOUT]),
                     ("hold", tr[tr["cohort_year"] == C.COHORTE_HOLDOUT]), ("total", tr)):
        d = dict(n=int(len(sub)), edad_media=float(sub["ENTRY_AGE"].mean()), edad_sd=float(sub["ENTRY_AGE"].std()),
                 edad_faltante=float(sub["ENTRY_AGE"].isna().mean()), privada=float(sub["IS_PRIVATE"].mean()))
        if "AUD_SEXO" in sub:
            s = sub["AUD_SEXO"].map(sexo)
            d["mujeres"] = float((s == "Female").sum() / max(s.notna().sum(), 1))
        if "AUD_DISCAPACIDAD" in sub:
            d["discapacidad"] = float(pd.to_numeric(sub["AUD_DISCAPACIDAD"], errors="coerce").mean())
        if "AUD_EXTRANJERO" in sub:
            d["extranjeros"] = float(pd.to_numeric(sub["AUD_EXTRANJERO"], errors="coerce").mean())
        out[nom] = d
    print("  " + " | ".join(f"{k}: edad {v['edad_media']:.1f}, privada {v['privada']:.3f}" for k, v in out.items()))
    return out


# ---------------------------------------------------------------- A6
def ic_landmark(h: pd.DataFrame) -> list[dict]:
    filas = []
    for t, sub in h.groupby("landmark_t"):
        ic = bootstrap_ic({"AUC": auc_seguro, "PR_AUC": average_precision_score},
                          sub["y_h2"].values, sub[PCOL].values, sub["GUID_PERSONA"].values, NB)
        filas.append(dict(landmark_t=int(t), n=int(len(sub)), eventos=int(sub["y_h2"].sum()),
                          AUC=auc_seguro(sub["y_h2"], sub[PCOL]), AUC_ic=ic["AUC"], PR_AUC_ic=ic["PR_AUC"]))
    return filas


def ic_rolling(ro: pd.DataFrame) -> list[dict]:
    filas = []
    for k, sub in ro.groupby("test"):
        com = sub[sub["landmark_t"].isin((1, 2))]
        ic = bootstrap_ic({"AUC": auc_seguro}, sub["y"].values, sub["p"].values, sub["GUID_PERSONA"].values, NB)
        icc = bootstrap_ic({"AUC": auc_seguro}, com["y"].values, com["p"].values, com["GUID_PERSONA"].values, NB)
        filas.append(dict(test=int(k), n=int(len(sub)), eventos=int(sub["y"].sum()),
                          estudiantes=int(sub["GUID_PERSONA"].nunique()),
                          AUC=auc_seguro(sub["y"], sub["p"]), AUC_ic=ic["AUC"],
                          AUC_comun=auc_seguro(com["y"], com["p"]), AUC_comun_ic=icc["AUC"]))
        print(f"  test {k}: AUC {filas[-1]['AUC']:.3f} {ic['AUC']} | t1-2 {filas[-1]['AUC_comun']:.3f} {icc['AUC']}")
    return filas


def main():
    C.asegurar_carpetas()
    rng = np.random.default_rng(C.SEMILLA)
    r3 = leer_json("r03_modelo_final")
    h = pd.read_parquet(C.INTERIM / f"rev_pred_holdout_{C.NIVEL}.parquet")
    ruta_ro = C.INTERIM / f"rev_pred_rolling_{C.NIVEL}.parquet"
    ro = pd.read_parquet(ruta_ro) if ruta_ro.exists() else None
    out = {"n_boot": NB}

    banner("r12 · A1. ALCANCE DEL SISTEMA (hold-out)")
    out["alcance"] = alcance(h, r3["umbral"])

    banner("r12 · A2. EQUIDAD EN EL TIEMPO")
    with Cronometro("brechas por conjunto"):
        filas = brechas_en(h, "y_h2", PCOL, "2020 hold-out (backward)", rng)
        if ro is not None:
            for k, sub in ro.groupby("test"):
                filas += brechas_en(sub, "y", "p", f"{k} (rolling-origin)", rng)
        else:
            print("  [aviso] falta rev_pred_rolling: vuelve a correr r04 (version del 19-10)")
    out["equidad_tiempo"] = filas
    y, p = h["y_h2"].values.astype(int), h[PCOL].values
    ab = {}
    if "AUD_SEXO" in h:
        ab["Sex (female vs male)"] = abroca(y, p, h["AUD_SEXO"].map(sexo).values, "Female", "Male")
    ab["Sector (public vs private)"] = abroca(y, p, h["IS_PRIVATE"].values, 0, 1)
    if "AUD_DISCAPACIDAD" in h:
        ab["Disability (yes vs no)"] = abroca(y, p, h["AUD_DISCAPACIDAD"].values, 1, 0)
    if "AUD_EXTRANJERO" in h:
        ab["Nationality (foreign vs Peruvian)"] = abroca(y, p, h["AUD_EXTRANJERO"].values, 1, 0)
    if "AUD_EDAD_GRUPO" in h:
        ab["Age (<=20 vs 26+)"] = abroca(y, p, h["AUD_EDAD_GRUPO"].astype(str).values, "<=20", "26+")
    out["abroca"] = ab
    print("  ABROCA: " + " | ".join(f"{k}: {v:.3f}" for k, v in ab.items() if v is not None))

    banner("r12 · A3. HETEROGENEIDAD INSTITUCIONAL")
    out["instituciones"] = instituciones(h)

    banner("r12 · A4. SHAP POR BLOQUES")
    out["shap_bloques"] = shap_bloques(h)

    banner("r12 · A5. CIF DE ABANDONO, COHORTE 2020 vs 2022")
    out["cif_cohortes"] = cif_cohortes(rng)

    banner("r12 · A7. DESARROLLO FRENTE AL HOLD-OUT (TRIPOD+AI 20c)")
    out["comparacion_conjuntos"] = comparar_conjuntos()

    banner("r12 · A6. IC POR LANDMARK Y POR ORIGEN")
    with Cronometro("IC landmark"):
        out["ic_landmark"] = ic_landmark(h)
    if ro is not None:
        with Cronometro("IC rolling"):
            out["ic_rolling"] = ic_rolling(ro)
    guardar_json("r12_complementos", out)


if __name__ == "__main__":
    main()
