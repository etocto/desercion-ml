# -*- coding: utf-8 -*-
"""
r13_utilidad_decision.py           (revisores externos: D05, D06 y D20)
============================================================================
No reentrena nada. Usa las predicciones calibradas del hold-out (r03).

  (a) CURVA DE DECISION (Vickers y Elkin 2006). Beneficio neto
          NB(pt) = VP/N - FP/N * pt / (1 - pt)
      del modelo frente a "contactar a todos" y "a nadie", para umbrales pt
      de 0.01 a 0.50, global y por sector. IC 95 % por bootstrap de
      estudiantes en umbrales seleccionados. pt se interpreta como el
      cociente costo / beneficio de contactar a un estudiante.

  (b) PUNTO DE EQUILIBRIO DE COSTOS (ilustrativo, con supuestos explicitos).
      Si contactar a un registro marcado cuesta c, la intervencion evita la
      desercion en una fraccion e de los desertores contactados y evitar una
      desercion vale V, contactar el top-k conviene mientras
          c < e * V * precision_k.
      V se expresa con el gasto publico anual por estudiante universitario
      (MINEDU/ESCALE, Magnitudes Peru, sept. 2026: S/ 10,841 en 2023 y S/ 16,101 en 2025,
      soles corrientes; consultado el 11-12-2026), como escala de referencia.
      Los parametros estan en SUPUESTOS y son supuestos, no datos.

  (c) CARGA OPERATIVA POR INSTITUCION (D06). Por institucion y semestre
      calendario: alertas con el top-k global (como en el paper) y con una
      cuota del k % dentro de cada institucion y semestre. Solo se reportan
      CUANTILES entre celdas con >= MIN_CELDA registros (sin nombrar
      instituciones). Curva de capacidad: recall y precision frente a k.

Entradas : 03_datos/intermedios/rev_pred_holdout_<nivel>.parquet (r03)
           03_datos/intermedios/rev_person_period_<nivel>.parquet (semestre calendario)
           salidas/r03_modelo_final_<nivel>.json
Salidas  : salidas/r13_utilidad_<nivel>.json
           salidas/figuras_<nivel>/fig_curva_decision.png
Log      : salidas/logs/r13_utilidad_decision_<nivel>_<fecha>.log
Tiempo   : corto (unos minutos con el bootstrap).
USO      : python r13_utilidad_decision.py
============================================================================
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import config_revision as C
from comun import Cronometro, banner, guardar_json, leer_json, registro, remuestreador

PT = np.round(np.arange(0.01, 0.501, 0.01), 2)
PT_IC = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
N_BOOT_DCA = int(os.environ.get("REV_N_BOOT_DCA", 50 if C.RAPIDO else 200))
MIN_CELDA = 30                                     # registros minimos por institucion-semestre
K_CURVA = np.round(np.arange(0.01, 0.301, 0.01), 2)
# Escenarios con costo y efecto PUBLICADOS (validados el 20-10-2026; referencias en el manuscrito).
# costo_usd_semestre: costo por estudiante en un semestre (dolares nominales del estudio, sin ajuste por inflacion);
# e: fraccion de desertores evitada = efecto ITT en pp / (100 - tasa de permanencia del grupo control).
# clave: sufijo de las macros LaTeX (r11); sensibilidad=True marca las variantes que no son el escenario principal.
TIPO_CAMBIO = 3.76            # S/ por US$, BCRP serie PM05242PA (venta), promedio 2024
ESCENARIOS_FUENTE = (
    # C3: efecto 13.8 pp en matricula continua hasta la primavera del 2.o anio, control 54.1% (resumen JHR;
    # J-PAL) -> e = 13.8/45.9 = 0.30. Costo ~US$5 por estudiante, UNICO (no semestral): estimacion de los
    # autores en el WP 29 de EdPolicyWorks (2014), consignada por la revision WWC de dic. 2014.
    dict(clave="Nudge", nombre="Text-message nudges",
         fuente="Castleman y Page (2016), JHR 51(2); costo: WP 2014 citado por IES REL Appalachia",
         costo_usd_semestre=5.0, e=0.30, sensibilidad=False),
    # C3 sensibilidad (verificado 11-12-2026): el US$5 es la estimacion de los autores (WP 29, 2014), citada por
    # la revision WWC (dic. 2014: "The study authors state that the intervention costs about $5 per student").
    # WSIPP (programa 782) estima US$35 por participante y anio (dolares de 2016) porque incluye al consejero que
    # responde los mensajes. Se ingresa como costo POR SEMESTRE (supuesto conservador).
    dict(clave="NudgeSens", nombre="Text-message nudges, cost including advisor time",
         fuente="Castleman y Page (2016); costo: WSIPP, Text message reminders (programa 782)",
         costo_usd_semestre=35.0, e=0.30, sensibilidad=True),
    # C1: efecto principal (Tabla 3, 12 meses, muestra completa): +5.3 pp sobre control 43.5% -> 5.3/56.5 = 0.094.
    # Costo US$500 por semestre (Bettinger y Baker 2014, p. 9 OnlineFirst; WWC 2019 p. 4).
    dict(clave="Coach", nombre="One-to-one student coaching",
         fuente="Bettinger y Baker (2014), EEPA 36(1), Tabla 3; costo: mismo articulo y WWC (2019)",
         costo_usd_semestre=500.0, e=0.094, sensibilidad=False),
    # C1 sensibilidad: muestras 50/50 (Tabla A1, reportada por WWC): 66.4 vs 61.4 -> 5.0/38.6 = 0.13.
    dict(clave="CoachSens", nombre="One-to-one coaching, equal-allocation lotteries",
         fuente="Bettinger y Baker (2014), Tabla A1; WWC (2019)",
         costo_usd_semestre=500.0, e=0.13, sensibilidad=True),
    # C2: matricula en el 3.er semestre 68 vs 58 (diferencia 10.4 pp, Fig. ES.2) -> 10.4/42 = 0.248.
    # Costo directo US$5,521 por miembro del grupo programa en 3 anios -> 1,840/anio -> 920/semestre.
    dict(clave="Asap", nombre="Comprehensive support programme (ASAP Ohio)",
         fuente="Miller et al. (2020), MDRC, pp. ES-6 y ES-8",
         costo_usd_semestre=920.0, e=0.248, sensibilidad=False),
    # C2 sensibilidad: costo incremental total US$8,030 en 3 anios (incluye instruccion adicional) -> 1,338/semestre.
    dict(clave="AsapSens", nombre="ASAP Ohio, total incremental cost",
         fuente="Miller et al. (2020), MDRC, p. ES-8",
         costo_usd_semestre=1338.0, e=0.248, sensibilidad=True),
)
VALORES_REFERENCIA = (10_841, 16_101)  # gasto publico por alumno, superior universitaria, 2023 y 2025 (minedu_escale)

SUPUESTOS = dict(
    efecto_e=(0.05, 0.10, 0.20),                   # fraccion de desertores contactados que se retiene
    valor_V_soles=VALORES_REFERENCIA,              # gasto publico anual por estudiante (minedu_escale)
    costo_c_soles=(100, 250, 500, 1_000),          # costo por registro contactado (supuesto)
)


def ruta_hold():
    return C.INTERIM / f"rev_pred_holdout_{C.NIVEL}.parquet"


def beneficio_neto(y, p, pts):
    """NB del modelo y de 'contactar a todos' para un vector de umbrales."""
    y = np.asarray(y).astype(bool)
    n, prev = len(y), y.mean()
    orden = np.argsort(-p, kind="stable")
    ps, ys = p[orden], y[orden]
    vp_acum, fp_acum = np.cumsum(ys), np.cumsum(~ys)
    nb, todos = [], []
    for pt in pts:
        k = int(np.searchsorted(-ps, -pt, side="right"))          # registros con p >= pt
        vp = vp_acum[k - 1] if k else 0
        fp = fp_acum[k - 1] if k else 0
        w = pt / (1 - pt)
        nb.append(vp / n - fp / n * w)
        todos.append(prev - (1 - prev) * w)
    return np.array(nb), np.array(todos)


def bloque_dca(df, y, p):
    banner("  (a) curva de decision")
    sector = np.where(df["IS_PRIVATE"].astype(float).values == 1, "Private", "Public")
    out = {}
    for nombre, m in (("Overall", np.ones(len(y), bool)), ("Public", sector == "Public"),
                      ("Private", sector == "Private")):
        nb, todos = beneficio_neto(y[m], p[m], PT)
        prev = float(y[m].mean())
        out[nombre] = dict(prevalencia=prev, pt=PT.tolist(), nb_modelo=nb.tolist(), nb_todos=todos.tolist(),
                           nb_estandarizado=(nb / prev).tolist(),
                           pt_modelo_supera_ambos=[float(t) for t, a, b in zip(PT, nb, todos) if a > max(b, 0)])
        print(f"  {nombre:8s} prev={prev:.4f} NB(0.10)={nb[list(PT).index(0.10)]:.5f} "
              f"todos(0.10)={todos[list(PT).index(0.10)]:.5f}")
    # IC bootstrap de estudiantes en umbrales seleccionados (global)
    res, _ = remuestreador(df["GUID_PERSONA"].values)
    rng = np.random.default_rng(C.SEMILLA)
    pts = np.array(PT_IC)
    boot = []
    with Cronometro(f"bootstrap NB ({N_BOOT_DCA})"):
        for _ in range(N_BOOT_DCA):
            ii = res(rng)
            nb, todos = beneficio_neto(y[ii], p[ii], pts)
            boot.append(np.concatenate([nb, nb - np.maximum(todos, 0)]))
    boot = np.array(boot)
    k = len(pts)
    out["ic_global"] = [dict(pt=float(t), nb_ic=np.percentile(boot[:, i], [2.5, 97.5]).tolist(),
                             ventaja_sobre_mejor_alternativa_ic=np.percentile(boot[:, k + i], [2.5, 97.5]).tolist())
                        for i, t in enumerate(pts)]
    out["n_boot"] = N_BOOT_DCA
    # umbrales equivalentes a las bandas top-k del paper
    out["pt_equivalente_topk"] = {f"top{int(100 * kk)}": float(np.quantile(p, 1 - kk)) for kk in C.TOPK}
    return out


def grafico(dca):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ejes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False)
    for ax, nombre, titulo in zip(ejes, ("Overall", "Public", "Private"),
                                  ("All records", "Public universities", "Private universities")):
        d = dca[nombre]
        ax.plot(d["pt"], d["nb_modelo"], color="#1f4e79", lw=2, label="Model")
        ax.plot(d["pt"], d["nb_todos"], color="#c55a11", lw=1.2, ls="--", label="Contact all")
        ax.axhline(0, color="grey", lw=1, label="Contact none")
        ax.set_ylim(min(-0.01, 0.5 * min(d["nb_modelo"])), d["prevalencia"] * 1.15)
        ax.set_title(titulo, fontsize=10)
        ax.set_xlabel("Threshold probability")
        ax.grid(alpha=0.3)
    ejes[0].set_ylabel("Net benefit")
    ejes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    C.FIGURAS.mkdir(parents=True, exist_ok=True)
    ruta = C.FIGURAS / "fig_curva_decision.png"
    fig.savefig(ruta, dpi=300)
    plt.close(fig)
    print(f"  figura -> {ruta}")


def topk_global(y, p, k):
    n_k = max(1, int(round(k * len(p))))
    sel = np.zeros(len(p), bool)
    sel[np.argsort(-p, kind="stable")[:n_k]] = True
    return sel


def topk_por_celda(celda, p, k):
    """Marca el k % superior dentro de cada celda (institucion x semestre)."""
    df = pd.DataFrame({"c": celda, "p": p})
    rango = df.groupby("c")["p"].rank(method="first", ascending=False)
    tam = df.groupby("c")["p"].transform("size")
    return (rango <= np.maximum(1, np.round(k * tam))).values


def resumen_seleccion(y, sel, sector):
    y = np.asarray(y).astype(bool)
    out = dict(alertas=int(sel.sum()), precision=float(y[sel].mean()) if sel.any() else float("nan"),
               recall=float(sel[y].mean()))
    out["contactos_por_desertor_captado"] = 1 / out["precision"] if out["precision"] > 0 else None
    for s in ("Public", "Private"):
        m = sector == s
        out[f"recall_{s}"] = float(sel[m & y].mean()) if (m & y).any() else float("nan")
        out[f"precision_{s}"] = float(y[m & sel].mean()) if (m & sel).any() else float("nan")
        out[f"pct_alertas_{s}"] = float(sel[m].sum() / max(sel.sum(), 1))
    return out


def bloque_costos(y, p):
    banner("  (b) punto de equilibrio de costos (supuestos ilustrativos)")
    filas = []
    for k in C.TOPK:
        sel = topk_global(y, p, k)
        prec = float(y[sel].mean())
        for e in SUPUESTOS["efecto_e"]:
            for V in SUPUESTOS["valor_V_soles"]:
                filas.append(dict(k=k, precision=prec, alertas_por_1000_registros=1000 * k,
                                  efecto_e=e, valor_V=V, costo_equilibrio_por_contacto=e * V * prec,
                                  desercion_evitada_por_1000_contactos=1000 * prec * e))
    umbrales = [dict(costo_c=c, efecto_e=e, valor_V=V, pt=c / (e * V))
                for c in SUPUESTOS["costo_c_soles"] for e in SUPUESTOS["efecto_e"]
                for V in SUPUESTOS["valor_V_soles"]]
    for f in filas:
        print(f"  top{int(100 * f['k']):2d}% e={f['efecto_e']:.2f} V={f['valor_V']:,} -> c* = "
              f"S/ {f['costo_equilibrio_por_contacto']:,.0f}")
    # valor minimo de evitar una desercion (V*) para que cada escenario publicado compense
    fuentes = []
    for esc in ESCENARIOS_FUENTE:
        c = esc["costo_usd_semestre"] * TIPO_CAMBIO
        for k in C.TOPK:
            prec = float(y[topk_global(y, p, k)].mean())
            v_min = c / (esc["e"] * prec)
            fuentes.append(dict(**esc, costo_soles_semestre=c, k=k, precision=prec, valor_minimo_V=v_min,
                                anios_gasto_publico={str(v): v_min / v for v in VALORES_REFERENCIA}))
            print(f"  {esc['nombre'][:38]:38s} top{int(100 * k):2d}% c=S/ {c:,.0f} e={esc['e']:.2f} -> "
                  f"V* = S/ {v_min:,.0f} ({v_min / VALORES_REFERENCIA[1]:.1f}-{v_min / VALORES_REFERENCIA[0]:.1f} "
                  f"anios de gasto publico)")
    return dict(supuestos={k: list(v) for k, v in SUPUESTOS.items()}, equilibrio=filas,
                umbral_pt_por_supuesto=umbrales, escenarios_publicados=fuentes, tipo_cambio=TIPO_CAMBIO,
                valores_referencia=list(VALORES_REFERENCIA),
                nota=("Ilustrativo. c* = e * V * precision_k es el costo maximo por registro contactado que "
                      "deja beneficio neto no negativo; pt = c / (e * V) es el umbral de la curva de decision "
                      "que corresponde a esos supuestos. e, V y c son supuestos, no estimaciones. "
                      "escenarios_publicados: costo y efecto de evaluaciones publicadas; V* = c / (e * precision_k) "
                      "es el valor minimo de evitar una desercion para que la intervencion compense; costos en "
                      "dolares nominales del estudio, sin ajuste por inflacion."))


def bloque_carga(df, y, p):
    banner("  (c) carga operativa por institucion y semestre")
    sector = np.where(df["IS_PRIVATE"].astype(float).values == 1, "Private", "Public")
    celda = df["AUD_INSTITUCION"].astype(str).values + "|" + df["calendar_semester"].astype(str).values
    tam = pd.Series(celda).map(pd.Series(celda).value_counts()).values
    grande = tam >= MIN_CELDA
    out = dict(min_celda=MIN_CELDA, n_celdas=int(pd.Series(celda).nunique()),
               n_celdas_reportadas=int(pd.Series(celda[grande]).nunique()),
               registros_en_celdas_pequenas=int((~grande).sum()), escenarios=[])
    for k in C.TOPK:
        for regla, sel in (("global", topk_global(y, p, k)), ("cuota_institucion", topk_por_celda(celda, p, k))):
            r = resumen_seleccion(y, sel, sector)
            c = pd.DataFrame({"c": celda[grande], "sel": sel[grande]}).groupby("c")["sel"].agg(["sum", "size"])
            tasa = 100 * c["sum"] / c["size"]
            r.update(regla=regla, k=k,
                     alertas_por_celda_q=dict(zip(("p25", "mediana", "p75", "p90"),
                                                  c["sum"].quantile([0.25, 0.5, 0.75, 0.9]).astype(float).tolist())),
                     alertas_por_100_registros_q=dict(zip(("p10", "mediana", "p90"),
                                                          tasa.quantile([0.1, 0.5, 0.9]).astype(float).tolist())),
                     pct_celdas_sin_alertas=float((c["sum"] == 0).mean()))
            out["escenarios"].append(r)
            print(f"  top{int(100 * k):2d}% {regla:17s} recall={r['recall']:.3f} prec={r['precision']:.3f} "
                  f"recall pub={r['recall_Public']:.3f} priv={r['recall_Private']:.3f} "
                  f"alertas/100 mediana={r['alertas_por_100_registros_q']['mediana']:.1f} "
                  f"sin alertas={r['pct_celdas_sin_alertas']:.2f}")
    curva = []
    for k in K_CURVA:
        for regla, sel in (("global", topk_global(y, p, k)), ("cuota_institucion", topk_por_celda(celda, p, k))):
            r = resumen_seleccion(y, sel, sector)
            curva.append(dict(k=float(k), regla=regla, recall=r["recall"], precision=r["precision"],
                              recall_Public=r["recall_Public"], recall_Private=r["recall_Private"]))
    out["curva_capacidad"] = curva
    return out


def main():
    C.asegurar_carpetas()
    banner(f"r13 · UTILIDAD DE DECISION Y CARGA OPERATIVA ({C.NIVEL})")
    r3 = leer_json("r03_modelo_final")
    df = pd.read_parquet(ruta_hold())
    pp = pd.read_parquet(C.pp_path(), columns=["GUID_PERSONA", "landmark_t", "cohort_year", "calendar_semester"])
    pp = pp[pp["cohort_year"] == C.COHORTE_HOLDOUT].drop(columns="cohort_year").drop_duplicates(
        ["GUID_PERSONA", "landmark_t"])
    n0 = len(df)
    df = df.merge(pp, on=["GUID_PERSONA", "landmark_t"], how="left")
    assert len(df) == n0, "el cruce con person-period duplico registros"
    faltan = int(df["calendar_semester"].isna().sum())
    print(f"  hold-out {n0:,} registros | sin semestre calendario: {faltan:,}")
    df["calendar_semester"] = df["calendar_semester"].fillna(-1).astype(int)
    y = df["y_h2"].values.astype(int)
    p = df[f"p_cal_{r3['principal']}"].values.astype(float)
    dca = bloque_dca(df, y, p)
    grafico(dca)
    out = dict(modelo=r3["principal"], n_registros=n0, prevalencia=float(y.mean()), umbral_f1=r3["umbral"],
               registros_sin_semestre=faltan, curva_decision=dca, costos=bloque_costos(y, p),
               carga=bloque_carga(df, y, p))
    guardar_json("r13_utilidad", out)


if __name__ == "__main__":
    with registro("r13_utilidad_decision",
                  entradas=[ruta_hold(), C.pp_path(), C.SALIDAS / f"r03_modelo_final_{C.NIVEL}.json"]):
        main()
