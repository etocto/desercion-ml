# -*- coding: utf-8 -*-
"""
r11_exportar_latex.py                                 (Obs. 9 del reporte)
============================================================================
Escribe TODAS las cifras del manuscrito desde las salidas de r00-r10, para
que ningun numero se copie a mano:

  manuscript_outputs/resultados_macros.tex   \\newcommand{\\R...}{valor}
  manuscript_outputs/tablas/*.tex        cuerpos de tabla (main y SM)
  manuscript_outputs/figures/*.png       figuras regeneradas

Al final revisa main.tex y supplementary.tex: avisa si alguna macro \\R...
usada en el texto no fue definida (cifra que falta calcular).

USO:  python r11_exportar_latex.py
      (correr al final; se puede volver a correr cuantas veces se quiera)
============================================================================
"""
from __future__ import annotations

import re
import shutil

import numpy as np

import config_revision as C
from comun import banner, leer_json

NIVEL = C.NIVEL
M: dict[str, str] = {}          # macros
VERSION = "pregrado (principal)" if NIVEL == "pregrado" else NIVEL


# ------------------------------------------------------------- formatos
def n(x) -> str:
    """Entero con separador de miles en LaTeX."""
    return f"{int(round(x)):,}".replace(",", "{,}")


def f3(x) -> str:
    return "---" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def f2(x) -> str:
    return "---" if x is None else f"{x:.2f}"


def f1(x) -> str:
    return "---" if x is None else f"{x:.1f}"


def f4(x) -> str:
    return "---" if x is None else f"{x:.4f}"


def pc(x, d=1) -> str:
    """Proporcion -> porcentaje sin el simbolo."""
    return "---" if x is None else f"{100 * x:.{d}f}"


def sg(x, d=4) -> str:
    return "---" if x is None else f"{x:+.{d}f}".replace("-", "$-$")


def macro(nombre: str, valor) -> None:
    assert re.fullmatch(r"R[A-Za-z]+", nombre), nombre
    # En modo rápido las cifras siguen en naranja: no sirven para el paper.
    M[nombre] = f"\\Rpend{{{valor}}}" if C.RAPIDO else str(valor)


def escribir_tabla(nombre: str, cuerpo: str) -> None:
    sufijo = "" if NIVEL == "pregrado" else f"_{NIVEL}"     # la sensibilidad no pisa las tablas principales
    ruta = C.OVERLEAF / "tablas" / f"{nombre}{sufijo}.tex"
    ruta.write_text(f"% generado por r11_exportar_latex.py ({VERSION})\n" + cuerpo, encoding="utf-8")
    print(f"  tabla -> {ruta.name}")


def r12() -> dict:
    """Salidas de r12_complementos (opcionales: si no existen, las tablas salen como antes)."""
    return leer_json("r12_complementos", obligatorio=False) or {}


def ci(par) -> str:
    return "" if not par or par[0] is None else f" [{f3(par[0])}, {f3(par[1])}]"


NIVELES_EN = {"PREGRADO": "Undergraduate", "MAESTRIA": "Master's", "SEGUNDA_ESPECIALIDAD": "Second specialisation",
              "DOCTORADO": "Doctorate"}
ETIQ_OTRO_NIVEL = {"MAESTRIA": "first enrolment in a master's programme",
                   "SEGUNDA_ESPECIALIDAD": "first enrolment in a second-specialisation programme",
                   "DOCTORADO": "first enrolment in a doctoral programme"}
LICENCIA_EN = {"LICENCIADA": "Licensed", "LEY_CREACION": "Operating under its law of creation",
               "DENEGADA": "Licence denied"}


# ------------------------------------------------------------- bloques
def bloque_poblacion():
    r0 = leer_json("r00_diagnostico", obligatorio=False)
    r1 = leer_json("r01_poblacion")
    if r0:
        macro("RnIngresantesTodos", n(r0["n_ingresantes_2020_2024_todos_niveles"]))
        macro("RpctPregradoIngresantes", pc(r0["pct_pregrado"]))
        # registros de matrícula (todos los niveles) con "Licencia Denegada": no son estudiantes
        macro("RnLicDiscrepReg", n(r0.get("licencia_discrepancias_viejo_vs_nuevo", 0)))
        macro("RnEgresoOtroNivel", n(r0["ingresantes_con_egreso_de_otro_nivel"]))
        macro("RnPregradoTodos", n(r0["nivel_ingresantes"].get("PREGRADO", 0)))
        filas = "\n".join(f"\\quad {NIVELES_EN.get(k, k.replace('_', ' ').title())} & {n(v)} \\\\"
                          for k, v in r0["nivel_ingresantes"].items())
        cuerpo = (f"\\multicolumn{{2}}{{@{{}}l}}{{\\textit{{(a) Entrants 2020--2024 by level of first enrolment}}}}\\\\\n"
                  f"All levels & {n(r0['n_ingresantes_2020_2024_todos_niveles'])} \\\\\n" + filas + "\n")
        v1 = leer_json("v01_trazabilidad", obligatorio=False)
        if v1:
            fp, ft, dh = v1["flujo_pregrado"], v1.get("flujo_todos") or {}, v1["desertores_holdout"]
            menos = fp["motivos_solo_r00"].get("first undergraduate enrolment in 2025", fp["solo_r00"])
            mas = fp["motivos_solo_r01"].get("first enrolment at another level", fp["solo_r01"])
            macro("RnFlujoMenos", n(menos)); macro("RnFlujoMas", n(mas))
            niv_mas = fp.get("solo_r01_nivel_primera_matricula", {})
            for clave, nom in (("MAESTRIA", "Mae"), ("SEGUNDA_ESPECIALIDAD", "Seg"), ("DOCTORADO", "Doc")):
                macro(f"RnFlujoMas{nom}", n(niv_mas.get(clave, 0)))
            sem = {int(k): v for k, v in dh["sin_registro_positivo_por_semestre_ultima"].items()}
            macro("RnDesHold", n(dh["trayectorias_dropout"]))
            macro("RnDesHoldPos", n(dh["estudiantes_con_registro_positivo"]))
            macro("RnDesHoldFuera", n(dh["sin_registro_positivo"]))
            macro("RnDesSemNueve", n(sem.get(9, 0))); macro("RnDesSemDiez", n(sem.get(10, 0)))
            rpe = {int(k): v for k, v in dh["registros_por_estudiante_positivo"].items()}
            macro("RnPosUnReg", n(rpe.get(1, 0))); macro("RnPosDosReg", n(rpe.get(2, 0)))
            macro("RnEdadSinGrupo", n(v1["edad_faltante_holdout"]["sin_grupo_edad"]))
            macro("RnLicDiscrep", n(v1["licencias"]["estudiantes_que_cambian"]))
            cuerpo += (f"\\midrule\n\\multicolumn{{2}}{{@{{}}l}}{{\\textit{{(b) Flow to the study population}}}}\\\\\n"
                       f"First enrolment undergraduate, recorded entry 2020--2024 & {n(fp['r00_pregrado'])} \\\\\n"
                       f"\\quad $-$ first undergraduate enrolment observed in 2025 & {n(menos)} \\\\\n"
                       f"\\quad $+$ first enrolment at another level, undergraduate entry 2020--2024 & {n(mas)} \\\\\n"
                       + "".join(f"\\qquad {ETIQ_OTRO_NIVEL.get(k, k)} & {n(v)} \\\\\n"
                                 for k, v in fp.get("solo_r01_nivel_primera_matricula", {}).items())
                       + f"Study population & {n(fp['r01_poblacion'])} \\\\\n"
                       f"\\quad Development cohorts 2021--2024 & {n(r1['n_dev'])} \\\\\n"
                       f"\\quad Hold-out cohort 2020 & {n(r1['n_hold'])} \\\\\n"
                       f"\\midrule\n\\multicolumn{{2}}{{@{{}}l}}{{\\textit{{(c) Dropouts in the 2020 hold-out}}}}\\\\\n"
                       f"Dropout trajectories & {n(dh['trayectorias_dropout'])} \\\\\n"
                       f"\\quad with a positive record at landmarks 1--8 & {n(dh['estudiantes_con_registro_positivo'])} \\\\\n"
                       f"\\quad last enrolment in the 9th semester, no positive record & {n(sem.get(9, 0))} \\\\\n"
                       f"\\quad last enrolment in the 10th semester, beyond the landmarks & {n(sem.get(10, 0))} \\\\\n"
                       f"Positive person--period records ($H{{=}}2$) & {n(dh['registros_positivos'])} \\\\\n"
                       f"\\quad students with one / two positive records & {n(rpe.get(1, 0))} / {n(rpe.get(2, 0))} \\\\\n")
            if ft:
                macro("RnTodosNiveles", n(ft["r01_todos"]))
                macro("RnTodosExcl", n(ft["solo_r00_primera_matricula_2025"]))
                cuerpo += (f"\\midrule\n\\multicolumn{{2}}{{@{{}}l}}{{\\textit{{(d) All-levels sensitivity population (Table~\\ref{{tabS:sens}})}}}}\\\\\n"
                           f"Entrants 2020--2024, all levels & {n(ft['r00_todos'])} \\\\\n"
                           f"\\quad $-$ first enrolment observed in 2025 & {n(ft['solo_r00_primera_matricula_2025'])} \\\\\n"
                           f"Sensitivity population & {n(ft['r01_todos'])} \\\\\n")
        else:
            macro("RnLicDiscrep", n(r1.get("licencia_estado", {}).get("DENEGADA", 0)))
        escribir_tabla("tabS_niveles", cuerpo)
    macro("RnEst", n(r1["n_estudiantes"]))
    macro("RnDev", n(r1["n_dev"]))
    macro("RnHold", n(r1["n_hold"]))
    macro("RnDevPP", n(r1["pp_h2_dev_filas"]))
    fr = (r1.get("frontera") or {}).get("h2")
    if fr:
        macro("RnFronteraDev", n(fr["filas_excluidas_dev"]))
        macro("RtasaFrontera", pc(fr["tasa_excluidas"]))
    macro("RnHoldPP", n(r1["pp_h2_hold_filas"]))
    macro("RnPPtotal", n(r1["pp_h2_dev_filas"] + r1["pp_h2_hold_filas"]))
    macro("RtasaDev", pc(r1["pp_h2_dev_tasa"]))
    macro("RtasaHold", pc(r1["pp_h2_hold_tasa"]))
    macro("RtasaTotal", pc(r1["pp_h2_total_tasa"]))
    macro("RtasaHunoHold", pc(r1["pp_h1_hold_tasa"]))
    macro("RpctDropDev", pc(r1["dev_pct_dropout_clas"]))
    macro("RpctDropHold", pc(r1["hold_pct_dropout_clas"]))
    macro("RpctCensTotal", pc(r1["total_pct_censura"]))
    macro("RpctCensHold", pc(r1["hold_pct_censura"]))
    cen = r1["censura_activos_2025II"] + r1["censura_ventana_insuficiente"]
    macro("RcensActivos", pc(r1["censura_activos_2025II"] / max(cen, 1)))
    macro("RcensVentana", pc(r1["censura_ventana_insuficiente"] / max(cen, 1)))
    macro("RnCensTotal", n(cen))
    macro("RedadCens", f"{r1['edad_media_censurados']:.1f}")
    macro("RedadClas", f"{r1['edad_media_clasificables']:.1f}")
    macro("RcovidCens", pc(r1["covid_censurados"]))
    macro("RcovidClas", pc(r1["covid_clasificables"]))
    macro("RedadFaltEst", n(r1["edad_faltante_estudiantes"]))
    macro("RedadFaltPctEst", pc(r1["edad_faltante_pct_estudiantes"], 2))
    macro("RedadFaltFilas", n(r1["edad_faltante_filas_h2"]))
    macro("RedadFaltPctFilas", pc(r1["edad_faltante_pct_filas_h2"], 2))
    macro("RpctLicenciada", pc(r1["pct_licenciada"]))
    macro("RpctPrivada", pc(r1["pct_privada"]))
    macro("RphiLicPriv", f2(r1["phi_licensed_private"]))
    macro("RnInst", n(r1.get("instituciones_total", 0)))
    macro("RnInstPub", n(r1.get("instituciones_publicas", 0)))
    macro("RnInstPriv", n(r1.get("instituciones_privadas", 0)))
    macro("RnDept", n(r1["n_categorias_department"]))
    macro("RnField", n(r1["n_categorias_field"]))
    macro("RnEgresosPrevios", n(r1["egresos_descartados_fecha_previa"]))
    rl = {int(k): v for k, v in r1["en_riesgo_por_landmark_dev"].items()}
    macro("RriesgoTuno", n(rl.get(1, 0)))
    macro("RriesgoTocho", n(rl.get(max(rl), 0)))
    pl = {int(k): v for k, v in r1["prevalencia_h2_por_landmark_dev"].items()}
    tarde = [pl[t] for t in pl if t >= 6]
    macro("RprevTardeMin", pc(min(tarde)) if tarde else "---")
    macro("RprevTardeMax", pc(max(tarde)) if tarde else "---")

    def fila(et, a, b, c):
        return f"{et} & {a} & {b} & {c} \\\\\n"
    cuerpo = (fila("Entrants (students)", n(r1["n_dev"]), n(r1["n_hold"]), n(r1["n_estudiantes"]))
              + fila("Classifiable trajectories", n(r1["dev_clasificables"]), n(r1["hold_clasificables"]),
                     n(r1["total_clasificables"]))
              + fila("\\quad Dropout", f"{n(r1['dev_dropout'])} ({pc(r1['dev_pct_dropout_clas'])}\\%)",
                     f"{n(r1['hold_dropout'])} ({pc(r1['hold_pct_dropout_clas'])}\\%)", n(r1["total_dropout"]))
              + fila("\\quad Completion", n(r1["dev_completion"]), n(r1["hold_completion"]),
                     n(r1["total_completion"]))
              + fila("Censored trajectories", f"{n(r1['dev_censored'])} ({pc(r1['dev_pct_censura'])}\\%)",
                     f"{n(r1['hold_censored'])} ({pc(r1['hold_pct_censura'])}\\%)",
                     f"{n(r1['total_censored'])} ({pc(r1['total_pct_censura'])}\\%)")
              + fila("Person--period records ($H{=}2$, complete)", n(r1["pp_h2_dev_filas"]),
                     n(r1["pp_h2_hold_filas"]), n(r1["pp_h2_dev_filas"] + r1["pp_h2_hold_filas"]))
              + fila("Within-horizon dropout rate ($H{=}2$)", f"{pc(r1['pp_h2_dev_tasa'])}\\%",
                     f"{pc(r1['pp_h2_hold_tasa'])}\\%", f"{pc(r1['pp_h2_total_tasa'])}\\%")
              + fila("Entry cohorts", "2021--2024", "2020", "2020--2024")
              + fila("Institutions (public / private)", "", "",
                     f"{n(r1.get('instituciones_total', 0))} ({n(r1.get('instituciones_publicas', 0))} / "
                     f"{n(r1.get('instituciones_privadas', 0))})"))
    cc = r12().get("comparacion_conjuntos")
    if cc:
        d, h_, t_ = cc["dev"], cc["hold"], cc["total"]
        cuerpo += "\\midrule\n" + fila("Entry age, mean (SD)", *(f"{x['edad_media']:.1f} ({x['edad_sd']:.1f})" for x in (d, h_, t_)))
        if "mujeres" in d:
            cuerpo += fila("Female (\\%)", *(pc(x["mujeres"]) for x in (d, h_, t_)))
        cuerpo += fila("Private university (\\%)", *(pc(x["privada"]) for x in (d, h_, t_)))
        cuerpo += fila("Missing entry age (\\%)", *(pc(x["edad_faltante"], 2) for x in (d, h_, t_)))
    escribir_tabla("tab_poblacion", cuerpo)
    # SM: censura y MAR
    escribir_tabla("tabS_censura",
                   f"Still enrolled in 2025-II & {n(r1['censura_activos_2025II'])} & {pc(r1['censura_activos_2025II'] / max(cen, 1))} \\\\\n"
                   f"Insufficient observation window (last enrolment 2025-I) & {n(r1['censura_ventana_insuficiente'])} & {pc(r1['censura_ventana_insuficiente'] / max(cen, 1))} \\\\\n"
                   f"\\midrule\nTotal censored & {n(cen)} & 100.0 \\\\\n")
    escribir_tabla("tabS_mar",
                   f"Entry age (years) & {r1['edad_media_censurados']:.1f} & {r1['edad_media_clasificables']:.1f} \\\\\n"
                   f"COVID-19 cohort (\\%) & {pc(r1['covid_censurados'])} & {pc(r1['covid_clasificables'])} \\\\\n"
                   f"Private institution (\\%) & {pc(r1['privada_censurados'])} & {pc(r1['privada_clasificables'])} \\\\\n"
                   f"Licensed institution (\\%) & {pc(r1['licenciada_censurados'])} & {pc(r1['licenciada_clasificables'])} \\\\\n"
                   f"\\midrule\n$N$ & {n(r1['total_censored'])} & {n(r1['total_clasificables'])} \\\\\n")
    # cotas extremas de la prevalencia de abandono (antes SM Tabla S9)
    N, D, Ce = r1["n_estudiantes"], r1["total_dropout"], r1["total_censored"]
    macro("RboundCC", f3(D / max(r1["total_clasificables"], 1)))
    macro("RboundBest", f3(D / max(N, 1)))
    macro("RboundWorst", f3((D + Ce) / max(N, 1)))
    lic = r1["licencia_estado"]
    escribir_tabla("tabS_licencia", "".join(f"{LICENCIA_EN.get(k, k)} & {n(v)} \\\\\n" for k, v in lic.items()))


def bloque_desbalance():
    r2 = leer_json("r02_desbalance")
    m = r2["metricas"]
    macro("RdesbElegido", "unweighted" if r2["elegido"] == "none" else "class-weighted")
    for k, nom in (("balanced", "Bal"), ("none", "None")):
        if k in m:
            macro(f"RaucOOF{nom}", f4(m[k]["AUC_oof"]))
            macro(f"ReceQ{nom}", f3(m[k]["ECE_cruda_q"]))
    et = {"balanced": "Class weighting", "none": "No weighting", "smote": "SMOTE (training folds only)"}
    escribir_tabla("tabS_desbalance", "".join(
        f"{et[k]} & {f4(v['AUC_oof'])} & {f3(v['PR_AUC_oof'])} & {f3(v['ECE_cruda'])} & "
        f"{f3(v['ECE_cruda_q'])} & {f4(v['Brier_crudo'])} \\\\\n" for k, v in m.items()))


def bloque_modelo():
    r3 = leer_json("r03_modelo_final")
    pr = r3["principal"]
    mo, ic, eu = r3["modelos"], r3["ic_principal"], r3["en_umbral"]
    macro("RaucHO", f3(mo[pr]["AUC"]))
    macro("RaucHOlo", f3(ic["AUC"][0])); macro("RaucHOhi", f3(ic["AUC"][1]))
    macro("RprHO", f3(mo[pr]["PR_AUC"]))
    macro("RprHOlo", f3(ic["PR_AUC"][0])); macro("RprHOhi", f3(ic["PR_AUC"][1]))
    macro("ReceHO", f3(mo[pr]["ECE_cal"])); macro("ReceCrudaHO", f3(mo[pr]["ECE_cruda"]))
    macro("ReceQHO", f3(mo[pr]["ECE_q_cal"]))
    macro("ReceQHOlo", f3(ic["ECE_q"][0])); macro("ReceQHOhi", f3(ic["ECE_q"][1]))
    macro("RbrierHO", f4(mo[pr]["Brier"]))
    macro("Rumbral", f3(r3["umbral"]))
    macro("RsensHO", f3(eu["Sens"])); macro("RespHO", f3(eu["Spec"]))
    macro("RfnrHO", f3(eu["FNR"])); macro("RfoneHO", f3(eu["F1"])); macro("RmccHO", f3(eu["MCC"]))
    macro("RcalInt", sg(r3["calib_intercepto"], 3)); macro("RcalSlope", f3(r3["calib_pendiente"]))
    for nom, clave in (("LR", "LogisticRegression"), ("RF", "RandomForest"), ("XGB", "XGBoost"), ("MLP", "MLP")):
        macro(f"Rauc{nom}", f3(mo[clave]["AUC"]))
    tk = {round(b["k"], 2): b for b in r3["topk"]}
    for k, nom in ((0.05, "Cinco"), (0.10, "Diez"), (0.20, "Veinte")):
        macro(f"Rtop{nom}Rec", pc(tk[k]["recall"])); macro(f"Rtop{nom}Prec", pc(tk[k]["precision"]))
    lm = {f["landmark_t"]: f for f in r3["por_landmark"]}
    macro("RaucTuno", f3(lm[min(lm)]["AUC"]))
    pico = {t: lm[t]["AUC"] for t in lm if 2 <= t <= 4}
    if pico:
        macro("RaucPicoMin", f3(min(pico.values()))); macro("RaucPicoMax", f3(max(pico.values())))
        macro("RaucPicoT", str(max(pico, key=pico.get)))
    tarde = [lm[t]["AUC"] for t in lm if t >= 5]
    macro("RaucTardeMin", f3(min(tarde)) if tarde else "---")
    macro("RaucTardeMax", f3(max(tarde)) if tarde else "---")
    macro("RaucLmMin", f3(min((f["AUC"] for f in lm.values() if f["AUC"] is not None), default=None)))
    lmv = {t: f["AUC"] for t, f in lm.items() if f["AUC"] is not None}
    if lmv:
        macro("RaucLmMax", f3(max(lmv.values())))
        macro("RaucLmMaxT", str(max(lmv, key=lmv.get))); macro("RaucLmMinT", str(min(lmv, key=lmv.get)))
    eq = [f["ECE_q"] for f in lm.values()]
    macro("ReceLmMin", f3(min(eq))); macro("ReceLmMax", f3(max(eq)))
    c2 = r3["rf_vs_xgb"]["H2"]
    macro("RdifHdos", sg(c2["dif"], 5)); macro("RdifHdosLo", sg(c2["dif_ic"][0], 5)); macro("RdifHdosHi", sg(c2["dif_ic"][1], 5))
    if "H1" in r3["rf_vs_xgb"]:
        c1 = r3["rf_vs_xgb"]["H1"]
        macro("RdifHuno", sg(c1["dif"], 5)); macro("RdifHunoLo", sg(c1["dif_ic"][0], 5)); macro("RdifHunoHi", sg(c1["dif_ic"][1], 5))
    macro("RnHoldEst", n(r3["n_hold_estudiantes"]))
    macro("RclassWeight", "no class weighting" if r3["class_weight"] is None else "class weighting")

    nombres = {"LogisticRegression": "Logistic Regression", "RandomForest": "Random Forest$^\\star$",
               "XGBoost": "XGBoost", "MLP": "MLP"}
    # Referencia sin capacidad predictiva (Letelier-Sanz et al., 2026): AUC 0.5,
    # PR-AUC = tasa base, Brier = p(1-p). Reemplaza al antiguo "piso operativo" 0.78.
    base = r3["prevalencia_hold"]
    escribir_tabla("tab_modelos", "".join(
        f"{nombres[k]} & {f3(v['AUC'])} & {f3(v['PR_AUC'])} & {f3(v['ECE_cruda'])} & {f3(v['ECE_cal'])} "
        f"& {f4(v['Brier'])} \\\\\n" for k, v in mo.items())
        + f"\\midrule\nNo-skill reference (base rate) & 0.500 & {f3(base)} & --- & --- & {f4(base * (1 - base))} \\\\\n")
    prec_t = eu["TP"] / max(eu["TP"] + eu["FP"], 1)
    filas = (f"Threshold $t^{{*}}={f3(r3['umbral'])}$ & {n(eu['TP'] + eu['FP'])} & {n(eu['TP'])} & {n(eu['FP'])} "
             f"& {n(eu['FN'])} & {f3(prec_t)} & {f1(prec_t / base)} & {f3(eu['Sens'])} & --- & --- \\\\\n")
    for b in r3["topk"]:
        filas += (f"Top {int(round(100 * b['k']))}\\% & {n(b['marcados'])} & {n(b['TP'])} & {n(b['FP'])} & {n(b['FN'])} "
                  f"& {f3(b['precision'])} & {f1(b['precision'] / base)} & {f3(b['recall'])} "
                  f"& {f3(b['p_media_banda'])} & {f3(b['y_obs_banda'])} \\\\\n")
    escribir_tabla("tab_operacion", filas)
    macro("RliftDiez", f1(tk[0.10]["precision"] / base))
    macro("RprevHO", pc(base))
    icl = {f["landmark_t"]: f for f in r12().get("ic_landmark", [])}
    escribir_tabla("tab_landmark", "".join(
        f"Semester {f['landmark_t']} & {n(f['N'])} & {pc(f['prevalencia'])} & "
        f"{f3(f['AUC'])}{ci(icl.get(f['landmark_t'], {}).get('AUC_ic'))} & {f3(f['PR_AUC'])} "
        f"& {f3(f['F1'])} & {f3(f['Sens'])} & {f3(f['Spec'])} & {f3(f['ECE_q'])} \\\\\n"
        for f in r3["por_landmark"]))
    macro("RtotalPositivosHO", n(eu["TP"] + eu["FN"]))


def bloque_robustez():
    r4 = leer_json("r04_robustez")
    ro = r4["rolling_origin"]
    rf = [f for f in ro if f["modelo"] == "RandomForest"]
    xg = {f["test"]: f for f in ro if f["modelo"] == "XGBoost"}
    nombres = {2021: "Uno", 2022: "Dos", 2023: "Tres", 2024: "Cuatro"}
    for f in rf:
        macro(f"Rro{nombres[f['test']]}", f3(f["AUC"]))
        macro(f"RroComun{nombres[f['test']]}", f3(f["AUC_landmarks_comunes"]))
    macro("RroMin", f3(min(f["AUC"] for f in rf))); macro("RroMax", f3(max(f["AUC"] for f in rf)))
    icr = {f["test"]: f for f in r12().get("ic_rolling", [])}

    def conf(f):
        c = icr.get(f["test"])
        return (f"train {f['train']} $\\to$ test {f['test']}"
                + (f" ({n(c['n'])} records, {n(c['eventos'])} events)" if c else ""))
    filas = "".join(f"Rolling-origin & {conf(f)} & {f3(f['AUC'])}{ci(icr.get(f['test'], {}).get('AUC_ic'))} & "
                    f"{f3(xg.get(f['test'], {}).get('AUC'))} & {f3(f['AUC_landmarks_comunes'])}"
                    f"{ci(icr.get(f['test'], {}).get('AUC_comun_ic'))} \\\\\n" for f in rf)
    ins = r4.get("institucional")
    if ins:
        macro("RinstMedia", f3(ins["AUC_media"])); macro("RinstMin", f3(ins["AUC_min"]))
        macro("RinstMax", f3(ins["AUC_max"])); macro("RinstFuera", n(ins["instituciones_fuera"]))
        macro("RinstTotal", n(ins["n_instituciones"]))
        filas += (f"Institutional & 5 random splits, {ins['instituciones_fuera']}/{ins['n_instituciones']} "
                  f"institutions withheld (mean; range {f3(ins['AUC_min'])}--{f3(ins['AUC_max'])}) & "
                  f"{f3(ins['AUC_media'])} & --- & --- \\\\\n")
    ab = r4["ablacion_covid"]
    macro("RcovidCon", f3(ab["AUC_con"])); macro("RcovidSin", f3(ab["AUC_sin"]))
    macro("RcovidDelta", sg(ab["delta"], 3))
    filas += (f"Ablation (dev.\\ CV) & with \\texttt{{COVID\\_COHORT}} & {f3(ab['AUC_con'])} & --- & --- \\\\\n"
              f"Ablation (dev.\\ CV) & without \\texttt{{COVID\\_COHORT}} & {f3(ab['AUC_sin'])} & --- & --- \\\\\n")
    escribir_tabla("tab_robustez", filas)
    tm = r4["sensibilidad_tmax"]
    macro("RtmaxSeis", f3(tm["AUC_tmax6"])); macro("RtmaxOcho", f3(tm["AUC_tmax8"]))
    lm = r4["rolling_origin_por_landmark"]
    tests = sorted({f["test"] for f in lm})
    ts = sorted({f["landmark_t"] for f in lm})
    d = {(f["test"], f["landmark_t"]): f["AUC"] for f in lm if f["modelo"] == "RandomForest"}
    escribir_tabla("tabS_rolling_landmark", "".join(
        f"{te} & " + " & ".join(f3(d.get((te, t))) for t in ts) + " \\\\\n" for te in tests))
    escribir_tabla("tabS_rolling_landmark_header",
                   "Test cohort & " + " & ".join(f"$t={t}$" for t in ts) + " \\\\\n")


def bloque_equidad():
    r5 = leer_json("r05_equidad")
    g = r5["grupos"]
    filas = ""
    prev = None
    for f in g:
        at = f["atributo"] if f["atributo"] != prev else ""
        prev = f["atributo"]
        filas += (f"{at} & {f['grupo'].replace('<=', '$\\leq$')} & {n(f['n'])} & {pc(f['prevalencia'])} & "
                  f"{f3(f['AUC'])} [{f3(f['AUC_ic_lo'])}, {f3(f['AUC_ic_hi'])}] & {f3(f['FNR'])} & "
                  f"{f3(f['ECE_q'])} & {f3(f['sel'])} & {f3(f['exh_dentro'])} \\\\\n")
    escribir_tabla("tab_equidad", filas)
    b = {x["atributo"]: x for x in r5["brechas"]}
    nom = {"Sex": "Sexo", "Disability": "Disc", "Nationality": "Nac", "Age group": "Edad", "Sector": "Sector"}
    for k, v in b.items():
        macro(f"Rbrecha{nom[k]}", f3(v["brecha_AUC"]))
        macro(f"Rbrecha{nom[k]}Lo", f3(v["ic"][0])); macro(f"Rbrecha{nom[k]}Hi", f3(v["ic"][1]))
    macro("RbrechaECEmax", f3(max((v["brecha_ECE"] for v in b.values() if v["brecha_ECE"] is not None), default=None)))
    macro("RaucSoloEdad", f3(r5["auc_solo_edad"]))
    macro("RaucGlobalEq", f3(r5["auc_global"]))
    edad = [f for f in g if f["atributo"] == "Age group"]
    if edad:
        va = [f["AUC"] for f in edad if f["AUC"] is not None]
        macro("RaucEdadMin", f3(min(va)) if va else "---"); macro("RaucEdadMax", f3(max(va)) if va else "---")
        joven = next((f for f in edad if f["grupo"] == "<=20"), edad[0])
        macro("RselJoven", f3(joven["sel"])); macro("RexhJoven", f3(joven["exh_dentro"]))
        macro("RfnrJoven", f3(joven["FNR"]))
    pub = next((f for f in g if f["atributo"] == "Sector" and f["grupo"] == "Public"), None)
    if pub:
        macro("RselPublico", f3(pub["sel"])); macro("RfnrPublico", f3(pub["FNR"]))
    for f in g:
        if f["atributo"] == "Sector":
            macro("RaucPublico" if f["grupo"] == "Public" else "RaucPrivado", f3(f["AUC"]))
        if f["atributo"] == "Nationality" and f["grupo"] == "Foreign":
            macro("RaucExtranjero", f3(f["AUC"]))
    escribir_tabla("tabS_tpr_fpr", "".join(
        f"{f['atributo']} & {f['grupo'].replace('<=', '$\\leq$')} & {n(f['n'])} & {f3(f['TPR'])} & {f3(f['FPR'])} "
        f"& {f3(f['ECE'])} & {f3(f['ECE_q'])} \\\\\n" for f in g))
    abr = {k.split(" (")[0]: v for k, v in r12().get("abroca", {}).items()}
    abr["Age group"] = abr.get("Age")
    escribir_tabla("tabS_brechas", "".join(
        f"{v['atributo']} & {f3(v['brecha_AUC'])} [{f3(v['ic'][0])}, {f3(v['ic'][1])}] & "
        f"{v.get('conclusion', 'yes' if v['supera_criterio'] else 'no')} & {f3(abr.get(v['atributo']))} & "
        f"{f3(v['brecha_FNR'])} & {f3(v['brecha_ECE'])} & "
        f"{f3(v['brecha_sel'])} \\\\\n" for v in r5["brechas"]))
    escribir_tabla("tabS_interseccional", "".join(
        f"{f['sector']} & {f['edad'].replace('<=', '$\\leq$')} & {n(f['n'])} & {pc(f['prevalencia'])} & {f3(f['AUC'])} "
        f"& {f3(f['sel'])} & {f3(f['exh_dentro'])} \\\\\n" for f in r5["interseccional"]))


def bloque_calibracion():
    r6 = leer_json("r06_calibracion")
    macro("ReceQplatt", f3(r6["platt"]["ECE_q"])); macro("ReceQiso", f3(r6["isotonica"]["ECE_q"]))
    macro("ReceUplatt", f3(r6["platt"]["ECE"])); macro("ReceUiso", f3(r6["isotonica"]["ECE"]))
    b10, i10 = r6["platt"]["bandas"][1], r6["isotonica"]["bandas"][1]
    macro("RtopDiezPred", f3(b10["p_media_banda"])); macro("RtopDiezObs", f3(b10["y_obs_banda"]))
    macro("RtopDiezPredIso", f3(i10["p_media_banda"])); macro("RtopDiezObsIso", f3(i10["y_obs_banda"]))
    filas = ""
    for et, clave in (("Platt", "platt"), ("Isotonic", "isotonica")):
        for b in r6[clave]["bandas"]:
            filas += (f"{et} & Top {int(round(100 * b['k']))}\\% & {f3(b['p_media_banda'])} & "
                      f"{f3(b['y_obs_banda'])} \\\\\n")
    escribir_tabla("tabS_calibracion_bandas", filas)
    escribir_tabla("tabS_calibracion_landmark", "".join(
        f"{f['landmark_t']} & {n(f['n'])} & {f3(f['y_obs'])} & {f3(f['p_media'])} & {f3(f['ECE'])} & {f3(f['ECE_q'])} \\\\\n"
        for f in r6["por_landmark"]))


def bloque_riesgo_discreto():
    r7 = leer_json("r07_riesgo_discreto")
    nom = {"2020": "Veinte", "2021": "Veintiuno", "2023": "Veintitres"}
    filas = ""
    for f in r7["cohortes_or"]:
        anio = f["termino"].split("T.")[-1].rstrip("]")
        macro(f"RorCoh{nom[anio]}", f3(f["OR"]))
        macro(f"RorCoh{nom[anio]}Lo", f3(f["lo"])); macro(f"RorCoh{nom[anio]}Hi", f3(f["hi"]))
        filas += f"Entry cohort {anio} (ref.\\ 2022) & {f3(f['OR'])} & [{f3(f['lo'])}, {f3(f['hi'])}] \\\\\n"
    c = r7["covid_or"]
    macro("RorCovid", f3(c["OR"])); macro("RorCovidLo", f3(c["lo"])); macro("RorCovidHi", f3(c["hi"]))
    filas += ("\\midrule\n\\multicolumn{3}{@{}l}{\\textit{Alternative specification}}\\\\\n"
              f"COVID cohort (2020--2021 vs.\\ 2022--2023) & {f3(c['OR'])} & [{f3(c['lo'])}, {f3(c['hi'])}] \\\\\n"
              "\\midrule\n\\multicolumn{3}{@{}l}{\\textit{Entry covariates (main specification)}}\\\\\n")
    et = {"ENTRY_AGE": "Entry age (per year)", "IS_PRIVATE": "Private university",
          "LICENSED": "SUNEDU-licensed", "gap_t": "Prior stop-out with return"}
    nomc = {"ENTRY_AGE": "RorEdad", "IS_PRIVATE": "RorPriv", "LICENSED": "RorLic", "gap_t": "RorGap"}
    for f in r7["covariables_or"]:
        if f["termino"] in nomc:
            macro(nomc[f["termino"]], f3(f["OR"]) if f["termino"] == "ENTRY_AGE" else f2(f["OR"]))
        if f["termino"] in et:
            filas += f"{et[f['termino']]} & {f3(f['OR'])} & [{f3(f['lo'])}, {f3(f['hi'])}] \\\\\n"
    escribir_tabla("tab_riesgo_discreto", filas)
    macro("RnFilasHaz", n(r7["n_filas"])); macro("RnEstHaz", n(r7["n_estudiantes"]))
    macro("RtasaHaz", pc(r7["tasa"], 2))
    macro("RnEventosHaz", n(round(r7["n_filas"] * r7["tasa"])))


def bloque_cif():
    r8 = leer_json("r08_cif")
    pub = {f["t"]: f for f in r8["Public"]}
    pri = {f["t"]: f for f in r8["Private"]}
    tot = {f["t"]: f for f in r8["Overall"]}
    tmax = max(tot)
    macro("RcifDropPubDos", f3(pub[2]["dropout"])); macro("RcifDropPrivDos", f3(pri[2]["dropout"]))
    macro("RcifDropPubDiez", f3(pub[tmax]["dropout"])); macro("RcifDropPrivDiez", f3(pri[tmax]["dropout"]))
    macro("RcifCompPubDiez", f3(pub[tmax]["completion"])); macro("RcifCompPrivDiez", f3(pri[tmax]["completion"]))
    macro("RcifDropTotDiez", f3(tot[tmax]["dropout"])); macro("RcifCompTotDiez", f3(tot[tmax]["completion"]))
    macro("RcifDropTotDos", f3(tot[2]["dropout"]))
    escribir_tabla("tabS_cif", "".join(
        f"{t} & {f3(pri[t]['dropout'])} & {f3(pub[t]['dropout'])} & {f3(pri[t]['completion'])} & "
        f"{f3(pub[t]['completion'])} \\\\\n" for t in sorted(tot) if t % 2 == 0))


def bloque_shap():
    r9 = leer_json("r09_shap")
    tb = r9["tabla"]
    macro("RshapUnoNom", tb[0]["descripcion"].lower().replace("$n_i^{(t)}$", "$n_i^{(t)}$"))
    macro("RshapUnoPct", f"{tb[0]['pct']:.1f}")
    macro("RshapDosNom", tb[1]["descripcion"].lower())
    macro("RshapDosPct", f"{tb[1]['pct']:.1f}")
    macro("RnShap", n(r9["n_muestra"]))
    perm = {p["variable"]: p for p in r9["permutacion"]}
    escribir_tabla("tabS_shap", "".join(
        f"{i + 1} & \\texttt{{{f['variable'].replace('_', '\\_')}}} & {f['descripcion'].replace(' (control)', '')} & {f4(f['shap'])} & "
        f"{f['pct']:.1f} & {f4(perm.get(f['variable'], {}).get('delta_auc'))} \\\\\n" for i, f in enumerate(tb)))


def bloque_contaminacion():
    r10 = leer_json("r10_contaminacion")
    filas = "".join(f"{f['corte']} & {n(f['etiquetados'])} & {pc(f['tasa_stopout'])}\\% & "
                    f"{pc(f['tasa_espuria_verificada'])}\\% & {n(f['de_ellos_egresados'])} \\\\\n"
                    for f in r10["contaminacion"])
    rs = r10.get("contaminacion_resumen")
    if rs:
        filas += (f"\\midrule\nMedian & & {pc(rs['stopout_mediana'])}\\% & {pc(rs['verif_mediana'])}\\% & \\\\\n"
                  f"Range & & {pc(rs['stopout_min'])}--{pc(rs['stopout_max'])}\\% & "
                  f"{pc(rs['verif_min'])}--{pc(rs['verif_max'])}\\% & \\\\\n")
        macro("RcontSOmin", pc(rs["stopout_min"])); macro("RcontSOmax", pc(rs["stopout_max"]))
        macro("RcontSOmed", pc(rs["stopout_mediana"])); macro("RcontVmin", pc(rs["verif_min"]))
        macro("RcontVmax", pc(rs["verif_max"])); macro("RcontVmed", pc(rs["verif_mediana"]))
        macro("RcontNcortes", str(rs["n_cortes"])); macro("RcontPrimer", rs["primer_corte"])
        macro("RcontUltimo", rs["ultimo_corte"])
    escribir_tabla("tab_contaminacion", filas)
    v = r10["ventanas_no_retorno"]
    macro("RventanaUno", f3(v["w1"])); macro("RventanaDos", f3(v["w2"])); macro("RventanaTres", f3(v["w3"]))


def bloque_sensibilidad_niveles():
    """Si existe la corrida REV_NIVEL=todos, tabla SM de comparacion."""
    filas = ""
    for nivel, et in (("pregrado", "Undergraduate only (main)"), ("todos", "All academic levels (previous population)")):
        r1 = leer_json("r01_poblacion", nivel=nivel, obligatorio=False)
        r3 = leer_json("r03_modelo_final", nivel=nivel, obligatorio=False)
        if r1 and r3:
            pr = r3["principal"]
            filas += (f"{et} & {n(r1['n_estudiantes'])} & {pc(r1['pp_h2_hold_tasa'])}\\% & "
                      f"{f3(r3['modelos'][pr]['AUC'])} & {f3(r3['modelos'][pr]['PR_AUC'])} & "
                      f"{f3(r3['modelos'][pr]['ECE_q_cal'])} \\\\\n")
    if filas:
        escribir_tabla("tabS_sensibilidad_niveles", filas)


def revisar_macros_usadas():
    usadas = set()
    for doc in ("main.tex", "supplementary.tex"):
        p = C.OVERLEAF / doc
        if p.exists():
            usadas |= set(re.findall(r"\\(R[A-Za-z]+)\b", p.read_text(encoding="utf-8")))
    usadas -= {"Rpend", "Require", "Return", "Rmacros"}
    faltan = sorted(u for u in usadas if u not in M)
    if faltan:
        print("\n  [AVISO] macros usadas en el texto sin valor calculado:", ", ".join(faltan))
    return faltan


def bloque_complementos():
    r = r12()
    if not r:
        raise SystemExit("falta r12_complementos (correr python r12_complementos.py)")
    al = r.get("alcance", {})
    filas = ""
    for nom, et in (("Overall", "Overall"), ("Public", "Public universities"), ("Private", "Private universities")):
        a = al.get(nom)
        if not a:
            continue
        filas += (f"{et} & {n(a['n_desertores'])} & {pc(a['alerta_a_tiempo_top10'])} & {pc(a['nunca_alerta_top10'])} & "
                  f"{pc(a['alerta_a_tiempo_umbral'])} & {pc(a['nunca_alerta_umbral'])} & "
                  f"{pc(a['salida_en_dos_primeros_semestres'])} \\\\\n")
        clave = {"Overall": "Tot", "Public": "Pub", "Private": "Priv"}[nom]
        macro(f"RalcNunca{clave}", pc(a["nunca_alerta_top10"]))
        macro(f"RalcTiempo{clave}", pc(a["alerta_a_tiempo_top10"]))
        macro(f"RalcPrimeros{clave}", pc(a["salida_en_dos_primeros_semestres"]))
    escribir_tabla("tabS_alcance", filas)

    et = r.get("equidad_tiempo", [])
    r5b = {x["atributo"]: x for x in (leer_json("r05_equidad", obligatorio=False) or {}).get("brechas", [])}
    filas = ""
    for f in et:
        if "hold-out" in f["conjunto"] and f["atributo"] in r5b:
            b5 = r5b[f["atributo"]]       # un solo IC por estimación: el de la Tabla S16
            f = dict(f, brecha=b5["brecha_AUC"], ic=b5["ic"], conclusion=b5.get("conclusion", f["conclusion"]))
        g = f["auc_por_grupo"]
        orden = {"<=20": 0, "21-25": 1, "26+": 2, "Public": 0, "Private": 1}
        grupos = "; ".join(f"{k.replace('<=', '$\\leq$').replace('_', ' ')} {f3(v)}"
                           for k, v in sorted(g.items(), key=lambda kv: orden.get(kv[0], 9)))
        filas += (f"{f['conjunto']} & {f['atributo']} & {grupos} & {f3(f['brecha'])}{ci(f['ic'])} & "
                  f"{f['conclusion'] or '---'} \\\\\n")
    escribir_tabla("tabS_equidad_tiempo", filas)
    sec = [f["brecha"] for f in et if f["atributo"] == "Sector" and "rolling" in f["conjunto"] and f["brecha"] is not None]
    if sec:
        macro("RbrechaSectorRoMin", f3(min(sec))); macro("RbrechaSectorRoMax", f3(max(sec)))
    eda = [f["brecha"] for f in et if f["atributo"] == "Age group" and "rolling" in f["conjunto"] and f["brecha"] is not None]
    if eda:
        macro("RbrechaEdadRoMin", f3(min(eda))); macro("RbrechaEdadRoMax", f3(max(eda)))
    ab = r.get("abroca", {})
    for k, nom in (("Sector", "Sector"), ("Age", "Edad"), ("Sex", "Sexo")):
        v = next((x for kk, x in ab.items() if kk.startswith(k)), None)
        if v is not None:
            macro(f"Rabroca{nom}", f3(v))

    ins = r.get("instituciones", {})
    if ins:
        macro("RinstN", n(ins["n_instituciones"])); macro("RinstEmin", n(ins["E_min"]))
        for s_, nom in (("Public", "Pub"), ("Private", "Priv")):
            if s_ in ins:
                x = ins[s_]
                macro(f"RinstOE{nom}", f2(x["OE_agregada"]))
                macro(f"RinstFuera{nom}", pc(x["pct_sobre95"] + x["pct_bajo95"], 0))
                macro(f"RinstN{nom}", n(x["n"]))
        src = C.FIGURAS / "fig_instituciones.png"
        if src.exists() and NIVEL == "pregrado":
            shutil.copy2(src, C.OVERLEAF / "figures" / "fig_instituciones.png")
            print("  figura -> figures/fig_instituciones.png")

    sb = r.get("shap_bloques", {}).get("pct_por_bloque", {})
    for k, nom in (("Enrolment trajectory", "Tray"), ("Entry age", "Edad"),
                   ("Institution, programme and location", "Inst"), ("Entry cohort", "Coh")):
        if k in sb:
            macro(f"RshapBloque{nom}", f"{sb[k]:.1f}")

    cc = r.get("cif_cohortes", {})
    if cc:
        filas = ""
        for coh, curva in cc.items():
            filas += f"{coh} & " + " & ".join(f"{f3(x['dropout'])} [{f3(x['lo'])}, {f3(x['hi'])}]" for x in curva) + " \\\\\n"
            c = {x["t"]: x for x in curva}
            macro(f"RcifCoh{'Veinte' if coh == '2020' else 'VeintiDos'}Dos", f3(c[2]["dropout"]))
            macro(f"RcifCoh{'Veinte' if coh == '2020' else 'VeintiDos'}Cuatro", f3(c[4]["dropout"]))
        escribir_tabla("tabS_cif_cohorte", filas)


# ------------------------------------------------ revisores externos (v02, r13-r15)
def pv(x) -> str:
    """Valor p: '<0.001' o tres decimales."""
    return "---" if x is None else ("$<$0.001" if x < 0.001 else f"{x:.3f}")


MODELOS_SUPERV_EN = {"RandomForest (calibrated)": "Random Forest, primary model (calibrated)",
                     "RandomForest (raw)": "Random Forest, primary model (uncalibrated)",
                     "Grouped-time hazard, cloglog (A)": "Grouped-time hazard, complementary log-log (Cox analogue)",
                     "Discrete-time logistic, H=2 (B)": "Discrete-time logistic hazard, two-semester window",
                     "Logistic regression (r03, calibrated)": "Logistic regression, person--period (calibrated)"}
RECAL_EN = {"S0 raw": "Uncalibrated", "S1 frozen Platt": "Development Platt map, not updated",
            "S2 recalibration-in-the-large": "Intercept updated", "S3 logistic recalibration": "Intercept and slope updated",
            "S4 S2 + institution intercepts": "Intercept updated plus institution intercepts",
            "S5 carried forward from cohort k-1": "Intercept and slope carried forward from previous cohort"}
ATRIB_MACRO = {"Sex": "Sexo", "Disability": "Disc", "Nationality": "Nac", "Age group": "Edad", "Sector": "Sector"}
ESTR_EN = {"random": "Random", "low_risk": "Lower-risk students", "high_risk": "Higher-risk students"}


def bloque_revisores():
    """Cifras para responder a los revisores externos. Cada salida es opcional:
    si el script no se ha corrido, su parte se omite sin error."""
    r3 = leer_json("r03_modelo_final", obligatorio=False) or {}
    if r3.get("platt_coef"):
        macro("RplattPend", f3(r3["platt_coef"][0])); macro("RplattInt", f3(r3["platt_coef"][1]))

    v2 = leer_json("v02_sensibilidades", obligatorio=False)
    if v2:
        filas = ""
        for a in v2["precision_equidad"]["atributos"]:
            nm = ATRIB_MACRO.get(a["atributo"], "Otro")
            macro(f"Rmde{nm}", f3(a["brecha_minima_detectable_80"]))
            macro(f"Rperm{nm}", pv(a["p_permutacion"]))
            macro(f"Rabove{nm}", f3(a["brecha_real_para_concluir_above"]))
            orden = {"Female": 0, "Male": 1, "No": 0, "Yes": 1, "Peruvian": 0, "Foreign": 1,
                     "<=20": 0, "21-25": 1, "26+": 2, "Public": 0, "Private": 1}
            tam = "; ".join(f"{g.replace('<=', '$\\leq$')} {n(a['n_registros'][g])} ({n(a['n_registros_positivos'][g])})"
                            for g in sorted(a["grupos"], key=lambda x: orden.get(x, 9)))
            lo, hi = a["ic_r05"]
            filas += (f"{a['atributo']} & {tam} & {f3(a['brecha_obs'])} [{f3(lo)}, {f3(hi)}] & {a['conclusion_r05']} & "
                      f"{f3(a['se_bootstrap'])} & {f3(a['brecha_minima_detectable_80'])} & "
                      f"{f3(a['brecha_real_para_concluir_above'])} & {pv(a['p_permutacion'])} \\\\\n")
        escribir_tabla("tabS_potencia", filas)
        macro("Rnperm", n(v2["precision_equidad"]["atributos"][0]["n_perm"]))
        ef = v2["edad_faltante"]
        if ef.get("smd"):
            macro("RsmdEdadMax", f2(ef["smd_max_abs"]))
            lt = ef.get("little", {})
            if "chi2" in lt:
                macro("RlittleChi", f1(lt["chi2"])); macro("RlittleGl", str(lt["gl"])); macro("RlittleP", pv(lt["p"]))
            macro("RaucCC", f3(ef["holdout_casos_completos"]["AUC"]))
            dif_cc = ef['holdout_diferencia']['AUC']
            if abs(dif_cc) < 5e-6:          # evita "+0.00000": cambio menor que la ultima cifra mostrada
                man, exp = f"{dif_cc:+.1e}".split("e")
                macro("RaucCCdif", f"less than 0.00001 (${man}\\times 10^{{{int(exp)}}}$)")
            else:
                macro("RaucCCdif", f"{dif_cc:+.5f}".replace("-", "$-$"))
            macro("ReceQCCdif", f"{ef['holdout_diferencia']['ECE_q']:+.5f}".replace("-", "$-$"))
            etiq = {"IS_PRIVATE": "Private university", "LICENSED": "Licensed university", "COVID_COHORT":
                    "Entry 2020--2021", "FEMALE": "Female", "DISABILITY": "Disability", "FOREIGN": "Foreign",
                    "OUTCOME_DROPOUT": "Outcome: dropout", "OUTCOME_COMPLETION": "Outcome: completion",
                    "N_ENROLLED": "Semesters enrolled", "FIELD_max_abs": "Field of study (largest $|$SMD$|$)",
                    "DEPT_max_abs": "Department (largest $|$SMD$|$)"}
            filas = "".join(f"{etiq.get(k, k.replace('COHORT_', 'Entry cohort '))} & {sg(v, 3)} \\\\\n"
                            for k, v in ef["smd"].items())
            escribir_tabla("tabS_edad_faltante", filas)
        rs = v2["reetiquetado_sector"]
        base = rs["base"]
        macro("RreetBrechaBase", f3(base["brecha_AUC"]))
        esc = rs["escenarios"]
        macro("RreetBrechaMax", f3(max(e["brecha_AUC"][0] for e in esc)))
        macro("RreetCambia", n(sum(e["conclusion_cambia"] for e in esc)))
        macro("RreetEscenarios", n(len(esc)))
        sel = {(0.1, 0.0), (0.2, 0.0), (0.0, 0.1), (0.0, 0.2), (0.1, 0.1), (0.2, 0.2)}
        filas = (f"No relabelling & 0 & 0 & {f3(base['Public']['AUC'])} & {f3(base['Private']['AUC'])} & "
                 f"{f3(base['brecha_AUC'])} & {f3(base['Public']['FNR'])} & {f3(base['Private']['FNR'])} \\\\\n")
        for e in esc:
            if (e["q_publico"], e["q_privado"]) in sel:
                filas += (f"{ESTR_EN[e['mecanismo']]} & {pc(e['q_publico'], 0)} & {pc(e['q_privado'], 0)} & "
                          f"{f3(e['AUC_Public'][0])} & {f3(e['AUC_Private'][0])} & "
                          f"{f3(e['brecha_AUC'][0])} [{f3(e['brecha_AUC'][1])}, {f3(e['brecha_AUC'][2])}] & "
                          f"{f3(e['FNR_Public'][0])} & {f3(e['FNR_Private'][0])} \\\\\n")
        escribir_tabla("tabS_reetiquetado", filas)

    r13 = leer_json("r13_utilidad", obligatorio=False)
    if r13:
        dca = r13["curva_decision"]
        g = dca["Overall"]
        i10 = g["pt"].index(0.1)
        macro("RnbDiez", f4(g["nb_modelo"][i10])); macro("RnbTodosDiez", f4(g["nb_todos"][i10]).replace("-", "$-$"))
        for s_, nom in (("Public", "Pub"), ("Private", "Priv")):
            if s_ in dca:
                j = dca[s_]["pt"].index(0.1)
                macro(f"RnbDiez{nom}", f4(dca[s_]["nb_modelo"][j])); macro(f"RnbTodosDiez{nom}", f4(dca[s_]["nb_todos"][j]).replace("-", "$-$"))
        sup = g["pt_modelo_supera_ambos"]
        if sup:
            macro("RptSupMin", f2(min(sup))); macro("RptSupMax", f2(max(sup)))
        for x in dca["ic_global"]:
            if abs(x["pt"] - 0.10) < 1e-9:
                macro("RnbVentDiezLo", sg(x["ventaja_sobre_mejor_alternativa_ic"][0], 4))
                macro("RnbVentDiezHi", sg(x["ventaja_sobre_mejor_alternativa_ic"][1], 4))
        positivos = [x["pt"] for x in dca["ic_global"] if x["ventaja_sobre_mejor_alternativa_ic"][0] > 0]
        if positivos:
            macro("RptVentajaMax", f2(max(positivos)))
        for k, nom in ((0.05, "Cinco"), (0.10, "Diez"), (0.20, "Veinte")):
            v = dca["pt_equivalente_topk"].get(f"top{int(round(100 * k))}")
            if v is not None:
                macro(f"RptTop{nom}", f3(v))
        filas = ""
        for e in r13["costos"]["equilibrio"]:
            filas += (f"{pc(e['k'], 0)} & {pc(e['precision'])} & {pc(e['efecto_e'], 0)} & {n(e['valor_V'])} & "
                      f"{n(e['costo_equilibrio_por_contacto'])} & {f1(e['desercion_evitada_por_1000_contactos'])} \\\\\n")
        escribir_tabla("tabS_costos", filas)
        pub = r13["costos"].get("escenarios_publicados", [])
        if pub:
            filas = ""
            ref = r13["costos"]["valores_referencia"]

            def anio(x):
                return "$<$0.1" if x < 0.1 else f1(x)
            for e in pub:
                anios = e["anios_gasto_publico"]
                nombre = e["nombre"] + (" (sensitivity)" if e.get("sensibilidad") else "")
                filas += (f"{nombre} & {n(e['costo_soles_semestre'])} & {f3(e['e'])} & {pc(e['k'], 0)} & "
                          f"{pc(e['precision'])} & {n(e['valor_minimo_V'])} & "
                          f"{anio(anios[str(ref[1])])}--{anio(anios[str(ref[0])])} \\\\\n")
                if abs(e["k"] - 0.10) < 1e-9:
                    nom = e.get("clave") or {"Text-message nudges": "Nudge",
                                             "One-to-one student coaching": "Coach"}.get(e["nombre"], "Asap")
                    macro(f"RvMin{nom}", n(e["valor_minimo_V"]))
                    macro(f"RvAniosMin{nom}", anio(anios[str(ref[1])])); macro(f"RvAniosMax{nom}", anio(anios[str(ref[0])]))
            escribir_tabla("tabS_costos_fuentes", filas)
            macro("RtipoCambio", f2(r13["costos"]["tipo_cambio"]))
        filas = ""
        regla_en = {"global": "Global top-$k$", "cuota_institucion": "Quota per institution and semester"}
        for e in r13["carga"]["escenarios"]:
            q = e["alertas_por_100_registros_q"]
            filas += (f"{pc(e['k'], 0)} & {regla_en[e['regla']]} & {n(e['alertas'])} & {pc(e['precision'])} & "
                      f"{pc(e['recall'])} & {pc(e['recall_Public'])} & {pc(e['recall_Private'])} & "
                      f"{f1(q['mediana'])} [{f1(q['p10'])}, {f1(q['p90'])}] & {pc(e['pct_celdas_sin_alertas'])} \\\\\n")
            if abs(e["k"] - 0.10) < 1e-9:
                suf = "Glob" if e["regla"] == "global" else "Cuota"
                macro(f"RcargaMed{suf}", f1(q["mediana"]))
                macro(f"RcargaSin{suf}", pc(e["pct_celdas_sin_alertas"]))
                macro(f"RrecPub{suf}", pc(e["recall_Public"])); macro(f"RrecPriv{suf}", pc(e["recall_Private"]))
                macro(f"Rrec{suf}", pc(e["recall"])); macro(f"Rprec{suf}", pc(e["precision"]))
        escribir_tabla("tabS_carga", filas)
        macro("RcargaMinCelda", n(r13["carga"]["min_celda"]))
        macro("RcargaCeldas", n(r13["carga"]["n_celdas_reportadas"]))
        src = C.FIGURAS / "fig_curva_decision.png"
        if src.exists() and NIVEL == "pregrado":
            shutil.copy2(src, C.OVERLEAF / "figures" / "fig_curva_decision.png")
            print("  figura -> figures/fig_curva_decision.png")

    v3 = leer_json("v03_retorno_enaho", obligatorio=False)
    if v3:
        pr = v3["prima_completar"]
        macro("RenahoAnio", str(v3["anio_enaho"]))
        macro("RprimaComp", pc(pr["prima"])); macro("RprimaCompLo", pc(pr["ic"][0])); macro("RprimaCompHi", pc(pr["ic"][1]))
        nv = v3["niveles"]
        macro("RingIncompMed", n(nv["univ_incompleta"]["mediana_anual"]))
        macro("RingCompMed", n(nv["univ_completa"]["mediana_anual"]))
        macro("RbrechaAnualAjust", n(v3["brecha_anual_media"]["ajustada"]))
        for clave, nom in (("brecha_ajustada_3", "VpTres"), ("brecha_ajustada_5", "VpCinco"), ("brecha_cruda_3", "VpCrudaTres")):
            macro(f"R{nom}", n(v3["valor_presente"][clave]))
        etiq = {"secundaria_completa": "Secondary education completed", "univ_incompleta": "University started, not completed",
                "univ_completa": "University completed"}
        filas = ""
        for clave in ("secundaria_completa", "univ_incompleta", "univ_completa"):
            x = nv[clave]
            filas += f"{etiq[clave]} & {n(x['n'])} & {n(x['media_anual'])} & {n(x['mediana_anual'])} & & & \\\\\n"
        filas += (f"Adjusted premium of completion (\\%) & {n(pr['n'])} & {pc(pr['prima'])} [{pc(pr['ic'][0])}, {pc(pr['ic'][1])}] "
                  f"& & & & \\\\\n")
        filas += (f"Present value of the annual difference, ages 25--64 (S/; 0\\%, 3\\%, 5\\%) & & "
                  f"{n(v3['valor_presente']['brecha_ajustada_0'])} & {n(v3['valor_presente']['brecha_ajustada_3'])} & "
                  f"{n(v3['valor_presente']['brecha_ajustada_5'])} & & \\\\\n")
        escribir_tabla("tabS_enaho", filas)
        macro("RnEnaho", n(pr["n"]))
        for c in v3.get("comparacion_v_estrella", []):
            nom = c.get("clave") or {"Text-message nudges": "Nudge",
                                     "One-to-one student coaching": "Coach"}.get(c["escenario"], "Asap")
            macro(f"RaniosBrecha{nom}", f1(c["anios_brecha_ajustada"]))

    r14 = leer_json("r14_supervivencia", obligatorio=False)
    if r14:
        filas = ""
        for nom, m in r14["metricas"].items():
            filas += (f"{MODELOS_SUPERV_EN.get(nom, nom)} & {f3(m['AUC'])} & {f3(m['PR_AUC'])} & {f4(m['Brier'])} & {f3(m['ECE_q'])} & "
                      f"{f3(m['cal_pendiente'])} & {sg(m['cal_intercepto'], 3)} \\\\\n")
        escribir_tabla("tabS_supervivencia", filas)
        for clave, nom in (("Grouped-time hazard, cloglog (A)", "A"), ("Discrete-time logistic, H=2 (B)", "B")):
            if clave in r14["metricas"]:
                macro(f"RaucHaz{nom}", f3(r14["metricas"][clave]["AUC"]))
                macro(f"ReceQHaz{nom}", f3(r14["metricas"][clave]["ECE_q"]))
            c = r14["comparacion_auc_vs_principal"].get(clave)
            if c:
                macro(f"RdifHaz{nom}", sg(c["dif"], 4))
                macro(f"RdifHaz{nom}Lo", sg(c["dif_ic"][0], 4)); macro(f"RdifHaz{nom}Hi", sg(c["dif_ic"][1], 4))
        st = r14.get("auc_sin_tope")
        if st:
            macro("RtopeLm", str(st["ultimo_landmark"]))
            for clave, nom in (("RF", "RF"), ("A", "A"), ("B", "B")):
                if clave in st:
                    macro(f"RaucSinTope{nom}", f3(st[clave]))
        lmk = r14.get("auc_por_landmark")
        if lmk:
            ventaja = [v["RF"] - max(v["A"], v["B"]) for v in lmk.values()]
            macro("RlmRFmejor", n(sum(d > 0 for d in ventaja))); macro("RlmTotal", n(len(ventaja)))
            macro("RlmDifMin", f3(min(ventaja))); macro("RlmDifMax", f3(max(ventaja)))
        aj = r14["ajuste"]
        macro("RhazParamA", n(aj["A"]["parametros"])); macro("RhazSegA", f1(aj["A"]["segundos"]))
        macro("RhazEstA", n(aj["A"]["estudiantes"]))

    r15 = leer_json("r15_recalibracion", obligatorio=False)
    if r15:
        filas = ""
        for esquema, clave in (("Within cohort", "dentro_de_cohorte"), ("Forward", "hacia_adelante")):
            for bloque in r15[clave]:
                for nom, m in bloque["estrategias"].items():
                    filas += (f"{esquema} & {bloque['test']} & {RECAL_EN.get(nom, nom)} & {f2(m['OE'])} & {f3(m['ECE_q'])} & "
                              f"{f3(m['cal_pendiente'])} & {f2(m.get('inst_mediana_abs_log_OE'))} & "
                              f"{pc(m.get('inst_pct_fuera_998'))} \\\\\n")
        escribir_tabla("tabS_recalibracion", filas)
        ad = r15["hacia_adelante"]
        crudo = [b["estrategias"]["S0 raw"]["OE"] for b in ad]
        if crudo:
            macro("RrecalOEcrudoMin", f2(min(crudo))); macro("RrecalOEcrudoMax", f2(max(crudo)))
        anio = {2022: "Veintidos", 2023: "Veintitres", 2024: "Veinticuatro"}
        for b in ad:
            if b["test"] in anio:
                s5, s0 = b["estrategias"]["S5 carried forward from cohort k-1"], b["estrategias"]["S0 raw"]
                macro(f"RrecalOE{anio[b['test']]}", f2(s5["OE"]))
                macro(f"RrecalECE{anio[b['test']]}", f3(s5["ECE_q"]))
                macro(f"RrecalECEcrudo{anio[b['test']]}", f3(s0["ECE_q"]))


def _ic(par, fmt) -> str:
    return "" if not par or par[0] is None else f" [{fmt(par[0])}, {fmt(par[1])}]"


def _mcc(tp, fp, fn, tn) -> float:
    den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
    return (tp * tn - fp * fn) / den if den else float("nan")


def bloque_v4():
    """Analisis de la v4: r16-r20 y v04 (no reentrenan, salvo r20)."""
    r16 = leer_json("r16_asignacion_landmark", obligatorio=False)
    if r16:
        lm = r16["por_landmark"]
        macro("RasigPctUno", pc(lm[0]["banda_global"]["pct_de_todas_las_alertas"]))
        macro("RasigRecGlobUno", f3(lm[0]["banda_global"]["recall"]))
        macro("RasigRecLmUno", f3(lm[0]["banda_por_landmark"]["recall"]))
        resto = lm[1:]
        macro("RasigRecGlobMin", f3(min(f["banda_global"]["recall"] for f in resto)))
        macro("RasigRecGlobMax", f3(max(f["banda_global"]["recall"] for f in resto)))
        macro("RasigRecLmMin", f3(min(f["banda_por_landmark"]["recall"] for f in resto)))
        macro("RasigRecLmMax", f3(max(f["banda_por_landmark"]["recall"] for f in resto)))
        tot, ic = r16["totales"], r16["ic95"]
        macro("RasigRecGlob", f3(tot["banda_global"]["recall"])); macro("RasigRecLm", f3(tot["banda_por_landmark"]["recall"]))
        macro("RasigPrecGlob", f3(tot["banda_global"]["precision"])); macro("RasigPrecLm", f3(tot["banda_por_landmark"]["precision"]))
        macro("RasigDifRecLo", sg(ic["dif_rec"][0], 3)); macro("RasigDifRecHi", sg(ic["dif_rec"][1], 3))
        filas = "".join(
            f"{f['landmark_t']} & {n(f['registros'])} & {pc(f['tasa'])} & {pc(f['banda_global']['pct_de_todas_las_alertas'])} & "
            f"{f3(f['banda_global']['recall'])} & {f3(f['umbral_t_estrella']['recall'])} & "
            f"{f3(f['banda_por_landmark']['precision'])} & {f3(f['banda_por_landmark']['recall'])} \\\\\n" for f in lm)
        filas += (f"\\midrule\nAll & {n(r16['n_registros'])} & --- & 100.0 & {f3(tot['banda_global']['recall'])}"
                  f"{_ic(ic['rec_global'], f3)} & {f3(tot['umbral_t_estrella']['recall'])} & "
                  f"{f3(tot['banda_por_landmark']['precision'])}{_ic(ic['prec_lm'], f3)} & "
                  f"{f3(tot['banda_por_landmark']['recall'])}{_ic(ic['rec_lm'], f3)} \\\\\n")
        escribir_tabla("tabS_asignacion", filas)

    r17 = leer_json("r17_heterogeneidad_institucional", obligatorio=False)
    if r17:
        filas = ""
        for clave, etiq, suf in (("Global", "All institutions", ""), ("Public", "Public", "Pub"), ("Private", "Private", "Priv")):
            c, d = r17[clave]["calibracion"], r17[clave]["discriminacion"]
            macro(f"RhetPI{suf}Lo", f2(c["OE_intervalo_prediccion95"][0])); macro(f"RhetPI{suf}Hi", f2(c["OE_intervalo_prediccion95"][1]))
            macro(f"RhetICC{suf}", f2(c["ICC_latente_aprox"]))
            filas += (f"{etiq} & {c['k']} & {f2(c['OE_combinado'])}{_ic(c['OE_ic95'], f2)} & "
                      f"{f2(c['OE_intervalo_prediccion95'][0])}--{f2(c['OE_intervalo_prediccion95'][1])} & "
                      f"{f3(c['tau2'])} & {f2(c['ICC_latente_aprox'])} & {d.get('k', '---')} & "
                      f"{f3(d.get('AUC_combinado'))}{_ic(d.get('AUC_ic95'), f3)} & "
                      + (f"{f3(d['AUC_intervalo_prediccion95'][0])}--{f3(d['AUC_intervalo_prediccion95'][1])}" if "AUC_intervalo_prediccion95" in d else "---")
                      + " \\\\\n")
            if clave == "Global":
                macro("RhetK", str(c["k"])); macro("RhetOE", f2(c["OE_combinado"]))
                macro("RhetAUC", f3(d["AUC_combinado"])); macro("RhetAUCk", str(d["k"]))
                macro("RhetAUCPILo", f3(d["AUC_intervalo_prediccion95"][0])); macro("RhetAUCPIHi", f3(d["AUC_intervalo_prediccion95"][1]))
        macro("RhetEmin", str(r17["e_min"])); macro("RhetMinEv", str(r17["min_eventos_auc"]))
        escribir_tabla("tabS_heterogeneidad", filas)

    r18 = leer_json("r18_estabilidad_recalibracion", obligatorio=False)
    if r18:
        filas, semi = "", []
        for f in r18["filas"]:
            esq = "Not recalibrated" if f["esquema"] == "S0" else f"Recalibrated on {f['test'] - 1}"
            lms = "All" if f["landmarks"] == "all landmarks" else "1--2"
            semi.append((f["OE_ic95"][1] - f["OE_ic95"][0]) / 2)
            filas += (f"{f['test']} & {esq} & {lms} & {f2(f['OE'])}{_ic(f['OE_ic95'], f2)} & "
                      f"{sg(f['citl'], 2)}{_ic(f['citl_ic95'], lambda x: sg(x, 2))} & "
                      f"{f2(f['cal_pendiente'])}{_ic(f['cal_pendiente_ic95'], f2)} \\\\\n")
            if f["esquema"] == "S5" and f["test"] == 2023 and f["landmarks"] == "all landmarks":
                macro("RestPendRecalVeintitres", f2(f["cal_pendiente"]))
        macro("RestICmax", f2(max(semi)))
        macro("RestBoot", n(r18["n_boot"]))
        escribir_tabla("tabS_recal_estabilidad", filas)

    r19 = leer_json("r19_niveles_riesgo", obligatorio=False)
    if r19:
        filas = ""
        for clave, etiq in (("Global", "All"), ("Public", "Public"), ("Private", "Private")):
            for t in r19[clave]["niveles"]:
                filas += (f"{etiq} & {t['nivel'].replace('-', '--').replace('%', '\\%')} & {n(t['registros'])} & {pc(t['pct_registros'], 2)} & "
                          f"{f3(t['tasa_observada'])} & {f3(t['recall_acumulado'])} \\\\\n")
            if clave != "Private":
                filas += "\\addlinespace\n"
        escribir_tabla("tabS_niveles_riesgo", filas)
        filas = ""
        for corte, m in r19["Global"]["cortes"].items():
            et = corte.replace("%", "\\%").replace("t*", "$t^{*}$")
            filas += (f"{et} & {n(m['TP'])} & {n(m['FP'])} & {n(m['FN'])} & {n(m['TN'])} & {f3(m['precision'])} & "
                      f"{f3(m['recall'])} & {f3(m['especificidad'])} & {f3(_mcc(m['TP'], m['FP'], m['FN'], m['TN']))} & "
                      f"{f1(m['contactos_por_desertor'])} \\\\\n")
        escribir_tabla("tabS_confusion", filas)
        cg = r19["Global"]["cortes"]
        macro("RcontCinco", f1(cg["top 5%"]["contactos_por_desertor"]))
        macro("RcontDiez", f1(cg["top 10%"]["contactos_por_desertor"]))
        macro("RcontVeinte", f1(cg["top 20%"]["contactos_por_desertor"]))
        pub, priv = r19["Public"]["cortes"]["top 10%"], r19["Private"]["cortes"]["top 10%"]
        ev_pub, ev_priv = pub["TP"] + pub["FN"], priv["TP"] + priv["FN"]
        macro("RdesPubDiez", n(pub["TP"])); macro("RdesPubTotal", n(ev_pub))
        macro("RpctEventosPriv", pc(ev_priv / (ev_pub + ev_priv)))
        macro("RpctPubAltos", pc(sum(t["pct_registros"] for t in r19["Public"]["niveles"][:2]), 1))
        macro("RpctPrivAltos", pc(sum(t["pct_registros"] for t in r19["Private"]["niveles"][:2]), 1))

    r20 = leer_json("r20_ablaciones", obligatorio=False)
    if r20:
        ref = r20["referencia"]
        v = r20["variantes"]
        lic, eda = v.get("sin_LICENSED"), v.get("edad_indicador")
        pub0 = (lic or eda)["por_sector"]["Public"]["AUC_referencia"]
        priv0 = (lic or eda)["por_sector"]["Private"]["AUC_referencia"]
        filas = (f"Primary model (as specified a priori) & {f4(ref['AUC'])} & --- & {f3(pub0)} & {f3(priv0)} & "
                 f"{f3(ref['top10']['precision'])} & {f3(ref['top10']['recall'])} \\\\\n")
        for nom, etiq in (("sin_LICENSED", "Without \\texttt{LICENSED}"), ("edad_indicador", "Age imputed with a missing-value indicator")):
            if nom in v:
                x = v[nom]
                filas += (f"{etiq} & {f4(x['AUC'])} & {sg(x['dif_AUC'], 5)}{_ic(x['dif_AUC_ic95'], lambda z: sg(z, 5))} & "
                          f"{f3(x['por_sector']['Public']['AUC_variante'])} & {f3(x['por_sector']['Private']['AUC_variante'])} & "
                          f"{f3(x['top10']['precision'])} & {f3(x['top10']['recall'])} \\\\\n")
        escribir_tabla("tabS_ablaciones", filas)
        if lic:
            macro("RablLicDif", sg(lic["dif_AUC"], 5)); macro("RablLicLo", sg(lic["dif_AUC_ic95"][0], 5))
            macro("RablLicHi", sg(lic["dif_AUC_ic95"][1], 5))
            macro("RablLicPub", sg(lic["por_sector"]["Public"]["AUC_variante"] - pub0, 3))
        if eda:
            macro("RablEdadDif", sg(eda["dif_AUC"], 5)); macro("RablEdadLo", sg(eda["dif_AUC_ic95"][0], 5))
            macro("RablEdadHi", sg(eda["dif_AUC_ic95"][1], 5))
        dif_top = [abs(x["top10"][k] - ref["top10"][k]) for x in v.values() for k in ("precision", "recall")]
        macro("RablTopMax", f3(max(dif_top)))

    r21 = leer_json("r21_etiqueta_convencional", obligatorio=False)
    if r21:
        ref = r21["referencia"]
        cont = r21["contaminacion"]
        tasa_dev = cont["conv_ausencia"]["desarrollo"]["tasa_valida"]
        filas = (f"Proposed person--period rule (primary model) & {pc(tasa_dev)} & --- & {f4(ref['AUC_valida'])} & --- & "
                 f"{f3(ref['AUC_aparente']['conv_ausencia'])} & {f3(ref['top10_valida']['precision'])} & "
                 f"{f3(ref['top10_valida']['recall'])} & {f3(ref['p_media'])} \\\\\n")
        etiq = {"conv_ausencia": "Absence at a semester cut-off",
                "conv_sin_egresados": "Absence at a semester cut-off, completions removed"}
        for nom, suf in (("conv_ausencia", ""), ("conv_sin_egresados", "Eg")):
            v, cd = r21["variantes"][nom], cont[nom]["desarrollo"]
            filas += (f"{etiq[nom]} & {pc(cd['tasa_convencional'])} & {pc(cd['pct_falsos_positivos'])} & "
                      f"{f4(v['AUC_valida'])} & {sg(v['dif_AUC'], 4)}{_ic(v['dif_AUC_ic95'], lambda z: sg(z, 4))} & "
                      f"{f3(v['AUC_aparente'])} & {f3(v['top10_valida']['precision'])} & {f3(v['top10_valida']['recall'])} & "
                      f"{f3(v['p_media'])} \\\\\n")
            macro(f"RconvFP{suf}", pc(cd["pct_falsos_positivos"]))
            macro(f"RconvFPho{suf}", pc(cont[nom]["holdout"]["pct_falsos_positivos"]))
            macro(f"RconvTasa{suf}", pc(cd["tasa_convencional"]))
            macro(f"RconvAUC{suf}", f3(v["AUC_valida"]))
            macro(f"RconvDif{suf}", sg(v["dif_AUC"], 4))
            macro(f"RconvDifLo{suf}", sg(v["dif_AUC_ic95"][0], 4)); macro(f"RconvDifHi{suf}", sg(v["dif_AUC_ic95"][1], 4))
            macro(f"RconvAparente{suf}", f3(v["AUC_aparente"]))
            macro(f"RconvPmedia{suf}", f3(v["p_media"]))
            macro(f"RconvRecDiez{suf}", f3(v["top10_valida"]["recall"]))
            macro(f"RconvPrecDiez{suf}", f3(v["top10_valida"]["precision"]))
        macro("RvalTasaDev", pc(tasa_dev))
        macro("RvalPmedia", f3(ref["p_media"])); macro("RvalTasaHo", f3(ref["tasa_valida"]))
        macro("RvalAparente", f3(ref["AUC_aparente"]["conv_ausencia"]))
        escribir_tabla("tabS_etiqueta_conv", filas)

    v4 = leer_json("v04_licencia_constante", obligatorio=False)
    if v4:
        macro("RlicInst", n(v4["instituciones"]))
        macro("RlicCambian", n(v4["instituciones_que_cambian_de_estado"]))
        macro("RlicHoldNo", n(v4["holdout_estudiantes_no_licenciada"]))
        macro("RlicHoldPct", pc(v4["holdout_estudiantes_no_licenciada"] / v4["holdout_estudiantes"]))


def bloque_v5():
    """Revision independiente v4: AUC intrainstitucional por landmark (r22) y tabla de cifras citadas."""
    r22 = leer_json("r22_auc_intrainstitucional_landmark", obligatorio=False)
    if r22:
        filas = ""
        for r in r22["por_landmark"] + [dict(r22["todos_los_landmarks"], landmark_t="All")]:
            ok = "AUC_combinado" in r
            filas += (f"{r['landmark_t']} & {n(r['registros'])} & {n(r['eventos'])} & {f3(r['AUC_conjunto'])} & "
                      f"{r['k']} & {f3(r.get('AUC_conjunto_incluidas'))} & "
                      + (f"{f3(r['AUC_combinado'])} [{f3(r['AUC_ic95'][0])}, {f3(r['AUC_ic95'][1])}] & "
                         f"{f3(r['AUC_intervalo_prediccion95'][0])}--{f3(r['AUC_intervalo_prediccion95'][1])} \\\\\n"
                         if ok else "--- & --- \\\\\n"))
        sec = r22["landmark1_por_sector"]
        filas += "\\addlinespace\n"
        for nom, etq in (("Public", "1, public"), ("Private", "1, private")):
            r = sec[nom]; ok = "AUC_combinado" in r
            filas += (f"{etq} & {n(r['registros'])} & {n(r['eventos'])} & {f3(r['AUC_conjunto'])} & {r['k']} & "
                      f"{f3(r.get('AUC_conjunto_incluidas'))} & "
                      + (f"{f3(r['AUC_combinado'])} [{f3(r['AUC_ic95'][0])}, {f3(r['AUC_ic95'][1])}] & "
                         f"{f3(r['AUC_intervalo_prediccion95'][0])}--{f3(r['AUC_intervalo_prediccion95'][1])} \\\\\n"
                         if ok else "--- & --- \\\\\n"))
        escribir_tabla("tabS_intra_landmark", filas)
        uno = next(r for r in r22["por_landmark"] if r["landmark_t"] == 1)
        if "AUC_combinado" in uno:
            macro("RintraUno", f3(uno["AUC_combinado"]))
            macro("RintraUnoLo", f3(uno["AUC_ic95"][0])); macro("RintraUnoHi", f3(uno["AUC_ic95"][1]))
            macro("RintraUnoPILo", f3(uno["AUC_intervalo_prediccion95"][0]))
            macro("RintraUnoPIHi", f3(uno["AUC_intervalo_prediccion95"][1]))
            macro("RintraUnoK", str(uno["k"]))
            macro("RintraUnoConj", f3(uno["AUC_conjunto_incluidas"]))
        for nom, suf in (("Public", "Pub"), ("Private", "Priv")):
            r = sec[nom]
            if "AUC_combinado" in r:
                macro(f"RintraUno{suf}", f3(r["AUC_combinado"]))
        s = r22["landmark1_sensibilidad"]
        if "AUC_combinado" in s:
            macro("RintraUnoSens", f3(s["AUC_combinado"])); macro("RintraUnoSensK", str(s["k"]))
            macro("RintraUnoSensMin", str(s["min_eventos"]))

    # Cifras citadas en el texto que no tenian tabla propia
    filas = ""
    r10 = leer_json("r10_contaminacion", obligatorio=False)
    if r10:
        v = r10["ventanas_no_retorno"]
        for w, etq in (("w1", "one semester"), ("w2", "two semesters"), ("w3", "three semesters")):
            filas += (f"Dropout share among classifiable trajectories, no-return window of {etq} & "
                      f"{f3(v[w])} & Trajectories of the study population \\\\\n")
    r5 = leer_json("r05_equidad", obligatorio=False)
    if r5:
        filas += (f"AUC of age at entry alone (2020 hold-out) & {f3(r5['auc_solo_edad'])} & "
                  f"Global AUC of the primary model: {f3(r5['auc_global'])} \\\\\n")
    r19 = leer_json("r19_niveles_riesgo", obligatorio=False)
    if r19:
        pub, priv = r19["Public"]["cortes"]["top 10%"], r19["Private"]["cortes"]["top 10%"]
        ev_pub, ev_priv = pub["TP"] + pub["FN"], priv["TP"] + priv["FN"]
        filas += (f"Share of within-horizon dropout records in private universities (2020 hold-out) & "
                  f"{pc(ev_priv / (ev_pub + ev_priv))}\\% & {n(ev_priv)} of {n(ev_pub + ev_priv)} records "
                  f"({n(ev_pub)} in public universities) \\\\\n")
    if filas:
        escribir_tabla("tabS_cifras_texto", filas)


def main():
    C.asegurar_carpetas()
    banner(f"r11 · EXPORTAR CIFRAS AL OVERLEAF ({VERSION})")
    for bloque in (bloque_poblacion, bloque_desbalance, bloque_modelo, bloque_robustez,
                   bloque_equidad, bloque_calibracion, bloque_riesgo_discreto, bloque_cif,
                   bloque_shap, bloque_contaminacion, bloque_sensibilidad_niveles, bloque_complementos,
                   bloque_revisores, bloque_v4, bloque_v5):
        try:
            bloque()
        except SystemExit as e:
            print(f"  [omitido] {bloque.__name__}: {e}")
    lineas = ["% Cifras generadas por codigo/r11_exportar_latex.py -- NO editar a mano.",
              f"% Poblacion: {VERSION}"]
    if C.RAPIDO:
        lineas.append("% MODO RAPIDO (REV_RAPIDO=1): submuestra; cifras de prueba en naranja, NO usar en el paper")
    else:
        lineas.append("\\renewcommand{\\Rpend}[1]{#1}  % cifras definitivas")
    lineas += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())]
    destino = C.OVERLEAF / ("resultados_macros.tex" if NIVEL == "pregrado" else f"resultados_macros_{NIVEL}.tex")
    destino.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print(f"\n  {len(M)} macros -> {destino}")
    if NIVEL == "pregrado":
        for fig in ("fig_poblacion.png", "fig_shap.png", "fig_cif.png", "fig_confiabilidad.png",
                    "fig_recalibracion_estabilidad.png", "fig_niveles_riesgo.png"):
            src = C.FIGURAS / fig
            if src.exists():
                shutil.copy2(src, C.OVERLEAF / "figures" / fig)
                print(f"  figura -> figures/{fig}")
    revisar_macros_usadas()


if __name__ == "__main__":
    from comun import registro
    with registro("r11_exportar_latex"):
        main()
