# -*- coding: utf-8 -*-
"""
v02_sensibilidades.py                  (revisores externos: D11, D12 y D13)
============================================================================
No reentrena nada. Trabaja con las predicciones calibradas del hold-out (r03)
y con las trayectorias (r01). Tres bloques:

  (a) PRECISION DE LA AUDITORIA DE EQUIDAD (D11)
      * Error estandar de cada brecha de AUC a partir del IC bootstrap de r05
        y brecha minima detectable con 80 % de potencia (alfa = 0.05).
      * Brecha real que haria falta para que el IC quede entero por encima
        (o por debajo) del criterio de 0.05.
      * Prueba de permutacion a nivel de ESTUDIANTE (el atributo se permuta
        entre estudiantes, no entre registros) para cada atributo.

  (b) EDAD DE INGRESO FALTANTE (D13)
      * Diferencias estandarizadas (SMD) entre estudiantes con y sin edad.
      * Prueba MCAR de Little (Little 1988) con un solo patron incompleto;
        se reporta con su advertencia (n muy grande, una sola variable).
      * Metricas del hold-out con y sin los registros sin edad (casos
        completos), sin reentrenar.

  (c) REETIQUETADO DIFERENCIAL POR SECTOR (D12)
      * Simula que una fraccion q de los estudiantes "desertores" de cada
        sector en realidad se traslado a una institucion no observada: sus
        registros positivos pasan a negativos. q_publico y q_privado en
        {0, 5, 10, 20 %}; tres mecanismos (al azar, mas probable en riesgo
        bajo, mas probable en riesgo alto). Recalcula AUC por sector, la
        brecha, la FNR en t* y el recall del top-10 % global.

Entradas : data/interim/rev_pred_holdout_<nivel>.parquet (r03)
           data/interim/rev_trayectorias_<nivel>.parquet (r01)
           salidas/r03_modelo_final_<nivel>.json, salidas/r05_equidad_<nivel>.json
Salida   : salidas/v02_sensibilidades_<nivel>.json
Log      : salidas/logs/v02_sensibilidades_<nivel>_<fecha>.log
Tiempo   : pocos minutos (la permutacion y la simulacion son lo mas largo).
USO      : python v02_sensibilidades.py
============================================================================
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import config_revision as C
from comun import (Cronometro, auc_seguro, banner, ece_cuantiles, ece_uniforme, guardar_json,
                   leer_json, pendiente_intercepto, registro)
from sklearn.metrics import average_precision_score, brier_score_loss

N_PERM = int(os.environ.get("REV_N_PERM", 100 if C.RAPIDO else 1000))
N_REP_SIM = int(os.environ.get("REV_N_REP_SIM", 5 if C.RAPIDO else 20))
Q_GRID = (0.0, 0.05, 0.10, 0.20)
MECANISMOS = ("random", "low_risk", "high_risk")
Z_POT = 1.959964 + 0.841621          # z(0.975) + z(0.80)

SEXO_F = {"F", "FEMENINO", "MUJER", "FEMALE"}
SEXO_M = {"M", "MASCULINO", "HOMBRE", "MALE"}
SIN_DATO = {"nan", "None", "", "SIN_DATO", "SIN DATO", "NA"}


def ruta_hold():
    return C.INTERIM / f"rev_pred_holdout_{C.NIVEL}.parquet"


# ------------------------------------------------------------ AUC rapido
class AUCRapido:
    """AUC de cualquier subconjunto con un solo ordenamiento previo.
    Los empates cuentan 1/2 (igual que roc_auc_score)."""

    def __init__(self, y, p):
        self.y = np.asarray(y).astype(bool)
        _, self.u = np.unique(np.asarray(p, float), return_inverse=True)
        self.U = int(self.u.max()) + 1

    def __call__(self, mascara, y=None):
        y = self.y if y is None else y
        mp, mn = mascara & y, mascara & ~y
        npos, nneg = int(mp.sum()), int(mn.sum())
        if npos == 0 or nneg == 0:
            return float("nan")
        hp = np.bincount(self.u[mp], minlength=self.U).astype(float)
        hn = np.bincount(self.u[mn], minlength=self.U).astype(float)
        debajo = np.cumsum(hn) - hn
        return float((hp * (debajo + 0.5 * hn)).sum() / (npos * nneg))


def etiquetas_atributo(df: pd.DataFrame, attr: str) -> np.ndarray:
    v = df[attr]
    if attr == "AUD_SEXO":
        s = v.astype(str).str.upper().str.strip()
        return np.where(s.isin(SEXO_F), "Female", np.where(s.isin(SEXO_M), "Male", "SIN_DATO"))
    if attr == "AUD_DISCAPACIDAD":
        return np.where(v.astype(float) == 1, "Yes", "No")
    if attr == "AUD_EXTRANJERO":
        return np.where(v.astype(float) == 1, "Foreign", "Peruvian")
    if attr == "IS_PRIVATE":
        return np.where(v.astype(float) == 1, "Private", "Public")
    return v.astype(str).values


# ------------------------------------------------------- (a) equidad
def bloque_precision(df, y, p, r5):
    banner("  (a) precision de la auditoria de equidad")
    auc = AUCRapido(y, p)
    cod_est, _ = pd.factorize(df["GUID_PERSONA"])
    brechas_r5 = {b["atributo"]: b for b in r5["brechas"]}
    rng = np.random.default_rng(C.SEMILLA)
    salida = []
    for attr, nombre in C.ATRIBUTOS_EQUIDAD.items():
        if attr not in df:
            continue
        g = etiquetas_atributo(df, attr)
        valido = ~pd.Series(g).astype(str).isin(SIN_DATO).values
        grupos = sorted(pd.unique(g[valido]))
        cod_g = np.full(len(g), -1, dtype=np.int64)
        for i, x in enumerate(grupos):
            cod_g[g == x] = i
        # valor del atributo por estudiante (debe ser constante dentro del estudiante)
        tab = pd.DataFrame({"e": cod_est[valido], "g": cod_g[valido]})
        por_est = tab.groupby("e")["g"].agg(["first", "nunique"])
        inconsistentes = int((por_est["nunique"] > 1).sum())
        est_val = por_est["first"].values.astype(np.int64)
        pos_est = np.full(cod_est.max() + 1, -1, dtype=np.int64)
        pos_est[por_est.index.values] = np.arange(len(por_est))
        fila_est = np.where(valido, pos_est[cod_est], -1)      # -1 = registro sin dato

        def brecha(valores_est):
            gv = np.where(fila_est >= 0, valores_est[np.clip(fila_est, 0, None)], -1)
            a = [auc(gv == i) for i in range(len(grupos))]
            a = [v for v in a if not np.isnan(v)]
            return (max(a) - min(a) if len(a) >= 2 else float("nan")), a

        obs, auc_g = brecha(est_val)
        with Cronometro(f"permutacion {nombre} ({N_PERM})"):
            perm = np.array([brecha(rng.permutation(est_val))[0] for _ in range(N_PERM)])
        p_perm = float((1 + np.sum(perm >= obs - 1e-12)) / (N_PERM + 1))
        b5 = brechas_r5.get(nombre, {})
        lo, hi = (b5.get("ic") or [None, None])
        se = (hi - lo) / (2 * 1.959964) if lo is not None else None
        fila = dict(
            atributo=nombre, grupos=grupos, auc_por_grupo=dict(zip(grupos, auc_g)),
            n_registros={x: int((g == x).sum()) for x in grupos},
            n_registros_positivos={x: int(((g == x) & (y == 1)).sum()) for x in grupos},
            n_estudiantes={x: int((est_val == i).sum()) for i, x in enumerate(grupos)},
            estudiantes_con_valor_inconsistente=inconsistentes,
            brecha_obs=obs, brecha_r05=b5.get("brecha_AUC"), ic_r05=[lo, hi], conclusion_r05=b5.get("conclusion"),
            se_bootstrap=se,
            brecha_minima_detectable_80=None if se is None else Z_POT * se,
            brecha_real_para_concluir_above=None if se is None else C.UMBRAL_BRECHA_AUC + Z_POT * se,
            brecha_real_para_concluir_below=None if se is None else C.UMBRAL_BRECHA_AUC - Z_POT * se,
            p_permutacion=p_perm, n_perm=N_PERM,
            perm_percentil_95=float(np.nanpercentile(perm, 95)))
        salida.append(fila)
        print(f"  {nombre:12s} brecha={obs:.4f} (r05 {b5.get('brecha_AUC')}) SE={se} "
              f"MDE80={fila['brecha_minima_detectable_80']} p_perm={p_perm:.4f}")
    # control del AUC rapido contra sklearn
    from sklearn.metrics import roc_auc_score
    control = abs(auc(np.ones(len(y), bool)) - roc_auc_score(y, p))
    print(f"  control AUC rapido vs sklearn: |dif| = {control:.2e}")
    return dict(atributos=salida, control_auc=control, z_potencia=Z_POT,
                criterio=C.UMBRAL_BRECHA_AUC, nota=(
                    "SE aproximado = ancho del IC 95 % / 3.92 (IC percentil de r05, bootstrap de estudiantes). "
                    "La permutacion contrasta H0: sin diferencia de AUC entre grupos; el criterio de 0.05 se "
                    "evalua con el IC (regla de tipo equivalencia)."))


# ------------------------------------------------------- (b) edad faltante
def smd_binaria(a, b):
    pa, pb = np.mean(a), np.mean(b)
    s = np.sqrt((pa * (1 - pa) + pb * (1 - pb)) / 2)
    return float((pa - pb) / s) if s > 0 else 0.0


def smd_continua(a, b):
    s = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return float((np.mean(a) - np.mean(b)) / s) if s > 0 else 0.0


def little_un_patron(X: np.ndarray, col_inc: int):
    """Prueba MCAR de Little con dos patrones: completo y sin la columna col_inc.
    Estimadores de maxima verosimilitud normal multivariada para un patron
    monotono (la columna incompleta se regresa sobre las demas en los casos
    completos)."""
    from scipy import stats
    n, k = X.shape
    falta = np.isnan(X[:, col_inc])
    obs = [j for j in range(k) if j != col_inc]
    Xo = X[:, obs]
    mu_o = Xo.mean(axis=0)
    S_o = np.cov(Xo, rowvar=False, bias=True)
    comp = ~falta
    A = np.column_stack([np.ones(comp.sum()), Xo[comp]])
    beta, *_ = np.linalg.lstsq(A, X[comp, col_inc], rcond=None)
    resid = X[comp, col_inc] - A @ beta
    s2 = float(np.mean(resid ** 2))
    b = beta[1:]
    mu = np.empty(k)
    mu[obs] = mu_o
    mu[col_inc] = beta[0] + b @ mu_o
    S = np.empty((k, k))
    S[np.ix_(obs, obs)] = S_o
    S[col_inc, obs] = S[obs, col_inc] = S_o @ b
    S[col_inc, col_inc] = b @ S_o @ b + s2
    d_c = X[comp].mean(axis=0) - mu
    d_m = Xo[falta].mean(axis=0) - mu_o
    d2 = comp.sum() * d_c @ np.linalg.pinv(S) @ d_c + falta.sum() * d_m @ np.linalg.pinv(S_o) @ d_m
    gl = k + (k - 1) - k
    return dict(chi2=float(d2), gl=int(gl), p=float(stats.chi2.sf(d2, gl)),
                n_completos=int(comp.sum()), n_incompletos=int(falta.sum()))


def bloque_faltantes(df_hold, y, p):
    banner("  (b) edad de ingreso faltante")
    tr = pd.read_parquet(C.tray_path())
    falta = tr["ENTRY_AGE"].isna().values
    sexo = tr["AUD_SEXO"].astype(str).str.upper().str.strip()
    variables = {
        "IS_PRIVATE": tr["IS_PRIVATE"].astype(float).values,
        "LICENSED": tr["LICENSED"].astype(float).values,
        "COVID_COHORT": tr["COVID_COHORT"].astype(float).values,
        "FEMALE": sexo.isin(SEXO_F).astype(float).values,
        "DISABILITY": (tr["AUD_DISCAPACIDAD"].astype(float) == 1).astype(float).values,
        "FOREIGN": (tr["AUD_EXTRANJERO"].astype(float) == 1).astype(float).values,
        "OUTCOME_DROPOUT": (tr["outcome"] == "dropout").astype(float).values,
        "OUTCOME_COMPLETION": (tr["outcome"] == "completion").astype(float).values,
    }
    if not falta.any():
        print("  no hay estudiantes sin edad: se omite el bloque")
        return dict(estudiantes_sin_edad=0, estudiantes=int(len(falta)))
    smd = {k: smd_binaria(v[falta], v[~falta]) for k, v in variables.items()}
    n_enr = tr["n_enrolled"].astype(float).values
    smd["N_ENROLLED"] = smd_continua(n_enr[falta], n_enr[~falta])
    for c in ("cohort_year",):
        for val in sorted(tr[c].dropna().unique()):
            v = (tr[c] == val).astype(float).values
            smd[f"COHORT_{int(val)}"] = smd_binaria(v[falta], v[~falta])
    for c, et in (("FIELD_OF_STUDY", "FIELD"), ("DEPARTMENT", "DEPT")):
        mx = 0.0
        for val in tr[c].dropna().unique():
            v = (tr[c] == val).astype(float).values
            mx = max(mx, abs(smd_binaria(v[falta], v[~falta])))
        smd[f"{et}_max_abs"] = mx
    for k_, v in smd.items():
        print(f"  SMD {k_:22s} {v:+.3f}")
    X = np.column_stack([tr["ENTRY_AGE"].astype(float).values, n_enr] + list(variables.values()))
    try:
        lt = little_un_patron(X, 0) if falta.any() else dict(nota="no hay estudiantes sin edad")
    except Exception as e:                      # pragma: no cover
        lt = dict(error=str(e))
    print(f"  Little: {lt}")
    # casos completos en el hold-out (sin reentrenar)
    sin = df_hold["ENTRY_AGE"].isna().values

    def met(yy, pp):
        a, b = pendiente_intercepto(yy, pp)
        return dict(N=int(len(yy)), AUC=auc_seguro(yy, pp), PR_AUC=float(average_precision_score(yy, pp)),
                    Brier=float(brier_score_loss(yy, pp)), ECE=ece_uniforme(yy, pp), ECE_q=ece_cuantiles(yy, pp),
                    cal_intercepto=a, cal_pendiente=b)

    todos, comp = met(y, p), met(y[~sin], p[~sin])
    dif = {k: comp[k] - todos[k] for k in ("AUC", "PR_AUC", "Brier", "ECE", "ECE_q")}
    print(f"  hold-out: todos AUC={todos['AUC']:.5f} | casos completos AUC={comp['AUC']:.5f} | dif={dif['AUC']:+.2e}")
    return dict(
        estudiantes_sin_edad=int(falta.sum()), estudiantes=int(len(falta)),
        pct_sin_edad=float(falta.mean()), smd=smd, smd_max_abs=float(max(abs(v) for v in smd.values())),
        variables_little=["ENTRY_AGE", "N_ENROLLED"] + list(variables.keys()), little=lt,
        holdout_registros_sin_edad=int(sin.sum()), holdout_todos=todos, holdout_casos_completos=comp,
        holdout_diferencia=dif,
        nota=("Little (1988) con una sola variable incompleta: compara las medias de las variables observadas "
              "entre los dos patrones; con n > 1.5 M detecta diferencias triviales, por eso se acompana de las SMD "
              "(|SMD| < 0.1 suele considerarse despreciable)."))


# ------------------------------------------------------- (c) reetiquetado
def bloque_reetiquetado(df, y, p, umbral):
    banner("  (c) reetiquetado diferencial por sector (traslados no observados)")
    sector = etiquetas_atributo(df, "IS_PRIVATE")
    auc = AUCRapido(y, p)
    n_k = int(round(C.TOPK_EQUIDAD * len(p)))
    sel = np.zeros(len(p), bool)
    sel[np.argsort(-p, kind="stable")[:n_k]] = True
    alerta = p >= umbral
    cod, _ = pd.factorize(df["GUID_PERSONA"])
    # estudiantes con al menos un registro positivo, por sector, y su riesgo medio en esos registros
    pos = pd.DataFrame({"e": cod[y == 1], "s": sector[y == 1], "p": p[y == 1]}).groupby("e").agg(
        s=("s", "first"), p=("p", "mean"))
    rng = np.random.default_rng(C.SEMILLA)

    def metricas(yv):
        out = {}
        for s in ("Public", "Private"):
            m = sector == s
            pos_s = m & yv
            out[s] = dict(AUC=auc(m, yv), prevalencia=float(yv[m].mean()),
                          FNR=float((~alerta[pos_s]).mean()) if pos_s.any() else float("nan"),
                          recall_top10=float(sel[pos_s].mean()) if pos_s.any() else float("nan"),
                          OE=float(yv[m].mean() / p[m].mean()))
        out["dif_AUC_priv_menos_pub"] = out["Private"]["AUC"] - out["Public"]["AUC"]
        out["brecha_AUC"] = abs(out["dif_AUC_priv_menos_pub"])
        out["AUC_global"] = auc(np.ones(len(yv), bool), yv)
        return out

    base = metricas(y.astype(bool))
    escenarios = []
    with Cronometro("simulacion"):
        for mec in MECANISMOS:
            for q_pub in Q_GRID:
                for q_priv in Q_GRID:
                    reps = []
                    nrep = 1 if q_pub == q_priv == 0 else N_REP_SIM
                    for _ in range(nrep):
                        elegidos = []
                        for s, q in (("Public", q_pub), ("Private", q_priv)):
                            cand = pos[pos["s"] == s]
                            k = int(round(q * len(cand)))
                            if k == 0:
                                continue
                            if mec == "random":
                                w = None
                            else:
                                r = cand["p"].rank(pct=True).values
                                w = (1 - r + 1e-9) if mec == "low_risk" else (r + 1e-9)
                                w = w / w.sum()
                            elegidos.append(rng.choice(cand.index.values, size=k, replace=False, p=w))
                        yv = y.astype(bool).copy()
                        if elegidos:
                            flip = np.isin(cod, np.concatenate(elegidos)) & yv
                            yv[flip] = False
                        reps.append(metricas(yv))
                    resumen = {}
                    for clave in ("brecha_AUC", "dif_AUC_priv_menos_pub", "AUC_global"):
                        v = np.array([r[clave] for r in reps])
                        resumen[clave] = [float(v.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                    for s in ("Public", "Private"):
                        for m_ in ("AUC", "FNR", "recall_top10", "OE", "prevalencia"):
                            v = np.array([r[s][m_] for r in reps])
                            resumen[f"{m_}_{s}"] = [float(v.mean()), float(np.percentile(v, 2.5)),
                                                    float(np.percentile(v, 97.5))]
                    resumen["conclusion_cambia"] = bool(
                        (resumen["brecha_AUC"][0] > C.UMBRAL_BRECHA_AUC) != (base["brecha_AUC"] > C.UMBRAL_BRECHA_AUC))
                    escenarios.append(dict(mecanismo=mec, q_publico=q_pub, q_privado=q_priv, repeticiones=nrep,
                                           **resumen))
                    print(f"  {mec:9s} q_pub={q_pub:.2f} q_priv={q_priv:.2f} brecha={resumen['brecha_AUC'][0]:.4f} "
                          f"AUC pub={resumen['AUC_Public'][0]:.4f} priv={resumen['AUC_Private'][0]:.4f}")
    return dict(base=base, escenarios=escenarios, q_grid=list(Q_GRID), mecanismos=list(MECANISMOS),
                n_rep=N_REP_SIM, estudiantes_con_positivo={s: int((pos["s"] == s).sum()) for s in ("Public", "Private")},
                nota=("Se reetiquetan ESTUDIANTES (todos sus registros positivos pasan a 0). low_risk: la "
                      "probabilidad de ser traslado decrece con el riesgo medio predicho; high_risk: crece."))


def main():
    C.asegurar_carpetas()
    banner(f"v02 · SENSIBILIDADES PARA LOS REVISORES ({C.NIVEL})")
    r3, r5 = leer_json("r03_modelo_final"), leer_json("r05_equidad")
    df = pd.read_parquet(ruta_hold())
    y = df["y_h2"].values.astype(int)
    p = df[f"p_cal_{r3['principal']}"].values.astype(float)
    print(f"  hold-out: {len(df):,} registros | {df['GUID_PERSONA'].nunique():,} estudiantes | prev {y.mean():.4f}")
    out = dict(n_registros=int(len(df)), n_estudiantes=int(df["GUID_PERSONA"].nunique()),
               modelo=r3["principal"], umbral=r3["umbral"])
    out["precision_equidad"] = bloque_precision(df, y, p, r5)
    out["edad_faltante"] = bloque_faltantes(df, y, p)
    out["reetiquetado_sector"] = bloque_reetiquetado(df, y, p, r3["umbral"])
    guardar_json("v02_sensibilidades", out)


if __name__ == "__main__":
    with registro("v02_sensibilidades",
                  entradas=[ruta_hold(), C.tray_path(), C.SALIDAS / f"r03_modelo_final_{C.NIVEL}.json",
                            C.SALIDAS / f"r05_equidad_{C.NIVEL}.json"]):
        main()
