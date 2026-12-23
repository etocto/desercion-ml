# -*- coding: utf-8 -*-
"""
v03_retorno_enaho.py                         (revisores externos: D05)
============================================================================
Valor de evitar una desercion universitaria en el Peru, estimado con los
microdatos oficiales de la ENAHO (INEI). Sirve de referencia para V en el
analisis de costo-beneficio de r13 (V* = c / (e * precision)).

Que calcula (poblacion ocupada de 25 a 64 anios, ponderada con fac500a):
  1. Ingreso laboral anual medio y mediano por nivel: secundaria completa,
     superior universitaria incompleta y superior universitaria completa.
     Se excluye a quien sigue matriculado (p306 = 1), para que "incompleta"
     se acerque a "no termino" y no a "aun estudia".
  2. Prima de terminar la universidad: regresion ponderada del log del
     ingreso laboral sobre el nivel educativo, edad, edad^2, sexo y area
     (urbana/rural), con errores robustos (HC1). exp(b) - 1 es la prima de
     "completa" frente a "incompleta".
  3. Brecha anual por grupo de edad (completa - incompleta), sin ajustar y
     ajustada con la prima de la regresion, y su valor presente a los 25
     anios hasta los 64 con tasas de descuento de 0 %, 3 % y 5 %.
  4. Cuantos anios de brecha hacen falta para alcanzar el V* de r13 (si ya
     existe salidas/r13_utilidad_<nivel>.json con escenarios publicados).

Advertencia para el texto: la brecha no es causal (seleccion por
habilidad, origen familiar, carrera). La prima ajustada reduce, pero no
elimina, ese sesgo. Es una referencia de orden de magnitud para V.

DATOS (los descargas tu; son publicos):
  INEI, Microdatos > Encuesta Nacional de Hogares (ENAHO) metodologia
  actualizada > Condiciones de vida y pobreza > anual. Del anio mas reciente
  disponible descarga:
     Modulo 300 (Educacion)          -> enaho01a-<anio>-300  (.dta o .sav)
     Modulo 500 (Empleo e ingresos)  -> enaho01a-<anio>-500  (.dta o .sav)
  y guardalos en desercion-ml/data/raw/enaho/ (o fija REV_ENAHO_DIR).
  Prefiere .dta o .sav: el script lee las etiquetas de p301a para ubicar
  "superior universitaria incompleta/completa" sin suponer codigos.
  Revisa en el log que las etiquetas y variables impresas coincidan con el
  diccionario del INEI que viene con la descarga.

Variables usadas (verificalas en el diccionario del INEI):
  claves: conglome, vivienda, hogar, codperso
  modulo 300: p301a (nivel educativo aprobado), p306 (matriculado este anio)
  modulo 500: p207 (sexo), p208a (edad), ocu500 (1 = ocupado), fac500a
              (factor de expansion), estrato (area; 1-5 urbano, 6-8 rural)
              componentes anuales del ingreso laboral:
              i524a1, d529t, i530a, d536, i538a1, d540t, i541a, d543, d544t

Salida   : salidas/v03_retorno_enaho_<nivel>.json
Log      : salidas/logs/v03_retorno_enaho_<nivel>_<fecha>.log
Tiempo   : segundos.
USO      : python v03_retorno_enaho.py            (anio por defecto: 2025)
           REV_ENAHO_ANIO=2024 python v03_retorno_enaho.py
============================================================================
"""
from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

import config_revision as C
from comun import _md5, banner, guardar_json, leer_json, registro

ANIO = os.environ.get("REV_ENAHO_ANIO", "2025")
CARPETA = Path(os.environ.get("REV_ENAHO_DIR", C.RAIZ_REPO / "data" / "raw" / "enaho"))
CLAVES = ["conglome", "vivienda", "hogar", "codperso"]
COMPONENTES = ["i524a1", "d529t", "i530a", "d536", "i538a1", "d540t", "i541a", "d543", "d544t"]
EDAD_MIN, EDAD_MAX = 25, 64
TASAS = (0.0, 0.03, 0.05)
GRUPOS_EDAD = [(25, 29), (30, 34), (35, 39), (40, 44), (45, 49), (50, 54), (55, 59), (60, 64)]
MIN_CELDA = 30        # observaciones minimas por celda nivel x edad para reportar


def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", s).strip()


def buscar(modulo: str) -> Path:
    """Busca el archivo del modulo tambien dentro de las subcarpetas que crea el .zip del INEI
    (p. ej. 966-Modulo03/Enaho01A-2024-300.dta). Prefiere el nombre exacto ...-<anio>-<modulo>.<ext>."""
    if not CARPETA.exists():
        raise SystemExit(f"[ERROR] No existe la carpeta {CARPETA}")
    todos = [p for p in CARPETA.rglob("*") if p.is_file()]
    for ext in (".dta", ".sav", ".csv"):
        exactos = [p for p in todos if re.search(rf"{ANIO}-{modulo}\{ext}$", p.name, re.I)]
        if exactos:
            return sorted(exactos)[0]
        aprox = [p for p in todos if re.search(rf"{ANIO}.*{modulo}.*\{ext}$", p.name, re.I)]
        if aprox:
            return sorted(aprox)[0]
    raise SystemExit(f"[ERROR] No encuentro el modulo {modulo} de {ANIO} en {CARPETA} ni en sus subcarpetas "
                     f"(.dta, .sav o .csv). Archivos vistos: {[p.name for p in todos][:20]}")


def leer(ruta: Path, columnas: list[str]):
    """Devuelve (DataFrame con codigos numericos, etiquetas de valores {var: {codigo: etiqueta}})."""
    etiquetas = {}
    if ruta.suffix.lower() == ".dta":
        # solo se leen las columnas necesarias (el modulo 500 tiene mas de 1,400 variables)
        with pd.io.stata.StataReader(str(ruta)) as lector:
            nombres = list(lector.variable_labels().keys())
        mapa = {c.lower(): c for c in nombres}
        usar = [mapa[c] for c in columnas if c in mapa]
        # lectura por bloques para no cargar el archivo completo en memoria
        trozos = []
        with pd.read_stata(ruta, columns=usar, convert_categoricals=False, chunksize=50_000) as lector:
            for trozo in lector:
                trozos.append(trozo)
        df = pd.concat(trozos, ignore_index=True)
        if "p301a" in mapa and mapa["p301a"] in usar:
            try:          # etiquetas de p301a desde el diccionario de valores del propio archivo
                with pd.io.stata.StataReader(str(ruta)) as lector:
                    vl = lector.value_labels()
                clave = next((k for k in vl if k.lower() == "p301a"), None)
                if clave is not None:
                    etiquetas["p301a"] = vl[clave]
                else:
                    print(f"  [AVISO] {ruta.name}: no hay etiquetas de valores para p301a")
            except Exception as e:
                print(f"  [AVISO] no pude leer las etiquetas de p301a: {e}")
    elif ruta.suffix.lower() == ".sav":
        import pyreadstat
        df, meta = pyreadstat.read_sav(str(ruta))
        etiquetas = {k.lower(): v for k, v in meta.variable_value_labels.items()}
    else:
        df = pd.read_csv(ruta, low_memory=False, encoding="latin-1")
    df.columns = [c.lower() for c in df.columns]
    etiquetas = {k: {int(float(c)): v for c, v in d.items() if pd.notna(c)} for k, d in etiquetas.items()}
    faltan = [c for c in columnas if c not in df.columns]
    if faltan:
        print(f"  [AVISO] {ruta.name}: faltan {faltan}")
    return df[[c for c in columnas if c in df.columns]].copy(), etiquetas


def codigos_nivel(etiquetas: dict) -> dict:
    """Ubica los codigos de p301a por su etiqueta."""
    lab = {k: norm(v) for k, v in etiquetas.get("p301a", {}).items()}
    if not lab:
        # sin etiquetas (csv): codigos del diccionario ENAHO, que hay que confirmar en el log
        print("  [AVISO] p301a sin etiquetas: se usan los codigos 6, 9 y 10 (confirmar en el diccionario)")
        return {"secundaria_completa": 6, "univ_incompleta": 9, "univ_completa": 10}

    def uno(patron, excluir=None):
        hits = [k for k, v in lab.items() if re.search(patron, v) and not (excluir and re.search(excluir, v))]
        if len(hits) != 1:
            raise SystemExit(f"[ERROR] p301a: no pude ubicar de forma unica '{patron}': {lab}")
        return int(hits[0])

    cod = {"secundaria_completa": uno(r"secun(daria|\.)? completa"),
           "univ_incompleta": uno(r"superior univ(ersitaria|\.)? incompleta"),
           "univ_completa": uno(r"superior univ(ersitaria|\.)? completa")}
    print("  etiquetas de p301a:")
    for k, v in sorted(etiquetas["p301a"].items()):
        marca = " <-" if int(k) in cod.values() else ""
        print(f"    {int(k):>3} {v}{marca}")
    return cod


def wmedia(x, w):
    return float(np.sum(x * w) / np.sum(w))


def wmediana(x, w):
    o = np.argsort(x)
    x, w = np.asarray(x)[o], np.asarray(w)[o]
    c = np.cumsum(w)
    return float(x[np.searchsorted(c, c[-1] / 2)])


def main():
    C.asegurar_carpetas()
    banner(f"v03 · VALOR DE EVITAR UNA DESERCION: PRIMA DE TERMINAR LA UNIVERSIDAD (ENAHO {ANIO})")
    r300, r500 = buscar("300"), buscar("500")
    for rr in (r300, r500):
        print(f"  {rr.name}: {rr.stat().st_size:,} bytes | md5 {_md5(rr)}")
    e300, lab300 = leer(r300, CLAVES + ["p301a", "p306"])
    e500, _ = leer(r500, CLAVES + ["p207", "p208a", "ocu500", "fac500a", "estrato"] + COMPONENTES)
    cod = codigos_nivel(lab300)
    d = e500.merge(e300.drop_duplicates(CLAVES), on=CLAVES, how="left")
    n0 = len(d)
    for c in ["p208a", "ocu500", "fac500a", "p301a", "p306", "p207", "estrato"] + COMPONENTES:
        if c in d:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    comp = [c for c in COMPONENTES if c in d]
    d["ingreso_anual"] = d[comp].fillna(0).sum(axis=1)
    filtro = (d["ocu500"] == 1) & d["p208a"].between(EDAD_MIN, EDAD_MAX) & d["fac500a"].gt(0)
    if "p306" in d:
        filtro &= d["p306"] != 1
    d = d[filtro & d["p301a"].isin(cod.values())].copy()
    inv = {v: k for k, v in cod.items()}
    d["nivel"] = d["p301a"].map(inv)
    print(f"  registros del modulo 500: {n0:,} | ocupados de {EDAD_MIN}-{EDAD_MAX} en los tres niveles: {len(d):,}")
    print(f"  componentes de ingreso usados: {comp}")

    # 1. ingreso por nivel
    niveles = {}
    for nv, g in d.groupby("nivel"):
        pos = g[g["ingreso_anual"] > 0]
        niveles[nv] = dict(n=int(len(g)), n_con_ingreso=int(len(pos)), poblacion=float(g["fac500a"].sum()),
                           media_anual=wmedia(pos["ingreso_anual"].values, pos["fac500a"].values),
                           mediana_anual=wmediana(pos["ingreso_anual"].values, pos["fac500a"].values))
        print(f"  {nv:20s} n={len(g):6,} media S/ {niveles[nv]['media_anual']:10,.0f} "
              f"mediana S/ {niveles[nv]['mediana_anual']:10,.0f}")

    # 2. prima ajustada (log ingreso; ingreso > 0)
    import statsmodels.api as sm
    r = d[d["ingreso_anual"] > 0].copy()
    r["log_ing"] = np.log(r["ingreso_anual"])
    r["edad"] = r["p208a"]
    r["edad2"] = r["edad"] ** 2
    r["mujer"] = (r["p207"] == 2).astype(float) if "p207" in r else 0.0
    r["rural"] = (r["estrato"] >= 6).astype(float) if "estrato" in r else 0.0
    X = pd.get_dummies(r["nivel"], dtype=float).drop(columns="univ_incompleta")
    X = sm.add_constant(pd.concat([X, r[["edad", "edad2", "mujer", "rural"]]], axis=1))
    m = sm.WLS(r["log_ing"], X, weights=r["fac500a"]).fit(cov_type="HC1")
    b, se = float(m.params["univ_completa"]), float(m.bse["univ_completa"])
    prima = dict(beta=b, se=se, prima=float(np.exp(b) - 1),
                 ic=[float(np.exp(b - 1.96 * se) - 1), float(np.exp(b + 1.96 * se) - 1)],
                 beta_secundaria=float(m.params.get("secundaria_completa", np.nan)), n=int(m.nobs))
    print(f"  prima de terminar (completa vs incompleta, ajustada): {100 * prima['prima']:.1f} % "
          f"[{100 * prima['ic'][0]:.1f}, {100 * prima['ic'][1]:.1f}]")

    # 3. brecha por edad y valor presente
    perfil = []
    for a0, a1 in GRUPOS_EDAD:
        fila = dict(edad=f"{a0}-{a1}")
        for nv in ("univ_incompleta", "univ_completa"):
            g = r[(r["nivel"] == nv) & r["edad"].between(a0, a1)]
            fila[f"n_{nv}"] = int(len(g))
            fila[f"media_{nv}"] = wmedia(g["ingreso_anual"].values, g["fac500a"].values) if len(g) >= MIN_CELDA else None
        if fila["media_univ_incompleta"] is not None and fila["media_univ_completa"] is not None:
            fila["brecha_cruda"] = fila["media_univ_completa"] - fila["media_univ_incompleta"]
        else:
            fila["brecha_cruda"] = None
        fila["brecha_ajustada"] = (None if fila["media_univ_incompleta"] is None
                                   else fila["media_univ_incompleta"] * prima["prima"])
        perfil.append(fila)
    vp = {}
    for clave in ("brecha_cruda", "brecha_ajustada"):
        for tasa in TASAS:
            total = 0.0
            for f, (a0, a1) in zip(perfil, GRUPOS_EDAD):
                if f[clave] is None:
                    continue
                for edad in range(a0, a1 + 1):
                    total += f[clave] / (1 + tasa) ** (edad - EDAD_MIN)
            vp[f"{clave}_{int(100 * tasa)}"] = total
    for k, v in vp.items():
        print(f"  valor presente {k:22s} S/ {v:12,.0f}")
    brecha_anual_media = dict(
        cruda=float(np.nanmean([f["brecha_cruda"] for f in perfil if f["brecha_cruda"] is not None])),
        ajustada=float(np.nanmean([f["brecha_ajustada"] for f in perfil if f["brecha_ajustada"] is not None])))

    # 4. comparacion con V* de r13
    comparacion = []
    r13 = leer_json("r13_utilidad", obligatorio=False)
    if r13 and r13["costos"].get("escenarios_publicados"):
        for e in r13["costos"]["escenarios_publicados"]:
            if abs(e["k"] - 0.10) > 1e-9:
                continue
            comparacion.append(dict(escenario=e["nombre"], clave=e.get("clave"), valor_minimo_V=e["valor_minimo_V"],
                                    anios_brecha_ajustada=e["valor_minimo_V"] / brecha_anual_media["ajustada"],
                                    anios_brecha_cruda=e["valor_minimo_V"] / brecha_anual_media["cruda"],
                                    cubre_vp_ajustado_3=bool(vp["brecha_ajustada_3"] >= e["valor_minimo_V"])))
            print(f"  {e['nombre'][:40]:40s} V* S/ {e['valor_minimo_V']:,.0f} = "
                  f"{comparacion[-1]['anios_brecha_ajustada']:.1f} anios de brecha ajustada")
    guardar_json("v03_retorno_enaho", dict(
        anio_enaho=ANIO, archivos=[r300.name, r500.name], codigos_p301a=cod, componentes_ingreso=comp,
        edad=[EDAD_MIN, EDAD_MAX], excluye_matriculados="p306" in e300, niveles=niveles, prima_completar=prima,
        perfil_edad=perfil, valor_presente=vp, brecha_anual_media=brecha_anual_media,
        comparacion_v_estrella=comparacion, min_celda=MIN_CELDA,
        nota=("Ingreso laboral anual (suma de componentes del modulo 500), ocupados de 25 a 64 anios, "
              "ponderado con fac500a. Asociacion, no efecto causal.")))


if __name__ == "__main__":
    with registro("v03_retorno_enaho", entradas=[]):
        main()
