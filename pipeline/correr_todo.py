# -*- coding: utf-8 -*-
"""
correr_todo.py — ejecuta la revision en orden. Cada paso se puede correr
por separado; este orquestador solo encadena y se detiene ante el primer error.

USO:
    python correr_todo.py                 # r00 -> r12, v02, r13-r15 -> r11 (pregrado)
    python correr_todo.py --desde r03     # retoma desde un paso
    python correr_todo.py --sensibilidad  # ademas corre r01-r03 y r11 con REV_NIVEL=todos
"""
import os
import subprocess
import sys
import time
from pathlib import Path

PASOS = ["r00_diagnostico_poblacion", "r01_construir_person_period",
         "r02_seleccion_desbalance_oof", "r03_modelo_final_holdout", "r04_robustez",
         "r05_equidad", "r06_calibracion", "r07_riesgo_discreto_cohorte",
         "r08_incidencia_acumulada", "r09_shap", "r10_contaminacion_y_consistencia",
         "r12_complementos", "v02_sensibilidades", "r13_utilidad_decision", "r15_recalibracion",
         "r14_benchmark_supervivencia", "r11_exportar_latex"]
AQUI = Path(__file__).resolve().parent


def correr(paso, entorno=None):
    print(f"\n######## {paso} ########", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, str(AQUI / f"{paso}.py")], cwd=AQUI,
                       env={**os.environ, **(entorno or {})})
    if r.returncode != 0:
        sys.exit(f"[DETENIDO] {paso} termino con error ({r.returncode}).")
    print(f"######## {paso} OK ({(time.time() - t0) / 60:.1f} min)")


def main():
    args = sys.argv[1:]
    desde = args[args.index("--desde") + 1] if "--desde" in args else PASOS[0]
    inicio = next(i for i, p in enumerate(PASOS) if p.startswith(desde))
    for paso in PASOS[inicio:]:
        correr(paso)
    if "--sensibilidad" in args:
        for paso in ("r01_construir_person_period", "r02_seleccion_desbalance_oof",
                     "r03_modelo_final_holdout", "r11_exportar_latex"):
            correr(paso, {"REV_NIVEL": "todos"})
        correr("r11_exportar_latex")          # rehace la tabla SM de sensibilidad


if __name__ == "__main__":
    main()
