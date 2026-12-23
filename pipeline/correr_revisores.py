# -*- coding: utf-8 -*-
"""
correr_revisores.py — corre, en orden, los analisis pedidos por los revisores
externos (reviewL.docx) y al final r11 para regenerar macros y tablas.
Se detiene ante el primer error.

  1. v02_sensibilidades          D11, D12, D13   (minutos; sin reentrenar)
  2. r13_utilidad_decision       D05, D06, D20   (corto; sin reentrenar)
  3. r15_recalibracion           D09, D10        (corto; sin reentrenar)
  4. r14_benchmark_supervivencia D03             (moderado: ajuste + bootstrap)
  5. r11_exportar_latex          macros y tablas del SM

Registro:
  * cada script escribe su propio log en salidas/logs/<script>_<nivel>_<fecha>.log
  * este orquestador escribe salidas/logs/correr_revisores_<fecha>.log con la
    salida completa de todos los pasos, sus tiempos y el estado final.

USO:
    python correr_revisores.py                  # los cinco pasos
    python correr_revisores.py --desde r14      # retoma desde un paso
    python correr_revisores.py --solo v02       # un solo paso (y luego r11)
"""
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PASOS = ["v02_sensibilidades", "r13_utilidad_decision", "r15_recalibracion",
         "r14_benchmark_supervivencia", "r11_exportar_latex"]
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import config_revision as C  # noqa: E402


def main():
    args = sys.argv[1:]
    pasos = PASOS
    if "--desde" in args:
        desde = args[args.index("--desde") + 1]
        pasos = PASOS[next(i for i, p in enumerate(PASOS) if p.startswith(desde)):]
    if "--solo" in args:
        solo = args[args.index("--solo") + 1]
        pasos = [p for p in PASOS if p.startswith(solo)]
        if pasos and pasos[0] != "r11_exportar_latex":
            pasos.append("r11_exportar_latex")
    carpeta = C.SALIDAS / "logs"
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f"correr_revisores_{datetime.now():%Y%m%d_%H%M%S}.log"
    t_total = time.time()
    with open(ruta, "w", encoding="utf-8") as log:
        def escribir(s):
            sys.stdout.write(s)
            sys.stdout.flush()
            log.write(s)
            log.flush()

        escribir(f"# correr_revisores | inicio {datetime.now():%Y-%m-%d %H:%M:%S} | Python {sys.version.split()[0]}\n")
        escribir(f"# pasos: {', '.join(pasos)}\n")
        resumen = []
        for paso in pasos:
            escribir(f"\n######## {paso} ########\n")
            t0 = time.time()
            proc = subprocess.Popen([sys.executable, "-u", str(AQUI / f"{paso}.py")], cwd=AQUI,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            for linea in proc.stdout:
                escribir(linea)
            proc.wait()
            minutos = (time.time() - t0) / 60
            resumen.append((paso, proc.returncode, minutos))
            if proc.returncode != 0:
                escribir(f"######## {paso} TERMINO CON ERROR ({proc.returncode}) tras {minutos:.1f} min\n")
                break
            escribir(f"######## {paso} OK ({minutos:.1f} min)\n")
        escribir("\n# RESUMEN\n")
        for paso, rc, minutos in resumen:
            escribir(f"#   {paso:30s} {'OK' if rc == 0 else f'ERROR {rc}':10s} {minutos:6.1f} min\n")
        escribir(f"# total {(time.time() - t_total) / 60:.1f} min | log -> {ruta}\n")
    if any(rc != 0 for _, rc, _ in resumen):
        sys.exit(1)


if __name__ == "__main__":
    main()
