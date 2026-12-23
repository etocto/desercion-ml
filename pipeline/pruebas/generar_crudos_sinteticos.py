# -*- coding: utf-8 -*-
"""
Genera CSV SINTETICOS con la misma estructura que matriculado_*.csv y
egresado_*.csv de SUNEDU, para probar el pipeline r00-r11 de punta a punta
en pocos minutos. NO son datos reales y no sirven para el analisis.

USO:  python pruebas/generar_crudos_sinteticos.py <carpeta_destino> [n_estudiantes]
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

DEPTOS = ["Lima", "Arequipa", "Cusco", "Puno", "Piura", "Junín", "La Libertad",
          "Loreto", "Callao", "Ica"]
AREAS = ["Ciencias Administrativas y Derecho", "Ingeniería, Industria y Construcción",
         "Salud y bienestar", "Educación", "Ciencias Sociales, Periodismo e Información",
         "Tecnología de la Información y la Comunicación", "Sin información"]


def sem_nombre(i: int) -> str:
    anio = 2020 + (i - 1) // 2
    return f"{anio}_{'I' if i % 2 == 1 else 'II'}"


def main(destino: str, n: int = 20000, semilla: int = 7):
    rng = np.random.default_rng(semilla)
    dest = Path(destino)
    dest.mkdir(parents=True, exist_ok=True)
    filas = {i: [] for i in range(1, 13)}
    egresos = []
    for _ in range(n):
        gid = "{" + str(uuid.UUID(int=int(rng.integers(0, 2**63)))).upper() + "}"
        posgrado = rng.random() < 0.18
        nivel = ("Maestría" if rng.random() < 0.7 else "Segunda Especialidad") if posgrado \
            else "Carrera Profesional"
        dur_prog = 4 if posgrado else 10
        entry = int(rng.integers(-3, 11))             # <1 = ingreso previo a 2020
        anio_ing = 2020 + (entry - 1) // 2 if entry >= 1 else 2019 - int(rng.integers(0, 3))
        edad = int(np.clip(rng.normal(30 if posgrado else 19, 4 if posgrado else 2.5), 15, 70))
        priv = rng.random() < 0.78
        lic = rng.choice(["Licenciada", "Licencia Denegada", "Ley de Creación"], p=[0.93, 0.05, 0.02])
        depto = rng.choice(DEPTOS)
        area = rng.choice(AREAS)
        sexo = rng.choice(["F", "M"])
        disc = rng.choice(["", "LEVE", "MODERADO"], p=[0.995, 0.003, 0.002])
        nac = rng.choice(["PERUANA", "VENEZOLANA", "COLOMBIANA"], p=[0.99, 0.007, 0.003])
        inst = f"2600{int(rng.integers(0, 40)):05d}"
        riesgo = 0.10 + 0.06 * (not priv) + 0.05 * (lic != "Licenciada") + 0.004 * max(edad - 20, 0) \
            + (0.03 if entry in (1, 2, 3, 4) else 0)
        # trayectoria semestre a semestre
        s, matriculado, cursados = max(entry, 1), [], 0
        if entry < 1:
            cursados = 1 - entry
        while s <= 12:
            if rng.random() < 0.04 and cursados > 1:      # stop-out de un semestre
                s += 1
                continue
            matriculado.append(s)
            cursados += 1
            if cursados >= dur_prog:
                break
            if rng.random() < riesgo * (1.4 if cursados <= 3 else 0.6):
                break
            s += 1
        for sm in matriculado:
            filas[sm].append(dict(
                GUID_PERSONA=gid, TIPO_GESTION="Privado" if priv else "Público", LICENCIA=lic,
                DEPARTAMENTO_LOCAL=depto, NOMBRE_GRUPO_1=area, NIVEL_ACADEMICO=nivel,
                EDAD=edad + (sm - max(entry, 1)) // 2 if rng.random() > 0.002 else "",
                ANIO_NACIMIENTO=anio_ing - edad, ANIO_PERIODO_INGRESO=anio_ing,
                CODIGO_INEI=inst, NOMBRE_ENTIDAD=f"Universidad {inst}", TIPO_ENTIDAD="Universidad",
                SEXO=sexo, CERT_GRAVEDAD=disc, NACIONALIDAD=nac))
        if matriculado and cursados >= dur_prog:
            g = matriculado[-1]
            if g >= 5:                                  # egresado_* existe desde 2022
                anio = 2020 + (g - 1) // 2
                egresos.append(dict(
                    CODIGO_INEI=inst, NOMBRE_ENTIDAD=f"Universidad {inst}", TIPO_GESTION="Privado",
                    LICENCIADO=lic, NIVEL_ACADEMICO=nivel,
                    PERIODO_EGRESO=f"{anio}-{1 if g % 2 == 1 else 2}",
                    FECHA_EGRESO=f"{anio}-{'06' if g % 2 == 1 else '12'}-15 00:00:00.0000000",
                    SEXO=sexo, NACIONALIDAD=nac, IDENTIFICADOR_PERSONA=gid, ANIO=anio))
        # algunos ingresantes a posgrado tienen un egreso previo de pregrado
        if posgrado and rng.random() < 0.5:
            egresos.append(dict(
                CODIGO_INEI=inst, NOMBRE_ENTIDAD="X", TIPO_GESTION="Privado", LICENCIADO="Licenciada",
                NIVEL_ACADEMICO="Carrera Profesional", PERIODO_EGRESO="2022-1",
                FECHA_EGRESO="2022-06-01 00:00:00.0000000", SEXO=sexo, NACIONALIDAD=nac,
                IDENTIFICADOR_PERSONA=gid, ANIO=2022))
    for i in range(1, 13):
        pd.DataFrame(filas[i]).to_csv(dest / f"matriculado_{sem_nombre(i)}.csv", sep="|",
                                      index=False, encoding="latin-1")
    eg = pd.DataFrame(egresos)
    for anio in (2022, 2023, 2024, 2025):
        eg[eg["ANIO"] == anio].to_csv(dest / f"egresado_{anio}.csv", sep="|", index=False,
                                      encoding="latin-1")
    print(f"CSV sinteticos en {dest}: {n:,} estudiantes, {len(eg):,} egresos")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20000)
