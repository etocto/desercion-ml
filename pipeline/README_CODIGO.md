# Pipeline de análisis

Scripts en Python que construyen las etiquetas, entrenan y evalúan el modelo y escriben todas las cifras del manuscrito en `../manuscript_outputs/`. Ningún número se copia a mano: todos salen de `resultados_macros.tex` y de `tablas/*.tex`, que genera `r11_exportar_latex.py`.

## Cómo correrlo

Desde esta carpeta, con Python 3.13 y los paquetes de `../requirements.txt`, y con los CSV de SUNEDU en `../data/raw/`:

```bash
python correr_todo.py                    # r00 -> r12, población principal (solo pregrado)
python correr_todo.py --desde r03        # retoma desde un paso
python correr_todo.py --sensibilidad     # además: todos los niveles académicos
python correr_revisores.py               # v02 -> r13 -> r15 -> r14 -> r11
python correr_revisores.py --desde r14   # retoma desde un paso
```

Cada script también se puede correr solo (`python r05_equidad.py`). Con `REV_RAPIDO=1` se usa una submuestra de 60 000 estudiantes y menos réplicas de bootstrap; esas cifras **no** valen para el artículo.

### Prueba con datos sintéticos

```bash
python pruebas/generar_crudos_sinteticos.py /tmp/crudos_prueba 20000
REV_CRUDOS=/tmp/crudos_prueba REV_SALIDAS=/tmp/salidas_prueba REV_OVERLEAF=/tmp/latex_prueba \
python correr_todo.py
```

### Variables de entorno

| Variable | Uso |
|---|---|
| `REV_RAIZ_REPO` | raíz del repositorio (por defecto, la carpeta superior a esta) |
| `REV_CRUDOS` | carpeta de los CSV crudos (por defecto, `../data/raw/`) |
| `REV_SALIDAS` | carpeta de salidas JSON y figuras (por defecto, `salidas/`) |
| `REV_OVERLEAF` | carpeta que recibe macros, tablas y figuras (por defecto, `../manuscript_outputs/`) |
| `REV_NIVEL` | `pregrado` (principal) o `todos` (sensibilidad) |
| `REV_RAPIDO=1` | modo rápido |
| `REV_N_PERM`, `REV_N_REP_SIM`, `REV_N_BOOT_DCA`, `REV_R14_MAX_EST` | permutaciones (1000), repeticiones del reetiquetado (20), bootstrap de la curva de decisión (200) y estudiantes para ajustar r14 (300 000; 0 = todos) |

Los intermedios grandes (`data/interim/rev_*.parquet` y el modelo `rev_modelo_rf_*.joblib`) no se versionan; los regenera el pipeline.

## Pasos

| Paso | Qué hace | Tiempo aprox. |
|---|---|---|
| r00 | Lee los CSV; diagnóstico de nivel académico, edad, egresos y licencia | 10–25 min |
| r01 | Población de pregrado, desenlaces, construcción persona–periodo | 20–45 min |
| r02 | Estrategia de desbalance elegida solo con predicciones fuera de pliegue de desarrollo | 20–60 min |
| r03 | Cuatro modelos; Platt y umbral en fuera de pliegue; hold-out evaluado una vez; bootstrap de estudiantes; top-k; landmarks | 1–3 h |
| r04 | Validación rolling-origin, institucional y ablación de `COVID_COHORT` | 1–2 h |
| r05 | Auditoría de equidad (cuatro nociones, cinco atributos) | 20–40 min |
| r06 | Calibración por deciles, ECE, isotónica | < 5 min |
| r07 | Modelo de riesgo en tiempo discreto por cohorte | 5–20 min |
| r08 | Incidencia acumulada con eventos competitivos | < 5 min |
| r09 | SHAP e importancia por permutación | 10–30 min |
| r10 | Contaminación de etiquetas convencionales; ventanas de 1, 2 y 3 semestres | < 10 min |
| r12 | Complementos sin reentrenar: alcance de alertas, equidad en el tiempo, ABROCA, embudo por institución | 10–30 min |
| v01 | Trazabilidad: flujo de participantes y conciliaciones | < 1 min |
| v02 | Sensibilidades: brecha mínima detectable, permutación, edad faltante, reetiquetado por sector | minutos |
| v03 | Referencia de ingresos con la ENAHO | minutos |
| v04 | Comprueba que el estado de licencia no cambia entre semestres | segundos |
| r13 | Curvas de decisión, punto de equilibrio y carga de alertas | corto |
| r14 | Comparación con modelos de supervivencia en tiempo discreto | 20–40 min |
| r15 | Recalibración hacia adelante | corto |
| r16 | Asignación de alertas por landmark | segundos |
| r17 | Heterogeneidad entre instituciones (metaanálisis de efectos aleatorios) | < 1 min |
| r18 | Estabilidad de la recalibración | ~6 min |
| r19 | Niveles de riesgo y matrices de confusión | segundos |
| r20 | Reajustes sin `LICENSED` y con indicador de edad faltante | 20–40 min |
| r21 | Entrenamiento con la etiqueta convencional | 20–30 min |
| r22 | AUC dentro de las instituciones por landmark | < 1 min |
| r11 | Escribe macros, tablas y figuras en `../manuscript_outputs/` | segundos |

Las salidas agregadas quedan en `salidas/` (JSON por paso, con sufijo `_pregrado` o `_todos`) y `salidas/figuras_pregrado/`. Cada script deja un registro en `salidas/logs/` con el entorno y el MD5 de cada archivo de entrada.
