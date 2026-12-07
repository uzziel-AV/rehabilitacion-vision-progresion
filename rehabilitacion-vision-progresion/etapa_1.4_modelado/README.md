# Sub-etapa 1.4 · Modelado de la progresión temporal
**Proyecto 2 · Monitorización automática de progresión en rehabilitación con visión computacional**
Investigador: Héctor Alvarado Medina · Línea 1 · Ingeniería en Automatización y Robótica, UNAB · Profesor: Ángel Custodio Ruiz
Entrega: 24 de noviembre de 2026 (plan: 27-11-2026)

La sub-etapa 1.4 pide simular una secuencia de sesiones con los datos disponibles, modelar la evolución de los indicadores y definir cómo se resume la progresión. Parte de los indicadores de la 1.3 (hombro y codo, acción A022, cámara C002 de NTU RGB+D) y de las decisiones de su revisión: una sola cámara y prioridad a hombro y codo.

**Alcance.** La progresión es simulada y su magnitud está programada. Lo que se valida es el método (si recupera lo programado, si da falsas alarmas y cuántas sesiones necesita), no una mejoría clínica real; eso corresponde al piloto de la Etapa 2.

## 1. Contenido

| Archivo | Descripción |
|---|---|
| `Progresion_1.4.ipynb` / `.html` | Notebook ejecutado: base real, simulación, resumen por paciente, modelo mixto, Monte Carlo y sensibilidad. |
| `modelar_progresion.py` | Simulación, modelos, evaluación Monte Carlo y figuras (se ejecuta por línea de comandos). |
| `salida_progresion/` | Resultados (tablas y figuras), ver sección 4. |
| `validacion_manual_simetria/validacion_manual.csv` | Medición manual de la 1.3 de la que sale el ruido de medición del ROM. |
| `README.md` | Este archivo. |

El informe en Word (`Informe_Avance_1.4.docx`) se entrega aparte.

## 2. Cómo reproducirlo

**Notebook (no necesita los datos de NTU).** Abrir `Progresion_1.4.ipynb` junto a `modelar_progresion.py` y `salida_progresion/`, y ejecutar todas las celdas. Lee `base_real_por_persona.csv` y `parametros_simulacion.csv` y vuelve a simular y modelar; el Monte Carlo (500 réplicas) y la sensibilidad se leen de los CSV ya calculados. Requiere `pandas`, `numpy`, `scipy`, `matplotlib` y `statsmodels` (`pip install statsmodels`).

**Desde los datos de NTU (carpeta del proyecto de la 1.3):**
```
python modelar_progresion.py --segmento salida_ntu/indicadores_por_segmento.csv --por-frame salida_ntu/indicadores_por_frame.csv --manual-simetria validacion_manual_simetria/validacion_manual.csv --salida salida_progresion
```
Tarda unos tres a cuatro minutos (la evaluación Monte Carlo y la sensibilidad son lo más lento). Opciones: `--sesiones` (12), `--deficit` (0,30), `--repeticiones` (500 réplicas Monte Carlo) y `--semilla` (2026).

## 3. Diseño

**Datos de partida.** Acción A022 (brazos arriba), setup S001, cámara C002, 8 personas × 2 repeticiones (16 clips); hombro y codo. El ROM completo de cada persona y articulación es el promedio de sus lados y repeticiones plausibles; se descartan los lados cuyo ROM es menor que 60 % del mayor de esa persona (lado tapado o persona de perfil): hombro 4 de 31, codo 5 de 29.

**Ruido y MDC.** σ = desviación robusta (MAD) del error del ROM del pipeline frente a la medición manual (hombro y codo, 12 combinaciones clip-lado, validación de la 1.3) = 6,7°. La desviación estándar del mismo error es de 14,0° (incluye una falla de seguimiento) y se prueba en la sensibilidad como un ruido ×2. MDC 95 % = 1,96 · √2 · σ = 18,7°. Es mayor que el de 4,6° a 10,4° de la literatura para hombro y codo (Wang et al., 2023, usado en la 1.3 para el ROM mínimo de la simetría de 10°) porque ese valor es una repetibilidad test-retest de BlazePose medida en laboratorio con adultos sanos y movimientos definidos, mientras que el de este trabajo compara el pipeline con la medición manual sobre cuadros de un dataset público, incluye fallas de seguimiento y se estima con solo 12 pares; para decidir si un paciente cambió se usa el MDC de este sistema. La velocidad p95 usa la variación logarítmica entre repeticiones plausibles (0,28 en hombro, 0,31 en codo). La diferencia entre repeticiones de NTU no se usó como ruido del ROM (44°–48° con todos los lados) porque refleja el lado tapado y la vista, no la medición.

**Escenarios (12 sesiones, tres por semana durante cuatro semanas).** Un lado afectado al azar parte con un déficit de ≈ 30 % del ROM completo (variación entre personas) y el otro lado no cambia; el ruido gaussiano se suma en cada sesión.

| Escenario | Verdad programada |
|---|---|
| `mejora_lineal` | recupera entre 60 % y 100 % del déficit a ritmo constante |
| `mejora_meseta` | recupera lo mismo, rápido al inicio y luego se estabiliza |
| `sin_cambio` | el déficit se mantiene (mide falsas alarmas) |
| `retroceso` | el ROM baja 15 % del ROM completo en las 12 sesiones |

La velocidad p95 se escala con el ROM y la simetría (100 · ROM menor / ROM mayor) se calcula con los dos ROM observados.

**Resumen de la progresión.**
- *Pendiente* (°/sesión) de la recta por mínimos cuadrados, con su valor p.
- *% de mejora* = 100 · (promedio de las últimas 3 sesiones − promedio de las primeras 3) / promedio de las primeras 3.
- *Cambio frente al MDC:* el cambio (últimas 3 − primeras 3) es real si su valor absoluto supera el MDC del ROM. Con menos de 6 sesiones no se pueden comparar «primeras 3» con «últimas 3» y este criterio no se informa.
- *Población:* modelo lineal mixto `indicador ~ sesión` con intercepto y pendiente aleatorios por persona; si no converge, la prueba t sobre las pendientes individuales sirve de respaldo. En los casos límite la convergencia puede variar entre equipos (el hombro sin cambio converge o no).

## 4. Resultados (`salida_progresion/`)

| Archivo | Contenido |
|---|---|
| `base_real_por_persona.csv` | ROM completo y velocidad de referencia por persona y articulación. |
| `parametros_simulacion.csv` | σ, desviación empírica, MDC, ruido de velocidad, lados descartados. |
| `sesiones_simuladas.csv` | Las sesiones simuladas de una réplica (verdad y observación). |
| `resumen_por_paciente.csv` | Pendiente, % de mejora, cambio y criterio del MDC por persona, indicador y escenario. |
| `modelo_poblacional.csv` | Modelo mixto y prueba t por escenario, articulación e indicador. |
| `forma_curva_meseta.csv` | AIC del modelo lineal frente al cuadrático (escenario con meseta). |
| `montecarlo_resumen.csv` | 500 réplicas por escenario: sesgo, error, % sobre el MDC y % de pendiente significativa. |
| `sensibilidad_sesiones_ruido.csv` | Detección según número de sesiones (4, 6, 8, 12) y ruido (×0,5, ×1, ×2). |
| `fig1` a `fig5` (`.png`) | Curvas de evolución (todas las personas), tres indicadores, ejemplos por paciente con su resumen, detección por escenario y sensibilidad. |

**Resumen de resultados.**
- La pendiente se recupera sin sesgo (|sesgo| ≤ 0,01 °/sesión; error absoluto de 0,44 a 0,46 °/sesión).
- En mejora lineal la pendiente es significativa en 100 % (hombro) y 98 % (codo) de las personas; el criterio del MDC detecta 94 % y 84 %.
- Sin cambio: falsas alarmas de 5 % y 6 % con p < 0,05 y casi ninguna con el MDC.
- Retroceso: el MDC detecta 54 % y 34 %, porque el cambio programado (16°–19°) queda cerca del umbral de 18,7°; la pendiente detecta 92 % y 81 %.
- Con el ruido medido, la pendiente detecta la mejora en 90 % (hombro) y 81 % (codo) con 6 sesiones, 97 % y 92 % con 8 y 100 % y 98 % con 12 (con 4 sesiones, 59 % y 48 %). Con ruido ×2, 12 sesiones detectan 75 % y 63 %.
- El criterio del MDC calculado con el σ medido da 8 %–11 % de falsas alarmas si el ruido real es el doble: el MDC debe calcularse con el ruido del protocolo de captura.
- La simetría sigue bien la progresión (+2,02 %/sesión en hombro y +1,68 en codo, p < 0,001); la velocidad p95 es ruidosa (p = 0,114 y 0,083 en mejora lineal). Para resumir la progresión conviene apoyarse en el ROM y la simetría.
- En el escenario con meseta el modelo cuadrático tiene menor AIC que el lineal (hombro 686,5 frente a 702,8; codo 665,5 frente a 699,3).

## 5. Limitaciones
- Progresión simulada: la forma de las curvas y el déficit inicial son supuestos.
- 8 personas, una acción, un setup y una cámara; con tan pocas personas el modelo mixto con pendiente aleatoria no siempre converge.
- El ruido sale de 12 comparaciones frente a la medición manual (ruido de instrumento), no de mediciones repetidas; la variabilidad real entre sesiones puede ser mayor (se probó con el doble).
- El ruido es gaussiano e independiente: no incluye fallas de seguimiento ni cambios de cámara entre sesiones.
- Un solo lado afectado: la simetría se interpreta con ese diseño.

## 6. Próximos pasos
1. Sub-etapa 1.5: artículo metodológico con este modelo, la validación de la 1.3 y las figuras 1 a 5.
2. Etapa 2: protocolo de cámara fijo y medición en voluntarios sanos de la variabilidad entre sesiones para calcular un MDC propio.
3. Etapa 2: probar el modelo con sesiones reales en el piloto clínico.
4. Ampliar la evaluación con más personas (otras cámaras y acciones de NTU RGB+D 120) y con fallas de seguimiento simuladas.

## 7. Créditos y citas
Los datos de partida provienen de NTU RGB+D (laboratorio ROSE, Universidad Tecnológica de Nanyang). Los términos de uso limitan el dataset a fines académicos y prohíben redistribuir los datos; en esta entrega solo se incluyen resúmenes por persona y los resultados de la simulación, y no hay landmarks ni esqueletos (la custodia está en el README de la 1.3, sección 9.1).

- A. Shahroudy, J. Liu, T.-T. Ng, G. Wang, "NTU RGB+D: A Large Scale Dataset for 3D Human Activity Analysis", IEEE CVPR, 2016.
- J. Liu, A. Shahroudy, M. Perez, G. Wang, L.-Y. Duan, A. C. Kot, "NTU RGB+D 120: A Large-Scale Benchmark for 3D Human Activity Understanding", IEEE TPAMI, 2019.
- C. Lugaresi et al., "MediaPipe: A Framework for Building Perception Pipelines", arXiv:1906.08172, 2019.
- V. Bazarevsky et al., "BlazePose: On-device Real-time Body Pose Tracking", arXiv:2006.10204, 2020.

## 8. Bitácora

| Fecha | Actividad |
|---|---|
| 24-nov-2026 | Se define la simulación de sesiones a partir de los indicadores de la 1.3 (A022, C002, hombro y codo), se estima el ruido y el MDC con la validación manual, se ajustan el resumen por paciente y el modelo mixto, y se evalúa el método con Monte Carlo y sensibilidad. Se arma el notebook, el README y el informe. |

## Corridas adicionales (revisión del 30 de noviembre)

Carpeta `Avance_1.4_corridas_adicionales/`: `corridas_adicionales_1.4.py` (500 réplicas; usa `modelar_progresion.py` y sus CSV de entrada) y `figuras_corridas.py`. Resultados en `salida_corridas/`:

- Simetría simulada con el ruido medido en la 1.3 (A) y fallas de seguimiento en 8 % y 15 % de las sesiones (B, B2), con pendiente por mínimos cuadrados y Theil–Sen.
- Curva exponencial para la mejora con meseta (C): τ y porcentaje de mejora.
- Criterio doble: pendiente significativa = alerta temprana; cambio mayor que el MDC estimado = confirmación (D).
- σ y MDC estimado por articulación (E), con solo 6 pares por articulación.

Ejecución: `python corridas_adicionales_1.4.py --repeticiones 500 --salida salida_corridas` y luego `python figuras_corridas.py --salida salida_corridas`. Todo es simulación; el 18,7° es un MDC estimado, no el MDC medido del sistema.

## Cambios de esta versión (revisión del 30 de noviembre)

- `modelar_progresion.py`: el modelo mixto ahora estandariza la sesión y el indicador y prueba varios optimizadores, de modo que los 24 ajustes convergen (las pendientes promedio no cambian; la columna `mixto_limite` marca los ajustes con variación aleatoria de la pendiente cerca de cero). Nueva opción `--desde-base salida_progresion` para repetir el modelado sin los datos de NTU.
- `Progresion_1.4.ipynb` / `.html`: nueva sección 8 (corridas adicionales) y conclusiones actualizadas.
