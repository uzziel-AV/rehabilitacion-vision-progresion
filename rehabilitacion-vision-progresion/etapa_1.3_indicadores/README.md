# Etapa 1.3 – Extracción de indicadores

**Proyecto 2 · Monitorización automática de progresión en rehabilitación usando visión computacional sin sensores**
Universidad Andrés Bello · Ingeniería en Automatización y Robótica · Línea 1 · Investigador: Héctor Alvarado Medina

Esta carpeta contiene el **pipeline reproducible de extracción de indicadores** (rango de movimiento, simetría y velocidad angular) a partir de los landmarks de MediaPipe de la sub-etapa 1.2, y su **validación** contra los esqueletos Kinect de NTU RGB+D y contra mediciones manuales.

> **Estado (20-nov-2026):** pipeline implementado para hombro, codo, cadera y rodilla; ejecutado sobre el video de prueba y sobre 112 clips de NTU RGB+D (7 acciones, 8 personas). Validado con (1) concordancia con Kinect en 111 clips y 10 320–12 409 cuadros por articulación, y a nivel de indicadores (ROM, velocidad y simetría por clip); y (2) 35 cuadros medidos a mano dos veces, en dos tandas (15 al azar y 20 elegidos para arbitrar entre MediaPipe y Kinect). El informe de la sub-etapa se entrega aparte, en Word.

---

## 1. Contenido

| Archivo / carpeta | Descripción |
|---|---|
| `Indicadores_1.3.ipynb` | **Notebook reproducible** con el pipeline completo, las tablas, los gráficos y la validación. Entregado ya ejecutado. |
| `Indicadores_1.3.html` | El mismo notebook ejecutado, para leerlo sin Jupyter. |
| `indicadores.py` | Funciones del pipeline (ángulos, control de calidad, suavizado, ROM, velocidad angular, simetría, repeticiones). También se ejecuta por línea de comandos. |
| `validar_kinect.py` | Concordancia entre MediaPipe y el esqueleto Kinect de NTU RGB+D (hombro, codo, cadera, rodilla). |
| `validar_manual.py` | Medición manual con 3 clics sobre cuadros elegidos automáticamente, en dos rondas. |
| `comparar_hampel.py` | Efecto del filtro de Hampel (opcional) sobre cuadros descartados, ROM, error frente a Kinect y frente a la medición manual; escribe `salida_indicadores/hampel_resumen.csv` (sección 6.6). |
| `analizar_simetria_manual.py` | Analiza la medición manual de la simetría (`validar_manual.py --modo simetria`) y la variabilidad entre dos personas (sección 6.7). |
| `comparar_vistas.py` | Compara la concordancia con Kinect entre la vista frontal y las oblicuas (sección 6.5). |
| `efecto_filtro.py` | Compara el ángulo sin suavizar con el suavizado (ángulo mínimo, máximo y ROM) y prueba otras ventanas; lo usa el notebook (sección 2.3). |
| `extraer_esqueletos.py` | Copia desde el zip oficial de esqueletos de NTU solo los `.skeleton` de los setups elegidos. |
| `salida/` | Landmarks, resumen y resultados de la 1.2 del **video de prueba** (necesarios para la primera parte del notebook y para compararla con la 1.2). |
| `salida_indicadores/` | Tablas de indicadores (agregadas) generadas por el notebook; ver sección 4. Incluye `efecto_filtro_resumen_*.csv` (sección 6.4), `efecto_filtro_por_clip_propio.csv` y `hampel_resumen.csv` (sección 6.6). |
| `validacion_kinect_1_3/` | `resumen_validacion_kinect.csv` (global, por acción y por tramo de ángulo), `resumen_indicadores_vs_kinect.csv` (ROM, velocidad y simetría) y `validacion_kinect.png`. |
| `validacion_kinect_oblicuo/` | Resúmenes de la vista oblicua (C001 y C003): `resumen_validacion_kinect.csv`, `resumen_por_vista.csv`, `indicadores_por_vista.csv`, `rom_por_camara.csv`. |
| `validacion_manual/` | `validacion_manual.csv`: primera tanda, 15 cuadros al azar, el valor del pipeline y las dos mediciones manuales. |
| `validacion_manual_B/` | `validacion_manual.csv`: segunda tanda, 20 cuadros de sentarse y pararse (10 donde MediaPipe y Kinect discrepan, 10 donde coinciden), con el valor de ambos sistemas y las dos mediciones manuales. |

No se incluyen los landmarks por cuadro, los videos, los esqueletos ni los ángulos por cuadro de NTU RGB+D, por los términos de uso de ROSE (sección 9). Todo lo que se entrega de NTU son resúmenes agregados y gráficos.

---

## 2. Cómo reproducirlo

Entorno: Python 3.11, `numpy`, `pandas`, `scipy`, `matplotlib`, `opencv-python` (solo para la medición manual) y `jupyter`.

**Solo con la carpeta entregada (video de prueba).** Abrir `Indicadores_1.3.ipynb` junto a `indicadores.py` y a las carpetas `salida/`, `validacion_kinect_1_3/`, `validacion_kinect_oblicuo/`, `validacion_manual/` y `validacion_manual_B/`, y ejecutar todas las celdas. Las partes de NTU se omiten solas si no existe `salida_ntu/landmarks.csv`; las de validación leen los resultados incluidos.

**Con NTU RGB+D** (requiere la descarga oficial; ver `README` de la 1.2 para `extraer_ntu.py` y `extract_landmarks_v2.py`), desde la carpeta del proyecto:

```
python indicadores.py --landmarks salida_ntu/landmarks.csv --resumen salida_ntu/resumen_segmentos.csv --salida salida_ntu
python extraer_esqueletos.py --zip nturgbd_skeletons_s001_to_s017.zip --prefijos S001 --salida esqueletos_s001
python validar_kinect.py --por-frame salida_ntu/indicadores_por_frame.csv --esqueletos esqueletos_s001 --salida validacion_kinect_1_3
python validar_manual.py --ronda 1 --videos videos_ntu --por-frame salida_ntu/indicadores_por_frame.csv --landmarks salida_ntu/landmarks.csv
python validar_manual.py --ronda 2 --videos videos_ntu --por-frame salida_ntu/indicadores_por_frame.csv --landmarks salida_ntu/landmarks.csv
# vista oblicua: 48 clips de las cámaras C001 y C003 (sentarse, pararse, patada)
python extraer_ntu.py --carpeta "<carpeta de NTU>" --acciones 8 9 24 --camaras 1 3 --personas 1 2 3 4 5 6 7 8 --reps 1 --max-por-accion 16 --salida videos_ntu_oblicuo
python extract_landmarks_v2.py --input videos_ntu_oblicuo --output salida_ntu_oblicuo --dataset NTU_RGBD
python indicadores.py --landmarks salida_ntu_oblicuo/landmarks.csv --resumen salida_ntu_oblicuo/resumen_segmentos.csv --salida salida_ntu_oblicuo
python validar_kinect.py --por-frame salida_ntu_oblicuo/indicadores_por_frame.csv --esqueletos esqueletos_s001 --salida validacion_kinect_oblicuo
python comparar_vistas.py --frontal validacion_kinect_1_3/cuadros_comparados.csv --oblicuo validacion_kinect_oblicuo/cuadros_comparados.csv --salida validacion_kinect_oblicuo
# segunda tanda (arbitraje MediaPipe vs Kinect; usa cuadros_comparados.csv, que genera validar_kinect.py y no se entrega)
python validar_manual.py --modo discordantes --ronda 1 --salida validacion_manual_B --videos videos_ntu --landmarks salida_ntu/landmarks.csv --cuadros-comparados validacion_kinect_1_3/cuadros_comparados.csv
python validar_manual.py --modo discordantes --ronda 2 --salida validacion_manual_B --videos videos_ntu --landmarks salida_ntu/landmarks.csv --cuadros-comparados validacion_kinect_1_3/cuadros_comparados.csv
```

`indicadores.py` termina en segundos; `validar_kinect.py`, en uno o dos minutos. `validar_manual.py` abre cada cuadro en una ventana: se hace clic en los tres puntos que indica el título (el segundo es el vértice del ángulo), sin ver el valor del pipeline. La selección de cuadros es reproducible (semilla fija) y se guarda en `validacion_manual/seleccion.csv`.

---

## 3. Definición de los indicadores

Cada ángulo se calcula **en 2D sobre las coordenadas en píxeles**, con tres puntos; el ángulo se mide en el vértice central.

| Articulación | Puntos (MediaPipe, izquierda / derecha) | Interpretación |
|---|---|---|
| Hombro | cadera – hombro – muñeca (23-11-15 / 24-12-16) | elevación del brazo (≈0° pegado al torso, ≈180° arriba) |
| Codo | hombro – codo – muñeca (11-13-15 / 12-14-16) | ≈180° con el brazo extendido |
| Cadera | hombro – cadera – rodilla (11-23-25 / 12-24-26) | ≈180° con tronco y muslo alineados |
| Rodilla | cadera – rodilla – tobillo (23-25-27 / 24-26-28) | ≈180° con la pierna extendida |

- **Control de calidad.** Solo se usan cuadros en que los tres puntos tienen `visibility` ≥ 0,5. Los huecos de hasta 15 cuadros (0,5 s a 30 FPS) se interpolan. Un lado de una articulación es **confiable** si al menos el 70 % de los cuadros del tramo son válidos.
- **Suavizado.** Savitzky–Golay (ventana ≈ 0,3 s, polinomio de grado 3) sobre cada tramo continuo, con el ángulo limitado a 0°–180°.
- **ROM** = ángulo máximo − ángulo mínimo del tramo (serie suavizada).
- **Velocidad angular** = derivada del ángulo suavizado respecto del tiempo (°/s). Se guardan el máximo absoluto (`vel_max_abs`) y el percentil 95 (`vel_p95_abs`), más robusto a un cuadro ruidoso.
- **Simetría del ROM (%)** = 100 · ROM menor / ROM mayor entre izquierda y derecha, y diferencia media absoluta entre ambos ángulos. **Solo se calcula si ambos lados son confiables** (con la persona de perfil, un lado queda tapado y daría una asimetría falsa) **y si el mayor de los dos ROM es de al menos 10°** (`ROM_MIN_SIMETRIA` en `indicadores.py`; umbral técnico de estabilidad del cociente, del orden del límite superior de la repetibilidad test-retest de BlazePose de 4,6° a 10,4°, Wang et al., 2023; no es el MDC estimado del sistema, 18,7°, de la 1.4). Si la articulación casi no se mueve, el cociente de dos ROM pequeños no tiene sentido y la simetría se reporta como «no aplica» (columna `nota`). No aplica en acciones de un solo lado (saludar, patada).
- **Repeticiones** (`reps`): picos del ángulo con prominencia ≥ 40° y separación ≥ 0,8 s; tiene sentido en movimientos que se repiten (video de prueba), no en los clips de NTU de una sola acción.

---

## 4. Tablas de `salida_indicadores/`

| Archivo | Una fila por… | Columnas principales |
|---|---|---|
| `indicadores_por_articulacion_{propio,ntu}.csv` | tramo × articulación × lado | `video_id`, `segmento`, `articulacion`, `lado`, `fps`, `frames`, `pct_valido`, `angulo_min`, `angulo_max`, `rom`, `vel_max_abs`, `vel_p95_abs`, `reps`, `confiable` |
| `indicadores_por_segmento_{propio,ntu}.csv` | tramo × articulación | `rom_izq`, `rom_der`, `ambos_confiables`, `simetria_aplica`, `simetria_rom_pct`, `dif_media_abs_grados`, `nota` |
| `indicadores_por_accion_ntu.csv` | acción × articulación relevante | `clips_validos`, `rom_mediana`, `rom_p25`, `rom_p75`, `vel_p95_mediana`, `simetria_mediana`, `clips_simetria` |
| `indicadores_por_frame_propio.csv` | cuadro × articulación × lado (solo video de prueba) | `t_s`, `angulo`, `vel_grados_s`, `valido` |

---

## 5. Resultados

### 5.1 Video de prueba
El ROM del hombro es 177,6° (izquierdo) y 178,3° (derecho) en el tramo 1, y 175,3° y 176,4° en el tramo 2, **idéntico al calculado en la 1.2** (diferencia 0,0°), con simetría de 99,6 % y 99,4 %. El pipeline nuevo agrega codo (ROM 65°–97°), cadera y rodilla (≈5°–10°, sin movimiento relevante en ese ejercicio, por lo que su simetría se reporta como «no aplica»).

### 5.2 NTU RGB+D (112 clips; mediana entre clips)

| Acción | Articulación | Clips válidos | ROM mediana (°) [p25–p75] | Vel. angular p95 (°/s) | Simetría (%) |
|---|---|---|---|---|---|
| A008 sentarse | rodilla | 16/16 | 76,4 [36,1–95,5] | 108,6 | 71,0 |
| A008 sentarse | cadera | 16/16 | 87,2 [38,7–100,9] | 159,4 | 84,0 |
| A009 pararse | rodilla | 16/16 | 70,2 [42,3–90,2] | 133,0 | 77,3 |
| A009 pararse | cadera | 16/16 | 70,0 [39,6–105,9] | 158,5 | 79,2 |
| A022 brazos arriba | hombro | 16/16 | 153,5 [149,0–164,0] | 553,8 | 95,5 |
| A022 brazos arriba | codo | 16/16 | 132,6 [113,2–147,5] | 617,8 | 91,5 |
| A023 saludar | hombro | 16/16 | 138,7 [118,6–158,5] | 415,1 | no aplica |
| A023 saludar | codo | 16/16 | 116,5 [83,3–134,1] | 457,5 | no aplica |
| A024 patada | rodilla | 16/16 | 90,1 [53,0–108,0] | 377,1 | no aplica |
| A024 patada | cadera | 16/16 | 44,3 [35,5–61,6] | 155,8 | no aplica |
| A027 salto | rodilla | 16/16 | 55,9 [24,3–79,4] | 273,6 | 72,4 |
| A027 salto | cadera | 16/16 | 21,1 [15,8–58,0] | 95,3 | 74,6 |
| A043 caída | cadera | 15/16 | 119,8 [101,5–136,1] | 247,7 | 75,4 |
| A043 caída | rodilla | 12/16 | 128,5 [108,7–141,5] | 277,4 | 77,7 |

Por clip se toma el promedio de los lados confiables (acciones bilaterales) o el lado de mayor ROM (acciones de un solo lado).

**Calidad de los datos (% de clips con el lado confiable):** izquierdo 96–100 % en las cuatro articulaciones; derecho: cadera 89 %, rodilla 83 %, hombro 62 %, codo 53 %. El lado derecho es el que queda tapado cuando la persona está de perfil (hallazgo de la 1.2).

---

## 6. Validación

### 6.1 Concordancia con los esqueletos Kinect de NTU RGB+D
El mismo ángulo se calcula en 2D con las coordenadas en píxeles del esqueleto Kinect (`colorX`, `colorY`) y se compara cuadro a cuadro. Solo se usan cuadros con los tres puntos de MediaPipe visibles (≥ 0,5) y los tres de Kinect «medidos» (no inferidos). **Kinect etiqueta izquierda/derecha al revés que MediaPipe**: con los lados cruzados el error es menor en 20 de 20 clips con ambos lados distinguibles en hombro, 25 de 26 en codo, 21 de 23 en cadera y 16 de 21 en rodilla (el script ya los cruza).

| Articulación | Clips | Cuadros | Sesgo MP−Kinect (°) | Error medio (°) | RMSE (°) | r |
|---|---|---|---|---|---|---|
| Hombro | 111 | 10 744 | −3,0 | 7,4 | 12,4 | 0,97 |
| Codo | 111 | 10 320 | −2,8 | 9,6 | 14,6 | 0,92 |
| Rodilla | 111 | 12 409 | +5,3 | 10,5 | 17,7 | 0,84 |
| Cadera | 111 | 11 904 | +10,7 | 14,1 | 20,4 | 0,82 |

Por tramo de ángulo (según Kinect), error medio (n): **hombro** 6,9° (8 534) en 0–60°, 15,4° (446) en 60–120°, 8,1° (1 764) en 120–180°; **codo** 17,5° (260), 16,8° (1 409), 8,2° (8 651); **rodilla** 69,2° (152), 22,5° (2 048), 7,2° (10 209); **cadera** 55,2° (134), 27,5° (2 486), 10,0° (9 284).

- **Hombro y codo concuerdan bien. Rodilla y cadera concuerdan con la pierna extendida** (120°–180°), pero **no con la pierna flexionada** (< 120°).
- En **sentarse y pararse**, el error medio de la rodilla es 16,6° y 16,9° y el de la cadera 19,3° en ambas, con MediaPipe marcando menos flexión que Kinect (sesgo de +13° a +16°). El error se concentra en algunas personas (rodilla, P001–P004: 19°–26°; P005–P008: 7°–12°) y en la repetición R002 (sesgo +16° frente a +8° en R001).
- **Tramo 0°–60° (según Kinect):** el error medio llega a 69° en rodilla y 55° en cadera, pero son solo 152 y 134 cuadros (1,2 % y 1,1 % de los comparados), de 15 y 14 clips, sobre todo de sentarse, pararse y caída. En esos cuadros Kinect marca en promedio 38° y MediaPipe 106° (rodilla) y 91° (cadera). Como el tramo se define con el ángulo de Kinect, el resultado se inclina hacia los cuadros en que Kinect marca una flexión extrema, que con la persona sentada en una silla es poco probable que sea real; estos cuadros no se midieron a mano. **Este tramo no se interpreta, y las conclusiones sobre rodilla y cadera se limitan a 60°–180°.** Para la 1.4 se prioriza hombro y codo.
- **Cuál de los dos sistemas acierta en sentarse y pararse** no se puede saber solo con esta comparación (con la cámara de frente y la persona sentada, el muslo apunta hacia la cámara y la silla puede tapar la rodilla). Un filtro de mediana previo al suavizado no cambia el error (16,7° con y sin filtro). La segunda tanda de medición manual (sección 6.3) permite arbitrar.
- Es una **concordancia entre dos sistemas, no una medida de exactitud**: Kinect no es un patrón de oro.
- Los números del hombro difieren levemente de los de la 1.2 (error medio 7,4° frente a 7,6°; 111 clips frente a 96) porque el suavizado ahora se aplica solo sobre tramos continuos y porque el pipeline anterior omitía los clips con el hombro derecho no visible, que el nuevo conserva usando solo el lado confiable.

**Concordancia a nivel de indicadores** (un valor por clip y lado, sobre los cuadros comunes; simetría solo en clips con ambos lados confiables, sin acciones unilaterales y con ROM mayor de al menos 10° en ambos sistemas):

| Articulación | ROM: n / error medio (°) / r | Velocidad p95: error medio (°/s) / r | Simetría: n / error medio (puntos %) / r |
|---|---|---|---|
| Hombro | 177 / 11,8 / 0,94 | 53,0 / 0,88 | 47 / 15,3 / 0,59 |
| Codo | 169 / 13,2 / 0,92 | 65,7 / 0,90 | 43 / 12,1 / 0,82 |
| Rodilla | 197 / 16,6 / 0,72 | 65,6 / 0,67 | 56 / 20,8 / 0,49 |
| Cadera | 183 / 14,0 / 0,83 | 50,2 / 0,79 | 50 / 21,7 / 0,50 |

El ROM y la velocidad concuerdan razonablemente con Kinect (r 0,67–0,94); la **simetría es el indicador con menor concordancia** (r 0,49–0,82), porque es un cociente de dos ROM y acumula el error de ambos lados. No se validó la simetría contra mediciones manuales.

### 6.2 Medición manual, primera tanda (15 cuadros)
Se midieron a mano, con 3 clics sobre la imagen recortada, 15 cuadros de 15 clips distintos: 5 de hombro, 5 de cadera y 5 de rodilla, 9 de ellos entre 60° y 120°. Los cuadros los elige el script (semilla fija, un cuadro por clip, lado confiable, acciones donde la articulación se mueve) y no muestra el valor del pipeline. Cada cuadro se midió dos veces. La segunda ronda se hizo pocos minutos después de la primera, por lo que no es completamente independiente.

- Diferencia media entre el pipeline y el promedio de las dos mediciones: **13,5°** (mediana 9,6°; sesgo −4,8°; r = 0,83). Sin los dos cuadros con diferencia mayor a 25°, **7,8°** (n = 13). Entre 60° y 120° (9 cuadros): 15,6°.
- Por articulación: hombro 10,4° (n = 5), cadera 11,2° (5), rodilla 18,8° (5; mediana 6,0°).
- Los dos cuadros que más se alejan: (a) rodilla derecha de P001 al sentarse (A008, cuadro 57), pipeline 40° y medición manual ≈ 112°: MediaPipe tiene en ese clip una caída puntual del ángulo (≈150° → 53° → 120° en pocos cuadros) que el suavizado no elimina; (b) cadera derecha de P002 en la caída (A043, cuadro 69), pipeline 40° y medición manual ≈ 11°; no se revisó a ojo la causa.
- **Repetibilidad de la medición manual:** diferencia media entre las dos rondas de 7,5° (mediana 2,9°); la mayor (51°) es la cadera en la caída (P008, A043, cuadro 37).

### 6.3 Medición manual, segunda tanda: arbitraje entre MediaPipe y Kinect (20 cuadros)
Para saber quién se acerca más a la realidad en sentarse y pararse (A008/A009), se midieron a mano 20 cuadros de 20 clips distintos (10 de rodilla y 10 de cadera): **10 donde MediaPipe y Kinect discrepan en más de 25°** y **10 donde coinciden (< 8°) con la articulación flexionada (< 150°)**. Selección reproducible (semilla fija); se mide sin ver ningún valor. Cada cuadro se midió dos veces, la segunda ronda unas 22 horas después de la primera.

| Cuadros | n | Error medio MediaPipe (°) | Error medio Kinect (°) | MediaPipe más cerca |
|---|---|---|---|---|
| Discordantes | 10 | 9,3 | 40,7 | 10 de 10 |
| Concordantes | 10 | 14,9 | 14,9 | – |
| Todos | 20 | 12,1 (r 0,92) | 27,8 (r 0,72) | 15 de 20 |

(Error = diferencia con el promedio de las dos mediciones manuales.) Por articulación, MediaPipe/Kinect: cadera 13,4°/29,9°; rodilla 10,9°/25,8°. Repetibilidad de la medición manual: 5,2° (mediana 4,6°).

- **En los cuadros donde los sistemas discrepan, MediaPipe estuvo más cerca de la medición manual en los 10.** Kinect marca allí mucha más flexión que la medición manual. Por lo tanto el sesgo de +13° a +16° de MediaPipe frente a Kinect en sentarse y pararse se explica sobre todo por Kinect.
- En los cuadros donde coinciden, ambos sistemas marcan unos 12° más flexión que la medición manual; no se investigó la causa (puede deberse al punto que se marca a mano).
- **Salvedad:** los cuadros discordantes se eligieron a propósito, por lo que no son una muestra aleatoria y no sirven para estimar el error medio general; sirven para decidir quién tiene razón cuando discrepan.
- **Entre las dos tandas** (35 cuadros de 32 clips; 15 entre 60° y 120°): diferencia media entre el pipeline y la medición manual de 12,7° (mediana 10,9°; sesgo −7,2°; r = 0,90); sin los 4 cuadros con diferencia mayor a 25°, 9,0° (n = 31). En 60°–120°: 15,1°. Diferencia media entre rondas: 6,2° (mediana 4,2°).

### 6.4 Efecto del suavizado sobre el ángulo mínimo y el ROM
Se comparó, por clip y lado confiable, el ángulo **sin suavizar** (cuadros con los tres puntos visibles) con el **suavizado** de 0,3 s, y se probaron ventanas de 0,15 s y 0,5 s (`efecto_filtro.py`, sección 2.3 del notebook).

| Articulación (NTU) | n | ROM sin suavizar (mediana) | ROM suavizado (mediana) | Diferencia mediana / media | Casos con diferencia > 10° | ROM con ventana 0,15 s / 0,5 s |
|---|---|---|---|---|---|---|
| Hombro | 182 | 50,4° | 49,2° | −0,4° / −1,3° | 3 | 49,8° / 46,5° |
| Codo | 170 | 73,0° | 69,1° | −1,0° / −3,2° | 16 | 72,3° / 65,9° |
| Cadera | 211 | 30,2° | 29,9° | −0,5° / −1,4° | 5 | 29,7° / 29,0° |
| Rodilla | 200 | 30,6° | 28,1° | −0,5° / −2,1° | 7 | 30,3° / 25,7° |

- **Ángulo mínimo del video de prueba (0,5° frente a ≈11°):** el mínimo del hombro sin suavizar es 0,2°–0,7° y el suavizado 0,4°–2,9°; el filtro cambia el mínimo en 0,3° a 2,6°, por lo que no explica el salto de 0,5° a 11°. Son momentos distintos del reposo: el ≈11° fue un cuadro puntual de la comprobación visual (con los brazos colgando el ángulo queda cerca de 0° y varía; el percentil 5 sin suavizar es de 2° a 11°) y el 0,5° es el mínimo de toda la serie. No se identificó exactamente cuál fue el cuadro de la comprobación.
- **Efecto sobre el ROM:** el suavizado lo reduce porque recorta los extremos: 0,0° a 2,5° en el video de prueba; en NTU la mediana es 0,4°–1,0° y en el 73 % de los casos la diferencia es de 2° o menos. Las 31 diferencias mayores a 10° (de 763) son sobre todo picos de uno o pocos cuadros en el ángulo sin suavizar (p. ej. rodilla de P001 R002 en patada: 169° sin suavizar y 110° suavizado); no se revisó a ojo cada uno.
- **Sensibilidad a la ventana:** cambiarla a 0,15 s o 0,5 s mueve el ROM mediano hasta ≈3° en codo y ≈2,5° en rodilla. Las comparaciones entre sesiones deben usar siempre la misma configuración.
- **Decisión:** se mantiene máximo − mínimo de la serie suavizada de 0,3 s. El ROM entre percentiles 5–95 es entre 5° y 11° menor y sería una alternativa más robusta, pero no es la definición de la literatura revisada.

### 6.5 Vista oblicua (exploratorio)
NTU RGB+D (setup S001) tiene dos cámaras de costado a unos ±45° (C001 y C003), además de la frontal (C002); **no hay vista lateral pura (90°)**. Se procesaron los mismos 8 sujetos, repetición R001, en sentarse (A008), pararse (A009) y patada (A024) con C001 y C003 (48 clips) y se compararon con la vista frontal (mismos sujetos y repetición) frente a Kinect. Los lados quedaron bien cruzados también en estas cámaras (error del hombro 6,0°; rodilla en patada 5,2°).

| Rodilla y cadera frente a Kinect | Frontal (C002) | Oblicua (C001 y C003) |
|---|---|---|
| Sentarse y pararse: error medio / sesgo MP−Kinect | 13°–16° / +5° a +11° | 14°–21° / +11° a +19° |
| Patada: error medio / r | 9,7°–17,1° / 0,39–0,58 | 4,7°–8,7° / 0,72–0,88 |
| ROM por clip: error medio (cadera / rodilla) | 13,5° / 16,2° | 19,5° / 27,8° |
| Simetría del ROM por clip: r (cadera / rodilla) | 0,93 / 0,84 (7 clips) | 0,31 / 0,49 (32 clips) |

- **Sentarse y pararse no mejoran con la vista oblicua:** MediaPipe sigue marcando menos flexión que Kinect. Cambiar el ángulo de la cámara no hace desaparecer la diferencia.
- **La patada concuerda mejor** en las vistas oblicuas, coherente con que el movimiento de la pierna se ve de costado.
- **Las dos cámaras oblicuas no son equivalentes:** en sentarse y pararse el ROM de rodilla y cadera de C003 es mucho menor que el de C001 con ambos sistemas (MediaPipe 25°–37° frente a 72°–77°; Kinect 62°–67° frente a 96°). El ángulo en 2D no es comparable entre vistas.
- **Sobre el video propio:** el análisis de rodilla y cadera ya no depende de un video de YouTube; usa clips de un dataset público con vistas frontal y oblicua.
- **Salvedades:** análisis exploratorio (8 sujetos, una repetición, un setup); la comparación frontal tiene menos clips (7 clips en la simetría); **no hay medición manual en la vista oblicua**, por lo que no se sabe cuál de los dos sistemas acierta ahí (en la frontal la medición manual favoreció a MediaPipe, sección 6.3).

### 6.6 Filtro de Hampel (opcional)
El filtro de Hampel descarta los cuadros que se alejan de la mediana móvil (ventana de 0,5 s) más de 3 desviaciones robustas (1,4826 · MAD), antes de interpolar y suavizar. Se activa con `python indicadores.py --hampel` y se evaluó con `comparar_hampel.py` sobre los datos de NTU (resultado agregado en `salida_indicadores/hampel_resumen.csv`).

| Medida | Sin Hampel | Con Hampel |
|---|---|---|
| Cuadros descartados (% de los válidos; hombro, codo, cadera, rodilla) | 0 | 7,6 %, 7,8 %, 8,7 %, 7,9 % |
| ROM mediano de todas las articulaciones (°) | 43,9 | 40,4 |
| Casos con cambio de ROM mayor a 5° (de 763) | 0 | 66 |
| Error medio frente a Kinect, rodilla / cadera en sentarse y pararse (°) | 16,8 / 19,3 | 16,7 / 19,2 |
| Error medio frente a la medición manual, 35 cuadros (°) | 12,7 | 12,0 |

Frente a la medición manual mejora levemente (primera tanda 13,5° → 13,5°; segunda tanda 12,1° → 10,8°), pero no corrige el caso extremo de la rodilla de P001 en A008 (40,5° con y sin filtro), porque la caída dura varios cuadros. **Decisión:** se deja desactivado por defecto; la mejora es pequeña, a costa de descartar cerca del 8 % de los cuadros y de reducir el ROM. Se reporta como opción.

### 6.7 Validación manual de la simetría
La simetría se validó contra Kinect (sección 6.1) y, además, directamente a mano. `validar_manual.py --modo simetria` eligió 12 combinaciones clip-articulación bilaterales (rodilla 4, cadera 2, hombro 3, codo 3, repartidas entre simetrías bajas y altas) y se midieron, en los cuadros de mayor y menor ángulo, los ángulos de **ambos lados** (48 mediciones por ronda). La persona 1 midió dos rondas; la persona 2 midió una ronda sobre la misma selección, sin ver los valores de la primera. `analizar_simetria_manual.py` calcula el ROM manual de cada lado, la simetría manual y la compara con la del pipeline. Resultados en `validacion_manual_simetria/` y `validacion_manual_simetria_E2/`.

| Comparación | n | Sesgo | Error medio | Mediana | r |
|---|---|---|---|---|---|
| Simetría manual vs pipeline (mismos cuadros) | 12 | −2,3 | 12,9 | 5,5 | 0,83 |
| Simetría manual vs pipeline (clip completo) | 12 | −13,2 | 16,3 | 10,0 | 0,84 |
| Ángulo, pipeline − manual (°) | 48 | 1,1 | 8,6 | 5,4 | 0,98 |
| Simetría, ronda 1 vs ronda 2 (persona 1) | 12 | −2,4 | 6,3 | 3,7 | 0,97 |
| Simetría, persona 1 vs persona 2 | 12 | −5,8 | 14,3 | 8,1 | 0,85 |
| Ángulo, persona 1 − persona 2 (°) | 48 | 3,3 | 6,6 | 2,5 | 0,95 |

- Con la regla de ROM mínimo de 10°, 11 de los 12 clips aplican (el clip de rodilla de P001 tiene ROM manual de 1,7° y 9,7°); en esos 11 el error medio de la simetría frente al pipeline es 11,6 puntos porcentuales y r = 0,94. La clasificación asimétrico/simétrico (umbral 50 %) coincide en 10 de esos 11.
- El pipeline da simetrías más altas que las manuales cuando un lado tiene un error de tracking en un solo cuadro (por ejemplo, hombro derecho de P008: 139° el pipeline, 171° a mano).
- Entre personas, 47 de las 48 mediciones de ángulo difieren en promedio 3,7° (mediana 2,2°, r = 0,997). La otra, hombro izquierdo de P005 en el cuadro 73 (170° la persona 1, 29° la persona 2, 172° el pipeline), corresponde a un lado distinto del brazo y se excluye de ese cálculo; por ella la simetría de ese clip y el resumen de la tabla difieren entre personas.
- Son 12 clips y dos personas: es evidencia exploratoria.

## 7. Limitaciones

- **Ángulos en 2D:** el ángulo medido es la proyección sobre el plano de la imagen; en vista frontal u oblicua la flexión real de rodilla y cadera se subestima, y con el muslo apuntando a la cámara el ángulo es inestable.
- **Lado oculto:** con la persona de perfil, un lado queda tapado; el pipeline no calcula simetría con ese clip.
- **Acciones de NTU:** no son ejercicios terapéuticos; sirven para probar el pipeline y para movimientos de rodilla y cadera.
- **Validación acotada:** Kinect no es un patrón de oro; la medición manual es de 35 cuadros y de una sola persona que mide (en la primera tanda las dos rondas fueron seguidas; en la segunda, con unas 22 horas de diferencia); los cuadros de la segunda tanda se eligieron a propósito. La simetría es el indicador con menor concordancia con Kinect y no se validó a mano. Dan el orden de magnitud del error, no una exactitud clínica. La validación de rodilla y cadera con la pierna flexionada es la más débil.
- **Cuadros atípicos:** una caída puntual del ángulo en un solo tramo puede sobrevivir al suavizado; ni el filtro de mediana ni el de Hampel la corrigen (sección 6.6).
- **Vistas de cámara:** el ángulo en 2D no es comparable entre cámaras (C001 y C003 dan ROM muy distintos en la misma acción). Las sesiones simuladas de la 1.4 deben provenir de una sola cámara (C002) y con la misma configuración de filtro (ventana de 0,3 s); en un uso clínico hay que fijar el protocolo de cámara.
- **Rodilla y cadera flexionadas:** en vista frontal son el punto débil (sección 6.1, tramo 0°–60° no interpretable); la 1.4 prioriza hombro y codo.
- **Custodia de los datos de NTU:** ver sección 9.1.
- **Solo el setup S001** (cámara frontal C002 en el análisis principal; las vistas oblicuas C001 y C003 solo en el análisis exploratorio de la sección 6.5, sin medición manual).

---

## 8. Próximos pasos (sub-etapa 1.4: modelado de la progresión)

1. Simular una secuencia de sesiones a partir de los clips y modelar la evolución del ROM, la simetría y la velocidad con series de tiempo.
2. Cuadros atípicos: ni la mediana ni Hampel corrigen la caída de la rodilla de P001; revisar una detección alternativa de picos de varios cuadros.
3. Medir a mano la simetría (sección 6.7) y más cuadros en 60°–120°, con una segunda persona que mida parte de los cuadros.
4. Medir a mano cuadros de la vista oblicua para saber qué sistema acierta, y probar una vista lateral pura con clips de NTU RGB+D 120 (setup S018: sentadilla A080, patada lateral A102).
5. Confirmar con el profesor o con ROSE si los landmarks de NTU pueden conservarse y compartirse (decisión pendiente de la 1.2).
6. Para el seguimiento longitudinal se usa el MDC estimado del sistema (18,7°, avance 1.4), presentado como estimación preliminar; el valor de Wang et al. (2023, 4,6°–10,4°; ≈ 8° en miembro superior) es una repetibilidad test-retest de laboratorio y solo se cita como referencia. El umbral de 10° de la simetría es un criterio técnico de estabilidad del cociente.

---

## 9. Créditos y citas

Este trabajo utiliza datos de **NTU RGB+D**, del laboratorio ROSE (Rapid-Rich Object Search Lab), Universidad Tecnológica de Nanyang, Singapur. Citas exigidas:

- A. Shahroudy, J. Liu, T.-T. Ng, G. Wang, "NTU RGB+D: A Large Scale Dataset for 3D Human Activity Analysis", IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016.
- J. Liu, A. Shahroudy, M. Perez, G. Wang, L.-Y. Duan, A. C. Kot, "NTU RGB+D 120: A Large-Scale Benchmark for 3D Human Activity Understanding", IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 2019.

**Agradecimiento exigido por ROSE** (debe incluirse en toda publicación o informe que use estos datos):

> "(Portions of) the research in this paper used the NTU RGB+D Action Recognition Dataset made available by the ROSE Lab at the Nanyang Technological University, Singapore."

(Traducción: «Parte de la investigación de este trabajo utilizó el conjunto de datos de reconocimiento de acciones NTU RGB+D, puesto a disposición por el laboratorio ROSE de la Universidad Tecnológica de Nanyang, Singapur».)

**Términos de uso de ROSE:** solo investigación académica sin fines comerciales; sin permiso expreso de ROSE es ilegal redistribuir, derivar o generar un nuevo conjunto de datos a partir de NTU RGB+D; las imágenes de las personas solo pueden mostrarse en publicaciones y presentaciones académicas. Por eso esta entrega contiene solo resúmenes agregados y gráficos de NTU; los landmarks, los ángulos por cuadro y los esqueletos se mantienen de **uso interno** a la espera de confirmar con el profesor si pueden conservarse.

Pose: C. Lugaresi et al., "MediaPipe: A Framework for Building Perception Pipelines", arXiv:1906.08172, 2019; V. Bazarevsky et al., "BlazePose: On-device Real-time Body Pose Tracking", arXiv:2006.10204, 2020.


### 9.1 Custodia de los datos de NTU RGB+D
Los archivos derivados de NTU que no se entregan están en una copia interna, en el computador personal del investigador (Héctor Alvarado Medina), dentro de la carpeta del proyecto:

| Contenido de uso interno | Carpeta (en la carpeta del proyecto) |
|---|---|
| Landmarks por cuadro, resumen de segmentos y ángulos por cuadro, vista frontal (112 clips) | `salida_ntu/` |
| Landmarks y ángulos por cuadro, vistas oblicuas (48 clips) | `salida_ntu_oblicuo/` |
| Esqueletos Kinect del setup S001 | `esqueletos_s001/` |
| Cuadro a cuadro MediaPipe–Kinect (`cuadros_comparados.csv`) | `validacion_kinect_1_3/` y `validacion_kinect_oblicuo/` |
| Videos RGB seleccionados | `videos_ntu/` y `videos_ntu_oblicuo/` |

Los datos originales descargados de ROSE están en la carpeta de archivos del proyecto de la misma máquina. El profesor puede solicitar una revisión de esas carpetas, y todo se puede regenerar desde los datos originales con los comandos de la sección 2. La decisión sobre si los landmarks pueden conservarse está pendiente de la consulta al profesor o a ROSE.

---

## 10. Bitácora

| Fecha | Qué se hizo / decisiones |
|---|---|
| 07-nov-2026 | Concordancia MediaPipe–Kinect del hombro (96 clips, r = 0,97) y cierre del informe y la carpeta de la 1.2, subidos al Drive el 08-nov. |
| 09-nov-2026 | Se implementa `indicadores.py` (hombro, codo, cadera, rodilla; control de calidad; simetría solo con ambos lados confiables). Se generaliza `validar_kinect.py` a las cuatro articulaciones y se crea `validar_manual.py`. Se ejecuta el pipeline sobre 112 clips de NTU, se compara con Kinect (111 clips) y se miden a mano 15 cuadros en dos rondas. Se arma el notebook `Indicadores_1.3.ipynb`, el README y el informe. |
| 10-nov-2026 | Validación a nivel de indicadores contra Kinect (ROM, velocidad, simetría). Segunda tanda de medición manual (20 cuadros discordantes/concordantes): MediaPipe más cerca que Kinect en 10 de 10 cuadros discordantes. Se actualizan notebook, README e informe. Se agrega el análisis del efecto del suavizado sobre el ángulo mínimo y el ROM y el análisis exploratorio de la vista oblicua (48 clips de C001 y C003). |
| 20-nov-2026 | Se atienden las observaciones de la revisión de la 1.3: ROM mínimo de 10° para la simetría («no aplica» bajo ese valor), explicación del tramo 0°–60° (no interpretable), evaluación del filtro de Hampel (opcional, desactivado), nota de custodia de los datos de NTU y validación manual de la simetría con dos personas (`validar_manual.py --modo simetria`, `analizar_simetria_manual.py`, sección 6.7). |
