# Monitorización de progresión en rehabilitación con visión computacional sin sensores

Código y resultados agregados del Proyecto 2, Línea 1 (Biorrobótica y Sistemas Inteligentes), Facultad de Ingeniería, Universidad Andrés Bello (UNAB). Autor: Héctor Alvarado Medina. Profesor guía: Ángel Custodio Ruiz.

El método estima ángulos articulares de hombro y codo con MediaPipe Pose a partir de video de una cámara común, calcula rango de movimiento (ROM), simetría izquierda–derecha y velocidad angular máxima (p95), y resume la progresión entre sesiones con pendiente, porcentaje de mejora, cambio mínimo detectable (MDC) y un modelo lineal mixto. La progresión es **simulada** (Monte Carlo) con el ruido medido en la validación; los resultados validan el método, no una mejoría clínica.

## Contenido
- `rehabilitacion-vision-progresion/etapa_1.3_indicadores/`: extracción de esqueletos, cálculo de indicadores y validación (Kinect y anotación manual).
- `rehabilitacion-vision-progresion/etapa_1.4_modelado/`: simulación de progresión, Monte Carlo y modelo poblacional (`modelar_progresion.py`, `corridas_adicionales_1.4.py`, `figuras_corridas.py`, notebook).
  - `resultados_agregados/`: resúmenes y figuras de la simulación principal.
  - `corridas_adicionales/`: simetría con ruido medido, fallas de seguimiento, Theil–Sen, plateau exponencial y σ por articulación.

## Datos de NTU RGB+D
Los videos, esqueletos y landmarks de NTU RGB+D **no se incluyen ni se redistribuyen** por los términos de licencia del ROSE Lab (Nanyang Technological University). Para reproducir la extracción hay que solicitar y descargar el dataset en su sitio oficial y ajustar las rutas de los scripts. Tampoco se incluyen las tablas por persona derivadas de esos datos.

Parte de la investigación usó el NTU RGB+D (120) Action Recognition Dataset del ROSE Lab, Nanyang Technological University, Singapur.

## Licencia
El código se publica con licencia MIT (archivo `LICENSE`). La licencia cubre solo el código y los resultados agregados de este repositorio; no se aplica al dataset NTU RGB+D, que se rige por los términos del ROSE Lab.

## Requisitos
Python 3.11, MediaPipe, OpenCV, NumPy, pandas, SciPy, statsmodels, matplotlib.
