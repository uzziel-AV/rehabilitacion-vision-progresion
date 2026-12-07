"""
Indicadores de rehabilitación a partir de landmarks de MediaPipe (sub-etapa 1.3).

Entrada : tabla en formato largo generada por extract_landmarks_v2.py
          (una fila por landmark y por cuadro) y su resumen_segmentos.csv.
Salida  : tres tablas
          - por_frame        : ángulo suavizado y velocidad angular, por cuadro
          - por_articulacion : ROM, velocidad y calidad de datos, por segmento, articulación y lado
          - por_segmento     : simetría izquierda/derecha por segmento y articulación

Definiciones (ángulo en el vértice, calculado en píxeles, en 2D):
  hombro  : cadera - hombro - muñeca     (elevación del brazo; 0° = brazo pegado al torso)
  codo    : hombro - codo - muñeca       (180° = brazo extendido)
  cadera  : hombro - cadera - rodilla    (180° = tronco y muslo alineados)
  rodilla : cadera - rodilla - tobillo   (180° = pierna extendida)

  ROM                  = ángulo máximo - ángulo mínimo del segmento (serie suavizada)
  velocidad angular    = derivada del ángulo suavizado respecto del tiempo (grados/s)
  simetría del ROM (%) = 100 * ROM menor / ROM mayor (izquierda vs. derecha)
  una articulación/lado es "confiable" si >= MIN_VALIDO de sus cuadros tienen los 3 puntos
  con visibilidad >= VIS_MIN; la simetría solo se calcula si ambos lados son confiables y si el
  mayor de los dos ROM es >= ROM_MIN_SIMETRIA (si la articulación casi no se mueve, el cociente
  entre dos ROM pequeños no tiene sentido y la simetría se reporta como "no aplica").
  Opcional (--hampel): filtro de Hampel sobre la serie sin suavizar para descartar picos de uno
  o pocos cuadros; por defecto está desactivado y se informa cuántos cuadros descarta.
"""
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter

VIS_MIN = 0.5          # visibilidad mínima de cada punto
MIN_VALIDO = 0.70      # fracción mínima de cuadros válidos para dar un lado por confiable
MAX_HUECO = 15         # huecos de hasta 15 cuadros (0,5 s a 30 FPS) se interpolan
ROM_MIN_SIMETRIA = 10.0  # grados; bajo este ROM (el mayor de los dos lados) la simetría es "no aplica".
                         # Valor redondeado del límite superior del cambio mínimo detectable (MDC) del hombro
                         # y codo, 4,6°-10,4° (Wang et al., PLOS ONE 2023).
HAMPEL_VENTANA_S = 0.5   # ventana del filtro de Hampel (s)
HAMPEL_SIGMAS = 3.0      # umbral en desviaciones robustas (MAD)

# (punto 1, vértice, punto 3) con índices de MediaPipe Pose
ARTICULACIONES = {
    "hombro":  {"izq": (23, 11, 15), "der": (24, 12, 16)},
    "codo":    {"izq": (11, 13, 15), "der": (12, 14, 16)},
    "cadera":  {"izq": (11, 23, 25), "der": (12, 24, 26)},
    "rodilla": {"izq": (23, 25, 27), "der": (24, 26, 28)},
}
LADOS = ("izq", "der")
IDS = sorted({i for a in ARTICULACIONES.values() for t in a.values() for i in t})


def angulo(a, b, c):
    """Ángulo en grados en el vértice b entre los puntos a-b-c (arrays Nx2)."""
    ba, bc = a - b, c - b
    cos = (ba * bc).sum(axis=1) / (np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def tabla_ancha(g):
    """Formato largo (un segmento) -> columnas (x_px|y_px|visibility, landmark_id) por cuadro."""
    g = g[g["landmark_id"].isin(IDS)]
    return g.pivot_table(index="frame", columns="landmark_id",
                         values=["x_px", "y_px", "visibility"]).sort_index()


def serie_angulo(w, puntos):
    """Ángulo por cuadro y máscara de cuadros válidos (los 3 puntos visibles)."""
    xy = lambda i: np.column_stack([w[("x_px", i)], w[("y_px", i)]])
    ang = angulo(xy(puntos[0]), xy(puntos[1]), xy(puntos[2]))
    vis = np.minimum.reduce([w[("visibility", i)].to_numpy() for i in puntos])
    valido = vis >= VIS_MIN
    return np.where(valido, ang, np.nan), valido


def hampel(x, fps, ventana_s=HAMPEL_VENTANA_S, n_sigmas=HAMPEL_SIGMAS):
    """Filtro de Hampel: marca como NaN los cuadros que se alejan de la mediana móvil más de
    n_sigmas desviaciones robustas (1,4826 * MAD). Devuelve (serie filtrada, cuadros descartados)."""
    s = pd.Series(x)
    v = max(5, int(round(fps * ventana_s)) | 1)
    med = s.rolling(v, center=True, min_periods=3).median()
    mad = (s - med).abs().rolling(v, center=True, min_periods=3).median()
    umbral = n_sigmas * 1.4826 * mad
    malo = ((s - med).abs() > umbral) & (umbral > 0) & s.notna()
    out = s.copy()
    out[malo] = np.nan
    return out.to_numpy(), int(malo.sum())


def suavizar(x, fps):
    """Interpola huecos cortos y aplica Savitzky-Golay (~0,3 s) solo sobre tramos continuos."""
    s = pd.Series(x).interpolate(limit=MAX_HUECO, limit_area="inside").to_numpy()
    ventana = int(round(fps * 0.3)) | 1
    if ventana < 5:
        return s
    out = s.copy()
    ok = ~np.isnan(s)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return out
    cortes = np.flatnonzero(np.diff(idx) > 1) + 1
    for tramo in np.split(idx, cortes):
        if len(tramo) > ventana:
            out[tramo] = np.clip(savgol_filter(s[tramo], ventana, 3), 0, 180)
    return out


def velocidad(ang, fps):
    """Velocidad angular (grados/s); NaN donde el ángulo no está definido."""
    v = np.full_like(ang, np.nan)
    ok = ~np.isnan(ang)
    if ok.sum() > 2:
        v[ok] = np.gradient(ang[ok], 1 / fps)      # derivada central sobre los cuadros válidos
    return v


def repeticiones(ang, fps, prominencia=40):
    """Cuenta repeticiones (picos del ángulo) en movimientos que se repiten."""
    a = pd.Series(ang).interpolate(limit_direction="both").to_numpy()
    picos, _ = find_peaks(a, distance=max(1, int(0.8 * fps)), prominence=prominencia)
    return picos


def calcular_indicadores(df, res, usar_hampel=False):
    """df: landmarks en formato largo; res: resumen_segmentos (con fps por segmento)."""
    for t_ in (df, res):
        for c in t_.select_dtypes(include=["object", "string"]).columns:
            t_[c] = t_[c].astype(str).str.strip()
    fps_de = {(r.video_id, int(r.segmento)): float(r.fps) for r in res.itertuples()}
    frames, arts = [], []
    for (vid, seg), g in df.groupby(["video_id", "segmento"]):
        fps = fps_de[(vid, int(seg))]
        w = tabla_ancha(g)
        t = (w.index.to_numpy() - w.index[0]) / fps
        for art, lados in ARTICULACIONES.items():
            for lado in LADOS:
                crudo, valido = serie_angulo(w, lados[lado])
                n_hampel = 0
                if usar_hampel:
                    crudo, n_hampel = hampel(crudo, fps)
                ang = suavizar(crudo, fps)
                vel = velocidad(ang, fps)
                frames.append(pd.DataFrame(dict(
                    video_id=vid, segmento=seg, articulacion=art, lado=lado,
                    frame=w.index, t_s=t, angulo=ang, vel_grados_s=vel, valido=valido)))
                n_ok = int(np.sum(~np.isnan(ang)))
                fila = dict(video_id=vid, segmento=seg, articulacion=art, lado=lado, fps=fps,
                            frames=len(w), pct_valido=100 * float(valido.mean()), cuadros_hampel=n_hampel)
                if n_ok >= 10:
                    fila.update(angulo_min=np.nanmin(ang), angulo_max=np.nanmax(ang),
                                rom=np.nanmax(ang) - np.nanmin(ang),
                                vel_max_abs=np.nanmax(np.abs(vel)),
                                vel_p95_abs=np.nanpercentile(np.abs(vel), 95),
                                reps=len(repeticiones(ang, fps)))
                fila["confiable"] = bool(valido.mean() >= MIN_VALIDO and n_ok >= 10)
                arts.append(fila)
    frames = pd.concat(frames, ignore_index=True)
    arts = pd.DataFrame(arts)

    sim = []
    for (vid, seg, art), h in arts.groupby(["video_id", "segmento", "articulacion"]):
        h = h.set_index("lado")
        fila = dict(video_id=vid, segmento=seg, articulacion=art,
                    rom_izq=h.loc["izq"].get("rom", np.nan), rom_der=h.loc["der"].get("rom", np.nan),
                    ambos_confiables=bool(h["confiable"].all()))
        rom_mayor = np.nanmax([fila["rom_izq"], fila["rom_der"]]) if fila["ambos_confiables"] else np.nan
        fila["simetria_aplica"] = bool(fila["ambos_confiables"] and rom_mayor >= ROM_MIN_SIMETRIA)
        if fila["ambos_confiables"] and not fila["simetria_aplica"]:
            fila["nota"] = f"ROM menor que {ROM_MIN_SIMETRIA:g}°: simetría no aplica"
        if fila["simetria_aplica"]:
            fila["simetria_rom_pct"] = 100 * min(fila["rom_izq"], fila["rom_der"]) / max(fila["rom_izq"], fila["rom_der"])
            a = frames[(frames.video_id == vid) & (frames.segmento == seg) & (frames.articulacion == art)]
            p = a.pivot(index="frame", columns="lado", values="angulo")
            fila["dif_media_abs_grados"] = float(np.nanmean(np.abs(p["izq"] - p["der"])))
        sim.append(fila)
    return frames, arts, pd.DataFrame(sim)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser(description="Calcula ROM, simetría y velocidad angular.")
    ap.add_argument("--landmarks", default="salida/landmarks.csv")
    ap.add_argument("--resumen", default="salida/resumen_segmentos.csv")
    ap.add_argument("--salida", default="salida", help="carpeta donde se guardan los CSV")
    ap.add_argument("--hampel", action="store_true", help="aplica el filtro de Hampel antes del suavizado")
    args = ap.parse_args()
    out = Path(args.salida)
    out.mkdir(parents=True, exist_ok=True)
    f, a, s = calcular_indicadores(pd.read_csv(args.landmarks), pd.read_csv(args.resumen), usar_hampel=args.hampel)
    f.to_csv(out / "indicadores_por_frame.csv", index=False)
    a.to_csv(out / "indicadores_por_articulacion.csv", index=False)
    s.to_csv(out / "indicadores_por_segmento.csv", index=False)
    print(f"Listo: {a.video_id.nunique()} videos, {len(f)} filas por cuadro. Archivos en {out}/")
