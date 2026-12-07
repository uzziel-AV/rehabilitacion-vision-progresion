"""
Concordancia entre los ángulos de MediaPipe y los del esqueleto Kinect de NTU RGB+D.

Cada .skeleton trae, para 25 articulaciones y cada cuadro, sus coordenadas en píxeles
del video a color (colorX, colorY) y un estado de seguimiento (2 = medida, 1 = inferida).
Con eso se calcula el mismo ángulo en 2D que usa indicadores.py (hombro, codo, cadera,
rodilla) y se compara cuadro a cuadro con el de MediaPipe.

Es una concordancia entre dos sistemas, no una exactitud: Kinect no es un patrón de oro.
Solo se comparan los cuadros donde ambos sistemas son confiables (los 3 puntos de MediaPipe
con visibilidad >= 0,5 y las 3 articulaciones Kinect con estado 2 «medida»).

Requiere indicadores.py en la misma carpeta y su salida indicadores_por_frame.csv.

Uso (desde la carpeta del proyecto):
  python indicadores.py --landmarks salida_ntu/landmarks.csv --resumen salida_ntu/resumen_segmentos.csv --salida salida_ntu
  python validar_kinect.py --por-frame salida_ntu/indicadores_por_frame.csv --esqueletos esqueletos_s001 --salida validacion_kinect
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from indicadores import suavizar, ROM_MIN_SIMETRIA

# Kinect v2 (índices base 0): 4 hombro izq, 5 codo izq, 6 muñeca izq, 8 hombro der, 9 codo der,
# 10 muñeca der, 12 cadera izq, 13 rodilla izq, 14 tobillo izq, 16 cadera der, 17 rodilla der,
# 18 tobillo der. Cada ángulo = (punto 1, vértice, punto 3), igual que en indicadores.py.
KINECT = {
    "hombro":  {"izq": (12, 4, 6),   "der": (16, 8, 10)},
    "codo":    {"izq": (4, 5, 6),    "der": (8, 9, 10)},
    "cadera":  {"izq": (4, 12, 13),  "der": (8, 16, 17)},
    "rodilla": {"izq": (12, 13, 14), "der": (16, 17, 18)},
}
# OJO: Kinect etiqueta «izquierda/derecha» como en un espejo; en los videos de NTU quedan
# invertidas respecto de MediaPipe (comprobado: error medio del hombro 21,8° sin cruzar
# frente a 6,9° cruzando). Por eso el lado «izq» de MediaPipe se compara con el «der» de Kinect.
CRUZAR = {"izq": "der", "der": "izq"}
TRAMOS = [0, 60, 120, 180.01]
NOMBRE_TRAMOS = ["0-60", "60-120", "120-180"]


def leer_skeleton(ruta):
    """Devuelve {id_cuerpo: array (n_frames, 25, 12)} con NaN donde no hay cuerpo."""
    lineas = Path(ruta).read_text().split("\n")
    i = 0
    n_frames = int(lineas[i]); i += 1
    cuerpos = {}
    for f in range(n_frames):
        n_cuerpos = int(lineas[i]); i += 1
        for _ in range(n_cuerpos):
            cid = lineas[i].split()[0]; i += 1
            nj = int(lineas[i]); i += 1
            J = np.array([[float(v) for v in lineas[i + k].split()] for k in range(nj)])
            i += nj
            if cid not in cuerpos:
                cuerpos[cid] = np.full((n_frames, 25, 12), np.nan)
            cuerpos[cid][f] = J
    return cuerpos


def elegir_cuerpo(cuerpos):
    """El cuerpo seguido durante más cuadros (descarta cuerpos fantasma breves)."""
    return max(cuerpos, key=lambda c: np.sum(~np.isnan(cuerpos[c][:, 0, 0])))


def angulo_px(a, b, c):
    ba, bc = a - b, c - b
    num = np.sum(ba * bc, axis=1)
    den = np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.degrees(np.arccos(np.clip(num / den, -1, 1)))


def angulo_kinect(S, art, lado):
    p1, v, p3 = KINECT[art][lado]
    ang = angulo_px(S[:, p1, 5:7], S[:, v, 5:7], S[:, p3, 5:7])
    medido = np.all([S[:, j, 11] == 2 for j in (p1, v, p3)], axis=0)
    return np.where(medido, ang, np.nan), medido


def metricas(d):
    """d: DataFrame con columnas mp y kinect."""
    dif = d["mp"] - d["kinect"]
    if len(dif) < 3:
        return dict(n=len(dif))
    return dict(
        n=len(dif), sesgo=dif.mean(), mae=dif.abs().mean(), rmse=np.sqrt((dif ** 2).mean()),
        lim_inf_95=dif.mean() - 1.96 * dif.std(), lim_sup_95=dif.mean() + 1.96 * dif.std(),
        r=np.corrcoef(d["mp"], d["kinect"])[0, 1] if d["mp"].std() > 0 and d["kinect"].std() > 0 else np.nan)


def indicadores_vs_kinect(df):
    """Compara los indicadores (ROM, velocidad angular p95 y simetría) calculados con MediaPipe y con Kinect,
    clip por clip, sobre los mismos cuadros válidos de ambos sistemas."""
    filas = []
    for (vid, art, lado), g in df.groupby(["video_id", "articulacion", "lado"]):
        g = g.sort_values("frame")
        if len(g) < 20:
            continue
        fr = g.frame.to_numpy()
        fila = dict(video_id=vid, accion=g.accion.iloc[0], articulacion=art, lado=lado, n=len(g))
        for nombre in ("mp", "kinect"):
            a = g[nombre].to_numpy()
            fila[f"rom_{nombre}"] = a.max() - a.min()
            dfr = np.diff(fr)
            v = (np.diff(a) / dfr * 30.0)[dfr <= 2]          # grados/s entre cuadros consecutivos (30 FPS)
            fila[f"vel95_{nombre}"] = np.percentile(np.abs(v), 95) if len(v) > 5 else np.nan
        filas.append(fila)
    ind = pd.DataFrame(filas)
    sim = []
    for (vid, art), h in ind.groupby(["video_id", "articulacion"]):
        # saludar y patada son de un solo lado; si el ROM mayor es menor que ROM_MIN_SIMETRIA en alguno de los
        # dos sistemas, la simetría "no aplica" (mismo criterio que indicadores.py)
        if (len(h) == 2 and h.accion.iloc[0] not in ("A023", "A024")
                and h.rom_mp.max() >= ROM_MIN_SIMETRIA and h.rom_kinect.max() >= ROM_MIN_SIMETRIA):
            sim.append(dict(video_id=vid, accion=h.accion.iloc[0], articulacion=art,
                            sim_mp=100 * h.rom_mp.min() / h.rom_mp.max(),
                            sim_kinect=100 * h.rom_kinect.min() / h.rom_kinect.max()))
    sim = pd.DataFrame(sim)

    def resumen(art, nombre, mp, kin):
        ok = pd.concat([mp, kin], axis=1).dropna()
        d = ok.iloc[:, 0] - ok.iloc[:, 1]
        return dict(articulacion=art, indicador=nombre, n=len(ok), sesgo=d.mean(), mae=d.abs().mean(),
                    r=np.corrcoef(ok.iloc[:, 0], ok.iloc[:, 1])[0, 1] if len(ok) > 2 else np.nan)
    filas = []
    for art in ind.articulacion.unique():
        h = ind[ind.articulacion == art]
        filas.append(resumen(art, "ROM (°)", h.rom_mp, h.rom_kinect))
        filas.append(resumen(art, "velocidad angular p95 (°/s)", h.vel95_mp, h.vel95_kinect))
        s = sim[sim.articulacion == art]
        if len(s) > 2:
            filas.append(resumen(art, "simetría del ROM (%)", s.sim_mp, s.sim_kinect))
    return ind, sim, pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--por-frame", default="salida_ntu/indicadores_por_frame.csv")
    ap.add_argument("--esqueletos", default="esqueletos_s001")
    ap.add_argument("--salida", default="validacion_kinect")
    ap.add_argument("--articulaciones", nargs="+", default=list(KINECT), choices=list(KINECT))
    args = ap.parse_args()

    out = Path(args.salida)
    out.mkdir(parents=True, exist_ok=True)
    pf = pd.read_csv(args.por_frame)
    pf = pf[pf.articulacion.isin(args.articulaciones)]

    filas, sin_esq, sin_cuerpo = [], set(), set()
    for vid, g_vid in pf.groupby("video_id"):
        ruta = Path(args.esqueletos) / (vid.replace("_rgb", "") + ".skeleton")
        if not ruta.exists():
            sin_esq.add(vid)
            continue
        cuerpos = leer_skeleton(ruta)
        if not cuerpos:
            sin_cuerpo.add(vid)
            continue
        S = cuerpos[elegir_cuerpo(cuerpos)]
        n = len(S)
        for (art, lado), g in g_vid.groupby(["articulacion", "lado"]):
            ak, medido = angulo_kinect(S, art, CRUZAR[lado])
            ak_s = suavizar(ak, 30.0)
            for fr, a_mp, ok_mp in zip(g["frame"], g["angulo"], g["valido"]):
                if fr >= n or np.isnan(a_mp) or not ok_mp or np.isnan(ak_s[fr]) or not medido[fr]:
                    continue
                filas.append(dict(video_id=vid, accion=vid[16:20], articulacion=art, lado=lado,
                                  frame=fr, mp=a_mp, kinect=ak_s[fr]))
    if sin_esq:
        print(f"Sin archivo .skeleton: {len(sin_esq)} clips (se omiten)")
    if sin_cuerpo:
        print(f"Esqueleto sin ningún cuerpo: {sorted(sin_cuerpo)} (se omiten)")
    df = pd.DataFrame(filas)
    if df.empty:
        print("No hay cuadros comparables. Revisa las rutas.")
        return
    df["tramo"] = pd.cut(df["kinect"], TRAMOS, right=False, labels=NOMBRE_TRAMOS)
    df.to_csv(out / "cuadros_comparados.csv", index=False)   # uso interno: NO se entrega (licencia ROSE)

    filas_res = []
    for art, h in df.groupby("articulacion"):
        filas_res.append(dict(articulacion=art, grupo="todos", clips=h.video_id.nunique(), **metricas(h)))
        for a, g in h.groupby("accion"):
            filas_res.append(dict(articulacion=art, grupo=a, clips=g.video_id.nunique(), **metricas(g)))
        for t, g in h.groupby("tramo", observed=True):
            filas_res.append(dict(articulacion=art, grupo=str(t), clips=g.video_id.nunique(), **metricas(g)))
    res = pd.DataFrame(filas_res)
    res.to_csv(out / "resumen_validacion_kinect.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(res.round(2).to_string(index=False))

    ind, sim, res_ind = indicadores_vs_kinect(df)
    ind.to_csv(out / "indicadores_por_clip_vs_kinect.csv", index=False)
    res_ind.to_csv(out / "resumen_indicadores_vs_kinect.csv", index=False)
    print("\nIndicadores (ROM, velocidad, simetría): MediaPipe frente a Kinect, por clip")
    print(res_ind.round(2).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arts = list(df.articulacion.unique())
    fig, ax = plt.subplots(2, len(arts), figsize=(4.2 * len(arts), 8), squeeze=False)
    for j, art in enumerate(arts):
        h = df[df.articulacion == art]
        d = h.mp - h.kinect
        ax[0, j].scatter(h.kinect, h.mp, s=3, alpha=0.2)
        ax[0, j].plot([0, 180], [0, 180], "k--", lw=1)
        ax[0, j].set(title=f"{art}: MediaPipe vs. Kinect", xlabel="Kinect (°)", ylabel="MediaPipe (°)",
                     xlim=(0, 180), ylim=(0, 180))
        ax[1, j].scatter((h.mp + h.kinect) / 2, d, s=3, alpha=0.2)
        ax[1, j].axhline(d.mean(), color="C3")
        for k in (-1.96, 1.96):
            ax[1, j].axhline(d.mean() + k * d.std(), color="gray", ls="--")
        ax[1, j].set(title=f"Diferencia (sesgo {d.mean():.1f}°)", xlabel="Promedio (°)", ylabel="MediaPipe − Kinect (°)")
    fig.tight_layout()
    fig.savefig(out / "validacion_kinect.png", dpi=140)
    print(f"\nGuardado en {out}/")


if __name__ == "__main__":
    main()
