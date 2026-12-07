"""
Validación manual de ángulos: tú marcas con 3 clics los puntos de un ángulo en cuadros
elegidos y el script compara tu medición con el valor del pipeline (indicadores.py).

El script elige solo los cuadros (reproducible, semilla fija), repartidos entre ángulos
bajos, intermedios (60°-120°) y altos, de clips distintos y con el lado confiable. NO te
muestra el valor del pipeline mientras mides, para que la medición sea independiente.
Se mide en dos rondas (la segunda, otro día o tras un descanso, sin mirar la primera).

Uso (desde la carpeta del proyecto):
  python validar_manual.py --ronda 1 --videos videos_ntu --por-frame salida_ntu/indicadores_por_frame.csv --landmarks salida_ntu/landmarks.csv
  python validar_manual.py --ronda 2 --videos videos_ntu --por-frame salida_ntu/indicadores_por_frame.csv --landmarks salida_ntu/landmarks.csv

En cada cuadro: clic en 1) el primer punto, 2) el VÉRTICE (la articulación), 3) el tercer punto
(los nombres aparecen en el título de la ventana). Si no puedes ver un punto, cierra la ventana
sin hacer clic: ese cuadro se salta y se guarda como «sin medir».
Resultados: validacion_manual/seleccion.csv, ronda1.csv, ronda2.csv y validacion_manual.csv.

Modo «discordantes» (segunda tanda, para arbitrar entre MediaPipe y Kinect): elige cuadros de sentarse
y pararse en que ambos sistemas difieren mucho (>25°) y otros en que coinciden (<8°); necesita el archivo
cuadros_comparados.csv que genera validar_kinect.py. Se guarda en otra carpeta para no mezclar con la primera tanda:
  python validar_manual.py --modo discordantes --ronda 1 --salida validacion_manual_B --videos videos_ntu --landmarks salida_ntu/landmarks.csv --cuadros-comparados validacion_kinect_1_3/cuadros_comparados.csv

Modo «simetria» (validación directa de la simetría): elige 12 combinaciones clip-articulación de acciones bilaterales con ambos lados confiables
(rodilla, cadera, hombro y codo, repartidos entre simetrías bajas y altas). En cada clip se miden, en los dos cuadros de
mayor y menor ángulo, los ángulos de AMBOS lados (4 mediciones por clip y articulación). Con eso se obtiene un ROM manual
por lado y una simetría manual, que se compara con la del pipeline (analizar_simetria_manual.py). Dos rondas de la misma
persona y, si se puede, una segunda persona con la misma selección (--seleccion):
  python validar_manual.py --modo simetria --ronda 1 --salida validacion_manual_simetria --videos videos_ntu --landmarks salida_ntu/landmarks.csv
  python validar_manual.py --modo simetria --ronda 2 --salida validacion_manual_simetria --videos videos_ntu --landmarks salida_ntu/landmarks.csv
  python validar_manual.py --modo simetria --ronda 1 --salida validacion_manual_simetria_E2 --seleccion validacion_manual_simetria/seleccion.csv --videos videos_ntu --landmarks salida_ntu/landmarks.csv
"""
import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from indicadores import ARTICULACIONES, angulo

NOMBRES = {  # nombres de los 3 puntos de cada articulación, en el orden de ARTICULACIONES
    "hombro": ("CADERA", "HOMBRO", "MUÑECA"),
    "codo": ("HOMBRO", "CODO", "MUÑECA"),
    "cadera": ("HOMBRO", "CADERA", "RODILLA"),
    "rodilla": ("CADERA", "RODILLA", "TOBILLO"),
}
ACCIONES_RELEVANTES = {   # acciones de NTU donde cada articulación realmente se mueve
    "rodilla": ["A008", "A009", "A024", "A027", "A043"],
    "cadera": ["A008", "A009", "A024", "A027", "A043"],
    "hombro": ["A022", "A023"],
    "codo": ["A022", "A023"],
}
OBJETIVOS = [75, 105, 40, 90, 150, 65, 120, 170]   # ángulos a cubrir, en orden de prioridad (3 de cada 5 en 60°-120°)


def seleccionar(pf, articulaciones, n, semilla=7):
    """Elige n cuadros por articulación, uno por clip, cercanos a los ángulos objetivo."""
    rng = np.random.default_rng(semilla)
    filas, usados = [], set()
    for art in articulaciones:
        g = pf[(pf.articulacion == art) & pf.valido & pf.angulo.notna() & pf.video_id.str[16:20].isin(ACCIONES_RELEVANTES[art])]
        # solo lados confiables: al menos 70 % de cuadros válidos en ese clip y lado
        ok = g.groupby(["video_id", "lado"]).valido.size()
        tot = pf[(pf.articulacion == art)].groupby(["video_id", "lado"]).size()
        conf = (ok / tot) >= 0.7
        g = g.set_index(["video_id", "lado"]).loc[conf[conf].index].reset_index()
        objetivos = OBJETIVOS[:n]
        for obj in objetivos:
            g2 = g[~g.video_id.isin(usados)].copy()
            if g2.empty:
                break
            g2["dist"] = (g2.angulo - obj).abs() + rng.random(len(g2)) * 3
            r = g2.nsmallest(1, "dist").iloc[0]
            usados.add(r.video_id)
            filas.append(dict(video_id=r.video_id, articulacion=art, lado=r.lado, frame=int(r.frame),
                              pipeline=float(r.angulo), objetivo=obj))
    sel = pd.DataFrame(filas)
    return sel.sample(frac=1, random_state=semilla).reset_index(drop=True)   # orden mezclado


def seleccionar_discordantes(cc, n, semilla=11):
    """n cuadros de sentarse/pararse en rodilla y cadera: mitad discordantes (>25°) y mitad concordantes (<8° con la articulación flexionada, <150°), un cuadro por clip."""
    rng = np.random.default_rng(semilla)
    cc = cc[cc.accion.isin(["A008", "A009"]) & cc.articulacion.isin(["rodilla", "cadera"])].copy()
    cc["ae"] = (cc.mp - cc.kinect).abs()
    filas, usados = [], set()
    for art in ["rodilla", "cadera"]:
        for tipo, cond in (("discordante", cc.ae > 25), ("concordante", (cc.ae < 8) & (cc.mp < 150) & (cc.kinect < 150))):
            g = cc[(cc.articulacion == art) & cond & ~cc.video_id.isin(usados)]
            g = g.sample(frac=1, random_state=int(rng.integers(1e6)))
            for r in g.drop_duplicates("video_id").head(n // 4).itertuples():
                usados.add(r.video_id)
                filas.append(dict(video_id=r.video_id, articulacion=art, lado=r.lado, frame=int(r.frame),
                                  pipeline=float(r.mp), kinect=float(r.kinect), objetivo=tipo))
    return pd.DataFrame(filas).sample(frac=1, random_state=semilla).reset_index(drop=True)


def seleccionar_simetria(pf, ps, semilla=0):
    """12 clips bilaterales con simetría definida: rodilla 4, cadera 2, hombro 3, codo 3. Dentro de cada articulación se
    eligen clips repartidos a lo largo del rango de simetría del pipeline (cuantiles). Para cada clip se toman los
    cuadros del ángulo máximo y mínimo del lado con mayor ROM y se piden los ángulos de los dos lados en ambos cuadros."""
    plan = {"rodilla": (["A008", "A009", "A027"], 4), "cadera": (["A008", "A009"], 2),
            "hombro": (["A022"], 3), "codo": (["A022"], 3)}
    filas, usados = [], set()
    ps = ps[ps.simetria_rom_pct.notna()].copy()
    for art, (acciones, n) in plan.items():
        g = ps[(ps.articulacion == art) & ps.video_id.str[16:20].isin(acciones)].sort_values(["simetria_rom_pct", "video_id"])
        g = g[~g.video_id.isin(usados)] if art in ("rodilla", "cadera") else g
        idx = np.unique(np.round(np.linspace(0, len(g) - 1, n)).astype(int))
        for r in g.iloc[idx].itertuples():
            usados.add(r.video_id)
            f = pf[(pf.video_id == r.video_id) & (pf.segmento == r.segmento) & (pf.articulacion == art) & pf.angulo.notna()]
            lado_ref = "izq" if r.rom_izq >= r.rom_der else "der"
            ref = f[f.lado == lado_ref]
            f_max, f_min = int(ref.loc[ref.angulo.idxmax(), "frame"]), int(ref.loc[ref.angulo.idxmin(), "frame"])
            for tipo, fr in (("max", f_max), ("min", f_min)):
                for lado in ("izq", "der"):
                    v = f[(f.lado == lado) & (f.frame == fr)]
                    if v.empty:
                        continue
                    filas.append(dict(video_id=r.video_id, articulacion=art, lado=lado, frame=fr, pipeline=float(v.angulo.iloc[0]),
                                      objetivo=tipo, simetria_pipeline=float(r.simetria_rom_pct)))
    return pd.DataFrame(filas).sample(frac=1, random_state=semilla).reset_index(drop=True)


def recorte(landmarks, vid, frame, w, h):
    """Caja alrededor de la persona (a partir de los landmarks del cuadro) con margen."""
    g = landmarks[(landmarks.video_id == vid) & (landmarks.frame == frame)]
    if g.empty:
        return 0, 0, w, h
    x0, x1, y0, y1 = g.x_px.min(), g.x_px.max(), g.y_px.min(), g.y_px.max()
    mx, my = 0.35 * (x1 - x0) + 40, 0.20 * (y1 - y0) + 40
    return int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(w, x1 + mx)), int(min(h, y1 + my))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ronda", type=int, choices=[1, 2], required=True)
    ap.add_argument("--videos", default="videos_ntu")
    ap.add_argument("--por-frame", default="salida_ntu/indicadores_por_frame.csv")
    ap.add_argument("--landmarks", default="salida_ntu/landmarks.csv")
    ap.add_argument("--articulaciones", nargs="+", default=["rodilla", "cadera", "hombro"], choices=list(ARTICULACIONES))
    ap.add_argument("--n", type=int, default=5, help="cuadros por articulación")
    ap.add_argument("--salida", default="validacion_manual")
    ap.add_argument("--modo", choices=["aleatorio", "discordantes", "simetria"], default="aleatorio")
    ap.add_argument("--por-segmento", default="salida_ntu/indicadores_por_segmento.csv")
    ap.add_argument("--seleccion", default=None, help="usa una selección.csv ya existente (por ejemplo, la de otra persona que mide)")
    ap.add_argument("--cuadros-comparados", default="validacion_kinect_1_3/cuadros_comparados.csv")
    args = ap.parse_args()

    out = Path(args.salida)
    out.mkdir(parents=True, exist_ok=True)
    f_sel = out / "seleccion.csv"
    if f_sel.exists():
        sel = pd.read_csv(f_sel)
    elif args.seleccion:
        sel = pd.read_csv(args.seleccion)
        sel.to_csv(f_sel, index=False)
    else:
        if args.modo == "simetria":
            sel = seleccionar_simetria(pd.read_csv(args.por_frame), pd.read_csv(args.por_segmento))
        elif args.modo == "discordantes":
            sel = seleccionar_discordantes(pd.read_csv(args.cuadros_comparados), max(args.n * 4, 20))
        else:
            sel = seleccionar(pd.read_csv(args.por_frame), args.articulaciones, args.n)
        sel.to_csv(f_sel, index=False)
    lm = pd.read_csv(args.landmarks, usecols=["video_id", "frame", "x_px", "y_px"])
    rutas = {p.stem: p for p in Path(args.videos).rglob("*.avi")}

    f_r = out / f"ronda{args.ronda}.csv"
    hechos = pd.read_csv(f_r) if f_r.exists() else pd.DataFrame(columns=["video_id", "articulacion", "lado", "frame", "manual"])
    ya = set(map(tuple, hechos[["video_id", "articulacion", "lado", "frame"]].values.tolist()))
    pendientes = [r for r in sel.itertuples() if (r.video_id, r.articulacion, r.lado, r.frame) not in ya]
    print(f"Ronda {args.ronda}: {len(sel)} cuadros en total, {len(pendientes)} por medir.")

    nuevos = []
    for k, r in enumerate(pendientes, 1):
        ruta = rutas.get(r.video_id)
        if ruta is None:
            print("  No encuentro el video", r.video_id, "en", args.videos)
            continue
        cap = cv2.VideoCapture(str(ruta))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r.frame))
        ok, bgr = cap.read()
        cap.release()
        if not ok:
            print("  No pude leer el cuadro", r.frame, "de", r.video_id)
            continue
        h, w = bgr.shape[:2]
        x0, y0, x1, y1 = recorte(lm, r.video_id, int(r.frame), w, h)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)[y0:y1, x0:x1]
        a, b, c = NOMBRES[r.articulacion]
        lado = "IZQUIERDA" if r.lado == "izq" else "DERECHA"
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.imshow(rgb)
        ax.set_title(f"[{k}/{len(pendientes)}] {r.articulacion.upper()} {lado} de la persona (su {lado.lower()})\n"
                     f"Clic: 1) {a}   2) {b} (vértice)   3) {c}", fontsize=11)
        pts = plt.ginput(3, timeout=0)
        plt.close(fig)
        if len(pts) < 3:
            print("  (cuadro sin medir)")
            continue
        P = [np.array([[p[0] + x0, p[1] + y0]]) for p in pts]
        nuevos.append(dict(video_id=r.video_id, articulacion=r.articulacion, lado=r.lado, frame=int(r.frame),
                           manual=float(angulo(*P)[0])))
        pd.concat([hechos, pd.DataFrame(nuevos)], ignore_index=True).to_csv(f_r, index=False)   # guarda al avanzar

    # une las dos rondas si ya existen
    f1, f2 = out / "ronda1.csv", out / "ronda2.csv"
    if args.modo == "simetria" and f1.exists():     # en este modo también se guarda con una sola ronda
        m = sel.merge(pd.read_csv(f1).rename(columns={"manual": "manual_1"}), on=["video_id", "articulacion", "lado", "frame"], how="left")
        if f2.exists():
            m = m.merge(pd.read_csv(f2).rename(columns={"manual": "manual_2"}), on=["video_id", "articulacion", "lado", "frame"], how="left")
        m = m.dropna(subset=["manual_1"])
        m.rename(columns={"objetivo": "cuadro"}).to_csv(out / "validacion_manual.csv", index=False)
        print(f"\nvalidacion_manual.csv guardado con {len(m)} mediciones.")
    elif f1.exists() and f2.exists():
        m = sel.merge(pd.read_csv(f1).rename(columns={"manual": "manual_1"}), on=["video_id", "articulacion", "lado", "frame"], how="left") \
               .merge(pd.read_csv(f2).rename(columns={"manual": "manual_2"}), on=["video_id", "articulacion", "lado", "frame"], how="left")
        m = m.dropna(subset=["manual_1", "manual_2"])
        m.rename(columns={"objetivo": "tipo_cuadro"}).to_csv(out / "validacion_manual.csv", index=False)
        print(f"\nvalidacion_manual.csv guardado con {len(m)} cuadros medidos dos veces.")
    else:
        print("\nRonda guardada. Cuando hagas la otra ronda se creará validacion_manual.csv.")


if __name__ == "__main__":
    main()
