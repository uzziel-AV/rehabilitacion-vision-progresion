"""Efecto del filtro de Hampel (opcional, indicadores.py --hampel) sobre: cuadros descartados, ROM, error frente a Kinect
y error frente a la medición manual. Entradas: landmarks y resumen_segmentos de NTU (de uso interno), cuadros_comparados.csv
(de validar_kinect.py) y los CSV de validación manual. Salida: hampel_resumen.csv (solo valores agregados).
Uso: python comparar_hampel.py --landmarks salida_ntu/landmarks.csv --resumen salida_ntu/resumen_segmentos.csv --cuadros validacion_kinect_1_3/cuadros_comparados.csv --manual validacion_manual/validacion_manual.csv validacion_manual_B/validacion_manual.csv --salida salida_indicadores"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import indicadores as I

K = ["video_id", "articulacion", "lado", "frame"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks", required=True); ap.add_argument("--resumen", required=True)
    ap.add_argument("--cuadros", required=True); ap.add_argument("--manual", nargs="+", required=True)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.landmarks); r = pd.read_csv(a.resumen)
    f0, a0, _ = I.calcular_indicadores(d.copy(), r.copy())
    f1, a1, _ = I.calcular_indicadores(d.copy(), r.copy(), usar_hampel=True)
    filas = []

    # 1) cuadros descartados
    for art, g in a1.groupby("articulacion"):
        validos = (g.frames * g.pct_valido / 100).sum()
        filas.append(dict(bloque="cuadros descartados (% de los válidos)", grupo=art, n=int(validos), sin_hampel=0.0,
                          con_hampel=round(100 * g.cuadros_hampel.sum() / validos, 1)))
    # 2) ROM
    m = a0.merge(a1, on=["video_id", "segmento", "articulacion", "lado"], suffixes=("_0", "_1"))
    m = m[m.confiable_0 & m.confiable_1]; m["d"] = m.rom_1 - m.rom_0
    for art, g in list(m.groupby("articulacion")) + [("todas", m)]:
        filas.append(dict(bloque="ROM mediano (°)", grupo=art, n=len(g), sin_hampel=round(g.rom_0.median(), 1), con_hampel=round(g.rom_1.median(), 1)))
        filas.append(dict(bloque="casos con cambio de ROM > 5°", grupo=art, n=len(g), sin_hampel=0, con_hampel=int((g.d.abs() > 5).sum())))
    # 3) Kinect
    cc = pd.read_csv(a.cuadros).merge(f1[K + ["angulo"]], on=K, how="left").rename(columns={"angulo": "mp_h"}).dropna(subset=["mp_h"])
    cc["e0"] = (cc.mp - cc.kinect).abs(); cc["e1"] = (cc.mp_h - cc.kinect).abs()
    for art, g in cc.groupby("articulacion"):
        filas.append(dict(bloque="error medio frente a Kinect (°)", grupo=art, n=len(g), sin_hampel=round(g.e0.mean(), 2), con_hampel=round(g.e1.mean(), 2)))
    s = cc[cc.accion.isin(["A008", "A009"]) & cc.articulacion.isin(["rodilla", "cadera"])]
    for art, g in s.groupby("articulacion"):
        filas.append(dict(bloque="error medio frente a Kinect, sentarse y pararse (°)", grupo=art, n=len(g), sin_hampel=round(g.e0.mean(), 2), con_hampel=round(g.e1.mean(), 2)))
    # 4) medición manual
    ms = []
    for p in a.manual:
        x = pd.read_csv(p).merge(f1[K + ["angulo"]], on=K, how="left").rename(columns={"angulo": "hampel"})
        x["man"] = (x.manual_1 + x.manual_2) / 2; x["e0"] = (x.pipeline - x.man).abs(); x["e1"] = (x.hampel - x.man).abs()
        filas.append(dict(bloque="error medio frente a la medición manual (°)", grupo=Path(p).parent.name, n=len(x), sin_hampel=round(x.e0.mean(), 2), con_hampel=round(x.e1.mean(), 2)))
        ms.append(x)
    x = pd.concat(ms)
    filas.append(dict(bloque="error medio frente a la medición manual (°)", grupo="ambas tandas", n=len(x), sin_hampel=round(x.e0.mean(), 2), con_hampel=round(x.e1.mean(), 2)))
    out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(filas); t.to_csv(out / "hampel_resumen.csv", index=False); print(t.to_string())


if __name__ == "__main__":
    main()
