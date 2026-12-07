"""Compara la concordancia MediaPipe–Kinect entre la vista frontal (cámara C002) y las vistas oblicuas (C001 y C003, ~45°)
en sentarse (A008), pararse (A009) y patada (A024), con los mismos clips (repetición R001, personas P001–P008).
Entradas: cuadros_comparados.csv de la vista frontal y de la oblicua (los genera validar_kinect.py; no se entregan).
Salidas (resúmenes agregados): resumen_por_vista.csv, indicadores_por_vista.csv y rom_por_camara.csv.
Uso: python comparar_vistas.py --frontal validacion_kinect_1_3/cuadros_comparados.csv --oblicuo validacion_kinect_oblicuo/cuadros_comparados.csv --salida validacion_kinect_oblicuo"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from validar_kinect import indicadores_vs_kinect

ACC = ["A008", "A009", "A024"]
ART = ["rodilla", "cadera"]


def metricas(g):
    e = g.mp - g.kinect
    return pd.Series(dict(clips=g.video_id.nunique(), cuadros=len(g), sesgo=e.mean(), mae=e.abs().mean(),
                          r=np.corrcoef(g.mp, g.kinect)[0, 1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frontal", required=True); ap.add_argument("--oblicuo", required=True); ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    f = pd.read_csv(a.frontal); o = pd.read_csv(a.oblicuo)
    f = f[(f.video_id.str[12:16] == "R001") & f.accion.isin(ACC)]
    for d in (f, o):
        d["camara"] = d.video_id.str[4:8]
    al = pd.concat([f, o])
    al["vista"] = al.camara.map({"C002": "frontal", "C001": "oblicua izq.", "C003": "oblicua der."})
    out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)
    t = al[al.articulacion.isin(ART)].groupby(["articulacion", "accion", "vista"]).apply(metricas).reset_index().round(2)
    t.to_csv(out / "resumen_por_vista.csv", index=False)
    filas = []
    for nombre, d in (("frontal (C002)", f), ("oblicua (C001 y C003)", o)):
        _, _, r = indicadores_vs_kinect(d); r.insert(0, "vista", nombre); filas.append(r)
    ind = pd.concat(filas); ind = ind[ind.articulacion.isin(ART)].round(2)
    ind.to_csv(out / "indicadores_por_vista.csv", index=False)
    i, _, _ = indicadores_vs_kinect(al); i["vista"] = i.video_id.str[4:8].map({"C002": "frontal", "C001": "oblicua izq.", "C003": "oblicua der."})
    rom = i[i.articulacion.isin(ART) & i.accion.isin(["A008", "A009"])].groupby(["articulacion", "vista"])[["rom_mp", "rom_kinect"]].median().round(1).reset_index()
    rom.to_csv(out / "rom_por_camara.csv", index=False)
    print(t.to_string()); print(ind.to_string()); print(rom.to_string())


if __name__ == "__main__":
    main()
