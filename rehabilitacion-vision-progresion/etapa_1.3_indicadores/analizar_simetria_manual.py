"""Validación directa de la simetría con las mediciones manuales de validar_manual.py --modo simetria.
Por clip y articulación: ROM manual de cada lado = |ángulo en el cuadro de máximo - ángulo en el cuadro de mínimo|;
simetría manual = 100 * ROM menor / ROM mayor. Se compara con la simetría que da el pipeline en esos mismos dos cuadros
y con la simetría del pipeline sobre todo el clip. Con una segunda persona (--segunda) se estima la variabilidad entre evaluadores.
Uso: python analizar_simetria_manual.py --carpeta validacion_manual_simetria [--segunda validacion_manual_simetria_E2] --salida validacion_manual_simetria"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

K = ["video_id", "articulacion"]


def simetria(rom_a, rom_b):
    mayor = max(rom_a, rom_b)
    return 100 * min(rom_a, rom_b) / mayor if mayor > 0 else np.nan


def por_clip(m, col):
    """m: mediciones; col: columna con el ángulo medido. Devuelve una fila por clip y articulación."""
    filas = []
    for (vid, art), g in m.groupby(K):
        piv = g.pivot_table(index="lado", columns="cuadro", values=[col, "pipeline"], aggfunc="first")
        if piv.shape[0] < 2 or piv[col].isna().any().any():
            continue
        rom = {lado: abs(piv[col].loc[lado, "max"] - piv[col].loc[lado, "min"]) for lado in ("izq", "der")}
        rom_p = {lado: abs(piv["pipeline"].loc[lado, "max"] - piv["pipeline"].loc[lado, "min"]) for lado in ("izq", "der")}
        filas.append(dict(video_id=vid, articulacion=art, rom_izq=rom["izq"], rom_der=rom["der"], sim=simetria(rom["izq"], rom["der"]),
                          sim_pipeline_cuadros=simetria(rom_p["izq"], rom_p["der"]), sim_pipeline_clip=g.simetria_pipeline.iloc[0]))
    return pd.DataFrame(filas)


def comparar(a, b, nombre, etiqueta_a, etiqueta_b):
    ok = pd.concat([a, b], axis=1).dropna()
    d = ok.iloc[:, 0] - ok.iloc[:, 1]
    return dict(comparacion=nombre, n=len(ok), sesgo=round(d.mean(), 2), error_medio=round(d.abs().mean(), 2), mediana=round(d.abs().median(), 2),
                r=round(np.corrcoef(ok.iloc[:, 0], ok.iloc[:, 1])[0, 1], 2) if len(ok) > 2 else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--carpeta", required=True); ap.add_argument("--segunda", default=None); ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    m = pd.read_csv(Path(a.carpeta) / "validacion_manual.csv")
    m["manual"] = m[["manual_1", "manual_2"]].mean(axis=1) if "manual_2" in m else m.manual_1
    c = por_clip(m, "manual").set_index(K)
    filas = [comparar(c.sim, c.sim_pipeline_cuadros, "simetría manual vs pipeline (mismos cuadros)", "manual", "pipeline"),
             comparar(c.sim, c.sim_pipeline_clip, "simetría manual vs pipeline (todo el clip)", "manual", "pipeline")]
    # ángulos individuales
    d = (m.pipeline - m.manual)
    filas.append(dict(comparacion="ángulo, pipeline − manual (°)", n=len(m), sesgo=round(d.mean(), 2), error_medio=round(d.abs().mean(), 2), mediana=round(d.abs().median(), 2),
                      r=round(np.corrcoef(m.pipeline, m.manual)[0, 1], 2)))
    if "manual_2" in m and m.manual_2.notna().any():
        c1, c2 = por_clip(m, "manual_1").set_index(K), por_clip(m.dropna(subset=["manual_2"]), "manual_2").set_index(K)
        filas.append(comparar(c1.sim, c2.sim, "simetría, ronda 1 vs ronda 2 (misma persona)", "ronda 1", "ronda 2"))
    if a.segunda:
        m2 = pd.read_csv(Path(a.segunda) / "validacion_manual.csv")
        m2["manual"] = m2[["manual_1", "manual_2"]].mean(axis=1) if "manual_2" in m2 else m2.manual_1
        c_2 = por_clip(m2, "manual").set_index(K)
        filas.append(comparar(c.sim, c_2.sim, "simetría, persona 1 vs persona 2", "persona 1", "persona 2"))
        x = m.merge(m2[["video_id", "articulacion", "lado", "frame", "manual"]].rename(columns={"manual": "manual_p2"}),
                    on=["video_id", "articulacion", "lado", "frame"])
        dd = x.manual - x.manual_p2
        filas.append(dict(comparacion="ángulo, persona 1 − persona 2 (°)", n=len(x), sesgo=round(dd.mean(), 2), error_medio=round(dd.abs().mean(), 2),
                          mediana=round(dd.abs().median(), 2), r=round(np.corrcoef(x.manual, x.manual_p2)[0, 1], 2)))
    out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(filas); t.to_csv(out / "resumen_simetria_manual.csv", index=False)
    c.reset_index().round(1).to_csv(out / "simetria_por_clip.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
