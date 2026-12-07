"""Efecto del suavizado sobre el ángulo mínimo, el máximo y el ROM (sin suavizar vs suavizado).
Uso: python efecto_filtro.py --landmarks X --resumen Y --salida Z"""
import argparse, numpy as np, pandas as pd
from pathlib import Path
from scipy.signal import savgol_filter
from indicadores import ARTICULACIONES, tabla_ancha, serie_angulo, suavizar, VIS_MIN, MAX_HUECO

def sg(x, fps, seg):
    s = pd.Series(x).interpolate(limit=MAX_HUECO, limit_area="inside").to_numpy()
    v = int(round(fps*seg)) | 1
    if v < 5: return s
    out = s.copy(); idx = np.flatnonzero(~np.isnan(s))
    for tr in np.split(idx, np.flatnonzero(np.diff(idx) > 1)+1):
        if len(tr) > v: out[tr] = np.clip(savgol_filter(s[tr], v, 3), 0, 180)
    return out

def analizar(landmarks, resumen):
    """Un renglón por clip, articulación y lado confiable (>= 70 % de cuadros válidos)."""
    df = pd.read_csv(landmarks); res = pd.read_csv(resumen)
    for t in (df, res):
        for c in t.select_dtypes(include=["object","string"]).columns: t[c] = t[c].astype(str).str.strip()
    fps_de = {(r.video_id, int(r.segmento)): float(r.fps) for r in res.itertuples()}
    filas = []
    for (vid, seg), g in df.groupby(["video_id","segmento"]):
        fps = fps_de[(vid,int(seg))]; w = tabla_ancha(g)
        for art, lados in ARTICULACIONES.items():
            for lado, pts in lados.items():
                ang, val = serie_angulo(w, pts)
                if val.mean() < 0.7 or np.isfinite(ang).sum() < 20: continue
                crudo = ang[np.isfinite(ang)]
                f = dict(video_id=vid, segmento=int(seg), articulacion=art, lado=lado, fps=fps, n_validos=len(crudo),
                         min_crudo=crudo.min(), max_crudo=crudo.max(), rom_crudo=np.ptp(crudo),
                         p5_crudo=np.percentile(crudo,5), p95_crudo=np.percentile(crudo,95))
                for nombre, seg_s in (("0.15",0.15),("0.3",0.3),("0.5",0.5)):
                    s = sg(ang, fps, seg_s); s = s[np.isfinite(s)]
                    f[f"min_sg{nombre}"]=s.min(); f[f"max_sg{nombre}"]=s.max(); f[f"rom_sg{nombre}"]=np.ptp(s)
                filas.append(f)
    r = pd.DataFrame(filas)
    r["d_rom"] = r["rom_sg0.3"] - r.rom_crudo
    r["d_min"] = r["min_sg0.3"] - r.min_crudo
    r["d_max"] = r["max_sg0.3"] - r.max_crudo
    return r


def resumir(r):
    """Tabla por articulación: ROM sin suavizar / suavizado (0,3 s) y sensibilidad a la ventana."""
    g = r.groupby("articulacion")
    return pd.DataFrame({
        "n": g.size(),
        "min_crudo_med": g.min_crudo.median(), "min_suav_med": g["min_sg0.3"].median(),
        "rom_crudo_med": g.rom_crudo.median(), "rom_suav_med": g["rom_sg0.3"].median(),
        "dif_rom_mediana": g.d_rom.median(), "dif_rom_media": g.d_rom.mean(),
        "n_dif_mayor_10": g.d_rom.apply(lambda x: int((x.abs() > 10).sum())),
        "rom_ventana_0.15s": g["rom_sg0.15"].median(), "rom_ventana_0.5s": g["rom_sg0.5"].median(),
    }).round(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks", required=True); ap.add_argument("--resumen", required=True); ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    r = analizar(a.landmarks, a.resumen)
    out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "efecto_filtro_por_clip.csv", index=False)
    t = resumir(r); t.to_csv(out / "efecto_filtro_resumen.csv"); print(t.to_string())


if __name__ == "__main__":
    main()
