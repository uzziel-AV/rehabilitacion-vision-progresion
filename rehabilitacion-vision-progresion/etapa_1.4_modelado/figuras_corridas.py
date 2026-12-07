"""Figuras de las corridas adicionales de la 1.4 (A, B, C, D). Uso: python figuras_corridas.py --salida salida_corridas"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument("--salida", default="salida_corridas"); a = ap.parse_args()
o = Path(a.salida)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "figure.dpi": 130})
R = pd.read_csv(o / "ABD_montecarlo_configuraciones.csv")
corto = {R.configuracion.unique()[0]: "Ruido gaussiano\n(1.4)", R.configuracion.unique()[1]: "Simetría con\nruido medido",
         R.configuracion.unique()[2]: "Fallas 8 %", R.configuracion.unique()[3]: "Fallas 15 %"}
# Fig 6: simetría con ruido medido y fallas
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for A, j in zip(ax, ["hombro", "codo"]):
    d = R[(R.articulacion == j) & (R.escenario == "mejora_lineal")].set_index("configuracion").loc[list(corto)]
    x = np.arange(len(d))
    A.bar(x - .2, d["OLS: % pend. signif."], .38, color="#d95f02", label="ROM, pendiente p < 0,05")
    A.bar(x + .2, d["simetria OLS: % pend. signif."], .38, color="#7570b3", label="Simetría, pendiente p < 0,05")
    A.set_xticks(x); A.set_xticklabels([corto[c] for c in d.index], fontsize=8); A.set_title(j.capitalize()); A.set_ylim(0, 110)
ax[0].set_ylabel("% de pacientes con mejora detectada (mejora lineal)"); ax[0].legend(fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig(o / "fig6_simetria_y_fallas.png"); plt.close(fig)
# Fig 7: OLS vs Theil-Sen con fallas
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for A, j in zip(ax, ["hombro", "codo"]):
    d = R[(R.articulacion == j) & (R.escenario == "mejora_lineal")].set_index("configuracion").loc[list(corto)]
    x = np.arange(len(d))
    A.bar(x - .2, d["OLS: error abs"], .38, color="#4575b4", label="Mínimos cuadrados"); A.bar(x + .2, d["Theil-Sen: error abs"], .38, color="#1b7837", label="Theil–Sen")
    A.set_xticks(x); A.set_xticklabels([corto[c] for c in d.index], fontsize=8); A.set_title(j.capitalize()); A.set_ylabel("Error absoluto de la pendiente (°/sesión)")
ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(o / "fig7_ols_vs_theilsen.png"); plt.close(fig)
# Fig 8: criterio doble por escenario (config con fallas 8 %)
c = R.configuracion.unique()[2]
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
esc = ["mejora_lineal", "mejora_meseta", "sin_cambio", "retroceso"]; nom = ["Mejora\nlineal", "Mejora\ncon meseta", "Sin\ncambio", "Retroceso"]
for A, j in zip(ax, ["hombro", "codo"]):
    d = R[(R.articulacion == j) & (R.configuracion == c)].set_index("escenario").loc[esc]
    x = np.arange(4)
    A.bar(x, d["OLS: % confirmado (pend.+MDC)"], .6, color="#1b7837", label="Confirmado (pendiente + MDC)")
    A.bar(x, d["OLS: % solo alerta"], .6, bottom=d["OLS: % confirmado (pend.+MDC)"], color="#fdae61", label="Solo alerta (pendiente)")
    A.set_xticks(x); A.set_xticklabels(nom, fontsize=9); A.set_title(j.capitalize()); A.set_ylim(0, 105)
ax[0].set_ylabel("% de pacientes marcados"); ax[0].legend(fontsize=8, loc="upper center")
fig.tight_layout(); fig.savefig(o / "fig8_criterio_doble.png"); plt.close(fig)
# Fig 9: exponencial
d = pd.read_csv(o / "C_ajustes_exponencial.csv")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for j, col in zip(["hombro", "codo"], ["#1b7837", "#762a83"]):
    g = d[d.articulacion == j]; ax[0].hist(g.tau.clip(upper=15), bins=30, alpha=.5, color=col, label=j.capitalize())
ax[0].axvline(d.tau_verd.iloc[0], color="k", ls="--", lw=1, label="τ programado"); ax[0].set_xlabel("τ estimado (sesiones; truncado en 15)"); ax[0].legend(fontsize=8)
ax[1].boxplot([d[d.articulacion == j].mejora_pct for j in ["hombro", "codo"]], tick_labels=["Hombro", "Codo"]); ax[1].set_ylabel("Mejora estimada con la curva exponencial (%)")
fig.tight_layout(); fig.savefig(o / "fig9_curva_exponencial.png"); plt.close(fig)
print("figuras ok")
