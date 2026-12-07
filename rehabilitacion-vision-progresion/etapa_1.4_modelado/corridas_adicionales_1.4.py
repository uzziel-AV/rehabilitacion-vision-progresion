"""
Sub-etapa 1.4, corridas adicionales pedidas en la revisión del 30 de noviembre de 2026.

  A. Simetría con el ruido medido en la 1.3 (simetria_por_clip.csv).
  B. Fallas de seguimiento en el ruido (caídas puntuales como P008-hombro y P001-rodilla) y pendiente robusta (Theil–Sen).
  C. Curva exponencial con meseta, con su parámetro de tiempo (tau) y % de mejora; comparación con recta y cuadrática.
  D. Criterio doble: pendiente = alerta temprana, cambio mayor que el MDC = confirmación.
  E. σ y MDC por articulación (opcional).

Reutiliza modelar_progresion.py (misma carpeta). No necesita datos de NTU: usa base_real_por_persona.csv,
parametros_simulacion.csv, validacion_manual.csv y simetria_por_clip.csv (todos agregados, ya entregados).

Uso:  python corridas_adicionales_1.4.py --entrada in --salida salida_corridas --repeticiones 500
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit

import modelar_progresion as M

warnings.filterwarnings("ignore")
ART = M.ARTICULACIONES
ESC = M.ESCENARIOS


# ------------------------------------------------------------------ ruido medido en la 1.3
def ruidos_medidos(carpeta):
    c = Path(carpeta)
    err = M.error_rom_manual(c / "validacion_manual.csv").reset_index()
    err.columns = ["video_id", "articulacion", "lado", "err"]
    mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
    r = dict(sigma_comun=mad(err.err), sd_comun=err.err.std(ddof=1), n_comun=len(err))
    r["sigma_art"] = {j: mad(g.err) for j, g in err.groupby("articulacion")}
    r["sd_art"] = {j: g.err.std(ddof=1) for j, g in err.groupby("articulacion")}
    r["n_art"] = {j: len(g) for j, g in err.groupby("articulacion")}
    # errores de ROM frente a la medición manual con |error| grande: son las fallas de seguimiento observadas
    r["fallas_obs"] = int((err.err.abs() > 3 * r["sigma_comun"]).sum())
    s = pd.read_csv(Path(c) / "simetria_por_clip.csv")
    s = s[s[["rom_izq", "rom_der"]].max(axis=1) >= 10]              # misma regla de la 1.3 (ROM mínimo de 10°)
    d = s.sim_pipeline_cuadros - s.sim
    r["sim_n"] = len(d); r["sim_sesgo"] = d.mean(); r["sim_sd"] = d.std(ddof=1)
    return r, err


# ------------------------------------------------------------------ simulación con las opciones nuevas
def simular2(base, par, escenario, n=12, deficit=0.30, rng=None, sigma=None, p_falla=0.0, mag_falla=(25, 60),
             sim_sd_total=None):
    """Como M.simular, pero: sigma por articulación (dict), fallas de seguimiento en el lado afectado con probabilidad
    p_falla por sesión (el ROM observado baja entre mag_falla grados) y ruido de simetría adicional hasta alcanzar sim_sd_total."""
    rng = rng or np.random.default_rng(0)
    filas, t = [], np.arange(1, n + 1)
    for j in ART:
        p = par[par.articulacion == j].iloc[0]
        sg = (sigma or {}).get(j, p.sigma_rom)
        for _, b in base[base.articulacion == j].iterrows():
            f0 = 1 - deficit * rng.uniform(0.8, 1.2)
            recup = rng.uniform(0.6, 1.0)
            lado = rng.choice(["izq", "der"])
            f = M.fraccion_verdadera(escenario, t, n, f0, recup)
            m = b.rom_completo
            rv = np.clip(m * f, 0, 180)
            sv = np.full(n, min(m, 180.0))
            ra = rv + rng.normal(0, sg, n)
            rs = sv + rng.normal(0, sg, n)
            falla = rng.random(n) < p_falla
            ra = np.where(falla, ra - rng.uniform(*mag_falla, n), ra)
            ra, rs = np.clip(ra, 0, 180), np.clip(rs, 0, 180)
            sim = 100 * np.minimum(ra, rs) / np.maximum(ra, rs)
            simv = 100 * np.minimum(rv, sv) / np.maximum(rv, sv)
            if sim_sd_total is not None:   # completa hasta el ruido de simetría medido (no suma dos veces el del ROM)
                extra = rng.normal(0, 1.0, n)
                base_sd = 100 * (sg * np.sqrt(2)) / (2 * m)      # aprox. de la contribución del ROM
                add = np.sqrt(max(sim_sd_total ** 2 - base_sd ** 2, 0))
                sim = np.clip(sim + add * extra, 0, 100)
            vel_v = b.vel_ref * rv / m
            vel_o = vel_v * np.exp(rng.normal(0, p.sigma_log_vel, n))
            for i in range(n):
                filas.append(dict(escenario=escenario, articulacion=j, persona=b.persona, lado_afectado=lado,
                                  sesion=int(t[i]), rom=ra[i], rom_verdadero=rv[i], simetria=sim[i],
                                  simetria_verdadera=simv[i], vel_p95=vel_o[i], vel_p95_verdadera=vel_v[i],
                                  falla=bool(falla[i])))
    return pd.DataFrame(filas)


# ------------------------------------------------------------------ resumen por paciente (OLS, Theil–Sen, criterio doble)
def resumen2(g, col, mdc, k=3):
    g = g.sort_values("sesion")
    x, y = g.sesion.values, g[col].values
    ols = stats.linregress(x, y)
    ts = stats.theilslopes(y, x)
    tau_p = stats.kendalltau(x, y).pvalue                       # prueba de tendencia asociada a Theil–Sen (Mann–Kendall)
    ini, fin = np.median(y[:k]), np.median(y[-k:])             # medianas: no las arrastra una caída puntual
    ini_m, fin_m = y[:k].mean(), y[-k:].mean()
    cambio, cambio_m = fin - ini, fin_m - ini_m
    return dict(p_ols=ols.pvalue, pend_ols=ols.slope, pend_ts=ts[0], p_ts=tau_p,
                cambio_mean=cambio_m, cambio_med=cambio,
                mdc_mean=abs(cambio_m) > mdc if mdc else np.nan, mdc_med=abs(cambio) > mdc if mdc else np.nan)


def clasificar(r, p_mdc="mdc_mean", p_pend="p_ols", s_pend="pend_ols", s_cambio="cambio_mean"):
    """Criterio doble: la pendiente (p < 0,05) da la alerta temprana y el cambio mayor que el MDC la confirma."""
    if r[p_pend] < 0.05:
        sentido = "mejora" if r[s_pend] > 0 else "retroceso"
        return sentido + (" confirmado" if r[p_mdc] else " (alerta)")
    if r[p_mdc]:
        return ("mejora" if r[s_cambio] > 0 else "retroceso") + " (solo MDC)"
    return "sin cambio"


def montecarlo2(base, par, n_rep, n_ses=12, sigma=None, p_falla=0.0, sim_sd_total=None, semilla=1, escenarios=ESC):
    rng = np.random.default_rng(semilla)
    filas = []
    for esc in escenarios:
        for r in range(n_rep):
            s = simular2(base, par, esc, n_ses, 0.30, rng, sigma, p_falla, sim_sd_total=sim_sd_total)
            for j in ART:
                mdc = float(par[par.articulacion == j].mdc95.iloc[0]) if sigma is None else \
                    1.96 * np.sqrt(2) * sigma[j]
                for per, g in s[s.articulacion == j].groupby("persona"):
                    v = g.sort_values("sesion")
                    pend_v = np.polyfit(v.sesion, v.rom_verdadero, 1)[0]
                    rr = resumen2(g, "rom", mdc)
                    rs = resumen2(g, "simetria", None)
                    filas.append(dict(escenario=esc, rep=r, articulacion=j, persona=per, pend_verd=pend_v,
                                      clase_ols=clasificar(rr), clase_ts=clasificar(rr, "mdc_med", "p_ts", "pend_ts", "cambio_med"),
                                      **{k: rr[k] for k in ("pend_ols", "pend_ts", "p_ols", "p_ts", "mdc_mean", "mdc_med")},
                                      sim_pend=rs["pend_ols"], sim_p=rs["p_ols"], sim_pend_ts=rs["pend_ts"], sim_p_ts=rs["p_ts"]))
    return pd.DataFrame(filas)


def resumir(mc, sufijo=""):
    filas = []
    for (esc, j), g in mc.groupby(["escenario", "articulacion"]):
        d = dict(escenario=esc, articulacion=j)
        for nombre, pend, p, mdc, clase in (("OLS", "pend_ols", "p_ols", "mdc_mean", "clase_ols"),
                                            ("Theil-Sen", "pend_ts", "p_ts", "mdc_med", "clase_ts")):
            e = g[pend] - g.pend_verd
            d[f"{nombre}: sesgo"] = e.mean(); d[f"{nombre}: error abs"] = e.abs().mean()
            d[f"{nombre}: % pend. signif."] = 100 * (g[p] < 0.05).mean()
            d[f"{nombre}: % supera MDC"] = 100 * g[mdc].mean()
            d[f"{nombre}: % alerta o confirmado"] = 100 * g[clase].str.contains("mejora|retroceso").mean()
            d[f"{nombre}: % confirmado (pend.+MDC)"] = 100 * g[clase].str.contains("confirmado").mean()
            d[f"{nombre}: % solo alerta"] = 100 * g[clase].str.contains("alerta").mean()
        d["simetria OLS: % pend. signif."] = 100 * (g.sim_p < 0.05).mean()
        d["simetria Theil-Sen: % pend. signif."] = 100 * (g.sim_p_ts < 0.05).mean()
        filas.append(d)
    return pd.DataFrame(filas).round(2)


# ------------------------------------------------------------------ curva exponencial con meseta
def exp_meseta(t, a, b, tau):
    return a + b * (1 - np.exp(-(t - 1) / tau))


def ajustar_exp(g, col="rom"):
    g = g.sort_values("sesion")
    t, y = g.sesion.values.astype(float), g[col].values
    out = dict(ok=False)
    try:
        p0 = [y[:3].mean(), max(y[-3:].mean() - y[:3].mean(), 1), 3.0]
        popt, _ = curve_fit(exp_meseta, t, y, p0=p0, bounds=([-np.inf, -np.inf, 0.3], [np.inf, np.inf, 40.0]), maxfev=5000)
        res = y - exp_meseta(t, *popt); n = len(y)
        aic = n * np.log(max((res ** 2).mean(), 1e-9)) + 2 * 3
        lin = np.polyfit(t, y, 1); rl = y - np.polyval(lin, t); aic_l = n * np.log((rl ** 2).mean()) + 2 * 2
        cuad = np.polyfit(t, y, 2); rc = y - np.polyval(cuad, t); aic_c = n * np.log((rc ** 2).mean()) + 2 * 3
        a, b, tau = popt
        out = dict(ok=True, a=a, b=b, tau=tau, meseta=a + b, mejora_pct=100 * b / a if a else np.nan,
                   aic_exp=aic, aic_lin=aic_l, aic_cuad=aic_c)
    except Exception:
        pass
    return out


def corrida_exponencial(base, par, n_rep, n_ses=12, semilla=3):
    rng = np.random.default_rng(semilla)
    tau_verd = 0.3 * (n_ses - 1)       # en fraccion_verdadera: 1 - exp(-u/0.3), u = (t-1)/(n-1)  ->  tau = 0.3·(n-1) sesiones
    filas = []
    for r in range(n_rep):
        s = simular2(base, par, "mejora_meseta", n_ses, 0.30, rng)
        for j in ART:
            for per, g in s[s.articulacion == j].groupby("persona"):
                e = ajustar_exp(g)
                if e["ok"]:
                    v = g.sort_values("sesion")
                    filas.append(dict(rep=r, articulacion=j, persona=per, tau_verd=tau_verd,
                                      cambio_verd=v.rom_verdadero.iloc[-1] - v.rom_verdadero.iloc[0], **e))
    d = pd.DataFrame(filas)
    d["tau_en_limite"] = d.tau >= 39.9
    return d


def resumir_exp(d):
    filas = []
    for j, g in d.groupby("articulacion"):
        filas.append(dict(articulacion=j, n_ajustes=len(g), tau_verdadero=g.tau_verd.iloc[0],
                          tau_mediana=g.tau.median(), tau_p25=g.tau.quantile(.25), tau_p75=g.tau.quantile(.75),
                          pct_tau_en_limite=100 * g.tau_en_limite.mean(),
                          mejora_pct_exp_mediana=g.mejora_pct.median(),
                          pct_gana_exp_a_recta=100 * (g.aic_exp < g.aic_lin).mean(),
                          pct_gana_exp_a_cuadratica=100 * (g.aic_exp < g.aic_cuad).mean(),
                          pct_gana_cuad_a_recta=100 * (g.aic_cuad < g.aic_lin).mean()))
    return pd.DataFrame(filas).round(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--entrada", default="in"); ap.add_argument("--salida", default="salida_corridas")
    ap.add_argument("--repeticiones", type=int, default=500); ap.add_argument("--semilla", type=int, default=2026)
    a = ap.parse_args()
    out = Path(a.salida); out.mkdir(parents=True, exist_ok=True)
    base = pd.read_csv(Path(a.entrada) / "base_real_por_persona.csv")
    par = pd.read_csv(Path(a.entrada) / "parametros_simulacion.csv")
    rm, err = ruidos_medidos(a.entrada)
    n = a.repeticiones

    # E. sigma y MDC por articulación
    e = pd.DataFrame([dict(articulacion=j, n_pares=rm["n_art"][j], sigma_mad=rm["sigma_art"][j], de=rm["sd_art"][j],
                           mdc95=1.96 * np.sqrt(2) * rm["sigma_art"][j]) for j in ART]
                     + [dict(articulacion="comun (usado en la 1.4)", n_pares=rm["n_comun"], sigma_mad=rm["sigma_comun"],
                             de=rm["sd_comun"], mdc95=1.96 * np.sqrt(2) * rm["sigma_comun"])]).round(2)
    e.to_csv(out / "E_sigma_mdc_por_articulacion.csv", index=False); print(e)
    pd.DataFrame([dict(sim_n=rm["sim_n"], sesgo_pp=rm["sim_sesgo"], sd_pp=rm["sim_sd"], fallas_obs_de_12=rm["fallas_obs"])]
                 ).round(2).to_csv(out / "A_ruido_simetria_medido.csv", index=False)

    # A/B/D: cuatro configuraciones de ruido
    conf = {"base (ruido gaussiano, como en la 1.4)": dict(),
            "A: simetría con ruido medido": dict(sim_sd_total=rm["sim_sd"]),
            "B: con fallas de seguimiento (8 % de las sesiones)": dict(p_falla=0.08, sim_sd_total=rm["sim_sd"]),
            "B2: fallas 15 % de las sesiones": dict(p_falla=0.15, sim_sd_total=rm["sim_sd"])}
    res = []
    for nombre, kw in conf.items():
        print(nombre, flush=True)
        mc = montecarlo2(base, par, n, semilla=a.semilla, **kw)
        r = resumir(mc); r.insert(0, "configuracion", nombre); res.append(r)
    R = pd.concat(res); R.to_csv(out / "ABD_montecarlo_configuraciones.csv", index=False)

    # E: σ por articulación
    mc = montecarlo2(base, par, n, sigma=rm["sigma_art"], semilla=a.semilla, sim_sd_total=rm["sim_sd"])
    r = resumir(mc); r.insert(0, "configuracion", "E: σ por articulación (hombro y codo)"); r.to_csv(out / "E_montecarlo_sigma_por_articulacion.csv", index=False)

    # C: exponencial
    d = corrida_exponencial(base, par, min(n, 200))
    d.to_csv(out / "C_ajustes_exponencial.csv", index=False)
    c = resumir_exp(d); c.to_csv(out / "C_resumen_exponencial.csv", index=False); print(c)

    # una réplica ilustrativa con fallas, para figuras
    rng = np.random.default_rng(a.semilla)
    s = pd.concat([simular2(base, par, esc, 12, 0.30, rng, None, 0.08, sim_sd_total=rm["sim_sd"]) for esc in ESC], ignore_index=True)
    s.to_csv(out / "sesiones_simuladas_con_fallas.csv", index=False)
    print("Listo.")


if __name__ == "__main__":
    main()
