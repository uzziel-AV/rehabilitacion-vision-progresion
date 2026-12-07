"""
Sub-etapa 1.4: simulación de sesiones y modelado de la progresión temporal.

Parte de los indicadores de la 1.3 (hombro y codo, acción A022 «brazos arriba», cámara C002 de NTU RGB+D,
8 personas × 2 repeticiones) y simula una rehabilitación de N sesiones:

  * ROM «completo» de cada persona = el que muestran sus clips reales (promedio de lados confiables y repeticiones).
  * Un lado parte con un déficit (por defecto 30 %) y evoluciona según un escenario con verdad conocida:
    mejora lineal, mejora con meseta, sin cambio o retroceso. El otro lado no cambia.
  * El ruido de cada sesión sale de los datos: desviación de ROM entre las dos repeticiones reales de cada persona.
  * La velocidad angular (p95) se escala con el ROM; la simetría se calcula con los dos ROM observados.

Se ajusta, por indicador y escenario, (a) una recta por persona (pendiente, % de mejora, cambio frente al MDC),
(b) un modelo lineal mixto (pendiente poblacional con intercepto y pendiente aleatorios por persona) y
(c) una evaluación Monte Carlo del método (sesgo de la pendiente, detección, falsas alarmas, número de sesiones).

Uso (desde la carpeta del proyecto):
  python modelar_progresion.py --segmento salida_ntu/indicadores_por_segmento.csv \
      --por-frame salida_ntu/indicadores_por_frame.csv --salida salida_progresion
Requiere pandas, numpy, scipy, matplotlib y statsmodels (pip install statsmodels).
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

ACCION = "A022"
CAMARA = "C002"
ARTICULACIONES = ["hombro", "codo"]
ESCENARIOS = ["mejora_lineal", "mejora_meseta", "sin_cambio", "retroceso"]
NOMBRES_ESC = {"mejora_lineal": "Mejora lineal", "mejora_meseta": "Mejora con meseta",
               "sin_cambio": "Sin cambio", "retroceso": "Retroceso"}
INDICADORES = ["rom", "simetria", "vel_p95"]
NOMBRES_IND = {"rom": "ROM del lado afectado (°)", "simetria": "Simetría del ROM (%)",
               "vel_p95": "Velocidad angular p95 del lado afectado (°/s)"}


# ----------------------------------------------------------------------------------------------
# 1. Datos reales que anclan la simulación
# ----------------------------------------------------------------------------------------------
def cargar_base(f_seg, f_frame):
    """Una fila por persona y articulación: ROM completo, velocidad p95 de referencia y ruido entre repeticiones."""
    seg = pd.read_csv(f_seg)
    seg["accion"] = seg.video_id.str.extract(r"(A\d+)")[0]
    seg["camara"] = seg.video_id.str.extract(r"(C\d+)")[0]
    seg["persona"] = seg.video_id.str.extract(r"(P\d+)")[0]
    seg["rep"] = seg.video_id.str.extract(r"(R\d+)")[0]
    seg = seg[(seg.accion == ACCION) & (seg.camara == CAMARA) & seg.articulacion.isin(ARTICULACIONES)]

    fr = pd.read_csv(f_frame, usecols=["video_id", "articulacion", "lado", "vel_grados_s", "valido"])
    fr = fr[fr.valido & fr.articulacion.isin(ARTICULACIONES)]
    vel = (fr.assign(a=fr.vel_grados_s.abs()).groupby(["video_id", "articulacion", "lado"]).a
           .quantile(0.95).rename("vel_p95").reset_index())

    filas = []
    for _, r in seg.iterrows():
        for lado, col in (("izq", "rom_izq"), ("der", "rom_der")):
            if pd.notna(r[col]):
                filas.append(dict(video_id=r.video_id, persona=r.persona, rep=r.rep, articulacion=r.articulacion,
                                  lado=lado, rom=r[col]))
    d = pd.DataFrame(filas).merge(vel, on=["video_id", "articulacion", "lado"], how="left")
    return d


def error_rom_manual(f_manual):
    """Error del ROM del pipeline frente a la medición manual (hombro y codo), de la validación de la 1.3.
    ROM = ángulo en el cuadro de máximo − ángulo en el cuadro de mínimo; manual = promedio de las dos rondas."""
    a = pd.read_csv(f_manual)
    a = a[a.articulacion.isin(ARTICULACIONES)].copy()
    a["manual"] = (a.manual_1 + a.manual_2) / 2
    p = a.pivot_table(index=["video_id", "articulacion", "lado"], columns="cuadro", values=["pipeline", "manual"])
    err = ((p["pipeline"]["max"] - p["pipeline"]["min"]) - (p["manual"]["max"] - p["manual"]["min"])).dropna()
    return err


def parametros(d, f_manual=None, umbral_plausible=0.6):
    """ROM completo por persona/articulación, ruido y MDC.

    Se descartan los lados cuyo ROM es menor que `umbral_plausible` × el mayor ROM de esa persona y articulación
    (lado tapado o persona de perfil en la repetición; ver 1.2 y 1.3). El ruido de medición del ROM sale del error
    del pipeline frente a la medición manual (1.3); si no hay archivo, de la diferencia entre repeticiones.
    """
    d = d.copy()
    mx = d.groupby(["persona", "articulacion"]).rom.transform("max")
    d["plausible"] = d.rom >= umbral_plausible * mx
    k = d[d.plausible]
    base = k.groupby(["persona", "articulacion"]).agg(rom_completo=("rom", "mean"), vel_ref=("vel_p95", "mean"),
                                                      n_medidas=("rom", "size")).reset_index()
    base["n_descartadas"] = base.set_index(["persona", "articulacion"]).index.map(
        d.groupby(["persona", "articulacion"]).size() - k.groupby(["persona", "articulacion"]).size())

    if f_manual is not None and Path(f_manual).exists():
        err = error_rom_manual(f_manual)
        sigma = float(1.4826 * np.median(np.abs(err - err.median())))      # DE robusta (MAD)
        sd_emp = float(err.std(ddof=1))
        fuente = f"error del ROM frente a la medición manual (n = {len(err)})"
    else:
        w = k.pivot_table(index=["persona", "lado", "articulacion"], columns="rep", values="rom")
        dif = (w["R001"] - w["R002"]).dropna()
        sigma = float(dif.std(ddof=1) / np.sqrt(2)); sd_emp = sigma
        fuente = f"diferencia entre repeticiones (n = {len(dif)})"

    par = []
    for j in ARTICULACIONES:
        x = k[k.articulacion == j]
        w = x.pivot_table(index=["persona", "lado"], columns="rep", values="vel_p95")
        dv = (np.log(w["R001"]) - np.log(w["R002"])).dropna()
        par.append(dict(articulacion=j, rom_completo_medio=float(base[base.articulacion == j].rom_completo.mean()),
                        sigma_rom=sigma, sd_empirica_error=sd_emp, mdc95=1.96 * np.sqrt(2) * sigma,
                        n_pares_vel=len(dv), sigma_log_vel=float(dv.std(ddof=1) / np.sqrt(2)) if len(dv) > 2 else np.nan,
                        lados_descartados=int((~d[d.articulacion == j].plausible).sum()),
                        lados_totales=int((d.articulacion == j).sum()), fuente_ruido=fuente))
    return base, pd.DataFrame(par)


# ----------------------------------------------------------------------------------------------
# 2. Simulación
# ----------------------------------------------------------------------------------------------
def fraccion_verdadera(escenario, t, n, f0, recup):
    """Fracción del ROM completo que tiene el lado afectado en la sesión t (1..n)."""
    u = (t - 1) / (n - 1)
    if escenario == "mejora_lineal":
        return f0 + (1 - f0) * recup * u
    if escenario == "mejora_meseta":
        tau = 0.3
        return f0 + (1 - f0) * recup * (1 - np.exp(-u / tau)) / (1 - np.exp(-1 / tau))
    if escenario == "sin_cambio":
        return np.full_like(u, f0, dtype=float)
    if escenario == "retroceso":
        return f0 - 0.15 * u
    raise ValueError(escenario)


def simular(base, par, escenario, n=12, deficit=0.30, rng=None, ruido=1.0):
    """Devuelve un DataFrame con las sesiones simuladas de todas las personas (verdad y observación)."""
    rng = rng or np.random.default_rng(0)
    filas = []
    t = np.arange(1, n + 1)
    for j in ARTICULACIONES:
        p = par[par.articulacion == j].iloc[0]
        for _, b in base[base.articulacion == j].iterrows():
            f0 = 1 - deficit * rng.uniform(0.8, 1.2)          # déficit inicial con variación entre personas
            recup = rng.uniform(0.6, 1.0)                     # fracción del déficit que cada persona recupera
            lado_af = rng.choice(["izq", "der"])
            f = fraccion_verdadera(escenario, t, n, f0, recup)
            m = b.rom_completo
            rom_af_v = np.clip(m * f, 0, 180)
            rom_sano_v = np.full(n, min(m, 180.0))
            e_af = rng.normal(0, p.sigma_rom * ruido, n)
            e_sa = rng.normal(0, p.sigma_rom * ruido, n)
            rom_af = np.clip(rom_af_v + e_af, 0, 180)
            rom_sa = np.clip(rom_sano_v + e_sa, 0, 180)
            vel_v = b.vel_ref * rom_af_v / m
            vel_o = vel_v * np.exp(rng.normal(0, p.sigma_log_vel * ruido, n))
            sim = 100 * np.minimum(rom_af, rom_sa) / np.maximum(rom_af, rom_sa)
            sim_v = 100 * np.minimum(rom_af_v, rom_sano_v) / np.maximum(rom_af_v, rom_sano_v)
            for i in range(n):
                filas.append(dict(escenario=escenario, articulacion=j, persona=b.persona, lado_afectado=lado_af,
                                  sesion=int(t[i]), rom=rom_af[i], rom_verdadero=rom_af_v[i],
                                  simetria=sim[i], simetria_verdadera=sim_v[i],
                                  vel_p95=vel_o[i], vel_p95_verdadera=vel_v[i]))
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------------------------
# 3. Resumen de la progresión
# ----------------------------------------------------------------------------------------------
def resumen_paciente(g, col, mdc, k=3):
    """Pendiente por sesión, % de mejora (últimas k vs primeras k sesiones), cambio frente al MDC."""
    g = g.sort_values("sesion")
    x, y = g.sesion.values, g[col].values
    lr = stats.linregress(x, y)
    ini, fin = y[:k].mean(), y[-k:].mean()
    cambio = fin - ini
    return dict(pendiente=lr.slope, p_pendiente=lr.pvalue, r2=lr.rvalue ** 2, inicio=ini, final=fin,
                cambio=cambio, mejora_pct=100 * cambio / ini if ini else np.nan,
                supera_mdc=bool(abs(cambio) > mdc) if mdc is not None else np.nan,
                sentido=("mejora" if cambio > 0 else "retroceso") if (mdc is not None and abs(cambio) > mdc) else "sin cambio")


def modelo_mixto(df, col):
    """Modelo lineal mixto: col ~ sesion con intercepto y pendiente aleatorios por persona. Devuelve dict.

    Para que converja con pocas personas: la sesión se centra y estandariza, el indicador se divide por su
    desviación estándar y se prueban varios optimizadores en orden (lbfgs, bfgs, powell, nm). La pendiente y
    su intervalo se devuelven en las unidades originales (indicador por sesión). Si ningún optimizador converge
    se usa el modelo solo con intercepto aleatorio. 'limite' indica que la variación aleatoria de la pendiente
    quedó casi en cero (frontera del espacio de parámetros): el modelo converge, pero esa variación no se puede estimar
    bien con 8 personas."""
    import statsmodels.formula.api as smf
    d = df.rename(columns={col: "y"}).copy()
    out = dict(pendiente=np.nan, ic_inf=np.nan, ic_sup=np.nan, p=np.nan, sd_pend_aleat=np.nan, convergio=False,
               limite=False, optimizador="")
    ds = d.sesion.std()
    d["t"] = (d.sesion - d.sesion.mean()) / ds
    sy = d.y.std() or 1.0
    d["z"] = d.y / sy
    esc = sy / ds          # de unidades estandarizadas a indicador por sesión
    for opt in ("lbfgs", "bfgs", "powell", "nm"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = smf.mixedlm("z ~ t", d, groups=d["persona"], re_formula="~t").fit(reml=True, method=opt, maxiter=2000)
            if not m.converged:
                continue
            ci = m.conf_int().loc["t"]
            sd_p = float(np.sqrt(max(m.cov_re.loc["t", "t"], 0)))
            out.update(pendiente=m.fe_params["t"] * esc, ic_inf=ci[0] * esc, ic_sup=ci[1] * esc, p=m.pvalues["t"],
                       sd_pend_aleat=sd_p * esc, convergio=True, limite=bool(sd_p < 0.05), optimizador=opt)
            return out
        except Exception:
            continue
    try:   # respaldo: solo intercepto aleatorio
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = smf.mixedlm("y ~ sesion", df.rename(columns={col: "y"}), groups=df["persona"]).fit(reml=True)
        ci = m.conf_int().loc["sesion"]
        out.update(pendiente=m.fe_params["sesion"], ic_inf=ci[0], ic_sup=ci[1], p=m.pvalues["sesion"],
                   convergio=bool(m.converged), optimizador="solo intercepto aleatorio")
    except Exception:
        pass
    return out


def comparar_forma(df, col):
    """AIC (ML) del modelo lineal frente al cuadrático, con intercepto aleatorio por persona."""
    import statsmodels.formula.api as smf
    d = df.rename(columns={col: "y"}).copy()
    d["s"] = (d.sesion - d.sesion.mean()) / d.sesion.std()
    res = {}
    for nombre, f in (("lineal", "y ~ s"), ("cuadratico", "y ~ s + I(s**2)")):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res[nombre] = smf.mixedlm(f, d, groups=d["persona"]).fit(reml=False).aic
        except Exception:
            res[nombre] = np.nan
    return res


# ----------------------------------------------------------------------------------------------
# 4. Evaluación Monte Carlo del método
# ----------------------------------------------------------------------------------------------
def montecarlo(base, par, n_rep=500, n_ses=12, deficit=0.30, semilla=1, ruido=1.0):
    """Repite la simulación y mide qué tan bien el método recupera lo programado."""
    rng = np.random.default_rng(semilla)
    filas = []
    for esc in ESCENARIOS:
        for r in range(n_rep):
            s = simular(base, par, esc, n_ses, deficit, rng, ruido)
            for j in ARTICULACIONES:
                mdc = float(par[par.articulacion == j].mdc95.iloc[0])
                for (per,), g in s[s.articulacion == j].groupby(["persona"]):
                    res = resumen_paciente(g, "rom", mdc, k=min(3, n_ses // 2))   # con menos de 6 sesiones el criterio MDC no se informa
                    v = g.sort_values("sesion")
                    pend_v = np.polyfit(v.sesion, v.rom_verdadero, 1)[0]
                    kk = min(3, n_ses // 2)
                    cambio_v = v.rom_verdadero.values[-kk:].mean() - v.rom_verdadero.values[:kk].mean()
                    filas.append(dict(escenario=esc, rep=r, articulacion=j, persona=per, pend_est=res["pendiente"],
                                      pend_verd=pend_v, p=res["p_pendiente"], supera_mdc=res["supera_mdc"],
                                      sentido=res["sentido"], cambio_est=res["cambio"], cambio_verd=cambio_v,
                                      mejora_pct_est=res["mejora_pct"]))
    mc = pd.DataFrame(filas)
    mc["signif_p05"] = mc.p < 0.05
    mc["sentido_p05"] = np.where(mc.signif_p05, np.where(mc.pend_est > 0, "mejora", "retroceso"), "sin cambio")
    return mc


def resumen_mc(mc):
    filas = []
    for (esc, j), g in mc.groupby(["escenario", "articulacion"]):
        filas.append(dict(escenario=esc, articulacion=j,
                          sesgo_pendiente=(g.pend_est - g.pend_verd).mean(),
                          error_abs_pendiente=(g.pend_est - g.pend_verd).abs().mean(),
                          pend_verdadera_media=g.pend_verd.mean(),
                          pct_supera_mdc=100 * g.supera_mdc.mean(),
                          pct_detecta_mejora_mdc=100 * (g.sentido == "mejora").mean(),
                          pct_detecta_retroceso_mdc=100 * (g.sentido == "retroceso").mean(),
                          pct_pendiente_signif=100 * g.signif_p05.mean(),
                          pct_signif_mejora=100 * (g.sentido_p05 == "mejora").mean(),
                          pct_signif_retroceso=100 * (g.sentido_p05 == "retroceso").mean(),
                          cambio_verdadero_medio=g.cambio_verd.mean()))
    return pd.DataFrame(filas)


def sensibilidad(base, par, sesiones=(4, 6, 8, 12), niveles_ruido=(0.5, 1.0, 2.0), n_rep=100, deficit=0.30):
    filas = []
    for ruido in niveles_ruido:
        for n in sesiones:
            mc = montecarlo(base, par, n_rep, n, deficit, semilla=7, ruido=ruido)
            r = resumen_mc(mc)
            for _, x in r[r.escenario.isin(["mejora_lineal", "sin_cambio"])].iterrows():
                mdc_pct = x.pct_detecta_mejora_mdc if x.escenario == "mejora_lineal" else x.pct_supera_mdc
                filas.append(dict(ruido=ruido, sesiones=n, escenario=x.escenario, articulacion=x.articulacion,
                                  # con menos de 6 sesiones no se pueden comparar «primeras 3» con «últimas 3»
                                  pct_detecta_mdc=mdc_pct if n >= 6 else np.nan,
                                  pct_signif=x.pct_signif_mejora if x.escenario == "mejora_lineal" else x.pct_pendiente_signif))
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------------------------
# 5. Figuras
# ----------------------------------------------------------------------------------------------
def figuras(sim, res_pac, res_pob, mc_res, sens, par, salida):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 130})
    col = {"mejora_lineal": "#1b7837", "mejora_meseta": "#2166ac", "sin_cambio": "#777777", "retroceso": "#b2182b"}

    # a) curvas de evolución del ROM por persona (hombro y codo, mejora lineal) + media con banda
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.2), sharex=True)
    for i, j in enumerate(ARTICULACIONES):
        for k, esc in enumerate(ESCENARIOS):
            a = ax[i, k]
            g = sim[(sim.articulacion == j) & (sim.escenario == esc)]
            for _, h in g.groupby("persona"):
                a.plot(h.sesion, h.rom, color=col[esc], alpha=0.22, lw=1)
            m = g.groupby("sesion").rom.agg(["mean", "std"])
            a.plot(m.index, m["mean"], color=col[esc], lw=2.4)
            a.fill_between(m.index, m["mean"] - m["std"], m["mean"] + m["std"], color=col[esc], alpha=0.15)
            if i == 0:
                a.set_title(NOMBRES_ESC[esc])
            if k == 0:
                a.set_ylabel(f"{j.capitalize()}: ROM (°)")
            if i == 1:
                a.set_xlabel("Sesión")
    fig.suptitle("Evolución simulada del ROM del lado afectado (líneas finas: personas; línea gruesa: media ± 1 DE)", y=0.995)
    fig.tight_layout()
    fig.savefig(Path(salida) / "fig1_curvas_evolucion_rom.png")
    plt.close(fig)

    # b) tres indicadores en mejora lineal (hombro)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for a, ind in zip(ax, INDICADORES):
        for j, c in zip(ARTICULACIONES, ["#1b7837", "#762a83"]):
            g = sim[(sim.articulacion == j) & (sim.escenario == "mejora_lineal")]
            m = g.groupby("sesion")[ind].agg(["mean", "std"])
            a.plot(m.index, m["mean"], color=c, lw=2.2, label=j.capitalize())
            a.fill_between(m.index, m["mean"] - m["std"], m["mean"] + m["std"], color=c, alpha=0.15)
            vv = g.groupby("sesion")[ind + "_verdadera" if ind != "rom" else "rom_verdadero"].mean()
            a.plot(vv.index, vv.values, color=c, ls="--", lw=1)
        a.set_title(NOMBRES_IND[ind], fontsize=10)
        a.set_xlabel("Sesión")
    ax[0].legend(title="Articulación", fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(Path(salida) / "fig2_indicadores_mejora_lineal.png")
    plt.close(fig)

    # c) pendiente estimada por persona vs verdadera (Monte Carlo ya resumido): barras de % de detección
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, j in zip(ax, ARTICULACIONES):
        r = mc_res[mc_res.articulacion == j].set_index("escenario").loc[ESCENARIOS]
        x = np.arange(len(ESCENARIOS))
        a.bar(x - 0.2, r.pct_supera_mdc, 0.38, color="#4575b4", label="Cambio mayor que el MDC")
        a.bar(x + 0.2, r.pct_pendiente_signif, 0.38, color="#d95f02", label="Pendiente significativa (p < 0,05)")
        a.set_xticks(x)
        a.set_xticklabels([NOMBRES_ESC[e] for e in ESCENARIOS], fontsize=9)
        a.set_ylim(0, 125)
        a.set_ylabel("% de pacientes marcados con cambio")
        a.set_title(j.capitalize())
    ax[0].legend(fontsize=8, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(Path(salida) / "fig4_deteccion_por_escenario.png")
    plt.close(fig)

    # d) sensibilidad: sesiones y ruido
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for a, j in zip(ax, ARTICULACIONES):
        for ruido, ls in zip(sorted(sens.ruido.unique()), ["-", "--", ":"]):
            g = sens[(sens.articulacion == j) & (sens.escenario == "mejora_lineal") & (sens.ruido == ruido)]
            a.plot(g.sesiones, g.pct_detecta_mdc, ls, color="#4575b4", marker="o", label=f"MDC, ruido ×{ruido:g}")
            a.plot(g.sesiones, g.pct_signif, ls, color="#d95f02", marker="s", label=f"p < 0,05, ruido ×{ruido:g}")
        a.set_title(j.capitalize())
        a.set_xlabel("Número de sesiones")
        a.set_xticks(sorted(sens.sesiones.unique()))
    ax[0].set_ylabel("% de pacientes con mejora detectada")
    ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(Path(salida) / "fig5_sensibilidad_sesiones_ruido.png")
    plt.close(fig)


def figura_pacientes(sim, par, salida, escenario="mejora_lineal", articulacion="hombro"):
    """Curva de evolución de 4 pacientes de ejemplo (menor, dos intermedios y mayor pendiente) con su resumen."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 130})
    g = sim[(sim.escenario == escenario) & (sim.articulacion == articulacion)]
    mdc = float(par[par.articulacion == articulacion].mdc95.iloc[0])
    res = {p: resumen_paciente(h, "rom", mdc) for p, h in g.groupby("persona")}
    orden = sorted(res, key=lambda p: res[p]["pendiente"])
    elegidos = [orden[0], orden[len(orden) // 2 - 1], orden[len(orden) // 2], orden[-1]]
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    for a, p in zip(ax, elegidos):
        h = g[g.persona == p].sort_values("sesion")
        r = res[p]
        a.axhspan(r["inicio"] - mdc, r["inicio"] + mdc, color="#999999", alpha=0.15, label="Inicio ± MDC")
        a.plot(h.sesion, h.rom_verdadero, "--", color="#555555", lw=1, label="Verdad programada")
        a.plot(h.sesion, h.rom, "o", color="#1b7837", ms=5, label="ROM medido")
        pen = np.polyfit(h.sesion, h.rom, 1)
        a.plot(h.sesion, np.polyval(pen, h.sesion), color="#1b7837", lw=2, label="Recta ajustada")
        a.set_title(f"{p}: {r['pendiente']:+.1f} °/sesión · {r['mejora_pct']:+.0f} %\n"
                    f"{'supera' if r['supera_mdc'] else 'no supera'} el MDC", fontsize=10)
        a.set_xlabel("Sesión")
    ax[0].set_ylabel("ROM del lado afectado (°)")
    ax[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(Path(salida) / "fig3_ejemplos_pacientes.png")
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
# 6. Principal
# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segmento", default="salida_ntu/indicadores_por_segmento.csv")
    ap.add_argument("--por-frame", default="salida_ntu/indicadores_por_frame.csv")
    ap.add_argument("--salida", default="salida_progresion")
    ap.add_argument("--manual-simetria", default="validacion_manual_simetria/validacion_manual.csv", help="validación manual (1.3) de la que sale el ruido de medición del ROM")
    ap.add_argument("--sesiones", type=int, default=12, help="sesiones simuladas (3 por semana durante 4 semanas)")
    ap.add_argument("--deficit", type=float, default=0.30, help="déficit inicial del lado afectado (fracción del ROM completo)")
    ap.add_argument("--repeticiones", type=int, default=500, help="réplicas Monte Carlo por escenario")
    ap.add_argument("--semilla", type=int, default=2026)
    ap.add_argument("--desde-base", default=None, help="carpeta con base_real_por_persona.csv y parametros_simulacion.csv (para repetir el modelado sin los datos de NTU)")
    a = ap.parse_args()

    out = Path(a.salida)
    out.mkdir(parents=True, exist_ok=True)
    if a.desde_base:
        base = pd.read_csv(Path(a.desde_base) / "base_real_por_persona.csv")
        par = pd.read_csv(Path(a.desde_base) / "parametros_simulacion.csv")
    else:
        d = cargar_base(a.segmento, a.por_frame)
        base, par = parametros(d, a.manual_simetria)
    base.to_csv(out / "base_real_por_persona.csv", index=False)
    par.to_csv(out / "parametros_simulacion.csv", index=False)

    # una réplica ilustrativa de cada escenario (la que se grafica y se modela)
    rng = np.random.default_rng(a.semilla)
    sim = pd.concat([simular(base, par, e, a.sesiones, a.deficit, rng) for e in ESCENARIOS], ignore_index=True)
    sim.to_csv(out / "sesiones_simuladas.csv", index=False)

    # (a) resumen por paciente y (b) modelo poblacional
    pac, pob, forma = [], [], []
    for (esc, j), g in sim.groupby(["escenario", "articulacion"]):
        mdc = float(par[par.articulacion == j].mdc95.iloc[0])
        for per, h in g.groupby("persona"):
            lado = h.lado_afectado.iloc[0]
            for ind in INDICADORES:
                r = resumen_paciente(h, ind, mdc if ind == "rom" else None)
                pac.append(dict(escenario=esc, articulacion=j, persona=per, lado_afectado=lado, indicador=ind, **r))
        for ind in INDICADORES:
            m = modelo_mixto(g, ind)
            sl = [x for x in pac if x["escenario"] == esc and x["articulacion"] == j and x["indicador"] == ind]
            pend = np.array([x["pendiente"] for x in sl])
            t2 = stats.ttest_1samp(pend, 0)
            pob.append(dict(escenario=esc, articulacion=j, indicador=ind, n_personas=len(pend),
                            pend_media_por_persona=pend.mean(), p_t_pendientes=t2.pvalue, **{"mixto_" + k: v for k, v in m.items()}))
        if esc == "mejora_meseta":
            ak = comparar_forma(g, "rom")
            forma.append(dict(escenario=esc, articulacion=j, aic_lineal=ak["lineal"], aic_cuadratico=ak["cuadratico"]))
    pac = pd.DataFrame(pac)
    pob = pd.DataFrame(pob)
    pac.to_csv(out / "resumen_por_paciente.csv", index=False)
    pob.to_csv(out / "modelo_poblacional.csv", index=False)
    pd.DataFrame(forma).to_csv(out / "forma_curva_meseta.csv", index=False)

    # (c) Monte Carlo y sensibilidad
    mc = montecarlo(base, par, a.repeticiones, a.sesiones, a.deficit)
    mc_res = resumen_mc(mc)
    mc_res.to_csv(out / "montecarlo_resumen.csv", index=False)
    sens = sensibilidad(base, par, deficit=a.deficit)
    sens.to_csv(out / "sensibilidad_sesiones_ruido.csv", index=False)

    figuras(sim, pac, pob, mc_res, sens, par, out)
    figura_pacientes(sim, par, out)
    print(f"Listo: {len(sim)} sesiones simuladas, {a.repeticiones} réplicas Monte Carlo. Archivos en {out}/")


if __name__ == "__main__":
    main()
