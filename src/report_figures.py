"""Report figures (single column, small fonts, same style everywhere). Run: python report_figures.py

fig_fit_main.png         calibration + validation, final model (L-BFGS-B)
fig_fit_iterations.png   same, iteration 1 vs iteration 3 (widened c3 and V)
fig_dilution_curve.png   dilution factor after a wet event for iterations 1-3
fig_plausibility.png     models 0, 1 and 4 with initial parameters (3 days + wettest day)
fig_overview_long.png    flow, NH4 and load, full record
fig_overview_events.png  six zooms: dry day + 5 windows covering the 8 wet events
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from NH4models import NH4inletModel0, NH4inletModel1, NH4inletModel4
from data_utils import load_and_split, RESULTS_DIR, FLOW_THR, ROOT
from model_utils import simulate4, evaluate, FIG_DIR

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 9, "lines.linewidth": 1.0,
                     "axes.spines.top": False, "axes.spines.right": False})
RED, BLUE, ORANGE = "#d62728", "#1f77b4", "#ff7f0e"
QLABEL, NH4LABEL = "Q [10$^3$ m$^3$/h]", "NH$_4^+$ [g/m$^3$]"
Q_THR = FLOW_THR / 1e3


def load(name):
    return np.load(RESULTS_DIR / f"p_best_{name}.npy")


def save(fig, name):
    fig.savefig(FIG_DIR / name, dpi=300)
    plt.close(fig)


def date_axis(ax, maxticks):
    loc = mdates.AutoDateLocator(maxticks=maxticks)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def top_legend(fig, ax, ncol, **kw):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, ncol=ncol, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.0), **kw)


# ---------------------------------------------------------------- calibration / validation fit
def fit_panels(a, f, d, sims, labels, styles):
    """Concentration axis `a` and flow axis `f` for one data set; returns the NSE of each simulation."""
    a.plot(d["time"], d["nh4"].where(d["valid"]), "k", lw=0.8, label="observed")
    a.plot(d["time"], d["nh4"].where(d["discard"]), color=ORANGE, lw=1.6, label="gap-filled (not scored)")
    nse = []
    for p, lab, (c, ls) in zip(sims, labels, styles):
        sim = np.asarray(simulate4(p, d), float) * np.where(d["warmup"], np.nan, 1.0)
        a.plot(d["time"], sim, color=c, lw=0.9, ls=ls, label=lab)
        e = evaluate(d, p).set_index("points")["NSE"]
        nse.append(f"{lab}: NSE {e['all']:.2f} (wet {e['wet']:.2f})")
    a.axvspan(d["time"].iloc[0], d["time"][d["warmup"]].iloc[-1], color="grey", alpha=0.25, lw=0)
    a.fill_between(d["time"], 0, 1, where=d["wet"].values, transform=a.get_xaxis_transform(), color=BLUE, alpha=0.08, lw=0)
    a.set_ylim(0, 70); a.grid(alpha=0.3); a.tick_params(labelbottom=False)
    f.plot(d["time"], d["flow"] / 1e3, color="0.35", lw=0.7)
    f.axhline(Q_THR, color="k", ls="--", lw=0.7)
    f.set_ylim(0, 16); f.set_yticks([0, 10]); f.grid(alpha=0.3)
    return nse


def fit_stacked(sims, labels, fname, cal, val):
    """Four rows: calibration conc/flow, validation conc/flow."""
    fig, axs = plt.subplots(4, 1, figsize=(6.3, 5.8), gridspec_kw={"height_ratios": [4, 1.7, 4, 1.7]})
    for k, (name, d) in enumerate([("Calibration", cal), ("Validation", val)]):
        a, f = axs[2 * k], axs[2 * k + 1]
        nse = fit_panels(a, f, d, sims, labels, [(RED, "-"), (BLUE, "--")])
        a.set_ylabel(NH4LABEL)
        a.set_title(name, loc="left", fontweight="bold", pad=2)
        a.set_title("   ".join(nse), loc="right", fontsize=9, pad=2)
        f.set_ylabel(QLABEL, labelpad=2, fontsize=8)
        date_axis(f, 6)
        a.set_xlim(f.get_xlim())
    top_legend(fig, axs[0], 4, columnspacing=1.2, handlelength=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.3)
    save(fig, fname)


def fit_side_by_side(p, fname, cal, val):
    """Compact version for one model: calibration and validation side by side (width ~ duration)."""
    widths = [(d["time"].iloc[-1] - d["time"].iloc[0]).total_seconds() for d in (cal, val)]
    fig, axs = plt.subplots(2, 2, figsize=(6.3, 3.0), gridspec_kw={"height_ratios": [3.2, 1], "width_ratios": widths})
    for k, (name, d) in enumerate([("Calibration", cal), ("Validation", val)]):
        a, f = axs[0, k], axs[1, k]
        nse = fit_panels(a, f, d, [p], ["Model 4"], [(RED, "-")])
        a.set_title(f"{name}: {nse[0].split(': ')[1]}", loc="left", fontsize=8.5, fontweight="bold", pad=2)
        date_axis(f, 4 if k else 5)
        a.set_xlim(f.get_xlim())
    axs[0, 0].set_ylabel(NH4LABEL, fontsize=9)
    axs[1, 0].set_ylabel(QLABEL, fontsize=8, labelpad=2)
    top_legend(fig, axs[0, 0], 3, columnspacing=1.5, handlelength=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.3, w_pad=0.8)
    save(fig, fname)


# ---------------------------------------------------------------- dilution factor after an event
def dilution_curve(runs):
    """DF(t) = 1 - c1 exp(-(ln t - c2)^2 / c3), t in minutes since the end of an event."""
    t = np.logspace(0, np.log10(3 * 24 * 60), 400)
    fig, ax = plt.subplots(figsize=(3.1, 2.4))
    for lab, p, c, ls in runs:
        c1, c2, c3 = p[5:8]
        ax.plot(t / 60, 1 - c1 * np.exp(-((np.log(t) - c2) ** 2) / c3), color=c, ls=ls,
                label=f"{lab} (c1={c1:.2f}, c3={c3:.1f})")
    ax.set_xscale("log"); ax.set_xlabel("time since end of event [h]"); ax.set_ylabel("dilution factor [-]")
    ax.set_ylim(0, 1.05); ax.grid(alpha=0.3, which="both"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_dilution_curve.png")


# ---------------------------------------------------------------- plausibility with initial parameters
def plausibility(data):
    fourier = np.array([124.6, -32.3, -15.6, -5.88, 17.4]) * 1e3
    data["m0"] = NH4inletModel0(fourier, data)["simNH4conc"]
    data["m1"] = NH4inletModel1(np.r_[fourier, 11500], data)["simNH4conc"]
    data["m4"] = NH4inletModel4(np.r_[fourier, 0.45, 0.5, 8, 11500], data, FLOW_THR)["simNH4conc"]
    three_days = data[(data.time >= "2018-09-10") & (data.time < "2018-09-13")]
    wettest = data[data.time.dt.date == data.groupby(data.time.dt.date)["flow_imputed"].max().idxmax()]
    cases = [(three_days, "10-12 Sep", mdates.DayLocator(), "%d %b"),
             (wettest, f"wettest day ({wettest.time.iloc[0].date()})", mdates.HourLocator(interval=6), "%H:%M")]
    fig, axs = plt.subplots(2, 2, figsize=(6.3, 3.6), gridspec_kw={"height_ratios": [3, 1]})
    for j, (d, title, locator, fmt) in enumerate(cases):
        a, f = axs[0, j], axs[1, j]
        a.plot(d.time, d.nh4_imputed, "k", label="observed")
        a.plot(d.time, d.m0, color="0.5", ls=":", label="Model 0")
        a.plot(d.time, d.m1, color=BLUE, label="Model 1")
        a.plot(d.time, d.m4, color=ORANGE, ls="--", label="Model 4")
        a.set_title(title, loc="left", fontweight="bold", pad=2)
        a.grid(alpha=0.3); a.tick_params(labelbottom=False); a.set_ylim(0, 100)
        f.plot(d.time, d.flow_smoothed / 1e3, color="0.35")
        f.axhline(Q_THR, color="k", ls="--", lw=0.7); f.grid(alpha=0.3)
        f.xaxis.set_major_locator(locator); f.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
        a.set_xlim(f.get_xlim())
    axs[0, 0].set_ylabel(NH4LABEL); axs[1, 0].set_ylabel(QLABEL)
    top_legend(fig, axs[0, 0], 4)
    fig.tight_layout(h_pad=0.4, rect=(0, 0, 1, 0.93))
    save(fig, "fig_plausibility.png")


# ---------------------------------------------------------------- overview of the record
T = pd.Timestamp
ZOOMS = [("a", "Dry day", T("2018-09-10"), T("2018-09-11")),
         ("b", "11 Sep", T("2018-09-11"), T("2018-09-12")),
         ("c", "21-22 Sep", T("2018-09-21 12:00"), T("2018-09-23")),
         ("d", "24-25 Sep", T("2018-09-24"), T("2018-09-26")),
         ("e", "2-3 Oct", T("2018-10-02 12:00"), T("2018-10-04")),
         ("f", "7 Oct", T("2018-10-07"), T("2018-10-08 12:00"))]


def overview_long(data):
    rows = [("flow_smoothed", QLABEL, 1e3, "0.35", (0, 16)),
            ("nh4_imputed", NH4LABEL, 1, "k", (0, 70)),
            ("load", "Load [kg/h]", 1, "tab:green", (0, 600))]
    fig, axs = plt.subplots(3, 1, figsize=(6.3, 3.9), sharex=True)
    for a, (col, lab, div, c, ylim) in zip(axs, rows):
        a.plot(data.time, data[col] / div, color=c, lw=0.7)
        if col == "nh4_imputed":
            a.plot(data.time, data[col].where(data.discard), color=ORANGE, lw=1.4, label="gap-filled (not scored)")
        if col == "flow_smoothed":
            a.axhline(Q_THR, color="k", ls="--", lw=0.6)
        a.fill_between(data.time, 0, 1, where=(data.flow_smoothed > FLOW_THR).values,
                       transform=a.get_xaxis_transform(), color=BLUE, alpha=0.25, lw=0)
        a.set_ylabel(lab); a.set_ylim(*ylim); a.grid(alpha=0.3)
    for letter, _, t0, t1 in ZOOMS:                      # letters of the zoom windows
        axs[0].text(t0 + (t1 - t0) / 2, 15.5, letter, ha="center", va="top", fontsize=8, fontweight="bold")
        axs[0].axvspan(t0, t1, color="0.5", alpha=0.12, lw=0)
    date_axis(axs[2], 8)
    axs[1].legend(frameon=False, loc="lower left", fontsize=8)
    fig.tight_layout(h_pad=0.3)
    save(fig, "fig_overview_long.png")


def overview_events(data):
    fig, axs = plt.subplots(2, 3, figsize=(6.3, 3.6))
    for a, (letter, title, t0, t1) in zip(axs.ravel(), ZOOMS):
        d = data[(data.time >= t0) & (data.time < t1)]
        a2 = a.twinx()                                    # flow in grey behind the concentration
        a2.fill_between(d.time, d.flow_smoothed / 1e3, color="0.75", lw=0)
        a2.axhline(Q_THR, color="0.4", ls="--", lw=0.6); a2.set_ylim(0, 16); a2.spines["right"].set_visible(True)
        a.set_zorder(a2.get_zorder() + 1); a.patch.set_visible(False)
        a.plot(d.time, d.nh4_imputed, "k", lw=0.8)
        a.plot(d.time, d.nh4_imputed.where(d.discard), color=ORANGE, lw=1.6)
        a.set_ylim(0, 70); a.grid(alpha=0.3)
        a.set_title(f"({letter}) {title}", loc="left", fontsize=9, pad=2, fontweight="bold")
        a.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
        a.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m\n%Hh"))
        a.tick_params(axis="x", labelsize=7)
        if a in axs[:, 0]: a.set_ylabel(NH4LABEL)
        else: a.tick_params(labelleft=False)
        if a in axs[:, 2]: a2.set_ylabel(QLABEL)
        else: a2.tick_params(labelright=False, right=False)
    fig.tight_layout(h_pad=0.8, w_pad=0.4)
    save(fig, "fig_overview_events.png")


if __name__ == "__main__":
    cal, val, _ = load_and_split(verbose=False)
    main, it1, it2, it3 = load("l-bfgs-b"), load("iter1"), load("iter2"), load("iter3")
    fit_side_by_side(main, "fig_fit_main.png", cal, val)
    fit_stacked([it1, it3], ["iteration 1", "iteration 3"], "fig_fit_iterations.png", cal, val)
    dilution_curve([("iteration 1", it1, RED, "-"), ("iteration 2", it2, "0.4", ":"), ("iteration 3", it3, BLUE, "--")])

    data = pd.read_csv(ROOT / "combined_flow_nh4_flux.csv", sep=";", parse_dates=["time"])
    plausibility(data)
    data["load"] = data["nh4_flux_smoothed"] / 1e3        # kg/h
    overview_long(data)
    overview_events(data)
    print("done")
