"""side script: step B re-run with widened bounds (c3 upper, then c3 + V upper). Fourier fixed from step A."""
import numpy as np, pandas as pd
from scipy.optimize import minimize, differential_evolution
import objective_function as of
from data_utils import load_and_split, RESULTS_DIR
from model_utils import to_phys, to_unit, simulate4, evaluate, plot_fit

cal, val, _ = load_and_split(verbose=False)
F = np.load(RESULTS_DIR / "p_best_l-bfgs-b.npy")[:5]          # step A Fourier (g/h), unchanged
NAMES = ["c1", "c2", "c3", "V", "Qthr"]
X0 = np.array([0.45, 0.5, 8.0, 11500., 5000.])
CASES = {  # c1, c2, c3, V, Qthr
    "iter1 (GSA ranges)":      [(0, 1), (0, 1), (0.1, 20), (5000, 20000), (4000, 6000)],
    "iter2 (c3 widened)":      [(0, 1), (0, 1), (0.1, 100), (5000, 20000), (4000, 6000)],
    "iter3 (c3 and V widened)": [(0, 1), (0, 1), (0.1, 100), (5000, 40000), (4000, 6000)],
}

def obj(u, b):
    s = simulate4(np.r_[F, to_phys(u, b)], cal)
    m = cal["scored"].values; s = np.asarray(s)[m]
    return 1e10 if not np.all(np.isfinite(s)) else 1 - of.NSE(cal["nh4"].values[m], s)

rows, perf = [], []
for name, b in CASES.items():
    rng = np.random.default_rng(0); lo, hi = np.array(b).T
    starts = [to_unit(X0, b)] + [rng.uniform(0, 1, 5) for _ in range(8)]
    runs = [minimize(obj, s, args=(b,), method="L-BFGS-B", bounds=[(0, 1)] * 5, tol=1e-5) for s in starts]
    best = min(runs, key=lambda r: r.fun)
    de = differential_evolution(obj, [(0, 1)] * 5, args=(b,), seed=1, maxiter=30, popsize=8, polish=False)
    fl = sorted(r.fun for r in runs)
    print(name, "LBFGS best", round(best.fun, 4), "median", round(np.median(fl), 4), "worst", round(fl[-1], 4),
          "| DE", round(de.fun, 4), flush=True)
    for meth, r in (("L-BFGS-B", best), ("DE", de)):
        x = to_phys(r.x, b)
        rows.append([name, meth, r.fun] + list(x) + list(100 * (x - lo) / (hi - lo)))
        if meth == "L-BFGS-B":
            p = np.r_[F, x]
            np.save(RESULTS_DIR / f"p_best_{name.split()[0]}.npy", p)
            for sn, d in (("cal", cal), ("val", val)):
                e = evaluate(d, p)
                for _, q in e.iterrows():
                    perf.append([name, sn, q["points"], q["NSE"], q["RMSE g/m3"], q["MARE"]])
            plot_fit(cal, p, f"Calibration - {name}", f"widened_{name.split()[0]}_cal.png")
            plot_fit(val, p, f"Validation - {name}", f"widened_{name.split()[0]}_val.png")
cols = ["case", "method", "1-NSE"] + NAMES + [f"{n}_pos%" for n in NAMES]
pd.DataFrame(rows, columns=cols).round(3).to_csv(RESULTS_DIR / "widened_params.csv", index=False)
pd.DataFrame(perf, columns=["case", "set", "points", "NSE", "RMSE", "MARE"]).to_csv(RESULTS_DIR / "widened_perf.csv", index=False)
print(pd.DataFrame(rows, columns=cols).round(2).to_string())
print(pd.DataFrame(perf, columns=["case", "set", "points", "NSE", "RMSE", "MARE"]).to_string())
