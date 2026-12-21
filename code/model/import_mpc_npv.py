"""Markup-shock NPV when poorer earners import more.

Every household in an earnings state has the same import share. The slope is
set so the 25th earnings percentile imports 10 percentage points more than
the 75th. The consumption-weighted mean stays at the aggregate import share,
so the steady state is unchanged. Saving does not change a household's share.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import model as sc


X0_HA = np.array(
    [
        1.00000000e-04,
        8.54688435e-01,
        1.00000000e00,
        2.50000000e-01,
        1.17001700e00,
        4.20000000e-01,
        8.04997166e-01,
        6.62662441e00,
    ]
)


def weighted_corr(x, y, w):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    w = np.asarray(w, dtype=float).ravel()
    w = w / np.sum(w)
    mx = np.sum(w * x)
    my = np.sum(w * y)
    cov = np.sum(w * (x - mx) * (y - my))
    sx = np.sqrt(np.sum(w * (x - mx) ** 2))
    sy = np.sqrt(np.sum(w * (y - my) ** 2))
    return float(cov / (sx * sy))


def quintile_means(values, group, weights):
    values = np.asarray(values, dtype=float).ravel()
    group = np.asarray(group, dtype=float).ravel()
    weights = np.asarray(weights, dtype=float).ravel()
    rank = sc.weighted_percentile_rank(group, weights).ravel()
    rows = []
    for k in range(5):
        mask = (rank >= k / 5.0) & (rank < (k + 1) / 5.0 if k < 4 else rank <= 1.0)
        mass = np.sum(weights[mask])
        rows.append(float(np.sum(weights[mask] * values[mask]) / mass))
    return rows


def npv(q, x):
    return float(np.dot(q, np.asarray(x, dtype=float)[: len(q)]))


def home_income_npv(ss, T):
    """NPV of home consumption after a date-0 unit transfer to Z and to profits."""
    js = sc.hank_household.jacobian(
        sc.sj.SteadyStateDict(ss),
        inputs=["Z", "Div"],
        outputs=["C", "C_HOME"],
        T=T,
    )
    r = float(np.asarray(ss["r"]).reshape(-1)[0])
    q = (1.0 / (1.0 + r)) ** np.arange(T)
    out = {}
    for name in ["C", "C_HOME"]:
        jz = np.asarray(js[name]["Z"])
        jd = np.asarray(js[name]["Div"])
        out[name] = {
            "q_col0_Z": float(q @ jz[:, 0]),
            "q_col0_Div": float(q @ jd[:, 0]),
            "redistribution": float(q @ (jz[:, 0] - jd[:, 0])),
            "max_abs_row": float(np.max(np.abs(q @ jz - q @ jd))),
        }
    return out, q


def solve_markup(model, T):
    shock = {"eps_pi": 0.02 * sc.AGGREGATE_SHOCK_PERSISTENCE ** np.arange(T)}
    irf = sc.IRF_lin(model, sc.UNKNOWN_FULL, shock, scale=1.0, do_lvl=False)
    r = float(np.asarray(model._ss_dict["r"]).reshape(-1)[0])
    q = (1.0 / (1.0 + r)) ** np.arange(T)
    y_ss = float(np.asarray(model._ss_dict["Y"]).reshape(-1)[0])
    c_ss = float(np.asarray(model._ss_dict["C"]).reshape(-1)[0])
    return {
        "irf": irf,
        "q": q,
        "npv_Y": npv(q, irf["Y"]),
        "npv_C": npv(q, irf["C"]),
        "npv_CH": npv(q, irf["CH"]),
        "npv_Y_pct": 100.0 * npv(q, irf["Y"]) / y_ss,
        "npv_C_pct": 100.0 * npv(q, irf["C"]) / c_ss,
        "impact_Y_pct": 100.0 * float(irf["Y"][0]) / y_ss,
        "year1_Y_pct": 100.0 * float(np.sum(irf["Y"][:4])) / y_ss,
        "Y_ss": y_ss,
    }


def describe(ss, shares, mpc):
    D = np.asarray(ss["D"], dtype=float)
    c = np.asarray(ss["c"], dtype=float)
    e = np.asarray(ss["e_grid"], dtype=float)[:, None] * np.ones_like(c)
    a = np.asarray(ss["a_grid"], dtype=float)[None, :] * np.ones_like(c)
    alpha = float(np.asarray(ss["alpha"]).reshape(-1)[0])
    mean_share = float(np.vdot(D, c * shares) / np.vdot(D, c))
    return {
        "alpha": alpha,
        "mean_share": mean_share,
        "corr_mpc": weighted_corr(shares, mpc, D),
        "corr_assets": weighted_corr(shares, a, D),
        "corr_earnings": weighted_corr(shares, e, D),
        "share_by_mpc_quintile": quintile_means(shares, mpc, D),
        "mpc_by_asset_quintile": quintile_means(mpc, a, D),
    }


def run(T, percentile_gap):
    print(f"Solving HANK steady state, T={T}", flush=True)
    model = sc.get_HA_model(
        newpars={
            "calib_HA": False,
            "n_e": 9,
            "eis": 1.0,
            "vartheta": 15.0,
        },
        x0=X0_HA,
        T=T,
    )
    ss = model._ss_dict
    print(
        f"  Y={float(ss['Y']):.4f}  C={float(ss['C']):.4f}  "
        f"alpha={float(ss['alpha']):.4f}  C_HOME={float(ss['C_HOME']):.4f}",
        flush=True,
    )
    earnings_shares, earn_info = sc.import_shares_from_earnings(
        ss["e_grid"], ss["c"], ss["D"], ss["alpha"], percentile_gap=percentile_gap
    )
    flat = np.full_like(earnings_shares, float(ss["alpha"]))
    specs = [
        ("common", "Common import share", flat, None),
        (
            "earnings",
            "Lower earners import more",
            earnings_shares,
            earn_info,
        ),
    ]
    results = []
    for kind, label, shares, extra in specs:
        print(f"\nCase: {label}", flush=True)
        sc.install_import_shares(model, shares)
        D = np.asarray(ss["D"], dtype=float)
        c = np.asarray(ss["c"], dtype=float)
        mean_share = float(np.vdot(D, c * shares) / np.vdot(D, c))
        print(f"  consumption-weighted import share={mean_share:.4f}", flush=True)
        if extra is not None:
            gap = extra["share_low"] - extra["share_high"]
            print(
                f"  earnings p25 e={extra['e_low']:.3f} import share={extra['share_low']:.4f}",
                flush=True,
            )
            print(
                f"  earnings p75 e={extra['e_high']:.3f} import share={extra['share_high']:.4f}",
                flush=True,
            )
            print(f"  p25 minus p75 import share={gap:.4f}", flush=True)
            e_states = np.asarray(ss["e_grid"], dtype=float)
            print(
                "  import share by earnings state: "
                + ", ".join(f"{e:.2f}:{shares[i, 0]:.3f}" for i, e in enumerate(e_states)),
                flush=True,
            )
        print("  Household present-value check", flush=True)
        pv, _ = home_income_npv(ss, T)
        for name, row in pv.items():
            print(
                f"    {name}: q'M e_0 = {row['q_col0_Z']:.4f}, "
                f"q'M_div e_0 = {row['q_col0_Div']:.4f}, "
                f"redistribution NPV = {row['redistribution']:.4e}",
                flush=True,
            )
        print("  Solving markup IRF", flush=True)
        ge = solve_markup(model, T)
        print(
            f"  impact dY/Y = {ge['impact_Y_pct']:.4f}%   "
            f"year-1 sum dY/Y = {ge['year1_Y_pct']:.4f}%   "
            f"NPV(dY)/Y = {ge['npv_Y_pct']:.4f}%   "
            f"NPV(dC)/C = {ge['npv_C_pct']:.4f}%",
            flush=True,
        )
        results.append({"kind": kind, "label": label, "pv": pv, "ge": ge})
    return results


def plot(results, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    ax = axes[0]
    for res in results:
        y = res["ge"]["irf"]["Y"]
        y_ss = res["ge"]["Y_ss"]
        t = np.arange(min(40, len(y)))
        ax.plot(t, 100.0 * y[: len(t)] / y_ss, label=res["label"], linewidth=2.0)
    ax.axhline(0.0, color="black", linewidth=0.6)
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Output deviation, percent of Y")
    ax.set_title("Markup shock")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    labels = ["Common\nshare" if res["kind"] == "common" else "Lower earners\nimport more" for res in results]
    vals = [res["ge"]["npv_Y_pct"] for res in results]
    ax.bar(np.arange(len(vals)), vals, color=["#4C78A8", "#F58518"][: len(vals)])
    ax.axhline(0.0, color="black", linewidth=0.6)
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("NPV of output, percent of quarterly Y")
    ax.set_title("Present value")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=160, bbox_inches="tight")
    print(f"Wrote {path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--T", type=int, default=1000)
    parser.add_argument("--percentile-gap", type=float, default=0.10)
    parser.add_argument(
        "--fig",
        type=str,
        default=str(Path(__file__).resolve().parent / "figs" / "import_mpc" / "markup_npv.pdf"),
    )
    args = parser.parse_args()
    results = run(args.T, args.percentile_gap)
    plot(results, args.fig)


if __name__ == "__main__":
    main()
