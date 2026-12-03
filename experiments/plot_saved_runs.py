"""Create figures for the six archived episodes, using only saved files."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MASSES = {0.95: "mass_095", 1.05: "mass_105"}
WEIGHTS = {0: "#30679c", 0.03: "#cc6819", 0.1: "#167856"}
BLUE, RED, GREEN = "#244f75", "#ab4335", "#167856"
K, T = np.arange(1, 9), np.arange(9)
THRESH = np.array([0.000020, 0.001, 0.000020])  # m, N, m; task.margins
UNITS = [1000, 1000, 1, 1]
STATE_LABELS = ["Pusher position (mm)", "Object position (mm)",
                "Pusher velocity (m/s)", "Object velocity (m/s)"]


def load(path):
    return json.loads(path.read_text())


def episode(root, mass, weight):
    rel = Path(MASSES[mass]) / f"weight_{weight:g}"
    run = root / "runs" / rel
    config = load(run / "config.json")
    assert (config["true_mass"], config["information_weight"]) == (mass, weight)
    audit = load(run / "audit.json")
    assert audit["passed"] and [a["command"] for a in audit["steps"]] == list(K)
    measured, nominal, lower, upper, terms, pushes, updates = [], [], [], [], [], [], []
    prior = np.array(config["initial_state"])
    measured.append(prior)
    estimates = [config["initial_mass_estimate"]]
    radii = [sum(abs(x) for x in config["initial_generators"])]
    with (root / "results" / rel / "commands.csv").open() as f:
        ledger = list(csv.DictReader(f))
    assert [int(a["command"]) for a in ledger] == list(K)
    contact = []
    for i, (r, row) in enumerate(zip(audit["steps"], ledger)):
        e = load(run / f"step_{i:02d}" / "execution.json")
        path = run / e["plan_folder"]
        assert e["step"] == i and e["checks"]["passed"] and load(path / "decision.json")["accepted"]
        np.testing.assert_array_equal(measured[-1], e["physical_before"])
        np.testing.assert_array_equal(e["observation"], e["physical_after"])
        with np.load(path / "accepted_plan.npz") as a:
            n = a["states"][1, :4]
            b = a["backoffs"][1]
            lo, hi = n - b[4:8], n + b[:4]
        obs = np.array(e["observation"])
        excess = max(0., max(lo - obs), max(obs - hi))
        np.testing.assert_allclose(excess, e["checks"]["state_excess"], atol=1e-14, rtol=0)
        nominal.append(n); lower.append(lo); upper.append(hi); measured.append(obs)
        d, force, dq = e["input_clearance"], e["normal_force"], obs[1]-e["physical_before"][1]
        margins = np.array([-d, force, dq]) - THRESH
        np.testing.assert_allclose(margins, e["observed_margins"], atol=1e-12, rtol=0)
        assert bool(min(margins) >= 0) == e["push"] == bool(int(row["push"]))
        contact.append([e["command"], d, force, dq])
        pushes.append(e["push"]); updates.append(e["accepted_update"])
        estimates.append(e["mass_after"]); radii.append(sum(abs(g) for g in e["generators_after"]))
        terms.append(e["realized_cost_terms"])
        for key, value in [("applied_m_s", e["command"]), ("radius_kg", radii[-1]),
                           ("mass_kg", estimates[-1]), ("update", updates[-1]),
                           ("physical_cost", sum(terms[-1]))]:
            np.testing.assert_allclose(value, float(row[key]), rtol=1e-12, atol=1e-16)
        assert r["truth_contained"] and abs(mass-estimates[-1]) <= radii[-1]+1e-12
    result = dict(rel=rel, mass=mass, weight=weight, x=np.array(measured), n=np.array(nominal),
                  lo=np.array(lower), hi=np.array(upper), terms=np.array(terms),
                  contact=np.array(contact), push=K[pushes], update=K[updates],
                  estimate=np.array(estimates), radius=np.array(radii))
    result["cost"] = np.r_[0, np.cumsum(result["terms"].sum(axis=1))]
    np.testing.assert_allclose(result["cost"][-1], float(ledger[-1]["cumulative_physical_cost"]), rtol=1e-12)
    return result


def limits(*series, zero=False):
    v = np.concatenate([np.ravel(a) for a in series])
    lo, hi = v.min(), v.max()
    if zero:
        return 0, max(hi * 1.09, 1e-10)
    pad = max((hi - lo)*0.10, 1e-9)
    return lo - pad, hi + pad


def heading(fig, title, data):
    fig.suptitle(f"{title}   |   {data['mass']:.2f} kg  ·  weight {data['weight']:g}",
                 fontsize=14, fontweight="semibold")


def style(ax, x=T):
    ax.set_xticks(x)
    ax.set_xlim(x[0]-.28, x[-1]+.28)
    ax.grid(axis="y", color="#d5dce2", linewidth=.6)
    ax.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def states(d, all_runs, folder):
    fig = plt.figure(figsize=(11, 8.5), layout="constrained")
    heading(fig, "Measured states and one-step prediction tubes", d)
    outer = fig.add_gridspec(2, 2, hspace=.10)
    for j, (label, scale) in enumerate(zip(STATE_LABELS, UNITS)):
        cell = outer[j//2, j%2].subgridspec(2, 1, height_ratios=[1.8, 1])
        ax = fig.add_subplot(cell[0])
        err = fig.add_subplot(cell[1], sharex=ax)
        n, lo, hi = (d[key][:, j]*scale for key in ("n","lo","hi"))
        measured = d["x"][:, j]*scale
        ax.set_title(label, loc="left", fontweight="semibold")
        ax.plot(T, measured, "o-", color=BLUE, ms=3.6, lw=1.4, label="Measured")
        ax.plot(K, n, "x", color=RED, ms=5, label="Plan prediction")
        ax.vlines(K, lo, hi, color=GREEN, linewidth=1.0, zorder=0)
        ax.set_ylim(limits(*[r[key][:,j]*scale for r in all_runs for key in ("x","lo","hi")]))
        ax.tick_params(labelbottom=False)
        if j == 0: ax.legend(fontsize=8, loc="best", ncol=2)
        err.axhline(0, color="#8b969e", lw=.8)
        err.errorbar(K, np.zeros(8), yerr=[n-lo,hi-n], fmt="none", capsize=3,
                     ecolor=GREEN, elinewidth=1.4, label="Tube about prediction")
        err.plot(K, measured[1:]-n, "o", color=BLUE, ms=3.6, label="Measured offset")
        err.set_ylabel("Offset", fontsize=9)
        err.set_ylim(limits(*[(r[key][:,j]-r["n"][:,j])*scale
                              for r in all_runs for key in ("lo","hi")]))
        if j==0: err.legend(fontsize=7, loc="best", ncol=2)
        if j>=2: err.set_xlabel("Executed commands")
        style(ax); style(err)
    save(fig, folder/"states_and_tubes.png")


def contact_plot(d, all_runs, folder):
    fig, axes = plt.subplots(4,1,figsize=(9,8),sharex=True,layout="constrained")
    heading(fig, "Applied command and measured contact", d)
    labels=["Applied command (m/s)", "Incoming clearance (mm)", "Compressive force (mN)", "Forward increment (µm)"]
    scales=[1, 1000, 1000, 1e6]
    bounds=[None,-0.02,1.,20.]
    for j,(ax,label,s,b) in enumerate(zip(axes,labels,scales,bounds)):
        series = d["contact"][:,j]*s
        ax.bar(K,series,width=.54,color=BLUE)
        first=int(d["push"][0])
        ax.axvspan(first-.43,first+.43,color=GREEN,alpha=.11)
        if b is not None:
            ax.axhline(b,ls="--",color=RED,lw=1.3,label=f"Threshold {'≤' if j==1 else '≥'} {b:g}")
            ax.legend(loc="upper left",fontsize=8)
        ax.set_title(label,loc="left",fontsize=10)
        if j==0: ax.text(.99,.93,f"First observed push: command {first}",ha="right",va="top",transform=ax.transAxes,color=GREEN)
        ax.set_ylim(limits([0],*[r["contact"][:,j]*s for r in all_runs]))
        if j==2:
            ax.set_yscale("symlog",linthresh=2)
            ax.set_ylim(0,max(r["contact"][:,2].max()*s for r in all_runs)*1.25)
            ax.set_yticks([0,1,10,100,1000],labels=["0","1","10","100","1000"])
        style(ax,K)
    axes[-1].set_xlabel("Executed command (force and clearance at input; increment over that command)")
    save(fig,folder/"command_and_contact.png")


def mass_plot(d, all_runs, folder):
    fig,(ax,bx)=plt.subplots(2,1,figsize=(8.5,6),sharex=True,layout="constrained")
    heading(fig,"Mass estimate and uncertainty",d)
    m,r,u=d["estimate"],d["radius"],d["update"]
    ax.fill_between(T,m-r,m+r,step="post",color="#d6e6f1",label="Estimated interval")
    ax.step(T,m,where="post",color=BLUE,label="Estimate")
    ax.axhline(d["mass"],ls="--",color=RED,label=f"Hidden mass ({d['mass']:.2f} kg)")
    ax.scatter(u,m[u],color=GREEN,zorder=4,label="Accepted update")
    ax.set_ylabel("Object mass (kg)"); ax.legend(fontsize=8,ncol=2)
    ax.set_ylim(limits(*[v["estimate"]+s*v["radius"] for v in all_runs for s in (-1,1)]))
    bx.step(T,r,where="post",color=BLUE)
    bx.scatter(u,r[u],color=GREEN,zorder=3)
    bx.set(title=f"Final radius: {r[-1]:.5f} kg",ylabel="Interval radius (kg)",xlabel="Executed commands")
    bx.set_ylim(limits(*[v["radius"] for v in all_runs],zero=True))
    style(ax);style(bx)
    save(fig,folder/"mass_interval.png")


def cost_plot(d, all_runs, folder):
    fig,(ax,bx)=plt.subplots(2,1,figsize=(8.5,6),sharex=True,layout="constrained")
    heading(fig,"Realized physical cost",d)
    bottom=np.zeros(8)
    for y,color,label in zip(d["terms"].T,["#638da8","#9368a3","#2b8274","#dda043"],
                             ["Object position","Object velocity","Command effort","Command change"]):
        ax.bar(K,y,bottom=bottom,label=label,color=color,width=.58)
        bottom+=y
    ax.set_ylabel("Cost per command"); ax.legend(fontsize=8,ncol=2)
    ax.set_ylim(limits(*[r["terms"].sum(axis=1) for r in all_runs],zero=True))
    bx.plot(T,d["cost"],"o-",color=BLUE,ms=4)
    for k,marker,color,label in [(d["push"][0],"o","#319778","First push"),(d["update"][0],"x",RED,"First update")]:
        bx.scatter(k,d["cost"][k],marker=marker,s=100,color=color,label=label,zorder=3)
    bx.set(title=f"Total physical cost: {d['cost'][-1]:.9f}",ylabel="Cumulative cost",xlabel="Executed commands")
    bx.legend(fontsize=8)
    bx.set_ylim(limits(*[r["cost"] for r in all_runs],zero=True))
    style(ax);style(bx)
    save(fig,folder/"physical_cost.png")


def comparison(episodes, folder):
    fig,axes=plt.subplots(3,2,figsize=(11,8.6),sharex=True,sharey="row",layout="constrained")
    fig.suptitle("Object motion, mass learning and physical cost",fontsize=16,fontweight="semibold")
    for col,mass in enumerate(MASSES):
        a,b,c=axes[:,col]; a.set_title(f"Hidden mass {mass:.2f} kg")
        for w,color in WEIGHTS.items():
            d=episodes[mass,w]
            q=1000*(d["x"][:,1]-d["x"][0,1])
            a.plot(T,q,"o-",color=color,ms=3,label=f"Weight {w:g}")
            b.step(T,d["radius"],where="post",color=color)
            c.plot(T,d["cost"],"o-",color=color,ms=3)
        for ax in (a,b,c):
            style(ax)
        c.set_xlabel("Executed commands")
    for ax in axes[:,0]:
        ax.set_ylim(bottom=0)
    axes[0,0].set_ylabel("Object displacement (mm)"); axes[0,0].legend(fontsize=8)
    axes[1,0].set_ylabel("Mass interval radius (kg)")
    axes[2,0].set_ylabel("Cumulative physical cost")
    save(fig,folder/"two_mass_comparison.png")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output",type=Path,help="Defaults to the repository results folder")
    args=parser.parse_args()
    output=args.output or args.root/"results"
    episodes={(m,w):episode(args.root,m,w) for m in MASSES for w in WEIGHTS}
    for d in episodes.values():
        folder=output/d["rel"];folder.mkdir(parents=True,exist_ok=True)
        for plot in (states,contact_plot,mass_plot,cost_plot):
            plot(d,episodes.values(),folder)
        print(folder,flush=True)
    comparison(episodes,output)

if __name__=="__main__":
    main()
