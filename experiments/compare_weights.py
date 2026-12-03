"""Summarize fresh audited episodes at their common length."""

import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compare(rows, out, weights=()):
    out.mkdir(parents=True, exist_ok=True)
    episodes = {w: [] for w in weights}
    for row in rows:
        episodes.setdefault(row["weight"], []).append(row)
    n = min(len(r) for r in episodes.values())
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    summary = []
    for w, episode in sorted(episodes.items()):
        assert [r["command"] for r in episode] == list(range(1, len(episode) + 1))
        prefix = episode[:n]
        indices = lambda key: " ".join(str(int(r["command"])) for r in prefix if r[key])
        summary.append(
            dict(
                weight=w,
                completed=len(episode),
                comparison_commands=n,
                first_push=indices("push").split(" ")[0],
                update_commands=indices("update"),
                final_radius_kg=prefix[-1]["radius_kg"] if prefix else 0.1,
                final_mass_kg=prefix[-1]["mass_kg"] if prefix else 1.0,
                truth_contained=int(all(r["truth_contained"] for r in prefix))
                if prefix
                else "",
                realized_physical_cost=sum(r["physical_cost"] for r in prefix),
                recoveries=indices("recovery"),
                max_accepted_disagreement=max(
                    (r["allowance_disagreement"] for r in prefix), default=""
                ),
            )
        )
        x = np.arange(n + 1)
        label = f"Weight {w:g}"
        ax.step(x, [0.1] + [r["radius_kg"] for r in prefix], where="post", label=label)
        bx.plot(
            x,
            np.cumsum([0] + [r["physical_cost"] for r in prefix]),
            marker="o",
            ms=3,
            label=label,
        )
    for axes in (ax, bx):
        axes.set_xlabel("Executed commands")
        axes.set_xticks(np.arange(n + 1))
        axes.grid(alpha=0.2)
    ax.set_ylabel("Mass interval radius (kg)")
    bx.set_ylabel("Cumulative physical cost")
    bx.legend(frameon=False)
    fig.savefig(out / "comparison.png", dpi=180)
    plt.close(fig)
    with (out / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True,
                        help="Fresh run directories containing audit.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        row for run in args.runs
        for row in json.loads((run / "audit.json").read_text())["steps"]
    ]
    weights = [
        json.loads((run / "config.json").read_text())["information_weight"]
        for run in args.runs
    ]
    if len(set(weights)) != len(weights):
        parser.error("Supply one audited run per information weight")
    for line in compare(rows, args.output, weights):
        print(line)
