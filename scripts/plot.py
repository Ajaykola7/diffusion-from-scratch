"""The figure in the README, from results/evaluation.json.

    python3 scripts/plot.py        (after evaluate.py)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
COLOURS = {"DDIM": "#d93025", "DDPM (random steps)": "#f6aea9", "Flow, Euler": "#1a73e8", "Flow, Heun": "#8ab4f8"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results/evaluation.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    results = json.loads(arguments.results.read_text())
    figure, (calls, guidance, right) = plt.subplots(1, 3, figsize=(16.5, 5.0))
    for name, rows in results["steps"].items():
        calls.plot([r["network_calls"] for r in rows], [r["frechet"] for r in rows], "o-", color=COLOURS[name], lw=2, ms=5, label=name)
    calls.axhline(results["real"]["frechet"], color="#5f6368", ls="--", lw=1)
    calls.text(0.99, results["real"]["frechet"], "real images ", color="#5f6368", ha="right", va="bottom", fontsize=9, transform=calls.get_yaxis_transform())
    calls.set_xscale("log", base=2)
    calls.set_yscale("log")
    calls.set_xlabel("network calls per image (before guidance doubles them)")
    calls.set_ylabel("Fréchet distance to real images (lower is better)")
    calls.set_title("Quality against sampling cost")
    calls.legend(frameon=False)
    for name, rows in results["guidance"].items():
        guidance.plot([r["guidance"] for r in rows], [r["frechet"] for r in rows], "o-", color=COLOURS[name], lw=2, ms=5, label=f"{name}, {rows[0]['steps']} steps")
        right.plot([r["guidance"] for r in rows], [100 * r["accuracy"] for r in rows], "o-", color=COLOURS[name], lw=2, ms=5, label=f"{name}, {rows[0]['steps']} steps")
    guidance.set_xlabel("guidance scale (1 is none)")
    guidance.set_ylabel("Fréchet distance to real images")
    guidance.set_title("Guidance: realism")
    guidance.legend(frameon=False)
    right.axhline(100 * results["real"]["accuracy"], color="#5f6368", ls="--", lw=1)
    right.text(0.99, 100 * results["real"]["accuracy"], "real images ", color="#5f6368", ha="right", va="bottom", fontsize=9, transform=right.get_yaxis_transform())
    right.set_xlabel("guidance scale (1 is none)")
    right.set_ylabel("samples the judge assigns to the class asked for (%)")
    right.set_title("Guidance: does it draw what was asked?")
    right.legend(frameon=False)
    for axis in (calls, guidance, right):
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=130, metadata={"Software": None})


if __name__ == "__main__":
    main()
