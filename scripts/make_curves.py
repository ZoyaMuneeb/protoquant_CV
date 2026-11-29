"""Training and accuracy curves of the recovery methods at K = 10 (CUB and Stanford Cars, seeds 40-42).

Two steps, because the 145-epoch B1-IR runs keep their per-epoch values next to their checkpoints, not in results/:

    # 1. on the machine with the runs: copy the B1-IR curves into results/ (small JSON, commit it)
    python scripts/make_curves.py --extract --cub_runs ../runs_bb2 --cars_runs ../runs_cars

    # 2. anywhere (no GPU, no model): draw the figure
    python scripts/make_curves.py             # writes results/figures/training_curves.pdf and .png

Top row: validation top-1 after every epoch, mean +- sample SD over the three seeds, for B1-IR (augmented images),
B1-CFR (cached codes + head) and B1 + cached H (cached head only); dashed line: dense ProtoQuant validation accuracy.
Bottom row: B1-IR training loss per epoch. phase2_retrain.py prints the loss of the last batch of each epoch
(soft-target cross-entropy on MixUp/CutMix targets with label smoothing 0.1), so the curve is that value, not an
epoch average. The cached runs record only their validation curve, so they have no loss curve.

Sources: <runs>/phase2/strict_s<seed>/budget/B1_K10_E145/{retrain.json,train.log} (B1-IR, step 1) and
results/{backbone2,cars}/phase2_results.json (cached runs, key "val_curve"), results/*/phase1_baseline.json (dense).
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATASETS = {"CUB": "backbone2", "Cars": "cars"}
SEEDS = (40, 41, 42)
CURVES = "b1ir_curves.json"
# the report's colours (as make_figures.py)
C_B1, C_IR, C_CFR, C_REF = "#4779a4", "#234f70", "#299282", "#7f7f7f"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e6e6"
LOSS_RE = re.compile(r"'loss': ([-+0-9.eEnaif]+)")


def extract(runs_root: Path, out_json: Path) -> None:
    """Copy the per-epoch validation accuracy and training loss of the 145-epoch B1-IR runs into results/."""
    seeds = {}
    for seed in SEEDS:
        d = runs_root / "phase2" / f"strict_s{seed}" / "budget" / "B1_K10_E145"
        info = json.loads((d / "retrain.json").read_text())
        log = d / "train.log"
        loss = [float(v) for v in LOSS_RE.findall(log.read_text())] if log.is_file() else []
        if loss and len(loss) != len(info["history"]):
            raise SystemExit(f"{log}: {len(loss)} loss values for {len(info['history'])} epochs")
        seeds[str(seed)] = {"val_before": info["val_before_retraining"], "best_epoch": info["best_epoch"],
                            "best_val_top1": info["best_val_top1"],
                            "val_top1": [h["val_top1"] for h in info["history"]],
                            "seconds": [h["seconds"] for h in info["history"]], "train_loss_last_batch": loss}
        print(f"  seed {seed}: {len(info['history'])} epochs, best val {info['best_val_top1']:.2f} "
              f"(epoch {info['best_epoch']}), loss values: {len(loss)}")
    out_json.write_text(json.dumps({"method": "B1-IR (B1_K10, images, 145 epochs)", "source": str(runs_root),
                                    "seeds": seeds}, indent=1))
    print(f"wrote {out_json}")


def mean_sd(curves):
    a = np.array(curves, dtype=float)
    return a.mean(0), a.std(0, ddof=1) if len(a) > 1 else np.zeros(a.shape[1])


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=7)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def band(ax, curves, color, label, ls="-"):
    m, s = mean_sd(curves)
    x = np.arange(1, len(m) + 1)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.18, lw=0)
    ax.plot(x, m, color=color, lw=1.3, ls=ls, label=label)
    return m


def load(folder: Path):
    res = json.loads((folder / "phase2_results.json").read_text())
    rep = res["repair"]
    cached = {name: [r["val_curve"] for r in rep[key]["rows"]]
              for name, key in (("B1-CFR", "B1+phys+rtCH_K10"), ("B1 + cached H", "B1+phys+rtH_K10"))}
    dense_val = float(np.mean([r["val_top1"] for r in
                               json.loads((folder / "phase1_baseline.json").read_text())["runs"]]))
    ir = json.loads((folder / CURVES).read_text())["seeds"] if (folder / CURVES).is_file() else None
    return cached, dense_val, ir


def plot(out: Path) -> None:
    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42, "ps.fonttype": 42})
    data = {name: load(RES / sub) for name, sub in DATASETS.items()}
    missing = [name for name, (_, _, ir) in data.items() if ir is None]
    if missing:
        raise SystemExit(f"No {CURVES} for {', '.join(missing)}: run step 1 (--extract) on the machine with the runs.")
    has_loss = all(all(v["train_loss_last_batch"] for v in ir.values()) for _, _, ir in data.values())
    rows = 2 if has_loss else 1
    fig, axes = plt.subplots(rows, 2, figsize=(7.16, 2.55 * rows), squeeze=False)
    for col, (name, (cached, dense_val, ir)) in enumerate(data.items()):
        ax = axes[0, col]
        style(ax)
        ax.axhline(dense_val, color=C_REF, ls="--", lw=1)
        ax.text(2, dense_val + 0.3, f"Dense {dense_val:.2f}", ha="left", va="bottom", fontsize=6.5, color=INK2)
        m_ir = band(ax, [v["val_top1"] for v in ir.values()], C_IR, "B1-IR (augmented images)")
        m_cfr = band(ax, cached["B1-CFR"], C_CFR, "B1-CFR (cached, codes + head)")
        m_h = band(ax, cached["B1 + cached H"], C_B1, "B1 + cached H (cached, head only)", ls=(0, (4, 1.5)))
        lo = min(m_ir.min(), m_cfr.min(), m_h.min())
        ax.set_ylim(np.floor(lo - 1), np.ceil(max(dense_val, m_ir.max()) + 1.5))
        ax.set_xlim(0, 146)
        ax.set_title(name, fontsize=8.5, color=INK)
        ax.set_xlabel("Epoch", fontsize=7.5, color=INK)
        if has_loss:
            ax2 = axes[1, col]
            style(ax2)
            band(ax2, [v["train_loss_last_batch"] for v in ir.values()], C_IR, "B1-IR training loss")
            ax2.set_xlim(0, 146)
            ax2.set_xlabel("Epoch", fontsize=7.5, color=INK)
    axes[0, 0].set_ylabel("Validation top-1 (%)", fontsize=7.5, color=INK)
    axes[0, 1].legend(frameon=False, fontsize=6.3, loc="lower right")
    if has_loss:
        axes[1, 0].set_ylabel("B1-IR training loss\n(last batch of each epoch)", fontsize=7.5, color=INK)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"training_curves.{ext}", dpi=300, bbox_inches="tight")
    print(f"wrote {out / 'training_curves'}.pdf/.png" + ("" if has_loss else " (no train.log loss values: accuracy only)"))
    for name, (cached, dense_val, ir) in data.items():
        best = [v["best_val_top1"] for v in ir.values()]
        print(f"{name}: dense val {dense_val:.2f}; B1-IR best val {np.mean(best):.2f} at epochs "
              f"{[v['best_epoch'] for v in ir.values()]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", action="store_true", help="copy the B1-IR curves from the runs into results/")
    ap.add_argument("--cub_runs", default=str(ROOT.parent / "runs_bb2"))
    ap.add_argument("--cars_runs", default=str(ROOT.parent / "runs_cars"))
    ap.add_argument("--out", default=str(RES / "figures"))
    args = ap.parse_args()
    if args.extract:
        for name, runs in (("CUB", args.cub_runs), ("Cars", args.cars_runs)):
            print(f"[{name}] {runs}")
            extract(Path(runs), RES / DATASETS[name] / CURVES)
    plot(Path(args.out))


if __name__ == "__main__":
    main()
