from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {
    "ink": "#0F172A",
    "subink": "#475569",
    "slate": "#64748B",
    "muted": "#94A3B8",
    "grid": "#E2E8F0",
    "bg_map": "#F8FAFC",
    "road_bg": "#D8E0E9",
    "teal": "#0F766E",
    "teal_light": "#14B8A6",
    "teal_soft": "#CCFBF1",
    "navy": "#1E3A5F",
    "blue": "#2563EB",
    "crimson": "#DC2626",
    "crimson_soft": "#FEE2E2",
    "amber": "#D97706",
    "purple": "#7C3AED",
}


def apply_editorial_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.85,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": COLORS["ink"],
            "axes.labelsize": 9.5,
            "axes.labelcolor": COLORS["ink"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.65,
            "grid.alpha": 0.85,
            "axes.axisbelow": True,
            "xtick.color": COLORS["subink"],
            "ytick.color": COLORS["subink"],
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def add_editorial_header(
    fig: plt.Figure,
    title: str,
    subtitle: str,
) -> None:
    fig.text(
        0.02,
        0.975,
        title,
        fontsize=12.5,
        fontweight="bold",
        color=COLORS["ink"],
        va="top",
        ha="left",
    )
    fig.text(
        0.02,
        0.932,
        subtitle,
        fontsize=9.2,
        color=COLORS["subink"],
        va="top",
        ha="left",
    )


def save_hero_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.14)
    fig.savefig(
        out_dir / f"{stem}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.14,
    )
    plt.close(fig)
