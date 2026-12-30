from pathlib import Path

from braess_map.config import load_config
from braess_map.plotting.fig1_mechanism import plot_fig1_mechanism
from braess_map.plotting.fig2_baselines import plot_fig2_baselines
from braess_map.plotting.fig3_city_maps import plot_fig3_city_maps
from braess_map.plotting.fig4_finite_capacity import plot_fig4_finite_capacity
from braess_map.plotting.fig5_urban_laws import plot_fig5_urban_laws
from braess_map.plotting.style import apply_editorial_style


def generate_all_figures(config_path: Path) -> None:
    apply_editorial_style()
    cfg = load_config(config_path)
    results_dir = cfg.root_dir / "results"
    fig_dir = cfg.root_dir / "paper" / "figures"
    plot_fig1_mechanism(results_dir, fig_dir)
    plot_fig2_baselines(results_dir, fig_dir)
    plot_fig3_city_maps(cfg, fig_dir)
    plot_fig4_finite_capacity(results_dir, fig_dir)
    plot_fig5_urban_laws(results_dir, fig_dir)
    print(f"[Figures] Generated 5 editorial PDF + 300-DPI PNG figures in {fig_dir}")


if __name__ == "__main__":
    generate_all_figures(Path("config.yaml"))
