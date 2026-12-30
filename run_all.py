from pathlib import Path

from braess_map.experiments.additions import run_additions
from braess_map.experiments.pipeline import run_full_pipeline
from braess_map.plotting.figures import generate_all_figures


def main() -> None:
    config_path = Path(__file__).resolve().parent / "config.yaml"
    run_full_pipeline(config_path)
    run_additions(config_path)
    generate_all_figures(config_path)


if __name__ == "__main__":
    main()
