"""Assemble the figure inputs and EE tables from a completed rebuild."""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from finger_flexion import evaluation as ev
from finger_flexion.manuscript import accuracy_table, systems_table


def main():
    dest = ev.RESULTS_DIR / "report_from_rebuild"
    dest.mkdir(parents=True, exist_ok=True)
    runs = (
        ev.load_runs()
        .query(
            "split == 'test' and notebook in ['00_evaluation', '02_linear_decoders', '03_neural_decoders']"
        )
        .copy()
    )
    neural = runs.notebook == "03_neural_decoders"
    seed_values = (
        runs.loc[neural, "notes"].str.split(";").str[0].str.removeprefix("test r by seed ")
    )
    seeds = seed_values.str.split("/", expand=True).astype(float)
    runs = runs.join(seeds.add_prefix("r_seed"))
    cols = [
        "subject",
        "decoder",
        "features",
        "r",
        "r2",
        "mse",
        "chance_r95",
        "r_seed0",
        "r_seed1",
        "r_seed2",
    ]
    runs[cols].to_csv(dest / "accuracy.csv", index=False)
    sources = {
        "gain_offset": "04_gain_offset",
        "transfer": "05_transfer",
        "task": "07_task",
        "hand_window": "07_hand_window",
        "timing": "07_timing",
        "lag": "08_lag",
        "filter_banks": "08_filter_banks",
        "history": "08_history",
        "compute": "08_compute",
        "robustness": "08_robustness",
    }
    for name, source in sources.items():
        shutil.copyfile(ev.RESULTS_DIR / "tables" / f"{source}.csv", dest / f"{name}.csv")
    accuracy_table(dest).to_csv(dest / "decoder_accuracy.csv")
    systems_table(dest).to_csv(dest / "causal_systems.csv")


if __name__ == "__main__":
    main()
