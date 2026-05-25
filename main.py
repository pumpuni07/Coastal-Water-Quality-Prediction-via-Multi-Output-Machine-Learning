"""
main.py
=======
End-to-end pipeline entry point for the coastal dissolved inorganic
nutrient prediction project.

Runs in sequence:
  1. Generate synthetic dataset
  2. Train Extra Trees multi-output model + cross-validate
  3. Evaluate and print metrics report
  4. Generate all 7 report figures
  5. Save artefacts (model.pkl, scaler.pkl, CSVs)

Usage
-----
    python main.py
    python main.py --n 4000 --output-dir outputs

Author : Jack Pumpuni Frimpong-Manso
Date   : March 2026
"""

import argparse
import sys
import os

# Allow running from repo root or from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.data_gen import generate_dataset
from src.train import train
from src.evaluate import evaluate_predictions, print_report, save_metrics_csv
from src.visualise import generate_all_figures


def main(n: int = 4000, output_dir: str = "outputs") -> None:
    print("=" * 60)
    print("  Coastal Dissolved Inorganic Nutrient Prediction Pipeline")
    print("  Author: Jack Pumpuni Frimpong-Manso | March 2026")
    print("=" * 60)

    # Step 1 — Dataset
    print(f"\n[1/4] Generating synthetic dataset (n={n:,}) …")
    df = generate_dataset(n=n)
    df.to_csv(os.path.join(output_dir, "coastal_nutrient_dataset.csv"), index=False)
    print(f"      Dataset saved → {output_dir}/coastal_nutrient_dataset.csv")

    # Step 2 — Train
    print("\n[2/4] Training model and running cross-validation …")
    result = train(df, output_dir=output_dir, verbose=True)

    # Step 3 — Evaluate
    print("\n[3/4] Detailed evaluation …")
    eval_results = evaluate_predictions(result["y_te"], result["y_pred"])
    print_report(eval_results)
    save_metrics_csv(
        eval_results, os.path.join(output_dir, "metrics_summary.csv")
    )

    # Step 4 — Visualise
    print("\n[4/4] Generating all 7 report figures …")
    generate_all_figures(
        df=df,
        model=result["model"],
        y_te=result["y_te"],
        y_pred=result["y_pred"],
        metrics=result["metrics"],
        cv_r2=result["cv_r2"],
        output_dir=output_dir,
    )

    print("\n" + "=" * 60)
    print("  Pipeline complete. All outputs saved to:", os.path.abspath(output_dir))
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the full coastal nutrient ML pipeline."
    )
    parser.add_argument(
        "--n", type=int, default=4000,
        help="Number of synthetic samples (default: 4000)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs",
        help="Output directory for artefacts and figures (default: outputs/)"
    )
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    main(n=args.n, output_dir=args.output_dir)
