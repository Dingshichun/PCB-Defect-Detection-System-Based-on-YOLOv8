#!/bin/bash
# Evaluate all trained models and generate report
set -euo pipefail

cd "$(dirname "$0")/.."
source "${CONDA_PREFIX:-/home/ding/miniconda3}/bin/activate" pytorch_gpu 2>/dev/null || true

echo "========================================"
echo "Running evaluation pipeline"
echo "========================================"

METRICS_FILES=""
CURVE_FILES=""
CONFUSION_FILES=""

for run_dir in runs/train/*/; do
    name=$(basename "$run_dir")
    weights="$run_dir/weights/best.pt"
    results_csv="$run_dir/results.csv"

    if [ ! -f "$weights" ]; then
        echo "Skipping $name: no best.pt found"
        continue
    fi

    # Determine which dataset
    if [[ "$name" == *"tddpcb"* ]]; then
        data_yaml="data/processed/tddpcb/data.yaml"
    else
        data_yaml="data/processed/merged/data.yaml"
    fi

    echo ""
    echo "--- Evaluating $name ---"

    # Metrics
    python -m src.evaluate.evaluate --weights "$weights" --data "$data_yaml"
    METRICS_FILES="$METRICS_FILES outputs/reports/best_metrics.json"

    # Confusion matrix
    python -m src.evaluate.confusion --weights "$weights" --data "$data_yaml"

    # Error analysis
    python -m src.evaluate.error_analysis --weights "$weights" --data "$data_yaml"

    # Training curves
    if [ -f "$results_csv" ]; then
        python -m src.visualize.plot_training --results "$results_csv"
        CURVE_FILES="$CURVE_FILES outputs/visualizations/${name}_training_curves.png"
    fi

    # Sample predictions
    echo "Generating sample predictions..."
    python -m src.inference.predict --weights "$weights" \
        --source "$(dirname "$data_yaml")/images/test" \
        --batch --output "outputs/visualizations/${name}"
done

# Find all generated files
echo ""
echo "Collecting all metrics files..."
METRICS_FILES=$(ls outputs/reports/*_metrics.json 2>/dev/null | tr '\n' ' ')
CURVE_FILES=$(ls outputs/visualizations/*_training_curves.png 2>/dev/null | tr '\n' ' ')

echo "========================================"
echo "Generating final report"
echo "========================================"

python -m src.visualize.report \
    --metrics $METRICS_FILES \
    --curves $CURVE_FILES \

echo "========================================"
echo "Evaluation complete!"
echo "Report: outputs/reports/training_report.html"
echo "========================================"
