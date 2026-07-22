# Iris Species Classification

This project trains a classifier to predict Iris species from sepal/petal measurements. It includes a professional, single-file training script, evaluation metrics, and plots suitable for internship submission.

Quick start

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run training (uses Iris.csv in repository root by default):

```bash
python train.py --data Iris.csv
```

Outputs
- `models/best_model.pkl` — saved model and label encoder
- `outputs/metrics.txt` — accuracy and classification report
- `outputs/plots/` — `pairplot.png`, `pca.png`, `confusion_matrix.png`

Next steps
- Tune hyperparameters and include a short report (optional)
- Add a Jupyter notebook for interactive exploration (optional)
