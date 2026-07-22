# Iris Species Classification

Professional implementation of a supervised classifier that predicts Iris species
(`Iris-setosa`, `Iris-versicolor`, `Iris-virginica`) from sepal and petal
measurements. The repository contains a production-ready training script,
evaluation, and visualization outputs suitable for internship or portfolio
submission.

**Highlights**
- Clean, single-file training script: `train.py` (data loading, EDA, model compare,
	training, evaluation, visualizations, and model export).
- Reproducible environment via `requirements.txt`.
- Outputs include a trained model, metrics report, and publication-quality
	plots under `outputs/plots`.

**Results (example run)**
- Test accuracy: ~0.9211 (reported in `outputs/metrics.txt` after running the
	script).

**Repository structure**
- `Iris.csv` — raw dataset (included)
- `train.py` — main training and evaluation script
- `requirements.txt` — Python dependencies
- `models/` — saved trained model (`best_model.pkl`)
- `outputs/plots/` — generated visualizations (`pairplot.png`, `pca.png`,
	`confusion_matrix.png`)
- `outputs/metrics.txt` — accuracy and classification report

**Quick Start (recommended)**

1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run training (defaults to `Iris.csv` in repository root):

```bash
python train.py --data Iris.csv
```

4. Inspect results:

- Metrics: `outputs/metrics.txt`
- Plots: `outputs/plots/pairplot.png`, `outputs/plots/pca.png`,
	`outputs/plots/confusion_matrix.png`
- Saved model: `models/best_model.pkl`

**Usage examples**

Run with custom output and model paths:

```bash
python train.py --data Iris.csv --output outputs --save-model models/best_model.pkl
```

Use the saved model in production scripts by loading with `joblib` and
preprocessing inputs with the same `StandardScaler` pipeline included in the
saved artifact.

**Next steps / Extensions**

- Add hyperparameter tuning (GridSearchCV or RandomizedSearchCV) and log
	results.
- Provide a Jupyter notebook for interactive demonstrations and plots for the
	README or project page.
- Add unit tests for data loading and prediction API.

**Acknowledgements**
This uses the classical Iris dataset (Fisher) and standard Python ML libraries
(scikit-learn, pandas, seaborn, matplotlib).

---

If you want, I can:
- Add a polished Jupyter notebook for the README that embeds the key plots, or
- Create a short PDF report summarizing results and methodology.

