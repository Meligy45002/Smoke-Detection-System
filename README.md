# Smoke Detection System

**Predicting fire-alarm activation from IoT sensor readings with classical machine learning.**

[Project page](https://meligy45002.github.io/Smoke-Detection-System/) · [Notebook](smoke_detection.ipynb)

This project explores a real-world sensor dataset (temperature, humidity, TVOC, eCO₂, PM2.5, etc.) to predict whether a fire alarm should trigger — covering exploratory analysis, feature selection and a comparison of four classifiers.

> **Read the caveat first.** The notebook reports near-perfect scores (99.05%–100% test accuracy, ROC-AUC 1.00 for Logistic Regression). Those numbers are almost certainly **inflated by data leakage**: Recursive Feature Elimination is fitted on the scaled full dataset *before* the train/test split, so the selected features have already seen the test rows. Treat the scores as a demonstration of the workflow, not as validated performance.

---

## Notebook workflow

1. **Load data** — downloads the [Kaggle Smoke Detection Dataset](https://www.kaggle.com/datasets/deepcontractor/smoke-detection-dataset) (`smoke_detection_iot.csv`) with `kagglehub`. The notebook contains a hard-coded Windows path from the author's machine; replace it with the path returned by `kagglehub.dataset_download(...)`.
2. **EDA & preprocessing** — class distribution, correlations, missing-value checks and `StandardScaler`.
3. **Feature selection** — Random Forest feature importance, then Recursive Feature Elimination (RFE) to keep a smaller subset (exported as `data/features_selected_rfe.csv` in the original run — not committed).
4. **Model comparison** — Logistic Regression, Decision Tree, Random Forest and SVM evaluated with accuracy, classification reports, confusion matrices and ROC curves.

## Reported results (notebook outputs)

| Model | Train accuracy | Test accuracy | ROC-AUC |
| --- | --- | --- | --- |
| Logistic Regression | 99.07% | 99.05% | 1.00 |
| Decision Tree | 100.00% | 99.98% | 1.00 |
| Random Forest | 100.00% | 100.00% | 1.00 |
| SVM | 99.96% | 99.99% | 1.00 |

*As printed by the notebook on ~62,630 test rows. See the leakage caveat above.*

## How to run

```bash
pip install -r requirements.txt
jupyter notebook smoke_detection.ipynb
```

If your Kaggle credentials are not configured, install `kagglehub` and run `kagglehub.login()` first (or download the CSV manually from Kaggle and point the `read_csv` call at it).

## Suggested next steps

- Split the data **before** scaling and feature selection (put RFE inside a scikit-learn `Pipeline`).
- Evaluate with stratified cross-validation and report precision/recall for the fire class (false alarms and missed fires have very different costs).
- Check for duplicate or near-duplicate rows and time-based leakage if the data is recorded sequentially.

## Tech stack

`Python` · `pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `scikit-learn` · `kagglehub` · Jupyter

## Author

Ahmed Mohamed Ezzat

## License

[MIT](LICENSE)
