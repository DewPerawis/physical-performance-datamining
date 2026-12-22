# Physical Performance Classification

Predicting a person's physical performance grade (A, B, C, or D) from body measurements and fitness test results, using 13,393 records with missing values.

The original course project was built as a visual workflow in **Orange Data Mining**. This **showcase edition** keeps that workflow and adds a **reproducible scikit-learn pipeline** that compares five models with documented data splits. All scores below come from the scikit-learn pipeline, not from the original Orange project.

## Results

The best model, **HistGradientBoosting**, reaches **67.3% accuracy** and **0.671 macro-F1** on a held-out test set. The four classes are balanced, so random guessing would give about 25%.

| Model | CV macro-F1 (mean ± std) | Test accuracy | Test macro-F1 | Test MCC | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **HistGradientBoosting** | 0.6582 ± 0.0081 | 0.6726 | 0.6708 | 0.5660 | 0.8822 |
| Random Forest | 0.6488 ± 0.0119 | 0.6667 | 0.6651 | 0.5573 | 0.8773 |
| Decision Tree | 0.5544 ± 0.0067 | 0.5808 | 0.5811 | 0.4416 | 0.7455 |
| Logistic Regression | 0.5480 ± 0.0040 | 0.5521 | 0.5467 | 0.4034 | 0.8088 |
| K-Nearest Neighbors | 0.5474 ± 0.0182 | 0.5674 | 0.5682 | 0.4277 | 0.8100 |

CV is 5-fold stratified cross-validation on the 80% training split. Test scores use the remaining 20% (2,679 records). ROC-AUC is the macro average of one-vs-rest. Cross-validation results for every metric are in [`results/model_comparison.csv`](results/model_comparison.csv).

![Test scores of the five models](results/model_comparison.png)

HistGradientBoosting and Random Forest are close: the gap in CV macro-F1 (0.009) is about the size of the variation between folds.

### Where the best model makes mistakes

![Confusion matrix of the best model](results/confusion_matrix.png)

The extreme grades are the easiest. The model finds 83% of A and 78% of D, but only 52% of B and 56% of C. B is most often confused with A, and C with B.

### Which features matter

![Permutation feature importance](results/feature_importance.png)

Shuffling **sit-and-bend-forward** distance lowers macro-F1 the most (0.21), followed by **sit-up count** (0.18), **age** (0.10), and **weight** (0.07). Body fat and grip force come next at about 0.05 each. Blood pressure has almost no effect. Importance shows what this model relies on, not what causes good performance, and correlated features can share or hide importance.

## Data

![Class balance and missing values](results/missing_and_classes.png)

The dataset has 13,393 rows: 11 features and the grade.

**The raw CSV is not included.** It was distributed as course material and its redistribution terms are uncertain. The precomputed [`results/`](results) and the original Orange workflow are included. [`data/README.md`](data/README.md) lists the expected columns.

- **Features:** age, gender, height, weight, body fat, diastolic and systolic blood pressure, grip force, sit and bend forward, sit-ups, and broad jump.
- **Missing values:** every feature has exactly 2,009 blanks (15.0%), and only 2,206 rows are complete. Such a uniform pattern suggests the blanks were added on purpose rather than lost during measurement.
- **Implausible values:** some records contain values such as a blood pressure of 0 or a sit-and-bend-forward distance of 213 cm. They were kept as they are.

The columns and row count match the public [Body Performance Data](https://www.kaggle.com/datasets/kukuroo3/body-performance-data) dataset on Kaggle, which credits the Korea Sports Promotion Foundation.

## Method

```mermaid
flowchart LR
    D[13,393 records] --> S{Stratified split}
    S -->|80%| CV["5-fold CV<br/>5 models"]
    CV -->|highest macro-F1| B[Best model]
    S -->|20%| T[Test set]
    B --> T
    T --> R[Scores, confusion matrix, importance]
```

- Numerical features: median imputation, then standardization.
- Gender: most-frequent imputation, then one-hot encoding.
- These steps are inside each model's scikit-learn `Pipeline`, so they are fitted only on training rows, including within each fold.
- The best model is chosen by CV macro-F1. Test scores are reported for all five models but are not used for the choice.
- Hyperparameters were not tuned.

### Original Orange workflow

[`workflows/project1_tree.ows`](workflows/project1_tree.ows) explores the data with feature statistics, box plots, distributions, scatter plots, and line plots. It then imputes missing values and evaluates a Tree and a kNN model with Test and Score, Predictions, and a confusion matrix. Open it with [Orange](https://orangedatamining.com). It expects a dataset at `data/bodyPerformance.csv`, which you need to supply (see [`data/README.md`](data/README.md)).

The scikit-learn Decision Tree uses the same depth and node-size limits as the Orange Tree. The two implementations differ, so their scores are not directly comparable.

## Run it

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests need no dataset. To rerun the training, place a compatible file at `data/bodyPerformance.csv` first:

```bash
python src/analyze_and_train.py
```

Training takes about a minute and overwrites `results/`. The published results were produced with Python 3.12 and scikit-learn 1.10.0; other versions can give slightly different scores.

The tests run the pipeline on synthetic data with the same columns. They also check the workflow file, that preprocessing learns only from training rows, and that the table above matches the saved results.

## Project structure

```
data/README.md                 Expected dataset schema (CSV not included)
workflows/project1_tree.ows    Original Orange workflow
src/analyze_and_train.py       Data audit, training, evaluation, and charts
results/                       Generated tables, reports, and charts
tests/test_pipeline.py         Unit tests
```

## My role and contribution

**Perawis Buranasing (Dew)** carried out the project end to end: data analysis, the Orange workflow, and the reproducible modeling pipeline.

## Academic context

Data Mining course project, Faculty of ICT, Mahidol University.
