"""Audit the body performance dataset and compare five classifiers.

Run from any folder:  python src/analyze_and_train.py
Every file in results/ is written by this script.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "bodyPerformance.csv"
RESULTS_DIR = ROOT / "results"

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
TARGET = "class"
CLASSES = ["A", "B", "C", "D"]
CATEGORICAL = ["gender"]
NUMERICAL = [
    "age", "height_cm", "weight_kg", "body fat_%", "diastolic", "systolic",
    "gripForce", "sit and bend forward_cm", "sit-ups counts", "broad jump_cm",
]
FEATURES = NUMERICAL + CATEGORICAL
METRICS = {  # column name -> scikit-learn scorer
    "accuracy": "accuracy",
    "macro_f1": "f1_macro",
    "mcc": "matthews_corrcoef",
    "roc_auc_ovr": "roc_auc_ovr",
}

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


# ---------- Data ----------
def load_data(path=DATA_FILE):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "data/bodyPerformance.csv is intentionally excluded from Git. "
            "See data/README.md for the expected columns and where to place the file."
        )
    return pd.read_csv(path)


def split_data(df):
    """Stratified 80/20 split."""
    return train_test_split(
        df[FEATURES], df[TARGET],
        test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED,
    )


def summarize(df):
    missing = df[FEATURES].isna().sum()
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "rows_without_missing_values": int(df.notna().all(axis=1).sum()),
        "class_counts": {c: int((df[TARGET] == c).sum()) for c in CLASSES},
        "missing_count": {c: int(n) for c, n in missing.items()},
        "missing_percent": {c: round(100 * n / len(df), 2) for c, n in missing.items()},
        "numeric_range": {
            c: [float(df[c].min()), float(df[c].max())] for c in NUMERICAL
        },
    }


# ---------- Models ----------
def build_preprocessor():
    """Imputation and scaling, fitted only on the data given to fit()."""
    numerical = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numerical", numerical, NUMERICAL),
        ("categorical", categorical, CATEGORICAL),
    ])


def build_models():
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        # Same limits as the Tree widget in workflows/project1_tree.ows
        "Decision Tree": DecisionTreeClassifier(
            max_depth=100, min_samples_split=5, min_samples_leaf=2, random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=SEED, n_jobs=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=SEED),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=15),
    }
    return {
        name: Pipeline([("preprocess", build_preprocessor()), ("model", model)])
        for name, model in classifiers.items()
    }


def cross_validate_model(model, x_train, y_train, folds=CV_FOLDS):
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    scores = cross_validate(model, x_train, y_train, cv=cv, scoring=METRICS)
    row = {}
    for metric in METRICS:
        row[f"cv_{metric}_mean"] = scores[f"test_{metric}"].mean()
        row[f"cv_{metric}_std"] = scores[f"test_{metric}"].std()
    return row


def test_scores(model, x_test, y_test):
    predicted = model.predict(x_test)
    return {
        "test_accuracy": accuracy_score(y_test, predicted),
        "test_macro_f1": f1_score(y_test, predicted, average="macro"),
        "test_mcc": matthews_corrcoef(y_test, predicted),
        "test_roc_auc_ovr": roc_auc_score(
            y_test, model.predict_proba(x_test), multi_class="ovr", labels=model.classes_
        ),
    }


def select_best(cv_scores):
    """Pick the model by cross-validated macro-F1. Test scores are never used."""
    return max(cv_scores, key=lambda name: cv_scores[name]["cv_macro_f1_mean"])


# ---------- Charts ----------
def style_axes(ax, grid_axis):
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, colors=MUTED)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(INK)


def save_figure(fig, name):
    fig.savefig(RESULTS_DIR / name, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_data_overview(summary):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")

    bars = left.bar(CLASSES, summary["class_counts"].values(), width=0.6, color=BLUE)
    left.bar_label(bars, fmt="{:,.0f}", padding=3, color=INK)
    left.set_title("Records per class", loc="left")
    left.set_xlabel("Performance class (A = best)", color=MUTED)
    style_axes(left, "y")

    names = FEATURES[::-1]
    bars = right.barh(names, [summary["missing_percent"][n] for n in names],
                      height=0.6, color=BLUE)
    right.bar_label(bars, fmt="%.1f%%", padding=3, color=INK)
    right.set_title("Missing values per feature", loc="left")
    right.set_xlabel("Share of records (%)", color=MUTED)
    right.margins(x=0.12)
    style_axes(right, "x")
    save_figure(fig, "missing_and_classes.png")


def plot_model_comparison(table):
    metrics = [("test_accuracy", "Accuracy", BLUE),
               ("test_macro_f1", "Macro-F1", ORANGE),
               ("test_mcc", "MCC", AQUA)]
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    for i, (column, label, color) in enumerate(metrics):
        positions = [x + (i - 1) * 0.27 for x in range(len(table))]
        bars = ax.bar(positions, table[column], width=0.25, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=9, color=INK)
    ax.set_xticks(range(len(table)), table["model"])
    ax.set_ylim(0, 1)
    ax.set_title("Scores on the held-out 20% test set", loc="left")
    ax.legend(frameon=False, ncols=3, loc="upper right", labelcolor=INK)
    style_axes(ax, "y")
    save_figure(fig, "model_comparison.png")


def plot_confusion(matrix, name):
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#ffffff", BLUE])
    fig, ax = plt.subplots(figsize=(5.4, 5), layout="constrained")
    ax.imshow(shares, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{matrix[i, j]}\n{shares[i, j]:.0%}", ha="center",
                    va="center", color=INK)
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted class", color=MUTED)
    ax.set_ylabel("Actual class", color=MUTED)
    ax.set_title(f"{name}, held-out test set\n(count and share of actual class)", loc="left")
    style_axes(ax, "both")
    ax.grid(False)
    save_figure(fig, "confusion_matrix.png")


def plot_importance(importance, name):
    rows = importance[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    ax.barh([r["feature"] for r in rows], [r["mean"] for r in rows],
            xerr=[r["std"] for r in rows], height=0.6, color=BLUE,
            error_kw={"ecolor": MUTED, "elinewidth": 1})
    ax.set_xlabel("Drop in macro-F1 when the feature is shuffled", color=MUTED)
    ax.set_title(f"Permutation importance, {name}, test set", loc="left")
    style_axes(ax, "x")
    save_figure(fig, "feature_importance.png")


# ---------- Main ----------
def write_json(name, data):
    (RESULTS_DIR / name).write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    df = load_data()
    summary = summarize(df)
    write_json("dataset_summary.json", summary)
    plot_data_overview(summary)

    x_train, x_test, y_train, y_test = split_data(df)
    models = build_models()

    cv_scores = {}
    for name, model in models.items():
        cv_scores[name] = cross_validate_model(model, x_train, y_train)
        print(f"{name}: CV macro-F1 {cv_scores[name]['cv_macro_f1_mean']:.4f}", flush=True)
    best_name = select_best(cv_scores)
    print("Selected by CV macro-F1:", best_name)

    rows = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        rows.append({"model": name, **cv_scores[name], **test_scores(model, x_test, y_test)})
    table = pd.DataFrame(rows).sort_values(
        "cv_macro_f1_mean", ascending=False, ignore_index=True
    )
    table.to_csv(RESULTS_DIR / "model_comparison.csv", index=False,
                 float_format="%.4f", lineterminator="\n")
    plot_model_comparison(table)

    best = models[best_name]
    predicted = best.predict(x_test)
    matrix = confusion_matrix(y_test, predicted, labels=CLASSES)
    result = permutation_importance(
        best, x_test, y_test, scoring="f1_macro", n_repeats=10, random_state=SEED
    )
    importance = sorted(
        ({"feature": f, "mean": round(float(m), 4), "std": round(float(s), 4)}
         for f, m, s in zip(FEATURES, result.importances_mean, result.importances_std)),
        key=lambda row: row["mean"], reverse=True,
    )
    report = classification_report(y_test, predicted, labels=CLASSES, output_dict=True)
    write_json("best_model_report.json", {
        "model": best_name,
        "selected_by": f"highest mean macro-F1 in {CV_FOLDS}-fold cross-validation",
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "test_classification_report": {
            k: {m: round(float(v), 4) for m, v in r.items()} if isinstance(r, dict)
            else round(float(r), 4)
            for k, r in report.items()
        },
        "confusion_matrix": {"labels": CLASSES, "rows_are_actual": matrix.tolist()},
        "permutation_importance": importance,
    })
    plot_confusion(matrix, best_name)
    plot_importance(importance, best_name)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
