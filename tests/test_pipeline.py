import csv
import json
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import analyze_and_train as pipeline  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ["missing_and_classes.png", "model_comparison.png",
           "confusion_matrix.png", "feature_importance.png"]

# Built from parts so that this file does not contain the strings itself.
PERSONAL = ["/" + "Users/", "C:" + "\\" + "Users", "cinna" + "morix", "66" + "88", "@" + "student"]


def read_table():
    with open(RESULTS / "model_comparison.csv", encoding="utf-8", newline="") as f:
        return {row["model"]: row for row in csv.DictReader(f)}


def read_json(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


class WorkflowTests(unittest.TestCase):
    def test_is_valid_xml_with_all_widgets(self):
        root = ET.parse(ROOT / "workflows" / "project1_tree.ows").getroot()
        self.assertEqual(root.tag, "scheme")
        self.assertEqual(len(root.findall("./nodes/node")), 17)

    def test_uses_a_relative_data_path(self):
        text = (ROOT / "workflows" / "project1_tree.ows").read_text(encoding="utf-8")
        self.assertIn("'../data/bodyPerformance.csv'", text)
        for value in PERSONAL:
            self.assertNotIn(value, text)


def make_synthetic_dataset(n_rows=200, seed=42):
    """Balanced A-D data with the real 12 columns and about 15% missing values.

    Each class shifts the feature means, so a working model can beat chance.
    """
    rng = np.random.default_rng(seed)
    grade = np.arange(n_rows) % 4  # 0 = A (best) ... 3 = D
    # feature: (mean, spread, shift per grade)
    numerical = {
        "age": (37, 12, 1), "height_cm": (168, 8, 0), "weight_kg": (67, 11, 2),
        "body fat_%": (20, 6, 3), "diastolic": (79, 10, 0), "systolic": (130, 14, 0),
        "gripForce": (40, 9, -2), "sit and bend forward_cm": (22, 6, -6),
        "sit-ups counts": (50, 10, -9), "broad jump_cm": (205, 30, -12),
    }
    df = pd.DataFrame({
        name: rng.normal(mean, spread, n_rows) + shift * grade
        for name, (mean, spread, shift) in numerical.items()
    })
    df.insert(1, "gender", rng.choice(["M", "F"], n_rows))
    df = df.mask(rng.random(df.shape) < 0.15)
    df["class"] = np.array(list("ABCD"))[grade]
    return df


class DatasetTests(unittest.TestCase):
    def test_raw_dataset_is_not_in_the_repository(self):
        self.assertFalse((ROOT / "data" / "bodyPerformance.csv").exists())
        ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn("data/*.csv", ignored)

    def test_missing_dataset_has_a_helpful_error(self):
        with self.assertRaises(FileNotFoundError) as caught:
            pipeline.load_data(ROOT / "data" / "does-not-exist.csv")
        self.assertIn("data/README.md", str(caught.exception))
        self.assertIn("intentionally excluded", str(caught.exception))

    def test_load_data_reads_a_supplied_file(self):
        df = make_synthetic_dataset(20)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.csv"
            df.to_csv(path, index=False)
            pd.testing.assert_frame_equal(pipeline.load_data(path), df)

    def test_data_readme_documents_every_column(self):
        text = (ROOT / "data" / "README.md").read_text(encoding="utf-8")
        for column in pipeline.FEATURES + ["class"]:
            self.assertIn(f"`{column}`", text)

    def test_summarize_counts_rows_classes_and_missing_values(self):
        df = make_synthetic_dataset()
        summary = pipeline.summarize(df)
        self.assertEqual((summary["rows"], summary["columns"]), (200, 12))
        self.assertEqual(summary["class_counts"], dict.fromkeys("ABCD", 50))
        self.assertEqual(summary["missing_count"]["gender"], int(df["gender"].isna().sum()))
        self.assertEqual(summary["rows_without_missing_values"], len(df.dropna()))

    def test_split_is_stratified_and_disjoint(self):
        x_train, x_test, y_train, y_test = pipeline.split_data(make_synthetic_dataset())
        self.assertEqual((len(x_train), len(x_test)), (160, 40))
        self.assertFalse(set(x_train.index) & set(x_test.index))
        self.assertEqual(y_train.value_counts().to_dict(), dict.fromkeys("ABCD", 40))
        self.assertEqual(y_test.value_counts().to_dict(), dict.fromkeys("ABCD", 10))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split = pipeline.split_data(make_synthetic_dataset(600))

    def test_preprocessing_learns_from_training_rows_only(self):
        x_train, x_test, _, _ = self.split
        prep = pipeline.build_preprocessor().fit(x_train)
        medians = prep.named_transformers_["numerical"]["impute"].statistics_
        self.assertEqual(list(medians), list(x_train[pipeline.NUMERICAL].median()))

        # A row is transformed the same way whatever else is in the test set.
        alone = prep.transform(x_test.iloc[[0]])
        together = prep.transform(x_test)[[0]]
        self.assertTrue((alone == together).all())

    def test_preprocessing_removes_missing_values(self):
        x_train, x_test, _, _ = self.split
        self.assertTrue(x_test.isna().any().any())
        output = pipeline.build_preprocessor().fit(x_train).transform(x_test)
        self.assertEqual(output.shape, (len(x_test), 12))
        self.assertFalse((output != output).any())

    def test_every_model_trains_and_beats_chance(self):
        x_train, x_test, y_train, y_test = self.split
        models = pipeline.build_models()
        self.assertEqual(len(models), 5)
        for name, model in models.items():
            with self.subTest(model=name):
                model.fit(x_train, y_train)
                scores = pipeline.test_scores(model, x_test, y_test)
                self.assertGreater(scores["test_accuracy"], 0.3)

    def test_cross_validation_returns_all_metrics(self):
        x_train, _, y_train, _ = self.split
        model = pipeline.build_models()["Logistic Regression"]
        scores = pipeline.cross_validate_model(model, x_train, y_train, folds=2)
        self.assertEqual(len(scores), 8)
        self.assertTrue(all(value == value for value in scores.values()))

    def test_best_model_is_selected_by_cross_validated_f1(self):
        scores = {"low": {"cv_macro_f1_mean": 0.4}, "high": {"cv_macro_f1_mean": 0.6}}
        self.assertEqual(pipeline.select_best(scores), "high")


class ResultTests(unittest.TestCase):
    def test_files_exist(self):
        for name in FIGURES + ["dataset_summary.json", "model_comparison.csv",
                               "best_model_report.json"]:
            with self.subTest(file=name):
                self.assertGreater((RESULTS / name).stat().st_size, 0)

    def test_saved_summary_is_consistent(self):
        summary = read_json("dataset_summary.json")
        self.assertEqual((summary["rows"], summary["columns"]), (13393, 12))
        self.assertEqual(sum(summary["class_counts"].values()), summary["rows"])
        self.assertEqual(set(summary["missing_count"]), set(pipeline.FEATURES))
        self.assertEqual(set(summary["missing_count"].values()), {2009})

    def test_best_model_was_selected_by_cross_validation(self):
        table = read_table()
        best = max(table, key=lambda name: float(table[name]["cv_macro_f1_mean"]))
        self.assertEqual(read_json("best_model_report.json")["model"], best)

    def test_report_agrees_with_table_and_confusion_matrix(self):
        report = read_json("best_model_report.json")
        matrix = report["confusion_matrix"]["rows_are_actual"]
        total = sum(map(sum, matrix))
        accuracy = sum(matrix[i][i] for i in range(4)) / total
        self.assertEqual(total, report["test_rows"])
        self.assertAlmostEqual(
            accuracy, float(read_table()[report["model"]]["test_accuracy"]), places=4)


class ReadmeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.readme = (ROOT / "README.md").read_text(encoding="utf-8")

    def test_table_matches_results(self):
        rows = re.findall(r"^\| \**([^|*]+?)\** \| ([\d.]+) ± ([\d.]+) \|(.+)\|$",
                          self.readme, re.M)
        shown = {name: [mean, std, *(v.strip() for v in rest.split("|"))]
                 for name, mean, std, rest in rows}
        expected = {
            name: [row[c] for c in ("cv_macro_f1_mean", "cv_macro_f1_std", "test_accuracy",
                                    "test_macro_f1", "test_mcc", "test_roc_auc_ovr")]
            for name, row in read_table().items()
        }
        self.assertEqual(shown, expected)

    def test_embeds_every_figure(self):
        for name in FIGURES:
            self.assertIn(f"(results/{name})", self.readme)

    def test_has_no_personal_data(self):
        for value in PERSONAL:
            self.assertNotIn(value, self.readme)


if __name__ == "__main__":
    unittest.main()
