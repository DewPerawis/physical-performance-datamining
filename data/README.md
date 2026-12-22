# Dataset (not included)

`bodyPerformance.csv` is not part of this repository. The file was distributed as course material and its redistribution terms are uncertain, so only the code, the original Orange workflow, and the generated results are published.

## Reproducing the results

Place a compatible file at `data/bodyPerformance.csv`, then run `python src/analyze_and_train.py` from the project root. Git ignores CSV files in this folder.

## Expected schema

One row per person, 12 columns, with a header row. Feature values may be blank.

| Column | Type | Description |
|---|---|---|
| `age` | number | Age in years |
| `gender` | `M` / `F` | Gender |
| `height_cm` | number | Height (cm) |
| `weight_kg` | number | Weight (kg) |
| `body fat_%` | number | Body fat (%) |
| `diastolic` | number | Diastolic blood pressure |
| `systolic` | number | Systolic blood pressure |
| `gripForce` | number | Grip force |
| `sit and bend forward_cm` | number | Sit-and-bend-forward distance (cm) |
| `sit-ups counts` | number | Number of sit-ups |
| `broad jump_cm` | number | Broad jump distance (cm) |
| `class` | `A` / `B` / `C` / `D` | Performance grade, A is best |

## Public equivalent

The columns and row count match the public [Body Performance Data](https://www.kaggle.com/datasets/kukuroo3/body-performance-data) on Kaggle, which credits the Korea Sports Promotion Foundation.

The course version used to produce `results/` has 13,393 rows with 15% of the values missing in every feature. Results from a file without those gaps will differ from the published ones.
