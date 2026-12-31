# Single-molecule profiling of pancreatic enzyme activities for blood-based detection of pancreatic ductal adenocarcinoma

## Overview

This repository contains the Python scripts used for single-molecule enzyme activity analysis and prediction model construction in the study **Single-molecule profiling of pancreatic enzyme activities for blood-based detection of pancreatic ductal adenocarcinoma** by Shingo Sakamoto et al.

The study describes a blood-based approach for detecting pancreatic ductal adenocarcinoma (PDAC) using single-molecule enzyme activity profiling (SEAP).

The scripts cover the following analyses:

- Cluster analysis and quantification of DPP4 and FAPα activities
- Cluster analysis and quantification of chymotrypsinogen-derived activities
- Identification and quantification of CELA3A activity
- Construction of a random forest classifier
- Calculation of prediction scores using a trained classifier

The accompanying manuscript and supplementary materials describe the experimental procedures, study design, cohort characteristics, and statistical analyses.

## Repository structure

```text
.
├── CELA3A/
│   ├── main.py
│   ├── clustering.py
│   └── output.py
├── DPP4_FAP/
│   ├── main.py
│   ├── enhanced_histogram.py
│   ├── gaussian_fitting.py
│   ├── scatter_fitting.py
│   └── output.py
├── chymotrypsinogen/
│   ├── main.py
│   ├── clustering.py
│   ├── output.py
│   └── master_green_red.pkl
├── model_construction/
│   ├── model_construction.py
│   ├── main.py
│   └── set_constants.py
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

| Directory | Description |
|---|---|
| `DPP4_FAP` | Analysis of signals from DPP4 homodimers, DPP4–FAPα heterodimers, and FAPα homodimers |
| `chymotrypsinogen` | Cluster analysis of CTRB1- and CTRB2-derived signals |
| `CELA3A` | Identification and quantification of CELA3A-derived signals |
| `model_construction` | Random forest training, hyperparameter optimization, and prediction score calculation |

## Software requirements

The analyses were performed using Python 3.13. The table lists the principal packages and their versions in the supplied lock file.

| Software | Version |
|---|---|
| Python | 3.13 |
| NumPy | 2.4.5 |
| pandas | 3.0.3 |
| SciPy | 1.17.1 |
| scikit-learn | 1.8.0 |
| Matplotlib | 3.10.9 |
| seaborn | 0.13.2 |
| joblib | 1.5.3 |
| openpyxl | 3.1.5 |

The project dependencies are specified in `pyproject.toml`. The resolved dependency versions are recorded in `uv.lock`.

### Installation

Clone the repository:

```bash
git clone https://github.com/cosomil/early-detection-PDAC.git
cd early-detection-PDAC
```

If [uv](https://docs.astral.sh/uv/) is installed, create the Python environment and install the dependencies using the supplied lock file:

```bash
uv sync --frozen
```

Run the commands below from the repository root. If you have already installed the required packages in a separate Python environment, you can use `python` in place of `uv run python`.

## 1. Single-molecule enzyme activity analysis

The scripts in this section process fluorescence measurements exported from single-molecule enzyme activity assays. Each script prompts you for the path to one or more CSV files.

If you are starting with the sample-level measurements in `data_file_S1.xlsx`, proceed to Section 2.

### 1.1. Input data format

The three analysis scripts use the following columns in the primary CSV file.

| Column name | Description |
|---|---|
| `MultiPointIndex` | Index of the imaging field |
| `All_well_count` | Total number of chambers in the imaging field |
| `FITC_Sum` | Sum of green fluorescence intensities |
| `FITC_Max` | Maximum green fluorescence intensity |
| `FITC_Min` | Minimum green fluorescence intensity |
| `mCherry_Sum` | Sum of red fluorescence intensities |
| `mCherry_Max` | Maximum red fluorescence intensity |
| `mCherry_Min` | Minimum red fluorescence intensity |

CELA3A analysis requires additional columns, as described in Section 1.4.

The scripts process imaging fields with indices from 1 to 12 and include fields containing more than 5,000 chambers.

For each fluorescence channel, the scripts subtract the maximum and minimum intensities from the sum of the measured intensities.

```text
Green = FITC_Sum - FITC_Max - FITC_Min
Red = mCherry_Sum - mCherry_Max - mCherry_Min
```

### 1.2. DPP4 and FAPα analysis

```bash
uv run python DPP4_FAP/main.py
```

Enter the path to the input CSV file when prompted.

The script fits fluorescence intensity distributions and determines the boundaries used to classify fluorescent signals into three populations:

- DPP4 homodimers
- DPP4–FAPα heterodimers
- FAPα homodimers

The activity of each population is the number of signals assigned to that population divided by the total number of analyzed chambers.

The script calculates the DPP4/FAPα feature as follows:

```text
DPP4/FAPα =
    DPP4 homodimer activity
    / (DPP4 homodimer activity + DPP4–FAPα heterodimer activity)
```

The output field for this feature is `DPP4/FAP`.

### 1.3. Chymotrypsinogen analysis

```bash
uv run python chymotrypsinogen/main.py
```

Enter the path to the input CSV file when prompted.

The script combines the fluorescence measurements from the input sample with the reference measurements in `master_green_red.pkl`. It transforms the measurements into angular and radial coordinates, standardizes these coordinates, and performs k-means clustering with five clusters.

The script assigns cluster labels using predefined reference points. It then calculates enzyme activities using only the signals from the input sample.

The principal output variables are `CTRB1`, `CTRB2`, and `CTRB1/CTRB2`.

The `CTRB1/CTRB2` feature is the fraction of CTRB1-derived signals among all chymotrypsinogen-derived signals. Its denominator includes the CTRB2-B population. The separate `CTRB2` feature excludes CTRB2-B.

#### Reference dataset

The file `master_green_red.pkl` contains two columns of reference fluorescence measurements, `green` and `red`. These measurements support consistent cluster assignment across samples.

Keep this file in the `chymotrypsinogen` directory. The script loads it automatically.

### 1.4. CELA3A analysis

```bash
uv run python CELA3A/main.py
```

When prompted, enter the paths to the following files in order:

1. The fluorescence measurement CSV file
2. The corresponding filter CSV file

In addition to the common columns in Section 1.1, the fluorescence measurement file requires `CenterX`, `CenterY`, and `mCherry_mean`.

The filter file requires `MultiPointIndex`, `Center2X`, `Center2Y`, and `_6_spots_mean`.

The script matches fluorescence signals to the corresponding spatial measurements within each imaging field and applies the filtering criteria used in the study.

CELA3A activity is the number of filtered signals exceeding the green fluorescence intensity threshold divided by the total number of analyzed chambers. The threshold is specified in `CELA3A/output.py`.

### 1.5. Output files

Each analysis script generates two files in the directory containing the primary input CSV file.

| Output file | Description |
|---|---|
| `<input_filename>_result.csv` | Quantified enzyme activities and related measurements |
| `<input_filename>_scatter.png` | Scatter plot of fluorescence intensities |

The output filenames use the input filename without its extension.

## 2. Prediction model construction

### 2.1. Input variables

The random forest classifier uses four enzyme activity features.

| Feature | Column name in the Python scripts |
|---|---|
| DPP4/FAPα | `DPP4/FAP` |
| CTRB2 | `CTRB2` |
| CTRB1/CTRB2 | `CTRB1/CTRB2` |
| CELA3A | `CELA3A` |

The classifier uses these values directly without additional normalization or standardization.

### 2.2. Preparation of the training dataset

Prepare a CSV file containing one row per sample and the following header:

```csv
label,DPP4/FAP,CTRB2,CTRB1/CTRB2,CELA3A
```

Use `PC` for patients with PDAC and `non-PC` for control participants. The training script assigns 1 to samples labeled exactly `PC` and 0 to all other labels. Verify the labels before training.

#### Using the supplementary dataset

When preparing the training CSV from `data_file_S1.xlsx`, select the relevant samples, rename the feature columns, and convert the labels as shown below.

| Supplementary dataset | Model input |
|---|---|
| `DPP4/FAPα` | `DPP4/FAP` |
| `CTRB2` | `CTRB2` |
| `CTRB1/CTRB2` | `CTRB1/CTRB2` |
| `CELA3A` | `CELA3A` |
| `PDAC` in `label` | `PC` |
| `Control` in `label` | `non-PC` |

Check the units of the ratio columns as described below, then export the relevant columns as a CSV file.

#### Handling of ratio values

The single-molecule analysis scripts return `DPP4/FAP` and `CTRB1/CTRB2` as fractions (0–1). The supplementary dataset reports the two ratios as percentages (0–100).

To convert percentages to fractions, divide the values in these two columns by 100.

Use the same representation for each feature during model training and prediction. When applying a previously trained model, ensure that the input values follow the convention used during training.

#### Handling of repeated measurements

For samples measured more than once, the reported enzyme activities and ratios were averaged across measurements.

Ratios were calculated for individual measurements before averaging. Consequently, the reported mean ratio may differ from the ratio calculated using the corresponding mean enzyme activities. This applies to both DPP4/FAPα and CTRB1/CTRB2.

Use the reported ratio values directly for model construction and prediction, with the appropriate unit conversion where necessary.

### 2.3. Model training

```bash
uv run python model_construction/model_construction.py
```

When prompted:

1. Enter the path to the training CSV file.
2. Specify the output path for the trained model, for example, `model.pkl`.

The script optimizes hyperparameters by grid search using three repetitions of stratified five-fold cross-validation. The optimization metric is the area under the receiver operating characteristic curve (AUROC).

The search space is defined in `model_construction/set_constants.py`.

| Hyperparameter | Candidate values |
|---|---|
| `n_estimators` | 100, 200 |
| `max_depth` | 2, 3 |
| `max_features` | `sqrt`, `None` |
| `criterion` | `gini`, `entropy`, `log_loss` |
| `ccp_alpha` | 0.01, 0.02, 0.04, 0.08 |

The final model used in the study had the following settings:

```python
n_estimators = 100
max_depth = 3
max_features = "sqrt"
criterion = "entropy"
ccp_alpha = 0.01
random_state = 42
```

The training script uses `joblib` to save the fitted classifier together with the selected hyperparameters, feature names, class labels, random seed, and optimization metric.

## 3. Prediction score calculation

Prepare a CSV file with one row per sample and the following header:

```csv
DPP4/FAP,CTRB2,CTRB1/CTRB2,CELA3A
```

The `label` column is optional for prediction.

```bash
uv run python model_construction/main.py
```

When prompted:

1. Enter the path to the input CSV file.
2. Enter the path to the trained model file.

The script calculates the predicted probability of the positive class using the fitted classifier:

```python
y_score = model.predict_proba(df_X)[:, 1]
```

The script prints the prediction scores to the console in the same order as the samples in the input CSV file.

### Classification threshold

In the main analysis, the operating cutoff was selected using the validation set to achieve a prespecified specificity of at least 93%. The selected cutoff was **0.369** and was subsequently applied without modification to the independent early-stage test cohort.

| Prediction score | Classification |
|---|---|
| `> 0.369` | Positive |
| `≤ 0.369` | Negative |

The prediction script returns continuous scores. To obtain binary classifications, apply the following rule to the unrounded scores:

```python
y_pred = (y_score > 0.369).astype(int)
```

## 4. Assessment of robustness to random seed selection

To assess the robustness of the prediction model to algorithmic randomness, the random forest classifier was retrained using ten different random seeds (`random_state` = 40–49).

The training and validation datasets and the selected model hyperparameters were held constant across all runs. Only the `random_state` parameter of the random forest classifier was varied. Hyperparameter optimization was not repeated for each seed.

For each run, the operating cutoff was selected in the validation set using the same specificity criterion as in the main analysis. The corresponding ROC curves and performance metrics are presented in Figure S32 of the supplementary materials.

The following example calculates the validation scores for each seed using the fixed training features (`X_train`), training labels (`y_train`), and validation features (`X_validation`).

```python
from sklearn.ensemble import RandomForestClassifier

scores_by_seed = {}
for seed in range(40, 50):
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        max_features="sqrt",
        criterion="entropy",
        ccp_alpha=0.01,
        random_state=seed,
    )
    model.fit(X_train, y_train)
    scores_by_seed[seed] = model.predict_proba(X_validation)[:, 1]
```

## 5. Data availability

The sample-level enzyme activity measurements and prediction scores supporting the findings of this study are provided in the supplementary data file (`data_file_S1.xlsx`).

The reference fluorescence dataset required for chymotrypsinogen cluster analysis is included in this repository.

Additional information is provided in the Data and materials availability section of the manuscript.

## 6. Citation

If you use this code in your research, please cite the accompanying article and the archived version of this repository.

### Article

Sakamoto, S. et al. *Single-molecule profiling of pancreatic enzyme activities for blood-based detection of pancreatic ductal adenocarcinoma.*

DOI: [To be added upon publication]

### Software

Sakamoto, S. et al. *Single-molecule profiling of pancreatic enzyme activities for blood-based detection of pancreatic ductal adenocarcinoma: Analysis code.*

GitHub: https://github.com/cosomil/early-detection-PDAC

Zenodo DOI: [To be added upon archival]
