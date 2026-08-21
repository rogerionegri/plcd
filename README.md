# Sentinel-1 Binary Classification Workflow

This workflow trains and evaluates **binary classification models** using temporal **Sentinel-1 SAR VV and VH covariates**.

The workflow supports feature preprocessing based on **Sequential Forward Floating Selection (SFFS)** and **Principal Component Analysis (PCA)**.

---

## Requirements

### Python

Python **3.10 or later** is recommended.

### Required files

Before running the workflow, make sure the following files are available:

- `workflow_main.py` — main workflow script
- Input dataset in **Parquet** format
- `sffs.py` — local Python module exposing the `sffs` function

### Python dependencies

Install the required packages with:

```bash
pip install numpy pandas scipy scikit-learn scikit-learn-intelex imbalanced-learn joblib pyarrow
```

---

## Dataset Requirements

The input Parquet file must contain temporal Sentinel-1 covariates and the response variable used for classification.

### Sentinel-1 covariates

The workflow automatically identifies columns ending in:

```text
_VV
_VH
```

These columns represent the temporal sequence of Sentinel-1 **VV** and **VH** observations.

### Response variable

The input dataset must also contain:

```text
pseudosamples_rho2
```

which is used as the response variable for the binary classification problem.

---

## Configuration

Before running the workflow, edit the configuration variables at the beginning of `workflow_main.py`.

For example:

```python
fold = X
n_iter = X

file = "df_tk.parquet"

ROI = "TK"    # "TK" or "PA"
```

### Main parameters

| Parameter | Description |
|---|---|
| `fold` | Number of folds used by the workflow |
| `n_iter` | Number of iterations |
| `file` | Input Parquet dataset |
| `ROI` | Region of interest: `"TK"` or `"PA"` |

> **Important**
>
> `MODEL_DIR_PCA` currently contains an **absolute path**.  
> Update this variable before running the workflow on another computer or operating system.

---

## File Organization

The simplest setup is to place the required files in the same directory:

```text
project/
│
├── workflow_main.py
├── sffs.py
└── df_tk.parquet
```

Replace `df_tk.parquet` with the appropriate input dataset when necessary.

---

## Running the Workflow

Open a terminal in the directory containing the script and run:

```bash
python workflow_main.py
```

---

## Outputs

The workflow generates two main types of outputs.

### Trained models

Trained models are saved as:

```text
*.joblib
```

### Results

CSV files are generated containing:

- test-set evaluation metrics;
- predictions for the complete dataset.

Output filenames identify the **region of interest (ROI)** and the preprocessing strategy used by the experiment.

The preprocessing method is indicated as either:

```text
SFFS
```

or

```text
PCA
```

This makes it possible to distinguish results obtained using the different feature preprocessing approaches.

---

## Workflow Overview

The general processing sequence is:

```text
Parquet dataset
      │
      ▼
Sentinel-1 VV/VH temporal covariates
      │
      ▼
Feature preprocessing
   ┌──┴──┐
   │     │
 SFFS   PCA
   │     │
   └──┬──┘
      ▼
Binary classification
      │
      ▼
Model evaluation
      │
      ├──► Test metrics (.csv)
      │
      ├──► Full-dataset predictions (.csv)
      │
      └──► Trained models (.joblib)
```