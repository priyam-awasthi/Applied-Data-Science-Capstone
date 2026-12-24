# Falcon 9 First Stage Landing Prediction

**End-to-end data science capstone predicting whether SpaceX's Falcon 9 first stage will land successfully — built for the IBM Applied Data Science Professional Certificate.**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data_Wrangling-150458?logo=pandas&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-EDA-003B57?logo=sqlite&logoColor=white)
![Plotly Dash](https://img.shields.io/badge/Plotly_Dash-Dashboard-3F4F75?logo=plotly&logoColor=white)
![Folium](https://img.shields.io/badge/Folium-Geospatial-77B829)

SpaceX advertises Falcon 9 launches at roughly \$62M versus \$165M+ for competing providers largely because it recovers and reuses the first stage. This project collects public launch data, explores what drives successful recoveries using SQL, visualization, and geospatial mapping, serves an interactive Plotly Dash dashboard, and compares tuned binary classifiers predicting landing outcome (`class = 1` for success, `0` for failure or no attempt).

---

## Pipeline Overview

```text
SpaceX REST API ──┐
                  ├──► Data Wrangling ──► SQLite & Visual EDA ──► Feature Engineering ──► Tuned Classifiers
Wikipedia HTML  ──┘     (90 launches)      + Folium Maps          (1-hot, 83 cols)        (10-fold CV + Test)
                                              │
                                              └──► Interactive Plotly Dash App (spacex-dash-app.py)
```

---

## Model Results

All models were trained on the same **80/20 train/test split** (`random_state=2`: **72 training / 18 test** launches) after `StandardScaler` normalization, with hyperparameters tuned via 10-fold `GridSearchCV` in [`SpaceX_Machine Learning Prediction_Part_5.ipynb`](SpaceX_Machine%20Learning%20Prediction_Part_5.ipynb).

| Model | Best Hyperparameters | 10-Fold CV Accuracy | Test Accuracy (n=18) |
|---|---|---:|---:|
| **Logistic Regression** | `C=0.01`, `penalty='l2'`, `solver='lbfgs'` | 84.64% | **83.33%** |
| **Support Vector Machine (SVC)** | `C=1.0`, `gamma≈0.0316`, `kernel='sigmoid'` | 84.82% | **83.33%** |
| **k-Nearest Neighbors (kNN)** | `n_neighbors=10`, `p=1`, `algorithm='auto'` | 84.82% | **83.33%** |
| **Decision Tree** | `criterion='entropy'`, `max_depth=8`, `max_features='sqrt'`, `min_samples_leaf=4`, `min_samples_split=5`, `splitter='random'` | **87.68%** | 66.67% |

### Takeaways & Evaluation Notes

- **Three-way tie on held-out test data:** Logistic Regression, SVC, and kNN all achieved **83.33%** (15/18) on the test set with tight CV-to-test agreement (~1.3–1.5 pp gap).
- **Decision Tree overfitting / sensitivity:** Although the Decision Tree topped 10-fold CV at **87.68%**, it dropped to **66.67%** (12/18) on the test set—a 21 pp gap highlighting high variance on a small 90-row dataset. In addition, 3,240 of 6,480 grid-search fits failed due to `max_features='auto'` being unsupported in newer scikit-learn releases.
- **Test-set granularity:** With only 18 test launches, a single misclassified flight shifts test accuracy by **5.56 pp**, so these scores should be read as directional comparisons rather than tight benchmarks.

---

## Project Components

| Stage | File | What It Does |
|---|---|---|
| **1. API Collection** | [`jupyter-labs-spacex-data-collection-api.ipynb`](jupyter-labs-spacex-data-collection-api.ipynb) | Queries the SpaceX API launch snapshot, enriches booster/payload/launchpad/core fields, filters out Falcon 1 (leaving 90 Falcon 9 launches), and inspects missing values. |
| **2. Web Scraping** | [`jupyter-labs-webscraping.ipynb`](jupyter-labs-webscraping.ipynb) | Scrapes historical Falcon 9 and Falcon Heavy launch tables from a pinned Wikipedia revision using `requests` and `BeautifulSoup` (`extract_column_from_head`, date/mass/orbit parsers). |
| **3. Data Wrangling** | [`labs-jupyter-spacex-Data wrangling.ipynb`](labs-jupyter-spacex-Data%20wrangling.ipynb) | Profiles launch site counts, orbit distributions, and raw landing outcomes, then engineers the binary `Class` target label (`66.67%` overall success rate). |
| **4. SQL EDA** | [`jupyter-labs-eda-sql-coursera_sqllite.ipynb`](jupyter-labs-eda-sql-coursera_sqllite.ipynb) | Loads the SpaceX CSV into **SQLite** (`my_data1.db`, via `sqlite3` and `ipython-sql`) and runs analytical queries covering payloads, mission outcomes, 2015 drone-ship failures, and outcome rankings. |
| **5. Visual EDA & Features** | [`edadataviz.ipynb`](edadataviz.ipynb) | Builds Matplotlib/Seaborn plots across flight number, payload mass, launch site, orbit type, and yearly success trend; one-hot encodes categorical columns (`get_dummies`, 80 columns) and casts features to `float64`. |
| **6. Geospatial Analysis** | [`lab_jupyter_launch_site_location.ipynb`](lab_jupyter_launch_site_location.ipynb) | Maps all four launch sites with **Folium** (`MarkerCluster`, success/failure markers, proximity circles) and computes great-circle distances (Haversine) to nearby coastline/infrastructure. |
| **7. Interactive Dashboard** | [`spacex-dash-app.py`](spacex-dash-app.py) | Serves a **Plotly Dash** app with a launch-site dropdown, payload mass range slider (`0–10,000 kg`), site success pie chart, and payload-vs-outcome scatter plot colored by booster version category. |
| **8. ML Prediction** | [`SpaceX_Machine Learning Prediction_Part_5.ipynb`](SpaceX_Machine%20Learning%20Prediction_Part_5.ipynb) | Standardizes the 83-feature dataset (`dataset_part_3.csv`), tunes Logistic Regression, SVC, Decision Tree, and kNN with 10-fold `GridSearchCV`, plots confusion matrices, and compares test accuracies. |

---

## Verified Data Highlights

From the wrangling and SQLite EDA notebooks:

- **Dataset size:** 90 Falcon 9 launches (`dataset_part_2.csv`) with a **66.7%** landing success rate (60 successful, 30 failed or no attempt).
- **Launches by site (Falcon 9 dataset):** `CCAFS SLC 40` (**55**), `KSC LC 39A` (**22**), `VAFB SLC 4E` (**13**).
- **Top orbits:** `GTO` (27), `ISS` (21), `VLEO` (14), `PO` (9), `LEO` (7), `SSO` (5), `MEO` (3), plus `GEO`, `ES-L1`, `HEO`, and `SO` (1 each).
- **Landing outcomes:** `True ASDS` (41), `None None` (19), `True RTLS` (14), `False ASDS` (6), `True Ocean` (5), `False Ocean` (2), `None ASDS` (2), `False RTLS` (1).
- **SQLite historical table (`SPACEXTBL`):** **619,967 kg** total payload mass; `F9 v1.1` average payload **2,928.4 kg**; first successful ground-pad landing on **`2015-12-22`**; both 2015 drone-ship failures occurred at `CCAFS LC-40` (`F9 v1.1 B1012` in Jan, `F9 v1.1 B1015` in Apr).

---

## Running Locally

### 1. Install Dependencies

```bash
git clone https://github.com/priyam-awasthi/Applied-Data-Science-Capstone.git
cd Applied-Data-Science-Capstone
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy matplotlib seaborn scikit-learn requests beautifulsoup4 ipython-sql prettytable folium dash plotly jupyter
```

### 2. Run the Notebooks

```bash
jupyter lab
```

> **Note on JupyterLite / Pyodide notebooks:** Three notebooks (`edadataviz.ipynb`, `lab_jupyter_launch_site_location.ipynb`, and `SpaceX_Machine Learning Prediction_Part_5.ipynb`) were originally executed in the IBM JupyterLite (Pyodide) environment and use `from js import fetch` to download remote CSVs. To run them in standard local Jupyter, replace the `fetch` cells with `pd.read_csv(URL)`.

### 3. Run the Interactive Dash App

[`spacex-dash-app.py`](spacex-dash-app.py) expects `spacex_launch_dash.csv` in the same directory (not committed to this repository; sourced from the IBM lab assets):

```bash
python spacex-dash-app.py
```

---

## Limitations & Next Steps

- **Small sample size:** 90 launches (18 test) limits statistical confidence and causes high variance in tree-based models. Expanding the dataset with newer Falcon 9 launches from the SpaceX API or Wikipedia would yield stronger evaluation.
- **Decision Tree grid:** Remove deprecated `max_features='auto'` from the parameter grid so all hyperparameter combinations evaluate cleanly in modern scikit-learn.
- **Dashboard & feature parity:** Commit the intermediate CSV snapshots or a single reproducible download script, and align `edadataviz.ipynb`'s 80-column feature matrix with the 83-column `dataset_part_3.csv` consumed by Part 5.
- **Additional metrics:** Add precision, recall, F1, and ROC-AUC (or repeated stratified k-fold CV) alongside accuracy to evaluate landing predictions more reliably.

---

## Tech Stack

- **Data Collection & Storage:** `requests`, `BeautifulSoup4`, `sqlite3`, `ipython-sql`
- **Analysis & Visualization:** `pandas`, `NumPy`, `Matplotlib`, `Seaborn`, `Folium`
- **Dashboarding:** `Dash`, `Plotly Express`
- **Machine Learning:** `scikit-learn` (`StandardScaler`, `GridSearchCV`, `LogisticRegression`, `SVC`, `DecisionTreeClassifier`, `KNeighborsClassifier`)

---

## Credits

Completed as part of the **IBM Applied Data Science Capstone** (Coursera). Public launch data originates from the SpaceX API, Wikipedia's *List of Falcon 9 and Falcon Heavy launches*, and the IBM Skills Network course datasets.
