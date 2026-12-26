# Falcon 9 first-stage landing prediction

I compared four classifiers on 90 historical flights for the IBM Applied Data Science Capstone. Each got 15 of 18 test flights right. The most common mistake was predicting a successful landing when the first stage was lost or no attempt was made.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data_Wrangling-150458?logo=pandas&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-EDA-003B57?logo=sqlite&logoColor=white)
![Plotly Dash](https://img.shields.io/badge/Plotly_Dash-Dashboard-3F4F75?logo=plotly&logoColor=white)
![Folium](https://img.shields.io/badge/Folium-Geospatial-77B829)

## Data sources

The collection notebooks explore SpaceX API records and Wikipedia launch tables. The classification notebook uses two IBM snapshots with 90 matching flight numbers and 83 input features. A label of 1 means a successful landing. A label of 0 covers failures and flights without an attempt. The Dash app uses a separate 56-row sample.

## Model Results

All four models correctly classified **15 of 18 test flights**. Each identified all 12 successful landings and incorrectly predicted success for three of the other six flights. Always predicting success would get 12 of 18 right.

| Classifier | Mean accuracy across 10 training folds | Test accuracy | F1 for successful landings |
| --- | ---: | ---: | ---: |
| Logistic regression | 84.64% | 15/18 (83.33%) | 0.889 |
| Support vector classifier | 82.14% | 15/18 (83.33%) | 0.889 |
| Decision tree | 87.68% | 15/18 (83.33%) | 0.889 |
| k-nearest neighbors | 84.82% | 15/18 (83.33%) | 0.889 |

The [evaluation notebook](SpaceX_Machine%20Learning%20Prediction_Part_5.ipynb) checks that the two IBM tables have matching flight numbers, then reserves 18 flights before scaling. On the remaining 72 flights, each cross-validation fold fits its own scaler inside a scikit-learn pipeline. The final pipeline refits on all 72 training flights and transforms the test rows with that same scaler.

The revised run uses scikit-learn 1.8.0, NumPy 2.3.5 and pandas 2.2.3. The split and decision tree use seed 2. The notebook prints the selected parameters and confusion matrices. Earlier versions scaled the full dataset before splitting and used inconsistent inputs for logistic regression.

One test flight changes accuracy by 5.56 percentage points. The split was reused while revising the analysis, and the precomputed features come from IBM. These results describe a historical course dataset. A prospective forecast would require a time-based evaluation and a check of which features were available before launch.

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
| **8. ML Prediction** | [`SpaceX_Machine Learning Prediction_Part_5.ipynb`](SpaceX_Machine%20Learning%20Prediction_Part_5.ipynb) | Splits the data before scaling, tunes four pipelines with 10-fold cross-validation and reports test accuracy, F1 and confusion matrices. |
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

Open the Part 5 prediction notebook in Jupyter and run all cells. It reads dataset_part_2.csv and dataset_part_3.csv from the working directory or downloads them from IBM. The separate visualization and mapping labs use JupyterLite. In local Jupyter, replace their JavaScript fetch calls with pandas.read_csv(URL).

### 3. Run the interactive dashboard

The app checks for spacex_launch_dash.csv beside the script, then loads the [IBM snapshot](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-DS0321EN-SkillsNetwork/datasets/spacex_launch_dash.csv) if the file is absent.

```bash
python spacex-dash-app.py
```

---

## Reproducibility limits

The exploratory notebook produces 80 columns. Part 5 uses the 83-column IBM snapshot directly. Rebuilding that snapshot from raw launches would require reconciling those feature definitions.

## Tech Stack

- **Data Collection & Storage:** `requests`, `BeautifulSoup4`, `sqlite3`, `ipython-sql`
- **Analysis & Visualization:** `pandas`, `NumPy`, `Matplotlib`, `Seaborn`, `Folium`
- **Dashboarding:** `Dash`, `Plotly Express`
- **Machine Learning:** `scikit-learn` (`StandardScaler`, `GridSearchCV`, `LogisticRegression`, `SVC`, `DecisionTreeClassifier`, `KNeighborsClassifier`)

---

## Credits

Completed as part of the **IBM Applied Data Science Capstone** (Coursera). Public launch data originates from the SpaceX API, Wikipedia's *List of Falcon 9 and Falcon Heavy launches*, and the IBM Skills Network course datasets.
