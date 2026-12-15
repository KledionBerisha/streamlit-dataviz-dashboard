# Automate & Visualize Your Data

A Streamlit dashboard that turns any CSV into charts. Upload a file, and the app detects
which columns are numeric, categorical or dates, then builds the visualizations from
Kaggle's [Data Visualization](https://www.kaggle.com/learn/data-visualization) course
(seaborn) automatically.

**Live app:** _add your Streamlit Cloud link here_

## Features

| Tab | What it shows | Course lesson |
|---|---|---|
| ⚡ Auto dashboard | Charts generated with no input: trend over time, strongest correlation (regplot), distribution of the target, bar chart of the most informative category, correlation heatmap | all |
| 🔎 Overview | Data preview, column profile (type, unique values, missing %), summary statistics | — |
| 📈 Trends | `lineplot`, one or more series, optional split by category | Line Charts |
| 📊 Relationships | `scatterplot` (colored by category), `regplot`, `lmplot` | Scatter Plots |
| 📉 Distributions | `histplot`, `kdeplot`, 2D KDE `jointplot` | Distributions |
| 🧩 Categories | `barplot` (mean/median/sum/count) by a category or row label (e.g. `Month`, `Platform`), `swarmplot` | Bar Charts, Scatter Plots |
| 🔥 Heatmap | `heatmap` of the table as-is (like `sns.heatmap(flight_data, annot=True)`), the correlation matrix, or any pivot table | Bar Charts and Heatmaps |

Also: delimiter auto-detection (`,` `;` tab `|`), European decimal commas, automatic date
parsing, a sidebar filter on any categorical column, and a download of the filtered data.
If one chart can't be drawn for an uploaded file, the app shows a warning for that chart
and keeps the rest of the dashboard working.

## Sample data (for testing)

Every CSV in `data/` appears in the sidebar's sample picker automatically. The bundled files
are the Kaggle course datasets ([alexisbcook/data-for-datavis](https://www.kaggle.com/datasets/alexisbcook/data-for-datavis))
plus seaborn's `flights.csv`:

| File | Rows | Good for |
|---|---|---|
| `insurance.csv` | 1,338 | scatter, regplot, lmplot, swarm, distributions, bar, heatmap |
| `spotify.csv` | 366 | line chart (daily streams per song) |
| `museum_visitors.csv` | 59 | line chart |
| `fifa.csv` | 286 | line chart (rankings over time) |
| `flight_delays.csv` | 12 | bar chart by month, heatmap of the table, line chart |
| `ign_scores.csv` | 21 | heatmap of platform × genre, bar chart by platform |
| `candy.csv` | 83 | scatter, regplot, lmplot, swarm |
| `iris.csv` (+ `iris_setosa/versicolor/virginica.csv`) | 150 | histplot, kdeplot, jointplot |
| `cancer.csv` (+ `cancer_b.csv`, `cancer_m.csv`) | 569 | histplot, kdeplot by diagnosis |
| `flights.csv` | 144 | line chart, year × month heatmap |

To refresh the Kaggle files (needs a Kaggle API token in `~/.kaggle/`):

```bash
uvx --with six kaggle datasets download -d alexisbcook/data-for-datavis --unzip -p data/
```

To test the upload, download any file and drop it into **Upload a CSV file** in the sidebar.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Push this repo to GitHub (public).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub.
3. **Create app → Deploy a public app from GitHub**: repository `KledionBerisha/streamlit-dataviz-dashboard`, branch `main`, main file `app.py`.
4. (Optional) set a custom URL, e.g. `kledion-dataviz.streamlit.app`, then **Deploy**.

## Tech

Python · Streamlit · pandas · seaborn · matplotlib
