# Mobile Sales Data Science Analysis

This repository contains the mobile-phone listing analysis for the Data Science Lab assignment.

## Dataset source
The analysis uses the public Flipkart mobile listing CSV from:
https://github.com/kaushalgarsaniya/Flipkart-Mobile-Sales-EDA

Download the source data into `data/raw/mobile_sales_dataset.csv` with:
```cmd
python download_mobile_dataset.py
```
The raw downloaded CSV is not bundled here; the downloader retrieves it when needed.

## Run the analysis (Windows)
```cmd
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python download_mobile_dataset.py
python run_mobile.py
```
You can also double-click `run_mobile.bat` after installing dependencies and downloading the dataset.

## Questions covered
1. Brand with the most distinct mobile models.
2. Top 10 mobile variants by selling price.
3. Average selling price by brand.
4. Average discount percentage by brand.
5. Average ratings compared with average prices.
6. Storage capacity versus selling price.
7. Largest discount amounts and percentages.
8. Best RAM/storage balance using rating and price percentiles.
9. Value-for-money score using rating, discount, storage, RAM and inverse price.
10. Exploratory Good Product proxy and factor correlations.

## Outputs
- `results/mobile/`: question-wise CSV tables.
- `results/figures/`: charts for this section.

## Methodology notes
Duplicate colour listings are grouped by brand, model, RAM and storage. RAM/storage are normalized to GB. Discount is original price minus selling price. Q8 and Q9 use custom percentile/min-max scoring rules. The source has no original Good Product target, so Q10 creates a heuristic label (rating at or above the median and price at or below the median); the correlations are partly circular and are descriptive only. This dataset is a historical listing snapshot, not a live sales feed.
