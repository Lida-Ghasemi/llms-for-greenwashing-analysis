# A Data-Driven Approach to Measuring Greenwashing with LLMs

This project uses large language models (LLMs) to quantify greenwashing in corporate reports. We extract environmental claims and actions as proxies for greenwashing and apply this framework to 50 oil and gas companies from around the world. We then use machine learning models to analyze which market features, measured between 2011 and 2020, are most associated with greenwashing.

## Reproducing the Results

To reproduce the main results, follow the steps below.

### Step 1: Compute greenwashing scores

Download the PDFs for each report type (`10-K`, `Annual`, and `Sustainability`) from [this folder](https://drive.google.com/drive/folders/1PD-rgGV6A6PjNA16WCBkN7K3SIn1xO9G?usp=sharing).

Then run:

`llm_for_greenwashing_calculation.py`

This script processes the reports and computes a greenwashing score for each document.

### Step 2: Fit predictive models

Once the greenwashing scores have been generated, run:

`fit_xgboost_for_analysis.py`

This script takes the greenwashing scores together with market features as input, fits XGBoost models, and analyzes which features are most strongly associated with greenwashing.
