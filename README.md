# Credit Card Customer Segmentation

This project segments credit-card customers using K-Means clustering. The notebook prepares and explores the customer data, trains a three-cluster model, adds cluster labels to the original records, and visualizes the clusters in 3D with PCA. A Streamlit app uses the saved model to predict the cluster for a customer entered through the form.

## Features used for clustering

- Average credit limit (`Avg_Credit_Limit`)
- Number of credit cards (`Total_Credit_Cards`)
- Yearly bank visits (`Total_visits_bank`)
- Yearly online visits (`Total_visits_online`)
- Yearly calls to the bank (`Total_calls_made`)

The features are standardized before clustering. `Sl_No` and `Customer Key` are identifiers, so they are not used as clustering features.

## Project files

- `Credit_card_kmeans.ipynb` — data exploration, model training, cluster summaries, and PCA visualization.
- `app.py` — Streamlit interface for predicting a customer's cluster.
- `credit_card_kmeans.joblib` — trained scikit-learn pipeline, including the scaler and K-Means model.
- `requirements.txt` — Python package dependencies.
- `Credit_Card.csv` — local source dataset used by the notebook; it is not required to run the app.

## Run the Streamlit app

From this directory, install the dependencies and start the app:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Enter the five feature values and select **Predict cluster**. The app displays the predicted cluster label and a short description of its customer profile. Keep `credit_card_kmeans.joblib` beside `app.py`.

## Cluster profiles

The following summaries describe the training dataset; values are feature means.

| Cluster | Customers | Avg. credit limit | Credit cards | Bank visits | Online visits | Calls |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 386 (58.5%) | 33,782 | 5.52 | 3.49 | 0.98 | 2.00 |
| 1 | 50 (7.6%) | 141,040 | 8.74 | 0.60 | 10.90 | 1.08 |
| 2 | 224 (33.9%) | 12,174 | 2.41 | 0.93 | 3.55 | 6.87 |

Cluster numbers are model labels, not rankings. The profiles are descriptive and should not be treated as definitive statements about an individual customer.

## Data and model handling

The notebook expects `Credit_Card.csv` in the same directory. Do not publish the dataset unless you have confirmed you are authorized to share it; it contains customer keys and credit-related data. Only load the Joblib model file from a trusted source.
