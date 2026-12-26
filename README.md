# Islamabad House Price Prediction

A machine learning project that estimates house prices in Islamabad. It collects real listings from Zameen.com, cleans the data, trains six regression models, and gives the price estimate through a small desktop app.

## Results

CatBoost was the best of the six models on the test set:

| Model | MAE (PKR) | RMSE (PKR) | R² |
|---|---|---|---|
| CatBoost | 16,915,612 | 31,431,687 | 0.7624 |
| Gradient Boosting | 17,613,020 | 33,164,605 | 0.7355 |
| Random Forest | 17,560,623 | 34,065,085 | 0.7210 |
| XGBoost | 17,647,630 | 36,863,052 | 0.6732 |
| Decision Tree | 20,399,224 | 48,429,934 | 0.4360 |
| Linear Regression | 27,175,825 | 91,961,646 | -1.0336 |

On average, the estimate is about 17 million PKR away from the real price.

## Project structure

```
scraper.py          Collects listings from Zameen.com (Selenium + BeautifulSoup)
preprocess.py       Cleans the data, encodes locations, splits train and test
train_models.py     Trains six models, compares them, saves the best one
make_charts.py      Creates the charts in the charts/ folder
app.py              Desktop app (Tkinter) for price estimates
data/               Listings, cleaned data, train and test splits, results
models/             Saved best model (best_model.pkl)
charts/             Result charts
```

## How to run

Install the libraries:

```bash
pip install requests beautifulsoup4 lxml pandas selenium scikit-learn xgboost catboost joblib matplotlib
```

Then run the steps in order:

```bash
python scraper.py          # collect listings (needs Google Chrome)
python preprocess.py       # clean the data and split it
python train_models.py     # train and compare the models
python make_charts.py      # create the charts
python app.py              # open the price estimator
```

You can skip the scraper and use the included `data/islamabad_listings.csv`.

## Notes and limitations

- The model uses four inputs: area, bedrooms, bathrooms, and location.
- Listing prices are asking prices, not final sale prices.
- Built year was removed because the listings showed the posting date.
- Test set is 196 houses, so results are approximate.
- Zameen.com may block automated access. The scraper uses delays and a real browser to reduce this.

## Data source

Listings were collected from Zameen.com for academic use only.

