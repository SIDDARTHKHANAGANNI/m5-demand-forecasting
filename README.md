# M5 Demand Forecasting: LightGBM vs Prophet

28-day daily unit-sales forecasting on the M5 Walmart dataset, with rolling-origin backtests and WAPE.

## Problem
Forecast daily item-level demand 28 days ahead. Data is intermittent (many zero-sales days), so MAPE fails. Metric: WAPE = sum(|actual - forecast|) / sum(actual).

## Data
- M5 Forecasting - Accuracy (Kaggle): sales, calendar, prices.
- Scope: store CA_1, top 500 items by sales. Model comparison on top 100 items (Prophet needs one fit per series per fold).

## Method
- **Backtest:** 4 rolling-origin folds, 28-day horizon, cutoffs d_1829, d_1857, d_1885, d_1913. No random split. Test-day features use only data up to cutoff.
- **Baselines:** naive, seasonal naive (7 days), 28-day moving average.
- **LightGBM:** one global model across all series. Features: calendar, events, SNAP, price, lags at least 28 days old (so no recursive forecasting), rolling stats, item/dept/category codes. Regression and Tweedie objectives, early stopping on last 28 days of train.
- **Prophet:** one model per series, weekly + yearly seasonality, event holidays, SNAP regressor.
- **Blend:** 0.5 LightGBM + 0.5 moving average. Weights fixed in advance, not tuned on test folds.

## Results (mean over 4 folds, 100 items)

| Model | Item-level WAPE | Bias |
|---|---|---|
| Blend (LightGBM + MA28) | 0.465 | n/a |
| LightGBM | 0.479 | +0.6% |
| LightGBM Tweedie | 0.482 | +0.2% |
| Moving avg 28 | 0.484 | -3.3% |
| Seasonal naive | 0.546 | -4.2% |
| Prophet | 0.555 | -6.3% |

Store-total WAPE (100 items summed per day): LightGBM 0.082, Prophet 0.096, Moving avg 0.177.
`run_backtest.py` reproduces LightGBM, moving average and blend within about 0.002 WAPE of the notebook numbers.

## Key findings
- LightGBM beats Prophet by about 14% at item level and 15% at store-total level.
- At item level LightGBM only ties the 28-day moving average. It wins on smooth series (WAPE 0.346 vs 0.391) and loses on zero-heavy ones (0.577 vs 0.559).
- By category, LightGBM wins HOUSEHOLD (0.436 vs 0.490). HOBBIES is hard for every model (about 0.80).
- Moving average wins on Monday and Friday.
- The blend works because the two models make different errors.
- Prophet under-forecasts (-6.3%). LightGBM is nearly unbiased.
- Tweedie objective gave no gain over regression here.

## Dashboard
![Overview](results/pbi_overview.png)
![Drill-down](results/pbi_drilldown.png)
![Error analysis](results/pbi_errors.png)
![Bias](results/pbi_bias.png)

Full `.pbix` in `powerbi/`.

## Limitations
- One store, 100 to 500 items. Results may differ across stores.
- 4 folds only, so fold-level results are noisy.
- Prophet compared on 100 series, not full set.
- Blend weights fixed at 0.5, not tuned.
- No hyperparameter search beyond basic tuning.

## Reproduce
1. Download M5 CSVs from Kaggle into `data/`.
2. `pip install -r requirements.txt`
3. Run notebooks 01 to 02 (data prep, EDA).
4. `python run_backtest.py` reproduces LightGBM, moving average and blend metrics.
5. Notebook 05 for Prophet (slow), 06 for error analysis and Power BI export.