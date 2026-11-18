# Weekly retail demand and inventory replay

Run from the project root with Python. The analysis uses only the standard library.

```powershell
python weekly_demand.py
```

Use `--sales` to point to a transaction CSV with `SKU` and ISO-formatted `Date_of_Sale` columns. Use `--holdout-weeks` to change the evaluation window and `--output` to change the results directory.

## Method

- **Demand and accuracy.** Each sales row counts as one transaction. The source provides no unit quantity. The replay aggregates complete Monday–Sunday weeks, fills absent SKU-weeks with zero, and evaluates SKUs observed before the holdout. It compares last week’s count, a four-week mean, a recency-weighted four-week mean, and an eight-week median. Initial per-SKU selection uses eight rolling one-week forecasts scored by MAE. Each holdout forecast uses only earlier actuals. Pooled MAPE excludes zero actuals and reports its denominator.
- **Stock risk.** Both policies start with one historical average week of stock plus a buffer equal to the rounded-up square root of average demand. Each orders up to two forecast weeks plus the same buffer. Orders arrive the following week and unmet demand is treated as lost sales. Opening stock below forecast demand flags stockout risk. Projected closing stock above one historical average week plus the buffer flags overstock risk. Actual weekly counts then determine simulated stockouts and excess stock.
- **Monitoring.** After each observed week, compare the latest four-week demand average to the preceding twelve weeks. An absolute shift of at least 30% raises a data-drift flag. Two consecutive four-week rolling MAEs above 1.5 times the active model’s validation MAE trigger retraining by model reselection. The reference MAE has a floor of one transaction. A candidate must reduce MAE by more than 5% on the most recent eight rolling validation weeks. Accepted switches take effect the following week and reset the rolling error window. Data-drift flags are diagnostic.

## Results on the bundled input

The default holdout covers 20 weeks beginning September 9, 2024 through the week beginning January 20, 2025. There are 1,440 SKU-weeks per policy.

| Method | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Last week (naive) | 7.24 | 9.11 | 18.30% |
| Four-week mean | 5.87 | 7.37 | 14.80% |
| Weighted four-week mean | 5.95 | 7.45 | 15.02% |
| Eight-week median | 5.81 | 7.38 | 14.37% |
| Initial selection held fixed per SKU | 5.93 | 7.50 | 14.79% |
| Adaptive selection | 5.95 | 7.49 | 14.88% |

Simulated stockouts occurred in 347 adaptive SKU-weeks and 389 naive SKU-weeks. Simulated excess stock occurred in 0 adaptive SKU-weeks and 29 naive SKU-weeks. These results describe the specified stock policy, lead time, and excess-stock limit in the replay.

The monitor triggered 117 reselections and accepted 51 switches. Compared with holding the initial selection fixed, retraining slightly improved RMSE and slightly worsened MAE and MAPE. The eight-week median had the lowest MAE and MAPE overall.

## Outputs

- `summary.json` contains the model comparison and stock simulation totals.
- `weekly_risk.csv` counts flagged SKUs and simulated stock outcomes per week and policy.
- `sku_weeks.csv` contains forecasts, stock movements, rolling error, and data-drift signals.
- `retraining.csv` records trigger weeks and model selection decisions.

The bundled transaction CSV comes from the reference repository by Nidhi Kambadkone, which credits the underlying dataset to Noir1112’s *Retail Sales Data 2025*. The weekly analysis is implemented in `weekly_demand.py`. [Reference repository](https://github.com/nidhik52/demand-forecasting-drift)
