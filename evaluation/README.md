# Seven-day model evaluation

## Models and information available at the origin

The origin is the last observed sales date at close of day. A forecast targets the next seven calendar days for every selected product-store pair.

| Input | Definition |
|---|---|
| Seasonal naive | Sales seven days before each target date, which are observable at the forecast origin for all seven horizons |
| Sales lags | Lags of 1, 7, 14, and 28 relative to the first forecast date. Lag 1 is sales at the origin. The lag snapshot is shared by all seven horizons. |
| Rolling sales | Mean and population standard deviation over the 7 and 28 observed days ending at the origin, plus the count of nonzero days in the last 28 |
| Calendar | Target-date day of week, month, ISO week, event names and types, and the item's state SNAP flag. These assume the calendar is published before forecast issuance. |
| Prices | The recorded weekly price at the origin and its percentage difference, expressed as a fraction, from the mean price of the preceding 28 calendar days with at least seven known values. Missing prices remain missing. Price changes are a proxy for promotions. Future prices and separate promotion flags are excluded. |
| Identifiers and horizon | Store, item, state, category, department, and number of days after the origin |

A pooled LightGBM model uses the horizon as an input and predicts all seven days directly. Its policy uses the last 28-day average if the series had three or fewer nonzero days in that window. Predictions are clipped at zero and retain fractional expected units. The forecast output records when the sparse fallback was applied.

## Chronological protocol

The default compares two validation weeks and three test weeks. Each origin generates a full, nonoverlapping seven-day forecast. At each origin the LightGBM model is refit from the expanding history using only examples whose target dates are observed at that origin. The first origin must follow the item-selection period and have the configured minimum training history. All models are scored on identical targets.

The manifest recommends the model with lower validation WAPE, or lower validation MAE if WAPE is undefined. Ties favor seasonal naive. Test metrics report performance under weekly model updates, with the model settings and recommendation fixed from validation. After scoring, the saved LightGBM artifact is refit through the latest observed date for the prospective forecast. Both policies are emitted for comparison.

MAE and RMSE are in units. WAPE is total absolute error divided by total actual units. Signed bias is prediction minus actual, reported as average units and as a percentage of total actual units. WAPE and percentage bias are undefined when total actual units are zero and are left blank.

## Run outputs

| Output | Contents |
|---|---|
| `metrics.csv` | Aggregate metrics by chronological split and model |
| `metrics_by_series.csv` | Metrics by split, model, store, and product |
| `metrics_by_origin.csv` | Metrics by split, model, and forecast origin |
| `backtest.csv` | Each historical prediction, actual, horizon, model version, and training cutoff |
| `forecasts.csv` | Seven future dates per product-store and policy, with source, origin, version, and prediction method |
| `manifest.json`, `lightgbm.txt` | Data scope, feature schema, configuration, training cutoff, and reloadable model |

Synthetic outputs exercise the workflow. M5 results require the competition files and a real run. The current backtest assumes the input snapshot reflects the calendar and prices known at each origin. The M5 files lack publication timestamps and inventory balances, so this phase measures recorded unit sales and cannot verify stock availability.
