# M5 inputs and data dictionary

Put the three M5 competition CSV files in `data/raw/m5/`. Obtain them from the [M5 competition data page](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) or the [University of Nicosia dataset archive](https://zenodo.org/records/10203108).

| Input | Required fields |
|---|---|
| `sales_train_evaluation.csv` | `store_id`, `item_id`, `state_id`, `cat_id`, `dept_id`, and contiguous `d_1` onward with nonnegative integer unit sales |
| `calendar.csv` | Unique `d` and `date`, `wm_yr_wk`, two optional-value event name/type pairs, and binary `snap_CA`, `snap_TX`, `snap_WI` |
| `sell_prices.csv` | `store_id`, `item_id`, `wm_yr_wk`, and finite positive `sell_price` |

| Stored table | Key | Contents |
|---|---|---|
| `series` | store, item | State, category, and department |
| `calendar` | day ID | ISO date, retail week, events, and state SNAP flags. Includes future rows supplied by the source. |
| `prices` | store, item, retail week | Weekly price for selected products when the source provides it |
| `sales` | store, item, ISO date | Observed units. Rows are limited to dates present in the sales input and the optional batch range. |
| `ingestion_runs` | run ID | Source, UTC timestamps, status, and JSON quality report |
| `dataset_scope` | singleton ID | Source, selection settings, and store-item IDs fixed on the first successful load |

The default scope ranks items separately in `CA_1` and `TX_1` by total sales across the first 365 days, breaking ties by item ID. Later evaluation origins must come after this selection period. Date-bounded ingestion uses inclusive bounds and refreshes the calendar, prices, and selected product dimensions from the supplied snapshot. Reusing a database requires the same source, selection configuration, and product scope.

Missing prices are retained as absent records. The report counts both missing-price days and positive-sales days without a price. Zero recorded sales are valid and can reflect lack of availability as well as lack of demand. M5 sales cannot establish whether an item was in stock.

Synthetic mode generates a deterministic fixture for plumbing and tests. Its reports carry the source label `synthetic`. The attributed weekly replay uses the separate `data/raw/sales_with_sku.csv` file.
