# Daily forecasting fixture and data dictionary

Run `python -m ingestion` to generate and load a deterministic synthetic fixture. The weekly experiment uses the separate `data/raw/sales_with_sku.csv` file.

| Stored table | Key | Contents |
|---|---|---|
| `series` | store, item | State, category, and department |
| `calendar` | day ID | ISO date and retail week, with placeholder event and SNAP fields. Includes seven future days. |
| `prices` | store, item, retail week | Generated weekly price |
| `sales` | store, item, ISO date | Generated units within the optional batch bounds |
| `ingestion_runs` | run ID | Source, UTC timestamps, status, and JSON quality report |
| `dataset_scope` | singleton ID | Source, selection settings, and store-item IDs fixed on the first successful load |

The default scope ranks items separately in `CA_1` and `TX_1` by total sales across the first 365 days. Evaluation origins come after this selection period. Dates are inclusive. Reusing a database requires the same configuration and product scope.
