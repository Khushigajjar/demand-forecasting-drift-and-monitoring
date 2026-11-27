# Forecast monitoring and retraining

## Reproduce the charts

```powershell
python -m pip install -r requirements.txt
python -m monitoring.demo --figures docs/figures
```

The demo trains a model on synthetic history, then adds eight units per series per day after the training cutoff and raises the listed price by 35% from the next retail week. It replays forecast issuance weekly from the frozen incumbent, scores forecasts after actuals arrive, and evaluates a separately trained candidate. This is a controlled demonstration using synthetic inputs. Any measured scores describe this replay.

## Monitor an existing model

Use a bundle created with the current training command and keep the forecast CSVs issued by that bundle. Keep the original CSVs when new sales arrive. Supply them together so the monitor can evaluate consecutive weekly windows.

```powershell
python -m monitoring --artifact data/local/model_runs/RUN_ID --forecasts path/to/week1.csv path/to/week2.csv --output data/local/monitoring/RUN_DATE
```

Use `--source synthetic` for fixture data. The monitor reads the same database as training. `--as-of YYYY-MM-DD` limits the evaluation to actuals observed by that date. Use a distinct output directory for each report snapshot.

- **Feature drift.** Evidently compares origin price, relative price, sales lags, and rolling sales averages. It compares 14 recent days after training with the last 56 days of the frozen training reference. A two-sample KS p-value at or below 0.05 raises a warning. Samples are pooled, repeated observations may be correlated, and p-values are unadjusted across features. Treat warnings as investigation signals. [Evidently data drift documentation](https://docs.evidentlyai.com/metrics/preset_data_drift)
- **Forecast performance.** The monitor joins issued forecasts to actuals by store, product, and target date. It logs WAPE, MAE, and signed bias for each complete seven-day forecast. WAPE must exceed both a 25% relative increase and a five-percentage-point absolute increase over the reference in two consecutive weeks ending on the same weekday. Missing or zero-denominator weeks interrupt the streak.
- **Retraining.** Sustained error opens a candidate evaluation. Training labels stop at the trigger date. The next two weeks are reserved to compare the frozen incumbent and candidate on the same targets. Promotion requires at least 5% relative WAPE improvement and at most a five-percentage-point increase in absolute bias. If actuals for the gate are pending, the report records that status.

By default, the monitor records the decision without changing the active model. Pass `--promote-registry data/local/active.sqlite` to apply accepted decisions. The local registry compares the expected incumbent with the active path before committing the update. To serve the active bundle with the forecasting CLI, use `python -m models forecast --registry data/local/active.sqlite`. Preserve the artifact directories referenced by the registry.

Thresholds are in `configs/monitoring.toml`. The output directory contains the Evidently HTML report, metric CSVs, alerts, charts, and candidate scores and status when available. Historical Phase 2 backtest CSVs represent different fold model versions. Use the regular forecast command to issue forecasts for a single monitored version.
