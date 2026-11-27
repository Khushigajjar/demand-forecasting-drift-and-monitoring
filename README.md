# Retail demand forecasting & inventory reinforcement learning

How much will each product sell, and how much stock should a retailer order before the next delivery? This project combines demand forecasting, model monitoring, and an interactive comparison of two replenishment policies.

## See it in action

**Demand overview** ranks the ten products with the most transactions in a selected week, shows a product's demand history alongside its four-week estimate, and flags simulated stock below expected demand.

![Streamlit demand overview with a top-products chart, demand history, and suggested orders](docs/figures/dashboard-demand.png)

**RL Inventory Replay** lets you pick a product and starting week, see both ordering decisions, then reveal the outcome and advance. Compare what each policy filled or missed, and track cumulative cost, fill rate, and stockouts.

![Streamlit inventory replay comparing Q-learning with the order-up-to rule](docs/figures/dashboard-replay.png)

### Run the local demo

From the repo root with Python 3.11 or newer:

```powershell
python -m pip install -r dashboard/requirements.txt
python -m inventory_rl
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Open the [local dashboard](http://127.0.0.1:8501/). It replays historical transactions with simulated stock and costs.

## What we built

```mermaid
flowchart LR
    CSV[Bundled transaction history] --> Weekly[Weekly demand estimates]
    Weekly --> Replay[Q-learning and order-up-to replay]
    Replay --> Dashboard[Streamlit dashboard]
    Weekly --> Dashboard
    Synthetic[Generated daily sales fixture] --> Daily[Seven-day forecasts]
    Daily --> Monitor[Drift monitoring and retraining gate]
    Daily --> API[FastAPI]
    Monitor --> API
```

The dashboard uses the weekly transaction data and saved RL replay. The separate daily forecasting workflow compares LightGBM with a seasonal-naive baseline, monitors feature drift and forecast error separately, and evaluates retraining candidates before promotion.

## Results

### Replenishment policy

The Q-learning agent chooses a stock target using current stock and recent demand. Orders arrive one week later. Training used earlier weeks, and the policy stayed frozen across the final **12 weeks and 72 SKUs**.

| Policy | Demand filled | SKU-weeks with stockouts | Simulated cost |
|---|---:|---:|---:|
| Order-up-to | 95.27% | 236 | 17,449 |
| Q-learning | 95.61% | 218 | 17,601 |

Q-learning avoided **18 stockout SKU-weeks** at **0.87% higher simulated cost**. Two additional seeds showed the same trade-off on this holdout.

![Held-out comparison of simulated cost, demand filled, and stockout weeks](docs/figures/inventory-rl.png)

### Demand forecasting and monitoring

The example below shows seven daily forecasts for one product and store from the **synthetic** FastAPI demo. The [monitoring chart](docs/figures/monitoring.png) shows feature drift alongside weekly forecast error. The [promotion chart](docs/figures/promotion.png) compares the incumbent and candidate on forward validation.

![Synthetic seven-day product forecast in predicted sales units](docs/figures/api/forecast-response.png)

## Data and technical details

The weekly experiment uses the bundled sales CSV, with one transaction counted as one unit of demand in the simulator. The dataset is credited to Noir1112's *Retail Sales Data 2025*. Daily forecasting and monitoring use generated data.

- [Forecasting pipeline, monitoring, and API walkthrough](FORECASTING.md)
- [Weekly forecasting experiment and data attribution](WEEKLY_ANALYSIS.md)
- [API setup and endpoint examples](api/README.md)
