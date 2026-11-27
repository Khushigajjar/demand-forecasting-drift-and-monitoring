# API verification

| Check | Result |
|---|---|
| API test module | 5 passed |
| Full regression suite | 19 passed |
| Local Uvicorn | Ready on port 8000 using a synthetic model artifact |
| Swagger UI and ReDoc | Both returned HTTP 200 |
| Forecast issuance and retrieval | Seven saved predictions retrieved for `CA_1 / SYNTH_01` |
| Drift and filtered performance | Six monitored features and 140 matched observations for `CA_1` in the synthetic report |
| Retraining job | Accepted and recorded as blocked because post-training actuals were unavailable for the served model |

The automated tests use temporary artifacts and exercise horizon and identifier validation, missing forecasts, metadata, metrics with and without actuals, duplicate jobs, rejection, missing dependencies, and CORS. The live requests used the saved synthetic model and the separate synthetic monitoring replay. Docker was outside this verification.

```powershell
python -m pytest -q tests/test_api.py
python -m pytest -q
python -m api.proof
```
