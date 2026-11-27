# Endpoint overview

```mermaid
flowchart TB
    API[Retail forecasting API]
    API --> Ready["GET /health"]
    API --> Predict["POST /forecast"]
    API --> Saved["GET /forecast/{store_id}/{item_id}"]
    API --> Model["GET /models/current"]
    API --> Drift["GET /monitoring/drift"]
    API --> Error["GET /monitoring/performance"]
    API --> Queue["POST /retraining/trigger"]
    Queue --> Status["GET /retraining/status/{job_id}"]
```
