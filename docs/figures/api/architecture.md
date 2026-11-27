# API architecture

```mermaid
flowchart LR
    Client[HTTP client or Swagger UI] --> API[FastAPI]
    Sales[(Phase 1 sales, calendar and prices)] --> Predict[Phase 2 features and inference]
    Artifact[(Model bundle or active registry)] --> Predict
    API --> Predict
    Predict --> Issued[(Saved forecast issuances)]
    Issued --> API
    Phase3[(Phase 3 report snapshots)] --> API
    API --> Queue[(SQLite job status)]
    Queue --> Monitor[Phase 3 monitoring and forward validation]
    Sales --> Monitor
    Issued --> Monitor
    Monitor --> Phase3
    Monitor -->|Accepted and enabled| Artifact
```
