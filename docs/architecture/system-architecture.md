# System architecture

## Logical architecture

```mermaid
flowchart LR
    Client[User / client]

    subgraph API[FastAPI service]
        Routes["API routes and schemas<br/>GET /health<br/>POST /predict — public<br/>POST /users and POST /auth/login<br/>PATCH /users/{id} and DELETE /users/{id}<br/>POST /users/{id}/songs — JWT protected"]
        Inference["Prediction handler<br/>Feature mapping<br/>Random Forest inference<br/>Popularity response"]
        Auth["Authentication and domain logic<br/>JWT validation<br/>Owner / admin checks<br/>User and prediction services"]
        Repos["SQLAlchemy repositories<br/>UserRepository<br/>PredictionRepository"]
        Metrics["/metrics<br/>HTTP request metrics<br/>Prediction count and score distribution<br/>API process CPU and RAM"]
    end

    Model["Random Forest model<br/>random_forest.pkl<br/>Loaded when API starts"]
    DVC["DagsHub / DVC<br/>Versioned model artifact"]
    DB[("PostgreSQL<br/>Users<br/>User-associated saved predictions")]
    Prom[Prometheus]
    Grafana["Grafana dashboard<br/>Alert rules"]

    Client -->|HTTP requests| Routes
    Routes -->|POST /predict| Inference
    Inference -->|Inference| Model
    DVC -->|Retrieved by CI and packaged in image| Model
    Routes -->|JWT-protected user routes| Auth
    Auth --> Repos
    Repos -->|SQL| DB
    API -->|Expose metrics| Metrics
    Prom -->|Scrape /metrics every 5 seconds| Metrics
    Grafana -->|Query metrics| Prom
```

`POST /predict` currently returns the prediction without automatically saving it. A signed-in user can save a prediction through `POST /users/{id}/songs`. The API does not currently expose a route to retrieve prediction history.

## Physical deployment

```mermaid
flowchart TB
    DVC["DagsHub / DVC remote<br/>Model artifact and versioned data"]
    Actions["GitHub Actions<br/>Python 3.11 + uv<br/>Unit and integration tests<br/>Pull model, build image, smoke-test"]
    GHCR["GitHub Container Registry<br/>Versioned API image"]
    Operator["Operator<br/>Manually selects and pulls an image<br/>Starts Docker Compose on the VM"]

    DVC -->|DVC pull| Actions
    Actions -->|Publish after checks pass| GHCR
    GHCR -->|Image selection| Operator

    Client["User / client<br/>nattech.fib.upc.edu:40560"]

    subgraph VM["FIB Virtech VM — Docker host"]
        subgraph AppCompose["Application Compose stack"]
            API["FastAPI container<br/>VM port 8080<br/>API and Random Forest artifact"]
            DB[("PostgreSQL container<br/>Internal port 5432")]
            Volume[("Docker named volume<br/>Persistent PostgreSQL data")]
            API -->|SQL| DB
            DB --- Volume
        end

        subgraph MonitoringCompose["Monitoring Compose stack — separate project"]
            Prom["Prometheus container<br/>5-second scrape interval<br/>host.docker.internal:8080/metrics<br/>host-gateway mapping"]
            Grafana["Grafana container<br/>Dashboard and alert rules<br/>Port 3000"]
            Grafana -->|Queries Prometheus| Prom
        end

        Prom -->|Scrapes API through host gateway| API
    end

    Client -->|Reported FIB NAT mapping: external 40560 to VM 8080| API
    Operator -.->|Manual pull and Compose up| API
```

The repository contains the monitoring Compose and configuration files. Confirm that Prometheus and Grafana are running on the VM before describing VM monitoring as deployed. The API image delivery workflow publishes to GHCR; deployment to the VM is a manual step.
