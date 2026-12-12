# MLOps_AlgoRhythm

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

# MLOps_AlgoRhythm

A reproducible Machine Learning project for predicting the popularity score of Spotify tracks using audio features and selected track metadata.

## Project overview

This project studies whether audio features and track metadata can predict a Spotify popularity score from 0 to 100. We train a regression model using features such as danceability, energy, loudness, tempo, and genre.

The model does not use artist names, album names, or track names as input features. This lets us study predictions based on track characteristics without directly including artist identity. It does not remove every possible bias from the data or from Spotify’s popularity measure.

The project focuses on a reproducible Machine Learning workflow. It uses DVC to version data and model artifacts, MLflow to track experiments, Great Expectations to validate pipeline data, Pytest to test code and model behaviour, and CodeCarbon to estimate training energy use and emissions.

## Team Members

| Name | Surname | GitHub Profile | UPC Email |
| --- | --- | --- | --- |
| **Ana** | Martinez Barbosa | [@anamtzbarbosa](https://www.google.com/search?q=https://github.com/anamtzbarbosa&utm_source=gemini) | `ana.martinez.barbosa@estudiantat.upc.edu` |
| **Enikő** | Beke | [@enikoandrea123](https://www.google.com/search?q=https://github.com/enikoandrea123&utm_source=gemini) | `eniko.andrea.beke@estudiantat.upc.edu` |
| **Ruddy** | Cuellar | [@ruddycuellarm](https://www.google.com/search?q=https://github.com/ruddycuellarm&utm_source=gemini) | `ruddy.alex.cuellar@estudiantat.upc.edu` |
| **Marta** | Sunyer Giménez | [@MartaSunyer](https://www.google.com/search?q=https://github.com/MartaSunyer&utm_source=gemini) | `marta.sunyer@estudiantat.upc.edu` |
| **Sergi** | González Martos | [@sergiGM0](https://www.google.com/search?q=https://github.com/sergiGM0&utm_source=gemini) | `sergi.gonzalez.martos@estudiantat.upc.edu` |

## Limitations
The model predicts Spotify’s popularity score, not general music quality or an artist’s success. Popularity reflects Spotify’s data at the time of collection and may change over time. The model also excludes artist identity, and its performance may change as music trends and Spotify’s user behaviour change.

## Setup and Execution

1. **Create a virtual environment** inside the project folder:

   ```bash
   python -m venv .venv
   ```

2. **Activate the virtual environment:**
     ```bash
     source .venv/bin/activate
     ```

3. **Install the dependencies** listed in `requirements.txt`:

   ```bash
   pip install -r requirements.txt
   ```

4. **Execute the entire DVC pipeline**:

   ```bash
   dvc repro
   ```

5. **Run static code analysis** using Pylint:

   ```bash
   pylint .
   ```

6. **Execute all tests** using pytest:

   ```bash
   pytest -v
   ```

## API continuous delivery

The `Continuous Integration` workflow calls the reusable `Build and publish API image`
workflow only after both unit and integration test jobs succeed. For pushes to `dev`
and semantic-version tags, CD checks out the same tested commit, retrieves the
DVC-managed model from DagsHub, builds the Docker image, smoke-tests `/health` and
`/predict`, then publishes it to GitHub Container Registry (GHCR). It does not connect
to or deploy onto the Virtech VM; deployment there remains a manual step.

The workflow publishes immutable `sha-<commit>` tags. Successful `dev` builds also
update the `dev` tag. For stable semantic version tags such as `v1.2.3`, CI must run on
the tag; after that CI run succeeds, CD publishes `v1.2.3` and updates `latest`. A
failed CI run does not publish an image. The CI workflow runs tests on `v*` tags and
calls CD only after both test jobs succeed. CD is a reusable workflow called from CI,
so it can run from `dev` even though `main` is the repository's default branch.

The repository Actions secrets `DAGSHUB_USER` and `DAGSHUB_TOKEN` must have read access
to the DVC model remote. The workflow uses GitHub's automatically provided
`GITHUB_TOKEN` to publish to GHCR; grant that token package write permission through the
workflow's permissions block. No VM SSH secrets are needed for this delivery workflow.

To deploy manually, connect to the FIB network/VPN, authenticate Docker to GHCR if the
package is private, then run these commands from the project directory on Virtech,
replacing the tag with a published `sha-<commit>`, `dev`, or semantic version:

```bash
IMAGE_TAG=sha-REPLACE_WITH_COMMIT_SHA
API_IMAGE="ghcr.io/mlops-2627q1-mds-upc/mlops_algorhythm:$IMAGE_TAG" \
  docker compose pull algorythm-api
API_IMAGE="ghcr.io/mlops-2627q1-mds-upc/mlops_algorhythm:$IMAGE_TAG" \
  docker compose up -d --no-build algorythm-api
```

To roll back, run the same commands with the previous tested SHA tag. This delivery
workflow does not use SSH or change the running VM automatically.


## Monitoring and Alerting
The API exposes Prometheus metrics at `/metrics` via `prometheus-fastapi-instrumentator` alongside custom application metrics (prediction count, predicted popularity distribution, and process RAM/CPU usage), including RAM tracking for the model. Prometheus scrapes `/metrics` and Grafana visualizes time series and evaluates alert rules over the shared Docker network (`http://prometheus:9090`).

Start the monitoring stack locally or on the VM from the project directory:
```bash
docker compose -f monitoring/docker-compose.monitoring.yml up -d
