# AlgoRhythm frontend demo

A standalone static frontend served by Nginx. It uses the existing FastAPI container
over a shared Docker network; no database schema changes or new services. The history endpoint is included in the companion backend patch.
Public prediction, health, login and authenticated save routes are proxied.
The login form is available only in a browser secure context (localhost or HTTPS).
JWTs are kept in memory and removed on sign-out or reload. The history list fetches persistent predictions from PostgreSQL through the
JWT-protected GET /users/{user_id}/songs endpoint, requesting 11 records to
show pages of 10 and determine whether another page exists. The saved model label uses the existing
demo convention random_forest_v1.

## Local (Git Bash, from repository root)

Ensure the existing API is running and find its network:
```bash
docker inspect algorythm-mlops-api --format '{{range $name, $net := .NetworkSettings.Networks}}{{println $name}}{{end}}'
```

If the result is `mlops_algorhythm_default`:
```bash
API_NETWORK=mlops_algorhythm_default docker compose -p algorhythm-frontend -f frontend/docker-compose.yml up -d --build
curl -fsS http://localhost:8082/api/health
```

Open http://localhost:8082 and run the default example. Adjust the network value
if the inspect command returns another name.

## Virtech

With the frontend files checked out, from the repository root:
```bash
docker-compose -p algorhythm-frontend -f frontend/docker-compose.yml up -d --build
curl -fsS http://localhost:8082/api/health
```

Public page: http://nattech.fib.upc.edu:40562/

The default network is `algorhythm-deploy_default`; confirm it exists and is
attached to the API container before starting.

The API docs and monitoring footer links point to Virtech even during local testing.

## Smoke test

```bash
curl -fsS -X POST http://localhost:8082/api/predict -H 'Content-Type: application/json' -d '{"danceability":0.65,"energy":0.82,"key":5,"loudness":-4.2,"mode":1,"speechiness":0.05,"acousticness":0.12,"instrumentalness":0.001,"liveness":0.18,"valence":0.55,"tempo":122,"duration_ms":210000,"explicit":0,"genre":"pop"}'
```

Expected for the previously verified model: 68.22. Try a non-existent genre and
verify that the frontend rejects it before sending the request.

## Stop/remove only the frontend

```bash
docker rm -f algorhythm-frontend
```

No backend containers or volumes need to be stopped or modified.

## Authentication demo

Create two test accounts using the existing API locally (POST /users).
Use distinct passwords of at least eight characters, not real credentials.
Sign in with each account, predict, save, sign out, and switch accounts.
The history list clears on sign-out and is fetched again when signing in. PostgreSQL retains saved predictions.
For remote authenticated demos, use an SSH tunnel to the VM frontend port:

```bash
ssh -N -L 18082:127.0.0.1:8082 -p 22056 alumne@nattech.fib.upc.edu
```

Open http://localhost:18082/ while the tunnel runs. Public HTTP is for guest
predictions only in the UI; the proxy itself does not provide TLS.
