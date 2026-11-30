# Prediction History Implementation Guide

## 1. Objective

Complete the integration between user authentication,
song popularity prediction and PostgreSQL persistence.

Every successful prediction must be automatically stored
and associated with the authenticated user.

## 2. Current status

The current dev branch provides:

- PostgreSQL integration.
- User registration and management.
- Password hashing.
- JWT generation and validation.
- Random Forest prediction endpoint.
- Docker and Docker Compose configuration.
- 93 passing automated tests.
- 67.63% code coverage for src/domain and src/data.
- GitHub Actions Continuous Integration.

The prediction endpoint is currently public.

## 3. Prepared code structure

The following components have already been prepared:

- src/domain/prediction.py
- src/domain/__init__.py
- src/repositories/prediction_repository.py
- src/api/schemas.py

The Prediction entity and response schema have been validated.

The repository methods contain TODO instructions
and must be implemented.

## 4. Database design

### users

Keep the existing user fields:

- user_id
- username
- hashed_password
- role

Remove the stored_songs field after completing
the database migration.

### predictions

The Prediction entity already defines:

- prediction_id: primary key
- user_id: foreign key to users
- song_features: JSON
- predicted_popularity: float between 0 and 100
- created_at: UTC timestamp
- model_version: actual model artifact identifier

The foreign key uses ON DELETE CASCADE.

A composite index supports history queries by user and date.

## 5. Repository implementation

Complete PredictionRepository:

### create_prediction

- Receive the authenticated user ID.
- Receive the original validated song features.
- Receive the prediction result.
- Receive the actual model version.
- Create the Prediction entity.
- Add it to the provided database session.
- Flush the session.
- Return the created entity.
- Do not commit inside the repository.

### get_predictions_by_user

- Filter by user_id.
- Order by created_at descending.
- Use prediction_id descending as secondary order.
- Apply limit and offset.
- Return an empty list if no predictions exist.

## 6. API integration

### POST /predict

Authentication: JWT required.

Use the existing get_current_user dependency
and the existing get_db dependency.

Expected workflow:

1. Validate the JWT.
2. Identify the authenticated user.
3. Validate the song features.
4. Execute the existing Random Forest prediction.
5. Validate that the result is finite and between 0 and 100.
6. Save the prediction using PredictionRepository.
7. Commit the database transaction.
8. Return the existing prediction response.

Preserve the current prediction input and output contracts.

The user ID must come from the authenticated user,
never from the request body.

Do not save failed predictions.

If database persistence fails, roll back the transaction
and return an appropriate server error.

Do not return a successful prediction response
if the prediction could not be saved.

Do not change the existing model preprocessing logic.

### GET /predictions

Authentication: JWT required.

Return the prediction history of the authenticated user.

Query parameters:

- limit: default 50, minimum 1, maximum 100.
- offset: default 0, minimum 0.

Response:

list[PredictionHistoryItem]

Return HTTP 200 with an empty list when no history exists.

Do not accept a user_id parameter for this endpoint.

### Existing public endpoints

Keep these endpoints public:

- GET /health
- POST /users
- POST /auth/login

### Existing protected endpoints

Preserve JWT authentication and authorization
for user update and deletion.

Review the existing authorization demonstration endpoints.

## 7. Remove the legacy song storage

Remove the following components after implementing
and validating the prediction history:

- User.stored_songs
- User.add_song()
- UserService.add_song()
- POST /users/{user_id}/songs

Update all affected tests and imports.

Do not remove unrelated user management functionality.

## 8. Database migration

SQLAlchemy create_all() does not remove existing columns.

Prepare an explicit and repeatable database migration.

Before removing stored_songs:

- Inspect existing stored data.
- Back up the database if necessary.
- Confirm whether legacy records must be preserved.
- Do not invent historical prediction results.
- Create the predictions table if necessary.
- Remove the legacy column only after confirming
  that its data can be safely removed or archived.

Validate the migration using a local PostgreSQL database.

Do not delete Docker volumes or reset shared databases.

Do not execute the migration on Virtech
without coordinating with the team.

## 9. Model version

Use an identifier that represents the actual loaded
model artifact.

A DVC artifact hash or model file checksum is acceptable.

Do not use an arbitrary fixed version.

Calculate or resolve the identifier once during startup,
not during every prediction request.

## 10. Automated tests

Create tests/test_predictions.py.

Required test scenarios:

- Prediction without JWT returns HTTP 401.
- Prediction with invalid JWT returns HTTP 401.
- Prediction with expired JWT returns HTTP 401.
- Prediction with valid JWT returns HTTP 200.
- Successful prediction is stored.
- Stored prediction belongs to the authenticated user.
- Original song features are preserved.
- Stored result matches the API response.
- Prediction timestamp is generated.
- Model version is stored.
- Failed prediction is not stored.
- Database failure does not return HTTP 200.
- History without JWT returns HTTP 401.
- History returns only the authenticated user's predictions.
- History is empty for a new user.
- History ordering is correct.
- History pagination works.
- Invalid pagination parameters are rejected.
- Deleting a user removes associated predictions.

Adapt existing tests:

- tests/test_api.py
- tests/test_api_auth.py
- tests/test_auth.py
- tests/test_domain.py
- tests/test_users.py

Use isolated SQLite databases for automated tests.

Enable SQLite foreign key enforcement when testing
foreign keys and cascade deletion.

Also validate persistence and cascade deletion
against real PostgreSQL.

Preserve all existing relevant test scenarios.

## 11. Team coordination

Marta:

- Complete the prediction history implementation.
- Implement the database migration.
- Add and update automated tests.

Ana:

- Continue Grafana and Prometheus integration.
- Coordinate with Marta if monitoring tests call /predict.

Eniko:

- Continue Continuous Delivery.
- Update the CD smoke test to register a test user,
  authenticate and call /predict with a valid JWT.

CI integration:

- Review the new automated tests.
- Include the new tests in GitHub Actions.
- Validate the complete test suite.
- Continue working towards the 80% coverage target.

## 12. Development rules

- Work on feature/prediction-history.
- Do not modify main directly.
- Do not merge incomplete functionality into dev.
- Do not modify the trained model.
- Do not commit credentials or .env files.
- Do not modify CD or monitoring workflows
  without coordinating with their owners.
- Keep /health available without authentication.

## 13. Definition of done

- JWT protects the prediction endpoint.
- Every successful prediction is persisted.
- Prediction history is isolated by user.
- Legacy song storage is removed safely.
- User deletion handles associated predictions.
- Automated tests pass.
- PostgreSQL integration tests pass.
- Docker smoke tests pass.
- GitHub Actions CI passes.
- Changes are reviewed before merging into dev.
