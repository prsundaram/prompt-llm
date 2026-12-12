# PS-LLM PIM v1.4 Inference API

FastAPI service for the fine-tuned FLAN-T5 PIM v1.4 checkpoint.

## Endpoints

- `GET /health` — readiness and model identity
- `GET /v1/metadata` — API and model metadata
- `POST /v1/process` — generate an execution-ready prompt

Request:

```json
{
  "requirement": "Build a Spring Boot REST API for customer profile updates",
  "domain": "software_engineering",
  "intent": "code_generation",
  "complexity": "intermediate"
}
```

The API uses the model's training input structure:

```
DOMAIN: ...
INTENT: ...
COMPLEXITY: ...
USER REQUIREMENT: ...
```

## Configuration

- `MODEL_ID` defaults to `psundara/ps-llm`.
- `MODEL_REVISION` defaults to `main`.
- `MAX_INPUT_LENGTH` defaults to `512`.
- `MAX_NEW_TOKENS` defaults to `512`.

The model repository is public, so no Hugging Face token is required.

## Runtime

The Docker image installs CPU-only PyTorch and starts Uvicorn on port 7860. The model is loaded once at application startup.
