# Deploy PS-LLM API to Google Cloud Run (free-tier-first)

This deploys the existing PIM v1.4 FastAPI service as a scale-to-zero Cloud Run service in Mumbai.

## Why Cloud Run

The model is about 308 MB. Common free web tiers with 512 MB RAM (for example Render's free web service) are not a safe fit for PyTorch + Transformers + model memory. Cloud Run supports a 2 GiB container, scales to zero, and has a monthly request-based free allowance. This is usage-limited free, not an unconditional or guaranteed $0 service.

Google Cloud requires an active billing account even to use its Free Tier. Usage beyond the free allowance is billed. Set a billing budget alert before deploying and monitor actual usage. A budget alert is not a hard spending cap.

## One-time Google Cloud setup

1. Select or create a Google Cloud project with billing enabled.
2. Install/use Google Cloud CLI (gcloud) in your terminal.
3. Authenticate: `gcloud auth login`.
4. Set the project: `gcloud config set project YOUR_PROJECT_ID`.
5. Enable required APIs:

```bash
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
```

6. Create a billing budget/alerts in Google Cloud Billing before deployment.

## Deploy from the repository root

Run:

```bash
gcloud run deploy ps-llm-api \
  --source backend \
  --project YOUR_PROJECT_ID \
  --region asia-south1 \
  --platform managed \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 1 \
  --concurrency 1 \
  --max-instances 1 \
  --min 0 \
  --timeout 300 \
  --set-env-vars MODEL_ID=psundara/ps-llm
```

The first build downloads dependencies. The first container start downloads the model from the public Hugging Face model repository and loads it into memory. Expect a cold start.

## Verify deployment

Copy the service URL printed by gcloud run deploy, then:

```bash
curl https://YOUR_SERVICE_URL/health
curl https://YOUR_SERVICE_URL/v1/metadata
```

Test inference:

```bash
curl -X POST https://YOUR_SERVICE_URL/v1/process \
  -H "Content-Type: application/json" \
  -d '{"requirement":"Create a Spring Boot REST API for customer profile updates","domain":"software_engineering","intent":"code_generation","complexity":"intermediate"}'
```

The response should contain success: true and result.generated_prompt.

## Cost and limits

Cloud Run's published request-based Free Tier includes 2 million requests, 180,000 vCPU-seconds and 360,000 GiB-seconds per month, subject to Google's terms and pricing-region details. Free usage is aggregated by billing account. A 1 vCPU / 2 GiB service can consume the free compute allowance; sustained use or usage beyond quotas can incur charges. Scale-to-zero avoids idle instance compute charges when min instances is zero. Network egress and build/storage resources can have separate charges.

Official references:
- https://cloud.google.com/run/pricing
- https://cloud.google.com/free/docs/free-cloud-features

## Connect the website

After successful deployment, open PS-LLM Prompt Studio → Settings → API Base URL, paste the Cloud Run service URL (no trailing slash), choose Test connection, then Save settings. The website will call /health, /v1/metadata, and /v1/process.

## Important

Do not put Google service-account keys or other credentials in the GitHub repository. The deployed API is public in this POC configuration. Add authentication/rate limiting before exposing it to untrusted or production traffic.