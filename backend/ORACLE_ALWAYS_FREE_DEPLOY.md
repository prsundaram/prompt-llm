# Deploy PS-LLM API on Oracle Cloud Always Free (Ampere A1)

This guide runs the PIM v1.4 FastAPI API on an Oracle Cloud Infrastructure (OCI) Always Free ARM VM. The target free allocation is up to 2 OCPUs and 12 GB RAM (1,500 OCPU-hours and 9,000 GB-hours monthly), in the tenancy's home region. OCI documents these as Always Free resources for the life of the account, subject to availability and service limits.

Official references:
- https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm
- https://www.oracle.com/cloud/free/
- https://pypi.org/project/torch/2.5.1/ (Linux ARM64 wheel available)

## 1. Create the Always Free VM

1. Create/sign in to an Oracle Cloud Free Tier account. Oracle may require card verification; do not upgrade to Pay As You Go just for this POC.
2. In your home region, create a Compute Instance.
3. Choose VM.Standard.A1.Flex and select an Always Free eligible configuration: 2 OCPUs and 12 GB memory.
4. Use Ubuntu 22.04 or a current Ubuntu ARM64 image.
5. Assign a public IPv4 address and save the SSH private key securely.
6. If the A1 shape reports out-of-host-capacity, try again later or another availability domain in the same home region. Do not select a paid shape.
7. In the VCN security list (or network security group), allow inbound TCP 22 from your own IP, and TCP 80 and 443 from the internet. Do not expose port 8080 publicly.

## 2. Connect and install Docker

SSH to the VM using the public IP and the private key created above. Then run:

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER
```

Log out and SSH back in so the Docker group membership takes effect.

## 3. Build and start the model API

```bash
git clone https://github.com/prsundaram/prompt-llm.git
cd prompt-llm
docker build -t ps-llm-api ./backend
docker volume create psllm-hf-cache
docker run -d --name ps-llm-api --restart unless-stopped \
  -p 127.0.0.1:8080:8080 \
  -e MODEL_ID=psundara/ps-llm \
  -v psllm-hf-cache:/root/.cache/huggingface \
  ps-llm-api
```

The image installs the ARM64-compatible PyTorch wheel selected by pip. The model is downloaded from the public Hugging Face model repository on first start and cached in the Docker volume. First startup can take several minutes.

Check startup:

```bash
docker logs -f ps-llm-api
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/metadata
```

## 4. Enable HTTPS (required by the GitHub Pages website)

GitHub Pages is HTTPS, so the browser will block calls to an HTTP-only API. Use a DNS name you control:

1. Create an A record such as api.yourdomain.com pointing to the VM's public IPv4 address.
2. Allow inbound TCP 80 and 443 in the OCI VCN security rules and the VM firewall.
3. Install Caddy using its official Ubuntu instructions: https://caddyserver.com/docs/install
4. Add this Caddy configuration (replace the hostname):

```text
api.yourdomain.com {
    reverse_proxy 127.0.0.1:8080
}
```

5. Start/reload Caddy. It obtains and renews a TLS certificate automatically when DNS and ports 80/443 are correctly configured.

## 5. Verify inference

```bash
curl https://api.yourdomain.com/health
curl https://api.yourdomain.com/v1/metadata
curl -X POST https://api.yourdomain.com/v1/process \
  -H "Content-Type: application/json" \
  -d '{"requirement":"Create a Spring Boot REST API for customer profile updates","domain":"software_engineering","intent":"code_generation","complexity":"intermediate"}'
```

Expect success: true and result.generated_prompt in the response.

## 6. Connect the frontend

Open the deployed PS-LLM Prompt Studio, choose Settings, paste https://api.yourdomain.com into API Base URL, select Test connection, then Save settings. The app uses /health, /v1/metadata and /v1/process.

## Cost and safety notes

- Keep the instance within the Always Free eligible A1 limits and in the tenancy's home region. Do not select a paid shape or paid storage.
- Always Free capacity is not guaranteed; an out-of-capacity message means retry later, not choose a paid shape.
- Keep the VM patched and restrict SSH to your own IP.
- This POC API is unauthenticated. Before broad public use, add API authentication and rate limiting.
- Oracle account signup may require payment-card verification, but the documented Always Free compute allocation itself is free. Monitor the Console's usage and confirm the resources carry the Always Free label.