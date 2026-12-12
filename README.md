# PS-LLM — Prompt Studio

**PS-LLM** is a browser-based prompt engineering workspace powered by the **Prompt Intelligence Model (PIM) v1.4**. It transforms a natural-language requirement and optional task metadata into a structured, execution-ready prompt.

> **Documentation note:** This document records verified model configuration, published assets, input format, inference implementation and deployment architecture. Original training artifacts are not present in the current repository/model release. Missing training facts are identified explicitly instead of being guessed.

## Contents

1. [Project overview](#1-project-overview)
2. [System architecture](#2-system-architecture)
3. [Repository and model assets](#3-repository-and-model-assets)
4. [Model specification](#4-model-specification)
5. [Model development and fine-tuning](#5-model-development-and-fine-tuning)
6. [Input representation and tokenization](#6-input-representation-and-tokenization)
7. [Generation mathematics](#7-generation-mathematics)
8. [Inference implementation](#8-inference-implementation)
9. [Hugging Face ZeroGPU deployment](#9-hugging-face-zerogpu-deployment)
10. [Browser integration](#10-browser-integration)
11. [Response contract](#11-response-contract)
12. [Alternative FastAPI implementation](#12-alternative-fastapi-implementation)
13. [GitHub Pages deployment](#13-github-pages-deployment)
14. [Runtime limits and troubleshooting](#14-runtime-limits-and-troubleshooting)
15. [Reproducibility status](#15-reproducibility-status)
16. [References](#16-references)

---

## 1. Project overview

### 1.1 Objective

PS-LLM converts a short or loosely defined user requirement into a more complete prompt containing role, objective, task context, execution guidance, expected output and quality expectations.

The interface exposes three optional classification controls:

| Input | Purpose |
|---|---|
| Domain | Problem area, such as software engineering, business or research. |
| Intent | Requested activity, such as code generation, debugging, learning or planning. |
| Complexity | Desired depth: simple, intermediate or comprehensive. |

When a value is not supplied, the inference interface sends the literal value auto.

### 1.2 Capabilities

- Responsive browser-based Prompt Studio.
- Requirement input with domain, intent and complexity controls.
- PIM v1.4 inference through a Hugging Face Gradio Space.
- Prompt result display, copy action and browser-local activity history.
- Local rule-based demo mode when the API URL is cleared.
- GitHub Actions deployment to GitHub Pages.

### 1.3 Hosted resources

| Component | Resource |
|---|---|
| Source repository | [prsundaram/prompt-llm](https://github.com/prsundaram/prompt-llm) |
| Model repository | [psundara/ps-llm](https://huggingface.co/psundara/ps-llm) |
| ZeroGPU Space | [psundara/ps-llm-zerogpu](https://huggingface.co/spaces/psundara/ps-llm-zerogpu) |
| Frontend | [PS-LLM Prompt Studio](https://prsundaram.github.io/prompt-llm/) |

---

## 2. System architecture

### 2.1 High-level architecture

The current hosted inference path uses the official Gradio JavaScript client. The browser does not load model weights directly.

```mermaid
flowchart LR
    U[User] --> UI[PS-LLM Prompt Studio]
    UI -->|Requirement and metadata| GC[@gradio/client]
    GC -->|Gradio process API| SPACE[Hugging Face Gradio Space]
    SPACE --> GPU[ZeroGPU allocation]
    GPU --> TOK[T5 Tokenizer]
    TOK --> ENC[T5 Encoder]
    ENC --> DEC[T5 Decoder]
    DEC --> OUT[Generated prompt]
    OUT --> JSON[PIM response JSON]
    JSON --> UI
    UI --> HIST[Browser-local history]
```

### 2.2 Inference sequence

1. The user enters a requirement and optionally selects domain, intent and complexity.
2. The frontend connects to the configured Space using Client.connect().
3. The frontend invokes the Gradio endpoint /process.
4. The Space validates the requirement and constructs the model input string.
5. The tokenizer converts the string into token IDs and attention masks.
6. The encoder-decoder model generates output token IDs.
7. The tokenizer decodes the output IDs into the generated prompt.
8. The Space returns the prompt and PIM metadata as JSON.
9. The frontend renders the result and saves the session in browser storage.

```mermaid
sequenceDiagram
    actor User
    participant UI as Prompt Studio
    participant Client as Gradio JS Client
    participant Space as HF ZeroGPU Space
    participant Model as PIM v1.4
    User->>UI: Enter requirement and metadata
    UI->>Client: Connect to Space
    Client->>Space: Invoke /process
    Space->>Space: Validate and format input
    Space->>Model: Tokenize and generate
    Model-->>Space: Generated token IDs
    Space->>Space: Decode and build response
    Space-->>Client: JSON result
    Client-->>UI: response.data
    UI-->>User: Display generated prompt
```

---

## 3. Repository and model assets

### 3.1 GitHub repository layout

    prompt-llm/
    ├── .github/
    │   └── workflows/
    │       └── deploy.yml
    ├── backend/
    │   ├── app.py
    │   ├── requirements.txt
    │   ├── Dockerfile
    │   ├── README.md
    │   ├── CLOUD_RUN_DEPLOY.md
    │   └── ORACLE_ALWAYS_FREE_DEPLOY.md
    ├── index.html
    ├── LICENSE
    └── README.md

The backend directory contains an alternative FastAPI serving implementation and deployment notes. The currently connected browser inference path is the Hugging Face Gradio Space.

### 3.2 Hugging Face model repository

The published model repository contains these verified files:

| File | Purpose |
|---|---|
| config.json | T5 architecture and model configuration. |
| model.safetensors | Model parameters; approximately 307.87 MB. |
| tokenizer.json | Fast tokenizer vocabulary and tokenization data. |
| tokenizer_config.json | T5 tokenizer settings and special-token configuration. |
| generation_config.json | Default generation token IDs and metadata. |

Model repository: [https://huggingface.co/psundara/ps-llm](https://huggingface.co/psundara/ps-llm)

---

## 4. Model specification

The published checkpoint configuration identifies the architecture as T5ForConditionalGeneration.

### 4.1 Verified configuration

| Property | Published value |
|---|---:|
| Model family | Fine-tuned FLAN-T5 checkpoint, as identified by project inference documentation |
| Transformers architecture | T5ForConditionalGeneration |
| Model type | t5 |
| Encoder layers | 8 |
| Decoder layers | 8 |
| Hidden dimension (d_model) | 512 |
| Feed-forward dimension (d_ff) | 1,024 |
| Attention heads | 6 |
| Key/value dimension (d_kv) | 64 |
| Vocabulary size | 32,128 |
| Maximum configured positions | 512 |
| Activation | gated-gelu |
| Dropout in configuration | 0.1 |
| Published parameter count | Approximately 76.96 million |
| Weight format | SafeTensors |
| Weight file size | 307,867,048 bytes (approximately 307.87 MB) |
| Published config dtype | float32 |

Architecture values are read from the published model config.json. The parameter count is the checkpoint figure recorded during model inspection.

### 4.2 Encoder-decoder architecture

T5 uses an encoder-decoder architecture. The encoder processes the input sequence into contextual representations. The decoder generates the target sequence autoregressively while attending to the encoder representations.

```mermaid
flowchart TB
    X[Formatted requirement] --> T[Tokenizer]
    T --> IDS[Input token IDs and attention mask]
    IDS --> E[T5 Encoder: 8 layers]
    E --> H[Contextual hidden states]
    H --> D[T5 Decoder: 8 layers]
    D --> L[Next-token distribution]
    L --> Y[Generated token sequence]
    Y --> DETOK[Tokenizer decode]
    DETOK --> P[Execution-ready prompt]
```

---

## 5. Model development and fine-tuning

### 5.1 Verified development facts

The project inference documentation identifies the published PIM v1.4 checkpoint as a fine-tuned FLAN-T5 model. The deployed checkpoint is an encoder-decoder T5 model and is loaded through the Hugging Face Transformers sequence-to-sequence APIs.

The task is conditional generation: a structured requirement is supplied as input and a generated prompt is returned as output.

### 5.2 Training input format

The input representation recorded for PIM is:

    DOMAIN: <domain>
    INTENT: <intent>
    COMPLEXITY: <complexity>
    USER REQUIREMENT: <user requirement>

Example:

    DOMAIN: software_engineering
    INTENT: code_generation
    COMPLEXITY: intermediate
    USER REQUIREMENT: Build a Spring Boot REST API for customer profile updates.

### 5.3 Training provenance not present in available artifacts

The original training artifacts are not currently committed to this GitHub repository or published alongside the model files. Therefore, the following details cannot be verified:

| Training detail | Status |
|---|---|
| Exact upstream base checkpoint identifier and revision | Not recorded. |
| Training dataset and source | Not present. |
| Dataset size and representative samples | Not present. |
| Target/label construction rules | Not present. |
| Data cleaning and deduplication procedure | Not present. |
| Train, validation and test split | Not present. |
| Training-time tokenization/preprocessing script | Not present. |
| Training script or notebook | Not present. |
| Optimizer and learning rate | Not present. |
| Batch size and gradient accumulation | Not present. |
| Number of epochs and checkpoint selection rule | Not present. |
| Learning-rate scheduler and warm-up | Not present. |
| Exact training loss and label masking configuration | Not present. |
| Training hardware and runtime duration | Not present. |
| Training-time validation metrics and final test results | Not present. |
| Random seed and reproducibility settings | Not present. |

These details are intentionally not inferred from the final model configuration. A model configuration and a published weight file do not reveal the complete training procedure.

### 5.4 Fine-tuning objective: mathematical formulation

For a sequence-to-sequence model, the conditional probability of a target sequence $y$ given an input sequence $x$ is factorized autoregressively:

$$

P_\theta(y \mid x)
=
\prod_{t=1}^{T}
P_\theta(y_t \mid y_{<t}, x)

$$

A conventional token-level negative log-likelihood objective is:

$$

\mathcal{L}_{\text{NLL}}(\theta)
=
-\sum_{t=1}^{T}
\log P_\theta(y_t \mid y_{<t}, x)

$$

For a batch of $N$ examples, a mean token loss can be expressed as:

$$

\mathcal{L}_{\text{batch}}
=
-\frac{1}{N}
\sum_{i=1}^{N}
\sum_{t=1}^{T_i}
m_{i,t}
\log P_\theta(y_{i,t}\mid y_{i,<t},x_i)

$$

Here, $m_{i,t}$ is a mask that excludes padding or otherwise ignored target positions.

**Important:** These equations describe the standard conditional-generation objective for encoder-decoder language models. The exact loss implementation, reduction, label masking and optimizer used to produce this particular checkpoint are not available in the recorded training artifacts. They must not be treated as confirmed training settings.

---

## 6. Input representation and tokenization

### 6.1 Input construction

The current inference implementation constructs the model input using four fields:

```python
def build_model_input(requirement, domain, intent, complexity):
    return (
        f"DOMAIN: {domain or 'auto'}\n"
        f"INTENT: {intent or 'auto'}\n"
        f"COMPLEXITY: {complexity or 'auto'}\n"
        f"USER REQUIREMENT: {requirement.strip()}"
    )
```

The value auto is used when the corresponding metadata field is empty.

### 6.2 Tokenization

The inference code uses the fast tokenizer and truncates the input to a maximum of 512 tokens:

```python
encoded = tokenizer(
    model_input,
    return_tensors="pt",
    truncation=True,
    max_length=512
)
```

The tokenizer configuration identifies the tokenizer class as T5Tokenizer, a vocabulary size of 32,128, and a configured maximum model length of 512.

Tokenization maps text into token IDs:

$$

x=(w_1,w_2,\ldots,w_n)
\quad \longrightarrow \quad
\operatorname{Tokenizer}(x)=(t_1,t_2,\ldots,t_m)

$$

The model receives token IDs and an attention mask rather than raw text.

---

## 7. Generation mathematics

### 7.1 Autoregressive generation

At each decoding step, the model estimates the next token conditioned on the input and previously generated tokens:

$$

\hat{y}_t
=
\arg\max_{v \in V}
P_\theta(v \mid x,\hat{y}_{<t})

$$

The generated prompt is a sequence of decoded tokens:

$$

\hat{y}=(\hat{y}_1,\hat{y}_2,\ldots,\hat{y}_T)

$$

### 7.2 Beam search

The inference implementation uses beam search with a beam width of 4. Beam search keeps multiple candidate sequences during decoding instead of selecting only one greedy token path.

A candidate sequence score is based on cumulative log probability:

$$

S(y \mid x)
=
\sum_{t=1}^{T}
\log P_\theta(y_t \mid y_{<t},x)

$$

With beam width $B=4$, the decoder retains up to four candidate paths at each search step, subject to the generation constraints.

### 7.3 Current generation settings

| Parameter | Value | Meaning |
|---|---:|---|
| Input tokenization max_length | 512 | Maximum input token length. |
| max_new_tokens | 512 | Maximum number of newly generated tokens. |
| num_beams | 4 | Beam-search width. |
| early_stopping | True | Stop beam search when completed hypotheses satisfy the stopping condition. |
| no_repeat_ngram_size | 3 | Prevent repeated 3-grams in generated output. |
| torch.inference_mode() | Enabled | Disables autograd tracking during inference. |

The no-repeat n-gram constraint prevents an n-gram from appearing more than once in the generated sequence. This deployment uses $n=3$.

---

## 8. Inference implementation

### 8.1 Load the published model

The ZeroGPU Space loads the tokenizer and model from the Hugging Face model repository. The Space places the model on CUDA in half precision.

```python
import os
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_ID = os.getenv("MODEL_ID", "psundara/ps-llm")
MAX_INPUT_LENGTH = int(os.getenv("MAX_INPUT_LENGTH", "512"))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "512"))

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    use_fast=True
)

model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_ID,
    use_safetensors=True,
    torch_dtype=torch.float16
).to("cuda")

model.eval()
```

The checkpoint metadata reports float32 weights. The ZeroGPU serving application requests torch.float16 when loading the model for GPU inference.

### 8.2 Run generation

The following is the core generation logic used by the Space:

```python
@spaces.GPU(duration=90)
def process(requirement, domain="auto", intent="auto", complexity="auto"):
    if not requirement or len(requirement.strip()) < 3:
        raise gr.Error(
            "Please enter a requirement with at least 3 characters."
        )

    model_input = build_model_input(
        requirement, domain, intent, complexity
    )

    encoded = tokenizer(
        model_input,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_LENGTH
    )

    encoded = {
        key: value.to("cuda")
        for key, value in encoded.items()
    }

    with torch.inference_mode():
        output_ids = model.generate(
            **encoded,
            max_new_tokens=MAX_NEW_TOKENS,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3
        )

    generated_prompt = tokenizer.decode(
        output_ids[0],
        skip_special_tokens=True
    ).strip()

    if not generated_prompt:
        raise gr.Error("The model returned an empty result.")

    return generated_prompt
```

The deployed implementation wraps the generated text in the PIM response object documented in [Section 11](#11-response-contract).

### 8.3 Runtime execution path

```mermaid
flowchart TD
    A[Incoming Gradio request] --> B{Requirement length >= 3?}
    B -- No --> E[Return validation error]
    B -- Yes --> C[Build structured input]
    C --> D[Tokenize and truncate to 512]
    D --> F[Move tensors to CUDA]
    F --> G[Run model.generate]
    G --> H[Decode generated IDs]
    H --> I{Output non-empty?}
    I -- No --> J[Return generation error]
    I -- Yes --> K[Return PIM JSON result]
```

---

## 9. Hugging Face ZeroGPU deployment

### 9.1 Space configuration

Inference Space: [psundara/ps-llm-zerogpu](https://huggingface.co/spaces/psundara/ps-llm-zerogpu)

| Setting | Value |
|---|---|
| SDK | Gradio |
| Space SDK version metadata | 6.33.0 |
| Python version metadata | 3.12 |
| App file | app.py |
| Transformers pin | 5.27.0 |
| SafeTensors dependency | safetensors>=0.4.5 |
| SentencePiece dependency | sentencepiece>=0.2.0 |

The Space requirements file contains:

```text
transformers==5.27.0
safetensors>=0.4.5
sentencepiece>=0.2.0
```

The Space application also imports torch, gradio and spaces, which are supplied by the Hugging Face Space runtime environment.

### 9.2 GPU allocation

The inference function is decorated with:

```python
@spaces.GPU(duration=90)
```

ZeroGPU allocates shared GPU capacity dynamically for decorated functions. Availability and account quota are managed by Hugging Face. A request can be rejected when the account does not have enough remaining ZeroGPU quota for the requested execution duration.

The decorator duration is the configured allocation window; it is not a guarantee that every request consumes exactly that amount of GPU time.

### 9.3 Gradio endpoint

The Space registers the function under the API name process:

```python
gr.Button("Generate prompt", variant="primary").click(
    process,
    [requirement, domain, intent, complexity],
    output,
    api_name="process"
)
```

The browser invokes the named endpoint /process through the Gradio client.

---

## 10. Browser integration

### 10.1 Why the official Gradio client is used

The GitHub Pages frontend and Hugging Face Space are hosted on different origins. The current implementation uses the official @gradio/client browser library rather than manually constructing raw Gradio HTTP/SSE requests.

This is the supported browser client flow for the ZeroGPU Space integration and allows the Gradio client to handle its connection and browser-side authentication context.

### 10.2 Connect to the Space

```javascript
async function getGradioClient() {
    if (!gradioClientPromise) {
        gradioClientPromise = (async () => {
            const { Client } = await import(
                "https://cdn.jsdelivr.net/npm/@gradio/client/dist/index.min.js"
            );

            return await Client.connect(api);
        })();
    }

    try {
        return await gradioClientPromise;
    } catch (error) {
        gradioClientPromise = null;
        throw error;
    }
}
```

### 10.3 Invoke model inference

The input order must match the Gradio endpoint declaration:

1. Requirement
2. Domain
3. Intent
4. Complexity

```javascript
async function create(req) {
    const client = await getGradioClient();

    const response = await client.predict("/process", [
        req,
        document.getElementById("domain").value || "auto",
        document.getElementById("intent").value || "auto",
        document.getElementById("complexity").value || "auto"
    ]);

    const output = Array.isArray(response.data)
        ? response.data[0]
        : null;

    if (!output || output.success !== true || !output.result) {
        throw new Error("The Space returned an unsuccessful result.");
    }

    return output.result;
}
```

The actual frontend uses a small DOM helper around document.getElementById; the snippet above is expanded for readability.

---

## 11. Response contract

### 11.1 Successful response

The Space returns a JSON-compatible object in this shape:

```json
{
  "success": true,
  "result": {
    "pim_version": "1.4",
    "pim_ir": {
      "ir_version": "1.0",
      "domain": "software_engineering",
      "intent": "code_generation",
      "complexity": "intermediate",
      "objective": "Build a Spring Boot REST API for customer profile updates.",
      "source_requirement": "Build a Spring Boot REST API for customer profile updates.",
      "role": "Generated by the PIM v1.4 model"
    },
    "generated_prompt": "The generated execution-ready prompt...",
    "evaluation": {
      "score": null,
      "status": "generated",
      "evaluation_type": "model_generation"
    }
  }
}
```

### 11.2 Response fields

| Field | Description |
|---|---|
| success | Indicates whether the Space function completed successfully. |
| pim_version | PIM model version identifier. |
| pim_ir | Structured metadata describing the request. |
| generated_prompt | Decoded prompt returned by the model. |
| evaluation.score | null for this model-generation response; the Space does not produce a numeric evaluator score. |
| evaluation.status | generated when inference completes. |
| evaluation.evaluation_type | model_generation. |

The metadata fields in pim_ir describe the request and model output. They are not an independent quality evaluation.

---

## 12. Alternative FastAPI implementation

The repository also contains backend/app.py, a FastAPI implementation that loads the same Hugging Face model repository at application startup.

This is an alternative serving path; it is not the current GitHub Pages-to-ZeroGPU integration.

### 12.1 Available endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Readiness and model identity. |
| GET | /v1/metadata | API and model metadata. |
| POST | /v1/process | Generate a prompt. |

### 12.2 Request example

```json
{
  "requirement": "Build a Spring Boot REST API for customer profile updates",
  "domain": "software_engineering",
  "intent": "code_generation",
  "complexity": "intermediate"
}
```

### 12.3 Environment configuration

| Variable | Default | Description |
|---|---|---|
| MODEL_ID | psundara/ps-llm | Hugging Face model repository. |
| MODEL_REVISION | main | Model revision to load. |
| MAX_INPUT_LENGTH | 512 | Input token limit. |
| MAX_NEW_TOKENS | 512 | Maximum generated token count. |

### 12.4 FastAPI loading pattern

```python
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    revision=MODEL_REVISION,
    use_fast=True
)

model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_ID,
    revision=MODEL_REVISION,
    use_safetensors=True
)

model.eval()
```

Unlike the ZeroGPU Space implementation, this FastAPI code does not explicitly request torch.float16 or move the model to CUDA. Its device placement therefore depends on the runtime and any additional deployment configuration.

More details: [backend/README.md](backend/README.md), [backend/CLOUD_RUN_DEPLOY.md](backend/CLOUD_RUN_DEPLOY.md), and [backend/ORACLE_ALWAYS_FREE_DEPLOY.md](backend/ORACLE_ALWAYS_FREE_DEPLOY.md).

---

## 13. GitHub Pages deployment

The frontend is a static application served from GitHub Pages.

### 13.1 Deployment workflow

The workflow file is .github/workflows/deploy.yml.

```mermaid
flowchart TD
    A[Push to main or manual workflow run] --> B[GitHub Actions]
    B --> C[Checkout repository]
    C --> D[Validate index.html]
    D --> E[Extract inline JavaScript]
    E --> F[Run node --check]
    F --> G[Upload Pages artifact]
    G --> H[Deploy to GitHub Pages]
    H --> I[Public Prompt Studio]
```

### 13.2 Validation

The workflow checks that index.html exists, extracts its inline JavaScript and runs Node.js syntax validation:

```bash
test -s index.html
node --check /tmp/psllm-app.js
```

### 13.3 Deployment configuration

1. Open repository Settings → Pages.
2. Set the build and deployment source to **GitHub Actions**.
3. Push changes to main, or manually run the deployment workflow.
4. Verify the deployment result in the repository Actions tab.

Workflow: [.github/workflows/deploy.yml](.github/workflows/deploy.yml)

---

## 14. Runtime limits and troubleshooting

### 14.1 ZeroGPU quota

ZeroGPU uses shared GPU capacity and applies account-level quota limits. A request may fail before model generation begins if the remaining quota is lower than the requested GPU allocation.

The frontend distinguishes quota errors from generic inference failures and displays the retry time when it is present in the returned error message.

### 14.2 Hugging Face authentication

A Hugging Face access token must never be hardcoded into index.html or committed to this public repository. Browser-delivered JavaScript is visible to users.

If authenticated quota access is required, implement an explicit and secure Hugging Face authentication flow. Do not put a private token in a public source file or expose a server-side secret to the browser.

### 14.3 Troubleshooting

| Symptom | Area to inspect |
|---|---|
| ZeroGPU quota insufficient | Hugging Face account quota and retry time. |
| Space is sleeping or starting | Space runtime state and cold-start time. |
| /process endpoint missing | Gradio api_name registration and Space deployment. |
| Model loading error | Model repository access, dependency versions and Space logs. |
| Empty generated prompt | Model output, input specificity and generation logs. |
| Browser connection failure | Space URL, Gradio client connection and browser console. |
| GitHub Pages changes not visible | GitHub Actions deployment status and browser cache. |

### 14.4 Serving paths

There are two implementations in the repository/project:

- **Current hosted UI path:** GitHub Pages → @gradio/client → Hugging Face ZeroGPU Space → PIM model.
- **Alternative backend path:** FastAPI → /v1/process → PIM model.

The current frontend defaults to the Hugging Face Space URL and invokes the Gradio /process endpoint. The FastAPI /v1/process route is not used by that current browser integration.

---

## 15. Reproducibility status

The published checkpoint is available for inference, but the repository does not yet contain enough material to reproduce the fine-tuning run from scratch.

To make the model-development process fully reproducible, add the following when the original artifacts are available:

- [ ] Original dataset or a documented, licensed dataset reference.
- [ ] Dataset schema and representative input/target examples.
- [ ] Data preparation, validation, deduplication and filtering scripts.
- [ ] Exact base model repository and revision.
- [ ] Tokenization and target preprocessing script.
- [ ] Train/validation/test split definitions and random seed.
- [ ] Training script or notebook.
- [ ] Optimizer, learning rate, scheduler, warm-up, batch size and gradient accumulation.
- [ ] Epoch count, checkpoint-selection rule and stopping criteria.
- [ ] Exact loss configuration and padding/label masking behaviour.
- [ ] Training hardware, library versions and runtime duration.
- [ ] Training logs, validation curves and final held-out evaluation results.
- [ ] Model card describing intended use, limitations and known failure modes.

Until those artifacts are added, the architecture and inference sections are verifiable, but the exact training run is not independently reproducible.

---

## 16. References

- [PS-LLM source repository](https://github.com/prsundaram/prompt-llm)
- [PIM v1.4 model repository](https://huggingface.co/psundara/ps-llm)
- [PIM v1.4 ZeroGPU Space](https://huggingface.co/spaces/psundara/ps-llm-zerogpu)
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers)
- [Hugging Face Spaces documentation](https://huggingface.co/docs/hub/spaces)
- [Gradio JavaScript client](https://www.npmjs.com/package/@gradio/client)
- [GitHub Actions: GitHub Pages deployment](https://github.com/actions/deploy-pages)

---

**PS-LLM — Prompt Studio**  
*From ideas to execution-ready prompts.*

## Model training walkthrough

The notebook-derived, code-focused training guide is available in two formats:

- [Read the PIM training walkthrough](docs/PIM_TRAINING_WALKTHROUGH.md)
- [Open the KaTeX-rendered training guide](https://prsundaram.github.io/prompt-llm/docs/training.html)
- [Open the original PIM foundation notebook](notebooks/01_pim_foundation_fixed_v3-2_PIM_v1_3.ipynb)

The HTML guide loads KaTeX explicitly so display equations render on GitHub Pages. The guide also distinguishes the custom PIM v1.0-v1.2 Transformer experiments from the published T5-family PS-LLM v1.4 checkpoint; the supplied notebook does not contain that checkpoint's exact fine-tuning run.
