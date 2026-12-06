# Tobby — Greek Tax & Business RAG Advisor

**Containerized Retrieval-Augmented Generation (RAG) Application**

Tobby is an AI-powered advisory application designed to assist individuals
and businesses with questions related to Greek taxation, corporate structures,
social security, and business regulations.

The application uses Retrieval-Augmented Generation (RAG) to retrieve relevant
information from indexed documents and generate context-aware responses through
the Google Gemini API.

The production environment is orchestrated with Docker Compose and consists
of isolated services, persistent vector storage, GPU-accelerated embeddings,
and an unprivileged Nginx reverse proxy.

Developed as an individual project for the AI Applications Development course
of the MSc in Data Science at Deree – The American College of Greece.

---

## Architecture Overview

| Service | Container Name | Role | Exposure |
|---|---|---|---|
| Vector Database | `tax-advisor-qdrant-prod` | Stores document embeddings and source metadata. | Internal |
| Ingestion Pipeline | `tax-advisor-ingestion-prod` | Processes PDF documents, generates embeddings, and indexes them into Qdrant. | Internal |
| Application Backend | `tax-advisor-app-prod` | Handles user interaction, semantic retrieval, and LLM response generation. | Internal |
| Reverse Proxy | `tax-advisor-proxy-prod` | Handles incoming HTTP requests and WebSocket connections. | `127.0.0.1:8501` |

```text
                    USER
                      |
                      v
              localhost:8501
                      |
                      v
              NGINX REVERSE PROXY
                      |
                      v
               STREAMLIT APP
                      |
              LANGCHAIN RAG PIPELINE
                      |
               +------+------+
               |             |
               v             v
          FASTEMBED      GOOGLE GEMINI
          GPU / ONNX          API
               |             |
               v             |
           QDRANT            |
          VECTOR DB          |
               |             |
               +-------------+
               |
               ^
        INGESTION PIPELINE
               ^
               |
         PDF KNOWLEDGE BASE
```

### RAG Workflow

1. The user submits a question in Greek or English.
2. The application validates the input.
3. FastEmbed generates a multilingual query embedding locally.
4. Qdrant retrieves the five most relevant document chunks.
5. LangChain constructs the contextual prompt.
6. Google Gemini generates a response using the retrieved context.
7. The response is streamed to the user alongside source information
   and performance metrics.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12 | Application development |
| Streamlit | Interactive web interface |
| LangChain / LCEL | RAG pipeline orchestration |
| Qdrant | Vector database and semantic retrieval |
| FastEmbed GPU | Multilingual embedding generation |
| ONNX Runtime | Optimized embedding inference |
| NVIDIA CUDA | GPU acceleration |
| Google Gemini API | LLM inference and response generation |
| Loguru | Application logging |
| Pydantic | Application configuration |
| Nginx | Reverse proxy |
| Docker | Containerization |
| Docker Compose | Multi-container orchestration |
| uv | Dependency management |
| pip-audit | Python dependency vulnerability auditing |
| Trivy | Container image vulnerability scanning |

---

## Application Features

- Bilingual support for Greek and English.
- Retrieval-Augmented Generation using domain-specific documents.
- GPU-accelerated multilingual embeddings.
- Semantic similarity search.
- Streaming LLM responses.
- Document and source metadata display.
- Session-based conversation history.
- Suggested questions.
- Input validation and error handling.
- Real-time performance profiling.
- Human-in-the-loop advisory notice.
- Containerized development and production environments.

---

## Dataset and Knowledge Base

The knowledge base consists of four PDF documents covering Greek taxation,
corporate structures, social security, and pension regulations.

| Document | Subject |
|---|---|
| `Odigies_E1_2026_0.pdf` | Income taxation and E1 declarations |
| `e-efka-matrix.pdf` | Social security and insurance contributions |
| `etairikes_morfes_2026.pdf` | Greek corporate structures |
| `sintakseis.pdf` | Pension-related regulations |

### Document Processing

| Parameter | Value |
|---|---|
| Source documents | 4 PDFs |
| Chunks processed in observed ingestion run | 1,133 |
| Total stored vectors reported | 1,281 |
| Chunk size | 900 characters |
| Chunk overlap | 150 characters |
| Embedding dimensions | 384 |
| Similarity metric | Cosine similarity |
| Retrieved chunks (Top-K) | 5 |

The ingestion pipeline extracts document content, splits it into overlapping
chunks, generates dense vector embeddings, and stores them in Qdrant
alongside document metadata.

The total stored vector count reflects the existing collection and may
include vectors from previous ingestion runs.

---

## AI Models

### Embedding Model

| Parameter | Value |
|---|---|
| Model | `paraphrase-multilingual-MiniLM-L12-v2` |
| Repository | `Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q` |
| Observed revision | `faf4aa4225822f3bc6376869cb1164e8e3feedd0` |
| Model file | `model_optimized.onnx` |
| Format | ONNX |
| Dimensions | 384 |
| Original model license | Apache 2.0 |
| Inference | Local GPU-accelerated inference |

The embedding model was selected for its multilingual capabilities,
computational efficiency, and suitability for semantic retrieval across
Greek and English documents.

The revision identifies the model snapshot observed in the production
container. It is not explicitly pinned in the current application configuration.

### Generative Model

| Parameter | Value |
|---|---|
| Model | `models/gemini-3-flash-preview` |
| Provider | Google |
| Interface | OpenAI-compatible Gemini API |
| Inference | Cloud-based |
| Response generation | Streaming |
| License | Proprietary, subject to Gemini API Terms of Service |

Gemini was selected for its multilingual capabilities, contextual reasoning,
instruction following, and streaming response support.

The hosted preview model identifier does not guarantee an immutable model
revision.

### Model Resources

- [Embedding Model Card](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
- [ONNX Embedding Repository](https://huggingface.co/Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q)
- [Google Gemini API Documentation](https://ai.google.dev/gemini-api/docs)
- [Gemini API Terms of Service](https://ai.google.dev/gemini-api/terms)

---

## Project Structure

```text
ai-apps/
|
|-- app.py
|
|-- src/
|   |-- config.py
|   |-- ingestion.py
|   |-- rag_chain.py
|
|-- data/
|   |-- raw/
|
|-- .streamlit/
|
|-- development/
|   |-- Dockerfile.dev
|   |-- .dockerignore
|   |-- requirements.in
|   |-- requirements.txt
|
|-- .devcontainer/
|   |-- devcontainer.json
|   |-- docker-compose.yaml
|
|-- production/
|   |-- Dockerfile.prod
|   |-- .dockerignore
|   |-- requirements.in
|   |-- requirements.txt
|   |-- docker-compose-prod.yaml
|   |-- nginx-default.conf
|
|-- .env
|-- .gitignore
|-- EULA.md
|-- README.md
```

The `.env` file must be created locally and must not be included
in the repository or submission archives.

---

## Prerequisites

Before deploying the application, ensure that the following are available:

- Windows 10 or Windows 11.
- Docker Desktop with WSL 2 support.
- Docker Compose v2.
- NVIDIA GPU with compatible drivers and Docker GPU support.
- A valid Google Gemini API key.
- Internet access.
- Complete project source files and PDF documents.

---

## Production Deployment

### Step 1 — Configure Environment Variables

Create a `.env` file in the project's root directory,
alongside `app.py`.

```env
LLM_API_KEY=your_actual_gemini_api_key
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=models/gemini-3-flash-preview
```

A Gemini API key can be obtained from:

https://aistudio.google.com/apikey

Replace the placeholder with your own API key.

Never commit API keys, passwords, tokens, or `.env` files
to version control.

---

### Step 2 — Build and Start the Production Stack

Open PowerShell in the project's root directory and execute:

```powershell
docker compose -f .\production\docker-compose-prod.yaml up -d --build
```

Docker Compose will:

1. Build the production application image.
2. Start the Qdrant vector database.
3. Wait for the database to become healthy.
4. Execute the document ingestion pipeline.
5. Start the Streamlit application.
6. Start the Nginx reverse proxy.

The initial deployment may take longer due to dependency installation,
model downloads, and document indexing.

---

### Step 3 — Verify Deployment

Check the status of the production services:

```powershell
docker compose -f .\production\docker-compose-prod.yaml ps -a
```

Alternatively:

```powershell
docker ps -a
```

Expected container states:

| Container | Expected Status |
|---|---|
| `tax-advisor-qdrant-prod` | Healthy |
| `tax-advisor-ingestion-prod` | Exited (0) |
| `tax-advisor-app-prod` | Running |
| `tax-advisor-proxy-prod` | Running |

The ingestion container is designed to terminate successfully
after completing the indexing process.

To inspect application logs:

```powershell
docker logs tax-advisor-app-prod
```

To inspect ingestion logs:

```powershell
docker logs tax-advisor-ingestion-prod
```

---

### Step 4 — Access the Application

Open your browser and navigate to:

**http://127.0.0.1:8501**

The application is accessible locally through the Nginx reverse proxy.

Example questions:

- What are the main differences between IKE, OE and AE in Greece?
- How should rental income be declared in the E1 tax form?
- How are social security contributions calculated under parallel insurance?
- Πώς φορολογείται το εισόδημα από ακίνητα;

---

### Step 5 — Stop the Application

To stop the production environment:

```powershell
docker compose -f .\production\docker-compose-prod.yaml down
```

Persistent Docker volumes are preserved.

To restart the application:

```powershell
docker compose -f .\production\docker-compose-prod.yaml up -d
```

---

## Development Environment

The development environment provides an isolated and reproducible
workspace for application development, dependency management,
testing, and vulnerability scanning.

| File | Purpose |
|---|---|
| `Dockerfile.dev` | Defines the development container image. |
| `requirements.in` | Declares direct Python dependencies. |
| `requirements.txt` | Contains resolved dependencies and SHA-256 hashes. |
| `docker-compose.yaml` | Defines the development services. |
| `devcontainer.json` | Configures the VS Code development container. |
| `.dockerignore` | Excludes unnecessary files from the build context. |

The development environment uses:

- Python virtual environments.
- Hash-verified dependency installation.
- uv package management.
- Non-root execution.
- Dependency compatibility checks.
- Vulnerability auditing.

### Dependency Auditing

Inside the development container, execute:

```bash
pip-audit --require-hashes --disable-pip -r requirements.txt
```

Observed result:

```text
No known vulnerabilities found
```

---

## Production Environment

The production configuration separates application execution,
document ingestion, vector storage, and HTTP traffic handling
into dedicated containers.

| File | Purpose |
|---|---|
| `Dockerfile.prod` | Builds the production application image. |
| `docker-compose-prod.yaml` | Orchestrates the production services. |
| `nginx-default.conf` | Configures reverse proxy and HTTP traffic handling. |
| `requirements.in` | Defines production dependencies. |
| `requirements.txt` | Provides version-locked and hash-verified dependencies. |

Persistent Docker volumes are used for vector storage
and embedding model caching.

The application runs as a Python-based Streamlit service.
A compiled application binary is not required by the current deployment.

---

## Performance Profiling

The application displays performance metrics directly
within the Streamlit interface.

### Observed Performance

| Metric | Recorded Value |
|---|---:|
| Time to First Token (TTFT) | 4.72 s |
| Total Response Latency | 9.91 s |
| Generation Throughput | 144.9 tokens/s |
| GPU Retrieval Time | 116 ms |
| Top-K Retrieved Chunks | 5 |

### Hardware Configuration

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU |
| GPU Memory | 8 GB |
| NVIDIA Driver | 591.91 |
| Reported CUDA Version | 13.1 |
| Embedding Runtime | ONNX Runtime |

### Container Resource Usage

| Container | Observed Memory Usage |
|---|---:|
| Nginx Reverse Proxy | 16.38 MiB |
| Application | 783.6 MiB |
| Qdrant | 230.3 MiB |

These values represent individual profiling measurements.

Response latency varies depending on the complexity of the question,
retrieved context, network conditions, and external API performance.

The local GPU is used for embedding inference, while LLM generation
is performed remotely through the Gemini API.

---

## Model Evaluation

The application was evaluated through ten manually selected test cases,
including five successful and five unsuccessful scenarios.

The evaluation focused on:

- Response relevance.
- Context retrieval.
- Multilingual capabilities.
- Source grounding.
- Out-of-domain questions.
- Missing information.
- Numerical and regulatory reasoning.

Successful scenarios included questions about corporate structures,
rental income declarations, property taxation, and social security.

Unsuccessful scenarios revealed limitations related to recent legislative
changes, unsupported questions, incomplete context, and incorrect
corporate taxation reasoning.

The evaluation is qualitative and does not establish a general
accuracy score or independently verified legal correctness.

---

## Security

The application incorporates several security-oriented design decisions
across the development and production environments.

### Container Security

- Non-root application execution.
- Restricted Linux capabilities.
- Prevention of privilege escalation.
- Segmented Docker networks.
- Localhost-only application exposure.
- Unprivileged Nginx reverse proxy.
- Persistent and isolated storage.
- Hash-verified Python dependencies.

### Vulnerability Assessment

| Security Tool | Scope | Observed Result |
|---|---|---|
| pip-audit | Python dependencies | No known vulnerabilities found |
| Trivy | Development container image | 54 HIGH, 0 CRITICAL findings |

The two tools assess different vulnerability surfaces.

The absence of findings in pip-audit does not imply that the entire
container image is free of vulnerabilities.

Remediation of the remaining Trivy findings has not been demonstrated.

### Credential Management

API credentials are supplied through environment variables.

Sensitive files must be excluded from Git repositories,
Docker build contexts, and submission archives.

---

## Data Privacy

The PDF knowledge base, vector database, and embedding inference
are maintained within the local application environment.

The following information is transmitted to the Google Gemini API:

- User questions.
- Retrieved document passages.
- Recent conversation history.
- System instructions required for response generation.

Users should not submit tax identification numbers, passwords,
banking information, confidential client records, or other sensitive data.

Input validation does not automatically remove personal information.

External data processing is subject to the applicable Google Gemini
API Terms of Service.

---

## Responsible AI

Tobby is designed as an informational decision-support application,
not as a replacement for a certified accountant or legal professional.

The application incorporates human-in-the-loop considerations
by encouraging users to verify important financial and legal decisions
with qualified professionals.

The system may generate incomplete, outdated, or incorrect responses,
particularly when relevant information is missing from the knowledge base.

A draft End User License Agreement is available in:

[EULA.md](EULA.md)

---

## Known Limitations

- The knowledge base is static and requires manual updates.
- Recently introduced legislation may not be available.
- Semantic retrieval does not guarantee factual correctness.
- Complex tax calculations may require additional information.
- The model may generate irrelevant or unsupported guidance.
- Cloud inference requires an active internet connection and API access.
- Response latency depends partly on the external model provider.
- The hosted preview model may change or become unavailable.

---

## Project Status

| Component | Status |
|---|---|
| Development Environment | Implemented |
| Production Deployment | Implemented |
| RAG Pipeline | Operational |
| GPU-Accelerated Embeddings | Implemented |
| Vector Database | Operational |
| Streamlit Interface | Operational |
| LLM Streaming | Implemented |
| Performance Profiling | Implemented |
| Security Auditing | Performed |
| Responsible AI and EULA | Documented |

---

## Author

**Nikolaos-Efraim-Sofikitis**

MSc in Data Science

AI Applications Development

Deree – The American College of Greece

Fall 2026

---

*Built with Python, LangChain, Qdrant, Google Gemini, and Docker.*