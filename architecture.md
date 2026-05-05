# Architecture: On-Cloud Audio Transcription

## Overview

This system deploys **[distil-whisper/distil-large-v3](https://huggingface.co/distil-whisper/distil-large-v3)** as a serverless-style async inference endpoint on AWS SageMaker. Audio files of unlimited length are transcribed by passing an S3 URI — no file size limits, no HTTP timeouts.

---

## Full Architecture Diagram

```mermaid
flowchart TD
    subgraph Client["Client (Jupyter Notebook / Application)"]
        NB["Notebook / Script"]
    end

    subgraph AWS["AWS"]
        subgraph S3["Amazon S3"]
            S3_IN["Input Bucket\n(audio files + request JSONs)"]
            S3_MODEL["Model Artifact\n(model.tar.gz ~1.5 GB)"]
            S3_OUT["Output Bucket\n(transcript JSONs)"]
            S3_FAIL["Failure Bucket\n(error logs)"]
        end

        subgraph SageMaker["Amazon SageMaker"]
            EP["Async Inference Endpoint\nml.g5.xlarge · NVIDIA A10G GPU"]
            subgraph Container["HuggingFace DLC Container (Python 3.10)"]
                INF["inference.py\n(model_fn + transform_fn)"]
                PIPE["HuggingFace Pipeline\ndistil-whisper/distil-large-v3\nfloat16 · batch_size=24\nchunk_length_s=30"]
            end
        end
    end

    NB -->|"1 · upload audio to S3"| S3_IN
    NB -->|"2 · invoke_endpoint_async\n(InputLocation = S3 request JSON URI)"| EP
    EP -->|"3 · extract model.tar.gz at cold start"| S3_MODEL
    S3_MODEL --> Container
    EP -->|"4 · download audio (boto3 s3.download_file)"| S3_IN
    INF --> PIPE
    PIPE -->|"5 · write JSON transcript"| S3_OUT
    PIPE -.->|"on error"| S3_FAIL
    NB -->|"6 · poll S3 / read result JSON"| S3_OUT
```

---

## Step-by-Step Walkthrough

### Step 1 — One-time model packaging

The model weights are downloaded from HuggingFace Hub **once** and bundled into a `model.tar.gz` alongside the custom `inference.py`:

```
model.tar.gz
├── config.json
├── generation_config.json
├── model.safetensors          ← ~1.5 GB weights
├── preprocessor_config.json
├── tokenizer_config.json
├── tokenizer.json
├── vocab.json
└── code/
    ├── inference.py           ← custom handler
    └── requirements.txt
```

The tarball is uploaded to S3. The endpoint never needs outbound internet access after this.

> **Reference:** [SageMaker model artifacts](https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html)

---

### Step 2 — Endpoint deployment

A SageMaker [HuggingFace DLC](https://docs.aws.amazon.com/sagemaker/latest/dg/hugging-face.html) container is deployed as an [Async Inference endpoint](https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference.html) on `ml.g5.xlarge` (NVIDIA A10G, 24 GB VRAM).

Key configuration:
- `AsyncInferenceConfig` sets separate S3 prefixes for output and failures.
- `MMS_DEFAULT_RESPONSE_TIMEOUT = 3600` allows up to 1 hour per request (covers very long recordings).

> **Reference:** [Create an Async Inference endpoint](https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference-create-endpoint.html)

---

### Step 3 — Inference request flow

```
Client                          SageMaker Async                    S3
  │                                   │                             │
  ├─ put_object(request.json) ───────>│                             │
  │  { "s3_uri": "s3://bucket/audio"} │                             │
  │                                   │                             │
  ├─ invoke_endpoint_async() ────────>│                             │
  │  InputLocation = s3://request.json│                             │
  │                                   │                             │
  │                          [queued] │                             │
  │                                   ├─ download audio ───────────>│
  │                                   ├─ run pipeline               │
  │                                   ├─ write result.json ────────>│
  │                                   │                             │
  ├─ poll s3.head_object() ──────────────────────────────────────>  │
  ├─ read result.json ───────────────────────────────────────────>  │
```

> **Reference:** [Invoke an Async Inference endpoint](https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference-invoke-endpoint.html)

---

### Step 4 — Inference script (`inference.py`)

The custom handler implements two SageMaker lifecycle hooks:

| Hook | Responsibility |
|---|---|
| `model_fn(model_dir)` | Load model weights from `/opt/ml/model/` (the extracted tarball); build the HuggingFace `pipeline` object; runs **once** at cold start |
| `transform_fn(model, request_body, ...)` | Parse the JSON payload, download the audio from S3 to a temp file, run `pipeline(audio_path, return_timestamps=True)`, return the JSON transcript |

Pipeline configuration on `ml.g5.xlarge`:
- `torch_dtype=float16` — halves VRAM usage
- `chunk_length_s=30` — Whisper's native attention window
- `batch_size=24` — saturates the A10G for maximum throughput

> **Reference:** [SageMaker custom inference script](https://docs.aws.amazon.com/sagemaker/latest/dg/adapt-inference-container.html)

---

## Method 2: Chunked Parallel Architecture

```mermaid
flowchart LR
    AUDIO["Audio File\n(any length)"]
    FFMPEG["ffmpeg\nstream-copy split\n8-min chunks"]
    
    AUDIO --> FFMPEG

    FFMPEG --> C0["chunk_0000.wav"]
    FFMPEG --> C1["chunk_0001.wav"]
    FFMPEG --> CN["chunk_N.wav"]

    C0 -->|"async invoke"| EP["SageMaker Async\nEndpoint"]
    C1 -->|"async invoke"| EP
    CN -->|"async invoke"| EP

    EP --> R0["result_0.json\n(timestamp offset: 0s)"]
    EP --> R1["result_1.json\n(timestamp offset: 480s)"]
    EP --> RN["result_N.json\n(timestamp offset: N×480s)"]

    R0 --> MERGE["Merge + shift\ntimestamps"]
    R1 --> MERGE
    RN --> MERGE

    MERGE --> FINAL["Final transcript\n(text + segments)"]
```

All chunk requests are submitted concurrently via `invoke_endpoint_async`. On a **single** instance, chunks are processed sequentially on the GPU but submitted in parallel, giving the same ~100 s total as a single-shot request. On **multiple instances**, chunks truly run in parallel and wall-clock time scales as `total_time / N`.

> **Reference:** [Auto-scale a SageMaker endpoint](https://docs.aws.amazon.com/sagemaker/latest/dg/endpoint-auto-scaling.html)

---

## Infrastructure Summary

| Component | Value |
|---|---|
| Instance | `ml.g5.xlarge` (NVIDIA A10G, 24 GB VRAM) |
| Container | SageMaker HuggingFace DLC — PyTorch 2.1.0 / Transformers 4.37 / Python 3.10 |
| Model | [distil-whisper/distil-large-v3](https://huggingface.co/distil-whisper/distil-large-v3) |
| Invocation mode | Async (S3-in / S3-out, up to 1 h timeout) |
| Chunk size (Method 2) | 480 s (8 min) |
| Max request timeout | 3600 s |
| Approx. cost | ~$1.41 / hr on-demand (`eu-central-1`) |
