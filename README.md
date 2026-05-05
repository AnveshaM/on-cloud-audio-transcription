# On-Cloud Audio Transcription

Unlimited-length audio transcription using **[distil-whisper/distil-large-v3](https://huggingface.co/distil-whisper/distil-large-v3)** deployed on **AWS SageMaker Async Inference**.

> Inspired by **[insanely-fast-whisper](https://github.com/Vaibhavs10/insanely-fast-whisper)** — this project brings that local transcription speed to a scalable, serverless cloud deployment on AWS SageMaker.

---

## Architecture

```mermaid
flowchart TD
    subgraph Client["Client (Jupyter Notebook / Application)"]
        NB["Notebook / Script"]
    end

    subgraph AWS["AWS"]
        subgraph S3["Amazon S3"]
            S3_IN["Input Bucket\n(audio files + request JSONs)"]
            S3_MODEL["Model Artifact\n(model.tar.gz)"]
            S3_OUT["Output Bucket\n(transcript JSONs)"]
            S3_FAIL["Failure Bucket\n(error logs)"]
        end

        subgraph SageMaker["Amazon SageMaker"]
            EP["Async Inference Endpoint\nml.g5.xlarge · NVIDIA A10G GPU"]
            subgraph Container["HuggingFace DLC Container"]
                INF["inference.py\n(model_fn + transform_fn)"]
                PIPE["HuggingFace Pipeline\ndistil-whisper/distil-large-v3\nfloat16 · batch_size=24\nchunk_length_s=30"]
            end
        end
    end

    NB -->|"1 · upload audio"| S3_IN
    NB -->|"2 · invoke_endpoint_async"| EP
    EP -->|"3 · pull model weights at cold start"| S3_MODEL
    EP -->|"4 · download audio"| S3_IN
    S3_MODEL --> Container
    INF --> PIPE
    PIPE -->|"5 · write JSON transcript"| S3_OUT
    PIPE -.->|"on error"| S3_FAIL
    NB -->|"6 · poll / read result"| S3_OUT
```

See [architecture.md](architecture.md) for a detailed walkthrough of each step.

---

## Tech Stack

| Layer                 | Technology                                                                                                          |
| --------------------- | ------------------------------------------------------------------------------------------------------------------- |
| **ML Model**          | [distil-whisper/distil-large-v3](https://huggingface.co/distil-whisper/distil-large-v3) (1.5 GB, float16)           |
| **ML Framework**      | HuggingFace Transformers 4.39.0 · PyTorch 2.1.0                                                                     |
| **Inference runtime** | AWS SageMaker Async Inference — [docs](https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference.html)        |
| **Compute**           | `ml.g5.xlarge` (NVIDIA A10G GPU, 24 GB VRAM)                                                                        |
| **Container**         | SageMaker HuggingFace DLC (Python 3.10) — [docs](https://docs.aws.amazon.com/sagemaker/latest/dg/hugging-face.html) |
| **Storage**           | Amazon S3 (model artifacts, audio input, transcript output)                                                         |
| **Audio splitting**   | ffmpeg (static binary, stream-copy — zero quality loss)                                                             |
| **SDK**               | `boto3` · `sagemaker` Python SDK                                                                                    |
| **Language**          | Python 3.10                                                                                                         |

---

## Prerequisites

- AWS account with a SageMaker execution role that has:
  - `AmazonS3FullAccess`
  - `AmazonSageMakerFullAccess`
- An S3 bucket in the same region as the endpoint
- Audio file uploaded to S3 (WAV, MP3, M4A, or OGG)

---

## Quick Start

Open [`final_distil-whisper-async-deployment.ipynb`](final_distil-whisper-async-deployment.ipynb) and set the configuration variables at the top of **Section 0**:

```python
BUCKET                 = "your-s3-bucket"        # S3 bucket for I/O
AUDIO_KEY              = "path/to/audio.wav"      # S3 key of the file to transcribe
WHISPER_ENDPOINT_NAME  = "distil-whisper-async-v2"
WHISPER_INSTANCE_TYPE  = "ml.g5.xlarge"
```

Then run the cells in order:

| Section                  | What it does                                                                                                           |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| **0 — Setup**            | Imports, boto3/SageMaker clients, helper functions                                                                     |
| **1a — Package model**   | Downloads distil-large-v3 from HuggingFace Hub, bundles with `inference.py`, uploads `model.tar.gz` to S3 _(one-time)_ |
| **1b — Deploy endpoint** | Creates the SageMaker Async Inference endpoint _(one-time)_                                                            |
| **2 — Method**           | Single-shot transcription of the entire file                                                                           |
| **3 — Cleanup**          | Deletes the endpoint to stop GPU charges                                                                               |

---

## Transcription Method

| **Method**                         | **Single-shot**                  |
| ---------------------------------- | -------------------------------- | --- |
| How it works                       | One request for the whole file   |
| Speed (2.5 h podcast, 1 instance)  | ~100 s                           |
| Speed (2.5 h podcast, N instances) | ~100 s                           |
| Failure recovery                   | Full retry on failure            |
| SageMaker invocations              | 1                                |
| Requires ffmpeg                    | No                               | Yes |
| **When to use**                    | Simple workloads, quota concerns |

---

## Measured Performance

Tested on a 2.5-hour Lex Fridman podcast episode (1.5 GB WAV, `eu-central-1`):

| Method              | Wall-clock time | Instances        |
| ------------------- | --------------- | ---------------- |
| Method(single-shot) | ~102 s          | 1 × ml.g5.xlarge |

---

## Cost

`ml.g5.xlarge` on-demand in `eu-central-1`: **~$1.41 / hour**.  
SageMaker Async Inference only charges while the endpoint is running — delete it when not in use (Section 4).

---

## Links

### Model

- [distil-whisper/distil-large-v3 on HuggingFace](https://huggingface.co/distil-whisper/distil-large-v3)
- [distil-whisper research paper](https://arxiv.org/abs/2311.00430)

### AWS SageMaker Documentation

- [SageMaker Async Inference overview](https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference.html)
- [Create an Async Inference endpoint](https://docs.aws.amazon.com/sagemaker/latest/dg/async-inference-create-endpoint.html)
- [HuggingFace containers on SageMaker](https://docs.aws.amazon.com/sagemaker/latest/dg/hugging-face.html)
- [SageMaker instance types](https://aws.amazon.com/sagemaker/pricing/)

### Inspiration

- [insanely-fast-whisper](https://github.com/Vaibhavs10/insanely-fast-whisper) — the local Whisper pipeline that inspired this cloud deployment
