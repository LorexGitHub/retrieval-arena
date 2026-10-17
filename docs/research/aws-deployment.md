# Can the harness run on AWS as well as on the university HPC cluster?

Researched 2026-10-13. Prices come from AWS's own Price List bulk files (`pricing.us-east-1.amazonaws.com/offers/v1.0/aws/<Service>/current/`, versions of 2026-10-10 to 2026-10-12), because the pricing web pages render their tables with JavaScript and show no numbers to a plain fetch. Nothing was launched and no AWS account was opened.

## Question

Which AWS services can run the harness's workload, what would it cost, and is it worth using alongside the HPC cluster?

## Answer

- **Feasible, and cheap.** The workload is two open-weight LLMs served by Ollama plus 10 to 11 embedding models on a GPU, about 100 GPU-hours in total. One 24 GB GPU instance covers it.
- **Recommended: a single spot EC2 `g6.xlarge` (NVIDIA L4, 24 GB) in eu-central-1, running Ollama and the existing `python -m arena ...` commands in a tmux session,** with a persistent EBS volume. Estimated **about $62** (about $122 if spot capacity forces on-demand). Section 4 shows the arithmetic.
- **Managed services add cost and no benefit here.** SageMaker Processing is priced about 40% above EC2 for the same GPU. Bedrock offers none of the roster's embedding models and neither the generator nor the validated judge.
- **Two blockers.** A new account has a default quota of **0 vCPUs** for G and VT instances, On-Demand and Spot separately, so a quota request is the first step (approval time is not documented). The free-tier credits ($100 to $200) are the only credits a bachelor student can use: the research-credit programme is for graduate students and above.
- **No hosting problem.** There is no vector database to host (search is exact, in-process) and the thesis results do not depend on the dashboard.
- **Hardware caveat for the thesis.** Ollama on an NVIDIA GPU uses CUDA, not the Vulkan backend of the pilot. The spec's determinism claim holds "on the identical stack" only, so one dataset should not be split across the HPC and AWS (section 5).

## Findings

### 1. What the workload needs (repo facts)

- **Embedding models run locally** through sentence-transformers, never through an API: 10 models from MiniLM-L6 (22M) to bge-large and Qwen3-Embedding-0.6B ([docs/spec-v2.md](../spec-v2.md) §2). The corpus is embedded once per model and cached as `.npy` ([docs/RUNNING-v2.md](../RUNNING-v2.md), "Where things land"). On the CPU this takes "a few hours each for bge-large, nomic and Qwen3" and MIRAGE is "≈ 2.4× the embedding time" (RUNNING-v2.md §2, §5).
- **The proposed larger roster** (11 models, up to Qwen3-Embedding-4B and 8B) is a proposal made after the HPC news, not yet decided; it conflicts with the review board's 700-question plan. An 8B model in 16-bit needs about 16 GB for weights alone (my arithmetic: 8B × 2 bytes), so it does not fit a 16 GB T4 with headroom and does fit 24 GB.
- **Generator and judge run locally in Ollama:** `qwen3.5:9b` (generator, 6.6 GB at Q4_K_M) and `gemma4:12b` (judge, 7.6 GB), `num_ctx 8192`, one request at a time ([spec-v2.md](../spec-v2.md) §4, [local-llm.md](local-llm.md), `arena/config.py`). Both fit a 12 GB card, so a 16 GB card suffices for them; embedding and generation never run at the same time.
- **The judge is not a hosted API.** A hosted judge is only the fallback if validation fails (spec §4, §7). Validation passed (κ = 0.873), so the validated pair is `gemma4:12b` judging `qwen3.5:9b` output.
- **Volume.** 13 conditions × 700 queries ≈ 9.1k trials per dataset, two datasets (RepLiQA, MIRAGE). Pilot throughput on the local machine: about 9 h generation + 14 h judging per dataset, "about 2 days for both" ([spec-v2.md](../spec-v2.md), Run budget), so about 46 h of LLM time, plus 4 h for the judge-validation pilot (RUNNING-v2.md §3). If the question count rises to 1,500, scale this by 2.14 (about 99 h).
- **Data size.** The repo's `data/` is 218 MB now; the full run is "about 40,000 trials plus a few GB of vectors" and the trial table is 33 MB (session notes, "data warehouse" answer).
- **Vector store: none.** Search is exact brute-force over cached vectors, and Pinecone is "not at all" in scope ([spec-v2.md](../spec-v2.md) §2, §3; [pinecone.md](pinecone.md)).
- **Frontend/backend.** The React dashboard, FastAPI, Celery, Redis and PostgreSQL stack in `docker-compose.yaml` is "the old arena and is not used for thesis results" (README.md). The thesis run is a CLI (`arena/`) that needs only Python, Ollama and disk.
- **Hosted LLM cost for comparison:** the whole earlier workload would cost about $1 to $73 on hosted APIs ([local-llm.md](local-llm.md) §5). That is outside this note's scope and changes the judge.
- **What the repo says about the HPC cluster:** only that one is available and removes the CPU limit on embeddings. GPU type, scheduler, time limit, internet access on compute nodes and Ollama support are all still unknown (session notes, 11 Oct). A comparison with AWS on those terms is therefore impossible; the cluster is free to the student, and queueing and time limits are the unknowns.

### 2. GPU instances (checked 2026-10-13)

On-demand: AWS Price List, Linux, shared tenancy, version 2026-10-12 ([EC2 offer file](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/eu-central-1/index.json), [us-east-1](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json)). GPU memory and vCPU from the same files; the g6e specification matches [aws.amazon.com/ec2/instance-types/g6e](https://aws.amazon.com/ec2/instance-types/g6e/).

| Instance | GPU | VRAM | vCPU / RAM | On-demand eu-central-1 | On-demand us-east-1 | Spot saving eu / us (advisor) |
|---|---|---|---|---|---|---|
| g4dn.xlarge | T4 | 16 GB | 4 / 16 GiB | $0.658/h | $0.526/h | 62% / 60% |
| g6.xlarge | L4 | 24 GB | 4 / 16 GiB | $1.0064/h | $0.8048/h | 60% / 49% |
| g5.xlarge | A10G | 24 GB | 4 / 16 GiB | $1.258/h | $1.006/h | 50% / 56% |
| g6e.xlarge | L40S | 48 GB | 4 / 32 GiB | $2.327/h | $1.861/h | 43% / 50% |

- **Spot prices could not be read from a primary page.** The [Spot pricing page](https://aws.amazon.com/ec2/spot/pricing/) states only "up to 90% off" and that prices "adjust gradually based on long-term trends". The live price needs `aws ec2 describe-spot-price-history` with credentials. The "saving" column is AWS's public Spot Advisor file (`spot-bid-advisor.s3.amazonaws.com/spot-advisor-data.json`, last modified 2026-03-20, so possibly stale). Spot rate below = on-demand × (1 − saving), an estimate.
- Interruption frequency in that file for eu-central-1: g6.xlarge in the lowest band (under 5%), g4dn.xlarge and g5.xlarge in the 15 to 20% band, g6e.xlarge above 20%. The harness is resumable per stage ([RUNNING-v2.md](../RUNNING-v2.md): "Every command resumes where it stopped"), so an interruption costs the unfinished batch only.
- **Choice of GPU.** g6.xlarge is the cheapest 24 GB card; it fits the largest proposed embedding model (Qwen3-Embedding-8B in 16-bit) and both LLMs. g4dn.xlarge (16 GB) is cheaper and enough if the 8B embedding model is dropped. g6e (48 GB) is not needed.
- **No measured throughput exists for any of these GPUs.** The 46 h figure is from an AMD RX 6700 XT under Vulkan. An L4 or A10G is likely not slower, but that is an assumption; a 2-hour smoke run on AWS would settle it.

### 3. Services compared

- **EC2 + Docker/venv (fits).** Nothing to adapt: install Ollama and the pinned `requirements-v2.txt` (the file points to the PyTorch CPU wheels, so the CUDA build of torch must be installed instead for GPU embedding; this is a change to the install step, not to the code). EBS gp3 costs $0.0952 per GB-month in Frankfurt (EC2 offer file).
- **AWS Batch (no gain).** "There is no additional charge for AWS Batch" ([Batch pricing](https://aws.amazon.com/batch/pricing/)), so it costs the same as EC2, but it adds a container build, a compute environment and a job queue for a workload that is one sequential pipeline on one GPU with a persistent Ollama model store.
- **SageMaker (more expensive).** ml.g6.xlarge Processing in Frankfurt is $1.40896/h against $1.0064/h on EC2 (+40%); ml.g4dn.xlarge Processing $0.921/h against $0.658/h; notebooks and Studio are priced equal to or above Processing ([SageMaker offer file](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonSageMaker/current/index.json)). Managed spot applies to training jobs only, and nothing in the harness is a training job. SageMaker's own GPU quotas could not be verified (the quotas page returned no table), so assume they also start at 0.
- **Bedrock (does not fit).** The [model list](https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html) has embeddings from Amazon Titan, Nova Multimodal and Cohere (Embed English, Multilingual, v4) and TwelveLabs only: none of the roster's open models (bge, MiniLM, Qwen3-Embedding, nomic). For the LLMs it offers Gemma 3 12B, Gemma 4 26B-A4B and 31B, and Qwen3 32B, but not `gemma4:12b` or `qwen3.5:9b`. Frankfurt prices per 1K tokens ([Bedrock offer file](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/index.json), version 2026-10-10): Gemma 3 12B $0.000108 in / $0.000348 out ($0.000054 / $0.000174 batch). Judging 18.2k trials at 2,000 input and 200 output tokens (the token sizes of [local-llm.md](local-llm.md) §5) is 36.4M in + 3.64M out = $3.93 + $1.27 ≈ **$5.2** (about $2.6 batch). That is cheap but swaps the validated judge for a different model, which voids the validation (spec §7 would need repeating) and makes the run non-identical.
- **Vector store options (OpenSearch, Pinecone, etc.): not needed**, so their prices were not researched. See section 1.
- **Frontend/backend hosting (optional).** Only if a live dashboard is wanted: a `t3.medium` (2 vCPU, 4 GiB) costs $0.048/h in Frankfurt, 730 h × $0.048 = **$35/month**; `t3.small` (2 GiB) $0.024/h = $17.5/month. Whether the old stack (sentence-transformers, Celery, PostgreSQL, Redis) fits in 2 to 4 GiB was not tested. A standard-family instance has a default quota of 5 vCPUs and needs no request.
- **Storage and egress.** S3 Standard in Frankfurt is $0.0245 per GB-month for the first 50 TB ([S3 offer file](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonS3/current/index.json)). Data transfer out to the internet is $0.090 per GB beyond the free allowance ([data-transfer offer file](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AWSDataTransfer/current/index.json)); the size of the free allowance was not read from a primary page. Pulling about 1 GB of results (the trial tables and manifests) home costs at most $0.09. Inbound transfer (model downloads) was not checked.

### 4. Cost estimate

Assumed hours (a planning figure, not measured on AWS): 46 h LLM (repo), 4 h judge-validation pilot (repo), 10 h embedding allowance for 10 to 11 models on both corpora (my estimate; CPU times in the repo are "hours" per large model), 40 h margin for a smoke test, reruns and idle time = **100 GPU-hours**. Storage: a 100 GB gp3 volume for 2 months (kept so model downloads and vector caches survive spot interruptions) and 50 GB on S3 for 2 months.

| | Compute | Storage | Total |
|---|---|---|---|
| **A. Spot EC2 g6.xlarge, Frankfurt** (recommended) | 100 h × $1.0064 × (1 − 0.60) = **$40.3** | EBS 100 GB × $0.0952 × 2 = $19.0; S3 50 GB × $0.0245 × 2 = $2.5 | **≈ $62** |
| A'. Same, on-demand (if no spot capacity) | 100 h × $1.0064 = $100.6 | $21.5 | ≈ $122 |
| **B. SageMaker Processing ml.g6.xlarge, Frankfurt** | 100 h × $1.40896 = $140.9 | S3 $2.5 (no EBS) | ≈ $143 |
| **C. Hybrid:** compute on the HPC, AWS for an optional dashboard | HPC: $0 (free to the student) | t3.medium, 730 h × $0.048 = $35.0 per month; S3 $2.5 | ≈ $38 for the first month; about $100 for three months |

- Sensitivity: at 1,500 questions per dataset (about 99 h of LLM time) the same arithmetic gives 160 h, so A is 160 × $0.403 + $21.5 ≈ $86 and B is 160 × $1.409 + $2.5 ≈ $228.
- Adding a us-east-1 option does not change the ranking: g6.xlarge is $0.8048/h on-demand there, but its spot saving is only 49%, so spot is about $0.41/h, the same as Frankfurt. The choice of Frankfurt rests on its lower spot interruption band for g6 and on the user being in Europe, not on a price difference.
- Credits: new customers get "up to $200 over 6 months", $100 on sign-up and up to $100 more for exploring services, but the Free plan is "limited to select services only" and ends when the credits run out or after 6 months ([AWS Free Tier](https://aws.amazon.com/free/)). Whether GPU instances are allowed on the Free plan, and whether credits cover them, was not stated on that page. The Paid plan "qualifies for promotional credits" and allows all services, so upgrading to it is the likely route; then A is roughly covered by the credits.
- **Research credits do not apply:** the [Cloud Credit for Research programme](https://aws.amazon.com/research-credits) is open to faculty, research staff and "graduate, post-graduate, or PhD students"; student awards reach $5,000 but "typical review cycles are 90 to 120 days", longer than the time to the December deadline. This is a bachelor thesis ([CONTEXT.md](../../CONTEXT.md)). [AWS Educate](https://aws.amazon.com/education/awseducate/) is free training and labs; its page mentions no credits.

### 5. Quota, risks and comparison with the HPC cluster

- **GPU quota starts at zero.** "Running On-Demand G and VT instances" has a default of **0** and "All G and VT Spot Instance Requests" a default of **0**, both adjustable ([EC2 instance type quotas](https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-quotas.html)). Request 4 vCPUs (one g6.xlarge) for the Spot quota in eu-central-1 through Service Quotas. The quota docs do not give an approval time, so file the request before the compute is needed. (The docs also say EC2 "automatically increases your On-Demand Instance quotas based on your usage", but that does not help from 0.)
- **Reproducibility.** Pilot results were produced on Ollama with the Vulkan backend (spec §4). On NVIDIA hardware Ollama uses CUDA, so token-level outputs can differ even at `temperature 0` and `seed 42`; the spec expects repeatability only on the identical stack, and the manifest records versions and digests (spec §10). My inference: run each dataset entirely on one platform, and record which one in the manifest. Judge agreement (κ = 0.873) was measured on the local stack, so a stack change is a documented deviation and may justify a small re-check of the 150 labelled items.
- **HPC versus AWS, from the repo only.** The cluster costs the student nothing; AWS costs about $62 for the recommended plan and needs a quota request. The repo records nothing about cluster queue times, GPU model, time limits or Ollama support (session notes, 11 Oct), so the cluster's practical advantage cannot be weighed until David answers those four questions. AWS's advantage is on-demand availability with no queue.

## Recommendation

1. Use the HPC cluster first if it can run Ollama with a 16 GB or larger GPU and give multi-day allocations.
2. File the G/VT Spot quota request (4 vCPUs, eu-central-1) now, as insurance; it costs nothing.
3. If the cluster is too slow or restricted, run option A: a spot `g6.xlarge` in eu-central-1, a 100 GB gp3 volume, Ollama and the existing CLI, one dataset per platform. Stop the instance between stages; the EBS volume keeps the caches.
4. Skip SageMaker, Batch and Bedrock, and skip hosting the dashboard unless a live demo is wanted (about $35 per month).
