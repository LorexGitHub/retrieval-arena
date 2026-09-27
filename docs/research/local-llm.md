# How do the generator and judge run locally, and what would hosted cost?

Ticket: [LorexGitHub/retrieval-arena#7](https://github.com/LorexGitHub/retrieval-arena/issues/7) · Researched 2026-09-26/27 · Machine: Ryzen 5 5600X, 32 GB RAM, Radeon RX 6700 XT (12 GB, RDNA2, gfx1031), Windows 10.

## Question

How can the generator and the judge run locally on an RX 6700 XT under Windows (Ollama, LM Studio, llama.cpp Vulkan or ROCm/HIP, DirectML)? Which open-weight instruction models fit in 12 GB and are good enough to generate and to judge? What throughput should we expect for prompts of about 1.5k tokens? Are outputs deterministic at temperature 0 with a fixed seed? And what would the workload cost on cheap hosted APIs, and which of them honour a seed? The workload is ~6.5k generations (1.5k in / 100 out) plus ~20k judge calls (2k in / 200 out).

## Answer

- **Serving path:** run Ollama on Windows with its **Vulkan** backend, reached from LangChain.js through `ChatOllama` (`@langchain/ollama`). ROCm/HIP is not an option on this card. Ollama's Windows ROCm list covers RDNA3 only, and AMD's Windows HIP SDK table marks gfx1031 unsupported. Ollama recommends Vulkan for RDNA2 cards and enables it by default. The fallback, if stricter determinism control is needed, is `llama-server` (llama.cpp's official `win-vulkan-x64` build), reached through `ChatOpenAI` with `configuration.baseURL`.
- **Candidate generators** (fit in 12 GB at Q4_K_M): **Gemma 4 12B** (`gemma4:12b`, 7.6 GB) and **Qwen3.5-9B** (`qwen3.5:9b`, 6.6 GB). Both are Apache 2.0, and thinking mode must be switched off for both.
- **Candidate judges:** use the *other* family from the generator (Gemma 4 12B ↔ Qwen3.5-9B) to avoid self-preference. The judge-specialised alternatives are **Prometheus 2 7B**, which does rubric scoring against a reference answer, and **Selene-1-Mini (Llama-3.1-8B)**. They are older-base and must be validated against the manual annotations like any other judge. A stronger judge, **Gemma 4 26B-A4B** (MoE, 16–18 GB at 4-bit), does not fit in VRAM and would need CPU offload or hosting.
- **Wall-clock (estimate):** about **40–60 GPU-hours** for the whole workload with a 9–12B model on a single request slot. That is **roughly 2–3 days** of unattended running, and 85% of it is the judge. These numbers are extrapolated from community benchmarks and must be confirmed in the pilot.
- **Determinism:** locally, greedy decoding (`temperature: 0`) with a fixed `seed`, one slot and no prompt-cache reuse should repeat on the *identical* stack. llama.cpp itself warns that logits differ across batch sizes, so prompt caching and parallel slots can break repeatability. Hosted APIs are best-effort at most: OpenAI calls its seed not guaranteed, Anthropic has no seed, and DeepInfra lists none. **Store every output**, because the stored outputs are the reproducibility artifact.
- **Hosted fallback:** the whole workload (49.75M input + 4.65M output tokens) costs **~$1–$27 on cheap models** (DeepInfra open-weight $1–6, OpenAI nano/luna $4–7, Gemini Flash-Lite $7–27), **$73 on Claude Haiku 4.5**, and about half that on Batch tiers. Budget ×2–3 for pilots and reruns.

## Findings

### 1. Serving options on RX 6700 XT + Windows

| Option | Status on gfx1031 / Windows | LangChain.js access |
|---|---|---|
| **Ollama, Vulkan backend** | Works and is recommended. "Vulkan is enabled by default when the backend is installed" ([Ollama GPU docs](https://docs.ollama.com/gpu)). The Windows page says RDNA2/RX 6000 systems "may not expose ROCm v7 on current Windows AMD drivers. Vulkan is enabled by default and is the recommended fallback" ([docs/windows.mdx](https://github.com/ollama/ollama/blob/main/docs/windows.mdx)). | `ChatOllama` exposes `seed`, `temperature`, `numCtx`, `numPredict`, `topK`, `think`, `format` and `keepAlive` ([source](https://github.com/langchain-ai/langchainjs/blob/main/libs/providers/langchain-ollama/src/chat_models.ts)). Structured output works via `.withStructuredOutput()` ([docs](https://docs.langchain.com/oss/javascript/integrations/chat/ollama)). |
| Ollama, ROCm backend | Not supported. The Windows list is RX 7900 XTX … 7600 only; the `HSA_OVERRIDE_GFX_VERSION` override is documented "on Linux" only ([Ollama GPU docs](https://docs.ollama.com/gpu)). | n/a |
| **llama.cpp `llama-server`** | Official Windows builds ship `llama-b11193-bin-win-vulkan-x64.zip` and `...-win-rocm-10.0-x64.zip` ([release b11193, 2026-09-26](https://github.com/ggml-org/llama.cpp/releases/tag/b11193)). The ROCm build compiles gfx1031 ([release.yml](https://github.com/ggml-org/llama.cpp/blob/master/.github/workflows/release.yml)), but AMD lists RX 6700 XT / gfx1031 as ❌ Runtime, ❌ HIP SDK on Windows ([HIP SDK 7.2 system requirements](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/system-requirements.html)), so HIP is unsupported and unverified. | `POST /v1/chat/completions` is OpenAI-compatible ([server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)). Use `ChatOpenAI` with `configuration.baseURL`; `seed` is supported ([ChatOpenAI source](https://github.com/langchain-ai/langchainjs/blob/main/libs/providers/langchain-openai/src/chat_models/base.ts)). |
| LM Studio | Ships llama.cpp variants including Vulkan and ROCm ([blog](https://lmstudio.ai/blog)). Its system-requirements page says nothing about AMD support ([docs](https://lmstudio.ai/docs/app/system-requirements)). It uses the same engine as the rows above and has no advantage for a scripted harness. | OpenAI-compatible server via `ChatOpenAI` + `baseURL` (not re-verified here). |
| DirectML | **Not researched** (out of token budget). It is not needed, since Vulkan covers the card. | n/a |

Ollama's `/v1` OpenAI layer supports `seed`, `temperature` and `response_format`, but "the OpenAI API does not have a way of setting the context size" ([openai-compatibility](https://github.com/ollama/ollama/blob/main/docs/api/openai-compatibility.mdx)). **Use native `ChatOllama` with `numCtx`.** Ollama's default context is **4096** tokens, and `OLLAMA_NUM_PARALLEL` defaults to **1** ([FAQ](https://github.com/ollama/ollama/blob/main/docs/faq.mdx)). Set `numCtx` ≈ 4096–8192 explicitly so a 2k-token judge prompt plus rubric can never be silently truncated.

### 2. Candidate models (all fully in 12 GB VRAM at Q4_K_M unless noted)

| Model | Ollama tag / size | License, notes | Role |
|---|---|---|---|
| **Gemma 4 12B** | `gemma4:12b-it-q4_K_M` 7.6 GB (QAT 7.2 GB, q8_0 13 GB), 256K ctx ([tags](https://ollama.com/library/gemma4/tags)) | Apache 2.0, 11.95B params. Thinking turns on only if the `<|think|>` token is in the system prompt. The card recommends temperature 1.0 / top_p 0.95 / top_k 64 ([model card](https://ai.google.dev/gemma/docs/core/model_card_4)). | generator or judge |
| **Qwen3.5-9B** | `qwen3.5:9b-q4_K_M` 6.6 GB, 256K ctx, text+image ([tags](https://ollama.com/library/qwen3.5/tags)) | Apache 2.0, Feb 2026. **Thinking is on by default**; disable it (`think: false` / `enable_thinking: False`). Non-thinking sampling: temperature 0.7, top_p 0.8, top_k 20 ([HF card](https://huggingface.co/Qwen/Qwen3.5-9B)). Its hybrid Gated-DeltaNet ops (`GATED_DELTA_NET`, `SSM_CONV`) are ✅ on Vulkan ([ops.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md)). | generator or judge |
| Prometheus 2 7B | GGUF on HF (not in the Ollama library) | Apache 2.0, Mistral-Instruct base. Absolute 1–5 grading from instruction + response + **reference answer** + rubric, output `Feedback: … [RESULT] n` ([HF card](https://huggingface.co/prometheus-eval/prometheus-7b-v2.0); [paper](https://arxiv.org/abs/2405.01535)). | judge |
| Selene-1-Mini-Llama-3.1-8B | GGUF quants linked from the card | Released 2025-01-27, 128K ctx. Absolute, classification and pairwise modes. Claims to outperform GPT-4o on RewardBench, EvalBiasBench and AutoJ ([HF card](https://huggingface.co/AtlaAI/Selene-1-Mini-Llama-3.1-8B)); this is a vendor claim. | judge |
| Gemma 4 26B-A4B (MoE, 3.8B active) | `gemma4:26b-a4b-it-q4_K_M` 18 GB / QAT 16 GB ([tags](https://ollama.com/library/gemma4/tags)) | **Exceeds 12 GB.** It needs partial CPU offload (32 GB RAM makes that possible; speed unmeasured) or DeepInfra hosting at $0.07 / $0.34 ([pricing](https://deepinfra.com/pricing)). | stronger judge option |

Both model cards recommend *sampling*, not greedy decoding. Greedy (`temperature: 0`) buys reproducibility at a possible small quality cost; the prompt ticket must decide.

### 3. Throughput (community measurements + my extrapolation)

The llama.cpp Vulkan scoreboard ([discussion #10879](https://github.com/ggml-org/llama.cpp/discussions/10879)) is community data for Llama 2 7B Q4_0 (3.56 GB) on an **RX 6700 XT**:

- no flash attention (FA): pp512 **1051 t/s**, tg128 **83.9 t/s**
- FA on: pp512 1011 t/s, tg128 81.9 t/s
- measured at commit 6d75883, OS not stated

The ROCm scoreboard ([#15021](https://github.com/ggml-org/llama.cpp/discussions/15021)) has no 6700 XT entry. For the RX 6800 XT, HIP gives 1447 / 84 t/s against Vulkan's 1753 / 100 t/s, so on RDNA2 HIP offers no speed reason to fight for it.

**Extrapolation (mine, unverified):** token generation scales with 1/weight-bytes and prompt processing with roughly 1/params.

| Model | pp (t/s) | tg (t/s) | Generation (1.5k in + 100 out) | Judge call (2k in + 200 out) | 6.5k gen + 20k judge |
|---|---|---|---|---|---|
| 9B @ 6.6 GB | ~780 | ~50 | ~3.9 s | ~6.6 s | ~7 h + ~37 h ≈ **44 h** |
| 12B @ 7.6 GB | ~590 | ~39 | ~5.1 s | ~8.5 s | ~9 h + ~47 h ≈ **56 h** |

Add ~20–30% overhead. The totals exclude pilots, judge-validation runs and reruns. Parallel slots or prefix caching would speed things up but trade away determinism (§4). The hybrid-attention Qwen3.5 may deviate from this dense-model scaling. **Measure `llama-bench` / Ollama `eval_count`/`eval_duration` on the real model in the pilot.**

### 4. Determinism

- llama.cpp: `seed` defaults to `-1` (random) and `temperature` to 0.8. Its README warns: "the logits are **not** guaranteed to be bit-for-bit identical for different batch sizes … enabling [`cache_prompt`] can cause nondeterministic results." `-np` and continuous batching are on/auto by default ([server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)). The strict recipe:
  - `temperature: 0` and a fixed `seed`
  - `-np 1` and `cache_prompt: false`
  - pinned build, GGUF file hash and `num_ctx`
- Ollama: `seed` is documented as "Random seed used for reproducible outputs" ([API](https://docs.ollama.com/api/generate)), and a single slot is the default. I found **no documented switch to disable prompt-prefix reuse**, so strict repeatability under Ollama is unverified; test it.
- Hosted APIs:
  - **OpenAI**: `seed` is "best effort … Determinism is not guaranteed"; watch `system_fingerprint` ([API reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create), [cookbook](https://developers.openai.com/cookbook/examples/reproducible_outputs_with_the_seed_parameter)). gpt-5-nano is a reasoning model and bills reasoning tokens as output. I did not verify its temperature support.
  - **Gemini**: `GenerationConfig.seed` exists: "Seed used in decoding. If not set, the request uses a randomly generated seed" ([API](https://ai.google.dev/api/generate-content)).
  - **DeepInfra**: `seed` is **not listed** among the supported parameters ([docs](https://docs.deepinfra.com/chat/overview)).
  - **Anthropic**: no `seed` parameter. "Even with `temperature` of `0.0`, the results will not be fully deterministic", and temperature is deprecated for models after Opus 4.6 ([Messages API](https://platform.claude.com/docs/en/api/messages)).

### 5. Hosted cost for the full workload

Token totals:

- Generator: 6,500 × 1,500 = 9.75M input; 6,500 × 100 = 0.65M output.
- Judge: 20,000 × 2,000 = 40M input; 20,000 × 200 = 4M output.
- **Total: 49.75M input, 4.65M output.**

Cost = 49.75 × input price + 4.65 × output price, with prices per 1M tokens. The generator's share is ~18%; the judge is the rest.

| Model (source) | $ in / out per 1M | Standard | Batch | Seed |
|---|---|---|---|---|
| DeepInfra Llama-3.1-8B-Instruct-Turbo ([pricing](https://deepinfra.com/pricing)) | 0.02 / 0.04 | 1.00 + 0.19 = **$1.18** | – | not listed |
| DeepInfra gemma-4-26B-A4B-it | 0.07 / 0.34 | 3.48 + 1.58 = **$5.06** | – | not listed |
| DeepInfra Qwen3.5-9B (same weights as local) | 0.10 / 0.15 | 4.98 + 0.70 = **$5.67** | – | not listed |
| OpenAI gpt-5-nano ([pricing](https://developers.openai.com/api/docs/pricing)) | 0.05 / 0.40 | 2.49 + 1.86 = **$4.35** + reasoning tokens | $2.17 | best-effort |
| OpenAI gpt-4.1-nano | 0.10 / 0.40 | 4.98 + 1.86 = **$6.84** | $3.42 | best-effort |
| OpenAI gpt-6-luna (short context) | 0.10 / 0.50 | 4.98 + 2.33 = **$7.30** | $3.65 | not checked |
| Gemini 2.5 Flash-Lite ([pricing](https://ai.google.dev/gemini-api/docs/pricing)) | 0.10 / 0.40 | **$6.84** | ~$3.42 (batch input $0.05 verified) | yes |
| Gemini 3.5 Flash-Lite | 0.30 / 2.50 | 14.93 + 11.63 = **$26.55** | $13.28 | yes |
| Claude Haiku 4.5 (claude-api skill reference, cached 2026-06-24) | 1.00 / 5.00 | 49.75 + 23.25 = **$73.00** | ~$36.50 (50% Batch) | none |

Two caveats apply to the Gemini free tier and to cached input. First, Gemini's free tier marks content as "used to improve our products", so don't use it for the thesis data. Second, cached-input discounts (for example gpt-6-luna's cached input at $0.01) could cut the judge's repeated rubric prefix, but I did not model them.

## Implications for the map

- **"Which generator and judge, served how?"**
  - Serve with Ollama (Vulkan) via `ChatOllama`, with `llama-server` + `ChatOpenAI(baseURL)` as the strict-determinism fallback.
  - Shortlist Gemma 4 12B and Qwen3.5-9B, used cross-family as generator and judge; Prometheus 2 7B / Selene Mini are the judge-specialised challengers.
  - Record the model digest, runtime version, backend, driver and `num_ctx` in every trial.
  - If a stronger judge than 12B is wanted, host that one role (DeepInfra gemma-4-26B-A4B is ~$4 for all judge calls) or test CPU offload.
- **"Pilot: do shortlisted datasets give retrieval spread and headroom?"**
  - The pilot should also measure real tokens/s and the per-trial wall-clock on this GPU.
  - It should run a **repeatability check**: rerun ~100–200 trials and report the identical-output rate.
  - Estimated local cost of a pilot of ~50 queries × 13 conditions: ~1–2 h of generation.
- **"What k, metric cutoffs, prompt and answer format does every trial use?"**
  - Fix `temperature: 0` (or a documented seed + sampling setting), `numPredict` (≈150 for answers, ≈300 for judge output), `numCtx`, and thinking **off**.
  - Keep the input budget ≤ ~1.5k tokens: k × chunk size drives prompt-processing time, which is ~40–50% of local generation time.
  - Use JSON/structured output (`format` / `withStructuredOutput`) for judge scores.

## Open questions and surprises

- **University GPU access does not look like a must.** Roughly 2–3 days of local compute fits a 2–3-month plan comfortably, and hosted spot-runs cost under $30. It becomes useful only for a judge larger than ~14B dense or for many full reruns.
- Surprise: AMD's Windows HIP SDK 7.2 page marks *all* listed RDNA2 cards (including RX 6800/6900) ❌. The page itself says it is "legacy documentation", and I did not check the newer ROCm-on-Windows docs.
- Surprise: the model landscape moved past my training data. Current options include Gemma 4, Qwen3.5/3.6/3.8, Granite 4.2 and others ([Ollama library](https://ollama.com/library?sort=newest)). Only Gemma 4 and Qwen3.5 were checked here.
- Unverified:
  - Whether Ollama can disable prompt-cache reuse.
  - Whether the win-rocm llama.cpp build actually runs on gfx1031.
  - DirectML entirely.
  - LM Studio's AMD/ROCm support list.
  - Speed of the MoE judges with CPU offload.
  - Gemini 2.5 Flash-Lite's batch output price and any deprecation date.
  - gpt-6-luna's parameter support.
- Method question for the judge ticket: greedy decoding departs from both vendors' recommended sampling. Does greedy judging change agreement with the manual annotations?
