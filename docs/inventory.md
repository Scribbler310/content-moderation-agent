# Inventory (Phase 0, 2026-12-19)

Read-only checks. Nothing was installed or changed.

## System

| Item | Found |
|---|---|
| OS | Windows 11 Pro 10.0.26300 (native; WSL2 has no Linux distributions installed) |
| CPU | Intel Core Ultra 7 270K Plus |
| Board | Gigabyte Z890 EAGLE WIFI7 PLUS |
| RAM | 31.4 GB usable (32 GB DDR5-6000) |
| GPU | AMD Radeon RX 9070 XT, 16 GB, gfx1201, driver 32.0.32029.2010 (2026-11-17) |
| Free disk | C: 593 GB |

## Tools

| Tool | Status |
|---|---|
| Python | 3.11.9 (default `python`) and 3.12 (`py -3.12`) |
| uv | not installed (plain `venv` + `pip` is enough) |
| git | 2.55.0.windows.5 |
| GitHub CLI | gh 2.102.0 |
| Docker | Docker Desktop CLI 29.9.3 installed, engine not running. On Windows its Linux engine needs WSL2, which has no distribution yet, so Phase 4 will need approval for that |
| Podman | not installed |
| amd-smi / rocm-smi | not installed. GPU power for the energy-cost estimate needs another source (Phase 2) |
| Ollama | installed, server running with no model loaded |

## PyTorch and the GPU

- **Today:** no PyTorch on this PC can use the GPU. The only install is `torch 2.11.0+cpu` inside the serving project's venv (not used here). No DirectML.
- **AMD's documented Windows route** (rocm.docs.amd.com, Radeon/Ryzen docs, checked 2026-12-19): ROCm 7.2.1, `torch 2.9.1+rocm7.2.1`, Python 3.12 only, RX 9070 XT listed. The limitations page says "No ML training support" on Windows and "only LLM batch sizes of 1 are officially supported". A public issue (ROCm/TheRock #8095) reports BF16 training diverging on Windows compared with Linux on the same card.
- **Newer wheels** on AMD's index `https://stable.repo.amd.com/rocm/whl-next/` (redirects to `/rocm/pytorch/whl-next/`, checked 2026-12-19): `torch 2.15.0+rocm10.2.0` Windows wheels for Python 3.11 to 3.14, plus `amd-torch-device-gfx1201`. From ROCm 7.13 AMD unified its docs across hardware; these wheels are newer than what the Radeon Windows pages describe. The serving project already runs llama.cpp on ROCm 10.0 libraries from this index.
- **Conclusion:** GPU fine-tuning is worth a timeboxed try inside a project venv, with an FP32 vs mixed-precision sanity check. CPU and Kaggle are fallbacks (DECISIONS D0.3).

## The serving project (read-only)

| Item | Found |
|---|---|
| Location | `C:\Users\badit\projects\llm-serving-bench` (separate repo; this project sits beside it, not inside it) |
| State | Paused 2026-12-19 after its Phase 2. Kubernetes, gateway and monitoring phases not built |
| Engine | llama.cpp `llama-server` build b13468 (commit 87a9305f0), official Windows ROCm 10.0 zip, in `vendor/rocm/` |
| ROCm libraries | `.venv-rocm` (AMD `rocm[libraries]==10.0.0` + `rocm-sdk-device-gfx1201==10.0.0`), put on PATH by `tools/rocm-env.ps1` |
| Default model | Qwen3-4B-Instruct-2507, **Q4_K_M** (`models/gguf/qwen3-4b-instruct-2507-Q4_K_M.gguf`, 2.50 GB) |
| How it starts | `vendor/rocm/llama-server.exe -m <gguf> -dev ROCm0 -ngl 99 -fa on -c 32768 -np 16 --metrics --host 127.0.0.1 --port 8080` |
| Endpoint | OpenAI-compatible `http://127.0.0.1:8080/v1` (chat completions, `/health`, `/metrics`) |
| Where it runs | natively on Windows. No WSL2, no Kubernetes |
| Gateway | none (planned for its Phase 3, not built): no API key, no rate limit |
| Running now | no. `GET http://127.0.0.1:8080/health` got no answer |
| Measured speed | Q4_K_M: 168 tok/s for 1 user, 1,061 tok/s total at 16 users; Qwen3.5 9B Q4_K_M: 99 and 601 |

## Local instruct models

Metadata is from the serving project's GGUF header scan (its docs/inventory.md, 2026-12-18), re-checked against `ollama list` today (same 16 models).

| Model | Params | Quant | GB | Context | License | Path | Fit for this project |
|---|---|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 4.0B | Q4_K_M (also BF16 to Q3_K_M) | 2.50 | 262,144 | Apache-2.0 | serving repo `models/gguf/` | **primary**: the serving default, non-thinking, fast |
| qwen3.5:9b | 9.0B | Q4_K_M | 5.63 | 262,144 | Apache-2.0 | Ollama blob `sha256-02d45dc1cf45...` | **7-9B candidate**: measured in serving project; thinking model (can be switched off) |
| ministral-3:8b | 8B | Q4_K_M | 6.02 | 262,144 | Apache-2.0 (Ollama page) | Ollama blob `3ea32f882c99` | alternative 8B, different family |
| phi4-mini:3.8b | 3.8B | Q4_K_M | 2.49 | 131,072 | MIT | Ollama blob `3c168af1dea0` | alternative 4B, different family |
| gemma4:12b | 12B | Q4_K_M | 7.38 | 262,144 | Apache-2.0 | Ollama blob `bb722270d543` | optional larger point |
| qwen2.5-coder:7b | 7B | Q4_K_M | 4.68 | 32,768 | Apache-2.0 | Ollama | code model, not suited |
| deepseek-r1:14b | 14B | Q4_K_M | 8.99 | 131,072 | MIT | Ollama | long reasoning output, slow per post |
| gpt-oss:20b | 20B MoE | MXFP4 | 13.79 | 131,072 | Apache-2.0 | Ollama | fits, but little room for KV cache |
| hermes4:14b, nouscoder:14b | 14B | Q6_K | 12.12 | 40,960 / 81,920 | Apache-2.0 | Ollama | large; nouscoder is a code model |
| defiant-fable:9b (+mtp), gpt-oss-heretic:20b | 9B / 20B | Q8_0 / IQ4_NL | 10.5 / 11.8 | | Apache-2.0 | Ollama and `C:\Users\badit\AI-models\gguf` | uncensored merges: unknown moderation behaviour, excluded |
| d3:4b, tev1:4b | 4B | Q8_0 | 5.2 / 4.6 | 262,144 | Apache-2.0 / none | Ollama | narrow community fine-tunes, excluded |

Hugging Face cache (`~/.cache/huggingface/hub`): Qwen3-4B-Instruct-2507 safetensors (the source of the GGUFs) and non-chat models (vision, speech, time series). No LM Studio folder.

## Datasets (Hugging Face API, checked 2026-12-19)

| Dataset | HF id | Gated | License | Size | Commit |
|---|---|---|---|---|---|
| Civil Comments | `google/civil_comments` | no | CC0-1.0 | ~2M | f2970eb3a5 |
| HateXplain | `Hate-speech-CNERG/hatexplain` | no | CC-BY-4.0 | ~20k | f6a8b7de6e |
| Jigsaw Toxic Comment (public mirror) | `thesofakillers/jigsaw-toxic-comment-classification-challenge` | no | CC-BY-SA-3.0 (Wikipedia text) | ~160k train (+test) | 50f3c926ec |
| Jigsaw (Google's loader) | `google/jigsaw_toxicity_pred` | no, but its script needs the files downloaded from Kaggle by hand | CC0 labels | | 9fca5f507a |
| SMS Spam Collection | `ucirvine/sms_spam` | no | card says "unknown"; UCI lists CC BY 4.0 | 5,574 | cae486f927 |

A spam set of social-media comments (for example the UCI YouTube Spam Collection) is checked in Phase 1 as a closer match to forum posts.
