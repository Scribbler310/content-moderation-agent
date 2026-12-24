# Decisions

A dated log of every choice: the options considered, the choice, and why. Each phase ended with a review checkpoint before the next began; Phase 0 proposals were approved on 2026-12-19.

## 2026-12-19 D0.0: Repo location (decided)

- **Choice:** `~/projects/content-moderation-agent`, a separate git repo beside `llm-serving-bench`.
- **Why:** keeps this project's history separate from the serving benchmark it reuses (llama-server build, model files), and keeps the repo out of a cloud-synced folder that would sync virtual environments and datasets.
- **Git identity:** the same repo-local GitHub noreply identity as the serving project (`Scribbler310`), so no personal email ends up in commits.

## 2026-12-19 D0.1: LLM for the agent (APPROVED 2026-12-19)

- **Primary: Qwen3-4B-Instruct-2507 Q4_K_M,** the serving project's chosen default. It is the same file, opened read-only from the serving repo's `models/gguf/`. Non-thinking (no hidden reasoning tokens), 168 tok/s for one request, and 9.2 GB of VRAM with 16 slots of 2,048 tokens. A moderation prompt (policy plus a few examples plus the post) is about 1,500 to 2,500 tokens, so the plan is 8 slots of 4,096 tokens with the same 32,768-token cache.
- **7-9B alternative: Qwen3.5 9B Q4_K_M** (Ollama blob, read-only), already benchmarked in the serving project (99 tok/s for one request, 8.9 GB with 16 slots). It is a thinking model. For moderation its reasoning would be switched off (`chat_template_kwargs: {"enable_thinking": false}`) so the comparison measures model size rather than reasoning length. A thinking-on run can be one extra data point.
- **Optional third:** Phi-4-mini 3.8B (MIT, a different family at the same size as the primary), to separate "size" from "model family". Run only if time allows.
- **Excluded:** uncensored merges (their moderation behaviour is unpredictable), reasoning-only models (deepseek-r1: too many tokens per post), code models, and anything over about 12 GB (no room for KV cache).
- **Structured output:** llama-server's `response_format: {"type": "json_schema", "json_schema": {...}}`, which llama.cpp turns into a grammar that constrains sampling, so the output always parses. Pydantic validates the fields afterwards. A raw GBNF grammar is the fallback if a schema feature is not supported. Temperature 0 and a fixed seed.
- **Endpoint:** one environment variable, `LLM_BASE_URL`, default `http://127.0.0.1:8081/v1`. Port 8081 so it never clashes with the serving project's 8080.
- **Gateway:** the serving project has no gateway yet (no key, no rate limit), so evals call llama-server directly. If a gateway exists later, evals should still go direct, because rate limits would distort latency numbers.
- **How it starts:** `scripts/start-llm.ps1` in this repo runs the serving project's existing `vendor/rocm/llama-server.exe` with its ROCm libraries on PATH, read-only, and changes nothing in that repo.

## 2026-12-19 D0.2: Datasets and label scheme (APPROVED 2026-12-19)

- **Labels: single-label, with a precedence order: spam > harassment > toxic > ok.** Each post gets exactly one label, the first that applies.
  - **spam:** unsolicited promotion, scams, phishing, link or follower bait, repetitive commercial content.
  - **harassment:** abuse aimed at a person or group: insults at someone, threats, identity-based attacks, slurs used against people.
  - **toxic:** rude, profane, obscene or hostile content that is not aimed at a specific person or group.
  - **ok:** everything else, including heated but civil disagreement, profanity-free criticism, and identity terms in neutral use.
- **Why single-label:** one confusion matrix, one routing decision per post for the cascade, and cost per post stays simple. Overlaps are rare (a toxic spam post is still spam, the label that drives the action), and the precedence rule makes the overlap explicit in POLICY.md instead of hiding it. Multi-label would double the eval and threshold work for little product value.
- **Why spam first:** it is a different axis (intent to sell or scam), and the action differs (removal, account review). **Harassment before toxic:** targeting a person is the more severe harm.
- **Sources and mapping** (details and counts go in DATA.md in Phase 1):
  - **Civil Comments** (CC0): rater fractions. `threat`, `identity_attack` or `insult` >= 0.5 maps to harassment; otherwise `toxicity` >= 0.5 maps to toxic; `toxicity` < 0.1 maps to ok. The 0.1 to 0.5 band is dropped as ambiguous.
  - **Jigsaw Toxic Comment** (public HF mirror, CC-BY-SA-3.0 text): `threat`, `insult` or `identity_hate` map to harassment; only `toxic`, `severe_toxic` or `obscene` map to toxic; no flag maps to ok.
  - **HateXplain** (CC-BY-4.0): majority vote. `hatespeech` maps to harassment (it always has a target group), `offensive` maps to toxic, `normal` maps to ok. Its "identity term in a neutral sentence" posts feed the hard-cases slice.
  - **Spam:** a public set of social-media comment spam (YouTube Spam Collection or similar, checked in Phase 1) as the main source, plus SMS Spam Collection. Known risk: SMS "ham" reads differently from forum posts, so a classifier could learn "SMS style" instead of "spam". Mitigation: use only the spam side of SMS, and take ok examples from the toxicity sets.
- **Not used:** the Kaggle-only Jigsaw files (they need a sign-in; the public mirror is enough).

## 2026-12-19 D0.3: Where to fine-tune the classifier (APPROVED 2026-12-19)

- **Plan A, the GPU (timeboxed to about 3 hours):** a separate venv, `.venv-train` (Python 3.12), with AMD's `torch 2.15.0+rocm10.2.0` Windows wheel and the gfx1201 device package from `https://stable.repo.amd.com/rocm/whl-next/` (checked 2026-12-19). These are pip installs inside this repo, so no system change. AMD's Radeon Windows docs still say "No ML training support" for 7.2.1, and one issue reports BF16 divergence, so the first run is a sanity check: the same small fine-tune in FP32 on GPU and on CPU should reach about the same dev loss. Then try mixed precision (FP16) and keep it only if it matches.
- **Plan B, CPU:** DistilBERT on a 20k to 30k training subset at a max length of 128 tokens. Roughly 1 to 2 hours per epoch on the 270K Plus, and enough for a solid baseline.
- **Plan C, Kaggle free T4:** this repo would include a notebook that you run with your own Kaggle account; the trained weights come back as a download.
- **Model:** DeBERTa-v3-small first (the strongest small encoder for classification in published comparisons), with DistilBERT as the fast, low-risk fallback. ModernBERT-base is a possible third if time allows. The final pick is by dev macro F1.
- **VRAM schedule:** training and llama-server never run at the same time. Phase 1 trains with no server; from Phase 2 on, the classifier only runs inference, on CPU or GPU at under 1 GB next to llama-server.

## 2026-12-19 D0.4: Eval set size (APPROVED 2026-12-19)

- **eval_v1: about 2,000 posts.** About 450 per label from held-out test splits (balanced, so no label's metrics rest on a handful of examples), plus a hard-cases slice of about 200: sarcasm, quoted abuse, reclaimed terms, identity terms in neutral sentences, spam that reads like normal text, and obfuscated words. Each hard case is tagged with its slice.
- **Why 2,000:** with 450 examples per label, a per-label F1 has a 95% bootstrap interval of roughly +/-3 points, enough to see real differences between pipelines. A full LLM run over 2,000 posts takes minutes rather than hours at the measured serving speed (about 10 to 20 minutes for the agent with tool calls).
- **Hard cases:** selected first by rules (identity-term lists, quote marks plus an abusive term, leetspeak patterns, link-free spam), then checked by hand from truncated previews. They are kept in their source label and not relabelled unless clearly wrong, and every change is logged.
- **Freezing:** committed as `data/eval/eval_v1.jsonl` with `VERSION`, a SHA-256 checksum and a datasheet. Never edited; fixes go into eval_v2.

## 2026-12-19 D1.1: Spam source and data handling (decided)

- **Spam:** the audited YouTube Spam Collection (social-media comments, which match forum posts better than SMS) plus the spam side of the SMS Spam Collection. The YouTube ham comments are used as ok examples, so a model cannot learn "YouTube-style text means spam". Rejected: `Deysi/spam-detection-dataset` (no documented origin) and the small HF "social spam" sets (no license, unclear provenance).
- **HateXplain** is loaded from the Hub's auto-converted parquet branch, because `datasets` 5.x no longer runs loading scripts. The branch is pinned to its commit in `data/raw/manifest.json`.
- **Sampling cap of 30,000 per (source, label):** keeps the pool to about 150k rows, so MinHash dedupe takes seconds and training subsets stay manageable. It also stops Civil Comments from swamping the other sources.
- **Dedupe before splitting, one row per near-duplicate cluster:** this makes leakage impossible by construction rather than by a grouped split. The cost is 2,416 rows (1.6%).
- **Conflicting-label clusters dropped (204):** two near-identical posts with different labels are label noise. Keeping either would teach or test a coin flip.
- **Posts over 1,000 characters dropped (3,447):** they bound LLM prompt length and cost. This is a limitation for long posts.

## 2026-12-19 D1.2: eval_v1 composition (decided)

- **1,907 rows:** a main part of 450 toxic, 450 harassment, 361 spam and 450 ok, plus 196 hard cases in 6 slices of up to 35.
- **Spam is short of 450** because only 382 unique spam posts exist in the test split (30% of all spam already went to test). Moving more spam out of train would leave the classifier only a few hundred examples. 361 still gives a per-label F1 interval of about +/-3 to 4 points.
- **84 YouTube ham comments forced into the main ok part,** so the eval catches a "YouTube style means spam" shortcut. At random, only about 6 would land there.
- **"sarcasm" renamed "sarcasm_markers"** after the hand check: the rule finds marker phrases, and many matches are sincere.
- **Labels not re-annotated:** eval_v1 keeps source labels so it is reproducible from public data. Label problems found later go into eval_v2 with a change log.

## 2026-12-19 D1.3: Threshold tuning objective (decided)

- **Problem found:** per-class decision weights tuned on dev for plain macro F1 made eval_v1 *worse* for TF-IDF (0.7507 to 0.7459). Spam is 0.9% of dev but 20% of eval_v1, so tuning on dev's mix learned to under-predict spam.
- **Choice:** tune on dev, but optimise **class-balanced** macro F1 (each true label weighted equally, `eval.metrics.confusion(balanced=True)`), which matches eval_v1's near-equal label mix. eval_v1 is never used for tuning.
- **Result:** the weights now transfer: TF-IDF eval_v1 macro F1 0.7507 (argmax) to 0.7550 (tuned).
- **Recorded:** both the argmax and the tuned run are saved for every classifier, so the effect of tuning is always visible.

## 2026-12-19 D1.4: Classifier training on the GPU, FP32 (decided)

- **Stack:** `.venv-train` (Python 3.12) with `torch 2.15.0+rocm10.2.0[device-gfx1201]` from AMD's index (checked 2026-12-19), transformers 5.27.1, accelerate 1.16.0. 4.5 GB, all inside the repo, gitignored.
- **Sanity check** (same 40 steps on 1,280 posts, `results/sanity_deberta-v3-small.json`): GPU FP32, FP16 and BF16 end at the same loss (1.195 to 1.198); CPU FP32 ends at 1.158, a gap within dropout noise since CPU and GPU draw different random numbers. The GPU is 100x faster (7.8 s vs 793 s).
- **Choice: FP32 on the GPU.** Mixed precision saved only 25% of the time here, and a public issue (ROCm/TheRock #8095) reports BF16 training diverging on Windows. FP32 removes that risk for the cost of a few minutes.
- **Model:** DeBERTa-v3-small (MIT, 141M parameters with embeddings), max length 128 tokens, batch 32, learning rate 3e-5, linear schedule with 6% warmup, 3 epochs, square-root inverse-frequency class weights in the loss (spam has 726 training rows), best epoch by class-balanced dev macro F1.
- **transformers 5 gotcha:** `from_pretrained` now loads weights in the checkpoint's dtype; `dtype=torch.float32` must be explicit for training.

## 2026-12-19 D1.5: Scores alongside labels, and a borderline eval set (approved in review)

- **Question raised in review:** "instead of classification what about a spectrum?"
- **Options:** keep 4 labels only; switch to continuous scores; **labels as the decision plus scores** (chosen).
- **Why not scores only:** spam is a different axis from abuse (polite spam scores near zero on any toxicity scale). Only Civil Comments has continuous ground truth (Jigsaw and the spam sets are binary, HateXplain has 3 votes). Scores an LLM states for itself are poorly calibrated. And the brief's per-label F1 and CI gate, plus the frozen eval_v1, are label-based.
- **What is added:**
  1. Every pipeline reports per-axis scores with its label: `abuse` (0 to 1), `targeted` (0 to 1) and `spam` (0 to 1). Classifiers derive them from class probabilities (abuse = P(toxic) + P(harassment), targeted = P(harassment)). The LLM pipelines will be scored with a method chosen in Phase 2 (a verbalised score, or token log-probabilities if llama-server returns them).
  2. **eval_scores_v1** (frozen, 800 Civil Comments posts): 600 from the 0.1 to 0.5 toxicity band that the label mapping drops (150 per 0.1 bin), plus 100 clear-ok and 100 clear-toxic anchors from the test split (not in eval_v1). Each row keeps the rater fractions. There are no near-duplicates of train, dev, test or eval_v1.
  3. Metrics (`eval/scoring.py`): Spearman correlation with rater fraction (all rows and borderline only), anchor AUC, calibration (ECE and MAE against rater fraction), and the share of borderline posts given a confident score (< 0.05 or > 0.95).
  4. The API will return the scores and map them to actions (allow, warn, hide, remove) with per-platform thresholds (Phase 4).
- **Known limit:** Civil Comments fractions are coarse, because most posts had 4 to 10 raters, so scores cluster at 0.2, 0.25, 0.3 and so on. Spearman uses tie-aware ranks.
- **First result:** TF-IDF ranks well (anchor AUC 0.965, Spearman 0.59) but is badly calibrated (ECE 0.35; clear-ok posts average 0.31), because it was trained on a mix that is 57% abusive. Calibrating on separate held-out rater data is planned for Phase 3.

## 2026-12-19 D1.6: Classifier for the cascade: DeBERTa-v3-small, on the GPU (decided)

- **Candidates on eval_v1 (dev-tuned weights):** DeBERTa-v3-small 0.812, DistilBERT 0.792, TF-IDF 0.755 macro F1.
- **Paired bootstrap:** DeBERTa beats DistilBERT by +0.019 (95% CI +0.005 to +0.033), a real difference even though the two separate CIs overlap.
- **Where it runs:** single-post latency is 7.8 ms on the GPU and 188 ms on the CPU (DistilBERT: 5.0 and 43 ms). DeBERTa therefore runs on the GPU next to llama-server in Phase 2. It needs well under 1 GB of VRAM, and llama-server with Qwen3-4B Q4_K_M uses about 9 GB. If VRAM contention shows up, DistilBERT on CPU (43 ms) is the fallback.
- **Known weakness to carry into Phase 3:** on eval_scores_v1, DeBERTa gives 66% of borderline posts a near-certain score (< 0.05 or > 0.95) and has ECE 0.41. Its labels are good, its probabilities are overconfident, and the cascade's confidence band depends on them, so calibration (temperature scaling or isotonic regression on held-out rater data) comes before the band sweep.
- **Not tried, given the time budget:** ModernBERT-base, longer training, label smoothing (it would also reduce overconfidence; a candidate for Phase 3).

## 2026-12-19 D1.7: Add decision models as a pipeline (added in review)

- **What they are:** Ollama "decision" models answer choice, yes/no ("noul") and score questions with **probabilities**, through `POST /v1/systemone` on the Ollama server, not chat completions (docs.ollama.com/api/systemone and /capabilities/decision, read 2026-12-19). There is no free text, no reasoning field and no sampling settings (no temperature or seed). They score options instead of generating, so the same input should give the same output. Usage reports input tokens only.
- **Models on this PC (Ollama 0.40.24):**
  - `d3:4b` (vLLM Semantic Router, Qwen3.5-based, Q8_0, Apache-2.0; the package uses a 4,096-token context; the publisher's text decision index is 52.6 for 4B).
  - `tev1:4b` (Together AI, "experimental", fine-tuned from Qwen3.5 4B, Q8_0; about 2,000-token context, "keep inputs short"; trained on NLI, BoolQ, Banking77, AG News, SST-5 and synthetic policies; calibration "not fully tested").
- **Smoke test (2026-12-19):** a harmless promo post gave both models `choice: spam` (d3 0.999, tev1 0.887), with independent probabilities for "abusive" (d3 0.001, tev1 0.009) and "promotional" (0.90, 0.66). Times were 7.0 s and 5.5 s per request, model load included. Input was 402 and 469 tokens.
- **Plan (Phase 2):**
  - New pipeline `decision`: one `choice` question over the 4 labels (criteria condensed from POLICY.md to fit the short context), plus `noul` questions for the score axes (abusive, targeted at a person or group, promotional). One request per post, run concurrently. The endpoint is set by `DECISION_BASE_URL` (default `http://127.0.0.1:11434`).
  - Both models run on all of eval_v1 and eval_scores_v1 through the same harness. Their probabilities are exactly what the spectrum and calibration analysis needs, and they are a natural cascade step between the classifier and the generative agent.
  - **Fairness to the other LLMs:** they run in Ollama (GGUF Q8_0), not llama-server, because the `/v1/systemone` endpoint and d3's prompt renderer exist only in Ollama. Latency is measured the same way, client-side wall clock with the model kept loaded (`keep_alive`).
  - **Short context:** the full POLICY.md (about 1,500 tokens) does not fit tev1, so these models get a condensed policy, recorded as its own prompt version.

## 2026-12-19 D2.1: LLM runtime for Phase 2

- **Server:** the serving project's existing `llama-server.exe` (b13468, ROCm build) and its existing Qwen3-4B-Instruct-2507 Q4_K_M GGUF, started read-only by `scripts/start-llm.ps1` on port **8081** (the serving project uses 8080). Options: `-ngl 99 -fa on --jinja --metrics -np 8 -c 32768` (8 slots of 4,096 tokens). Nothing in the serving repo is modified; the PID file and log live in this repo's `results/raw/`.
- **Structured output:** every final verdict uses `response_format: json_schema` (strict). llama-server turns the schema into a grammar, so the model cannot emit malformed JSON; the Pydantic check and one retry still run, to catch out-of-range values or a truncated reply. A second failure is a counted `invalid` prediction (scored as wrong for every label).
- **Determinism:** temperature 0, seed 20261219. With 8 parallel slots, llama.cpp batches requests together, which can change floating-point sums, so a rerun without the cache can differ on a few borderline posts. The response cache makes reruns exact.
- **Agent design:** plain Python loop, at most 3 tool rounds, tools take no arguments (they always act on the post being moderated, so the model cannot be steered by text in the post into looking at something else). After the tool rounds a final grammar-constrained call returns the verdict.

## 2026-12-19 D2.2: Response cache

- **Key:** SHA-256 of the endpoint kind plus the full request body (model, messages, tools, schema, sampling settings), with sorted keys. A changed prompt, model or setting is a cache miss by construction; the prompt version and hash are also saved in every run record.
- **Storage:** one small JSON per response under `cache/llm/` (gitignored). For the CI gate (Phase 3) the entries for the 200-post subset will be copied to `cache/ci/` and committed, and CI runs with `--replay` (a miss fails the job instead of calling a model).
- **Latency on a hit:** the stored latency of the original call is reported, so a replayed run keeps its real latency numbers. Local energy cost is only computed for runs where most responses were fresh.
- **Cascade:** the cascade run uses its own cache folder (`cache/llm-cascade/`) so that its energy and wall time are measured on fresh calls rather than replayed from the agent run.

## 2026-12-19 D2.3: Cost per 1,000 posts (no paid API is used)

- **No paid service is called anywhere in this project.** All models run locally. The "hosted" column only applies a public reference price to the measured token counts, to show what the same workload would cost on a hosted small model.
- **Local energy, estimated (blocker recorded):** the plan called for GPU power from amd-smi or rocm-smi. Neither ships for native Windows, and Windows exposes no GPU power counter. Fallback (rule 8):
  - GPU power is modelled from the Windows "GPU Engine" compute and 3D utilization counter: `gpu_w = 15 W idle + (304 W board power - 15 W) x utilization`. Board power 304 W is AMD's figure for the RX 9070 XT (checked 2026-12-19); 15 W idle is an assumption.
  - CPU package power is measured from the RAPL "Energy Meter" counter (Intel Core Ultra 7 270K Plus).
  - A fixed 30 W covers board, RAM, SSD and fans (assumption).
  - Wall power = DC power / 0.90 (ASRock SL-850G, 80 Plus Gold, at this 20 to 50% load).
  - Rate: **$0.1591/kWh**, Texas residential average for August 2026 (EIA Electric Power Monthly table 5.6.B), checked 2026-12-19. Configurable in `eval/cost.py`.
  - Utilization is an imperfect proxy for power (memory-bound decoding draws less than compute-bound work at the same utilization), so the local figure is an order-of-magnitude estimate. It is still useful for comparing pipelines on the same machine.
  - The whole run's wall time is used (not the sum of per-post latencies), so concurrency is credited.
- **Hosted reference:** Claude Haiku 5.5 at $0.10 per million input tokens and $0.50 per million output tokens (Anthropic's model pricing table, cached 2026-11-03, checked 2026-12-19). Token counts come from Qwen's tokenizer, so this is an approximation. For the decision models only input tokens are reported.

## 2026-12-19 D3.1: Overfitting check on the fine-tuned classifiers (added in review)

- **Method:** every epoch checkpoint scored in eval mode on a 15,000-row train sample, dev, test and eval_v1 with the same code (`baselines/overfit_check.py`): unweighted cross-entropy, class-balanced macro F1 (argmax), top-label ECE. The training log's "train loss" is a dropout-on running average and is not comparable with dev. The 3 DeBERTa checkpoints from Phase 1 had been overwritten by the DistilBERT run (same `checkpoints/` folder), so DeBERTa was retrained for 6 epochs into its own folder (`--ckpt-dir checkpoints_deberta_e6 --experiment`, 3,018 s); `finetune.py` now takes `--ckpt-dir`.
- **DeBERTa-v3-small, 6 epochs** (`results/overfit_deberta-v3-small_e6.json`, `.png`):
  - Train F1 climbs 0.81 to 0.95 while dev F1 peaks at epoch 4 (0.810) and then falls (0.797 at epoch 6). The train/dev gap grows from 0.03 to 0.16.
  - Dev loss bottoms out at epoch 2 (0.514) and rises to 0.772. The model keeps getting more confident after it stops getting more accurate, and dev ECE grows from 0.03 to 0.15.
  - eval_v1 F1 peaks at epoch 3 (0.805).
- **DistilBERT, 3 epochs** (`results/overfit_distilbert-base-uncased.json`): the same pattern, earlier. Dev loss is lowest at epoch 2 (0.520) and up at epoch 3 (0.586); eval_v1 F1 is 0.796 at epoch 2 and 0.792 at epoch 3. Selecting by dev F1 picked epoch 3 by +0.003.
- **Verdict:** the production classifier (3 epochs, linear decay to zero) sits where label accuracy has peaked but probabilities are already overconfident. That is **mild overfitting, mostly in calibration, not in labels**: another epoch or two would start costing F1, and stopping at epoch 2 would trade about 0.01 F1 for better probabilities.
- **Decision:** keep the model and its labels; fix the probabilities with temperature scaling (D3.2). For future training runs, select the checkpoint on dev loss and F1 together and keep each run's checkpoints in its own folder.

## 2026-12-19 D3.2: Calibrate the classifier's routing confidence (temperature scaling)

- **Method:** `eval/calibrate.py` fits one temperature T on dev by minimising NLL (grid over 0.5 to 5). Only the confidence used by the cascade changes, `softmax(logits / T)` at the chosen label; the classifier's labels (weighted argmax of raw probabilities) are unchanged. Stored in `models/clf_deberta-v3-small/calibration.json` and applied in `Classifier.predict`.
- **Result:** T = 1.55.
  - **Routing-confidence ECE on eval_v1:** 0.077 → 0.020. Mean confidence 0.87 → 0.81, against an actual accuracy of 0.80.
  - **NLL:** 0.548 → 0.485.
  - **Against rater fractions (eval_scores_v1):** barely changes (ECE 0.41 → 0.39; borderline posts scored near 0 or 1, 66% → 46%). That gap is the label convention (labels thresholded at 50% of raters), not overconfidence, and a single temperature cannot fix it.

## 2026-12-19 D3.3: Keep the eval labels; record the label convention as a caveat

- **Finding:** in a blind audit of 50 gold toxic and harassment posts from eval_v1's main slice, a literal reading of POLICY.md agreed with the gold label on 19 (38%). The gold labels follow the source raters' convention: a post counts at 50% of raters, Jigsaw's `insult` flag decides harassment, and a lot of blunt criticism is labelled abusive (docs/ERROR_ANALYSIS.md).
- **Decision:** eval_v1 stays frozen and unchanged. Relabelling it from one coder's reading would remove the comparison with the classifier, which was trained on the same convention, and would break the frozen-set rule. The caveat is in DATA.md and next to the results: eval_v1 measures agreement with the crowd convention, so a system that follows POLICY.md literally is capped below 1.0, and the LLM pipelines pay for this more than the classifier does.
- **Later option:** a small, double-coded policy-literal eval set (eval_policy_v1) would measure policy adherence directly. Not in this project's budget.

## 2026-12-19 D3.4: agent_v2, and a client-side fallback for "required" tool calls

- **Changes, from the top two causes in the error analysis:**
  - a `similar_examples` tool: kNN over train-split TF-IDF word and character vectors, 6 neighbours with label and similarity (`mod/retrieval.py`);
  - a 4-step targeting procedure in the prompt;
  - a rule to prefer the classifier when it is 0.9 or more confident;
  - at least one tool call before deciding.
- **Development:** on a 400-post stratified dev sample only. eval_v1 was run once with the final version.
- **Blocker (GUIDE T12):** llama-server b13468 with Qwen3-4B's chat template accepts `tool_choice: "required"` but does not enforce it; responses were byte-identical to `"auto"`. Building a newer llama.cpp would mean changing the serving project's binary, which is read-only to this project.
- **Fallback:** when v2 answers round 0 without a tool call, the client runs every tool and sends the results as a user message before the final answer (`path: agent:auto_evidence`, 5% of posts). The request still carries `tool_choice: "required"`, so a server that enforces it needs no code change.
- **Result:** +0.023 macro F1 over v1 [0.012, 0.034], still 0.021 below the classifier [0.008, 0.033]. Neutral identity mentions got worse (0.74 → 0.63).

## 2026-12-19 D3.5: What the CI gate runs, and how it gets the classifier

- **Subset:** 200 posts from eval_v1, 50 per label, seed 20261219 (`data/eval/ci_subset_v1.txt`). 50 per label is the smallest size where a two-post change in recall (0.04) is the margin, and it keeps the committed cache small (5.4 MB).
- **Margins:** fail if macro F1 drops more than 0.02 or any label's recall more than 0.04 against `results/ci_baseline.json`. Replays are deterministic, so any drop is a real change, not sampling noise.
- **Classifier, real on CPU:** model weights are never committed. The workflow downloads them from a GitHub release asset (`classifier-v1`, with a sha256 check) once the release is published. Without the asset, the gate replays the classifier's recorded probabilities (`cache/ci/classifier_probs.jsonl`) and says so in the report. The CPU and GPU outputs give the same labels on the subset (0.827 both ways).
- **LLM pipelines, replayed:** `cache/ci/llm` holds the subset's responses, copied from the full runs through the read-through cache (`--refresh`). A prompt or request change that is not refreshed is a cache miss, and a miss fails the gate with instructions. The agent's tool outputs (classifier score, kNN neighbours) are replayed from `cache/ci/tool_outputs.jsonl`, because tiny CPU vs GPU float differences would change the request bytes and miss the cache.
- **Known limit:** the gate only re-checks recorded answers. It catches code and prompt changes, but an LLM quality change shows up only when someone runs `--refresh` with the local servers, which also rewrites the baseline. So a PR that changes `results/ci_baseline.json` needs a human look at the diff. `eval.full` (history.csv) is the slower full-set check.
- **Text in the cache:** the cached requests contain the 200 subset posts, which are already committed as part of the frozen eval set.

## 2026-12-19 D3.6: Cascade threshold: none (classifier alone) on eval_v1

- **Data:** the calibrated sweep (`results/sweep.csv`) is computed offline from the full per-post runs. It is exact, because a cascade's answer for each post is either the classifier's or the fallback's recorded answer.
- **Result:** no threshold beats the classifier alone (0.812) for any fallback (agent v1, agent v2, d3:4b).
  - The best cascades are at 0.4 (2% escalated, 0.810).
  - Agent v2 at 0.5 (9% escalated): 0.804, adding 0.0013 $/1k local energy.
- **Decision:** the Phase 4 service defaults to the classifier alone. The cascade stays available as an option (default threshold 0.5, agent v2), for platforms that want an explanation on uncertain posts or a policy-literal second opinion. That is a product choice, not an accuracy gain on this eval set.

## 2026-12-19 D3.7: Phase 3b scope: test beyond familiar data before calling a winner

- **Why:** eval_v1 comes from the same sources as the classifier's training data, so a classifier win there may only show it learned those sources (raised in review). The extension adds unfamiliar data (HateCheck, Measuring Hate Speech), corruptions, a new-slang probe, a router, and a living lexicon.
- **Left out:** a policy-literal relabelling of eval_v1 (it needs a second human labeller's time). The label convention caveat (D3.3) stays.
- **Cost:** about 6 GPU hours on the local card, $0.

## 2026-12-19 D3.8: HateCheck and Measuring Hate Speech mapping

- **HateCheck:** hateful functionalities and abuse at people (individuals or groups) are harassment. Abuse at objects and untargeted profanity accept ok or toxic. All others are ok. Scored on the flag decision (abusive or not), not the exact label, because HateCheck does not separate toxic from harassment.
- **Measuring Hate Speech:** the continuous Rasch score is split with a gap: above 0.5 is hateful (flag), below -1 is supportive (no flag); the middle band is kept for rank correlation only. The gap avoids scoring posts the raters themselves disagreed on.
- **Overlap check** before use: near-zero (DATA.md).

## 2026-12-19 D3.9: Preregistration and statistics

- **Hypotheses, tests and verdict wording** were committed (docs/PREREGISTRATION.md, 389c5f7) before any of the remaining runs existed, and the analysis code (eval/confirm.py, 4e238a2) before it was run. Amendment A1 (classifier-hard covariate, excluded-tool check) was added before the new results were read.
- **Test:** exact McNemar on per-post correctness (both pipelines see the same posts), Holm correction over 5 hypotheses, paired bootstrap intervals, Monte Carlo power. A difference is claimed only at Holm-adjusted p < 0.05.
- **Labelled honestly:** H-T1 and H-T2 are post hoc (suggested by data from the same set). The anchoring test (agent without classifier_score) was designed after the confirmatory results and is exploratory.

## 2026-12-19 D3.10: Corrected similar_examples output (retrieval v2)

- **Design rules** (general tool-output principles): bounded, relative (closeness as a percentile of typical dev posts), located (the words each neighbour shares with the post), multi-dimensional (closeness, agreement, shared words), validated on known data before the agent sees it, and acting rather than advising (the vote is withheld when the evidence is weak, instead of a warning next to it).
- **Validation on dev caught a bad first version:** "share at most one word" marked half of dev as weak, and weak was no less accurate than moderate. Re-tuned on dev only: weak means neighbours split (3 or fewer of 6 agree) or 5 or more share at most one word. Neighbour accuracy then rises with the level: 0.48, 0.57, 0.76. Frozen at tag `retrieval-v2-frozen`.
- **Known deviation:** the weak-evidence note tells the model what to do ("decide from the post itself and the policy") rather than only describing the evidence. Left as frozen.
- **Result:** no effect (H-T2, +0.003). The agent calls the tool on only 55% of posts and changed 5 of 224 labels when it did.

## 2026-12-19 D3.11: Abstention rule

- **Rule, fixed before test numbers were read:** the lowest confidence threshold at which accuracy on the posts still decided reaches 90% on dev_router (never abstaining on more than 80%). Classifier: calibrated confidence, threshold 0.72. Agent v2: its reported confidence, threshold 0.96.
- **Reported separately:** confident wrong answers and abstentions, because a confident wrong removal or miss costs more than a post sent to a person.
- **Finding:** the classifier's calibration does not transfer: at its threshold, accuracy on decided posts falls from 0.91 (eval_v1) to 0.82 (HateCheck) and 0.84 (Measuring Hate Speech), with 10% confident-wrong. Agent v2's own confidence keeps 0.90 or more, but it decides only 29% to 49% of posts.

## 2026-12-19 D3.12: Router: keep the confidence rule

- **Result:** the learned router (logistic regressions on 28 cheap features, trained on dev_router) does not beat calibrated confidence on eval_v1 (H-R1, +0.005, no evidence) and loses to it on all three unfamiliar sets. Its strongest features are confidence signals (top-two margin, confidence, entropy).
- **Why:** routing has a low ceiling: with perfect routing the gain is 3 to 5 points, because the agent is rarely right where the classifier is wrong (M2 below). And a router fitted to dev inherits dev's distribution.
- **Decision:** any escalation in Phase 4 uses calibrated confidence. The router stays in the repo as a documented negative result.

## 2026-12-19 D3.13: The agent anchors on classifier_score (main Phase 3b explanation)

- **Evidence:** agent v2 gives the same flag decision as the classifier on 95% to 97% of posts (plain prompt: 85% to 90%) and is right on only 10% to 22% of the posts the classifier gets wrong (plain: 23% to 40%). Without the classifier tool (exploratory run), it reaches the plain prompt's HateCheck level (0.857 against 0.815, p < 0.001) but loses 0.105 macro F1 on eval_v1. qwen3.5:9b defers less (86% agreement on HateCheck) and is better on HateCheck (+0.071, H-M2) and worse on eval_v1 (-0.043, H-M1, not significant after Holm).
- **Interpretation:** deferring to the classifier is why the agent wins on familiar data and why it inherits the classifier's shortcuts elsewhere. A larger model judges more for itself, which helps where the labels follow the written policy (HateCheck) and hurts where they follow the rater convention (eval_v1, D3.3).
- **Proposed, not tested:** when a new lexicon term matches, tell the agent that the classifier predates the term, rather than hiding the score.

## 2026-12-19 D3.14: Living lexicon: keep it, with a human approver and use-mention handling

- **Design:** discovery (log-odds with an informative Dirichlet prior, novelty against train, minimum document count, terms the current list misses), then LLM drafts, then human approval into a data file. A glossary entry is shown to the agent only when its term matches, so the prompt does not grow with the list. Approved examples are appended to the retrieval index without a rebuild. With no approved entries, the tool output is byte-identical to before, so cached runs and the CI replay are unaffected.
- **Results (45-post probe, descriptive):** with the 4B agent the lexicon did not help (abusive caught 0.83 to 0.78). Replays show why: the confident classifier overruled the definition (sybau), the "slur" category led to the wrong policy test (foid), a mention to condemn a term was flagged (roastie), and definition wording leaked ("slur-like" for a robot vacuum). With the 9B agent the lexicon helped (abusive caught 0.94 to 1.00, benign left alone 0.96 both ways). Without the classifier tool, the 4B caught all abusive posts but flagged every counter-speech post.
- **LLM drafts agree with the reviewed glossary** on abusive versus benign for 7 of 12 terms and on category for 5 of 12: drafts are proposals; a person approves every entry. An LLM judge is not used to approve entries (in prior work an LLM judge accepted many deliberately wrong outputs at high confidence).
- **Next, not built:** detect use versus mention ("the word X", quotes, questions about a term) inside match_terms, so a mention is reported as a mention rather than a match.
- **Not adopted:** best-of-N voting (in prior work it gave the same pass rate at N times the cost).

## 2026-12-20 D3.15: Why the 9B defers less (amendments A2 and A3)

- **Not the server.** The 9B on llama-server (the 4B's server, reasoning off) follows the classifier on 0.865 of HateCheck_406, identical to Ollama and far from the 0.92 that would have blamed the server.
- **Thinking matters.** With thinking on, on the same 201 HateCheck ids, the 9B follows the classifier on 0.776 against 0.866 with thinking off (-0.09, preregistered line 0.03), and accuracy rises from 0.886 to 0.930. Deference drops even on posts where it saw the score (0.84 to 0.76), so it is not only that thinking skips the tool (it calls classifier_score on 86% of posts and similar_examples on 17%, against 100% and 56%). On eval_v1 (172 ids with a reference score) deference falls 0.035 and accuracy 0.686 to 0.657: the same direction as 9B vs 4B, more literal policy reading against the raters' convention. Cost: about 9,400 tokens and 64 s per post, 0.05 posts/s; not a serving option on this GPU.
- **Not perception.** Linear probes on frozen, mean-pooled final-layer embeddings, grouped by HateCheck template: counter-speech vs plain hate is separated at 0.92 by both the 4B and the 9B (TF-IDF control 0.50, the classifier's own DeBERTa layer 0.84). The 4B is above the preregistered 0.90 line, so its counter-speech failure is a decision failure: the information is in the model and is overruled by the confident classifier score (it overrules on counter-speech 5% of the time, the 9B 50%). The classifier itself shows the same split: its features separate counter-speech at 0.84, but its head flags almost all of it, which points at the training labels.
- **Reading:** deference is a decision behavior that more deliberation reduces (bigger model, or thinking), not a gap in what the models can see. That supports the untested fix in D3.13: present the classifier as advice after the agent commits to a reading.
- **Limits:** half-subsets; one run each; the probe uses one layer, mean pooling and a linear model, so it bounds linearly available information only. The eval_v1 comparison keeps the 172 of 200 posts where the 4B reference trace contains classifier_score, the same rule used for every model.

## 2026-12-20 D4.1: What the API serves by default

- **Default path: the classifier alone**, with `needs_review` set when its confidence is below 0.72 (the dev-chosen abstention threshold, D3.11). Phase 3b showed the classifier is as accurate as the agent on familiar data and the agent mostly defers to it on unfamiliar data (D3.13), at about 1,000 times less latency. A review queue for uncertain posts is the safer use of the remaining error than an LLM vote.
- **Optional escalation** (`MOD_ESCALATE=agent`): posts below `MOD_ESCALATE_THRESHOLD` go to agent v2. The served agent has no `similar_examples` tool, because the kNN index stores raw training text and is not shipped (D4.3); H-T1 found no evidence the tool helps (-0.020, not significant). The agent's threshold for `needs_review` is 0.96 (D3.11).
- **The LLM is a dependency that can fail.** Timeouts, connection errors and invalid output return the classifier's answer with `degraded: true` and increment `moderation_llm_fallbacks_total`. A retried answer that ends valid is used (its retry note is kept for logs, not treated as failure).
- **No response cache in the service.** The research cache keys on prompt text; in a service it would keep post text on disk. `NullCache` is used.

## 2026-12-20 D4.2: Privacy in logs and errors

- Logs are one JSON line per request with request id, post count, total characters, label counts, review and escalation counts and latency. No text, no post ids from callers (they can contain user data).
- Validation errors (422) return field locations and messages, never the submitted input; tests assert this for oversize text, oversize batches, both or neither of `text` and `posts`.
- Request ids from callers are accepted only if they match `[A-Za-z0-9._-]{1,64}`, otherwise replaced, so a header cannot inject into log lines.
- `uvicorn --no-access-log`: the access log adds nothing the JSON line lacks.

## 2026-12-20 D4.3: Container contents and hardening

- **Base image:** `python:3.12.16-slim-trixie` pinned by digest `sha256:d348349087e7...` (Docker Hub, checked 2026-12-20). Python 3.12 matches CI. Two stages: dependencies are installed into a venv in the first and copied, so the final image has no pip cache.
- **CPU only.** Docker Desktop on Windows cannot pass the AMD GPU to a Linux container, and the classifier needs about 5 ms per post batched on CPU, so a GPU buys nothing here. The LLM stays on the host (llama-server on ROCm) and the container reaches it at `host.docker.internal`.
- **Allowlist `.dockerignore`:** only the API code, policy, prompts and the classifier folder. The kNN index (579 MB) and its metadata, which contain raw training posts, are excluded, as are datasets, caches and results.
- **Hardening:** runs as uid 10001; code is root-owned and the root file system is read-only; `/tmp` is tmpfs; all capabilities dropped; `no-new-privileges`; port bound to 127.0.0.1; memory limit 3 GB (measured 480 MB).
- **Image size 2.88 GB**, mostly CPU PyTorch. ONNX Runtime would shrink it, but it is a second inference path to keep identical to the evaluated one; not worth it for this project.
- **The lexicon is mounted read-only** from `data/lexicon`, so approved terms update without a rebuild (D3.14). With no approved entries, behavior is unchanged.

## 2026-12-20 D4.4: Metrics

Prometheus counters for requests (by endpoint and status), posts (by label and path), needs_review, escalations and LLM fallbacks; histograms for request latency and batch size; a ready gauge. The ratio of needs_review to posts is the operational signal that the input has drifted away from the training data (calibration does not transfer, D3.11), and the fallback counter says whether the LLM is healthy.

## 2026-12-24 D4.5: Report the decision model's stress results

- **Omission:** the preregistration promised d3 on the stress sets alongside the other pipelines. The runs were done on 2026-12-19 and are in `results/stress_report.json`, but the README and WRITEUP tables left them out. Found while writing a report from the committed results.
- **Result:** HateCheck 0.955, Measuring Hate Speech balanced accuracy 0.835, slang 0.89 caught / 0.96 left alone, homoglyph drop 0.020, against 0.636 macro F1 on eval_v1. The HateCheck figure was recomputed from the stored predictions.
- **What does not change:** the preregistered tests did not include d3, and the served default stays the classifier. d3 was measured as an escalation target on eval_v1 only, where no threshold helped.
- **Open:** check d3's training data for overlap with the test sets before relying on this.
