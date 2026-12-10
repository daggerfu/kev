# Kev — small Jev-style decision models

A causal LM + LoRA run prefill-only with a block-causal mask (shared state prefix, isolated question branches) and a
pointer readout over option boundary tokens. No text generation. The released family is Qwen3.5 (0.8B / 4B / 9B) plus
Kev-27B on the post-trained Qwen3.8-27B; `kev-0.5b` and the Qwen3 generation are superseded but still published.

This file is the operating manual (commands, layout, rules that are easy to break). README.md is the user-facing deep dive,
PLAN.md is the research status board (current rounds, findings, what is next), docs/autoresearch.md is the program for an
unattended research session, docs/model-cards/ has one card per checkpoint, and docs/claims.json ties published numbers to
committed reports.

## Commands

### Environment
- `uv sync` (add `--extra serve` for FastAPI + the TypeSafe SDK; on Apple Silicon it also installs `mlx-lm`, `--extra mlx`
  alone for library use). `kev` is an installed package. Python 3.12 or 3.13; `.python-version` pins 3.13 and torch has no
  3.14 wheels. `transformers>=5.17,<6`, `peft>=0.21`, `torch>=2.6,<2.9`; the dev group has pytest, matplotlib, `modal==1.5.5`.
- Only one training process at a time: two on MPS slow each other ~10x.

### Train
```bash
# the released 4B/9B recipe (0.8B: --lr 1e-4 --batch 8)
uv run python -m kev.train --suite evals/v7/decision-v7 --base Qwen/Qwen3.5-4B-Base --base_revision <sha> \
  --epochs 2 --lr 5e-5 --batch 4 --accum 2 --dtype bf16 --checkpointing 1 --p_none_pair 0.25 --device cuda --out runs/kev-4b

# sanity run, ~1 minute
uv run python -m kev.train --n_per_source 40 --accum 4 --out runs/smoke
```
- Records come from `--suite` (its training partition), `--data your.jsonl` (optionally `+ --suite --replay N`), or the
  public sources built on the fly (`--n_per_source`). `--help` lists every flag.
- Losses: `--perm_kl/--perm_frac` (permutation KL), `--ord_w` (RPS for Score), `--anchor/--anchor_w` (KL toward the frozen
  base's answers, `kev.anchors`), `--label_smoothing/--brier_w/--focal_gamma` (round-3 screen; all default 0 and none ships).
- Mix/augmentation: `--p_none`, `--p_none_distract`, `--p_distract`, `--p_none_pair`, `--synthetic_repeat`, `--public_frac`,
  `--train_sources`, `--holdout`. Architecture: `--lora`, `--lora_targets all|dense|attn|qv` (`dense` freezes DeltaNet
  projections), `--head_dim`, `--option_isolation`, `--special_embeddings`, `--dtype` (autocast) vs `--weights_dtype`.
- Full-weight SFT: `--full_ft 1 --weights_dtype bf16` trains the whole text backbone (vision tower, LM head, MTP never
  loaded) plus the head, with `kev.full_ft.MasterAdamW` (fp32 masters + moments: host memory on one GPU, FSDP2 shards under
  `torchrun`, head replicated). `--shared_prefix` (default on with full-weight, hybrid bases) runs each record's state once
  and branches its questions from it (`kev.shared_prefix`; exact to the row form). `--length_sort 1` deals each step into
  length-balanced micro-batches (`--batch` becomes the average). `--row_budget N` caps padded tokens per pass and splits a
  record by question (27B on one H200 needs 8192; not with `--perm_kl`/`--anchor_w`). Needs torch >= 2.8. `--max_steps N`.
- Resume: `--save_every_minutes` / `--save_every_steps` write `<out>/resume`; `--resume 1` continues bit for bit (same
  arguments and world size); `--stop_after N` exits after a step. `training_metrics.json` records per-epoch gradient norms
  before clipping. Measured 27B on 8 H200: 7.6 records/s, ~7.1 h / $293 per epoch of the 192k SFT corpus.
- Delta fine-tuning: `--init_from <run dir | Hub id[@rev]>` warm-starts LoRA + head (compatibility checked; use lr <= 2e-5).
  A full-weight checkpoint warm-starts a `--full_ft 1` run; LoRA and full do not mix.

### Evaluate
- `uv run python -m kev.benchmark --run <run dir | Hub id[@rev]> --suite evals/v4/transfer-v4 --out runs/<name>` writes
  `rows.json` (per question, with logits) and `report.json` (accuracy, ECE/Brier/NLL, selective coverage/AURC, permutation,
  isolation). `--allow-test` is the only way to read a locked test partition. `--remote <url>` scores any System One
  endpoint (`--remote-concurrency N` keeps N in flight; rows identical); `--data` scores your own labelled JSONL;
  `--date_facts` applies the opt-in preprocessing; `--rotations N` averages cyclic option orders.
- `kev.calibrate --rows rows.json` reports what one temperature fitted on those rows would do (raw / shipped / workload
  in-sample / workload group-disjoint OOF; paired bootstrap vs shipped). Report only.
- `kev.compare --candidate <dir> --reference <dir>` pairs two result dirs (record-clustered bootstrap). `kev.jev` scores Jev
  through Vercel AI Gateway (node worker in `playground/scripts/jev-evaluate.mjs`; needs `AI_GATEWAY_API_KEY` or
  `--provision-scope`; budget-capped). `kev.evaluate` is the legacy prototype eval; do not use it for releases.

### Studies, rounds, autoresearch
- `uv run python -m kev.experiment --plan experiments/*.json --suite <suite> --out runs/<study>` runs config-only trials
  (allowlist/ranges in `kev/experiment.py: DEFAULTS/CHOICES/validated_trial`; provenance, coverage/isolation gates,
  `results.jsonl`). `--transfer <suite>` adds an OOD read, `--aggregate` ranks an existing dir, `--resume` finishes
  interrupted trials (full-weight trials continue from their resume point), `--wait-pid` queues behind a job.
- A full-weight trial runs under torchrun on every GPU in its container, writes a resume point every
  `kev.experiment.RESUME_MINUTES` (60), and Modal retries after a timeout (`kev.budget`: `FULL_FT_RETRIES` 2, up to 24 h per
  attempt, $1,000 per full-weight study / $250 otherwise). The volume is committed after each resume point; a failed attempt
  writes `failed.json` and is **not** retried (`kev.rounds.poll_modal` reports it).
- Rounds: one registered spec per experiment, `experiments/rounds/r<N>.json`, committed **before any training or read**.
  It names studies (plan, GPU, timeout, budget), arms (trial + parent), parents (trial + where each read lives), read
  tags -> suites, the selection rule and confirmation stages. Engine: `uv run python -m kev.rounds
  {validate,launch,watch,launch-reads,readout,confirm} <spec>`. `watch` polls spawned trials (state in
  `runs/<study>.watch.json`), pulls finished studies, and launches each arm's reads once (launch intent written first;
  per-arm lock), 60 s apart; then writes `runs/r<N>-readout/round<N>.json`. `confirm --stage <s>` writes
  `runs/r<N>-verdict/<size>-<s>.json`.
- Rounds 5-18 carry `"archive": "research-archive-2026-09-24"`: their plans, reads and per-round scripts live on that tag,
  not main. `validate` names what this checkout lacks instead of failing; `launch`/`watch`/`launch-reads` refuse an archived
  round. Round 19 (`experiments/rounds/r19.json`, plans in `experiments/round19/`) is the live registered round on main. A
  new round is a new spec without `archive` and must have its plans and parents' reads present.
- `uv run python -m kev.autoresearch session <specs> --spend-start X --spend-cap Y` runs registered rounds to their
  read-outs under a spend cap and never confirms; it also has `leaderboard`, `release-check`, `compare`. Follow
  `docs/autoresearch.md` for an unattended session.

### Modal
- `uv run modal run modal_app.py::{smoke,study,pull,resume,locked_test,evaluate,base_probe,benchmarks,smoke_base,anchors,sft_probe,serving,gpu_tests}`;
  `uv run modal deploy modal_app.py` once so studies survive a disconnect. `KEV_GPU` picks the type (H100 default, T4 free
  tier); `KEV_APP_NAME` isolates a research deployment; `uv run modal billing summary --json` checks live spend.
- The image is `uv_sync` of pyproject/uv.lock + fla, triton>=3.7.1 and the causal-conv1d wheel (`--no-deps`) + `kev/`,
  `evals/`, `tests/`. Volumes: `kev-hf-cache` (HF_HOME) and `kev-runs` (trial outputs; `pull` copies to `runs/<study>`).
- Gotcha: `worker_environment` must be the only place that sets app/GPU/secret settings. A dependency list that differs
  inside the container fails with "Function has N dependencies but container got M" (secret values stay in Modal Secrets).
- Legacy checkpoints: pass a Hub id, or `modal volume put kev-runs runs/<run> /legacy/<run>` and `--existing /runs/legacy/<run>`.
- Eval on CUDA is fp32-exact (TF32 + fused SDPA off in `LocalPredictor`); training keeps TF32 and may use `--dtype bf16`.

### Serve, publish, demos
- `uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8009` (`--run` defaults to `runs/kev`, falls
  back to `runs/smoke`; `--port` defaults to 8008 but the playground `KEV_API` and README assume 8009, so pass it). Routes:
  `POST /v1/systemone`, `/v1/systemone/permute`, `/v1/systemone/separate`, `GET /v1/models`; `x-typesafe-request-id` on
  every response; bearer auth when `KEV_API_KEY` is set (unset = open). SDK: `TypeSafeClient(api_key="local",
  base_url="http://127.0.0.1:8009", model="kev-latest")`.
- CUDA defaults: bf16, fused Qwen3.5 kernels (`KEV_FUSED=0`), CUDA graphs (`KEV_CUDA_GRAPHS=0`). `kev/fused_qwen35.py`
  requires fla 0.5.2 exactly and refuses others. `kev/cuda_graphs.py` owns admission, bucketed replay, capture policy and
  `stats()`; `kev.serve.Server` batches queued passes on one model thread; a failed capture leaves that bucket eager.
- `uv run python -m kev.publish --run runs/<run> --repo jaredpalmer/kev-<size> --card docs/model-cards/<name>.md` (needs
  `hf auth login`; `--private`, `--tag`, `--revision`). Versions within a size are Hub tags. `--run` in serve/benchmark also
  accepts a Hub id.
- HF Space (public demo, ZeroGPU): source in `space/`; publish with `scripts/publish_space.sh [repo] [msg]`, which stages
  `space/` + `kev/{__init__,model,api,checkpoint}.py` into one `hf upload --type space` commit. Republish after any serving
  change to those modules. ZeroGPU: `import spaces` first, load on CPU in fp32, then `.to("cuda")` once; check with
  `hf spaces logs jaredpalmer/kev` and the gradio_client `/decide` endpoint.
- Playground: `cd playground && npm run dev -- -p 3001` (:3000 is another project). Next 16 app router; `/kev/*` rewrites to
  the FastAPI server (`KEV_API`, default :8009). `/chess` maps legal moves to options and uses Score. `playground/AGENTS.md`
  is regenerated by `next dev`; read `node_modules/next/dist/docs/` before app code. React Compiler lint forbids sync
  setState in effects. Next 16 dev trusts only `localhost`; other hostnames need `allowedDevOrigins` or the page never
  hydrates. Verify hydration with `agent-browser` (CDP), not curl.
- Figures: `uv run python scripts/plot_family.py` and `plot_tweet.py` regenerate `docs/kev-family.png` and
  `docs/kev-benchmark{,-dark}.png`. Import `scripts/chartstyle.py` for new figures. `kev.plot` is a debugging aid only.

### Tests and CI
```bash
# what CI runs: no weights, no server (the tokenizer is downloaded)
uv run --extra serve python -m pytest tests/test_unit.py tests/test_research.py tests/test_generators.py \
  tests/test_conventions.py tests/test_documents_tools.py tests/test_hard_v1.py tests/test_devtools_v1.py \
  tests/test_breadth_v1.py tests/test_rounds.py -q

# server must be running
KEV_BASE_URL=http://127.0.0.1:8009 uv run --extra serve python -m pytest tests/test_api.py -q

# playground job
cd playground && npm ci && npm run lint && npx next typegen && npx tsc --noEmit -p .
```
- Not in CI but offline: `tests/test_skill_scripts.py` (the kev-finetune stdlib scripts; `uv run python -m pytest
  tests/test_skill_scripts.py -q`). Every test module's docstring names its prerequisites and run command; for one test,
  `uv run --extra serve python -m pytest tests/test_unit.py::<name> -q`.
- `tests/test_model.py` is weight-backed (needs `runs/smoke-hl/00-trial-0/checkpoint` + a small base download, ~2.5 min,
  local only; skips without the checkpoint). `tests/test_mlx.py` is Apple Silicon only (~2 min).
  `test_cuda_graphs_match_eager` needs CUDA: run `uv run modal run modal_app.py::gpu_tests`.
- `tests/test_conventions.py` is a table of "one canonical home" rules: `head.pt` via `kev.checkpoint`, `KEV_*` via
  `LoadOptions.from_env`, option keys via `api.question_keys`, context via `model.fits`/`MAX_PACKED`, device via
  `kev.device`, UTF-8 via `kev.suite.*`, suite manifests via `read_manifest`, `text_sha256` via `suite.text_digest`. Add a
  row when a new helper becomes canonical; do not re-derive these. It also checks private mirrors track no partitions and
  that every number in `docs/claims.json` traces to a committed report (`scripts/verify_claims.py`).
- `tests/test_rounds.py` reproduces rounds 5-18 read-outs and verdicts. Offline it runs round 5's read-out and round 15's
  locked verdict; other cases skip unless `KEV_ROUNDS_ROOT` points at a checkout with the archived rows (e.g. a worktree of
  the tag).

## Layout
- `kev/data.py` — dataset -> typed records (`Source`, `build`, `materialize`, `load_records`), trainable/eval-only policy,
  permutation / none-of-the-above / distractor augmentation.
- `kev/composition.py` — generated rule structures behind compositional records. `kev/contrastive.py` — contrastive pairs.
- `kev/suite.py` — frozen suites: manifest/digest/`load_split` (Hub mirrors), `CONTEXT` + admission, `validate_training`,
  `semantic_hash`/`text_digest`, UTF-8 JSON helpers, freeze CLI, `SUITES_REVISION`.
- `kev/study_v3.py`, `kev/transfer_v9.py` — builders for the v3+ decision/transfer and transfer-v9 suites.
- `kev/model.py` — `encode`, `branch_mask`, `fits`/`MAX_STATE`/`MAX_BRANCH`/`MAX_PACKED`, `SERVE_MAX_*`, `PointerHead`
  (carries the temperature), `DecisionModel` (packed mask, or `hybrid` row batches), `rows_form`.
- `kev/train.py` — LoRA/full-weight fine-tune: `training_requests`, `encode_batch` + `batch_loss` (CE, anchor KL,
  permutation KL, RPS, smoothing/Brier/focal), `main`.
- `kev/full_ft.py` — `MasterAdamW`, FSDP2 `shard`, `rank_share`, `save_backbone`, `init_distributed`.
  `kev/shared_prefix.py` — state-once/question-branches-from-it training step.
- `kev/checkpoint.py` — `Checkpoint` (run dir or Hub id), `head.pt` schema (`Meta`, `read_meta`), the LoRA-vs-full loader
  rule (`full`/`shards`/`weights_sha256`), `LoadOptions` -> torch `DecisionModel` or `MLXDecisionModel`; `warm_start`.
- `kev/mlx_model.py` — Apple Silicon backend: mlx-lm Qwen3.5 backbone, LoRA merged in fp32 on the CPU stream, Kev's
  encoder/rows and the torch `PointerHead` unchanged.
- `kev/fused_qwen35.py` — fla Triton rewrite of merged Qwen3.5 layers. `kev/cuda_graphs.py` — bucketed CUDA-graph replay,
  admission, capture policy. `kev/serve.py` — FastAPI + the batching `Server` and prefix cache.
- `kev/api.py` — TypeSafe request/response models; Noul/Choice/Score -> pointer options; `question_keys`; confidence
  formulas; `with_date_facts`. `kev/predictors.py` — LocalPredictor, RemotePredictor, JevPredictor.
- `kev/benchmark.py` — rows + `summarize`/`evaluate_records` + CLI. `kev/metrics.py` — pure-numpy ECE/Brier/NLL, selective
  prediction (tie-aware coverage@error, AURC), temperature fit, OOF CV report, paired bootstrap. `kev/calibrate.py` — the
  workload recalibration report. `kev/compare.py` — paired comparison of two result dirs. `kev/jev.py` — Jev reference.
- `kev/experiment.py` — config-only study runner (allowlist, gates, temperature fit, ledger, aggregate/resume).
  `kev/budget.py` — GPU rates, resources, admission bounds, retry caps. `kev/rounds.py` — registered rounds engine.
  `kev/autoresearch.py` — spend-capped sessions + study leaderboard.
- `kev/anchors.py` — frozen-base zero-shot distributions for `--anchor_w`. `kev/device.py` — cuda/mps/cpu helpers.
  `kev/publish.py` — run -> Hub repo. `kev/plot.py` — training-loss debug plots. `kev/evaluate.py` — legacy eval.
- `modal_app.py` — every GPU entrypoint. `scripts/` — builders and read-outs (`calibrate_checkpoint.py`, `sft_probe.py`,
  `build_{night2_data,documents_v1,documents_v2,hard_v1,devtools_v1,breadth_v1,long_states}.py`,
  `label_documents_v1.py`, `freeze_*.py`, `review_calibration_screen.py`, `compare_*.py`, `verify_claims.py`, `plot_*.py`).
- `space/` — Gradio demo. `playground/` — Next 16 demo. `skills/` — published skills. `experiments/rounds/` — round specs;
  `experiments/releases/` — model-card evidence. `tests/` — see above. `tools/review/` — PR review web app.
  `book/` — Russian textbook (`PLAN.md` outline, `book.yaml`, `src/`, `code/`); prose is Russian, code/commands/API names
  English. Build the PDF with `uv run --no-project --with weasyprint --with markdown-it-py --with pygments --with pyyaml
  python book/build.py` (`--no-project` avoids a ~50 min torch resolve); `book/out/` is gitignored.

## Data and suites
- `evals/<version>/<suite>/{manifest.json, *.jsonl}` with `train/calibration/development/test`. Manifests pin dataset/base
  revisions and the sha256 of every file. **Frozen files never change; new data is a new version.**
- Current: `evals/v7/decision-v7` (release recipe), `v8/decision-v8`, `v4/transfer-v4` and `v9/transfer-v9` (OOD: MMLU-Pro,
  buried states, unknowable), `round3/{decision-r3,transfer-r3}` (calibration audit + short-state guard), `smoke-v1`,
  `hard-v1`, `devtools-v1`, `documents-v1`, `documents-v2` (private test-only), `breadth-v1` (eval-only, private mirror),
  `sft-v1` (private training corpus), `night2/`, `diagnostics/`, `external/` (semif, scienthoon, ekzhang-mmlupro,
  wanli-v1, wanli-v2, typesafe).
- Partitions over ~10 MB are **not in git**. Public ones are mirrored at the Hub dataset `jaredpalmer/kev-suites` (revision
  in `kev/suite.py: SUITES_REVISION`); `load_split` fetches and hash-checks them. After freezing a suite:
  `hf upload jaredpalmer/kev-suites evals . --type dataset --include "*.jsonl" --include "*.json"`, bump
  `SUITES_REVISION`, gitignore the large partitions.
- Held-out suites keep only `manifest.json` and name a `"mirror"` (private dataset) in it. `load_split` fetches and checks
  them for accounts with access (`hf auth login`/`HF_TOKEN`); others get a `PermissionError`. `test_conventions.py` fails if
  such a suite tracks a partition.
- **Eval-only datasets must never enter a training corpus**: `breadth-v1`, `transfer-*`, `documents-v2`, the `external/`
  suites, JevBench. `hard-v1` and `documents-v1` are training data but their train partitions are not in git (hard-v1
  regenerates byte for byte; documents-v1 is public CFPB text, not yet mirrored).
- `sft-v1` (Round 19, Kev-27B full-weight SFT) is a private corpus: only the manifest is public, partitions live in
  `jaredpalmer/kev-private-train`; its builders/prompts are in a private companion repo. Data policy is in PLAN.md.

## Serving and checkpoint invariants
- `head.pt["temperature"]` is applied by `PointerHead` in eval mode; `KEV_TEMPERATURE=1.0` gives raw logits. Re-run
  `scripts/calibrate_checkpoint.py` after any new checkpoint before publishing (it stores the OOF CV report under
  `head.pt["temperature_fit"]["cross_validation"]`). Benchmark columns are development/test; test is read once.
- Backend `auto` selects MLX for hybrid checkpoints on MPS when mlx-lm is installed and fp32 was not asked for;
  `KEV_BACKEND=torch|mlx` forces it. Library callers get torch unless they ask. `SCORING_INTERFACE` in `kev/model.py`
  names what both implementations expose.
- LoRA is merged in fp32 then cast to bf16 (`KEV_MERGE=0` keeps it unmerged, torch only); bf16 is the default on CUDA/MPS
  (`KEV_DTYPE=fp32` for the exact path). Checkpoints trained with `--weights_dtype bf16` always load bf16, unmerged.
- Serving context: up to 8,192 state tokens, and a row (state + one question branch) up to 8,192; `SERVE_MAX_PACKED`
  (16,384) bounds a packed pass. No limit on questions per request: the row form runs `rows_per_pass` rows per pass;
  attention-only models switch from the packed mask to rows above `SERVE_MAX_PACKED`. `n_perm` on `/permute` is 1..64.
- Prefix cache: `KEV_PREFIX_CACHE=4`; `KEV_PREFIX_MIN_TOKENS` defaults to the model's `prefix_min_tokens` (384 for
  attention-only torch, 0 for hybrid/MLX because a miss would recompute the state per question).
- Any serving change must keep `tests/test_model.py` (merged vs unmerged, prefix vs full pass, bucket padding) and
  `tests/test_mlx.py` (MLX vs fp32 torch, prefix vs row form, isolation) passing. Report performance numbers on the fp32
  unmerged path; `scripts/serving_bench.py --run <ckpt>` measures CUDA serving parity/latency (the tool behind the model
  cards), and `scripts/mlx_parity.py --run <ckpt>` is the fuller MLX read.

## Research protocol (see PLAN.md, "Standing rules")
- **Register before training or reading.** The PLAN.md section and `experiments/rounds/r<N>.json` are committed first; that
  commit time is the registration time. Do not write clock estimates into headings.
- **Development partitions select.** Test and locked partitions are read once per candidate, only after the registered rule
  passed, never for a second candidate and never twice. A read panel becomes a selection/regression set afterwards.
- **Paired record-clustered bootstraps decide**: candidate minus parent on the same rows, `kev.rounds.paired` (2,000
  resamples, seed 0, micro). Criteria are on interval bounds; every number names checkpoint, suite, partition, n and report.
- **Served against served**: each side at the temperature fitted on its own development rows; a release writes that T into
  `head.pt`. Guards are sized to what a suite can resolve; pool small suites; a "not worse" guard has no point requirement.
- **One candidate per size**: the passing arm with the best registered rank; attribution arms are reported, never selected.
- **No Jev output in training, ever.** Training labels come from open-weight teachers or programmatic solvers; closed
  frontier models may judge/filter evaluation labels only.
- **Report negative results as fully as positive ones**, with the failed criterion. No publishing or Hub changes without
  Jared's explicit OK; code reaches main only through reviewed PRs.

## Conventions and gotchas
- All JSON/JSONL is UTF-8 with LF endings regardless of platform locale: use `kev.suite.read_json/read_jsonl/write_json/
  write_jsonl` (or pass `encoding=`). `.gitattributes` pins `*.json`/`*.jsonl` to LF so sha256 partitions survive a Windows
  checkout (issue #12).
- `runs/` is gitignored except ledgers, reports, provenance and training logs (see `.gitignore`); never commit weights,
  prediction dumps or regenerated `runs/leaderboard.*`.
- Delimiters reuse existing Qwen special tokens (`<|fim_prefix|>` etc.) so embeddings never resize. User text goes through
  `model.user_tokens()`, which rewrites `<|name|>` -> `<¦name¦>` so callers cannot forge option/branch delimiters.
- `output_hidden_states=True` on MPS blows memory; use the bare `.model` backbone's `last_hidden_state`.
- `PolyAI/banking77` has an unsupported loading script; use `legacy-datasets/banking77`.
- Training data is built as TypeSafe-shaped requests through `api.to_record()` (`data.materialize`), so train and serve text
  are identical. Do not hand-render record text.
- `kev.train` picks LoRA targets from the model config on hybrid bases; the packed block-causal mask is only valid on
  attention-only bases (hybrid uses `forward_rows_batch`).
- Provenance matters: a trial writes settings, code/suite hashes and a ledger. Reproduce a read with `kev.rounds readout`
  instead of recomputing numbers by hand.
- A study's `budget` must be at least its admission bound (`kev.rounds validate`, `modal_app.admit_study`). Keep a ~10 %
  reserve; billing readings lag and bounds overstate reads.

## Writing
- Simple technical English. README explains the developer's problem, addresses the reader directly, shows code early
  (tone: older Formik/TSDX/Razzle/Backpack READMEs). No slogans or repeated claims. History goes in PLAN.md/model cards.
- README order: what Kev is; Highlights + Models (first 30 s); Quick Start / Fine-Tune / Deploy / What to Expect (first
  5 min); Playground / API / How It Works / Training / Benchmarks / Serving Performance / Limitations. A release updates its
  Models row, the `MODELS`/`LOCKED` lists in `scripts/plot_tweet.py` and `scripts/plot_family.py` (then regenerate), and
  `docs/claims.json`; dated release notes go in the model card and PLAN.md.
- Model cards are formal: recipe, data, metrics, provenance. Do not put release history in the README.
- PRs teach (acdlite / sebmarkbage style): the problem as it exists first, then the mechanism as an argument with one
  concrete artifact per idea, then what is uncertain or left out. Define the one term the change hinges on. Numbers carry
  provenance (checkpoint, suite + partition, n, report path); the decision rule is written before the result. The title
  becomes the squash-commit subject. Read the `kev-pr-description` skill before opening a PR.

## Skills
- Repo skills in `.agents/skills` (tracked): `kev-verify` (prove no regression, stacked reviewed squash-merged PR),
  `kev-pr-description` (title/body style), `kev-modal-study` (launch/watch/pull Modal work), `thermonuclear-code-review`
  (strict structural review + canonical-homes table). Installed from other repos and pinned in `skills-lock.json`:
  `deslop`, `unslop`, `grill-me`. `.agents/skills/modal/` is gitignored; reinstall with `uv run modal skills install`.
- Published from this repo: `skills/kev-deploy` (one self-contained Modal file `skills/kev-deploy/scripts/kev_serve.py`;
  GPU per model: 0.8B L4, 4B L40S, 9B H100, 27B B200/H200/H100; CUDA graphs at start; 64 concurrent inputs/container;
  `KEV_REGION`; `KEV_FLASH=1`; fla 0.5.2). Bump its `KEV_REF` after a serving change it should pick up.
- `skills/kev-finetune`: user-facing fine-tuning skill (`SKILL.md`, human `README.md`, `references/`). Its Modal app is
  `skills/kev-finetune/scripts/kev_modal.py` (clones this repo at `KEV_REF`; `SETTINGS` carries launch-time env; bump
  `KEV_REF` after merging a change it depends on). Stdlib helpers: `extract_workload`, `convert_data`, `generate_data`,
  `plan_size`, `split_data`. Validate with `uvx --from skills-ref agentskills validate skills/kev-finetune`.
