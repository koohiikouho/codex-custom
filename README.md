# codex-custom — Long-Horizon Compaction Fixes for OpenAI Codex CLI

Custom fork of [`openai/codex`](https://github.com/openai/codex) (branch `custom/long-horizon-compaction`, based on `cfbdbdc`) targeting long-horizon compaction quota drain, context floor snowballing, and cold-resume cache misses.

All behavior changes are **opt-in via `~/.codex/config.toml`** (defaulting to upstream behavior when omitted) and kept isolated for clean rebasing onto `upstream/main`.

## Summary of Fixes

1. **Carryover budget cap & image stripping (`retained_message_token_budget`, `strip_images`)**
   - Overrides upstream hardcoded carryover limits (`64_000` tokens in remote V2 / `20_000` in local compaction) with a configurable token cap (e.g. `6000`).
   - Strips old `InputImage` parts (along with adjacent `<image>`/`</image>` wrapper tags and tool-output images, leaving a lightweight placeholder) from post-compaction retained history so the post-compaction token floor stays flat (~22–30K tokens instead of snowballing past 100K+).
2. **Forced local compaction & cache-aware model routing (`force_local`, `model`, `cold_resume_model`, `external_endpoint`)**
   - Forces local plain-text `CompactionSummary` compaction (`compact.rs`) instead of encrypted remote V2 compaction, and disables async remote V2 compaction when forced local.
   - Supports a cache-aware split: keep warm auto-compaction on the active model (hitting hot prompt cache) while offloading **cold-resume** pre-compaction to a cheaper model via `cold_resume_model` (e.g. `gpt-6-luna` / `gpt-6.2-sol`), overriding all compactions via `model`, or routing summarization to an **external OpenAI-compatible `/v1/chat/completions` endpoint** (`external_endpoint`, `external_model`, `external_api_key_env`, `external_timeout_secs`, `external_max_input_chars`, `external_fallback_to_local`).
   - Sanitizes model-bound encrypted `Reasoning`/`Compaction`/`ContextCompaction` items and encrypted blobs when summarizing across models.
3. **Hot prompt-cache & WebSocket continuation preservation on warm local compaction**
   - Reuses the active turn's `ModelClientSession` on same-model local compaction so WebSocket `previous_response_id` continuation and sticky routing stay intact.
   - Mirrors `compact_remote_v2_attempt`'s request prefix fields (`tools`, `parallel_tool_calls`, `output_schema`, `tool_namespaces_info`, and `step_context.settings` effort/summary/service tier).
   - Preserves images in the compaction *input* prompt during warm same-model compaction so the live KV cache prefix is never invalidated, while still stripping images from the *post-compaction* retained history (and from input on cross-model or cold-resume compaction).
4. **Cold-resume pre-compaction & tool-output microcompact (`cold_resume_idle_minutes`, `cold_resume_min_tokens`, `microcompact_*`)**
   - Tracks last completed response timestamp in memory and seeds it from the resumed rollout file's `mtime` on session resume.
   - When a new user turn arrives after `cold_resume_idle_minutes` idle with active context `>= cold_resume_min_tokens`, first clears stale tool outputs older than the newest `microcompact_keep_recent_tool_outputs` (above `microcompact_min_output_chars` or containing media), then runs pre-turn compaction before calling the active model.
5. **Compaction circuit breaker (`circuit_breaker_max_consecutive`, `circuit_breaker_min_reduction_percent`)**
   - Pauses automatic compaction and emits a warning after N consecutive failed or ineffective (`< min_reduction_percent` token reduction) compactions to prevent runaway quota loops; resets on effective compaction or manual `/compact`.
6. **Reactive `ContextWindowExceeded` (413) recovery (`reactive_overflow_compaction`)**
   - Catches unexpected mid-turn `ContextWindowExceeded` errors on regular turns, runs a single reactive compaction, and retries the step instead of aborting the turn.
7. **App-server `thread/sample` model override (`thread_sample_model`)**
   - Allows routing `app-server` `thread/sample` requests (such as prompt suggestions) to a lighter model.
8. **Client version catalog compatibility**
   - Bumps `[workspace.package].version` in `codex-rs/Cargo.toml` to `0.180.0` so custom builds satisfy upstream `minimal_client_version` gates for current model catalogs.

## Observed Live Impact (`gpt-6.3-astra`)

| Stage | Compaction cache hit | Uncached input | Post-compact floor | Retained images | 5h quota / compact |
| --- | --- | --- | --- | --- | --- |
| Stock remote V2 + async compaction | Remote V2 + async splice | Snowballing | 50K → 100K+ | Up to 39 | ~9–11% |
| Fork before cache-prefix fix (`1a2485a`) | 12.0% (`15,162 / 125,922`) | 110,760 | 22.5K | 0 | ~6% |
| **Fork with cache-prefix + WS reuse (`7da98af`)** | **99.3% (`159,411 / 160,542`)** | **1,131** | **22.8K** | **0** | **~1%** |

## Recommended `~/.codex/config.toml`

```toml
model_auto_compact_token_limit = 160000
model_auto_compact_token_limit_scope = "total"
model_post_turn_compact_threshold_percent = 55
tool_output_token_limit = 8000
include_environment_context_time = false
# Optional: structured multi-section compaction prompt file
# experimental_compact_prompt_file = "/path/to/compact-prompt.md"
thread_sample_model = "gpt-6-luna"

[features]
async_compaction = false

[agents]
default_subagent_model = "gpt-6-luna"
default_subagent_reasoning_effort = "medium"

[compaction]
force_local = true
# Leave `model` unset so warm auto-compactions stay on the active model (hot cache).
# Set `cold_resume_model` to offload cold-resume compactions once prompt cache expires.
cold_resume_model = "gpt-6-luna"
reasoning_effort = "low"
retained_message_token_budget = 6000
strip_images = true
# Tune to your model's observed prompt-cache TTL (~150 min observed on gpt-6.3-astra)
cold_resume_idle_minutes = 150
cold_resume_min_tokens = 60000
microcompact_keep_recent_tool_outputs = 4
microcompact_min_output_chars = 1000
circuit_breaker_max_consecutive = 3
circuit_breaker_min_reduction_percent = 15
reactive_overflow_compaction = true

# Optional external OpenAI-compatible summarizer (0% ChatGPT quota):
# external_endpoint = "http://127.0.0.1:8317/v1/chat/completions"
# external_model = "your-model-id"
# external_api_key_env = "COMPACTION_API_KEY"
```

## Key Patch Files

- `codex-rs/core/src/compact_custom.rs` — image stripping, cross-model sanitization, `cold_resume_model` resolution, external `/v1/chat/completions` summarizer, microcompact, and circuit-breaker helpers
- `codex-rs/core/src/compact.rs`, `compact_remote_v2.rs`, `compact_remote_v2_installation.rs`, `compact_tests.rs` — carryover cap, image stripping, cache/WS-preserving warm local compaction, and tests
- `codex-rs/core/src/session/{turn.rs,mod.rs,session.rs,async_compaction.rs}`, `state/session.rs`, `tasks/compact.rs`, `context_manager/history.rs` — cold-resume tracking, microcompact, circuit breaker, reactive 413 retry, and local compaction dispatch
- `codex-rs/config/src/{types.rs,config_toml.rs}`, `codex-rs/core/src/config/mod.rs`, `codex-rs/core/config.schema.json` — `[compaction]` and `thread_sample_model` config schema
- `codex-rs/app-server/src/thread_sample.rs` — `thread_sample_model` routing

---

<p align="center"><strong>Codex CLI</strong> is a coding agent from OpenAI that runs locally on your computer.
<p align="center">
  <img src="https://github.com/openai/codex/blob/main/.github/codex-cli-splash.png" alt="Codex CLI splash" width="80%" />
</p>
</br>
If you want Codex in your code editor (VS Code, Cursor, Windsurf), <a href="https://developers.openai.com/codex/ide">install in your IDE.</a>
</br>If you want the desktop app experience, run <code>codex app</code> or visit <a href="https://chatgpt.com/codex?app-landing-page=true">the Codex App page</a>.
</br>If you are looking for the <em>cloud-based agent</em> from OpenAI, <strong>Codex Web</strong>, go to <a href="https://chatgpt.com/codex">chatgpt.com/codex</a>.</p>

---

## Quickstart

### Installing and running Codex CLI

Run the following on Mac or Linux to install Codex CLI:

```shell
curl -fsSL https://chatgpt.com/codex/install.sh | sh
```

Run the following on Windows to install Codex CLI:

```shell
powershell -ExecutionPolicy ByPass -c "irm https://chatgpt.com/codex/install.ps1 | iex"
```

The standalone installers download from `https://releases.openai.com/codex` by default and fall back to GitHub Releases if a metadata or asset download is unavailable. To force GitHub Releases, set `CODEX_INSTALLER_USE_RELEASES_OPENAI_COM` to `false` (`0` and `no` are also accepted):

```shell
curl -fsSL https://chatgpt.com/codex/install.sh | CODEX_INSTALLER_USE_RELEASES_OPENAI_COM=false sh
```

```powershell
$env:CODEX_INSTALLER_USE_RELEASES_OPENAI_COM='false'; irm https://chatgpt.com/codex/install.ps1 | iex
```

Codex CLI can also be installed via the following package managers:

```shell
# Install using npm
npm install -g @openai/codex
```

```shell
# Install using Homebrew
brew install --cask codex
```

Then simply run `codex` to get started.

<details>
<summary>You can also go to the <a href="https://github.com/openai/codex/releases/latest">latest GitHub Release</a> and download the appropriate binary for your platform.</summary>

Each GitHub Release contains many executables, but in practice, you likely want one of these:

- macOS
  - Apple Silicon/arm64: `codex-aarch64-apple-darwin.tar.gz`
  - x86_64 (older Mac hardware): `codex-x86_64-apple-darwin.tar.gz`
- Linux
  - x86_64: `codex-x86_64-unknown-linux-musl.tar.gz`
  - arm64: `codex-aarch64-unknown-linux-musl.tar.gz`

Each archive contains a single entry with the platform baked into the name (e.g., `codex-x86_64-unknown-linux-musl`), so you likely want to rename it to `codex` after extracting it.

</details>

### Using Codex with your ChatGPT plan

Run `codex` and select **Sign in with ChatGPT**. We recommend signing into your ChatGPT account to use Codex as part of your Plus, Pro, Business, Edu, or Enterprise plan. [Learn more about what's included in your ChatGPT plan](https://help.openai.com/en/articles/11369540-codex-in-chatgpt).

You can also use Codex with an API key, but this requires [additional setup](https://developers.openai.com/codex/auth#sign-in-with-an-api-key).

## Docs

- [**Codex Documentation**](https://developers.openai.com/codex)
- [**Contributing**](./docs/contributing.md)
- [**Installing & building**](./docs/install.md)
- [**Open source fund**](./docs/open-source-fund.md)

This repository is licensed under the [Apache-2.0 License](LICENSE).
