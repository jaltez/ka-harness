# Ka

A model-agnostic, very-low-footprint coding agent in Rust. One static binary, no daemons, no telemetry.

> **Under development.** ka is experimental and moving fast — features, commands, config, and behavior may change or break without notice. Not ready for production use.

📖 **Full documentation: <https://ka-harness.dev/docs>** — this README sticks to the basics; each topic below links to its detailed page there.

![ka in a terminal: a backoff fix with tool calls, thinking, a code panel and a mermaid flowchart](assets/ka-tui.png)

*Scripted session against a local `vllm/qwen3.5-coder-32b` — real renderer, fake model.*

## Install

```sh
cargo install ka-harness                 # from crates.io (≤ 0.2.11 shipped as `ka-agent`)
cargo install --path crates/ka-harness   # from a clone
ka doctor                                # sanity-check the environment
```

Details and requirements: [installation](https://ka-harness.dev/docs/getting-started/installation/).

## Quickstart

```sh
cd your-project
ka --model ollama/qwen3.5:9b        # TUI, fresh session — fully local works
ka -c                               # continue this terminal's last session
ka --session 3f9c2a81               # resume by id prefix or name
ka run "summarize the build error"  # one headless turn; final text on stdout (--print ndjson for events)
```

First `ka` in a repository that ships `AGENTS.md`, `MEMORY.md`, a `.env` or `.ka/` / `.agents/` / `.claude/` content asks whether to trust it: those load for trusted projects only, and `--trust` approves up front (see **Project trust** below).

Essential keys: `Enter` send or steer mid-turn · `⇧Enter` newline (`Ctrl+J` fallback) · `Esc` close the open popup, clear the draft, unpin scroll, then abort · `Ctrl-C` abort (backs out of a modal first; a second press quits) · `/help` for the rest.

Markdown answers render with shaded code panels, tables, and mermaid diagrams drawn as box-drawing flowcharts, sequence and state diagrams, quadrant planes; anything the renderer does not cover keeps its source panel.

## Models

`vendor/model@effort` — e.g. `anthropic/claude-sonnet-5@high`, `ollama/qwen3.5:9b` (`@` because model ids may contain colons).

Three wire protocols (Anthropic messages, OpenAI chat, OpenAI Responses) cover essentially every endpoint, including all OpenAI-compatible ones. Ollama and LM Studio servers are auto-discovered; vLLM and llama.cpp endpoints are built in as keyless providers (selector-only) alongside a catalog of 500+ models shipped in the binary. `/model` opens the picker listing only configured providers (key present or keyless); `/model <vendor>` narrows it to one vendor, and any unlisted `vendor/model` selector can still be typed through. `ka models` and `ka providers` list from the terminal (`ka models <query>` filters by id substring).

More: [selectors](https://ka-harness.dev/docs/models/selectors/) · [providers & keys](https://ka-harness.dev/docs/models/providers/) · [usage & pricing](https://ka-harness.dev/docs/models/usage/).

## Config

Strict TOML, layered: defaults → `~/.config/ka/ka.toml` → profiles (`--profile <name>` → `~/.config/ka/profiles/<name>.toml`) → `.ka/ka.toml` (project, trust-gated) → `--config` files → env (`KA_MODEL`, `KA_MODE`, plus **one `KA_<KEY>` variable per key** — `__` spells the dot: `KA_TUI__MOUSE=native` sets `tui.mouse`; unknown `KA_*` names are ignored) → flags. Unknown keys are hard errors with line numbers. **Arrays merge across layers**: the more specific layer's entries sort first where order carries priority (`[[rules]]`, `[[model_pins]]`, `[[search]]`, fallbacks, fallback filenames — so a project-layer deny is evaluated before a user-layer allow), the rest append with dedupe (`hooks`, allow lists, `allow_write`, lints, features, mcp by name). The project layer lives at the project root (nearest `.git` ancestor), so sessions started in a subdirectory share one `.ka/`.

```toml
model = "ollama/qwen3.5:9b"
mode = "accept_edits"       # ask | accept_edits | allow | readonly

[[rules]]                   # first match wins, before mode logic
tool = "bash"
pattern = "cargo *"         # glob on the call's primary argument
verdict = "allow"           # allow | ask | deny
```

Every key with its default: [ka.toml reference](https://ka-harness.dev/docs/reference/config/).

Handy extras, all strict-TOML like everything else:

- `ka config set <key> <value>` / `ka config get <key>` / `ka config path` — read and write one scalar key (the set refreshes the `ka.schema.json` sidecar its `#:schema` header points at, so editors autocomplete).
- `[history] persistence = "none"` — the session leaves no trace (also `--ephemeral` per run: temp data dir, removed at exit); `max_bytes` stops persisting past a ceiling.
- `[[model_pins]]` — pin `model = "vendor/model@effort"` to a `path` glob: first matching pin wins over the configured model.
- `project_doc_fallback_filenames = ["CLAUDE.md", ...]` — extra instruction-file names where a directory has no `AGENTS.md`; `AGENTS.override.md` replaces a directory's layer entirely.
- `[prompt] identity_inline` — replace ka's built-in identity sentence inline (`identity_file` still wins); also `--system-prompt "…"` per run.
- `[features] allow = [...]` — positive hand allowlist: unlisted hands are hidden from the model and rejected at admit time (disable still wins).
- `ka session rename|delete|archive|unarchive|pin|unpin` — rename (retitle), delete with child-fork cascade, an archive tree (`ka sessions --archived`), and pins (`★` in the picker, sorted first; `ka sessions` shows them too).
- `ka import codex|gemini` — permission rules from another agent's config into `[[rules]]` (untranslatable settings are printed as notes, never dropped silently; `cursor` rules are instructions, not permissions — ka points at the right homes instead).
- `ka import-session claude|codex|pi|opencode <file>` — import a foreign session as a ka strand (text, tool calls, thinking best-effort; the source is never modified), and `ka export --format claude|codex|pi|opencode` hops strands back out bidirectionally (every foreign format writes the strand's active logical view — rewound, collapsed, dropped and pre-edit content never leaves the strand; a digest rides as its summary); an import records its provenance as an `x.ka.import_meta` record, never as a message, so the session title, `ka receipt` and `ka audit` read the conversation; `ka-term` also emits OSC 7577 resume metadata (`[tui] osc_resume = true`) for compatible terminals.
- `ka gc [--dry-run] [--max-age-days N]` — reclaim expired spills, orphaned/aged snapshots and empty directories, plus the git snapshot stores of renamed/deleted projects on a real run (strands are only reported).
- **Recaps & branch summaries** — on idle (if `[context] recap_minutes` is set) a cheap model writes a one-line session recap (surfaced by `ka sessions`); rewinding a non-empty branch pins a ≤3-sentence summary of the abandoned tail onto the branch you keep.
- **Idle compaction (off by default)** — `[context] idle_minutes` + `idle_compact_pct` compact an idle session once its context crosses the threshold; `[context] autocompact_pct` sets that threshold explicitly, and `/autocompact N|off` changes it live.
- **`/shake [thinking|images]`** — run the deterministic context trim on demand; `/context` renders optimization hints from the breakdown; `/focus` collapses older turns; `Ctrl+S` stashes the draft.
- **Context surgery & prompt-cache firewall** — `/compactfrom [N] [focus]` rewinds N turns and pins a ≤6-sentence summary of what was dropped onto the branch you keep; `ka session` history stays append-only while `Command::ContextEdit` (for protocol hosts) edits/drops one message's context view; `[context] cache_firewall = true` (default) freezes volatile workspace state out of the system prompt into an ephemeral trailing envelope so prompt caches stay hot, tracks the cached prefix watermark in `context(action="inspect")` (`[C]`/`[.]`, `cache_safe: true` on `drop`) and `model_meter` (`pin<=#N`), and rehydrates ledger-hot files (hash-anchored) after overflow digests too; `[context] model_edit = true` exposes the append-only `context` hand (`inspect`/`drop`/`replace`, tool-pair safe, user messages never rewritten, automatic rollback if the provider rejects the edit) and `[context] model_meter = true` appends a one-line resource meter (`step | ctx | cache | cost | elapsed`) to model-facing step boundaries; `ka --restore` resumes the newest session and re-asks its dangling user turn (crash recovery).
- **Hash-anchored atomic multi-edit & structural read** — `[tools.read] line_hashes = true` (default) prefixes text reads with `N:hh\t` content hashes so `edit` accepts hash-anchored line ops (`replace`/`insert_after`/`delete` keyed by `line:hash`, with ±2-line drift hints on mismatch) and atomic multi-file `edits: [...]` batches (all-or-nothing validation against the read ledger + rollback on write error); `read` also supports `outline = true` and `symbol = "Type::method"` (LSP `documentSymbol` with zero-dep structural fallback), and `--prewalk` includes a working-set symbol atlas.
- **Interactive hunk review, bisect & racing** — `/hunks` (or `/review hunks`) opens an interactive ratatui hunk reviewer to accept (`a`), surgically reject (`r`, preserving sibling hunks and your own concurrent edits), or comment (`c`, compiled into one follow-up turn); `/bisect <cmd>` binary-searches private git turn snapshots in isolated temp trees; `ka race` and `/race [--models a,b] [--verify "cmd"] <prompt>` race contenders concurrently in isolated snapshot trees, rank by verification + diff churn + cost, and cleanly apply the winning patch (`--merge best`).
- **Time-travel replay & redacted cassettes** — `ka replay <strand> [--from N] [--model ...] [--verify ...] [--play-cassette ...]` restores a turn's snapshot tree into an isolated workspace and prints an empirical scorecard vs the original strand; `ka run --record-cassette <file>` / `--play-cassette <file>` records redacted model streams and replays them deterministically offline at $0 cost.
- **Adaptive routing & stall escalation** — `[routing]` shapes reasoning effort by phase (`explore_effort`/`edit_effort`/`debug_effort`) and `[routing.escalate]` automatically promotes stuck sessions on `doom_loop` or `verify_fail_streak:<N>` to a stronger model/role, returning automatically on `verify_pass` or `turn_end`.
- **One-shot DAP probe, output filters & failure digests** — `debug(action="probe")` launches, hits breakpoints, captures stack/locals/evals, and disconnects in one tool call; verbose failing `bash` / `[verify]` runs prepend a data-driven `<failure-digest>` (`failure_digests.toml`), and verbose passing `bash` runs compact through data-driven `output_filters.toml` (`[tools.bash] output_filter = true`, bypass per-call with `raw = true`) while parking full redacted raw logs in `spill://`.
- **Harness-tax audit, prompt budgets & zero silent calls** — `ka audit [strand] [--last N] [--json]` (and TUI `/tax` / `/audit`) decomposes token/cost overhead, cache hit rate, bloated tools, and retry loops deterministically with zero LLM calls; `[context] max_active_tokens` caps effective context below native 1M windows to bound quadratic cost; `/calls` prints the session API call ledger (primary turns vs. auxiliary calls persisted in `x.ka.aux_call`).
- **Structural code map & tool-dialect adaptation** — `code_map` hand and `ka map [path|symbol]` build zero-embedding polyglot import/in-degree maps and symbol blast-radius reports (LSP `documentSymbol`/`references` with structural fallback); `dialects.toml` adapts per-model `tool_dialect` (`native`/`claude_edit`/`codex_patch`) and `strict_tools` wire flags while surfacing argument repairs via `x.ka.tool_repair` — with `strict_tools`, tool schemas are normalized into OpenAI strict-valid form (`additionalProperties: false`, every property required, optional ones nullable) before `strict: true` is emitted, and a schema that cannot be normalized safely rides without strict rather than failing every turn.
- **Verification honesty, task contracts & change receipts** — `[verify] require_fresh_pass = true` (bounded by `max_honesty_retries`) refuses premature done claims when edits occurred after the last passing test and persists `x.ka.verify_run` evidence; `[spec] contract` / `--contract` / `/contract` mechanically enforce lightweight task contracts (`allowed_paths` — segment-aware globs: a single `*` never crosses `/`, so `src/*.rs` matches root-level files only and `src/**/*.rs` reaches any depth, `forbidden_paths`, `max_diff_lines`, `verify`, `require_human_approval`); `ka receipt` / `/receipt` emits concise PR-ready Markdown or `ka.receipt/v1` JSON verification bundles with SHA-256 digests and attribution trailers.
- **Minimal & local postures** — `posture = "minimal"` (or `--posture minimal`) switches to a lean frontier-model setup: core hands only (`read`, `edit`, `write`, `bash`, `glob`, `grep`, `jobs`, `context`), model-facing meter, append-only `context` hand, overflow-only compaction, zero auto-pokes, and CLI-mode MCP discovery; `posture = "local"` (`--posture local`) tunes for 8B–32B local models with a <800-token system prompt, ultra-lean core hands, serial tool execution (`[tools] max_parallel = 1`), aggressive output filtering, and 75% autocompact. Any explicit config key still overrides the posture default; an explicit `[features] allow` REPLACES the core list (empty `allow = []` counts as unset).
- **Ratchet metadata, local hit-counters & harness decay** — optional `incident` / `expires_after_model` fields on `[[rules]]` and `[[hooks]]`, local-only hit logging (`[metrics] local_log = true` → `metrics.jsonl`, size-capped: past 5 MiB the log rotates to `metrics.jsonl.1` so disk use stays bounded), and `ka doctor --decay` to flag oversized `AGENTS.md`, unused skills, dead/expired rules, and untested `.ka/` rules.
- **Multi-session board & side-by-side `/diff` dock** — `ka board [--once|--json|--all-recent]` provides a daemon-free supervision cockpit over live `<KA_DATA_DIR>/live/` session markers (blocked sessions sorted first, one-keystroke resume/attach; Enter resumes finished sessions and attaches read-only to served ones, and refuses a live session with no `serve_url` — strands are single-writer with no cross-process lock, so a second writer would corrupt the JSONL; per-strand turn/cost counters reset when a session switches strands); `/diff dock` (or `[tui] diff_dock = true`) docks live session hunks beside the transcript on wide terminals (`>= 120` cols) alongside a `diff` status-bar churn/budget indicator (`[tui] diff_budget_lines`).
- **Crash-safe two-phase tool WAL** — side-effecting tool calls fsync `x.ka.tool_intent` (`Started` → `Finished`) around execution so `ka --restore` auto-recovers interrupted read-only calls while pausing for confirmation (or refusing unattended headless replay) if a non-idempotent side-effecting call was interrupted mid-flight. Read-only calls log the same records without the fsync (a parallel batch of reads costs no syncs).
- **Zero-SDK OpenTelemetry `gen_ai` traces** — opt-in `[telemetry]` (`otlp_endpoint`, `otlp_headers`, local JSONL `file`, privacy-first `include_content = false`) exports OTel `gen_ai` spans over OTLP/HTTP JSON with zero extra crate dependencies: turn, tool, `ka.digest` and `ka.ask` spans, up to two retries on 429/5xx/network errors, spans buffered (never dropped) while exports are saturated, a local `file` sink written off the runtime, and W3C `TRACEPARENT` continuation of an inbound trace.
- **Git workdir snapshots** — `[snapshots] mode = "git"` takes asynchronous per-turn snapshots of the working tree in a private git store (borrowing `.git/objects` via `objects/info/alternates`, never touching the project's `.git/`) so `/undo` reverts changes made via `bash` as well as `edit`/`write`. `/undo` restores the whole tree to the start of the last turn — your own edits made since go with it — and first parks the tree it replaces in the store, named in the note, so nothing is simply lost.
- **`/diff`** — the session's cumulative file diff (snapshot originals vs current disk; full diff to a spill file, excerpt on the transcript).
- **`/btw <question>`** — side-channel answer from the fast role: tools off, never enters the transcript or context.
- **Goals & loops** — `/goal <condition>` keeps the session working toward a condition (cheap-model judge per turn, optional USD budget, pause/resume/drop, ◎ badge); `/loop <task>` re-runs a task whenever the engine settles idle (↻ badge, `/loop off` stops).
- **Prewalk & memory consolidation** — `[context] prewalk = true` (or `--prewalk`) briefs the model with a ≤5-bullet repo overview before the first turn; `Command::MemoryConsolidate` (protocol hosts; TUI command lands with the memory UX) rewrites `MEMORY.md` from the remember inbox with a printed diff.

- **A TUI that bends** — themes as data (`[tui] theme = "solarized"` + live `/theme`; built-in `essence-dark` (default) and `essence-light`; TOML in `.ka/themes/` or `~/.config/ka/themes/`), remappable keybindings by action id (`[keybindings]` in config, unknown = hard error), segmented status line (`[tui] status_line = [...]`), terminal title (`[tui] title`), notifications by event and condition (`notify_on`, `notify_unfocused` with focus reporting), `/copy` block picker, `/search` transcript search, `/changelog`, `/queue` visible follow-ups and `:emoji:` shortcodes on completion. (Spellcheck stays out — dictionary footprint.) A small terminal gets a compact layout: below 18 rows the rows of air go and the composer becomes a bare line instead of a box, below 56 columns the transcript loses its side margins and scrollbar column and overlays span the frame. Colour follows the terminal: 24-bit where it is announced, xterm's 256 where the terminal names 256 colours, the sixteen ANSI colours otherwise, with every colour fitted to the nearest one the terminal shows.
- **Interactive TUI** — `/vim` (INSERT/NORMAL/VISUAL over the draft with motions and counts), `/screen` (fullscreen alt-screen with a clean transcript dump to the scrollback on exit), ghost text in the composer (Tab accepts), `/recap` (last recap or local summary), `/plain` (decoration-free render for screen readers), read-only `/hooks` //`/permissions` //`/doctor` panels, jobs/DAP pill on the status line, `/tan <question>` (tangential background question on a read-only child session — the answer arrives as a note, never a turn; `/tan` lists, `/tan cancel [id]` cancels; off in safe-mode).
- **Mouse, in capture mode** (`[tui] mouse`, the default) — click a past prompt to rewind, edit or fork from it; click the composer hints (send, clear, history, commands) and the status line's mode chip and model label; scroll the command and `@` popups with the wheel; `@` opens the file list the moment it is typed and narrows it as you type. The todo list stays pinned above the composer while a turn runs.

## Safety

- **Clearances** (read / write / exec) and four permission modes, `ask` → `allow` (`guarded`/`free`/`plan` still parse as pre-v0.5 aliases).
- **Project trust** — a repository is third-party content. Its instruction files, project `MEMORY.md`, `./.env`, and everything under `.ka/`, `.agents/` and `.claude/` load only once the project is trusted: the first `ka` there asks on a terminal (the prompt lists what is present), `--trust` approves up front, and a headless run skips the lot with a note naming it. Your own files are never gated — `~/.config/ka/` and instruction files above the project root (`~/AGENTS.md`) always load. Approval pins the content of `.ka/ka.toml`, `.ka/hooks`, `.ka/skills`, `.ka/agents` and `.ka/rules` (SHA-256 in the trust store): when a `git pull` or checkout rewrites any of them the project falls back to untrusted — everything repo-local stays off — and the next prompt names what changed; `ka config path` shows the trust state.
- **Unbypassable hardstops & containment hardening** — root rm, fork bombs, fetch-and-execute, protected write targets, and sensitive read paths (bare `/proc` and `/proc/*/environ`, `~/.ssh`, the credential parent directories `~/.aws`, `~/.kube`, `~/.docker`, `~/.cargo`, `~/.gnupg` — also honored through their `GNUPGHOME`/`CARGO_HOME`/`DOCKER_CONFIG` overrides, with `AWS_SHARED_CREDENTIALS_FILE` matched file-exact — plus `~/.netrc`/`~/.npmrc`/`~/.pypirc` and cloud/package credentials) always ask even in allow mode or under blanket rules (headless denies); reading redacted secrets or outside-workspace sensitive paths taints session egress so `web_fetch`/`web_search` escalate to an unbypassable ask; `ka serve` verifies peer loopback addresses and registers its control port as unconditionally refused by the sandbox proxy — while a control port is registered the sandbox `NO_PROXY` drops its loopback exemption so proxied clients are forced through the refusing proxy instead of connecting directly; `[sandbox] protect_git_internals = true` (default) keeps `.git/hooks` and `.git/config` read-only on every backend (bwrap, firejail, seatbelt, landlock — a landlock-only host with a `.git` workspace fails sandboxed commands closed with an actionable error instead of silently skipping the protection).
- **Rule self-testing & calibrated decision-model layer** — `ka rules test <cases.toml>` runs config-isolated batch positive/negative rule & hook assertions for CI (flagging one-sided suites; hook `timeout_secs` is enforced fail-closed, and read-tool cases consult the protected-path read gate); `[classifier]` adds calibrated `allow`/`soft_deny`/`hard_deny` thresholds (fail-closed on timeout/parse error) across `clearance`, `injection`, and `skill_route` domains without ever overriding deterministic hardstops or explicit deny rules.
- **Read ledger** — edits refuse files the model has not read, or that changed since.
- **Secret redaction**, one-way, in every tool result.
- **Optional fs sandbox** for bash children (bwrap / landlock / firejail / macOS seatbelt), fail-closed; the landlock backend exposes only an enumerated `/dev` surface (`null`, `zero`, `full`, `random`, `urandom`) rather than the host `/dev` (`/dev/shm` is excluded — add it to `[sandbox] allow_write` if a workload needs shared memory), reports honestly when the kernel cannot enforce a requested network denial (TCP needs Linux ≥ 6.7 — older kernels log the downgrade, or refuse a domain-scoped policy), and on Linux ≥ 6.12 also bars the child from signaling processes outside the sandbox or connecting to abstract unix sockets opened outside it; firejail takes the network away entirely (`--net=none`) unless a domain policy needs the loopback proxy; Windows has no backend — `mode "fs"` fails closed with a platform-named error. `protect_git_internals` (default on) keeps the WHOLE git plumbing read-only for sandboxed children — `.git/hooks`, `config`, `info`, `config.worktree`, worktree/submodule pointer files and the git dirs they name, submodule git dirs, and every ancestor repository inside a writable root — and strips `GIT_DIR`/`GIT_CONFIG_*`-style git overrides from the child's environment; credential-bearing variables (`*_KEY`, `*_TOKEN`, `*_SECRET`, `*_PASSWORD`, `*_CREDENTIAL*`, `KA_SERVE_TOKEN`) are never offered as expansion grants and are scrubbed from children of env-inheriting backends, and the seatbelt profile additionally denies reads of `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, `~/.config/ka` and ka's MCP token directory.
- **Network domain allowlist** — `[sandbox] net_allow_domains` / `net_deny_domains` inject a loopback HTTP/CONNECT proxy into sandboxed bash children: domains resolve through the filter (wildcards, deny-first), every host is resolved once and pinned, and a private/loopback resolution is refused unless the allowlist names a literal IP or `localhost` (anti-DNS-rebinding: an allowlisted DNS name never unlocks local targets; RFC 8215 local-use NAT64 and deprecated site-local IPv6 count as local). Under **bwrap** the domain policy is airtight: the child stays in an unshared network namespace with no route out and no host loopback, and reaches the proxy only through a sandbox-internal bridge over a read-only unix socket — raw sockets, UDP/DNS and `curl --noproxy '*'` have nowhere to go, so `ka serve`'s control port and every other host loopback service are unreachable. Landlock confines raw TCP to the proxy port on Linux ≥ 6.7 and refuses a domain-scoped policy on older kernels (never covers UDP); firejail and seatbelt cover proxy-honoring clients (curl/wget/git/pip…).
- **`ka --safe-mode`** — the troubleshooting floor: every customization off, built-ins kept.
- **`--tools read,edit`** — positive allowlist for the session; `--ignore-rules` runs without `[[rules]]` tables and rule files (hardstops always stay; they are not rules).
- **Permission profiles** — `[permissions.profiles.<name>]` named rule bundles with one-level `extends`, activated by `[permissions] profile`; profile rules evaluate before `[[rules]]` (more specific first). `ka rules check <command>` dry-runs your rules against a command.
- **dontAsk mode** — `--mode dontask` denies everything that would ask (hardstops still confirm); for CI and unattended runs.
- **Prompt policy** — `[permissions] prompt_policy = "deny"` auto-denies reviewable asks for serve/CI sessions.
- **Auto-review tier** — `[guards] auto_review_tier = "exec+write"` extends the fast-role reviewer to write-tier asks (auto-allow only, every decision noted).
- **First-class MCP & ACP v2** — MCP `2026-07-28` stateless Streamable HTTP (`server/discover`, `protocol_mode = "stateless"`) + SEP-2322 MRTR `input_required` elicitation alongside full legacy stateful/SSE/OAuth (`DCR`/`CIMD`, `bearer_token_env`, `headers_helper`), sampling, `roots`, notifications, and per-server/tool policy; `ka acp` negotiates ACP v1 and v2 preview, and opt-in `[[external_agents]]` exposes an `external_agent` ACP delegate hand that launches through the fs sandbox like bash (fail-closed when the sandbox cannot enforce; strictly off in `--safe-mode`).
- **`ka mcp-serve`** — exposes ka's read hands (read/glob/grep/sessions_search/session_info) as a stdio MCP server for any MCP host; read-only by design (no bash in the server).
- **Roles and routers** — `[roles.<name>]` for any name (reference as `@name` in `--model`/`SetModel`) and `[virtual_models.<name>]` with `round_robin`/`failover` strategies over a list of selectors.
- **Injection screening** — web results are scanned for known prompt-injection markers and flagged on the transcript; `[guards] injection_check = true` adds a fast-role classifier.
- **Shell env policy** — `[shell] env = "core"|"none"|"all"`, `env_keep`, `env_set` control exactly what parent environment bash children inherit; the internal `KA_SESSION_*` policy vars always ride the sandboxed command's shell prelude.
- **Run caps** — `--max-budget-usd` asks to stop past a spend ceiling, `--max-cost`/`--max-time` exit with code 3 when crossed, `--warn-cost` warns on stderr.
- **Session tools (opt-in)** — `checkpoint` (git snapshot on demand, restorable via `/restore`), `cron` (session-scoped scheduled prompts; dies with the session; off in safe-mode), `monitor` (run a command detached, poll its output with `read`, `kill` it), `tool_search` (keyword search over MCP catalogs and hands), `generate_image` (gated: only registered when `[generate_image]` provider + key are set), `code` (run an inline JavaScript script or trust-gated `.ka/scripts/<name>.js` macro on an embedded QuickJS runtime that orchestrates the full live session tool surface — built-ins, LSP, MCP, web — via `ka.tools.call(name, args)`, concurrent `ka.tools.callAll([...])`, `ka.tools.list()`, interactive ask-bubbling, and `ka.models.classify(text, labels)`; fresh sandboxed runtime per invocation with `[code] timeout_ms`/`memory_mb` limits, no fs/net bindings; requires the `code` cargo feature). Toggle via the features grammar (`cron`/`monitor`/`generate_image`/`tool:code`).

Details — doom-loop rules, protected paths, project trust, runtime feature toggles: [safety model](https://ka-harness.dev/docs/concepts/safety/).

## Surfaces

| Surface      | Use                                                           |
| ------------ | ------------------------------------------------------------- |
| `ka`         | terminal UI                                                   |
| `ka run "…"` | headless one-turn, final text (`--print ndjson`/`stream-json`/`--rpc` for event protocols, `-o FILE` to a file), exit 0 ok · 1 error · 2 aborted · 3 cap |
| `ka serve`   | HTTP: prompt via POST, SSE event streams, read-only observers |
| `ka acp`     | Agent Client Protocol for editors                             |

Also: `ka sessions [--archived]` · `ka session rename|delete|archive|unarchive` · `ka board` · `ka audit` · `ka receipt` · `ka map` · `ka rules check|test` · `ka skill install|list|remove|eval|verify` · `ka export` (markdown / self-contained HTML / roundtrippable JSONL / claude / codex / pi / opencode) · `ka rewind` · `ka attach` · `ka queue` (prompt a live serve session) · `ka sandbox <cmd>` (run one command under the fs sandbox) · `ka completions` · `ka init` · `ka update`.

## Extend

- **Skills** — SKILL.md directories, project or user scope, with declarative `evals.toml` verification (`ka skill eval`) and SHA-256 / git-commit `skills.lock` integrity pinning (`ka skill verify`) ([docs](https://ka-harness.dev/docs/extending/skills/))
- **Subagents** — markdown agents with frontmatter, incl. background delegates ([docs](https://ka-harness.dev/docs/extending/subagents/))
- **Agent teams** — the `team` hand spawns named persistent member sessions (star topology: only the parent routes): `team_spawn`/`team_send` (messages accumulate in the member's own strand — multi-turn, not one-shot), `team_status`/`team_read`/`team_dismiss`; every member turn lands in the parent transcript as a `team · <name> — …` note, member strands show up in `ka sessions` as `<parent>/team/<name>`; capped by `[delegate] team_max` (default 8, `0` disables), off in safe-mode, members cannot spawn further members.
- **Hooks** — lifecycle hooks that block, patch, or steer a turn ([docs](https://ka-harness.dev/docs/extending/hooks/)). `[[rules]]` and the tool-call hooks (`pre_tool_use` / `post_tool_use`) ride into every child voice — pathfinder, delegate agents, `/tan` jobs, team members, and the calls a `code` script routes — so a policy that blocks a call blocks it everywhere; turn- and session-scoped hooks stay with the parent.
- **MCP servers** — stdio and HTTP; tools appear as `<server>__<tool>` hands (eager), via `mcp_call` (lazy), or zero-schema CLI mode (`[tools.mcp] discovery = "cli"` + `ka mcp tools <server> [tool]` / `ka mcp call <server> <tool> '<json>'`; an unanswered `input_required` elicitation is reported as an error, never a success) ([docs](https://ka-harness.dev/docs/extending/mcp/))

Opt-in integrations, all config tables: **LSP** (diagnostics, navigation, rename/format), **DAP debugging**, the **verify loop** (auto-lint / auto-test after edits), **runtime feature toggles** (`ka --disable agents,mcp:github,tool:bash` — fail-closed), and **Herdr** (`[tui] herdr = true` — reports the agent's `idle`/`working`/`blocked` state, its resume command, and exit to the pane that hosts it; inert outside Herdr). See the [config reference](https://ka-harness.dev/docs/reference/config/).

ka reads the ecosystem automatically — for trusted projects: `AGENTS.md` (`CLAUDE.md` compatible, `AGENTS.override.md` replaces a directory's layer), `MEMORY.md`, and `.agents/` / `.claude/` directories, alongside ka's own `.ka/` (skills, rules, agents, hooks, commands, styles). Every session is an append-only JSONL [strand](https://ka-harness.dev/docs/concepts/strands/) — rewind, fork, export, replay. `/tree` shows the session's fork tree and branches from any past input: picking one forks the strand there (original stays intact) and the chat continues from that point. The [harness loop](https://ka-harness.dev/docs/concepts/harness/) reads the model's own todo list back and pushes on claims that don't hold up.
Every turn record is fsynced (`sync_data`, plus a directory sync when the file is created) — the prompt's write-through is synced right behind it on a blocking thread, so a slow disk never delays the first token — and a torn final line from a crash mid-append is healed on the next open, so a session survives power loss resumable to its last complete record. Only the `x.ka.tool_intent` log lines of read-only tool calls skip the sync (there is nothing to protect; they turn durable with the strand's next synced append).

## Development

```sh
cargo xtask ci                # the CI gate: fmt --check + clippy -D warnings + tests
cargo build -p ka-harness     # debug build
cargo xtask dev -- models     # rebuild + run dev binary with args
cargo xtask size              # binary size vs the 10 MB contract
cargo xtask deps              # dependency-graph allowlist gate
cargo xtask bench             # perf gate: version p50 + RSS + session bench ([bench/](bench/))
cargo xtask link              # build release + symlink `kad` → target/release/ka
```

Stable owns the name `ka`; dev is always `kad`. Isolate dev runs with `KA_DATA_DIR=/tmp/ka-dev kad …`.

Design docs live in [`research/ka-harness/`](research/ka-harness/): [architecture](research/ka-harness/architecture.md), [roadmap](research/ka-harness/roadmap.md), and the [survey of 17 agents](research/README.md) that informed ka. `research/` is a survey and decision record, not product documentation — that is [the docs site](https://ka-harness.dev/docs/).

### Crates

| Crate                     | Role                                                                                        |
| ------------------------- | ------------------------------------------------------------------------------------------- |
| `ka-protocol`             | Command/Event wire enums (NDJSON-shaped)                                                    |
| `ka-engine`               | turn machine, tools (Hands) + clearance gate, digests, ledger                               |
| `ka-dialect`              | model catalog + wires (anthropic-messages, openai-chat, openai-responses) + local discovery |
| `ka-strand`               | append-only JSONL session store, waypoints                                                  |
| `ka-term`                 | ratatui TUI                                                                                 |
| `ka-harness`              | the published `ka` binary                                                                   |
| `ka-index` / `ka-sandbox` | optional: FTS search (`index` feature), fs sandboxing                                       |

Dependencies flow one way: every crate may depend on `ka-protocol`; only the surfaces (`ka-harness`, `ka-term`) depend on `ka-engine`. The engine never imports a surface; `ka-protocol` is pure serde types with no I/O. Protocol compat: the `Event` enum has no catch-all, so an older consumer fails to parse a newer event type — `ka attach` therefore skips SSE frames whose `type` it does not recognize (malformed JSON still surfaces as an error). Overview: [architecture](https://ka-harness.dev/docs/concepts/architecture/).

## Footprint contract

CI-gated on every push: **≤ 10 MB** stripped musl binary (currently ~8.0 MiB) · cold start **≤ 50 ms** · idle RSS **≤ 15 MB** · no steady-state network (one rate-limited update check at startup; `[update] check = "off"` disables it). 1,500+ tests including red-team security suites, `clippy -D warnings` clean. Any new dependency must justify itself.

## Ka and the future Ka Agent

`ka` (this repo) is the engine and the terminal experience. **Ka Agent** is a planned, separate product: an optional persistent agent — long-term memory, messaging channels, web UI, automations — that builds on ka's stable surfaces (`ka serve`, `ka run`, `ka acp`, the strand format, the crate APIs) or runs the `ka` binary as a subprocess. Never inside this workspace, never a dependency of the binary; CI gates the dependency graph so it stays that way. Decision record: [`research/ka-harness/agent-boundary.md`](research/ka-harness/agent-boundary.md).
