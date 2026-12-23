# Changelog

## 0.16.1 — 2026-12-23

### Fixed
- **Windows CI portability**: gated `edited_command_needing_an_unapproved_sandbox_grant_is_refused` on `cfg(unix)` (Windows has no OS sandbox backend so `Policy::fs` fails closed before the permission ask is posed) and scoped `ka-term`'s `rustix` dependency to `[target.'cfg(unix)'.dependencies]` (matching its `#[cfg(unix)]` `OSC 11` `/dev/tty` probe).

## 0.16.0 — 2026-12-23

### Features
- **Inline terminal image previews (Kitty, iTerm2, Sixel)**: pure-Rust encoders (zero new dependencies; PNG decoding via `flate2` for Sixel) with `[tui] image_preview = "auto" | "kitty" | "iterm2" | "sixel" | "off"`, `/image preview [N]`, and clean fallback in `plain` mode.
- **Auto light/dark theme detection (`OSC 11` + `COLORFGBG`)**: instant 0-ms `COLORFGBG` startup detection plus non-blocking post-first-frame `OSC 11` background probing for `[tui] theme = "auto"` and `/theme auto` (switching between `essence-dark` and `essence-light` with zero cold-start `ready_ms` penalty).
- **Live argument editing in the `Ask` modal**: additive `AskQuestion.args` and `Command::Answer.edited_args` wire fields (also accepted by `ka serve` `POST /sessions/{id}/answer`), inline JSON editor (`e`) with live validation in `ka-term`, and fail-closed re-validation in `ka-engine` against `hardstop()`, `protected::reason`, `deny` rules, `TaskContract`, and sandbox policy (applied one-shot without widening persistent `always` rules).
- **Pure-Rust rich readers for `.xlsx`, `.docx`, and `.sqlite`/`.sqlite3`/`.db`**: `read` semantically extracts multi-sheet OOXML workbooks (`sharedStrings`, `inlineStr`, formulas, sparse columns), Word documents (headings, paragraphs, lists, tables, footnotes/endnotes), and SQLite 3 databases (read-only binary header + B-tree traversal of `sqlite_schema` DDL, row counts, and up to 5 sample rows with `<blob N bytes>` redaction — zero SQL execution, zero new dependencies, 16 MiB OOXML decompression cap, `offset`/`limit` and `spill://` support, never minted into the edit ledger).
- **Multi-platform signed CI releases**: tagged releases now build, smoke-check, sign (`KA_SIGNING_KEY`), and publish `x86_64-unknown-linux-musl`, `aarch64-unknown-linux-musl`, `aarch64-apple-darwin`, `x86_64-apple-darwin`, and `x86_64-pc-windows-msvc` artifacts atomically.

### Fixed
- **`ka --version` names the commit it was built from**: the build script now follows `.git/refs`, so a new commit on the same branch reaches the next build — it watched `.git/HEAD` alone, which a commit does not touch. The package version and `KA_PUBKEY` are declared inputs of the stamp too.
- **Dependencies**: `Cargo.lock` no longer pins the yanked `serde 1.0.229` (now 1.0.230).

## 0.15.2 — 2026-12-18

### Fixed
- **`cargo install ka-harness` compiles**: the `/changelog` pager embedded the workspace `CHANGELOG.md` from outside `ka-term`, and a crate package carries no such file. A build script stages it now; a crate-package build shows a pointer to the repository's changelog instead.

## 0.15.1 — 2026-12-17

### Fixed
- The `v0.15.0` tag's CI went red before the release finished, so no 0.15.0 artifact was published. The cross-platform job had just started running the workspace unit tests on Windows and macOS; Windows surfaced 77 failures, all fixed below. Two tests used unix-only APIs without a platform gate, the sandboxed MCP launch test trusted bwrap's presence instead of probing a launch, and a fresh CI `HOME` exposed a real sandbox bug: the default writable entries (`~/.local/state`, `~/.cache`, or their `XDG_*` homes) were offered even when absent, and bwrap refuses a missing bind source (`Can't find source path`) — every sandboxed command failed on such a host. Defaults that do not exist are now dropped, never fatal.
- **Windows, canonical paths**: `ka_engine::canonicalize` drops the `\\?\` verbatim prefix everywhere ka keeps a canonical path — it lost its backslashes as a shell word (hooks), rejected `/` and `.` with "os error 123" (snapshot store, LSP edits) and never equalled the plain spelling (trust entries). A Windows drive path reads `file:///C:/…` as an LSP URI (it was percent-encoded, and every workspace edit was refused), the snapshot store directory name escapes `\` and `:`, `~` and user-path rules resolve against `USERPROFILE` when `HOME` is unset, and short (`RUNNER~1`) and long spellings of one directory read as the same path for trust entries and the persistent shell's cwd.
- **Paths behind a symlink**: the bwrap proxy-bridge directory is canonicalized (bwrap creates its mount point without following links, so a symlinked `TMPDIR` — macOS' `/var` → `/private/var` — failed every domain-restricted launch with `Can't mkdir …`), and mid-turn discovery of subtree `AGENTS.md` and path-scoped rules compares a touched path against the project root and cwd under one spelling.
- **Checkpoints restore the exact snapshotted bytes** whatever the user's `core.autocrlf` converts on checkout.
- **Checkpoints taken in parallel** (several sessions in one process, `race`) no longer collide on the temporary index: it is named by count, not by the clock, so a coarse clock on macOS/Windows made the second snapshot fail with git's "Another git process seems to be running" — or, worse, commit the first one's tree. Checkpoint errors carry git's own last stderr line, and a refused sandbox launch (`bwrap`, `sandbox-exec`) surfaces the launcher's message instead of "(no exit status)" alone.
- **Persistent shell** reads its cwd through `pwd -W` (MSYS native spelling) with a POSIX fallback, and its environment diff is case-insensitive on Windows (it tried to `unset` `SystemRoot`). Worktree status and list report native path spellings instead of git's forward slashes.
- **Tests** are portable across the matrix: Unix-only semantics (process-group kills, `/proc`, permission bits, symlinks) are gated, temp paths are shell-quoted in commands, paths compare separator- and spelling-agnostically, and timing guards tolerate Windows' slower loopback refusal and warm-cache scans.

## 0.15.0 — 2026-12-17

### Features — WP-12 parity
- **Multi-root workspaces**: repeatable `--add-dir <path>` and `[workspace] extra_dirs` are authorized roots respected by `read`/`edit`/`write`/`glob`/`grep`/`code_map`, taint checks, and the `ka-sandbox` write allowlist; omitted path searches scan cwd plus extra roots.
- **Persistent shell state & optional PTY**: `[shell] persistent = true` preserves final cwd (bounded to workspace roots) and exported env across consecutive `bash` calls via marker files (timeouts stay clean, no daemon); `bash` accepts `pty: true` using the Unix `script` CLI inside the sandbox with bounded/spilled output and ANSI stripping.
- **Structural AST hands**: `ast_grep` (Read) and `ast_edit` (Write) delegate to external `ast-grep`/`sg` (configurable via `[tools.ast] binary`, instructive error when absent); `ast_edit` dry-runs JSON discovery, enforces `protected::reason` + task contract + `/undo` snapshots on every affected file before `--update-all`, and both hands are feature-gated (`tool:ast_grep`/`tool:ast_edit`) and off in `--safe-mode`.
- **First-class `worktree` hand**: `list`/`enter`/`exit`/`status` manage `.ka/worktrees/<name>` on `ka/<name>` (respecting `[worktree] base_ref = "head"|"fresh"`), switch the session cwd, record `x.ka.worktree`, clean up clean exits or preserve dirty/kept trees with a merge hint, and stay off in `--safe-mode`.
- **`ka anonymize <session> [-o <out>] [--map <map.json>]`**: deterministic shareable redaction of workspace/home paths, secrets, emails, non-loopback IPs, private git remotes/URLs and custom domains (public docs/crates domains preserved), keeping strand structure and `ka audit` compatibility; `--map` writes the reversible token map.

### Security — sandbox containment hardening
- **Review follow-ups**: `ast_grep`/`ast_edit` run `ast-grep` through the session sandbox on the core environment — never on ka's own environment, so the parent's API keys stay out of the tool subprocess, and a timeout sweeps the whole process group — and no longer resolve the bare `sg` name from PATH (on Debian-family hosts that is shadow-utils' setuid `newgrp`). Explicit `[[rules]]` denies outrank the unbypassable asks in the voice gate and the `code` router: a deny rule denies a hardstop-class call outright instead of letting an "allow" answer run it. `ka anonymize --map` writes the reversible token map owner-only (0600). A project approved with nothing to pin stays trusted only until pinnable `.ka/` content appears — it reads as drift and asks again (a legacy path-only trust entry over a repository that ships `.ka/ka.toml`, hooks, skills, agents or rules included). Reading a crafted PDF whose `/ObjStm` carries a huge `/N` no longer aborts the process (the allocation was sized from that untrusted value; `read` never asks). Under the `fs` sandbox a persistent shell never replays credential-bearing variable names (`*_KEY`, `*_TOKEN`, …) captured under another policy.
- **bwrap domain proxy isolation**: a domain-restricted policy (`[sandbox] net_allow_domains` / `net_deny_domains`) no longer emits `--share-net`, which undid `--unshare-all` and let any child ignoring `HTTP_PROXY` (`curl --noproxy '*'`, raw sockets, `dig`) bypass the domain filter and reach host loopback services such as `ka serve`'s control port. The child now stays in an unshared network namespace and reaches the proxy through a sandbox-internal bridge (`ka ka-sandbox-proxy-bridge`, the sandbox init) that relays a namespace-local `127.0.0.1:<port>` to the host proxy over a unix socket in a private 0700 directory mounted read-only into the sandbox — raw TCP, UDP/DNS and `--noproxy` all fail with "network unreachable" or "connection refused". The proxy serves the unix transport with the same filter, rebinding guard and control-plane refusal.
- **`protect_git_internals` covers the whole git plumbing** on every backend: worktree/submodule pointer FILES and the git dirs they name, `commondir`, `config.worktree`, `info`, submodule git dirs and linked worktrees, a missing `hooks`/`config`/`config.worktree` created so exists()-gated overlays can cover them, and every ancestor repository between a writable root and the cwd. Landlock fails closed on a `.git` pointer file or symlink too. `GIT_DIR`, `GIT_WORK_TREE`, `GIT_COMMON_DIR`, `GIT_CONFIG_*`, `GIT_SSH_COMMAND`, `GIT_SSH`, `GIT_EXEC_PATH` and `GIT_TEMPLATE_DIR` are stripped from sandboxed children while the protection is on.
- **Environment hygiene**: credential-bearing variables (`*_KEY`, `*_TOKEN`, `*_SECRET`, `*_PASSWORD`, `*_CREDENTIAL*`, `KA_SERVE_TOKEN`) are never offered as expansion grants, never ride an env pass-through, and are stripped (`env -u`, names only) from children of env-inheriting backends (firejail, seatbelt); the seatbelt profile denies reads of `~/.ssh`, `~/.aws`, `~/.gnupg`, `~/.kube`, `~/.config/ka` and ka's MCP token directory unless the allowlist explicitly covers one.
- **Landlock honesty**: the ruleset status returned by `restrict_self()` is checked — a ruleset that enforced nothing refuses to run; a requested network denial the kernel cannot deliver (ABI < 4, Linux < 6.7) is logged as a downgrade for a plain fs policy and refused for a domain-scoped one; `caps()` no longer pretends landlock denies network there. `Scope::Signal` and `Scope::AbstractUnixSocket` are requested (Linux ≥ 6.12): sandboxed children cannot signal processes outside the sandbox or connect to abstract unix sockets opened outside it.
- **Firejail** passes `--net=none` whenever the policy denies network (a fresh namespace whose loopback is not the host's), keeping the loopback only when a domain policy needs the proxy.
- **Proxy locality table**: RFC 8215 local-use NAT64 `64:ff9b:1::/48` and deprecated site-local `fec0::/10` are classified local (the web hand's SSRF table gains site-local parity).
- **`monitor`** passes `KA_CONTROL_PORTS` to its children (bash and `external_agent` parity), so nested proxies refuse the control plane.
- **`external_agent`**: the optional `cwd` must stay inside the project root (traversal, absolute paths and symlink escapes are refused before anything is spawned), and `allow_permissions = true` no longer approves blindly — a tool call that trips a hardstop, writes a protected path or reads a sensitive one is refused and the refusal is reported to the model with its reason.

### Fixed
- **`ka board`**: Enter on a live session with no `serve_url` is refused instead of spawning a second writer on the same strand file (strands are single-writer with no cross-process lock; the board stays up and says why — observe via `ka serve` + `ka attach`, or resume once the process exits), and the live marker's turn/cost counters reset when a session switches strands (`/session`, `/fork`, `/transfer`) instead of carrying the previous strand's totals.
- **`ka export`** (`claude`, `codex`, `pi`, and the new `opencode` format) writes the strand's active logical view: rewound turns, digest-collapsed history, dropped messages and pre-edit originals no longer leak, and the digest summary in effect leads the export. `ka import-session` records its provenance as an `x.ka.import_meta` record instead of a synthetic `[imported session]` user message, so the session title, `ka receipt` and `ka audit` read the conversation.
- **Telemetry**: OTLP exports retry twice on 429/5xx/network errors, saturated delivery keeps spans buffered instead of dropping them (bounded, warned past the cap), the local `file` sink writes from its own thread so it never blocks the turn loop, the TUI builds its exporter quiet so a warning never reaches a raw-mode terminal, compactions (`DigestStarted`/`DigestFinished`) and asks emit `ka.digest`/`ka.ask` spans, and a W3C `TRACEPARENT` environment value parents every session span under the inbound trace.

### Fixed — review follow-ups
- An `always` answer (permission or sandbox grant) or `ka import --project` extends `.ka/ka.toml` and re-pins the trust entry, so ka's own writes no longer read as drift on the next start. Auto-poke counts `in_progress` todo items, not only `pending` ones. Headless `ka race` and `ka replay` answer asks through the shared deny helper instead of a positional index, and `no` is matched as a whole word when a deny option is read off the labels, so a server-authored MCP enum value (`notify`) is never taken for a refusal.

## 0.14.1 — 2026-12-13

### Fixed
- The `v0.14.0` tag's `cross-platform` job went red before the release finished: three new sandbox tests pinned unix-path backend behavior (Firejail argv ordering, Seatbelt `.git`-deny profiles) without a platform gate and ran on Windows, and the macOS-only wrap test moved its temp root into the policy and then borrowed it (E0382 on macOS). Tests are gated to their backends' platforms and the move is fixed; no runtime change on any platform. First published 0.14 build.

## 0.14.0 — 2026-12-13

### Features
- **MCP 2026-07-28 stateless transport + SEP-2322 MRTR** and **ACP v2 external-agent delegate** (`external_agent` hand): talk to MCP servers in stateless mode with multi-round tool results, and delegate turns to external ACP coding agents through the same sandbox wrap as bash.
- **`ka board` supervision cockpit**: daemon-free multi-session board with live presence markers, one-keystroke session open, and real strand-id migration from engine events.
- **Two-phase tool-intent WAL + crash-safe restore**: every admitted call records a fsynced `x.ka.tool_intent` before execution; `ka --restore` replays idempotent intents automatically and pauses with a tool-naming warning for non-idempotent ones — the turn's user prompt is persisted before the first tool runs, so real mid-tool crashes restore correctly.
- **Calibrated decision-model layer** (`[classifier]`, `soft_deny` / `hard_deny`): typed risk classification for web and clearance decisions with fail-closed behavior when the classifier model is unavailable.
- **Per-model tool-dialect adaptation** with repair telemetry, `strict_tools` support (schemas are normalized to OpenAI strict form per tool; unnormalizable ones ride strict-less instead of sending invalid requests).
- **Deterministic verification freshness & done-claim honesty guard**: contract `verify` overrides drive verify-run classification, `code`/`external_agent` mutations invalidate freshness, and an unwinnable `require_fresh_pass` warns once instead of burning retries.
- **`max_active_tokens` cap and `/calls` auxiliary call ledger**; local-model small-context survival posture (`posture = "local"`).
- **Spec-contract gate** (`[spec]`, `/contract`, `--contract`): task contracts with segment-aware `allowed_paths` globs (`*` stays within one path segment, `**` spans).
- **Zero-SDK OpenTelemetry gen_ai JSON trace exporter** (OTLP over HTTP, `include_content` redacted at assembly), structured **Change Receipts** (`ka receipt`, `/receipt` off the TUI loop), **harness-tax auditor** (`ka audit`, `/tax`), and the side-by-side **`/diff` dock** with diff-budget guardrails.
- **Structural code map hand** (`code_map`, `ka map`), **bidirectional session hopping** (pi/opencode/claude/codex import/export + OSC 7577 resume), **declarative skill evals with `skills.lock` integrity pinning** (symlinks hashed, lockfile written atomically), the **harness-tax auditor**, a **batch config-isolated rule test runner** (`ka rules test`), and data-driven shell output compaction.
- **`ka doctor --decay`** with local `metrics.jsonl` (5 MiB rotation) and ratchet metadata.

### Reliability & Security
- Sandbox hardening: sensitive reads now cover bare `/proc` and the credential parent directories (`~/.aws`, `~/.kube`, `~/.docker`, `~/.cargo`, `~/.gnupg` plus env overrides); `NO_PROXY` drops its loopback exemption while control-plane ports are registered; `protect_git_internals` is enforced on every backend — Seatbelt deny rules (including cwd-derived roots under ancestor allowlists), Firejail read-only marks, Landlock fails closed on workspaces with `.git`, bwrap creates a missing `.git/hooks`; taint-aware egress survives code-routed bash (`secret_redacted` reaches the router); `external_agent` cannot bypass `[sandbox]`.
- Config: `Config::overlay_checked` re-validates merged layers everywhere, so cross-layer threshold inversions (e.g. `hard_deny_threshold < soft_deny_threshold`) fail loudly at startup instead of silently disabling `SoftDeny`; the rules test runner honors hook `timeout_secs` (kill on expiry, concurrent pipe drain) and consults protected-path read rules.
- WAL/strands: `delegate` intents are no longer marked idempotent (mutating subagents pause for confirmation after a crash); digest re-emission keeps replayed history aligned; pi imports keep non-message nodes so `parentId` chains survive; opencode string tool results map to proper `StoredResult`s and unreadable transcripts error instead of yielding empty strands.
- TUI: OSC 7577 session ids are allowlisted and shell-quoted (no injection from untrusted strand headers); `/receipt` no longer blocks the UI loop and targets the active session.
- Secrets: OTel `gen_ai` content is redacted at assembly (secrets split across SSE deltas no longer leak), `CallOutput` excerpts are redacted, and the telemetry file is created `0600`.
- `ka mcp call` reports unanswered MRTR elicitations as errors; JSON-RPC `"error": null` success responses are accepted from external ACP agents; the unified-patch parser tracks hunk line counts so literal `---`/`+++` lines inside a hunk can neither split files nor hide them from the protected-path/contract gates.

## 0.13.0 — 2026-12-09

### Features
- **Minimal posture** (`posture = "minimal"` or `--posture minimal`): lean frontier-model setup with core hands only (`read`, `edit`, `write`, `bash`, `glob`, `grep`, `context`), model-facing resource meter, append-only model context hand, overflow-only compaction, zero auto-pokes, and CLI-mode MCP discovery; any explicit config key overrides the posture default.
- **Model-facing `context` hand** (`[context] model_edit = true`): lets the model `inspect`, `drop`, or `replace` stale messages in its own working memory with automatic tool-call/result pair preservation, append-only `Record::ContextEdit` persistence (user prompts never rewritten), and automatic rollback if the provider rejects an edited history.
- **Model-facing resource meter** (`[context] model_meter = true`): appends a wire-only one-line meter (`step | ctx | cache | cost | elapsed`) to model-facing step boundaries without mutating persisted strand records or invalidating prompt caches.
- **Zero-schema CLI MCP mode** (`[tools.mcp] discovery = "cli"`): skips startup server spawns and tool-schema injection, exposing `ka mcp tools <server> [tool]` and `ka mcp call <server> <tool> '<json>'` over bash under the session's MCP admission policy.
- **Git workdir snapshots** (`[snapshots] mode = "git"`): takes asynchronous per-turn snapshots of the working tree in a private git store borrowing `.git/objects` via `objects/info/alternates` (never touching the project's `.git/`), so `/undo` and `ka undo` revert `bash` mutations alongside `edit`/`write`; includes mandatory pre-undo parking and `ka gc` reclamation of abandoned stores.
- **Essence themes**: recalibrated the default TUI palette to `essence-dark` (`default` alias) and added built-in `essence-light` selectable via `/theme` or `[tui] theme` with no external theme file.
- **Bash call descriptions**: optional `description` argument on `bash` surfaces as the collapsed transcript header and supplemental ask detail alongside the verbatim command; `todo` prompt instructions now emit only when the `todo` hand is offered.

### Reliability & Security
- Provider safety-classifier refusals (`refusal` / `content_filter`) now fail non-retryably across Anthropic, OpenAI Chat, and OpenAI Responses wires, stop the turn without failover, and never keep partial refused text.
- Self-healing history recovery automatically strips rejected image attachments and foreign reasoning blocks, repairs unpaired tool-call/result records, fails fast on loopback `ECONNREFUSED`, and retries empty opening replies cleanly.
- Hardened session MCP child-env admission across sandboxed backends (bwrap/landlock) via per-voice admission slots and an in-sandbox prelude, fixed in-turn overflow digest `record_ids` truncation, and hardened loopback test fixtures and contract suites.

## 0.12.2 — 2026-11-27

### Security
- Every child voice inherits the parent's whole posture. `[[rules]]` now reach pathfinder and `/tan` jobs, and the tool-call hooks (`pre_tool_use` / `post_tool_use`) reach every child — pathfinder, delegate agents, `/tan` jobs, team members — plus the calls a `code` script routes. Before, a model could route a blocked read through a child that had forgotten the policy. Turn-, prompt- and session-scoped hooks stay with the parent, and a `/sandbox` change now reaches children spawned afterwards.

## 0.12.1 — 2026-11-27

### Fixed
- The new `cross-platform` CI job is green on macOS and Windows: the sandbox wrap tests recognise the seatbelt backend, the env-grant assertion follows `caps().env_cleared`, and the POSIX-path assertions stay on Unix. No runtime change; the 0.12.0 tag's CI stopped before the release job, so this is the first published 0.12 build.

## 0.12.0 — 2026-11-27

### Security
- Read-only auto-allow fails closed on any env-assignment prefix (an `env -u X PATH=…` flag value no longer hides the assignment), quoted redirect targets are scanned, `timeout -- 5 <cmd>` keeps its command, and a downloader piped through intermediate filters (`curl … | tail … | sh`) still hardstops.
- Protected paths resolve symlinks component by component — including dangling links and `..` across a link; `ka mcp-serve` refuses `~/` arguments and hands the tool the verified path.
- `web_fetch` re-validates every redirect hop and pins the connection to the validated addresses with the system proxy disabled; the updater applies the HTTPS rule to redirects and rejects userinfo loopback look-alikes.
- The sandbox proxy's 120 s idle timeout is measured across both directions, so a long download is no longer cut.
- The `ka action` workflow template skips fork PRs (they have no secrets) and keeps the job token out of the agent's checkout (`persist-credentials: false`).
- The landlock `/dev` surface drops `/dev/shm`; add it to `[sandbox] allow_write` when a workload needs shared memory.

### Fixed
- `ka queue` sends `Content-Type: application/json` (the server requires it), and `ka attach` opens the newest session now that ids are hex.
- `ka rules check` reports the actually-matching rule under first-match-wins.
- Delegated children answer inherited `ask` rules with the deny option instead of hanging until the 10-minute cap; the child sandbox follows a strand-restored override.
- A PDF that exhausts the extraction budget is reported instead of silently truncated; monitor buffers announce the cap on exact-fill chunks; MCP responses over the size cap fail the waiting request instead of timing it out.
- Strands refuse records over the 64 MiB line cap instead of writing a session that never opens again; Windows opens strands with write access again; the index no longer forces persistent WAL.
- Config imports keep scope-less deny/ask rules, and import size caps ride the read (`/dev/zero` cannot OOM).
- `ka update` no longer fails without `HOME` for an unused state directory.
- The new `cross-platform` CI job compiles on Windows (`exec()` is gated behind `#[cfg(unix)]`).

### Changed
- `[[rules]]` evaluation is true first-match-wins (README already said so): a trailing allow that was previously shadowed can now match. Review rules that relied on "the first rule naming the tool".

## 0.11.0 — 2026-11-25

### TUI
- A compact layout for small terminals, so `ka` works from a phone through a remote client. Below 18 rows the two rows of air go and the composer is a bare input line instead of a box; below 56 columns the transcript loses its side air, its text inset and its scrollbar column, the composer's placeholder loses its preamble, and overlays span the frame. At 46x14 the transcript goes from 5 to 7 of 14 rows to 11, and a popup gives nine command rows above the input line instead of a second box touching the composer. Frames at 80 columns by 24 rows and up are unchanged.
- Colour follows the terminal: 24-bit where it announces it, xterm's 256 where the terminal names 256 colours, the sixteen ANSI colours otherwise, with every colour fitted to the nearest one the terminal shows (judged in OKLab). At sixteen colours anything darker than mid-gray becomes the terminal's black, so tinted surfaces never land on a primary. Text contrast at 256 colours stays within a few percent of 24-bit.
- Help descriptions wrap under their key column instead of being cut at 44 characters, and its more-below marker takes the window's last row, so a short box cannot drop it. The mode picker drops its descriptions whole on a narrow frame.

## 0.10.2 — 2026-11-24

### Performance
- Starting `ka` no longer waits on the spill directory. The cleanup of old job output ran on the engine's starting thread and statted every file, so a start cost one call per spill file ever kept, about 1,800 a day on a busy machine. It now runs in the background, at most once a day per machine. With 9,000 spill files a headless turn takes 22.9 ms of CPU instead of 48.0 ms.
- A turn's records reach the session file in one write and one sync instead of one sync per record. A headless turn with four tool calls takes 33.5 ms instead of 64.5 ms, and a 200 KB write tool call 40.9 ms instead of 68.4 ms.
- The model catalog is built from the parsed table instead of being printed back to TOML and parsed again. The TUI's first frame comes 10 ms sooner, a headless turn takes 8 ms less CPU, and the binary is 4 KB smaller.
- The side question asks git for the branch alone instead of also running a status walk it throws away.

### Fixed
- `--offline` switches off local endpoint discovery in the TUI, as its help text says. The TUI used to probe the local model ports before its first frame anyway.

## 0.10.1 — 2026-11-24

### Fixed
- Thirteen commands the TUI runs itself were refused as unknown when typed, so `/image <path>` could not attach an image and `/theme`, `/features`, `/changelog`, `/copy`, `/find`, `/search`, `/style`, `/sandbox`, `/queue`, `/retry`, `/focus` and `/clip` did nothing. The new refusal of unknown slash commands ran ahead of their handlers.
- "Did you mean" after an unknown command names the true nearest command. The distance behind it undercounted every path through the first typed character, so `/x` was blamed on `/sandbox`.
- Doc pagers (changelog, hooks, permissions, doctor, debug, task detail) reach their last page when a row wraps. The changelog stopped 164 rows short of its end at 80 columns.

## 0.10.0 — 2026-11-24

### TUI
- Click a past user prompt (capture mouse mode) for a rewind popup: `⏎` runs the highlighted row · `r` rewind there · `e` rewind & edit · `f` fork from there (the same actions as the double-esc menu and `/tree`; `/focus` digest rows answer the same way).
- Composer popups (commands, `@` files) list up to 14 rows in a 96-column box instead of 7 in 64, and the mouse wheel moves the highlighted row; the ghost completes the highlighted command, since Enter runs it.
- `@` opens the file list the moment the sigil is typed and re-ranks it on every character with a fuzzy search over the whole path (directories included): `src/ma` finds `src/main.rs`, `tuisnap` finds `src/tui_snapshots.rs`.
- In capture mouse mode the composer hints are buttons for what they name (send, clear, history, commands); on the status line the mode chip opens the mode picker and the model label the model picker.
- While a turn runs, the todo list is pinned above the composer beside the streaming text; the strip button still opens the full list.
- Skills carry their origin root (`.claude`, `.agents`) and the model picker aligns its columns and grows for long ids.
- A frame harness renders 215 TUI scenes at three terminal sizes on every test run.

### Fixed
- Traps: an unknown or partial slash command no longer reaches the model (Enter runs the highlighted one); Escape clears a draft; a modified key never acts as its bare letter inside a modal (Ctrl+R no longer rewinds from the rewind menu, Ctrl+A no longer stages everything in `/git`); a click outside a panel keeps a typed api key, settings edit or save path; Enter on a filter that matches nothing no longer starts a new session.
- Keys: reverse search takes typed characters; Ctrl+C backs out of a modal first, and a second press during a turn quits; history keeps the half-typed draft and holds prompts only; sending returns the view to the tail; the mouse toggle left Ctrl+M (Enter on legacy terminals) for Alt+M; `--ephemeral` no longer prints a resume hint.
- Sizing: modals are sized against the area they are drawn in (rows no longer wrap two columns wide at 80 columns); every list keeps its selection on screen; doc pagers (changelog, hooks, permissions, doctor, debug, task detail) open at the top, page to the end, scroll with the line keys, and keep their markers inside the box.
- The permission ask shows the changed lines of the diff (never the file headers) and all of its options at 80x24.
- The status line drops whole segments instead of cutting the cost or the mode chip.
- Plain mode (the screen-reader view) clears its pane for a modal, wraps its rows, and says a verdict once.
- Slash commands echo as one dim line instead of a full prompt band.
- The 10 s background-task poll printed `▸ background tasks` and its rows into the transcript on every tick (twice at startup on a clean session).
- Transcript click and hover mapping with several prompts: the `/focus` row mapping was applied with `/focus` off, so tool cards in earlier turns answered the wrong click.
- `/update` in-session resume re-exec failed with ENOENT after the binary swap.

### Protocol
- `Event::Inventory.skills` carries `SkillEntry { name, source }` instead of bare names on the NDJSON/RPC stream. Deserialization accepts both shapes; a host that parsed `skills` as strings reads `.name` now.

## 0.8.0 — 2026-11-23

### Batch 5 — customizable TUI
- Themes as data: `[tui] theme` + `/theme` picker (`.ka/themes/*.toml`, user dir; Essence Dark fallback).
- Remappable keybindings: `[keybindings]` action-id → chord table (hard error on unknown action or doubled key); `/help` shows effective bindings.
- Segmented status line: `[tui] status_line = [...]` (model/mode/session/effort/context/cost/tokens/cache/toggles/update).
- Notification tuning: `[tui] notify_on = [...]`, `[tui] notify_unfocused` (focus reporting where the terminal supports it).
- Dynamic terminal title: `[tui] title` (default on).
- `/copy` block picker (copy or write to file) · `/search <text>` transcript search · `/changelog` · `/queue` follow-up queue view · `:emoji:` shortcodes on completion.

### Batch 4 — context surgery & automation
- `/diff` session cumulative diff (Myers, spill-backed) · `/compactfrom [N] [focus]` rewind+summary (also in the Rewind modal) · `ContextEdit` append-only message edits (protocol) · `/btw` side questions · `/goal` with budget and ◎ badge · `/loop [--every Ns]` with ↻ badge · `[context] prewalk` repo brief · `MemoryConsolidate` (MEMORY.md rewrite from inbox, undo-able).

### Batch 3 — sessions & context (cheap)
- Session pins (★) · branch summaries on rewind · `ka gc` · idle recaps · fuzzy session picker · `/shake [thinking|images]` · Ctrl+S draft stash · `/focus` · `/context` hints · `/autocompact N|off`.

### Batch 2 — structural CLI/config
- `--profile` · `--add-dir` · `ka queue` · `ka sandbox` runner · `ka import codex|gemini` (+ honest cursor guidance) · `ka import-session claude|codex` · `ka run --rpc` · `ka session rename|delete|archive|unarchive` · `KA_<KEY>` env layer (`__` = dot) · arrays merge across layers (specific-first).

### Batch 1 — CLI/config quick wins
- `--effort` · `--image` · `--offline` · `--system-prompt` · `--tools`/`--exclude-tools` · `--ignore-user-config` · `--ignore-rules` · `--ephemeral` · `ka run -o/--max-turns/--max-budget-usd/--max-cost/--warn-cost/--max-time` (exit 3 caps) · `ka config set/get/path` · `ka models <query>` · `ka export --jsonl` · `[context] prewalk` · `[prompt] identity_inline` · `[features] allow` · `[history]` · `[[model_pins]]` · `project_doc_fallback_filenames` + `AGENTS.override.md` · `#:schema` sidecar on save.

### Batch 0 — hygiene
- Overlay fix ([lsp]/[debug]) · strict `[tui] mouse`/`[tools.mcp] discovery` enums · doc↔code drift fixes · hermetic serve tests.

### Earlier batches (v0.7.2)
- See `research/ka-harness/` and the GitHub release notes.

### Batch 6 — interactive TUI
- `/vim` (INSERT/NORMAL/VISUAL over the draft, minimal motions/counts/text objects) · `/screen` alt-screen fullscreen with a clean dump to the scrollback on exit · ghost text in the composer (slash/paths, Tab accepts) · `/recap` + automatic recap when focus returns after >5 min · `/plain` screen-reader render · read-only `/hooks` //`/permissions` //`/doctor` panels · jobs/DAP pill in the status line · light Agent Hub in `/tasks` (per-subagent cost when Usage carries it). `/tan` deferred (delegate spawn refactor).

### Batch 7 — cheap session tools
- `checkpoint` hand (git snapshot on demand, restorable) · `cron` hand (session-scoped scheduled prompts; off in safe-mode) · `monitor` hand (detached command with pollable output + kill) · `tool_search` hand (keyword search over MCP catalogs + hands) · `generate_image` hand (gated: provider + key required). Feature toggles: `cron`/`monitor`/`generate_image`. PowerShell tool deferred (Windows not a current target).

### Batch 8 — rich readers & search
- Rich `read` backends: PDF (text extraction) and archive members (ZIP/JAR/APK/WHL + tar/tar.gz, CRC-verified, clear errors on encrypted/corrupt) via `archive_entry`; >32 KiB spills · `[[search]]` keyless duckduckgo and searxng backends with per-site scoping and first-success-wins fallback · TUI: multiple staged images become positional `[Image #N]` chips, `spill://` pointers register in `/spills`, ghost text for `/goal` and `/loop`. DOCX/PPTX/XLSX/EPUB/notebooks/SQLite documented out of scope v1; `code mode` deferred to its own spike cycle (footprint decision pending).

### Batch 9 — permissions
- Named permission profiles with one-level `extends`, activated by `[permissions] profile`; profile rules sort before `[[rules]]` · `ka rules check <command>` dry-runs your rules · `dontAsk` mode denies reviewable asks (hardstops still confirm) · `[permissions] prompt_policy = "deny"` for serve/CI · auto-review extended to write-tier asks (`auto_review_tier = "exec+write"`) · web-result prompt-injection screening (heuristic always, optional fast-role classifier) · `[shell]` env policy (all/core/none + keep/set).

### Batch 10 — extensibility
- Hook events: subagent_start/stop, pre/post model switch, post_compact, permission_request/denied · Hook handler types: HTTP endpoints (same JSON envelope) plus per-hook timeouts and async fire-and-forget · MCP per-server policy: enabled/disabled tool filters, approval modes (ask/auto/writes), per-tool timeouts and output caps · Enriched skills: `disable-model-invocation`, `paths` globs, `max_tokens` body cap, `!`cmd`` dynamic context · Enriched commands: `side` (side-question dispatch) and `shell` preamble · Output styles: `.ka/styles/*.md` + `/style` picker (session-scoped, built-in fallback).

### Batch 10b — MCP protocol & roles
- OAuth for HTTP MCP servers (dynamic client registration RFC 7591, CIMD, local callback, token cache with refresh in the data dir, `bearer_token_env` / `headers_helper` per server) · MCP elicitation routed to ka asks, sampling via the default model, `roots`, and server-initiated notifications applied live (tools/list_changed refreshes catalogs) · `[roles.<name>]` arbitrary roles addressable as `@name` · `[virtual_models.<name>]` round-robin/failover routers · `ka mcp-serve` read-only MCP stdio server (read/glob/grep/sessions_search/session_info; bash deliberately excluded).

### Batch 11 — models
- ka-passport (new opt-in crate + `passport` cargo feature): TokenSource trait per the ratified design stub, Claude Pro/Max OAuth (PKCE, loopback callback, keyring service `ka-passport`, proactive refresh) exposed as a claude-plan vendor (anthropic wire + oauth beta header) · Curated community providers: perplexity, nebius, sambanova, upstage · `[model] service_tier` passthrough on all three wires · Idle cache warming (`[context] cache_warming = "idle"`, ≥$0.05 turns) · `ka models --update` runtime catalog overlay from models.dev.

## 0.9.0 — 2026-11-23

### Batch 13 — deferred items (part 1)
- **Code mode** (`code` cargo feature + runtime toggle `tool:code`) — the model writes a JavaScript script that orchestrates ka tools and only the final result returns to the model: `ka.tools.call(name, argsJson)` routes every call through the full clearance gate (asks resolve to a denied-with-instruction error — pre-approve via rules/`[permissions] allow` and re-run), `ka.models.classify(text, labels)` rides the fast role; fresh QuickJS runtime per invocation (rquickjs 0.14, chosen over Boa by measured musl footprint: ~1.2 MB net vs a 9.5 MB binary alone), `[code] timeout_ms` (10 s) + `memory_mb` (16) limits, interrupt handler + tokio timeout belt, no fs/net/stdio bindings (fail-closed); default binary unchanged (7.25 MB, feature off).
- **`/tan <question>`** — tangential background question on a read-only child session: the answer arrives as a `tan · …` note while the conversation continues (never a turn); `/tan` lists live jobs, `/tan cancel [id]` cancels; `tan:N` status pill; delegate's background path refactored into a shared `arm_background` spawn (delegate semantics unchanged); off in safe-mode.
- **Agent teams (EXT-12)** — `team` hand over persistent named member sessions (star topology, parent routes): `team_spawn`/`team_send`/`team_status`/`team_read`/`team_dismiss`; members are full engines with their own strands (`<parent>/team/<name>` in `ka sessions`), multi-turn context accumulates per member, every turn lands as a `team · <name>` note, rows in `/tasks`; leaf posture (no delegate/mcp/hooks in members, asks auto-deny), `[delegate] team_max` (default 8, 0 disables), off in safe-mode.

### Batch 12 — automation & git
- `ka action init [--force]` — vendored GitHub workflow (manual dispatch + `ka` label on PRs, SHA-pinned checkout, release install with sha256 verify, readonly run posting a PR comment; only `KA_MODEL`/`KA_*_API_KEY` secrets) · `ka schedule add|list|remove [--install]` — crontab lines with a `# ka-schedule` marker (prints by default; escaped for cron+shell) · `ka recipe <name> [--var K=V] [--dry-run]` — strict `.ka/recipes/*.toml` (vars + steps) run as sequential prompts in one session · `ka worktree add|list|remove [--delete-branch]` · `ka init [--no-import]` merges cursor/copilot rule files into the generated AGENTS.md as marked sections · `[git] commit_role` (role-generated commit subject from the staged diff + turn, silent fallback) and `[git] trailers` · `/pr <ref> [fix]` — gh-based PR review preset (positioned comments, strict findings; fix mode implements and pushes, never force/rebase) · `/git` staging/commit panel (porcelain list, per-file diff, stage/commit; push/force/rebase/hard-reset deliberately absent).

### Batch 9b — sandbox network & platforms
- `[sandbox] net_allow_domains` / `net_deny_domains` — loopback HTTP/CONNECT proxy injected into sandboxed bash children: domain filter (wildcards, deny-first, IP literals explicit), single pinned resolution per host, private/loopback targets refused unless allowlisted (anti-DNS-rebinding), unix-socket targets always refused · enforcement covers proxy-honoring clients; landlock confines raw TCP to the proxy port; proxy env rides the backend (`--setenv`/`--env`/trampoline) · missing full-net grants under restricted policies · macOS seatbelt backend (`sandbox-exec -p`, profile generated by a pure tested function, deny-first SBPL, enumerated `/dev` parity with landlock) in the detection chain · Windows: no backend, `mode "fs"` fails closed with a platform-named error.
