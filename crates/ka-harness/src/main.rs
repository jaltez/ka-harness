//! The `ka` binary. Phase 1 surface: `ka run` (headless turn — final
//! answer to stdout by default, `--print ndjson`/`stream-json` for
//! event streams), `ka models` (catalog + local discovery), `ka config
//! {schema,print}`. The TUI arrives in Phase 3.

use clap::{CommandFactory, Parser, Subcommand};
use ka_dialect::Catalog;
use ka_engine::config::{Config, ShellEnvMode};
use ka_engine::spawn_full;
use ka_protocol::{Command, Event, Stop, to_line};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

#[derive(Parser)]
#[command(
    name = "ka",
    version = env!("KA_VERSION"),
    about = "ka — model-agnostic, low-footprint coding agent"
)]
struct Cli {
    #[command(subcommand)]
    command: Option<CliCommand>,

    /// Continue the newest strand (with the terminal's waypoint preferred)
    #[arg(short = 'c', long)]
    continue_latest: bool,
    /// Resume a session by id (prefix ok) or strand file path
    #[arg(long, value_name = "ID")]
    session: Option<String>,
    /// Model selector override (vendor/model@effort)
    #[arg(long)]
    model: Option<String>,
    /// Permission mode override (ask|accept_edits|allow|readonly)
    #[arg(long)]
    mode: Option<String>,
    /// Disable features at startup, comma-separated or repeatable:
    /// agents|skills|mcp|hooks|web|lsp|debug, or one item as
    /// mcp:<server>, skill:<name>, tool:<name>, agent:<name>
    #[arg(long, value_delimiter = ',')]
    disable: Vec<ka_protocol::FeatureSpec>,
    /// Re-enable over a `[features]` disable (same grammar)
    #[arg(long, value_delimiter = ',')]
    enable: Vec<ka_protocol::FeatureSpec>,
    /// Sandbox mode override (off|fs)
    #[arg(long, value_parser = ["off", "fs"])]
    sandbox: Option<String>,
    /// Extra strict-TOML config layer (repeatable)
    #[arg(long = "config")]
    configs: Vec<std::path::PathBuf>,
    /// Extra dialect catalog overlay (strict TOML, repeatable)
    #[arg(long = "dialects")]
    dialects: Vec<std::path::PathBuf>,
    /// Skip local-endpoint discovery probes
    #[arg(long)]
    no_discovery: bool,
    /// Trust the project root (nearest .git ancestor) without asking:
    /// its instructions, MEMORY.md, .env, .ka/ config, skills and hooks
    /// load, and the decision is stored
    #[arg(long)]
    trust: bool,
    /// Resume and RE-SEND the prompt of the last interrupted turn
    /// (crash recovery: `ka --restore` picks up where the aborted
    /// turn stopped, re-asking the question that never got answered)
    #[arg(long)]
    restore: bool,
    /// Disable all customizations (AGENTS.md, MEMORY.md, skills,
    /// agents, commands, hooks, MCP, LSP) keeping built-ins, config,
    /// and auth
    #[arg(long)]
    safe_mode: bool,
    /// Run one prompt before the TUI opens, landed in the session
    /// (`ka -i "fix the tests"` — the TUI resumes on that strand)
    #[arg(short = 'i', long = "interactive-prompt", value_name = "PROMPT")]
    interactive_prompt: Option<String>,
    /// Reasoning-effort override (off|low|medium|high|max)
    #[arg(long)]
    effort: Option<String>,
    /// Attach an image to the initial prompt (repeatable, png/jpg/webp/gif,
    /// 5 MB cap each; needs `-i` for the TUI or a `ka run` prompt)
    #[arg(long, value_name = "PATH")]
    image: Vec<PathBuf>,
    /// Hermetic run: no local discovery, no update check, no web tools,
    /// no telemetry-adjacent traffic — nothing but the model call
    #[arg(long)]
    offline: bool,
    /// Replace ka's built-in identity sentence with this text for the
    /// session (config `[prompt] identity_file` still wins)
    #[arg(long)]
    system_prompt: Option<String>,
    /// Positive tool allowlist for the session, comma-separated hand
    /// names (read, edit, bash, ...): everything else is hidden from the
    /// model and rejected at admit time
    #[arg(long, value_delimiter = ',')]
    tools: Vec<String>,
    /// Tools to disable for the session, comma-separated hand names
    /// (same as `--disable tool:<name>`)
    #[arg(long, value_delimiter = ',')]
    exclude_tools: Vec<String>,
    /// Skip the user config layer (~/.config/ka/ka.toml) for this run
    #[arg(long)]
    ignore_user_config: bool,
    /// Ignore permission rules for this run: `[[rules]]` tables and the
    /// `.ka/rules/*.md` conventions (hardstops still apply)
    #[arg(long)]
    ignore_rules: bool,
    /// Leave no persistent trace: strands, spills and snapshots go to a
    /// temp data dir removed at exit (TUI and `ka run` only)
    #[arg(long)]
    ephemeral: bool,
    /// Load a profile layer on top of the user config
    /// (~/.config/ka/profiles/<name>.toml; missing file is a hard error)
    #[arg(long)]
    profile: Option<String>,
    /// Harness scaffolding posture: standard (default) | minimal | local
    #[arg(long)]
    posture: Option<String>,
    /// Add an additional authorized workspace root (repeatable; also
    /// joins the sandbox write allowlist; .ka config and trust are not
    /// extended)
    #[arg(long = "add-dir", value_name = "DIR")]
    add_dirs: Vec<PathBuf>,
    /// Brief the model with a cheap repo prewalk before the first turn
    /// (same as `[context] prewalk = true`)
    #[arg(long)]
    prewalk: bool,
    /// Load and enforce a task contract file (.toml or .md) for this session
    #[arg(long, value_name = "PATH")]
    contract: Option<PathBuf>,
}

/// The Run variant carries the whole headless flag surface and dwarfs
/// the other arms; the enum lives on the stack once per process, so
/// boxing fields to shrink the discriminant buys nothing real.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand, Clone)]
enum CliCommand {
    /// Run one headless turn; prints the final answer (see --print)
    Run {
        /// Prompt text (omitted: read from stdin)
        prompt: Option<String>,
        /// Model selector override (vendor/model[@effort])
        #[arg(long)]
        model: Option<String>,
        /// Permission mode override (ask|accept_edits|allow|readonly)
        #[arg(long)]
        mode: Option<String>,
        /// Disable features for this run, comma-separated or repeatable
        /// (agents|skills|mcp|hooks|web|lsp|debug, mcp:<server>,
        /// skill:<name>, tool:<name>, agent:<name>)
        #[arg(long, value_delimiter = ',')]
        disable: Vec<ka_protocol::FeatureSpec>,
        /// Re-enable over a `[features]` disable (same grammar)
        #[arg(long, value_delimiter = ',')]
        enable: Vec<ka_protocol::FeatureSpec>,
        /// Sandbox mode override (off|fs)
        #[arg(long, value_parser = ["off", "fs"])]
        sandbox: Option<String>,
        /// Extra strict-TOML config layer (repeatable, highest file wins)
        #[arg(long = "config")]
        configs: Vec<PathBuf>,
        /// Extra dialect catalog overlay (strict TOML, repeatable)
        #[arg(long = "dialects")]
        dialects: Vec<PathBuf>,
        /// Skip local-endpoint discovery probes
        #[arg(long)]
        no_discovery: bool,
        /// Continue the newest strand for this directory
        #[arg(short = 'c', long)]
        continue_latest: bool,
        /// Resume a session by id (prefix ok) or file path
        #[arg(long, value_name = "ID")]
        session: Option<String>,
        /// Resume and RE-SEND the prompt of the last interrupted turn
        #[arg(long)]
        restore: bool,
        /// Trust the project root's .ka/ka.toml (nearest .git ancestor;
        /// stores the decision)
        #[arg(long)]
        trust: bool,
        /// JSON-schema file the reply must satisfy (structured output)
        #[arg(long, value_name = "PATH")]
        schema: Option<PathBuf>,
        /// Output format: text (final answer only, default), ndjson
        /// (ka event stream), or stream-json (Claude-Code-shaped NDJSON)
        #[arg(long, default_value = "text", value_parser = ["text", "ndjson", "stream-json"])]
        print: String,
        /// Wrap the prompt as a read-only code review of the current
        /// changes (like the TUI's /review)
        #[arg(long)]
        review: bool,
        /// Bidirectional RPC over stdio: read Command JSONL from stdin
        /// (Prompt, Abort, Answer, SetModel, ...), write Event JSONL to
        /// stdout; ends when stdin closes and the engine settles
        #[arg(long)]
        rpc: bool,
        /// Reasoning-effort override (off|low|medium|high|max)
        #[arg(long)]
        effort: Option<String>,
        /// Attach an image to the prompt (repeatable, png/jpg/webp/gif)
        #[arg(long, value_name = "PATH")]
        image: Vec<PathBuf>,
        /// Hermetic run: no discovery, no update check, no web tools
        #[arg(long)]
        offline: bool,
        /// Replace ka's built-in identity sentence with this text
        #[arg(long)]
        system_prompt: Option<String>,
        /// Positive tool allowlist, comma-separated hand names
        #[arg(long, value_delimiter = ',')]
        tools: Vec<String>,
        /// Tools to disable, comma-separated hand names
        #[arg(long, value_delimiter = ',')]
        exclude_tools: Vec<String>,
        /// Skip the user config layer for this run
        #[arg(long)]
        ignore_user_config: bool,
        /// Ignore permission rules for this run (hardstops still apply)
        #[arg(long)]
        ignore_rules: bool,
        /// Leave no persistent trace (temp data dir, removed at exit)
        #[arg(long)]
        ephemeral: bool,
        /// Load a profile layer on top of the user config
        #[arg(long)]
        profile: Option<String>,
        /// Harness scaffolding posture: standard (default) | minimal | local
        #[arg(long)]
        posture: Option<String>,
        /// Add an additional authorized workspace root (repeatable; also
        /// joins the sandbox write allowlist)
        #[arg(long = "add-dir", value_name = "DIR")]
        add_dirs: Vec<PathBuf>,
        /// Brief the model with a cheap repo prewalk first
        #[arg(long)]
        prewalk: bool,
        /// Load and enforce a task contract file (.toml or .md) for this run
        #[arg(long, value_name = "PATH")]
        contract: Option<PathBuf>,
        /// Write the final answer to this file instead of stdout
        /// (text mode only)
        #[arg(short = 'o', long, value_name = "FILE")]
        out: Option<PathBuf>,
        /// Cap tool-execution steps for this run (default: config max_steps)
        #[arg(long, value_name = "N")]
        max_turns: Option<u32>,
        /// Ask to stop once session cost crosses this many USD
        /// (headless: the ask auto-denies, so the run stops)
        #[arg(long, value_name = "USD")]
        max_budget_usd: Option<f64>,
        /// Hard cost cap: when the session's final cost exceeds this,
        /// the run exits with code 3
        #[arg(long, value_name = "USD")]
        max_cost: Option<f64>,
        /// Warn on stderr when the session's final cost crosses this
        #[arg(long, value_name = "USD")]
        warn_cost: Option<f64>,
        /// Wall-clock cap for the whole run in seconds; on elapse the
        /// turn is aborted and the run exits with code 3
        #[arg(long, value_name = "SECS")]
        max_time: Option<u64>,
        /// Record live model stream events (redacted) to a portable NDJSON cassette
        #[arg(long, value_name = "FILE")]
        record_cassette: Option<PathBuf>,
        /// Replay recorded model stream events deterministically from a cassette ($0 offline)
        #[arg(long, value_name = "FILE")]
        play_cassette: Option<PathBuf>,
    },
    /// Speculative parallel racing across models or strategy variants with verification
    Race {
        /// Prompt sent to every contender
        prompt: String,
        /// Comma-separated model selectors to race (`vendor/model[@effort]`)
        #[arg(long, value_delimiter = ',')]
        models: Vec<String>,
        /// Number of strategy variants when racing one model (default 2, max 6)
        #[arg(long, default_value_t = 2)]
        variants: usize,
        /// Shell verification oracle (`exit 0` = PASS)
        #[arg(long)]
        verify: Option<String>,
        /// Merge policy: `none` (default) or `best` (apply winning patch cleanly)
        #[arg(long, default_value = "none", value_parser = ["none", "best"])]
        merge: String,
        /// Optional total USD budget split across contenders
        #[arg(long, value_name = "USD")]
        max_cost: Option<f64>,
        /// Print structured JSON report
        #[arg(long)]
        json: bool,
        /// Extra strict-TOML config layer (repeatable)
        #[arg(long = "config", value_name = "FILE")]
        configs: Vec<PathBuf>,
    },
    /// Time-travel replay a historical strand against another model/posture/cassette
    Replay {
        /// Strand path, id prefix, or session name
        strand: String,
        /// 1-based user turn to start replaying from (default 1)
        #[arg(long, default_value_t = 1)]
        from: usize,
        /// Model selector override (`vendor/model[@effort]`)
        #[arg(short, long)]
        model: Option<String>,
        /// Posture override (`standard` | `minimal` | `local`)
        #[arg(long)]
        posture: Option<String>,
        /// Shell verification command run in the isolated tree after replay
        #[arg(long)]
        verify: Option<String>,
        /// Offline cassette file for deterministic $0 playback
        #[arg(long, value_name = "FILE")]
        play_cassette: Option<PathBuf>,
        /// Print structured JSON report
        #[arg(long)]
        json: bool,
        /// Extra strict-TOML config layer (repeatable)
        #[arg(long = "config", value_name = "FILE")]
        configs: Vec<PathBuf>,
    },
    /// Audit a session's "harness tax": the token overhead the harness
    /// re-sent (prompt prefix + accumulated context), with flags naming
    /// the knobs that shrink it. Deterministic, no model call.
    Audit {
        /// Session to audit (id prefix, name, or strand path; default:
        /// newest for this directory)
        strand: Option<String>,
        /// Fold the newest N sessions of this directory into one report
        #[arg(long, value_name = "N", conflicts_with = "strand")]
        last: Option<usize>,
        /// Print the report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Write a deterministic, shareable anonymized copy of a session
    /// strand (paths, emails, IPs, secrets, private remotes redacted;
    /// compatible with `ka audit`). `--map` emits the reversible mapping.
    Anonymize {
        /// Session id/prefix, name, or strand file path
        session: String,
        /// Write anonymized JSONL to this file (default: stdout)
        #[arg(short = 'o', long)]
        out: Option<PathBuf>,
        /// Write the reversible token → original mapping JSON here
        #[arg(long, value_name = "FILE")]
        map: Option<PathBuf>,
    },
    /// Build a deterministic, zero-LLM structural code map or symbol
    /// blast-radius dependency graph
    Map {
        /// Directory, file, or symbol to inspect (default: current directory)
        path: Option<String>,
        /// Trace a symbol's definitions, callers/references, and importing
        /// modules (`Foo` or `Type::method`)
        #[arg(short = 's', long = "symbol", value_name = "NAME")]
        symbol: Option<String>,
        /// Max source files to scan in repo map mode (default: 80)
        #[arg(long = "max-files", value_name = "N")]
        max_files: Option<usize>,
        /// Max output lines to print (default: 120)
        #[arg(
            long = "max-lines",
            default_value_t = ka_engine::hands::map::DEFAULT_MAX_LINES,
            value_name = "N"
        )]
        max_lines: usize,
    },
    /// Serve the Agent Client Protocol on stdin/stdout
    Acp {
        /// Extra strict-TOML config layer (repeatable, highest file wins)
        #[arg(long = "config")]
        configs: Vec<PathBuf>,
    },
    /// Rebuild the full-text search index over all strands
    #[cfg(feature = "index")]
    Index,
    /// Full-text search over strands
    #[cfg(feature = "index")]
    Search {
        /// FTS5 query
        query: String,
        /// Filter to one session id
        #[arg(long)]
        session: Option<String>,
        /// Max results
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
    /// Serve HTTP/SSE sessions on an address
    Serve {
        /// Bind address (loopback by default)
        #[arg(long, default_value = "127.0.0.1:8417")]
        addr: String,
        /// Require this bearer token on every request (or KA_SERVE_TOKEN)
        #[arg(long)]
        token: Option<String>,
        /// Extra strict-TOML config layer (repeatable, highest file wins)
        #[arg(long = "config")]
        configs: Vec<PathBuf>,
    },
    /// Environment health checks
    Doctor {
        /// Probe provider + MCP reachability
        #[arg(long)]
        net: bool,
        /// Machine-readable output
        #[arg(long)]
        json: bool,
        /// Audit harness decay (bloated AGENTS.md, unused skills, dead/expired rules, untested harness)
        #[arg(long)]
        decay: bool,
    },
    /// Check for / install a signed release update
    Update {
        /// Release channel (stable|edge)
        #[arg(long, default_value = "stable")]
        channel: String,
        /// Only report the latest release, do not install
        #[arg(long)]
        check: bool,
    },
    /// List known models (embedded catalog + local discovery)
    Models {
        /// Skip local discovery probes
        #[arg(long)]
        no_discovery: bool,
        /// Extra dialect catalog overlay (strict TOML, repeatable)
        #[arg(long = "dialects")]
        dialects: Vec<PathBuf>,
        /// Fuzzy filter: case-insensitive substring on the model id
        #[arg(value_name = "QUERY")]
        query: Option<String>,
        /// Refresh the runtime catalog from models.dev and store it in
        /// the data dir (loaded before embedded + user overlays)
        #[arg(long)]
        update: bool,
    },
    /// Manage passport subscription auth (Claude Pro/Max; `passport`
    /// cargo feature)
    Passport {
        #[command(subcommand)]
        cmd: PassportCmd,
    },
    /// Rewind the newest strand N user turns (default 1)
    Rewind {
        /// Turns to rewind
        #[arg(default_value_t = 1)]
        turns: u32,
    },
    /// Export a strand as markdown, HTML, JSONL, or a foreign session format
    /// (claude | codex | pi | opencode)
    Export {
        /// Output path (default: stdout)
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Session to export (id prefix; default: newest for this cwd)
        #[arg(long, value_name = "ID")]
        session: Option<String>,
        /// Output format: markdown | html | jsonl | claude | codex | pi | opencode
        #[arg(long, value_name = "FMT")]
        format: Option<String>,
        /// Render a self-contained HTML page instead of markdown
        #[arg(long)]
        html: bool,
        /// Export the raw strand records as JSONL (roundtrippable)
        #[arg(long)]
        jsonl: bool,
    },
    /// Generate a structured Change Receipt (Markdown or AER-1-aligned JSON)
    Receipt {
        /// Strand id/prefix or path (default: newest for this cwd)
        strand: Option<String>,
        /// Output format: markdown or json
        #[arg(long, default_value = "markdown", value_parser = ["markdown", "json"])]
        format: String,
        /// Write receipt to file instead of stdout
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
    },
    /// Manage user skills (~/.config/ka/skills)
    Skill {
        #[command(subcommand)]
        cmd: SkillCmd,
    },
    /// Manage user-layer customizations (skills, agents, commands,
    /// rules) — generalizes `ka skill`
    Install {
        #[command(subcommand)]
        cmd: InstallCmd,
    },
    /// Import permission rules from another agent's config (one-shot:
    /// printed conversion, strict-validated write)
    Import {
        /// Import format: claude, codex, or gemini (`cursor` is recognized
        /// and rejected with instructions guidance)
        format: String,
        /// Path to the source config (claude/gemini: settings.json; codex: config.toml)
        path: PathBuf,
        /// Write to the project layer (.ka/ka.toml)
        #[arg(long)]
        project: bool,
        /// Write to the user layer (~/.config/ka/ka.toml)
        #[arg(long)]
        user: bool,
        /// Print the conversion without writing anything
        #[arg(long)]
        dry_run: bool,
    },
    /// Reclaim session storage: expired spills, orphaned or aged
    /// snapshots, empty directories (strands are only reported —
    /// `ka session delete` removes those)
    Gc {
        /// Report what would be removed without removing anything
        #[arg(long)]
        dry_run: bool,
        /// Age threshold in days (default 7)
        #[arg(long, default_value_t = 7)]
        max_age_days: u64,
    },
    /// Run a command under ka's sandbox policy
    /// (bwrap / firejail / landlock — the same policy bash children get)
    Sandbox {
        /// Force the fs sandbox even when `[sandbox] mode` is off
        #[arg(long)]
        fs: bool,
        /// The command to run (joined into one shell line under the policy)
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        command: Vec<String>,
    },
    /// Queue a message into a live `ka serve` session
    Queue {
        /// Session id prefix, memorable name, or title substring
        #[arg(long, value_name = "ID")]
        session: String,
        /// The message text to queue
        #[arg(long, value_name = "TEXT")]
        message: String,
        /// Server address
        #[arg(long, default_value = "127.0.0.1:8417")]
        addr: String,
        /// Bearer token (or KA_SERVE_TOKEN)
        #[arg(long)]
        token: Option<String>,
    },
    /// Import a session from another agent into a ka strand
    /// (claude | codex | pi | opencode; one-shot, never modifies the source)
    ImportSession {
        /// Source format: claude | codex | pi | opencode
        format: String,
        /// Path to the source session file (.jsonl)
        path: PathBuf,
        /// Working directory the imported strand anchors to
        /// (default: the current directory)
        #[arg(long)]
        cwd: Option<PathBuf>,
    },
    /// Observe a live `ka serve` session read-only (SSE; presence
    /// chips, no write path — prompting stays on the server API)
    Attach {
        /// Session id prefix (omit: the server's newest session)
        #[arg(value_name = "ID")]
        session: Option<String>,
        /// Server address
        #[arg(long, default_value = "127.0.0.1:8417")]
        addr: String,
        /// Bearer token (or KA_SERVE_TOKEN)
        #[arg(long)]
        token: Option<String>,
    },
    /// Emit shell completions (bash | zsh | fish)
    Completions {
        /// Target shell
        shell: String,
    },
    /// Daemon-free multi-session supervision cockpit
    Board {
        /// Print a JSON array of live session markers and exit
        #[arg(long)]
        json: bool,
        /// Print one tabular snapshot and exit (non-interactive)
        #[arg(long)]
        once: bool,
        /// Include recent completed strands from this directory
        #[arg(long)]
        all_recent: bool,
    },
    /// List sessions for this directory (ids for `ka --session`)
    Sessions {
        /// Print a JSON array of session objects (id, ts, title, messages,
        /// path, cost, tokens).
        #[arg(long)]
        json: bool,
        /// List archived sessions instead (see `ka session archive`)
        #[arg(long)]
        archived: bool,
    },
    /// Manage one session: rename (retitle), delete (cascades to
    /// children), archive / unarchive
    Session {
        #[command(subcommand)]
        cmd: SessionCmd,
    },
    /// Restore the latest snapshot of the newest session here
    Undo,
    /// Probe configured MCP servers, inspect tool schemas, call a tool, or
    /// accept a changed tool list (`re-pin`)
    Mcp {
        #[command(subcommand)]
        cmd: Option<McpCmd>,
    },
    /// Serve ka's read hands as a read-only MCP stdio server
    /// (JSON-RPC 2.0, one message per line)
    McpServe {
        /// Only expose these tools, comma-separated or repeatable
        /// (read, glob, grep, sessions_search, session_info)
        #[arg(long, value_delimiter = ',')]
        tools: Vec<String>,
        /// Restrict to read-only tools (v1: the server never exposes
        /// bash regardless — see mcp_serve module docs)
        #[arg(long)]
        read_only: bool,
    },
    /// List discovered markdown agents (.ka/agents/*.md)
    Agents,
    /// List known providers with API-key env status
    Providers,
    /// Generate a starter AGENTS.md from a quick repo scan (foreign
    /// agent rule files are imported as marked sections unless
    /// --no-import)
    Init {
        /// Skip importing .cursorrules / .cursor/rules/*.mdc /
        /// .github/copilot-instructions.md into the generated AGENTS.md
        #[arg(long)]
        no_import: bool,
    },
    /// GitHub Actions integration: vendor the PR-automation workflow
    /// (.github/workflows/ka.yml)
    Action {
        #[command(subcommand)]
        cmd: action::ActionCmd,
    },
    /// Manage crontab entries that invoke `ka run`
    /// (# ka-schedule <name> marked lines)
    Schedule {
        #[command(subcommand)]
        cmd: schedule::ScheduleCmd,
    },
    /// Run one recipe: .ka/recipes/<name>.toml, its steps as sequential
    /// prompts in a single session
    Recipe {
        /// Recipe name (bare stem; the file is .ka/recipes/<name>.toml)
        name: String,
        /// Placeholder override k=v (repeatable; beats the recipe's
        /// [vars] defaults)
        #[arg(long = "var", value_name = "K=V")]
        vars: Vec<String>,
        /// Print the rendered prompts and exit — no session, no model
        #[arg(long)]
        dry_run: bool,
    },
    /// Manage git worktrees under <repo>/.worktrees/
    Worktree {
        #[command(subcommand)]
        cmd: worktree::WorktreeCmd,
    },
    /// Inspect configuration
    Config {
        #[command(subcommand)]
        cmd: ConfigCommand,
    },
    /// Dry-run permission rules against a command
    Rules {
        #[command(subcommand)]
        cmd: RulesCommand,
    },

    /// Hidden trampoline: apply a landlock policy to self, then exec.
    /// Not for humans — ka-sandbox's wrap_command builds this argv.
    #[cfg(target_os = "linux")]
    #[command(hide = true)]
    KaSandboxExec {
        /// Policy JSON object: {"writable":[…], "net":bool, "env":[…]} built by ka_sandbox::wrap_command.
        policy: String,
        /// The command to run (everything after `--`).
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        argv: Vec<String>,
    },
    /// Hidden bwrap proxy bridge: the sandbox init under a
    /// domain-restricted policy — relays a namespace-local proxy address
    /// to the host proxy over a unix socket. Not for humans —
    /// ka-sandbox's wrap_command builds this argv.
    #[cfg(target_os = "linux")]
    #[command(hide = true)]
    KaSandboxProxyBridge {
        /// Host-side proxy unix socket (its directory is mounted read-only into the sandbox).
        sock: String,
        /// The command to run (everything after `--`).
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        argv: Vec<String>,
    },
}

#[derive(Subcommand, Clone)]
enum ConfigCommand {
    /// Print the JSON schema for ka.toml layers
    Schema,
    /// Print the resolved configuration
    Print {
        /// Extra strict-TOML config layer (repeatable)
        #[arg(long = "config")]
        configs: Vec<PathBuf>,
    },
    /// Set one scalar key in the user layer (~/.config/ka/ka.toml)
    Set {
        /// Key name (model, effort, mode, tui.mouse, guards.spend_usd, ...)
        key: String,
        /// Value (parsed by the key's type; list keys take commas)
        value: String,
    },
    /// Print one key's effective value from the resolved config
    Get {
        /// Key name (same table as `ka config set`)
        key: String,
        /// Extra strict-TOML config layer (repeatable)
        #[arg(long = "config")]
        configs: Vec<PathBuf>,
    },
    /// Print the config layer paths ka reads
    Path,
}

/// `ka passport …`: subscription auth lifecycle (claude-plan vendor).
#[derive(Subcommand, Clone)]
enum PassportCmd {
    /// Run the Claude OAuth flow (browser + loopback callback) and
    /// store the tokens in the OS keyring under `ka-passport`
    Login,
    /// Clear the stored credentials
    Logout,
    /// Print the stored-credential status
    Status,
}

/// `ka rules …`: dry-run access to the permission gate.
#[derive(Subcommand, Clone)]
enum RulesCommand {
    /// Evaluate the effective rules against a command, showing which
    /// rule matches first and the verdict the gate would apply
    Check {
        /// The bash command line to test
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        command: Vec<String>,
        /// Tool to evaluate against (default: bash)
        #[arg(long, default_value = "bash")]
        tool: String,
        /// Extra strict-TOML config layer (repeatable)
        #[arg(long = "config")]
        configs: Vec<PathBuf>,
    },
    /// Run a batch of rule/guard test cases from a TOML file (exit 0 all pass, 1 any fail)
    Test {
        /// Path to TOML file with [[cases]]
        file: PathBuf,
        /// Extra strict-TOML config layer (repeatable)
        #[arg(long = "config")]
        configs: Vec<PathBuf>,
        /// Do not isolate from ~/.config/ka/ka.toml (default: isolated for CI reproducibility)
        #[arg(long)]
        no_isolate: bool,
        /// Also execute configured pre_tool_use hooks for each case
        #[arg(long)]
        hooks: bool,
        /// Emit JSON report instead of human-readable table
        #[arg(long)]
        json: bool,
    },
}

/// `ka session …`: one-session management backed by the strand store.
#[derive(Subcommand, Clone)]
enum McpCmd {
    /// List tools on one configured MCP server, or inspect one tool's JSON schema
    Tools {
        /// Configured `[[mcp]]` server name
        server: String,
        /// Specific tool name to inspect with its input schema
        tool: Option<String>,
        /// Output JSON instead of plain text
        #[arg(long)]
        json: bool,
    },
    /// Call one tool on a configured MCP server and print its output
    Call {
        /// Configured `[[mcp]]` server name
        server: String,
        /// Tool name on that server
        tool: String,
        /// JSON object of tool arguments (defaults to `{}`)
        #[arg(default_value = "{}")]
        args: String,
    },
    /// Accept a server's current tool list as its new SHA-256 pin after
    /// reviewing it (`ka mcp tools <server>` shows the drift first)
    RePin {
        /// Configured `[[mcp]]` server name
        server: String,
    },
}

#[derive(Subcommand, Clone)]
enum SessionCmd {
    /// Set the session's display title (the `/name` alias is untouched)
    Rename {
        /// Session id prefix or memorable name
        id: String,
        /// New display title
        title: String,
    },
    /// Delete a session and every child forked from it
    /// (irreversible; the waypointer falls back to the newest)
    Delete {
        /// Session id prefix
        id: String,
    },
    /// Move a session out of the active list
    /// (`ka sessions --archived` lists it; `unarchive` brings it back)
    Archive {
        /// Session id prefix
        id: String,
    },
    /// Move an archived session back into the active list
    Unarchive {
        /// Session id prefix (searched in the archive)
        id: String,
    },
    /// Pin a session: `★` in the picker, sorted first
    Pin {
        /// Session id prefix
        id: String,
    },
    /// Remove a session's pin
    Unpin {
        /// Session id prefix
        id: String,
    },
}

/// Ed25519 public key embedded at build time (`KA_PUBKEY=<base64>`); the
/// presence marks a signed build and lets `ka update` verify artifacts.
pub const PUBLIC_KEY: Option<&str> = option_env!("KA_PUBKEY");

/// `ka skill ...`: user-scope skill lifecycle. The user skills dir is
/// global, so running the command IS the trust act; discovery still
/// gates user skills on the project's trust decision.
#[derive(clap::Subcommand, Clone, Debug)]
pub enum SkillCmd {
    /// Install a skill from a git URL or a local directory (needs SKILL.md)
    Install {
        /// Git URL (https://, git@) or path to a directory with SKILL.md
        source: String,
        /// Overwrite an installed skill of the same name
        #[arg(long)]
        force: bool,
    },
    /// List installed user skills
    List,
    /// Remove an installed skill by directory name
    Remove {
        /// The skill's directory name (see `ka skill list`)
        name: String,
    },
    /// Evaluate a skill's triggers and structure against its evals.toml
    Eval {
        /// Installed skill name (omit to evaluate all installed skills)
        name: Option<String>,
        /// Evaluate a local skill directory instead of an installed skill
        #[arg(long)]
        path: Option<PathBuf>,
        /// Output JSON instead of plain text
        #[arg(long)]
        json: bool,
    },
    /// Verify installed skills against skills.lock SHA-256 checksums
    Verify {
        /// Output JSON instead of plain text
        #[arg(long)]
        json: bool,
    },
    /// Re-pin installed skills at their current content (the explicit
    /// trust act for a change skills.lock blocks); one skill by name, or all
    Lock {
        /// Installed skill name (omit to re-pin every installed skill)
        name: Option<String>,
    },
}

/// `ka install ...`: the generalized customization lifecycle
/// (roadmap 9.5). Same trust model as `ka skill`: user-scope install
/// is the trust act; no registry, no manifests.
#[derive(clap::Subcommand, Clone, Debug)]
pub enum InstallCmd {
    /// Install a customization from a git URL or local path
    Install {
        /// skill | agent | command | rule
        kind: String,
        /// Git URL (https://, git@) or local path (file or directory)
        source: String,
        /// Overwrite an installed item of the same name
        #[arg(long)]
        force: bool,
    },
    /// List installed user customizations (all kinds, or one)
    List {
        /// skill | agent | command | rule (omit = all)
        kind: Option<String>,
    },
    /// Remove an installed customization
    Remove {
        /// skill | agent | command | rule
        kind: String,
        /// The installed item's bare name
        name: String,
    },
}

mod acp;
mod action;
mod anonymize;
mod attach;
mod audit;
mod board;
mod doctor;
mod herdr;
mod import;
mod mcp_serve;
mod otel;
mod race;
mod receipt;
mod recipes;
mod replay;
mod rules_test;
mod schedule;
mod serve;
mod session_import;
mod skills;
mod update;
mod worktree;

/// Test-only loopback model endpoint (drives real tool calls and
/// permission asks through the engine in unit tests).
#[cfg(test)]
mod fake_model;

/// One startup flag that shapes a session but is never written to the
/// strand (only in-session changes are). The `/update` re-exec and the
/// Herdr resume command both replay these so a resumed session keeps its
/// model and posture; keeping each flag with its value lets a consumer
/// drop an unusable pair whole (Herdr rejects apostrophes and control
/// characters).
fn startup_args(cli: &Cli) -> Vec<(&'static str, Option<std::ffi::OsString>)> {
    let mut out: Vec<(&'static str, Option<std::ffi::OsString>)> = Vec::new();
    if let Some(model) = &cli.model {
        out.push(("--model", Some(model.into())));
    }
    if let Some(posture) = &cli.posture {
        out.push(("--posture", Some(posture.into())));
    }
    if let Some(mode) = &cli.mode {
        out.push(("--mode", Some(mode.into())));
    }
    if let Some(sandbox) = &cli.sandbox {
        out.push(("--sandbox", Some(sandbox.into())));
    }
    for spec in &cli.disable {
        out.push(("--disable", Some(spec.to_string().into())));
    }
    for spec in &cli.enable {
        out.push(("--enable", Some(spec.to_string().into())));
    }
    for path in &cli.configs {
        out.push(("--config", Some(path.clone().into_os_string())));
    }
    for path in &cli.dialects {
        out.push(("--dialects", Some(path.clone().into_os_string())));
    }
    if cli.no_discovery {
        out.push(("--no-discovery", None));
    }
    if cli.safe_mode {
        out.push(("--safe-mode", None));
    }
    if cli.trust {
        out.push(("--trust", None));
    }
    if let Some(effort) = &cli.effort {
        out.push(("--effort", Some(effort.into())));
    }
    for path in &cli.image {
        out.push(("--image", Some(path.clone().into_os_string())));
    }
    if cli.offline {
        out.push(("--offline", None));
    }
    if let Some(text) = &cli.system_prompt {
        out.push(("--system-prompt", Some(text.into())));
    }
    if !cli.tools.is_empty() {
        out.push(("--tools", Some(cli.tools.join(",").into())));
    }
    if !cli.exclude_tools.is_empty() {
        out.push(("--exclude-tools", Some(cli.exclude_tools.join(",").into())));
    }
    if cli.ignore_user_config {
        out.push(("--ignore-user-config", None));
    }
    if cli.ignore_rules {
        out.push(("--ignore-rules", None));
    }
    if cli.ephemeral {
        out.push(("--ephemeral", None));
    }
    if let Some(path) = &cli.contract {
        out.push(("--contract", Some(path.clone().into_os_string())));
    }
    out
}

/// [`startup_args`] as Herdr resume groups: one group per flag, and a
/// non-UTF-8 value drops its group (the argv contract is text-only).
fn herdr_startup(cli: &Cli) -> Vec<Vec<String>> {
    startup_args(cli)
        .into_iter()
        .filter_map(|(flag, value)| {
            let mut group = vec![flag.to_string()];
            if let Some(value) = value {
                group.push(value.into_string().ok()?);
            }
            Some(group)
        })
        .collect()
}

/// The throwaway user-config dir a lone `--ignore-user-config` run writes
/// its user layer to (see `main`): a fresh temp dir, created here, that
/// the caller removes at exit. `Err` when it cannot be created — the run
/// refuses rather than fall back to the real `~/.config/ka`.
fn throwaway_config_dir() -> Result<PathBuf, String> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let dir =
        std::env::temp_dir().join(format!("ka-no-user-config-{}-{stamp}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| format!("--ignore-user-config: {e}"))?;
    Ok(dir)
}

/// The strands storage root (`<data>/strands`). Delegates to
/// `ka_strand::data_dir()` so the index scans the same tree the writer
/// uses (the old local copy was missing the `ka` segment and indexed an
/// empty directory whenever KA_DATA_DIR/XDG_DATA_HOME were unset).
#[cfg(feature = "index")]
fn ka_data_dir_strands() -> PathBuf {
    ka_strand::data_dir().join("strands")
}

/// Full-text past-session search for the engine's `history_search` hand
/// (injected as a trait object so `ka-engine` keeps no index dependency).
#[cfg(feature = "index")]
struct FtsHistoryIndex;

#[cfg(feature = "index")]
impl ka_engine::hands::history::HistoryIndex for FtsHistoryIndex {
    fn search(
        &self,
        cwd: &Path,
        query: &str,
        limit: usize,
    ) -> Result<Vec<ka_engine::hands::history::HistoryHit>, String> {
        let allowed: std::collections::HashSet<String> = ka_strand::list(cwd)
            .unwrap_or_default()
            .into_iter()
            .chain(ka_strand::list_archived(cwd))
            .map(|s| s.id)
            .collect();
        if allowed.is_empty() {
            return Ok(Vec::new());
        }
        let db = ka_index::open_db(&ka_index::default_db_path())?;
        let fetch = limit.saturating_mul(4).min(200);
        let mut hits = ka_index::search(&db, query, None, fetch).unwrap_or_default();
        if hits.is_empty() {
            let _ = ka_index::rebuild(&ka_data_dir_strands(), &db);
            hits = ka_index::search(&db, query, None, fetch).unwrap_or_default();
        }
        Ok(hits
            .into_iter()
            .filter(|r| allowed.contains(&r.session))
            .take(limit)
            .map(|r| ka_engine::hands::history::HistoryHit {
                session: r.session,
                ts: r.ts,
                role: r.role,
                snippet: r.snippet,
            })
            .collect())
    }
}

fn main() -> ExitCode {
    // Fast-path `ka --version` / `ka -V`: skip constructing the clap command
    // tree and touching its cold pages when the user only asked for the stamp.
    {
        let mut args = std::env::args_os();
        let _ = args.next();
        if let Some(arg) = args.next() {
            if args.next().is_none() && (arg == "--version" || arg == "-V") {
                println!("ka {}", env!("KA_VERSION"));
                return ExitCode::SUCCESS;
            }
        }
    }
    let cli = Cli::parse();
    #[cfg(feature = "index")]
    ka_engine::hands::history::install_global(std::sync::Arc::new(FtsHistoryIndex));
    if cli.safe_mode {
        ka_engine::conventions::set_bare_mode(true);
    }
    if cli.ignore_rules {
        ka_engine::conventions::set_rules_disabled(true);
    }
    // --ephemeral: session state lands in a fresh temp data dir that is
    // removed when the process exits — nothing persists, including
    // spills and snapshots. Only the session-producing surfaces make
    // sense; resuming contradicts the whole point.
    let mut ephemeral_dir: Option<PathBuf> = None;
    let mut scratch_config_dir: Option<PathBuf> = None;
    if cli.ephemeral {
        match cli.command {
            None | Some(CliCommand::Run { .. }) => {}
            Some(_) => {
                eprintln!("ka: --ephemeral applies to the TUI and `ka run` only");
                return ExitCode::FAILURE;
            }
        }
        if cli.continue_latest || cli.session.is_some() {
            eprintln!("ka: --ephemeral cannot resume a session (--continue/--session)");
            return ExitCode::FAILURE;
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("ka-ephemeral-{}-{stamp}", std::process::id()));
        if let Err(e) = std::fs::create_dir_all(&dir) {
            eprintln!("ka: --ephemeral: {e}");
            return ExitCode::FAILURE;
        }
        ka_strand::set_data_dir_override(Some(dir.clone()));
        ephemeral_dir = Some(dir.clone());
        // created on first write, removed with the data dir
        scratch_config_dir = Some(dir.join("config"));
    } else if cli.ignore_user_config {
        scratch_config_dir = Some(match throwaway_config_dir() {
            Ok(dir) => dir,
            Err(e) => {
                eprintln!("ka: {e}");
                return ExitCode::FAILURE;
            }
        });
    }
    // M01: under either flag the session's user-layer writers (a
    // /settings save, an api-key prompt) land in the throwaway dir
    // above, never in the real ~/.config/ka/{ka.toml,ka.schema.json,.env}
    ka_engine::config::set_user_config_override(scratch_config_dir.clone());
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap_or_else(|e| {
            eprintln!("ka: failed to start runtime: {e}");
            std::process::exit(1);
        });
    let outcome = runtime.block_on(dispatch(cli));
    ka_engine::config::set_user_config_override(None);
    if let Some(dir) = ephemeral_dir {
        ka_strand::set_data_dir_override(None);
        let _ = std::fs::remove_dir_all(&dir);
    } else if let Some(dir) = scratch_config_dir {
        // --ignore-user-config without --ephemeral: the throwaway
        // config dir is this run's only scratch, removed the same way
        let _ = std::fs::remove_dir_all(&dir);
    }
    match outcome {
        Ok(code) => code,
        Err(e) => {
            eprintln!("ka: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Startup feature-toggle flags (`--disable`/`--enable`/`--sandbox`) —
/// the CLI layer of the one spec grammar shared with `[features]` and
/// `/features`. `--enable` re-enables over a config-disabled spec.
#[derive(Debug, Clone, Default)]
struct FeatureFlags {
    disable: Vec<ka_protocol::FeatureSpec>,
    enable: Vec<ka_protocol::FeatureSpec>,
    sandbox: Option<String>,
}

impl FeatureFlags {
    /// Apply onto the merged config: disable-union minus enable, plus
    /// the sandbox-mode override.
    fn apply(&self, cfg: &mut Config) {
        if !self.disable.is_empty() || !self.enable.is_empty() {
            let mut list = cfg.features.disable.clone();
            for spec in &self.disable {
                let s = spec.to_string();
                if !list.contains(&s) {
                    list.push(s);
                }
            }
            let enabled: Vec<String> = self.enable.iter().map(|s| s.to_string()).collect();
            list.retain(|s| !enabled.contains(s));
            cfg.features.disable = list;
        }
        if let Some(mode) = &self.sandbox {
            cfg.sandbox.mode = Some(mode.clone());
        }
    }
}

/// Build the startup flags from the CLI fields, mapping
/// `--exclude-tools <name>` onto `tool:<name>` disable specs (the same
/// grammar as `--disable`).
fn feature_flags(
    disable: Vec<ka_protocol::FeatureSpec>,
    enable: Vec<ka_protocol::FeatureSpec>,
    sandbox: Option<String>,
    exclude_tools: &[String],
) -> Result<FeatureFlags, String> {
    let mut disable = disable;
    for name in exclude_tools {
        let spec: ka_protocol::FeatureSpec = format!("tool:{name}")
            .parse()
            .map_err(|e| format!("--exclude-tools {name}: {e}"))?;
        disable.push(spec);
    }
    Ok(FeatureFlags {
        disable,
        enable,
        sandbox,
    })
}

/// Project-layer anchor for an interactive trust decision: Some(cwd)
/// when trusted, else None (no project layer).
fn trusted_project_cwd(trusted: bool) -> Option<PathBuf> {
    if trusted {
        std::env::current_dir().ok()
    } else {
        None
    }
}

/// The non-prompting trust decision for surfaces that must never ask
/// (servers, listings, diagnostics): the project layer — and its
/// `.env` — load only when the store already trusts the project, drift
/// included. Nothing is approved here.
fn trusted_project_silent(cwd: &std::path::Path) -> bool {
    let trusted = ka_engine::trust::project_trusted(cwd);
    if trusted {
        ka_dialect::auth::allow_project_dotenv();
    }
    trusted
}

/// Config chain for the non-CLI surfaces (`serve`, `acp`): defaults <
/// user < project (trusted, non-interactive — a server must never
/// prompt) < extra `--config` files < env. No CLI model/mode/feature
/// flags: those belong to the interactive surface.
fn load_surface_config(configs: &[PathBuf], cwd: &std::path::Path) -> Result<Config, String> {
    let project = trusted_project_silent(cwd).then(|| cwd.to_path_buf());
    load_config(
        configs,
        None,
        None,
        project,
        &FeatureFlags::default(),
        false,
        None,
    )
}

/// Tell the engine which config layers this session was built from: a
/// `ka mcp` child spawned by `bash` then resolves the same `[[mcp]]`
/// servers (profile and `--config` layers included).
fn publish_session_config(configs: &[PathBuf], profile: Option<&PathBuf>, skip_user: bool) {
    ka_engine::mcp::set_session_config_sources(ka_engine::mcp::SessionConfig {
        configs: configs.to_vec(),
        profile: profile.cloned(),
        skip_user,
    });
}

/// The config layers a running ka exported to this child: a `--config`
/// path list, the profile file, and whether the user layer was skipped.
/// Nothing, when `ka mcp` was run by hand.
fn split_session_config(
    configs: Option<std::ffi::OsString>,
    profile: Option<std::ffi::OsString>,
    no_user: Option<std::ffi::OsString>,
) -> ka_engine::mcp::SessionConfig {
    ka_engine::mcp::SessionConfig {
        configs: configs
            .map(|list| std::env::split_paths(&list).collect())
            .unwrap_or_default(),
        profile: profile.map(PathBuf::from),
        skip_user: no_user.is_some(),
    }
}

/// Headless `--restore` decision: refuse automatic replay when the
/// dangling turn carries ANY non-idempotent tool intent — unfinished
/// (interrupted mid-call) OR completed in an earlier step of the crashed
/// turn — because the workspace may already be mutated. Otherwise return
/// the dangling user prompt to re-send.
fn headless_restore_prompt(strand: &ka_strand::StrandFile) -> Result<String, String> {
    let plan = strand.restore_plan();
    let unsafe_intents = plan.unsafe_intents();
    if !unsafe_intents.is_empty() {
        let list: Vec<String> = unsafe_intents
            .iter()
            .map(|i| {
                let phase = if i.phase == ka_strand::ToolIntentPhase::Finished {
                    " [completed]"
                } else {
                    ""
                };
                if i.arg_summary.is_empty() {
                    format!("{} ({call_id:}){phase}", i.tool, call_id = i.call_id)
                } else {
                    format!(
                        "{} [{}] ({call_id:}){phase}",
                        i.tool,
                        i.arg_summary,
                        call_id = i.call_id
                    )
                }
            })
            .collect();
        return Err(format!(
            "--restore refused in headless mode: {} non-idempotent tool call(s) may have partially or fully completed on disk ({}). Inspect workspace state before continuing (or run interactive `ka --restore`).",
            unsafe_intents.len(),
            list.join(", ")
        ));
    }
    plan.pending_prompt.ok_or_else(|| {
        "--restore: no interrupted turn to restore (the last turn completed)".to_string()
    })
}

/// Defaults < user (unless skipped) < profile < project (if trusted) <
/// extra files < env (`KA_*` per-key layer) < flags.
fn load_config(
    configs: &[PathBuf],
    flag_model: Option<String>,
    flag_mode: Option<String>,
    project_cwd: Option<PathBuf>,
    features: &FeatureFlags,
    skip_user: bool,
    profile: Option<PathBuf>,
) -> Result<Config, String> {
    let mut cfg = Config::default();

    let user = (!skip_user).then(ka_engine::config::user_config_path);
    // the project layer anchors at the root project (nearest .git
    // ancestor, else cwd), symmetric with where "always allow" saves it;
    // the caller owns the trust decision (Some = trusted anchor, None =
    // no project layer)
    let project = project_cwd.map(|cwd| ka_engine::project_root(&cwd).join(".ka/ka.toml"));

    let chain = user
        .iter()
        .chain(profile.iter())
        .chain(project.iter())
        .chain(configs.iter());
    for path in chain {
        match std::fs::read_to_string(path) {
            Ok(text) => {
                let layer = Config::parse_layer(&text, &path.display().to_string())
                    .map_err(|e| e.to_string())?;
                cfg.overlay_checked(layer)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
    }

    // CFG-02: `KA_<KEY>` env layer — one variable per settable key,
    // `__` spells the dot (`KA_TUI__MOUSE=native` → `tui.mouse`).
    // Unknown suffixes are ignored (the KA_ namespace also carries
    // runtime vars: KA_DATA_DIR, KA_HOOK, KA_SERVE_TOKEN, KA_TTY, ...);
    // a known key with a bad value is a hard error naming the variable.
    // The layer sits above the file layers, below flags. Collected and
    // sorted first, then validated ONCE after every key lands so
    // cross-field checks (classifier soft/hard thresholds) never depend
    // on env-var iteration order.
    let env_layer: Vec<(String, String)> = std::env::vars().collect();
    apply_ka_env_layer(&mut cfg, &env_layer)?;
    if let Some(model) = flag_model {
        cfg.model = Some(model);
    }
    if let Some(mode) = flag_mode {
        cfg.mode = Some(parse_mode(&mode)?);
    }
    // flags are the final baseline layer — a resumed strand's recorded
    // toggle snapshot still wins at attach, exactly like --model
    features.apply(&mut cfg);
    Ok(cfg)
}

/// F9 remainder: the merged config is re-validated after every layer
/// overlay, so a cross-layer invariant violation (e.g. a classifier
/// threshold inversion) fails `load_config` loudly instead of loading
/// silently into an unreachable soft_deny band.
#[cfg(test)]
mod load_config_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn temp_layer_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ka-load-config-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn inverted_cross_layer_thresholds_fail_the_load() {
        let dir = temp_layer_dir("inversion");
        let user = dir.join("user.toml");
        std::fs::write(
            &user,
            "[classifier]\nsoft_deny_threshold = 0.70\nhard_deny_threshold = 0.85\n",
        )
        .expect("write user layer");
        let overlay = dir.join("overlay.toml");
        std::fs::write(&overlay, "[classifier]\nhard_deny_threshold = 0.60\n")
            .expect("write overlay layer");

        let err = load_config(
            std::slice::from_ref(&overlay),
            None,
            None,
            None,
            &FeatureFlags::default(),
            true,
            Some(user.clone()),
        )
        .expect_err("inverted cross-layer thresholds must fail the load");
        assert!(err.contains("hard_deny_threshold"), "err was: {err}");

        // A compatible overlay loads and keeps the merged threshold.
        std::fs::write(&overlay, "[classifier]\nhard_deny_threshold = 0.90\n")
            .expect("rewrite overlay layer");
        let cfg = load_config(
            &[overlay],
            None,
            None,
            None,
            &FeatureFlags::default(),
            true,
            Some(user),
        )
        .expect("compatible overlay must load");
        assert!((cfg.classifier.effective_hard_deny_threshold() - 0.90).abs() < 1e-9);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The TUI's `[tui]`/`[keybindings]` slice is cut from the chain the
    /// engine loaded: a `--profile` layer and an extra `--config` file
    /// reach the screen exactly as they reach the engine, with the user
    /// layer skipped when asked. (The `KA_TUI__*` env layer rides the
    /// same `cfg.tui` — `env_key_spelling_maps_double_underscore_to_dot`
    /// and `config_set_get_roundtrip_on_the_pure_table` cover that path.)
    #[test]
    fn surface_config_is_cut_from_the_resolved_chain() {
        let dir = temp_layer_dir("surface");
        let profile = dir.join("profile.toml");
        std::fs::write(
            &profile,
            "[tui]\ntheme = \"solarized\"\nmouse = \"native\"\n\n[keybindings]\n\"popups.todos\" = \"alt+x\"\n",
        )
        .expect("write profile layer");
        let extra = dir.join("extra.toml");
        std::fs::write(&extra, "[tui]\ntitle = false\n").expect("write extra layer");
        let cfg = load_config(
            std::slice::from_ref(&extra),
            None,
            None,
            None,
            &FeatureFlags::default(),
            true,
            Some(profile.clone()),
        )
        .expect("profile + extra load");
        let surface = ka_term::theme::SurfaceConfig::from_config(&cfg);
        assert_eq!(surface.tui().theme.as_deref(), Some("solarized"));
        assert_eq!(
            surface.tui().title,
            Some(false),
            "the --config layer rides along"
        );
        // the engine's own mouse answer and the screen's agree
        assert!(!cfg.effective_mouse_capture());
        assert_eq!(
            surface.tui().mouse,
            Some(ka_engine::config::MouseMode::Native)
        );
        fn todos(k: Option<&std::collections::BTreeMap<String, String>>) -> Option<&str> {
            k.and_then(|t| t.get("popups.todos")).map(String::as_str)
        }
        assert_eq!(todos(surface.keybindings()), Some("alt+x"));
        assert_eq!(todos(cfg.keybindings.as_ref()), Some("alt+x"));
        // the keyboard resolves from that slice: the remap is live
        let bindings = ka_term::keys::Bindings::resolve(surface.keybindings())
            .expect("the profile's chords resolve");
        assert_eq!(bindings.display("popups.todos"), "alt+x");
        // the read-only panels print the same chain: a profile [[hooks]]
        // row reaches /hooks exactly as the engine's hooks see it
        std::fs::write(
            &profile,
            "[[hooks]]\nevent = \"pre_tool_use\"\ntool = \"bash\"\ncommand = \"guard.sh\"\n",
        )
        .expect("rewrite profile with a hook");
        let with_hook = load_config(
            std::slice::from_ref(&extra),
            None,
            None,
            None,
            &FeatureFlags::default(),
            true,
            Some(profile.clone()),
        )
        .expect("profile loads");
        let hooks =
            ka_term::panels::hooks_rows(&with_hook, std::path::Path::new("/nonexistent-ka"));
        assert!(
            hooks.iter().any(|row| row.contains("guard.sh")),
            "{hooks:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

fn parse_mode(s: &str) -> Result<ka_protocol::Mode, String> {
    match s {
        "ask" | "guarded" | "needs-approval" | "needs_approval" => Ok(ka_protocol::Mode::Ask),
        "accept-edits" | "accept_edits" | "accept edits" => Ok(ka_protocol::Mode::AcceptEdits),
        "allow" | "free" | "full-access" | "full_access" => Ok(ka_protocol::Mode::Allow),
        "readonly" | "read-only" | "read_only" | "plan" => Ok(ka_protocol::Mode::Readonly),
        "dontask" | "dont-ask" | "dont_ask" => Ok(ka_protocol::Mode::DontAsk),
        other => Err(format!(
            "unknown mode {other:?} (expected \
ask|accept_edits|allow|readonly|dontask — guarded/free/plan still parse as aliases)"
        )),
    }
}

/// `--effort <LEVEL>`: same spelling as `/thinking` and the selector's
/// `@effort` suffix.
fn parse_effort(s: Option<&str>) -> Result<Option<ka_protocol::Effort>, String> {
    match s {
        None => Ok(None),
        Some("off") => Ok(Some(ka_protocol::Effort::Off)),
        Some("low") => Ok(Some(ka_protocol::Effort::Low)),
        Some("medium") => Ok(Some(ka_protocol::Effort::Medium)),
        Some("high") => Ok(Some(ka_protocol::Effort::High)),
        Some("max") => Ok(Some(ka_protocol::Effort::Max)),
        Some(other) => Err(format!(
            "unknown effort {other:?} (expected off|low|medium|high|max)"
        )),
    }
}

/// Detect an image file by magic bytes (png/jpeg/gif/webp) — the same
/// table the TUI's `/image` uses, kept byte-identical.
fn sniff_image_bytes(head: &[u8]) -> Option<&'static str> {
    if head.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some("image/png")
    } else if head.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("image/jpeg")
    } else if head.starts_with(b"GIF87a") || head.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if head.len() >= 12 && head.starts_with(b"RIFF") && &head[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

/// `--image <PATH>`: load each file into an attachment part (magic-byte
/// sniff, 5 MB cap per image — same caps as the TUI's paste path).
fn image_parts(paths: &[PathBuf]) -> Result<Vec<ka_protocol::ImagePart>, String> {
    const MAX_BYTES: usize = 5 * 1024 * 1024;
    paths
        .iter()
        .map(|path| {
            let bytes =
                std::fs::read(path).map_err(|e| format!("image {}: {e}", path.display()))?;
            if bytes.len() > MAX_BYTES {
                return Err(format!(
                    "image {} is {:.1} MB, over the 5 MB cap",
                    path.display(),
                    bytes.len() as f64 / (1024.0 * 1024.0)
                ));
            }
            let media_type = sniff_image_bytes(&bytes).ok_or_else(|| {
                format!(
                    "image {}: unsupported type (png/jpg/webp/gif only)",
                    path.display()
                )
            })?;
            Ok(ka_protocol::ImagePart {
                data: ka_term::tui::b64encode(&bytes),
                media_type: media_type.to_string(),
            })
        })
        .collect()
}

/// Parse a scalar value for `ka config set` by target type.
fn parse_value<T: std::str::FromStr>(key: &str, value: &str) -> Result<T, String> {
    value
        .parse::<T>()
        .map_err(|_| format!("-- {key}: {value:?} is not a valid value for this key"))
}

fn parse_bool(key: &str, value: &str) -> Result<bool, String> {
    match value {
        "true" | "1" | "yes" => Ok(true),
        "false" | "0" | "no" => Ok(false),
        other => Err(format!("-- {key}: expected true|false, got {other:?}")),
    }
}

/// Set one scalar key in the user config layer (~/.config/ka/ka.toml).
/// The layer is re-serialized (strict-parsed first: an already-broken
/// file is refused, never silently rewritten). List keys take
/// comma-separated values. Table/vec-of-table keys ([[rules]],
/// [[hooks]], [[mcp]], [[search]], [[verify.lints]], [[model_pins]])
/// are deliberately not settable here — edit the file for those.
fn config_set(key: &str, value: &str) -> Result<PathBuf, String> {
    let path = ka_engine::config::user_config_path();
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    // strip a previous `#:schema` directive so it is not duplicated by
    // the re-serialization below (the writer re-prepends it)
    let body = text
        .lines()
        .skip_while(|l| l.trim_start().starts_with("#:"))
        .collect::<Vec<_>>()
        .join("\n");
    let mut layer = if body.trim().is_empty() {
        Config::default()
    } else {
        Config::parse_layer(&body, &path.display().to_string()).map_err(|e| e.to_string())?
    };
    apply_config_key(&mut layer, key, value)?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
    }
    // the `#:schema` pointer gives editors (taplo and friends)
    // autocomplete against the emitted schema file
    let schema_path = path.with_extension("schema.json");
    std::fs::write(
        &schema_path,
        Config::schema_json().map_err(|e| format!("schema: {e}"))?,
    )
    .map_err(|e| format!("{}: {e}", schema_path.display()))?;
    let mut out = String::from("#:schema ka.schema.json\n\n");
    out.push_str(&toml::to_string_pretty(&layer).map_err(|e| format!("serialize: {e}"))?);
    std::fs::write(&path, out).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

/// Apply the `KA_<KEY>` environment layer deterministically: sort by
/// variable name, apply every recognized key, then validate the merged
/// config once. Ordering matters for paired thresholds (e.g.
/// `KA_CLASSIFIER__SOFT_DENY_THRESHOLD` + `KA_CLASSIFIER__HARD_DENY_THRESHOLD`),
/// so per-key cross-field checks are deferred to the final validate.
fn apply_ka_env_layer(cfg: &mut Config, vars: &[(String, String)]) -> Result<(), String> {
    let mut vars: Vec<&(String, String)> = vars.iter().collect();
    vars.sort_by(|a, b| a.0.cmp(&b.0));
    for (var, value) in vars {
        if var == "KA_MODEL" {
            if !value.is_empty() {
                cfg.model = Some(value.clone());
            }
            continue;
        }
        if var == "KA_MODE" {
            if !value.is_empty() {
                cfg.mode = Some(parse_mode(value).map_err(|e| format!("{var}: {e}"))?);
            }
            continue;
        }
        let Some(suffix) = var.strip_prefix("KA_") else {
            continue;
        };
        if suffix.is_empty() {
            continue;
        }
        let key = suffix.to_lowercase().replace("__", ".");
        if !known_config_key(&key) {
            continue;
        }
        apply_config_key_inner(cfg, &key, value, false).map_err(|e| format!("{var}: {e}"))?;
    }
    cfg.validate_merged()
        .map_err(|e| format!("KA_* env layer: {e}"))
}

/// Apply one `ka config set` key onto a config layer. The match IS the
/// key table: adding a key here is the whole change.
fn apply_config_key(cfg: &mut Config, key: &str, value: &str) -> Result<(), String> {
    apply_config_key_inner(cfg, key, value, true)
}

fn apply_config_key_inner(
    cfg: &mut Config,
    key: &str,
    value: &str,
    check_cross: bool,
) -> Result<(), String> {
    if !known_config_key(key) {
        return Err(format!(
            "unknown key {key:?} — see `ka config schema`; list-of-table keys \
([[rules]], [[hooks]], [[mcp]], [[search]], [[verify.lints]], [[model_pins]]) \
are file-edited only"
        ));
    }
    let list = |v: &str| -> Vec<String> {
        v.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect()
    };
    match key {
        "model" => cfg.model = Some(value.to_string()),
        "posture" => {
            cfg.posture = Some(parse_posture_str(value).map_err(|e| format!("-- posture: {e}"))?);
        }
        "effort" => {
            cfg.effort = parse_effort(Some(value))?;
        }
        "mode" => cfg.mode = Some(parse_mode(value)?),
        "service_tier" => {
            cfg.service_tier = match value {
                "unset" | "" => None,
                other => Some(other.to_string()),
            };
        }
        "max_steps" => cfg.max_steps = Some(parse_value(key, value)?),
        "cwd" => {
            cfg.cwd = match value {
                "unset" | "" => None,
                other => Some(other.to_string()),
            };
        }
        "roles.default" => cfg.roles.default = Some(value.to_string()),
        "roles.fast" => cfg.roles.fast = Some(value.to_string()),
        "tui.header_glyph" => cfg.tui.header_glyph = Some(value.to_string()),
        "tui.bell" => cfg.tui.bell = Some(parse_bool(key, value)?),
        "tui.notify" => cfg.tui.notify = Some(value.to_string()),
        "tui.mouse" => {
            cfg.tui.mouse = Some(match value {
                "capture" => ka_engine::config::MouseMode::Capture,
                "native" => ka_engine::config::MouseMode::Native,
                other => {
                    return Err(format!(
                        "-- tui.mouse: expected capture|native, got {other:?}"
                    ));
                }
            });
        }
        "tui.herdr" => cfg.tui.herdr = Some(parse_bool(key, value)?),
        "tui.theme" => {
            cfg.tui.theme = match value {
                "unset" | "" => None,
                other => Some(other.to_string()),
            };
        }
        "tui.title" => cfg.tui.title = Some(parse_bool(key, value)?),
        "tui.osc_resume" => cfg.tui.osc_resume = Some(parse_bool(key, value)?),
        "tui.status_line" => {
            let segments = list(value);
            if segments.is_empty() {
                cfg.tui.status_line = None;
            } else {
                const STATUS_SEGMENTS: &[&str] = &[
                    "model", "mode", "session", "effort", "context", "cost", "tokens", "cache",
                    "toggles", "update", "diff",
                ];
                for segment in &segments {
                    if !STATUS_SEGMENTS.contains(&segment.as_str()) {
                        return Err(format!(
                            "-- {key}: unknown segment {segment:?} (expected one of: {})",
                            STATUS_SEGMENTS.join(", ")
                        ));
                    }
                }
                cfg.tui.status_line = Some(segments);
            }
        }
        "tui.notify_on" => {
            let events = list(value);
            if events.is_empty() {
                cfg.tui.notify_on = None;
            } else {
                const NOTIFY_EVENTS: &[&str] = &["turn_finished", "ask"];
                for event in &events {
                    if !NOTIFY_EVENTS.contains(&event.as_str()) {
                        return Err(format!(
                            "-- {key}: unknown event {event:?} (expected one of: {})",
                            NOTIFY_EVENTS.join(", ")
                        ));
                    }
                }
                cfg.tui.notify_on = Some(events);
            }
        }
        "tui.notify_unfocused" => cfg.tui.notify_unfocused = Some(parse_bool(key, value)?),
        "tui.image_preview" => {
            cfg.tui.image_preview = Some(match value {
                "auto" => ka_engine::config::ImagePreviewMode::Auto,
                "kitty" => ka_engine::config::ImagePreviewMode::Kitty,
                "iterm2" => ka_engine::config::ImagePreviewMode::Iterm2,
                "sixel" => ka_engine::config::ImagePreviewMode::Sixel,
                "off" => ka_engine::config::ImagePreviewMode::Off,
                other => {
                    return Err(format!(
                        "-- tui.image_preview: expected auto|kitty|iterm2|sixel|off, got {other:?}"
                    ));
                }
            });
        }
        "tui.diff_dock" => cfg.tui.diff_dock = Some(parse_bool(key, value)?),
        "tui.diff_budget_lines" => cfg.tui.diff_budget_lines = Some(parse_value(key, value)?),
        "tools.max_parallel" => {
            cfg.tools.max_parallel = match value {
                "unbounded" | "unlimited" | "off" => Some(0),
                other => Some(parse_value(key, other)?),
            };
        }
        "tools.bash.background_after_ms" => {
            cfg.tools.bash.background_after_ms = Some(parse_value(key, value)?)
        }
        "tools.read.max_image_mb" => cfg.tools.read.max_image_mb = Some(parse_value(key, value)?),
        "tools.bash.output_filter" => cfg.tools.bash.output_filter = Some(parse_bool(key, value)?),
        "tools.read.line_hashes" => cfg.tools.read.line_hashes = Some(parse_bool(key, value)?),
        "tools.web.allow_private_hosts" => {
            cfg.tools.web.allow_private_hosts = Some(parse_bool(key, value)?)
        }
        "tools.ast.binary" => {
            cfg.tools.ast.binary = match value {
                "unset" | "" => None,
                other => Some(other.to_string()),
            };
        }
        "tools.mcp.discovery" => {
            cfg.tools.mcp.discovery = Some(match value {
                "eager" => ka_engine::config::McpDiscovery::Eager,
                "lazy" => ka_engine::config::McpDiscovery::Lazy,
                "cli" => ka_engine::config::McpDiscovery::Cli,
                other => {
                    return Err(format!(
                        "-- tools.mcp.discovery: expected eager|lazy|cli, got {other:?}"
                    ));
                }
            });
        }
        "git.auto_commit" => cfg.git.auto_commit = Some(parse_bool(key, value)?),
        "git.commit_role" => {
            cfg.git.commit_role = match value {
                "unset" | "" => None,
                other => Some(other.to_string()),
            };
        }
        "git.trailers" => cfg.git.trailers = list(value),
        "permissions.allow" => cfg.permissions.allow = list(value),
        "permissions.profile" => {
            cfg.permissions.profile = match value {
                "unset" | "" => None,
                other => Some(other.to_string()),
            };
        }
        "permissions.prompt_policy" => {
            cfg.permissions.prompt_policy = Some(match value {
                "ask" => ka_engine::config::PromptPolicy::Ask,
                "deny" => ka_engine::config::PromptPolicy::Deny,
                other => {
                    return Err(format!("-- {key}: expected ask|deny, got {other:?}"));
                }
            });
        }
        "guards.spend_usd" => {
            let v: f64 = parse_value(key, value)?;
            if !v.is_finite() || v < 0.0 {
                return Err(format!(
                    "-- {key}: expected finite value >= 0.0, got {value:?}"
                ));
            }
            cfg.guards.spend_usd = Some(v);
        }
        "guards.context_pct" => {
            let pct: u64 = parse_value(key, value)?;
            if !(1..=100).contains(&pct) {
                return Err(format!(
                    "-- {key}: expected integer in 1..=100, got {value:?}"
                ));
            }
            cfg.guards.context_pct = Some(pct);
        }
        "guards.auto_review" => cfg.guards.auto_review = Some(parse_bool(key, value)?),
        "guards.auto_review_tier" => {
            cfg.guards.auto_review_tier = Some(match value {
                "exec" => ka_engine::config::AutoReviewTier::Exec,
                "exec+write" => ka_engine::config::AutoReviewTier::ExecWrite,
                other => {
                    return Err(format!("-- {key}: expected exec|exec+write, got {other:?}"));
                }
            });
        }
        "guards.injection_check" => cfg.guards.injection_check = Some(parse_bool(key, value)?),
        "context.promote" => cfg.context.promote = Some(parse_bool(key, value)?),
        "context.prewalk" => cfg.context.prewalk = Some(parse_bool(key, value)?),
        "context.cache_warming" => {
            cfg.context.cache_warming = match value {
                "off" | "idle" => Some(value.to_string()),
                "unset" | "" => None,
                other => {
                    return Err(format!("-- {key}: expected off|idle, got {other:?}"));
                }
            };
        }
        "context.cache_firewall" => cfg.context.cache_firewall = Some(parse_bool(key, value)?),
        "context.model_meter" => cfg.context.model_meter = Some(parse_bool(key, value)?),
        "context.model_edit" => cfg.context.model_edit = Some(parse_bool(key, value)?),
        "context.max_active_tokens" => {
            cfg.context.max_active_tokens = match value {
                "off" | "unset" | "" => None,
                other => {
                    let cap: u32 = parse_value(key, other)?;
                    if cap < ka_engine::config::MIN_ACTIVE_TOKENS {
                        return Err(format!(
                            "-- context.max_active_tokens: must be >= {} (got {cap})",
                            ka_engine::config::MIN_ACTIVE_TOKENS
                        ));
                    }
                    Some(cap)
                }
            };
        }
        "context.autocompact_pct"
        | "context.idle_minutes"
        | "context.idle_compact_pct"
        | "context.recap_minutes" => {
            let parsed: Option<u64> = match value {
                "off" | "unset" | "" => None,
                other => Some(parse_value(key, other)?),
            };
            if let Some(pct) = parsed {
                if (key == "context.autocompact_pct" || key == "context.idle_compact_pct")
                    && !(1..=100).contains(&pct)
                {
                    return Err(format!(
                        "-- {key}: expected integer in 1..=100, got {value:?}"
                    ));
                }
            }
            match key {
                "context.autocompact_pct" => cfg.context.autocompact_pct = parsed,
                "context.idle_minutes" => cfg.context.idle_minutes = parsed,
                "context.idle_compact_pct" => cfg.context.idle_compact_pct = parsed,
                "context.recap_minutes" => cfg.context.recap_minutes = parsed,
                _ => unreachable!("matched arm"),
            }
        }
        "pokes.max" => cfg.pokes.max = Some(parse_value(key, value)?),
        "update.repo" => cfg.update.repo = Some(value.to_string()),
        "update.check" => {
            cfg.update.check = Some(match value {
                "startup" => ka_engine::config::UpdateCheck::Startup,
                "off" => ka_engine::config::UpdateCheck::Off,
                other => {
                    return Err(format!(
                        "-- update.check: expected startup|off, got {other:?}"
                    ));
                }
            });
        }
        "sandbox.mode" => {
            if value != "off" && value != "fs" {
                return Err(format!("-- sandbox.mode: expected off|fs, got {value:?}"));
            }
            cfg.sandbox.mode = Some(value.to_string());
        }
        "sandbox.net_allow_domains" => cfg.sandbox.net_allow_domains = list(value),
        "sandbox.net_deny_domains" => cfg.sandbox.net_deny_domains = list(value),
        "sandbox.protect_git_internals" => {
            cfg.sandbox.protect_git_internals = Some(parse_bool(key, value)?)
        }
        "snapshots.mode" => {
            cfg.snapshots.mode = Some(match value {
                "files" => ka_engine::config::SnapshotMode::Files,
                "git" => ka_engine::config::SnapshotMode::Git,
                other => {
                    return Err(format!(
                        "-- snapshots.mode: expected files|git, got {other:?}"
                    ));
                }
            });
        }
        "shell.env" => {
            let mode = match value {
                "all" => ShellEnvMode::All,
                "core" => ShellEnvMode::Core,
                "none" => ShellEnvMode::None,
                other => {
                    return Err(format!(
                        "-- shell.env: expected all|core|none, got {other:?}"
                    ));
                }
            };
            cfg.shell.env = Some(mode);
        }
        "shell.env_keep" => cfg.shell.env_keep = list(value),
        "shell.persistent" => cfg.shell.persistent = Some(parse_bool(key, value)?),
        "workspace.extra_dirs" => cfg.workspace.extra_dirs = list(value),
        "worktree.base_ref" => {
            cfg.worktree.base_ref = Some(match value {
                "head" => ka_engine::config::WorktreeBaseRef::Head,
                "fresh" => ka_engine::config::WorktreeBaseRef::Fresh,
                other => {
                    return Err(format!(
                        "-- worktree.base_ref: expected head|fresh, got {other:?}"
                    ));
                }
            });
        }
        "lsp.enable" => cfg.lsp.enable = Some(parse_bool(key, value)?),
        "lsp.write_through" => cfg.lsp.write_through = Some(parse_bool(key, value)?),
        "debug.enable" => cfg.debug.enable = Some(parse_bool(key, value)?),
        "verify.test" => cfg.verify.test = Some(value.to_string()),
        "verify.require_fresh_pass" => {
            cfg.verify.require_fresh_pass = Some(parse_bool(key, value)?)
        }
        "verify.max_honesty_retries" => {
            cfg.verify.max_honesty_retries = Some(parse_value(key, value)?)
        }
        "spec.contract" => cfg.spec.contract = Some(value.to_string()),
        "delegate.team_max" => cfg.delegate.team_max = Some(parse_value(key, value)?),
        "code.timeout_ms" => {
            let ms: u64 = parse_value(key, value)?;
            if ms == 0 {
                return Err(format!("-- {key}: must be >= 1"));
            }
            cfg.code.timeout_ms = Some(ms);
        }
        "code.memory_mb" => {
            let mb: u32 = parse_value(key, value)?;
            if mb == 0 {
                return Err(format!("-- {key}: must be >= 1"));
            }
            cfg.code.memory_mb = Some(mb);
        }
        "code.interactive_asks" => cfg.code.interactive_asks = Some(parse_bool(key, value)?),
        "routing.explore_effort" | "routing.edit_effort" | "routing.debug_effort" => {
            let parsed = match value {
                "unset" | "" => None,
                other => parse_effort(Some(other))?,
            };
            match key {
                "routing.explore_effort" => cfg.routing.explore_effort = parsed,
                "routing.edit_effort" => cfg.routing.edit_effort = parsed,
                "routing.debug_effort" => cfg.routing.debug_effort = parsed,
                _ => unreachable!("matched arm"),
            }
        }
        "routing.escalate.to" => {
            cfg.routing.escalate.to = match value {
                "unset" | "" => None,
                other => Some(other.to_string()),
            };
        }
        "routing.escalate.on" => {
            let triggers = list(value);
            for trigger in &triggers {
                let ok = trigger == "doom_loop"
                    || trigger
                        .strip_prefix("verify_fail_streak:")
                        .and_then(|n| n.parse::<u32>().ok())
                        .is_some_and(|n| n >= 1);
                if !ok {
                    return Err(format!(
                        "-- {key}: unknown trigger {trigger:?} (expected \"doom_loop\" or \"verify_fail_streak:<N>\" with N >= 1)"
                    ));
                }
            }
            cfg.routing.escalate.on = triggers;
        }
        "routing.escalate.return_on" => {
            let mode = match value {
                "unset" | "" => None,
                "verify_pass" | "turn_end" | "never" => Some(value.to_string()),
                other => {
                    return Err(format!(
                        "-- {key}: expected verify_pass|turn_end|never, got {other:?}"
                    ));
                }
            };
            cfg.routing.escalate.return_on = mode;
        }
        "routing.escalate.max_escalations" => {
            cfg.routing.escalate.max_escalations = Some(parse_value(key, value)?)
        }
        "history.persistence" => {
            cfg.history.persistence = Some(match value {
                "all" => ka_engine::config::HistoryPersistence::All,
                "none" => ka_engine::config::HistoryPersistence::None,
                other => {
                    return Err(format!("-- {key}: expected all|none, got {other:?}"));
                }
            });
        }
        "history.max_bytes" => {
            cfg.history.max_bytes = match value {
                "unset" | "off" | "" => None,
                other => Some(parse_value(key, other)?),
            };
        }
        "prompt.identity_file" => cfg.prompt.identity_file = Some(value.to_string()),
        "prompt.identity_inline" => cfg.prompt.identity_inline = Some(value.to_string()),
        "generate_image.provider" => {
            cfg.generate_image.provider = match value {
                "unset" | "" => None,
                other => Some(other.to_string()),
            };
        }
        "generate_image.api_key_env" => {
            cfg.generate_image.api_key_env = match value {
                "unset" | "" => None,
                other => Some(other.to_string()),
            };
        }
        "generate_image.model" => {
            cfg.generate_image.model = match value {
                "unset" | "" => None,
                other => Some(other.to_string()),
            };
        }
        "generate_image.output_dir" => {
            cfg.generate_image.output_dir = match value {
                "unset" | "" => None,
                other => Some(other.to_string()),
            };
        }
        "generate_image.base_url" => {
            cfg.generate_image.base_url = match value {
                "unset" | "" => None,
                other => Some(other.to_string()),
            };
        }
        "features.disable" => cfg.features.disable = list(value),
        "features.allow" => cfg.features.allow = list(value),
        "project_doc_fallback_filenames" => cfg.project_doc_fallback_filenames = list(value),
        "fallback.models" => cfg.fallback.models = list(value),
        "sandbox.allow_write" => cfg.sandbox.allow_write = list(value),
        "telemetry.otlp_endpoint" => {
            cfg.telemetry.otlp_endpoint = match value {
                "off" | "unset" | "" => None,
                other => {
                    if !other.starts_with("http://") && !other.starts_with("https://") {
                        return Err(format!(
                            "-- telemetry.otlp_endpoint: expected http:// or https:// URL, got {other:?}"
                        ));
                    }
                    Some(other.to_string())
                }
            };
        }
        "telemetry.file" => {
            cfg.telemetry.file = match value {
                "off" | "unset" | "" => None,
                other => Some(PathBuf::from(other)),
            };
        }
        "telemetry.service_name" => {
            cfg.telemetry.service_name = match value {
                "unset" | "" => None,
                other => Some(other.to_string()),
            };
        }
        "telemetry.include_content" => {
            cfg.telemetry.include_content = Some(parse_bool(key, value)?);
        }
        "telemetry.otlp_headers" => {
            let mut headers: Vec<(String, String)> = Vec::new();
            for item in value.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let Some((name, val)) = item.split_once('=') else {
                    return Err(format!(
                        "-- {key}: expected comma-separated name=value pairs, got {item:?}"
                    ));
                };
                let name = name.trim();
                let val = val.trim();
                if name.is_empty()
                    || name.contains('\r')
                    || name.contains('\n')
                    || name.contains(':')
                {
                    return Err(format!("-- {key}: invalid header name {name:?}"));
                }
                if val.contains('\r') || val.contains('\n') {
                    return Err(format!(
                        "-- {key}: header {name:?} value must not contain newlines"
                    ));
                }
                headers.push((name.to_string(), val.to_string()));
            }
            cfg.telemetry.otlp_headers = headers;
        }
        "classifier.model" => {
            cfg.classifier.model = match value {
                "off" | "unset" | "" => None,
                other => Some(other.to_string()),
            };
        }
        "classifier.soft_deny_threshold" => {
            let v: f64 = parse_value(key, value)?;
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(format!(
                    "-- {key}: expected float in 0.0..=1.0, got {value:?}"
                ));
            }
            if check_cross {
                let hard = cfg.classifier.effective_hard_deny_threshold();
                if hard < v {
                    return Err(format!(
                        "-- {key}: soft_deny_threshold ({v}) exceeds hard_deny_threshold ({hard})"
                    ));
                }
            }
            cfg.classifier.soft_deny_threshold = Some(v);
        }
        "classifier.hard_deny_threshold" => {
            let v: f64 = parse_value(key, value)?;
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(format!(
                    "-- {key}: expected float in 0.0..=1.0, got {value:?}"
                ));
            }
            if check_cross {
                let soft = cfg.classifier.effective_soft_deny_threshold();
                if v < soft {
                    return Err(format!(
                        "-- {key}: hard_deny_threshold ({v}) must be >= soft_deny_threshold ({soft})"
                    ));
                }
            }
            cfg.classifier.hard_deny_threshold = Some(v);
        }
        "classifier.domains" => {
            let domains = list(value);
            for d in &domains {
                if !ka_engine::config::CLASSIFIER_DOMAINS.contains(&d.as_str()) {
                    return Err(format!(
                        "-- {key}: unknown domain {d:?} (expected one of: {})",
                        ka_engine::config::CLASSIFIER_DOMAINS.join(", ")
                    ));
                }
            }
            cfg.classifier.domains = domains;
        }
        "classifier.timeout_ms" => {
            let ms: u64 = parse_value(key, value)?;
            if ms == 0 {
                return Err(format!("-- {key}: must be >= 1"));
            }
            cfg.classifier.timeout_ms = Some(ms);
        }
        "metrics.local_log" => {
            cfg.metrics.local_log = Some(parse_bool(key, value)?);
        }
        other => {
            // known_config_key is the gatekeeper: reaching here with an
            // unlisted key means the table and the const drifted
            unreachable!("key {other:?} passed known_config_key but has no arm");
        }
    }
    Ok(())
}

/// Every key `ka config set` / the `KA_*` env layer accepts. The
/// union-by-name and priority semantics live in `Config::overlay`
/// (CFG-03); this table only gates spelling. Keep in sync with
/// `apply_config_key` — the drift test proves it.
const KNOWN_CONFIG_KEYS: &[&str] = &[
    "model",
    "posture",
    "effort",
    "mode",
    "service_tier",
    "max_steps",
    "cwd",
    "roles.default",
    "roles.fast",
    "shell.env",
    "shell.env_keep",
    "shell.persistent",
    "workspace.extra_dirs",
    "worktree.base_ref",
    "tui.header_glyph",
    "tui.bell",
    "tui.notify",
    "tui.mouse",
    "tui.herdr",
    "tui.theme",
    "tui.title",
    "tui.osc_resume",
    "tui.status_line",
    "tui.notify_on",
    "tui.notify_unfocused",
    "tui.diff_dock",
    "tui.diff_budget_lines",
    "tui.image_preview",
    "tools.max_parallel",
    "tools.bash.background_after_ms",
    "tools.bash.output_filter",
    "tools.read.max_image_mb",
    "tools.read.line_hashes",
    "tools.web.allow_private_hosts",
    "tools.mcp.discovery",
    "tools.ast.binary",
    "git.auto_commit",
    "git.commit_role",
    "git.trailers",
    "permissions.allow",
    "permissions.profile",
    "permissions.prompt_policy",
    "guards.spend_usd",
    "guards.context_pct",
    "guards.auto_review",
    "guards.auto_review_tier",
    "guards.injection_check",
    "context.promote",
    "context.prewalk",
    "context.cache_warming",
    "context.cache_firewall",
    "context.model_meter",
    "context.model_edit",
    "context.max_active_tokens",
    "context.autocompact_pct",
    "context.idle_minutes",
    "context.idle_compact_pct",
    "context.recap_minutes",
    "pokes.max",
    "update.repo",
    "update.check",
    "sandbox.mode",
    "sandbox.allow_write",
    "sandbox.net_allow_domains",
    "sandbox.net_deny_domains",
    "sandbox.protect_git_internals",
    "snapshots.mode",
    "lsp.enable",
    "lsp.write_through",
    "debug.enable",
    "verify.test",
    "verify.require_fresh_pass",
    "verify.max_honesty_retries",
    "spec.contract",
    "prompt.identity_file",
    "prompt.identity_inline",
    "generate_image.provider",
    "generate_image.api_key_env",
    "generate_image.model",
    "generate_image.output_dir",
    "generate_image.base_url",
    "delegate.team_max",
    "code.timeout_ms",
    "code.memory_mb",
    "code.interactive_asks",
    "routing.explore_effort",
    "routing.edit_effort",
    "routing.debug_effort",
    "routing.escalate.to",
    "routing.escalate.on",
    "routing.escalate.return_on",
    "routing.escalate.max_escalations",
    "history.persistence",
    "history.max_bytes",
    "features.disable",
    "features.allow",
    "project_doc_fallback_filenames",
    "fallback.models",
    "telemetry.otlp_endpoint",
    "telemetry.otlp_headers",
    "telemetry.file",
    "telemetry.service_name",
    "telemetry.include_content",
    "classifier.model",
    "classifier.soft_deny_threshold",
    "classifier.hard_deny_threshold",
    "classifier.domains",
    "classifier.timeout_ms",
    "metrics.local_log",
];

/// Whether a key spelling is settable at all (set table / env layer).
fn known_config_key(key: &str) -> bool {
    KNOWN_CONFIG_KEYS.contains(&key)
}

/// `--profile <name>` layer path: `~/.config/ka/profiles/<name>.toml`,
/// loaded between the user layer and the project layer.
fn profile_layer_path(name: &str) -> Result<PathBuf, String> {
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(format!(
            "--profile {name:?}: profile names are [a-zA-Z0-9_-] (they name a file)"
        ));
    }
    // the REAL user dir: profiles stay readable under --ephemeral /
    // --ignore-user-config, where only the writers are redirected
    let dir = ka_engine::config::user_config_dir().join("profiles");
    Ok(dir.join(format!("{name}.toml")))
}

/// Print one key's effective value from the resolved config chain —
/// the same table as [`apply_config_key`].
fn config_get(cfg: &Config, key: &str) -> Result<String, String> {
    let s = |v: &Option<String>| v.clone().unwrap_or_else(|| "(unset)".into());
    match key {
        "model" => Ok(s(&cfg.model)),
        "posture" => Ok(match cfg.effective_posture() {
            ka_engine::config::Posture::Standard => "standard",
            ka_engine::config::Posture::Minimal => "minimal",
            ka_engine::config::Posture::Local => "local",
        }
        .to_string()),
        "effort" => Ok(cfg
            .effort
            .map(|e| format!("{e:?}").to_lowercase())
            .unwrap_or_else(|| "(unset)".into())),
        "mode" => Ok(format!("{:?}", cfg.effective_mode()).to_lowercase()),
        "service_tier" => Ok(s(&cfg.service_tier)),
        "max_steps" => Ok(cfg.effective_max_steps().to_string()),
        "cwd" => Ok(s(&cfg.cwd)),
        "roles.default" => Ok(s(&cfg.roles.default)),
        "roles.fast" => Ok(s(&cfg.roles.fast)),
        "tui.header_glyph" => Ok(s(&cfg.tui.header_glyph)),
        "tui.bell" => Ok(cfg.effective_bell().to_string()),
        "tui.notify" => Ok(s(&cfg.tui.notify)),
        "tui.mouse" => Ok(if cfg.effective_mouse_capture() {
            "capture"
        } else {
            "native"
        }
        .to_string()),
        "tui.herdr" => Ok(cfg.tui.herdr.unwrap_or(false).to_string()),
        "tui.theme" => Ok(s(&cfg.tui.theme)),
        "tui.title" => Ok(cfg.tui.title.unwrap_or(true).to_string()),
        "tui.osc_resume" => Ok(cfg.tui.osc_resume.unwrap_or(true).to_string()),
        "tui.status_line" => Ok(cfg
            .tui
            .status_line
            .as_ref()
            .map(|v| v.join(","))
            .unwrap_or_else(|| "(default)".into())),
        "tui.notify_on" => Ok(cfg
            .tui
            .notify_on
            .as_ref()
            .map(|v| v.join(","))
            .unwrap_or_else(|| "(default)".into())),
        "tui.notify_unfocused" => Ok(cfg.tui.notify_unfocused.unwrap_or(false).to_string()),
        "tui.image_preview" => Ok(match cfg.effective_image_preview() {
            ka_engine::config::ImagePreviewMode::Auto => "auto",
            ka_engine::config::ImagePreviewMode::Kitty => "kitty",
            ka_engine::config::ImagePreviewMode::Iterm2 => "iterm2",
            ka_engine::config::ImagePreviewMode::Sixel => "sixel",
            ka_engine::config::ImagePreviewMode::Off => "off",
        }
        .to_string()),
        "tui.diff_dock" => Ok(cfg.effective_diff_dock().to_string()),
        "tui.diff_budget_lines" => Ok(cfg
            .tui
            .diff_budget_lines
            .map(|v| v.to_string())
            .unwrap_or_else(|| "(unset)".into())),
        "tools.max_parallel" => Ok(cfg
            .effective_max_parallel_tools()
            .map(|v| v.to_string())
            .unwrap_or_else(|| "unbounded".into())),
        "tools.bash.background_after_ms" => {
            Ok(cfg.effective_bash_background_after_ms().to_string())
        }
        "tools.bash.output_filter" => Ok(cfg.effective_bash_output_filter().to_string()),
        "tools.read.max_image_mb" => Ok(cfg.effective_max_image_mb().to_string()),
        "tools.read.line_hashes" => Ok(cfg.effective_read_line_hashes().to_string()),
        "tools.web.allow_private_hosts" => Ok(cfg.effective_web_allow_private().to_string()),
        "tools.ast.binary" => Ok(s(&cfg.tools.ast.binary)),
        "tools.mcp.discovery" => Ok(match cfg.effective_mcp_discovery() {
            ka_engine::config::McpDiscovery::Eager => "eager",
            ka_engine::config::McpDiscovery::Lazy => "lazy",
            ka_engine::config::McpDiscovery::Cli => "cli",
        }
        .to_string()),
        "git.auto_commit" => Ok(cfg.git.auto_commit.unwrap_or(false).to_string()),
        "git.commit_role" => Ok(s(&cfg.git.commit_role)),
        "git.trailers" => Ok(cfg.git.trailers.join(",")),
        "permissions.allow" => Ok(cfg.permissions.allow.join(",")),
        "permissions.profile" => Ok(s(&cfg.permissions.profile)),
        "permissions.prompt_policy" => Ok(match cfg.effective_prompt_policy() {
            ka_engine::config::PromptPolicy::Ask => "ask",
            ka_engine::config::PromptPolicy::Deny => "deny",
        }
        .to_string()),
        "guards.spend_usd" => Ok(cfg
            .guards
            .spend_usd
            .map(|v| v.to_string())
            .unwrap_or_else(|| "(unset)".into())),
        "guards.context_pct" => Ok(cfg
            .guards
            .context_pct
            .map(|v| v.to_string())
            .unwrap_or_else(|| "(unset)".into())),
        "guards.auto_review" => Ok(cfg.guards.auto_review.unwrap_or(false).to_string()),
        "guards.auto_review_tier" => Ok(match cfg.guards.auto_review_tier.unwrap_or_default() {
            ka_engine::config::AutoReviewTier::Exec => "exec",
            ka_engine::config::AutoReviewTier::ExecWrite => "exec+write",
        }
        .to_string()),
        "guards.injection_check" => Ok(cfg.guards.injection_check.unwrap_or(false).to_string()),
        "context.promote" => Ok(cfg.effective_context_promote().to_string()),
        "context.prewalk" => Ok(cfg.context.prewalk.unwrap_or(false).to_string()),
        "context.cache_warming" => Ok(cfg.effective_cache_warming().to_string()),
        "context.cache_firewall" => Ok(cfg.effective_cache_firewall().to_string()),
        "context.model_meter" => Ok(cfg.effective_model_meter().to_string()),
        "context.model_edit" => Ok(cfg.effective_model_edit().to_string()),
        "context.max_active_tokens" => Ok(cfg
            .context
            .max_active_tokens
            .map(|v| v.to_string())
            .unwrap_or_else(|| "off".into())),
        "context.autocompact_pct" => Ok(cfg
            .effective_autocompact_pct()
            .map(|v| v.to_string())
            .unwrap_or_else(|| {
                if cfg.effective_autocompact_overflow_only() {
                    "overflow only".into()
                } else {
                    "default".into()
                }
            })),
        "context.idle_minutes" => Ok(cfg
            .context
            .idle_minutes
            .map(|v| v.to_string())
            .unwrap_or_else(|| "off".into())),
        "context.idle_compact_pct" => Ok(cfg
            .context
            .idle_compact_pct
            .map(|v| v.to_string())
            .unwrap_or_else(|| "off".into())),
        "context.recap_minutes" => Ok(cfg
            .context
            .recap_minutes
            .map(|v| v.to_string())
            .unwrap_or_else(|| "off".into())),
        "pokes.max" => Ok(cfg.effective_pokes_max().to_string()),
        "update.repo" => Ok(s(&cfg.update.repo)),
        "update.check" => Ok(match cfg.update.effective_check() {
            ka_engine::config::UpdateCheck::Startup => "startup".into(),
            ka_engine::config::UpdateCheck::Off => "off".into(),
        }),
        "sandbox.mode" => Ok(s(&cfg.sandbox.mode)),
        "snapshots.mode" => Ok(match cfg.effective_snapshot_mode() {
            ka_engine::config::SnapshotMode::Files => "files",
            ka_engine::config::SnapshotMode::Git => "git",
        }
        .to_string()),
        "shell.env" => Ok(match cfg.shell.env {
            Some(ShellEnvMode::All) | None => "all".into(),
            Some(ShellEnvMode::Core) => "core".into(),
            Some(ShellEnvMode::None) => "none".into(),
        }),
        "shell.env_keep" => Ok(cfg.shell.env_keep.join(",")),
        "shell.persistent" => Ok(cfg.shell.persistent.unwrap_or(false).to_string()),
        "workspace.extra_dirs" => Ok(cfg.workspace.extra_dirs.join(",")),
        "worktree.base_ref" => Ok(match cfg.effective_worktree_base_ref() {
            ka_engine::config::WorktreeBaseRef::Head => "head",
            ka_engine::config::WorktreeBaseRef::Fresh => "fresh",
        }
        .to_string()),
        "lsp.enable" => Ok(cfg.lsp.enable.unwrap_or(false).to_string()),
        "lsp.write_through" => Ok(cfg.lsp.write_through.unwrap_or(false).to_string()),
        "debug.enable" => Ok(cfg.debug.enable.unwrap_or(false).to_string()),
        "verify.test" => Ok(s(&cfg.verify.test)),
        "verify.require_fresh_pass" => Ok(cfg.verify.effective_require_fresh_pass().to_string()),
        "verify.max_honesty_retries" => Ok(cfg.verify.effective_max_honesty_retries().to_string()),
        "spec.contract" => Ok(s(&cfg.spec.contract)),
        "prompt.identity_file" => Ok(s(&cfg.prompt.identity_file)),
        "prompt.identity_inline" => Ok(s(&cfg.prompt.identity_inline)),
        "generate_image.provider" => Ok(s(&cfg.generate_image.provider)),
        "generate_image.api_key_env" => Ok(s(&cfg.generate_image.api_key_env)),
        "generate_image.model" => Ok(s(&cfg.generate_image.model)),
        "generate_image.output_dir" => Ok(s(&cfg.generate_image.output_dir)),
        "generate_image.base_url" => Ok(s(&cfg.generate_image.base_url)),
        "delegate.team_max" => Ok(cfg.effective_team_max().to_string()),
        "code.timeout_ms" => Ok(cfg.code.effective_timeout_ms().to_string()),
        "code.memory_mb" => Ok(cfg.code.effective_memory_mb().to_string()),
        "code.interactive_asks" => Ok(cfg.code.interactive_asks.unwrap_or(false).to_string()),
        "routing.explore_effort" => Ok(cfg
            .routing
            .explore_effort
            .map(|e| format!("{e:?}").to_lowercase())
            .unwrap_or_else(|| "(unset)".into())),
        "routing.edit_effort" => Ok(cfg
            .routing
            .edit_effort
            .map(|e| format!("{e:?}").to_lowercase())
            .unwrap_or_else(|| "(unset)".into())),
        "routing.debug_effort" => Ok(cfg
            .routing
            .debug_effort
            .map(|e| format!("{e:?}").to_lowercase())
            .unwrap_or_else(|| "(unset)".into())),
        "routing.escalate.to" => Ok(s(&cfg.routing.escalate.to)),
        "routing.escalate.on" => Ok(cfg.routing.escalate.on.join(",")),
        "routing.escalate.return_on" => Ok(cfg.routing.effective_return_on().to_string()),
        "routing.escalate.max_escalations" => {
            Ok(cfg.routing.effective_max_escalations().to_string())
        }
        "history.persistence" => Ok(match cfg.effective_history_persistence() {
            ka_engine::config::HistoryPersistence::All => "all",
            ka_engine::config::HistoryPersistence::None => "none",
        }
        .to_string()),
        "history.max_bytes" => Ok(cfg
            .history
            .max_bytes
            .map(|v| v.to_string())
            .unwrap_or_else(|| "(unset)".into())),
        "features.disable" => Ok(cfg.features.disable.join(",")),
        "features.allow" => {
            let allow = cfg.effective_features_allow();
            Ok(if allow.is_empty() {
                "(all tools)".into()
            } else {
                allow.join(",")
            })
        }
        "project_doc_fallback_filenames" => Ok(cfg.project_doc_fallback_filenames.join(",")),
        "fallback.models" => Ok(cfg.fallback.models.join(",")),
        "sandbox.allow_write" => Ok(cfg.sandbox.allow_write.join(",")),
        "sandbox.net_allow_domains" => Ok(cfg.sandbox.net_allow_domains.join(",")),
        "sandbox.net_deny_domains" => Ok(cfg.sandbox.net_deny_domains.join(",")),
        "sandbox.protect_git_internals" => Ok(cfg
            .sandbox
            .protect_git_internals
            .unwrap_or(true)
            .to_string()),
        "telemetry.otlp_endpoint" => Ok(s(&cfg.telemetry.otlp_endpoint)),
        "telemetry.otlp_headers" => Ok(cfg
            .telemetry
            .otlp_headers
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(",")),
        "telemetry.file" => Ok(cfg
            .telemetry
            .file
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "(unset)".into())),
        "telemetry.service_name" => Ok(cfg.telemetry.effective_service_name().to_string()),
        "telemetry.include_content" => Ok(cfg.telemetry.effective_include_content().to_string()),
        "classifier.model" => Ok(s(&cfg.classifier.model)),
        "classifier.soft_deny_threshold" => {
            Ok(cfg.classifier.effective_soft_deny_threshold().to_string())
        }
        "classifier.hard_deny_threshold" => {
            Ok(cfg.classifier.effective_hard_deny_threshold().to_string())
        }
        "classifier.domains" => Ok(cfg.classifier.domains.join(",")),
        "classifier.timeout_ms" => Ok(cfg.classifier.effective_timeout_ms().to_string()),
        "metrics.local_log" => Ok(cfg.metrics.effective_local_log().to_string()),
        other => Err(format!(
            "unknown key {other:?} — the settable table matches `ka config set`; \
list-of-table keys are file-edited only"
        )),
    }
}

/// Waypoint cwd match: exact first, then canonicalized — the same
/// directory reached by different mount spellings (`/mnt/c/Proj` vs
/// `/mnt/c/proj` under WSL's case-insensitive DrvFs, `C:\X` vs `c:\x`,
/// symlinked homes) must count, or `ka -c` misses the session the
/// terminal is actually in. Canonicalize fails on a missing dir → plain
/// inequality, matching the old exact-compare behavior.
fn same_dir(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (ka_engine::canonicalize(a), ka_engine::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

/// The working directory, `.` when it cannot be resolved.
fn current_dir() -> PathBuf {
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn trust_for_cwd(force: bool) -> bool {
    project_config_trusted(&current_dir(), force)
}

/// `project_doc_fallback_filenames` of the config layers that load
/// whether or not the project is trusted (see [`set_pre_trust_fallbacks`]).
static PRE_TRUST_FALLBACKS: parking_lot::Mutex<Vec<String>> = parking_lot::Mutex::new(Vec::new());

/// Record the instruction-file fallback names the trust gate must know
/// (see [`ungated_fallbacks`]): written before any gate runs — from the
/// CLI at dispatch, and again from `ka run`'s own flags.
fn set_pre_trust_fallbacks(configs: &[PathBuf], skip_user: bool, profile: Option<&str>) {
    let profile = profile.and_then(|name| profile_layer_path(name).ok());
    *PRE_TRUST_FALLBACKS.lock() = ungated_fallbacks(configs, skip_user, profile);
}

/// `project_doc_fallback_filenames` merged over the config layers that
/// load whether or not the project is trusted (user, profile,
/// `--config`, env) — never the project layer, which is itself gated
/// and so cannot make a project trustable. A broken layer errors for
/// real where the config loads; here it contributes nothing.
fn ungated_fallbacks(
    configs: &[PathBuf],
    skip_user: bool,
    profile: Option<PathBuf>,
) -> Vec<String> {
    load_config(
        configs,
        None,
        None,
        None,
        &FeatureFlags::default(),
        skip_user,
        profile,
    )
    .map(|cfg| cfg.project_doc_fallback_filenames)
    .unwrap_or_default()
}

fn pre_trust_fallbacks() -> Vec<String> {
    PRE_TRUST_FALLBACKS.lock().clone()
}

fn wire_str(w: ka_dialect::Wire) -> String {
    match w {
        ka_dialect::Wire::OpenaiChat => "openai_chat".to_string(),
        ka_dialect::Wire::OpenaiResponses => "openai_responses".to_string(),
        ka_dialect::Wire::AnthropicMessages => "anthropic_messages".to_string(),
        ka_dialect::Wire::GoogleGemini => "google_gemini".to_string(),
        ka_dialect::Wire::AwsBedrock => "aws_bedrock".to_string(),
    }
}

fn load_catalog(overlays: &[PathBuf]) -> Result<Catalog, String> {
    // Leaf-merge ALL user overlays against the embedded catalog in one
    // pass: plain `Catalog::parse` + `overlay` would hard-error on a
    // partial row (missing `wire`) and whole-row-replace the fields the
    // user did not mention (base_url, api_key_env, flags). Accumulating
    // the texts before the merge means file B's leaves compose with
    // file A's instead of reverting them to embedded.
    let texts: Vec<String> = overlays
        .iter()
        .map(|path| std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display())))
        .collect::<Result<Vec<_>, _>>()?;
    let str_refs: Vec<&str> = texts.iter().map(String::as_str).collect();
    // the runtime catalog a `ka models --update` refresh stored (fresh
    // versions only — `load_runtime_catalog` ignores stale or malformed
    // files) sits between the embedded rows and the user overlays
    let runtime = ka_dialect::dialects::load_runtime_catalog(&ka_strand::data_dir());
    // bare texts cannot name their file inside the merge; list the
    // candidate overlays so a syntax error is traceable to a file
    let catalog =
        ka_dialect::dialects::Catalog::merged_embedded_with_runtime(runtime.as_ref(), str_refs)
            .map_err(|e| {
                let files = overlays
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("catalog overlay failed ({files}): {e}")
            })?;
    Ok(catalog)
}

/// Headless auto-deny: pick the deny option of an ask, which by
/// convention is the last one. Hardcoding 2 was only right while every
/// ask had exactly three options.
fn deny_choice(questions: &[ka_protocol::AskQuestion]) -> usize {
    questions
        .first()
        .map_or(2, |q| q.options.len().saturating_sub(1))
}

async fn build_catalog(overlays: &[PathBuf], with_discovery: bool) -> Result<Catalog, String> {
    let mut catalog = load_catalog(overlays)?;
    if with_discovery {
        ka_dialect::discovery::overlay_discovered(&mut catalog).await;
    }
    Ok(catalog)
}

async fn dispatch(cli: Cli) -> Result<ExitCode, String> {
    // instruction-file fallback names decide what a project may load,
    // so the trust gate learns them up front — before any gate runs
    set_pre_trust_fallbacks(&cli.configs, cli.ignore_user_config, cli.profile.as_deref());
    // -i is a TUI-only affordance: refuse the combination instead of
    // silently dropping a user-typed prompt (and never spend a model
    // turn the user cannot see without an interactive terminal)
    if let Some(prompt) = cli.interactive_prompt.clone() {
        if cli.command.is_some() {
            return Err(format!(
                "-i only applies to the interactive TUI (no subcommand); \
                 pass the prompt to the subcommand instead — got {prompt:?}"
            ));
        }
        if !std::io::IsTerminal::is_terminal(&std::io::stdout()) {
            return Err("-i needs an interactive terminal; use `ka run` for headless".to_string());
        }
    }
    if cli.command.is_none() {
        return run_tui(cli).await;
    }
    let top_add_dirs = cli.add_dirs.clone();
    let cli = Cli {
        command: cli.command,
        continue_latest: cli.continue_latest,
        session: cli.session,
        model: cli.model,
        mode: cli.mode,
        disable: cli.disable,
        enable: cli.enable,
        sandbox: cli.sandbox,
        configs: cli.configs,
        dialects: cli.dialects,
        no_discovery: cli.no_discovery,
        trust: cli.trust,
        restore: cli.restore,
        safe_mode: cli.safe_mode,
        interactive_prompt: cli.interactive_prompt,
        effort: cli.effort,
        image: cli.image,
        offline: cli.offline,
        system_prompt: cli.system_prompt,
        tools: cli.tools,
        exclude_tools: cli.exclude_tools,
        ignore_user_config: cli.ignore_user_config,
        ignore_rules: cli.ignore_rules,
        ephemeral: cli.ephemeral,
        profile: cli.profile,
        posture: cli.posture,
        add_dirs: cli.add_dirs,
        prewalk: cli.prewalk,
        contract: cli.contract,
    };
    match cli.command {
        Some(CliCommand::Run {
            prompt,
            model,
            mode,
            disable,
            enable,
            sandbox,
            configs,
            dialects,
            no_discovery,
            continue_latest,
            session,
            trust,
            restore,
            schema,
            print,
            review,
            rpc,
            effort,
            image,
            offline,
            system_prompt,
            tools,
            exclude_tools,
            ignore_user_config,
            ignore_rules,
            ephemeral: _,
            profile,
            posture,
            add_dirs,
            prewalk,
            contract,
            out,
            max_turns,
            max_budget_usd,
            max_cost,
            warn_cost,
            max_time,
            record_cassette,
            play_cassette,
        }) => {
            // --review wraps the prompt (or a default) as a read-only
            // review of the working tree — same preset as /review
            let prompt = if review {
                Some(wrap_review_prompt(prompt.as_deref()))
            } else {
                prompt
            };
            let mode = if review && mode.is_none() {
                Some("readonly".to_string())
            } else {
                mode
            };
            let schema_value = match schema {
                Some(path) => {
                    let text = std::fs::read_to_string(&path)
                        .map_err(|e| format!("schema {}: {e}", path.display()))?;
                    let value: serde_json::Value = serde_json::from_str(&text)
                        .map_err(|e| format!("schema {}: invalid JSON: {e}", path.display()))?;
                    Some(value)
                }
                None => None,
            };
            let images = image_parts(&image)?;
            if !image.is_empty()
                && prompt.is_none()
                && std::io::IsTerminal::is_terminal(&std::io::stdin())
            {
                return Err(
                    "--image needs a prompt: pass one positionally or pipe it on stdin".to_string(),
                );
            }
            // `ka run` carries its own --config/--profile/--ignore-user-config
            set_pre_trust_fallbacks(&configs, ignore_user_config, profile.as_deref());
            let features = feature_flags(disable, enable, sandbox, &exclude_tools)?;
            let mut add_dirs = add_dirs;
            for dir in &top_add_dirs {
                if !add_dirs.contains(dir) {
                    add_dirs.push(dir.clone());
                }
            }
            let opts = RunOpts {
                images,
                out,
                max_turns,
                max_budget_usd,
                max_cost,
                warn_cost,
                max_time,
                effort: parse_effort(effort.as_deref())?,
                system_prompt,
                tools_allow: tools,
                offline,
                ignore_user_config,
                ignore_rules,
                profile,
                posture: posture.as_deref().map(parse_posture_str).transpose()?,
                add_dirs,
                rpc,
                restore,
                prewalk,
                contract,
                record_cassette,
                play_cassette,
            };
            run_headless(
                prompt,
                model,
                mode,
                &configs,
                &dialects,
                !no_discovery,
                continue_latest,
                session,
                trust,
                schema_value,
                print,
                features,
                opts,
            )
            .await
        }
        Some(CliCommand::Acp { configs }) => {
            acp::run(&configs, &cli.dialects, !cli.no_discovery).await
        }
        #[cfg(feature = "index")]
        Some(CliCommand::Index) => {
            let db = ka_index::open_db(&ka_index::default_db_path())?;
            let dir = ka_data_dir_strands();
            let stats = ka_index::rebuild(&dir, &db)?;
            println!(
                "indexed {} strand file(s), skipped {} unchanged",
                stats.indexed, stats.skipped
            );
            Ok(ExitCode::SUCCESS)
        }
        #[cfg(feature = "index")]
        Some(CliCommand::Search {
            query,
            session,
            limit,
        }) => {
            let db = ka_index::open_db(&ka_index::default_db_path())?;
            let hits = ka_index::search(&db, &query, session.as_deref(), limit)?;
            if hits.is_empty() {
                println!("(no results)");
                return Ok(ExitCode::SUCCESS);
            }
            for h in hits {
                println!("{} [{}] {}: {}", h.session, h.role, h.ts, h.snippet);
            }
            Ok(ExitCode::SUCCESS)
        }
        Some(CliCommand::Serve {
            addr,
            token,
            configs,
        }) => serve::run(&addr, token, &configs, &cli.dialects, !cli.no_discovery).await,
        Some(CliCommand::Doctor { net, json, decay }) => {
            // key diagnostics answer for a session's ladder, so they
            // see the project `.env` exactly when a session would
            trusted_project_silent(&current_dir());
            doctor::run(net, json, decay, &cli.dialects, !cli.no_discovery).await
        }
        Some(CliCommand::Update { channel, check }) => {
            let trust = trust_for_cwd(false);
            let cfg = load_config(
                &[],
                None,
                None,
                trusted_project_cwd(trust),
                &FeatureFlags::default(),
                false,
                None,
            )?;
            let repo = cfg
                .update
                .repo
                .clone()
                .unwrap_or_else(|| update::DEFAULT_REPO.to_string());
            let message = update::run(&channel, check, &repo).await?;
            println!("{message}");
            Ok(ExitCode::SUCCESS)
        }
        Some(CliCommand::Models {
            no_discovery,
            dialects,
            query,
            update,
        }) => {
            if update {
                // models.dev speaks provider → models; the runtime catalog
                // wants `{version, dialects}` — convert before storing, so
                // a refresh is exactly what `load_catalog` merges at startup
                let raw = ka_dialect::dialects::fetch_models_dev()
                    .await
                    .map_err(|e| format!("models.dev fetch: {e}"))?;
                let catalog = ka_dialect::dialects::convert_models_dev_json(&raw)
                    .map_err(|e| format!("models.dev convert: {e}"))?;
                let rows = catalog
                    .get("dialects")
                    .and_then(serde_json::Value::as_object)
                    .map_or(0, |d| d.len());
                let root = ka_strand::data_dir();
                ka_dialect::dialects::store_runtime_catalog(&root, &catalog)
                    .map_err(|e| format!("store catalog: {e}"))?;
                println!(
                    "runtime catalog refreshed: {rows} models from models.dev stored at {} \
                     (loads ahead of the embedded rows, behind --dialects overlays)",
                    root.join("catalog.json").display()
                );
                return Ok(ExitCode::SUCCESS);
            }
            let mut catalog = load_catalog(&dialects)?;
            if !no_discovery {
                ka_dialect::discovery::overlay_discovered(&mut catalog).await;
            }
            let needle = query.as_deref().map(str::to_lowercase);
            let mut rows: Vec<(&String, &ka_dialect::Dialect)> = catalog
                .dialects
                .iter()
                .filter(|(id, _)| {
                    needle
                        .as_deref()
                        .is_none_or(|q| id.to_lowercase().contains(q))
                })
                .collect();
            rows.sort_by_key(|(id, _)| {
                let vendor = id.split('/').next().unwrap_or(id.as_str());
                (ka_dialect::providers::vendor_rank(vendor), (*id).clone())
            });
            for (id, d) in rows {
                println!(
                    "{:<34} {:<20} {:>9} {:>7}  {}",
                    id,
                    wire_str(d.wire),
                    d.context,
                    if d.priced {
                        format!("{:.2}", d.price.input_per_mtok)
                    } else {
                        "-".to_string()
                    },
                    d.api_key_env.as_deref().unwrap_or("-")
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        Some(CliCommand::Undo) => run_undo(),
        Some(CliCommand::Mcp { cmd }) => run_mcp(cmd).await,
        Some(CliCommand::McpServe { tools, read_only }) => {
            mcp_serve::run(mcp_serve::ServeOpts { tools, read_only }).await
        }
        Some(CliCommand::Agents) => run_agents(),
        Some(CliCommand::Providers) => {
            trusted_project_silent(&current_dir());
            run_providers()
        }
        Some(CliCommand::Init { no_import }) => run_init(no_import),
        Some(CliCommand::Action { cmd }) => action::run(cmd),
        Some(CliCommand::Schedule { cmd }) => schedule::run(cmd),
        Some(CliCommand::Race {
            prompt,
            models,
            variants,
            verify,
            merge,
            max_cost,
            json,
            configs,
        }) => {
            let merge_policy = if merge == "best" {
                race::MergePolicy::Best
            } else {
                race::MergePolicy::None
            };
            let project_cwd = trust_for_cwd(false)
                .then(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
            let base_cfg = load_config(
                &configs,
                None,
                None,
                project_cwd,
                &FeatureFlags::default(),
                false,
                None,
            )?;
            let catalog = build_catalog(&[], true).await?;
            race::run(race::RaceOpts {
                prompt,
                models,
                variants,
                verify,
                merge: merge_policy,
                max_cost,
                json,
                base_cfg,
                catalog,
            })
            .await
        }
        Some(CliCommand::Replay {
            strand,
            from,
            model,
            posture,
            verify,
            play_cassette,
            json,
            configs,
        }) => {
            let project_cwd = trust_for_cwd(false)
                .then(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
            let base_cfg = load_config(
                &configs,
                model.clone(),
                None,
                project_cwd,
                &FeatureFlags::default(),
                false,
                None,
            )?;
            let catalog = build_catalog(&[], play_cassette.is_none()).await?;
            replay::run(replay::ReplayOpts {
                strand,
                from_turn: from,
                model,
                posture,
                verify,
                play_cassette,
                json,
                base_cfg,
                catalog,
            })
            .await
        }
        Some(CliCommand::Audit { strand, last, json }) => {
            audit::run(audit::AuditOpts { strand, last, json })
        }
        Some(CliCommand::Anonymize { session, out, map }) => {
            anonymize::run(anonymize::AnonymizeOpts { session, out, map })
        }
        Some(CliCommand::Map {
            path,
            symbol,
            max_files,
            max_lines,
        }) => run_map(path, symbol, max_files, max_lines).await,
        Some(CliCommand::Recipe {
            name,
            vars,
            dry_run,
        }) => {
            let overrides = parse_var_overrides(&vars)?;
            recipes::run(&name, &overrides, dry_run).await
        }
        Some(CliCommand::Worktree { cmd }) => worktree::run(cmd),
        Some(CliCommand::Board {
            json,
            once,
            all_recent,
        }) => board::run(json, once, all_recent),
        Some(CliCommand::Sessions { json, archived }) => run_sessions_archived(json, archived),
        Some(CliCommand::Gc {
            dry_run,
            max_age_days,
        }) => run_gc(dry_run, max_age_days),
        Some(CliCommand::Session { cmd }) => run_session_mgmt(cmd),
        Some(CliCommand::Rewind { turns }) => run_rewind(turns).await,
        Some(CliCommand::Export {
            out,
            session,
            format,
            html,
            jsonl,
        }) => run_export(out, session, format.as_deref(), html, jsonl),
        Some(CliCommand::Receipt {
            strand,
            format,
            output,
        }) => run_receipt(strand, &format, output),
        Some(CliCommand::Skill { cmd }) => skills::run_skill(cmd),
        Some(CliCommand::Install { cmd }) => skills::run_install(cmd),
        Some(CliCommand::Import {
            format,
            path,
            project,
            user,
            dry_run,
        }) => {
            let layer = match (project, user) {
                (true, false) => Some(import::Layer::Project),
                (false, true) => Some(import::Layer::User),
                (false, false) => None,
                (true, true) => {
                    return Err("--project and --user are mutually exclusive".to_string());
                }
            };
            import::run(&format, &path, layer, dry_run)
        }
        Some(CliCommand::Sandbox { fs, command }) => run_sandbox(fs, &command, &top_add_dirs),
        Some(CliCommand::Queue {
            session,
            message,
            addr,
            token,
        }) => run_queue(&session, &message, &addr, token.as_deref()).await,
        Some(CliCommand::ImportSession { format, path, cwd }) => {
            let target = cwd
                .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
            let report = session_import::import_session(&format, &path, &target)?;
            println!(
                "imported {} record(s) ({} mapped, {} skipped) → {}",
                report.records,
                report.mapped,
                report.skipped,
                report.path.display()
            );
            for note in &report.notes {
                println!("note: {note}");
            }
            Ok(ExitCode::SUCCESS)
        }
        Some(CliCommand::Rules {
            cmd:
                RulesCommand::Check {
                    command,
                    tool,
                    configs,
                },
        }) => {
            let trust = trust_for_cwd(false);
            let cfg = load_config(
                &configs,
                None,
                None,
                trusted_project_cwd(trust),
                &FeatureFlags::default(),
                false,
                None,
            )?;
            let joined = command.join(" ");
            let rules = cfg.effective_rules();
            if rules.is_empty() {
                println!("no rules configured — the gate falls through to mode logic");
                return Ok(ExitCode::SUCCESS);
            }
            println!(
                "evaluating {} rule(s) for {} `{}`:",
                rules.len(),
                tool,
                joined
            );
            // the gate is first-match across the whole list: testing one
            // rule at a time (a one-element slice) identifies the match
            // without re-running the later rules as a suffix
            let mut matched: Option<(usize, &ka_engine::config::Rule)> = None;
            for (idx, rule) in rules.iter().enumerate() {
                if ka_engine::config::evaluate_rules(&rules[idx..=idx], &tool, &joined).is_some() {
                    matched = Some((idx, rule));
                    break;
                }
            }
            match matched {
                Some((idx, rule)) => {
                    println!(
                        "  rule #{}: {} {} → {}",
                        idx + 1,
                        rule.tool,
                        rule.pattern.as_deref().unwrap_or("(any)"),
                        match rule.verdict {
                            ka_engine::config::Verdict::Allow => "allow",
                            ka_engine::config::Verdict::Ask => "ask",
                            ka_engine::config::Verdict::Deny => "deny",
                        }
                    );
                    println!(
                        "  gate verdict: {}",
                        match rule.verdict {
                            ka_engine::config::Verdict::Allow => "allow (runs without asking)",
                            ka_engine::config::Verdict::Ask => "ask",
                            ka_engine::config::Verdict::Deny => "deny",
                        }
                    );
                }
                None => {
                    println!("  no rule matches — falls through to mode logic");
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Some(CliCommand::Rules {
            cmd:
                RulesCommand::Test {
                    file,
                    configs,
                    no_isolate,
                    hooks,
                    json,
                },
        }) => {
            let suite = rules_test::parse_suite_file(&file)?;
            let isolated = suite.isolate && !no_isolate;
            let hooks_enabled = suite.run_hooks || hooks;
            let cwd = std::env::current_dir().map_err(|e| format!("cwd: {e}"))?;
            let cfg = rules_test::load_test_config(
                &file,
                suite.config.as_deref(),
                &configs,
                &cwd,
                isolated,
                None,
            )?;
            let report = rules_test::evaluate_suite(
                &file.display().to_string(),
                &suite,
                &cfg,
                &cwd,
                isolated,
                hooks_enabled,
            );
            if json {
                let out = serde_json::to_string_pretty(&report)
                    .map_err(|e| format!("json serialize: {e}"))?;
                println!("{out}");
            } else {
                print!("{}", rules_test::format_human(&report));
            }
            if report.all_passed() {
                Ok(ExitCode::SUCCESS)
            } else {
                Ok(ExitCode::FAILURE)
            }
        }
        Some(CliCommand::Passport { cmd }) => run_passport(cmd).await,
        Some(CliCommand::Attach {
            session,
            addr,
            token,
        }) => attach::run(session, &addr, token).await,
        Some(CliCommand::Completions { shell }) => {
            print!("{}", completions_script(&shell)?);
            Ok(ExitCode::SUCCESS)
        }
        Some(CliCommand::Config { cmd }) => match cmd {
            ConfigCommand::Schema => {
                println!(
                    "{}",
                    Config::schema_json().map_err(|e| format!("schema: {e}"))?
                );
                Ok(ExitCode::SUCCESS)
            }
            ConfigCommand::Print { configs } => {
                let trust = trust_for_cwd(false);
                let cfg = load_config(
                    &configs,
                    None,
                    None,
                    trusted_project_cwd(trust),
                    &FeatureFlags::default(),
                    false,
                    None,
                )?;
                let text =
                    toml::to_string_pretty(&cfg).map_err(|e| format!("serialize config: {e}"))?;
                print!("{text}");
                Ok(ExitCode::SUCCESS)
            }
            ConfigCommand::Set { key, value } => {
                let path = config_set(&key, &value)?;
                println!("{} — set {key} = {value}", path.display());
                Ok(ExitCode::SUCCESS)
            }
            ConfigCommand::Get { key, configs } => {
                let trust = trust_for_cwd(false);
                let cfg = load_config(
                    &configs,
                    None,
                    None,
                    trusted_project_cwd(trust),
                    &FeatureFlags::default(),
                    false,
                    None,
                )?;
                let text = config_get(&cfg, &key)?;
                println!("{text}");
                Ok(ExitCode::SUCCESS)
            }
            ConfigCommand::Path => {
                println!(
                    "user:    {}",
                    ka_engine::config::user_config_path().display()
                );
                let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                let project = ka_engine::project_root(&cwd).join(".ka/ka.toml");
                let trusted = ka_engine::trust::project_trusted(&ka_engine::project_root(&cwd));
                println!(
                    "project: {} ({})",
                    project.display(),
                    if trusted { "trusted" } else { "untrusted" }
                );
                Ok(ExitCode::SUCCESS)
            }
        },
        #[cfg(target_os = "linux")]
        Some(CliCommand::KaSandboxExec { policy, argv }) => {
            match ka_sandbox::trampoline::exec_trampoline(&policy, &argv) {
                Ok(infallible) => match infallible {},
                Err(e) => Err(e),
            }
        }
        #[cfg(target_os = "linux")]
        Some(CliCommand::KaSandboxProxyBridge { sock, argv }) => {
            match ka_sandbox::trampoline::exec_proxy_bridge(&sock, &argv) {
                Ok(infallible) => match infallible {},
                Err(e) => Err(e),
            }
        }
        None => {
            Cli::command()
                .print_help()
                .map_err(|e| format!("help: {e}"))?;
            Ok(ExitCode::SUCCESS)
        }
    }
}
/// The `/review` preset as a headless prompt (focus: a base ref or a
/// review focus; default reviews against the default branch).
fn wrap_review_prompt(focus: Option<&str>) -> String {
    let base =
        "the repository's default branch — main or master, whichever exists; if neither, HEAD";
    let extra = focus.map(|f| format!("\nFocus: {f}")).unwrap_or_default();
    format!(
        "Review the current changes as a strict senior engineer — READ-ONLY, \
do not modify any files. Compare the working tree against {base} (git diff \
plus untracked files; read files for full context). Produce: (1) a one-line \
verdict (ship / fix first / blocked), (2) findings ordered blocker > major > \
minor > nit, each as `file:line — issue — concrete fix`, (3) what is missing \
(tests, docs, error handling).{extra}"
    )
}

/// Per-run options for `ka run` beyond the shared model/mode/features
/// flags: cost/time caps, output file, and session-shaping overrides
/// (effort, system prompt, tool allowlist). `offline` implies no
/// discovery and no web tools; `ignore_user_config` drops the user
/// config layer for this run.
#[derive(Debug, Default)]
struct RunOpts {
    images: Vec<ka_protocol::ImagePart>,
    out: Option<PathBuf>,
    max_turns: Option<u32>,
    max_budget_usd: Option<f64>,
    max_cost: Option<f64>,
    warn_cost: Option<f64>,
    max_time: Option<u64>,
    effort: Option<ka_protocol::Effort>,
    system_prompt: Option<String>,
    tools_allow: Vec<String>,
    offline: bool,
    ignore_user_config: bool,
    ignore_rules: bool,
    profile: Option<String>,
    posture: Option<ka_engine::config::Posture>,
    add_dirs: Vec<PathBuf>,
    rpc: bool,
    restore: bool,
    prewalk: bool,
    contract: Option<PathBuf>,
    record_cassette: Option<PathBuf>,
    play_cassette: Option<PathBuf>,
}

/// Exit code for a cost/time cap breach (distinct from abort=2 and
/// error=1 so scripts can tell "I hit my own cap" from failures).
const EXIT_CAP: u8 = 3;

#[allow(clippy::too_many_arguments)]
async fn run_headless(
    prompt: Option<String>,
    model: Option<String>,
    mode: Option<String>,
    configs: &[PathBuf],
    dialects: &[PathBuf],
    with_discovery: bool,
    continue_latest: bool,
    session: Option<String>,
    force_trust: bool,
    schema: Option<serde_json::Value>,
    print: String,
    features: FeatureFlags,
    opts: RunOpts,
) -> Result<ExitCode, String> {
    let trust = trust_for_cwd(force_trust);
    let startup_cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    skills::warn_lockfile_drift(&startup_cwd);
    let profile = match opts.profile.as_deref() {
        Some(name) => {
            let path = profile_layer_path(name)?;
            if !path.exists() {
                return Err(format!(
                    "--profile {name}: no profile file at {}",
                    path.display()
                ));
            }
            Some(path)
        }
        None => None,
    };
    publish_session_config(configs, profile.as_ref(), opts.ignore_user_config);
    let mut cfg = load_config(
        configs,
        model,
        mode,
        trusted_project_cwd(trust),
        &features,
        opts.ignore_user_config,
        profile,
    )?;
    let validated_contract = resolve_cli_contract(opts.contract.as_deref(), &startup_cwd)?;
    apply_run_opts(&mut cfg, &opts);
    if let Some(path) = validated_contract {
        cfg.spec.contract = Some(path.to_string_lossy().to_string());
    }
    let with_discovery = with_discovery && !opts.offline;
    let cfg_model = cfg.model.clone();
    let catalog = build_catalog(dialects, with_discovery).await?;
    let choice = if let Some(id) = session {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        resolve_session(&cwd, &id)?
    } else if continue_latest || opts.restore {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        match ka_engine::read_waypoint() {
            Some((way_cwd, path)) if same_dir(&way_cwd, &cwd) && path.exists() => {
                ka_engine::StrandChoice::Path(path)
            }
            _ => ka_engine::StrandChoice::Latest,
        }
    } else {
        ka_engine::StrandChoice::New
    };
    // --restore: resolve and inspect the strand file BEFORE spawning the
    // engine so we never race with attach_strand's recovery writes, and so
    // headless `--restore` refuses automatic replay when a non-idempotent
    // tool was interrupted mid-execution.
    let restore_path = if opts.restore {
        match &choice {
            ka_engine::StrandChoice::Path(p) | ka_engine::StrandChoice::Restore(p) => {
                Some(p.clone())
            }
            ka_engine::StrandChoice::Latest => {
                let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                ka_strand::latest(&cwd)
                    .map_err(|e| format!("listing strands: {e}"))?
                    .map(|s| s.path)
            }
            ka_engine::StrandChoice::New => None,
        }
    } else {
        None
    };
    let prompt = if opts.restore && !opts.rpc {
        let path = restore_path.ok_or("--restore: nothing to restore (no prior session)")?;
        let strand = ka_strand::StrandFile::open(&path)
            .map_err(|e| format!("--restore {}: {e}", path.display()))?;
        Some(headless_restore_prompt(&strand)?)
    } else {
        prompt
    };
    let mut otel =
        otel::OtelExporter::from_config(&cfg.telemetry, cfg.model.as_deref(), opts.offline, false);
    let mut handle = match (&opts.play_cassette, &opts.record_cassette) {
        (Some(_), Some(_)) => {
            return Err("--play-cassette and --record-cassette are mutually exclusive".to_string());
        }
        (Some(path), None) => ka_engine::spawn_with_cassette(
            cfg,
            catalog,
            choice,
            ka_engine::CassetteMode::Play(path.clone()),
        )?,
        (None, Some(path)) => ka_engine::spawn_with_cassette(
            cfg,
            catalog,
            choice,
            ka_engine::CassetteMode::Record(path.clone()),
        )?,
        (None, None) => spawn_full(cfg, catalog, choice),
    };
    if opts.rpc {
        // the stdin side of the protocol IS the prompt channel: reading
        // a prompt here would swallow the host's command lines
        return rpc_loop(handle, otel, cfg_model.unwrap_or_default()).await;
    }
    let prompt = match prompt {
        Some(p) => p,
        None => read_stdin()?,
    };
    if prompt.trim().is_empty() {
        return Err("empty prompt".to_string());
    }
    if let Some(exporter) = &mut otel {
        exporter.record_prompt(&prompt);
    }

    let prompt_title = truncate_str(&prompt, 60);
    handle
        .commands
        .send(Command::Prompt {
            allowed_tools: None,
            model: None,
            text: prompt,
            schema,
            images: opts.images,
            skills: Vec::new(),
        })
        .await
        .map_err(|_| "engine closed before prompt".to_string())?;

    let mut stdout = std::io::stdout().lock();
    let mut final_stop: Option<Stop> = None;
    let mut idle_seen = false;
    let mut final_text = String::new();
    let mut total_cost = 0.0f64;
    let mut sj = StreamJsonPrinter::with_model(cfg_model.clone());
    let run_cwd = std::env::current_dir().unwrap_or_default();
    let mut presence = board::PresenceTracker::start(
        format!("pid-{}", std::process::id()),
        &run_cwd,
        prompt_title,
        cfg_model.clone().unwrap_or_default(),
        None,
    );
    // wall-clock cap: on elapse the turn is aborted and the run exits
    // with the cap code, distinct from a user abort
    let deadline = opts.max_time.map(|s| {
        tokio::time::Instant::from_std(
            std::time::Instant::now() + std::time::Duration::from_secs(s),
        )
    });
    while let Some(event) = match deadline {
        Some(d) => tokio::time::timeout_at(d, handle.events.recv())
            .await
            .unwrap_or(None),
        None => handle.events.recv().await,
    } {
        if let Some(exporter) = &mut otel {
            exporter.on_event(&event);
        }
        presence.on_event(&event);
        // headless policy: permission asks auto-deny (last option = deny)
        if let Event::Ask { id, questions } = &event {
            handle
                .commands
                .send(Command::Answer {
                    question: id.clone(),
                    choice: deny_choice(questions),
                    edited_args: None,
                })
                .await
                .map_err(|_| "engine closed during ask")?;
        }
        match &event {
            Event::TurnFinished { stop, usage } => {
                final_stop = Some(*stop);
                total_cost += usage.cost;
            }
            Event::Idle => {
                idle_seen = true;
                break;
            }
            _ => {}
        }
        // every line `headless_sink` hands back is a complete NDJSON
        // line (trailing newline included): `write!`, never `writeln!`
        for line in headless_sink(&print, &event, &mut sj, &mut final_text)? {
            use std::io::Write;
            write!(stdout, "{line}").map_err(|e| format!("stdout: {e}"))?;
        }
        // text mode has no event stream: surface hard errors on stderr
        if print == "text" {
            if let Event::Error {
                message,
                retryable: false,
                ..
            } = &event
            {
                eprintln!("ka: {message}");
            }
        }
    }
    if deadline.is_some() && !idle_seen {
        // the timeout fired: abort whatever is still running and report
        // the cap (the events channel may still carry the abort's tail)
        let _ = handle.commands.send(Command::Abort).await;
        if let Some(exporter) = &mut otel {
            exporter.finish().await;
        }
        eprintln!("ka: --max-time reached; run aborted");
        return Ok(ExitCode::from(EXIT_CAP));
    }
    if let Some(exporter) = &mut otel {
        exporter.finish().await;
    }
    // stream-json: the terminating result line (after the loop so cost
    // and stop reason are final)
    if print == "stream-json" {
        for line in sj.finish(final_stop) {
            use std::io::Write;
            writeln!(stdout, "{line}").map_err(|e| format!("stdout: {e}"))?;
        }
    }
    // text: the final answer only — to --out when given, else stdout
    if print == "text" && !final_text.is_empty() {
        if let Some(out) = &opts.out {
            std::fs::write(out, &final_text)
                .map_err(|e| format!("--out {}: {e}", out.display()))?;
        } else {
            use std::io::Write;
            writeln!(stdout, "{final_text}").map_err(|e| format!("stdout: {e}"))?;
        }
    }
    std::io::Write::flush(&mut stdout).map_err(|e| format!("stdout: {e}"))?;
    if let Some(warn) = opts.warn_cost {
        if total_cost > warn {
            eprintln!("ka: cost ${warn:.2} exceeded (session: ${total_cost:.4})");
        }
    }
    if let Some(max) = opts.max_cost {
        if total_cost > max {
            eprintln!("ka: --max-cost ${max:.2} exceeded (session: ${total_cost:.4})");
            return Ok(ExitCode::from(EXIT_CAP));
        }
    }
    // the loop only exits without Idle when the events channel closed
    // (engine task gone) — same "no final stop" condition
    exit_code_for(final_stop, idle_seen, idle_seen)
}

/// Apply the run-level overrides onto the merged config, before spawn:
/// effort/system-prompt/tool-allowlist shape the session, the cost
/// budget rides the existing spend guard, max_turns caps steps, and
/// offline drops the web hands entirely.
/// `--posture <NAME>`: `standard` (the default), `minimal`, or `local`.
/// Resolve and strictly validate `--contract <PATH>` ahead of engine spawn so
/// a missing or malformed contract fails fast with exit code 1 and line info.
fn resolve_cli_contract(
    contract: Option<&Path>,
    startup_cwd: &Path,
) -> Result<Option<PathBuf>, String> {
    let Some(path) = contract else {
        return Ok(None);
    };
    let resolved = if path.is_absolute() {
        path.to_path_buf()
    } else {
        startup_cwd.join(path)
    };
    ka_engine::contract::load_contract(&resolved).map_err(|e| format!("--contract: {e}"))?;
    Ok(Some(resolved))
}

fn parse_posture_str(raw: &str) -> Result<ka_engine::config::Posture, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "standard" => Ok(ka_engine::config::Posture::Standard),
        "minimal" => Ok(ka_engine::config::Posture::Minimal),
        "local" => Ok(ka_engine::config::Posture::Local),
        other => Err(format!(
            "unknown posture {other:?} (expected standard|minimal|local)"
        )),
    }
}

fn apply_run_opts(cfg: &mut Config, opts: &RunOpts) {
    if let Some(posture) = opts.posture {
        cfg.posture = Some(posture);
    }
    if let Some(effort) = opts.effort {
        cfg.effort = Some(effort);
    }
    if let Some(text) = &opts.system_prompt {
        cfg.prompt.identity_inline = Some(text.clone());
    }
    if !opts.tools_allow.is_empty() {
        cfg.features.allow = opts.tools_allow.clone();
    }
    if let Some(budget) = opts.max_budget_usd {
        cfg.guards.spend_usd = Some(budget);
    }
    if let Some(turns) = opts.max_turns {
        cfg.max_steps = Some(turns);
    }
    if opts.ignore_rules {
        // `--ignore-rules`: [[rules]] tables, the active permission
        // profile, and the rule-file conventions all out (the
        // conventions gate is set in main before the runtime spawns);
        // hardstops are untouched. The profile deactivates without
        // being forgotten: its rules ride `effective_rules()` ahead of
        // `[[rules]]` and would silently stay in force otherwise.
        cfg.rules.clear();
        cfg.permissions.profile = None;
    }
    if opts.prewalk {
        cfg.context.prewalk = Some(true);
    }
    if let Some(path) = &opts.contract {
        cfg.spec.contract = Some(path.to_string_lossy().to_string());
    }
    for dir in &opts.add_dirs {
        let entry = dir.to_string_lossy().to_string();
        if !cfg.workspace.extra_dirs.contains(&entry) {
            cfg.workspace.extra_dirs.push(entry.clone());
        }
        if !cfg.sandbox.allow_write.contains(&entry) {
            cfg.sandbox.allow_write.push(entry);
        }
    }
    if opts.offline {
        cfg.update.check = Some(ka_engine::config::UpdateCheck::Off);
        let spec = "web".parse::<ka_protocol::FeatureSpec>();
        if let Ok(spec) = spec {
            let s = spec.to_string();
            if !cfg.features.disable.contains(&s) {
                cfg.features.disable.push(s);
            }
        }
    }
}

/// `ka sandbox <cmd>`: run one command under the session's sandbox
/// policy — the same bwrap/firejail/landlock wrapper bash children
/// get, exposed for scripts and CI. Exit code passes through.
fn run_sandbox(fs: bool, command: &[String], add_dirs: &[PathBuf]) -> Result<ExitCode, String> {
    if command.is_empty() {
        return Err(
            "ka sandbox: a command is required (e.g. `ka sandbox -- cargo build`)".to_string(),
        );
    }
    let trust = trust_for_cwd(false);
    let mut cfg = load_config(
        &[],
        None,
        None,
        trusted_project_cwd(trust),
        &FeatureFlags::default(),
        false,
        None,
    )?;
    let cwd = std::env::current_dir().map_err(|e| format!("cwd: {e}"))?;
    for dir in add_dirs {
        let entry = dir.to_string_lossy().to_string();
        if !cfg.workspace.extra_dirs.contains(&entry) {
            cfg.workspace.extra_dirs.push(entry);
        }
    }
    for dir in cfg.effective_workspace_extra_dirs(&cwd) {
        let entry = dir.to_string_lossy().to_string();
        if !cfg.sandbox.allow_write.contains(&entry) {
            cfg.sandbox.allow_write.push(entry);
        }
    }
    if fs {
        cfg.sandbox.mode = Some("fs".into());
    }
    let policy = ka_sandbox::policy_from_config(&cfg.sandbox.to_policy_config(), &cwd)?;
    if matches!(policy, ka_sandbox::Policy::Off) {
        return Err(
            "ka sandbox: the sandbox is off — set [sandbox] mode = \"fs\" or pass --fs".to_string(),
        );
    }
    let line = command.join(" ");
    let argv = ka_sandbox::wrap_command(&policy, &line, &cwd)?;
    // a domain-restricted policy started the loopback proxy (and its
    // bridge socket): the process is a one-shot, so the proxy is shut
    // down — and its socket directory removed — once the child is done
    let _proxy = ProxyShutdown;
    let (program, args) = argv.split_first().ok_or("empty sandbox argv")?;
    let status = std::process::Command::new(program)
        .args(args)
        .status()
        .map_err(|e| format!("spawn {program}: {e}"))?;
    Ok(status
        .code()
        .and_then(|c| u8::try_from(c).ok())
        .map(ExitCode::from)
        .unwrap_or(ExitCode::FAILURE))
}

/// Stops the process-global domain proxy when a one-shot command ends
/// (it lives in a static that is never dropped at exit).
struct ProxyShutdown;

impl Drop for ProxyShutdown {
    fn drop(&mut self) {
        ka_sandbox::proxy::stop_proxy();
    }
}

/// One blocking-ish HTTP/1.1 request against `ka serve` (queue's
/// client; Connection: close, bounded by a 10 s timeout).
async fn http_json_request(
    addr: &str,
    method: &str,
    path: &str,
    token: Option<&str>,
    body: Option<&str>,
) -> Result<(u16, String), String> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let sock = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        tokio::net::TcpStream::connect(addr),
    )
    .await
    .map_err(|_| format!("connect {addr}: timed out"))?
    .map_err(|e| format!("connect {addr}: {e}"))?;
    let (mut reader, mut writer) = sock.into_split();
    let body = body.unwrap_or("");
    let auth = token
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nAccept: */*\r\n\r\n{body}",
        body.len()
    );
    tokio::time::timeout(
        std::time::Duration::from_secs(10),
        writer.write_all(req.as_bytes()),
    )
    .await
    .map_err(|_| "write: timed out")?
    .map_err(|e| format!("write: {e}"))?;
    let mut buf = Vec::new();
    tokio::time::timeout(
        std::time::Duration::from_secs(10),
        reader.read_to_end(&mut buf),
    )
    .await
    .map_err(|_| "read: timed out")?
    .map_err(|e| format!("read: {e}"))?;
    let raw = String::from_utf8_lossy(&buf);
    let (head, resp_body) = raw
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response".to_string())?;
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| "malformed HTTP status".to_string())?;
    Ok((status, resp_body.to_string()))
}

/// `ka queue --session <id> --message <text>`: the write path against a
/// live `ka serve` — resolve the session by id prefix, memorable name
/// or title substring (unique match required), then POST the prompt.
async fn run_queue(
    session: &str,
    message: &str,
    addr: &str,
    token: Option<&str>,
) -> Result<ExitCode, String> {
    let token = token.map(String::from).or_else(|| {
        std::env::var("KA_SERVE_TOKEN")
            .ok()
            .filter(|t| !t.is_empty())
    });
    let (status, body) =
        http_json_request(addr, "GET", "/sessions", token.as_deref(), None).await?;
    if status != 200 {
        return Err(format!("queue: HTTP {status} listing sessions: {body}"));
    }
    let value: serde_json::Value =
        serde_json::from_str(&body).map_err(|e| format!("sessions: invalid JSON: {e}"))?;
    let list = value.as_array().ok_or("sessions: unexpected shape")?;
    let mut hits: Vec<(String, String)> = Vec::new();
    for s in list {
        let id = s.get("id").and_then(|v| v.as_str()).unwrap_or_default();
        let title = s.get("title").and_then(|v| v.as_str()).unwrap_or_default();
        let name = s.get("name").and_then(|v| v.as_str()).unwrap_or_default();
        let hit = id.starts_with(session)
            || (!name.is_empty() && name == session)
            || (!title.is_empty() && title.contains(session));
        if hit {
            hits.push((id.to_string(), format!("{title} [{id}]")));
        }
    }
    match hits.len() {
        0 => return Err(format!("queue: no live session matches {session:?}")),
        1 => {}
        _ => {
            let shown: Vec<String> = hits.iter().take(5).map(|(_, l)| l.clone()).collect();
            return Err(format!(
                "queue: ambiguous session {session:?} — {} candidate(s): {}",
                hits.len(),
                shown.join(", ")
            ));
        }
    }
    let (id, label) = &hits[0];
    let payload = serde_json::json!({ "text": message }).to_string();
    let (status, body) = http_json_request(
        addr,
        "POST",
        &format!("/sessions/{id}/prompt"),
        token.as_deref(),
        Some(&payload),
    )
    .await?;
    if status != 200 {
        return Err(format!("queue: HTTP {status}: {body}"));
    }
    println!("queued into {label}");
    Ok(ExitCode::SUCCESS)
}

/// CLI-15 · `ka run --rpc`: bidirectional JSONL protocol over stdio.
/// stdin carries one Command per line in the same serde shape the
/// NDJSON output uses (e.g. `{"Prompt":{"text":"..."}}`,
/// `{"Answer":{"question":"…","choice":0}}`, `{"Abort":null}`); stdout
/// carries the Event stream (one JSON object per line). Asks are NOT
/// auto-denied in this mode — the host decides. Ends when stdin closes
/// and the engine settles: a close while no turn is running ends the
/// run at once (an idle engine never speaks again — waiting on it was
/// a hang), and a close while a turn is parked on an ask aborts the
/// turn (the host that would have answered is gone).
async fn rpc_loop(
    handle: ka_engine::EngineHandle,
    otel: Option<otel::OtelExporter>,
    model: String,
) -> Result<ExitCode, String> {
    use tokio::sync::mpsc;
    let (lines_tx, lines_rx) = mpsc::channel::<String>(64);
    tokio::task::spawn_blocking(move || {
        use std::io::BufRead;
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            match line {
                Ok(l) => {
                    if lines_tx.blocking_send(l).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });
    rpc_pump(handle, otel, lines_rx, tokio::io::stdout(), model).await
}

/// The `--rpc` protocol loop over a command stream and an event sink
/// (stdio in production, in-memory duplexes in tests).
async fn rpc_pump<W>(
    handle: ka_engine::EngineHandle,
    mut otel: Option<otel::OtelExporter>,
    mut lines_rx: tokio::sync::mpsc::Receiver<String>,
    mut out: W,
    model: String,
) -> Result<ExitCode, String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    use tokio::io::AsyncWriteExt;
    let ka_engine::EngineHandle {
        commands,
        mut events,
    } = handle;
    // the run shows up on `ka board` like any other live session
    let run_cwd = std::env::current_dir().unwrap_or_default();
    let mut presence = board::PresenceTracker::start(
        format!("pid-{}", std::process::id()),
        &run_cwd,
        String::from("rpc"),
        model,
        None,
    );
    let mut final_stop: Option<Stop> = None;
    let mut idle_seen = false;
    let mut stdin_open = true;
    // a prompt is in flight (accepted, not yet settled): stdin EOF
    // waits for its Idle; without one, EOF ends the run at once
    let mut turn_active = false;
    let mut prompts_sent = 0usize;
    let mut ask_pending = false;
    loop {
        tokio::select! {
            line = lines_rx.recv(), if stdin_open => {
                match line {
                    Some(l) => {
                        let t = l.trim();
                        if t.is_empty() {
                            continue;
                        }
                        match serde_json::from_str::<Command>(t) {
                            Ok(c) => {
                                if let Command::Prompt { ref text, .. } = c {
                                    if let Some(exporter) = &mut otel {
                                        exporter.record_prompt(text);
                                    }
                                    turn_active = true;
                                    prompts_sent += 1;
                                }
                                if commands.send(c).await.is_err() {
                                    break;
                                }
                            }
                            Err(e) => eprintln!("ka rpc: bad command line: {e}"),
                        }
                    }
                    None => {
                        stdin_open = false;
                        if !turn_active {
                            break;
                        }
                        // nobody is left to answer an ask: end the turn
                        // (it settles as aborted) instead of parking
                        if ask_pending {
                            let _ = commands.send(Command::Abort).await;
                        }
                    }
                }
            }
            event = events.recv() => {
                let Some(event) = event else { break };
                if let Some(exporter) = &mut otel {
                    exporter.on_event(&event);
                }
                presence.on_event(&event);
                match &event {
                    Event::TurnStarted { .. } => turn_active = true,
                    Event::Ask { .. } => ask_pending = true,
                    Event::TurnFinished { stop, .. } => {
                        final_stop = Some(*stop);
                        ask_pending = false;
                    }
                    Event::Idle => {
                        idle_seen = true;
                        turn_active = false;
                        ask_pending = false;
                    }
                    _ => {}
                }
                let line = to_line(&event).map_err(|e| format!("serialize event: {e}"))?;
                out.write_all(line.as_bytes())
                    .await
                    .map_err(|e| format!("stdout: {e}"))?;
                out.flush().await.map_err(|e| format!("stdout: {e}"))?;
                if let Event::Idle = &event
                    && !stdin_open
                {
                    break;
                }
            }
        }
    }
    if let Some(exporter) = &mut otel {
        exporter.finish().await;
    }
    drop(presence);
    // stdin closed before any prompt: nothing ran, nothing to report
    if prompts_sent == 0 && final_stop.is_none() {
        return Ok(ExitCode::SUCCESS);
    }
    exit_code_for(final_stop, idle_seen, idle_seen)
}

/// Terminal exit status of a headless run. A missing final stop with no
/// Idle marker means the engine died mid-turn (events channel returned
/// None) — that must fail the run (exit 1 via the dispatcher's error
/// path), not exit 0, or CI pipelines sail on broken runs. The
/// stream-json writer already treats the same condition as an error.
fn exit_code_for(
    final_stop: Option<Stop>,
    idle_seen: bool,
    stream_ended_cleanly: bool,
) -> Result<ExitCode, String> {
    match final_stop {
        Some(Stop::Aborted) => Ok(ExitCode::from(2)),
        Some(Stop::Error | Stop::MaxSteps) => Ok(ExitCode::from(1)),
        Some(_) => Ok(ExitCode::SUCCESS),
        None if idle_seen && stream_ended_cleanly => Ok(ExitCode::SUCCESS),
        None => Err("engine ended before the turn finished".to_string()),
    }
}

/// One event's stdout contribution for a headless run. All modes
/// accumulate text deltas into `final_text` — this is the single
/// accumulation point (the caller's loop must not also collect, or
/// every chunk lands twice); `ndjson` emits the raw ka event as one
/// NDJSON line, `stream-json` maps onto the Claude-Code shape, and
/// `text` (default) emits nothing — the caller prints the collected
/// final answer after the loop. Every returned line is COMPLETE
/// (trailing newline included): callers `write!` them as they are.
fn headless_sink(
    print: &str,
    event: &Event,
    sj: &mut StreamJsonPrinter,
    final_text: &mut String,
) -> Result<Vec<String>, String> {
    if let Event::Delta {
        kind: ka_protocol::DeltaKind::Text(t),
    } = event
    {
        final_text.push_str(t);
    }
    match print {
        "stream-json" => Ok(sj
            .map_event(event)
            .into_iter()
            .map(|mut line| {
                line.push('\n');
                line
            })
            .collect()),
        "ndjson" => to_line(event)
            .map(|l| vec![l])
            .map_err(|e| format!("serialize event: {e}")),
        _ => Ok(Vec::new()),
    }
}

/// Maps ka events onto the Claude-Code-shaped NDJSON surface used by
/// `ka run --print stream-json`:
///
/// - `{"type":"system","subtype":"init","model":...,"session":...}`
/// - assistant text: `{"type":"assistant","message":{"role":"assistant",
///   "content":[{"type":"text","text":...}]}}`; reasoning deltas flush
///   the same way as a `{"type":"thinking","thinking":...}` block
/// - tool round-trips: an assistant `tool_use` block per CallStarted
///   (its `input` carries the call's argument summary) and a user
///   `tool_result` per CallOutput
/// - terminal: `{"type":"result","subtype":"success|error|aborted",
///   "is_error":...,"total_cost_usd":...,"usage":{...}}`; an error
///   turn's `result` names the engine error that ended it
///
/// Text and reasoning deltas accumulate; a buffered assistant message
/// flushes when a tool call starts or the turn finishes. Event kinds
/// without a mapping (inventory, meters, notes) are dropped.
#[derive(Default)]
struct StreamJsonPrinter {
    session: Option<String>,
    model: Option<String>,
    text: String,
    /// Reasoning deltas buffer on their own and flush as a thinking
    /// block ahead of the text that followed them.
    thought: String,
    finished: bool,
    total_cost: f64,
    usage: ka_protocol::Usage,
    /// The engine error that ended the turn, for the result record.
    last_error: Option<String>,
}

impl StreamJsonPrinter {
    fn with_model(model: Option<String>) -> Self {
        Self {
            model,
            ..Default::default()
        }
    }
}

impl StreamJsonPrinter {
    fn emit(&self, value: serde_json::Value) -> Option<String> {
        if self.finished {
            return None;
        }
        Some(value.to_string())
    }

    fn flush_text(&mut self) -> Option<String> {
        if self.text.is_empty() {
            return None;
        }
        let text = std::mem::take(&mut self.text);
        self.emit(serde_json::json!({
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": text}]
            }
        }))
    }

    fn flush_thought(&mut self) -> Option<String> {
        if self.thought.is_empty() {
            return None;
        }
        let thought = std::mem::take(&mut self.thought);
        self.emit(serde_json::json!({
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": thought}]
            }
        }))
    }

    /// Flush whatever streamed so far, reasoning before text (the order
    /// the model produced it).
    fn flush_streamed(&mut self, out: &mut Vec<String>) {
        if let Some(line) = self.flush_thought() {
            out.push(line);
        }
        if let Some(line) = self.flush_text() {
            out.push(line);
        }
    }

    fn map_event(&mut self, event: &Event) -> Vec<String> {
        if self.finished {
            return Vec::new();
        }
        match event {
            Event::SessionInfo { id } => {
                self.session = Some(id.clone());
                self.emit(serde_json::json!({
                    "type": "system",
                    "subtype": "init",
                    "session": id,
                    "model": self.model,
                }))
                .into_iter()
                .collect()
            }
            Event::Delta {
                kind: ka_protocol::DeltaKind::Text(t),
            } => {
                self.text.push_str(t);
                Vec::new()
            }
            Event::Delta {
                kind: ka_protocol::DeltaKind::Thought(t),
            } => {
                self.thought.push_str(t);
                Vec::new()
            }
            Event::Delta {
                kind: ka_protocol::DeltaKind::Call { .. },
            } => Vec::new(),
            Event::CallStarted { tool, id, detail } => {
                let mut out = Vec::new();
                self.flush_streamed(&mut out);
                if let Some(line) = self.emit(serde_json::json!({
                    "type": "assistant",
                    "message": {
                        "role": "assistant",
                        "content": [{
                            "type": "tool_use",
                            "id": id,
                            "name": tool,
                            "input": tool_input(detail)
                        }]
                    }
                })) {
                    out.push(line);
                }
                out
            }
            Event::CallOutput {
                id,
                excerpt,
                is_error,
                ..
            } => {
                if let Some(line) = self.emit(serde_json::json!({
                    "type": "user",
                    "message": {
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": id,
                            "content": excerpt,
                            "is_error": is_error
                        }]
                    }
                })) {
                    vec![line]
                } else {
                    Vec::new()
                }
            }
            Event::ModelChanged { selector } => {
                self.model = Some(selector.clone());
                Vec::new()
            }
            Event::Error { message, .. } => {
                // the result record names the error that ended the turn
                self.last_error = Some(message.clone());
                Vec::new()
            }
            Event::TurnFinished { usage, .. } => {
                self.total_cost += usage.cost;
                self.usage.input += usage.input;
                self.usage.output += usage.output;
                self.usage.cache_read += usage.cache_read;
                self.usage.cache_write += usage.cache_write;
                let mut out = Vec::new();
                self.flush_streamed(&mut out);
                out
            }
            _ => Vec::new(),
        }
    }

    fn finish(&mut self, final_stop: Option<Stop>) -> Vec<String> {
        self.finished = true;
        let mut out = Vec::new();
        self.flush_streamed(&mut out);
        let (subtype, is_error) = match final_stop {
            Some(Stop::Aborted) => ("aborted", true),
            Some(Stop::Error | Stop::MaxSteps) | None => ("error", true),
            _ => ("success", false),
        };
        let total_cost = self.total_cost;
        let usage = &self.usage;
        let mut result = serde_json::json!({
            "type": "result",
            "subtype": subtype,
            "is_error": is_error,
            "total_cost_usd": total_cost,
            "usage": {
                "input_tokens": usage.input,
                "output_tokens": usage.output,
                "cache_read_input_tokens": usage.cache_read,
                "cache_creation_input_tokens": usage.cache_write,
            },
        });
        if is_error {
            result["result"] = serde_json::json!(
                self.last_error
                    .clone()
                    .unwrap_or_else(|| "turn failed".to_string())
            );
        }
        out.push(result.to_string());
        out
    }
}

/// The `input` of a stream-json `tool_use` block: the call's argument
/// summary (`CallStarted.detail`) as an object — verbatim when the
/// summary already is a JSON object, else under `"detail"`.
fn tool_input(detail: &str) -> serde_json::Value {
    let trimmed = detail.trim();
    if trimmed.is_empty() {
        return serde_json::json!({});
    }
    serde_json::from_str::<serde_json::Value>(trimmed)
        .ok()
        .filter(serde_json::Value::is_object)
        .unwrap_or_else(|| serde_json::json!({ "detail": trimmed }))
}

/// Restart into the freshly installed binary after an in-TUI update:
/// re-exec in place on Unix, spawn-and-wait elsewhere (no `exec()`).
fn resume_after_update(relaunch: &mut std::process::Command) -> Result<ExitCode, String> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let err = relaunch.exec();
        Err(format!("resume after update failed: {err}"))
    }
    #[cfg(not(unix))]
    {
        let status = relaunch
            .status()
            .map_err(|e| format!("resume after update failed: {e}"))?;
        Ok(ExitCode::from(status.code().unwrap_or(1) as u8))
    }
}

/// The interactive surface: picker (unless -c/--session) then the TUI.
async fn run_tui(cli: Cli) -> Result<ExitCode, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("cwd: {e}"))?;
    // --restore: crash recovery — resume the newest strand and re-ask
    // its dangling user turn. Mutually exclusive with --session and -i.
    let restore_path = if cli.restore {
        if cli.session.is_some() {
            return Err("--restore and --session are mutually exclusive".to_string());
        }
        if cli.interactive_prompt.is_some() {
            return Err("--restore and -i are mutually exclusive".to_string());
        }
        Some(match ka_engine::read_waypoint() {
            Some((way_cwd, path)) if same_dir(&way_cwd, &cwd) && path.exists() => path,
            _ => {
                ka_strand::latest(&cwd)
                    .map_err(|e| format!("listing strands: {e}"))?
                    .ok_or("--restore: no strand to restore")?
                    .path
            }
        })
    } else {
        None
    };
    let (restore_has_unsafe, interactive) = match &restore_path {
        Some(path) => {
            let strand = ka_strand::StrandFile::open(path)
                .map_err(|e| format!("--restore {path:?}: {e}"))?;
            let has_unsafe = strand.restore_plan().requires_confirmation();
            if has_unsafe {
                // Non-idempotent crash: let the engine pause with a warning
                // note + interactive confirmation instead of auto-sending.
                (true, None)
            } else {
                let pending = strand
                    .pending_user_prompt()
                    .ok_or("--restore: no interrupted turn to restore (the last turn completed)")?;
                (false, Some(pending))
            }
        }
        None => (false, cli.interactive_prompt.clone()),
    };
    let choice = if let Some(id) = cli.session.clone() {
        resolve_session(&cwd, &id)?
    } else if let Some(path) = &restore_path {
        if restore_has_unsafe {
            ka_engine::StrandChoice::Restore(path.clone())
        } else {
            ka_engine::StrandChoice::Path(path.clone())
        }
    } else if cli.continue_latest {
        // waypoint first, else newest
        match ka_engine::read_waypoint() {
            Some((way_cwd, path)) if same_dir(&way_cwd, &cwd) && path.exists() => {
                ka_engine::StrandChoice::Path(path)
            }
            _ => ka_engine::StrandChoice::Latest,
        }
    } else {
        // default: a fresh chat; /session inside the TUI lists the rest
        ka_engine::StrandChoice::New
    };
    let trust = trust_for_cwd(cli.trust);
    skills::warn_lockfile_drift(&cwd);
    if !cli.image.is_empty() && interactive.is_none() {
        return Err("--image needs a prompt: pass -i \"<prompt>\" with it".to_string());
    }
    let features = feature_flags(
        cli.disable.clone(),
        cli.enable.clone(),
        cli.sandbox.clone(),
        &cli.exclude_tools,
    )?;
    let profile = match cli.profile.as_deref() {
        Some(name) => {
            let path = profile_layer_path(name)?;
            if !path.exists() {
                return Err(format!(
                    "--profile {name}: no profile file at {}",
                    path.display()
                ));
            }
            Some(path)
        }
        None => None,
    };
    publish_session_config(&cli.configs, profile.as_ref(), cli.ignore_user_config);
    let mut cfg = load_config(
        &cli.configs,
        cli.model.clone(),
        cli.mode.clone(),
        trusted_project_cwd(trust),
        &features,
        cli.ignore_user_config,
        profile,
    )?;
    let run_opts = RunOpts {
        images: image_parts(&cli.image)?,
        effort: parse_effort(cli.effort.as_deref())?,
        system_prompt: cli.system_prompt.clone(),
        tools_allow: cli.tools.clone(),
        offline: cli.offline,
        ignore_user_config: cli.ignore_user_config,
        ignore_rules: cli.ignore_rules,
        posture: cli.posture.as_deref().map(parse_posture_str).transpose()?,
        add_dirs: cli.add_dirs.clone(),
        prewalk: cli.prewalk,
        contract: cli.contract.clone(),
        ..RunOpts::default()
    };
    let validated_contract = resolve_cli_contract(run_opts.contract.as_deref(), &cwd)?;
    apply_run_opts(&mut cfg, &run_opts);
    if let Some(path) = validated_contract {
        cfg.spec.contract = Some(path.to_string_lossy().to_string());
    }
    // the engine resolves its cwd as config cwd else process cwd; the
    // TUI must see the same value or plan-file paths, memory roots, and
    // custom-command roots drift from what the engine anchors to
    let session_cwd = cfg
        .cwd
        .clone()
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."));
    // --offline promises no local discovery on this path too, as on the
    // headless one: the probe is an HTTP request before the first frame
    // whenever a local model server is listening
    let catalog = build_catalog(&cli.dialects, !cli.no_discovery && !cli.offline).await?;
    let model_label = cfg.model.clone().unwrap_or_else(|| "(canned)".to_string());
    let mut providers: Vec<ka_term::tui::ProviderInfo> = ka_dialect::providers::PROVIDERS
        .iter()
        .map(|p| ka_term::tui::ProviderInfo {
            name: p.name.to_string(),
            env_var: p.key_env.unwrap_or("").to_string(),
            base_url: p.base_url.to_string(),
            key_set: p.key_env.is_some_and(ka_dialect::auth::key_is_set),
        })
        .collect();
    // catalog-derived vendors (models.dev: coding plans, z.ai tiers, ...)
    // beyond the curated registry, so settings and `ka providers` see them
    for (id, d) in catalog.dialects.iter() {
        let Some(vendor) = id.split('/').next() else {
            continue;
        };
        if providers.iter().any(|p| p.name == vendor) {
            continue;
        }
        let base_url = d.base_url.clone().unwrap_or_default();
        if base_url.is_empty() {
            continue;
        }
        let env_var = d.api_key_env.clone().unwrap_or_default();
        providers.push(ka_term::tui::ProviderInfo {
            name: vendor.to_string(),
            env_var: env_var.clone(),
            base_url,
            key_set: !env_var.is_empty() && ka_dialect::auth::key_is_set(&env_var),
        });
    }
    // official registry order (official block first, locals last);
    // catalog-only vendors (models.dev plans/tiers) rank as community
    providers.sort_by_key(|p| ka_dialect::providers::vendor_rank(&p.name));
    let mut models: Vec<ka_term::tui::ModelInfo> = catalog
        .dialects
        .iter()
        .map(|(id, d)| ka_term::tui::ModelInfo {
            id: id.clone(),
            wire: wire_str(d.wire),
            context: d.context,
            key_env: d.api_key_env.clone().unwrap_or_default(),
            key_set: d
                .api_key_env
                .as_deref()
                .is_some_and(ka_dialect::auth::key_is_set),
            doc_url: d.doc_url.clone().unwrap_or_default(),
            price_in: d.price.input_per_mtok,
            price_out: d.price.output_per_mtok,
            priced: d.priced,
            plan: id.split('/').next().is_some_and(|v| v.contains("plan")),
            efforts: d.efforts.clone(),
        })
        .collect();
    // the picker inherits catalog order: official block first, then
    // community vendors, local discoveries last (vendor_rank policy)
    models.sort_by_key(|m| {
        let vendor = m.id.split('/').next().unwrap_or_default();
        (ka_dialect::providers::vendor_rank(vendor), m.id.clone())
    });
    let fresh = matches!(choice, ka_engine::StrandChoice::New);
    // startup update check (read before `cfg` moves into the engine):
    // one rate-limited (24 h) availability probe against GitHub
    // releases — never installs, `ka update` stays the only install
    // path. Detached so a slow network never delays the first frame;
    // failures stay silent (no badge, no nagging).
    let update_repo = cfg
        .update
        .repo
        .clone()
        .unwrap_or_else(|| update::DEFAULT_REPO.to_string());
    let update_enabled = cfg.update.effective_check() == ka_engine::config::UpdateCheck::Startup;
    let (update_tx, update_rx) = tokio::sync::mpsc::channel::<ka_term::tui::UpdateNotice>(1);
    tokio::spawn(async move {
        if let Some((current, latest)) = update::startup_check(&update_repo, update_enabled).await {
            let _ = update_tx
                .send(ka_term::tui::UpdateNotice { current, latest })
                .await;
        }
    });
    // the TUI owns a raw-mode terminal: a telemetry warning must never
    // land on stderr while the screen is up
    let otel =
        otel::OtelExporter::from_config(&cfg.telemetry, cfg.model.as_deref(), cli.offline, true);
    // the screen's slice of the SAME chain the engine loaded — profile,
    // --config, KA_TUI__* env and --ignore-user-config included — read
    // off `cfg` before it moves into the engine. Re-loading the files
    // here (the old path) saw neither the profile nor the env layer and
    // ignored --ignore-user-config, so the TUI could apply a theme,
    // mouse mode or keyboard the engine was told to skip.
    let surface = ka_term::theme::SurfaceConfig::from_config(&cfg);
    let cfg_tui_header_glyph = cfg.effective_header_glyph();
    let tui_notify = ka_term::tui::NotifySettings {
        bell: cfg.effective_bell(),
        command: cfg.tui.notify.clone(),
    };
    let tui_mouse_capture = cfg.effective_mouse_capture();
    let tui_herdr = cfg.tui.herdr.unwrap_or(false);
    let handle = ka_engine::spawn_full(cfg, catalog, choice);
    let ka_engine::EngineHandle { commands, events } = handle;
    // Board presence marker: bootstraps as `pid-<pid>` and migrates to the
    // real strand id on the engine's SessionInfo event (see board.rs), so
    // `ka board` opens the actual session instead of a dead placeholder.
    let mut presence = board::PresenceTracker::start(
        format!("pid-{}", std::process::id()),
        &session_cwd,
        "interactive".to_string(),
        model_label.clone(),
        None,
    );
    // Event tap into the TUI: the OTel exporter (opt-in) and the board
    // presence tracker consume each event before it is forwarded. The tap
    // task owns the presence guard, so the live marker is removed once the
    // TUI drops its receiver and the tap drains.
    let (events, otel_task) = {
        let (tap_tx, tap_rx) = tokio::sync::mpsc::channel(128);
        let mut engine_events = events;
        let mut exporter = otel;
        if let Some(exporter) = exporter.as_mut() {
            if let Some(prompt) = &interactive {
                exporter.record_prompt(prompt);
            }
        }
        let task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    evt = engine_events.recv() => {
                        let Some(event) = evt else { break };
                        if let Some(exporter) = exporter.as_mut() {
                            exporter.on_event(&event);
                        }
                        presence.on_event(&event);
                        if tap_tx.send(event).await.is_err() {
                            break;
                        }
                    }
                    _ = tap_tx.closed() => break,
                }
            }
            if let Some(mut exporter) = exporter {
                exporter.finish().await;
            }
            drop(presence);
        });
        (tap_rx, Some(task))
    };
    // `ka -i "<prompt>"`: one turn runs before the TUI opens — the
    // engine's event channel buffers it, so the TUI streams the turn
    // (and answers any permission ask) live from its first frame
    if let Some(prompt) = interactive.clone() {
        commands
            .send(Command::Prompt {
                allowed_tools: None,
                model: None,
                text: prompt,
                schema: None,
                images: run_opts.images,
                skills: Vec::new(),
            })
            .await
            .map_err(|_| "engine closed before prompt".to_string())?;
    }
    let agents: Vec<(String, String)> = if ka_engine::conventions::bare_mode() {
        Vec::new()
    } else {
        ka_engine::agents::AgentDef::discover(&cwd)
            .into_iter()
            .map(|a| (a.name, a.description))
            .collect()
    };
    // opt-in Herdr integration: inert unless [tui] herdr = true AND the
    // process runs inside a Herdr pane
    let mut herdr = herdr::init(tui_herdr, herdr_startup(&cli));
    if let Some(reporter) = &herdr {
        ka_term::tui::set_activity_sink(reporter.sink());
    }
    let exit = ka_term::tui::run(
        commands,
        events,
        &model_label,
        providers,
        models,
        agents,
        &cfg_tui_header_glyph,
        tui_notify,
        tui_mouse_capture,
        fresh,
        cli.ephemeral,
        session_cwd,
        surface,
        update_rx,
    )
    .await;
    // the agent stops owning the pane the moment the TUI returns — on a
    // clean exit *and* on an error, so a failed TUI never leaves Herdr
    // reporting this pane as working. The reporter flushes a release
    // (bounded by one report deadline).
    if let Some(mut reporter) = herdr.take() {
        reporter.finish();
    }
    if let Some(task) = otel_task {
        let _ = tokio::time::timeout(std::time::Duration::from_secs(3), task).await;
    }
    let exit = exit.map_err(|e| format!("tui: {e}"))?;
    match exit {
        ka_term::tui::Exit::Quit | ka_term::tui::Exit::EngineEnded => Ok(ExitCode::SUCCESS),
        ka_term::tui::Exit::Update { session } => {
            // /update: run the updater in this terminal, then re-exec
            // attached to the same session — the atomic swap has
            // already landed on disk, so the exec picks up whichever
            // binary is current (new on success, old on failure)
            let trust = trust_for_cwd(false);
            let cfg = load_config(
                &[],
                None,
                None,
                trusted_project_cwd(trust),
                &FeatureFlags::default(),
                false,
                None,
            )?;
            let repo = cfg
                .update
                .repo
                .clone()
                .unwrap_or_else(|| update::DEFAULT_REPO.to_string());
            let channel =
                std::env::var("KA_UPDATE_CHANNEL").unwrap_or_else(|_| "stable".to_string());
            // the resume path must be read BEFORE the update runs: the
            // swap renames the new binary over this one, unlinking the
            // running inode — /proc/self/exe read afterwards reports
            // "<path> (deleted)", and exec on that path fails with
            // ENOENT (os error 2). The pre-swap path is stable: after
            // a successful swap it names the new binary, after a
            // staged (ETXTBSY) install it still names the old one.
            let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
            match update::run(&channel, false, &repo).await {
                Ok(msg) => println!("{msg}"),
                Err(e) => eprintln!("ka: update failed: {e}"),
            }
            if session.is_empty() {
                return Ok(ExitCode::SUCCESS);
            }
            let mut relaunch = std::process::Command::new(&exe);
            relaunch.arg("--session").arg(&session);
            // startup flags are never written to the strand (only
            // in-session changes are), so the re-exec must carry them
            // or the resumed session silently changes model and
            // sandbox posture
            for (flag, value) in startup_args(&cli) {
                relaunch.arg(flag);
                if let Some(value) = value {
                    relaunch.arg(value);
                }
            }
            println!("⟳ resuming session…");
            resume_after_update(&mut relaunch)
        }
    }
}

/// `ka completions <shell>` (roadmap 9.7): emit a completion script.
/// The word lists are derived from the live clap command at runtime —
/// subcommands and flags can never drift from the parser (data over
/// code; no hand-maintained tables, no clap_complete dependency).
fn completions_script(shell: &str) -> Result<String, String> {
    let command = Cli::command();
    let mut subs: Vec<String> = command
        .get_subcommands()
        .filter(|c| !c.is_hide_set() && c.get_name() != "help")
        .map(|c| c.get_name().to_string())
        .collect();
    subs.sort();
    let mut opts: Vec<String> = Vec::new();
    for arg in command.get_arguments() {
        if let Some(long) = arg.get_long() {
            opts.push(format!("--{long}"));
        }
        if let Some(short) = arg.get_short() {
            opts.push(format!("-{short}"));
        }
    }
    opts.sort();
    opts.dedup();
    let subs = subs.join(" ");
    let opts = opts.join(" ");
    match shell {
        "bash" => Ok(format!(
            "# ka shell completions (bash) — source me, or install to \\\n\
             # $(brew --prefix 2>/dev/null)/etc/bash_completion.d/ka\n\
             _ka_completions() {{\n\
             \x20 local cur=\"${{COMP_WORDS[COMP_CWORD]}}\"\n\
             \x20 local subs=\"{subs}\"\n\
             \x20 local opts=\"{opts}\"\n\
             \x20 if [[ ${{COMP_CWORD}} -eq 1 ]]; then\n\
             \x20   COMPREPLY=( $(compgen -W \"$subs $opts\" -- \"$cur\") )\n\
             \x20 else\n\
             \x20   COMPREPLY=( $(compgen -W \"$opts\" -- \"$cur\") )\n\
             \x20 fi\n\
             }}\n\
             complete -F _ka_completions ka\n"
        )),
        "zsh" => Ok(format!(
            "#compdef ka\n\
             # ka shell completions (zsh) — install to a fpath dir as _ka\n\
             _ka() {{\n\
             \x20 local -a subs opts\n\
             \x20 subs=({subs})\n\
             \x20 opts=({opts})\n\
             \x20 _arguments -A \"-*\" \"1: :->sub\" \"*::arg:->args\"\n\
             \x20 case $state in\n\
             \x20   sub) _describe 'ka command' subs ;;\n\
             \x20   args) _describe 'ka option' opts ;;\n\
             \x20 esac\n\
             }}\n\
             compdef _ka ka\n"
        )),
        "fish" => Ok(format!(
            "# ka shell completions (fish) — install to ~/.config/fish/completions/ka.fish\n\
             complete -c ka -n '__fish_use_subcommand' -a \"{subs}\" -d 'ka subcommand'\n\
             complete -c ka -n '__fish_use_subcommand' -a \"{opts}\"\n\
             complete -c ka -n 'not __fish_use_subcommand' -a \"{opts}\"\n"
        )),
        other => Err(format!(
            "unknown shell {other:?} (expected bash | zsh | fish)"
        )),
    }
}

/// Resolve a `--session` reference (id, id prefix, file path, or a
/// memorable session name — exact, then unique name prefix).
fn resolve_session(cwd: &std::path::Path, id: &str) -> Result<ka_engine::StrandChoice, String> {
    let matched =
        match ka_strand::resolve_id(cwd, id).map_err(|e| format!("session lookup: {e}"))? {
            ka_strand::IdMatch::None => {
                // memorable names sit between ids and titles in the
                // resolution order
                ka_strand::resolve_name(cwd, id).map_err(|e| format!("session lookup: {e}"))?
            }
            other => other,
        };
    match matched {
        ka_strand::IdMatch::Unique(summary) => Ok(ka_engine::StrandChoice::Path(summary.path)),
        ka_strand::IdMatch::None => Err(format!("no session matches '{id}'")),
        ka_strand::IdMatch::Ambiguous(candidates) => {
            let ids: Vec<String> = candidates.iter().map(|c| c.id.clone()).collect();
            Err(format!(
                "session reference '{id}' is ambiguous: {}",
                ids.join(", ")
            ))
        }
    }
}

/// `ka gc`: reclaim spills/snapshots/empty dirs older than the age
/// threshold via the strand store's gc API, plus `ka board`'s dead live
/// markers, the rotated hit-counter log, and aged `mcp-cache/` files;
/// strands are only reported.
fn run_gc(dry_run: bool, max_age_days: u64) -> Result<ExitCode, String> {
    let root = ka_strand::data_dir();
    let spills_roots = [root.join("spills"), ka_engine::hands::spills_root()];
    let report = ka_strand::gc(&root, &spills_roots, max_age_days, dry_run)
        .map_err(|e| format!("gc: {e}"))?;
    let verb = if dry_run {
        "would reclaim"
    } else {
        "reclaimed"
    };
    println!(
        "gc ({}) [{}]: {} spill file(s), {} snapshot dir(s), {} empty dir(s), {} live marker(s), {} rotated metrics log(s), {} mcp-cache file(s) {}",
        if dry_run { "dry-run" } else { "apply" },
        root.display(),
        report.spills_removed,
        report.snapshots_removed,
        report.empty_dirs_removed,
        report.live_markers_removed,
        report.metrics_rotated_removed,
        report.mcp_cache_removed,
        verb
    );
    if report.strand_bytes_reported > 0 {
        println!(
            "strands (reported only — `ka session delete` removes those): {:.1} MB",
            report.strand_bytes_reported as f64 / (1024.0 * 1024.0)
        );
    }
    // Git snapshot stores are keyed by project path, so a renamed or
    // deleted project leaves a full object store the strand gc above
    // cannot see. The store API has no dry-run mode: report without
    // removing on --dry-run rather than claiming an exact count.
    if dry_run {
        println!(
            "git snapshot store(s): not reclaimed under --dry-run (would drop stores idle > {max_age_days} day(s))"
        );
    } else {
        let stores = ka_engine::hands::git_snapshots::gc_abandoned_stores(&root, max_age_days);
        println!("git snapshot store(s) reclaimed: {stores}");
    }
    Ok(ExitCode::SUCCESS)
}

/// `ka sessions`: list strands for this cwd with resolvable ids.
fn run_sessions_archived(json: bool, archived: bool) -> Result<ExitCode, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("cwd: {e}"))?;
    let strands = if archived {
        ka_strand::list_archived(&cwd)
    } else {
        ka_strand::list(&cwd).map_err(|e| format!("listing sessions: {e}"))?
    };
    if json {
        let rows: Vec<serde_json::Value> = strands
            .iter()
            .map(|s| {
                serde_json::json!({
                    "id": s.id,
                    "ts": s.ts,
                    "title": s.title,
                    "name": s.name,
                    "messages": s.messages,
                    "path": s.path.display().to_string(),
                    "cost": s.cost,
                    "tokens": s.tokens,
                })
            })
            .collect();
        let text = serde_json::to_string_pretty(&rows).map_err(|e| format!("serialize: {e}"))?;
        println!("{text}");
        return Ok(ExitCode::SUCCESS);
    }
    if strands.is_empty() {
        if archived {
            println!("no archived sessions for {}", cwd.display());
        } else {
            println!("no sessions yet for {}", cwd.display());
        }
        return Ok(ExitCode::SUCCESS);
    }
    println!(
        "{:<26} {:>5} {:>10}  {first_message:<}",
        "session id",
        "msgs",
        "cost",
        first_message = "first message"
    );
    for s in strands.iter().take(30) {
        // a set name rides beside the title: `fox · fix the pump`;
        // pinned sessions carry a ★ prefix
        let label = match &s.name {
            Some(n) => format!("{n} · {}", s.title),
            None => s.title.clone(),
        };
        let star = if s.pinned { "★ " } else { "" };
        println!(
            "{:<26} {:>5} {:>10}  {}{}",
            s.id,
            s.messages,
            format!("${:.4}", s.cost),
            star,
            label
        );
        if let Some(recap) = &s.recap {
            println!("    └ recap: {}", truncate_str(recap, 100));
        }
    }
    Ok(ExitCode::SUCCESS)
}

/// Ellipsize a single line to `max` chars (newlines collapsed).
fn truncate_str(s: &str, max: usize) -> String {
    let mut line = s.lines().next().unwrap_or_default().to_string();
    if line.chars().count() > max {
        line = line.chars().take(max).collect::<String>() + "…";
    }
    line
}

/// `ka passport login|logout|status` — claude-plan subscription auth
/// lifecycle over the passport crate (feature `passport`).
#[cfg(feature = "passport")]
async fn run_passport(cmd: PassportCmd) -> Result<ExitCode, String> {
    use ka_passport::TokenSource;
    use ka_passport::claude::{ClaudePlanSource, VENDOR};
    let source = ClaudePlanSource::new();
    match cmd {
        PassportCmd::Login => {
            let tokens = source.login().await.map_err(|e| format!("login: {e}"))?;
            println!("logged in as {VENDOR} (expires unix {})", tokens.expires_at);
            let handle = ka_passport::claude::install();
            println!(
                "passport registered for vendors {:?} — claude-plan rows are live",
                handle.vendors()
            );
            Ok(ExitCode::SUCCESS)
        }
        PassportCmd::Logout => {
            source.logout().map_err(|e| format!("logout: {e}"))?;
            println!("logged out of {VENDOR}");
            Ok(ExitCode::SUCCESS)
        }
        PassportCmd::Status => {
            let st = source.status();
            if st.logged_in {
                println!(
                    "{VENDOR}: logged in (expires unix {}, {})",
                    st.expires_at.map(|e| e.to_string()).unwrap_or_default(),
                    if st.stale { "stale" } else { "fresh" }
                );
            } else {
                println!("{VENDOR}: not logged in");
            }
            Ok(ExitCode::SUCCESS)
        }
    }
}

#[cfg(not(feature = "passport"))]
async fn run_passport(_cmd: PassportCmd) -> Result<ExitCode, String> {
    Err("passport auth is not compiled in — rebuild with --features passport".to_string())
}

/// `ka session …` — rename / delete (cascade) / archive / unarchive,
/// resolving the id the same way `--session` does (live tree; unarchive
/// resolves inside the archive tree instead).
fn run_session_mgmt(cmd: SessionCmd) -> Result<ExitCode, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("cwd: {e}"))?;
    match cmd {
        SessionCmd::Rename { id, title } => {
            let path = resolve_session_path(&cwd, &id, false)?;
            ka_strand::retitle(&path, &title).map_err(|e| format!("retitle: {e}"))?;
            println!("{} — renamed to {title:?}", path.display());
        }
        SessionCmd::Delete { id } => {
            let path = resolve_session_path(&cwd, &id, false)?;
            let removed = ka_strand::delete_cascade(&path).map_err(|e| format!("delete: {e}"))?;
            println!(
                "deleted {removed} session(s) under {}",
                path.parent().map(|p| p.display()).unwrap_or(path.display())
            );
        }
        SessionCmd::Archive { id } => {
            let path = resolve_session_path(&cwd, &id, false)?;
            let new = ka_strand::archive(&path, true).map_err(|e| format!("archive: {e}"))?;
            println!("archived → {}", new.display());
        }
        SessionCmd::Unpin { id } => {
            let path = resolve_session_path(&cwd, &id, false)?;
            ka_strand::set_pinned(&path, false).map_err(|e| format!("unpin: {e}"))?;
            println!("unpinned {}", path.display());
        }
        SessionCmd::Pin { id } => {
            let path = resolve_session_path(&cwd, &id, false)?;
            ka_strand::set_pinned(&path, true).map_err(|e| format!("pin: {e}"))?;
            println!("pinned ★ {}", path.display());
        }
        SessionCmd::Unarchive { id } => {
            let list = ka_strand::list_archived(&cwd);
            let hits: Vec<_> = list
                .iter()
                .filter(|s| {
                    s.id.starts_with(id.as_str())
                        || s.name.as_deref() == Some(id.as_str())
                        || (!id.is_empty() && s.title.contains(id.as_str()))
                })
                .collect();
            match hits.len() {
                0 => return Err(format!("no archived session matches {id:?}")),
                1 => {
                    let new = ka_strand::archive(&hits[0].path, false)
                        .map_err(|e| format!("unarchive: {e}"))?;
                    println!("unarchived → {}", new.display());
                }
                _ => {
                    let shown: Vec<String> = hits.iter().take(5).map(|s| s.id.clone()).collect();
                    return Err(format!(
                        "ambiguous id {id:?} — {} archived candidate(s): {}",
                        hits.len(),
                        shown.join(", ")
                    ));
                }
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

/// Resolve a session reference to its strand file. `archived` searches
/// the archive tree instead of the live one.
fn resolve_session_path(cwd: &Path, id: &str, archived: bool) -> Result<PathBuf, String> {
    if archived {
        let hits: Vec<_> = ka_strand::list_archived(cwd)
            .into_iter()
            .filter(|s| s.id.starts_with(id) || s.name.as_deref() == Some(id))
            .collect();
        return match hits.len() {
            0 => Err(format!("no archived session matches {id:?}")),
            1 => Ok(hits[0].path.clone()),
            _ => Err(format!("ambiguous id {id:?}")),
        };
    }
    match resolve_session(cwd, id)? {
        ka_engine::StrandChoice::Path(path) => Ok(path),
        _ => Err("session did not resolve to a strand file".to_string()),
    }
}

/// `ka undo`: restore the newest session's latest snapshot (headless).
/// Under `[snapshots] mode = "git"` that is the whole-tree turn snapshot
/// the session left in its private store — the one `/undo` would
/// restore — with the per-file journal answering for paths the snapshot
/// never covered; otherwise it is the per-file undo alone.
fn run_undo() -> Result<ExitCode, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("cwd: {e}"))?;
    let latest = ka_strand::latest(&cwd)
        .map_err(|e| format!("listing sessions: {e}"))?
        .ok_or_else(|| "no sessions for this directory".to_string())?;
    let mut snaps = ka_engine::hands::snapshots::Snapshots::open(&cwd);
    snaps.set_strand(latest.id.clone());
    if let Some(outcome) = git_undo(&cwd, &latest.id, &mut snaps)? {
        println!("↩ {outcome}");
        return Ok(ExitCode::SUCCESS);
    }
    match snaps.undo() {
        Ok(Some(entry)) => {
            let what = if entry.existed {
                format!("restored {}", entry.path.display())
            } else {
                format!(
                    "removed {} (was created that session)",
                    entry.path.display()
                )
            };
            println!("↩ {what}");
            Ok(ExitCode::SUCCESS)
        }
        Ok(None) => {
            eprintln!("↩ nothing to undo in session {}", latest.id);
            Ok(ExitCode::SUCCESS)
        }
        Err(e) => Err(format!("undo failed: {e}")),
    }
}

/// The newest session's last turn snapshot, when the git store has one
/// for it. `None` when the mode is `files`, the strand kept no snapshot
/// (nothing was staged, or it was all undone already), or the store is
/// unavailable here (a note explains the per-file fallback).
fn git_undo(
    cwd: &Path,
    strand: &str,
    journal: &mut ka_engine::hands::snapshots::Snapshots,
) -> Result<Option<String>, String> {
    // resolve the same chain the session was built from: a child of a
    // running ka consumes its exported --config/profile layers
    let session = split_session_config(
        std::env::var_os(ka_engine::mcp::SESSION_CONFIG_ENV),
        std::env::var_os(ka_engine::mcp::SESSION_PROFILE_ENV),
        std::env::var_os(ka_engine::mcp::SESSION_NO_USER_CONFIG_ENV),
    );
    let trust = trust_for_cwd(false);
    let cfg = load_config(
        &session.configs,
        None,
        None,
        trusted_project_cwd(trust),
        &FeatureFlags::default(),
        session.skip_user,
        session.profile,
    )?;
    if cfg.effective_snapshot_mode() != ka_engine::config::SnapshotMode::Git {
        return Ok(None);
    }
    let store = ka_engine::hands::git_snapshots::GitSnapshots::open(cwd);
    store.set_strand(strand);
    // a fresh process has no in-memory stack; rebuild it from the refs
    let _ = store.reopen();
    let undone = match store
        .undo_detailed()
        .map_err(|e| format!("undo failed: {e}"))?
    {
        ka_engine::hands::git_snapshots::UndoOutcome::Restored(undone) => undone,
        ka_engine::hands::git_snapshots::UndoOutcome::NoSnapshot => return Ok(None),
        ka_engine::hands::git_snapshots::UndoOutcome::Unavailable(reason) => {
            eprintln!("git snapshot unavailable — per-file undo ran: {reason}");
            return Ok(None);
        }
    };
    let replayed = journal
        .undo_since(undone.journal_mark, &|path| store.covers(path))
        .map_err(|e| format!("per-file undo failed: {e}"))?;
    let mut message = format!(
        "restored snapshot {} ({} file(s) restored, {} created file(s) removed)",
        ka_engine::checkpoint::short(&undone.commit),
        undone.restored,
        undone.removed
    );
    if replayed > 0 {
        message.push_str(&format!(", {replayed} per-file snapshot(s) outside it"));
    }
    if let Some(parked) = &undone.parked {
        message.push_str(&format!(
            "; the tree it replaced is parked as {parked} in {}",
            store.store_dir().display()
        ));
    }
    Ok(Some(message))
}

/// `ka map [path|symbol] [--symbol <name>] [--max-lines N]`: zero-LLM
/// structural code map & symbol blast-radius graph.
async fn run_map(
    path: Option<String>,
    symbol: Option<String>,
    max_files: Option<usize>,
    max_lines: usize,
) -> Result<ExitCode, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("cwd: {e}"))?;
    let opts = resolve_map_options(&cwd, path, symbol, max_files, max_lines)?;
    let out = ka_engine::hands::map::render_map(opts, None).await?;
    print!("{out}");
    Ok(ExitCode::SUCCESS)
}

fn resolve_map_options(
    cwd: &Path,
    path: Option<String>,
    symbol: Option<String>,
    max_files: Option<usize>,
    max_lines: usize,
) -> Result<ka_engine::hands::map::MapOptions, String> {
    let explicit_symbol = match symbol {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err("map: --symbol must not be empty".to_string());
            }
            Some(trimmed.to_string())
        }
        None => None,
    };

    let (root, resolved_symbol) = match (path, explicit_symbol) {
        (None, sym) => (cwd.to_path_buf(), sym),
        (Some(target), Some(sym)) => {
            let p = PathBuf::from(&target);
            let full = if p.is_absolute() { p } else { cwd.join(p) };
            (full, Some(sym))
        }
        (Some(target), None) => {
            let p = PathBuf::from(&target);
            let full = if p.is_absolute() { p } else { cwd.join(&p) };
            if full.exists() {
                (full, None)
            } else if is_plausible_map_symbol(&target) {
                (cwd.to_path_buf(), Some(target))
            } else {
                return Err(format!("map: path not found: {}", full.display()));
            }
        }
    };

    Ok(ka_engine::hands::map::MapOptions {
        root,
        base: cwd.to_path_buf(),
        symbol: resolved_symbol,
        max_files,
        max_lines,
        extra_roots: Vec::new(),
    })
}

fn is_plausible_map_symbol(raw: &str) -> bool {
    if raw.is_empty()
        || raw.contains('/')
        || raw.contains('\\')
        || raw.starts_with('.')
        || raw.ends_with('.')
    {
        return false;
    }
    const FILE_EXTS: &[&str] = &[
        "rs", "ts", "tsx", "js", "jsx", "mjs", "cjs", "py", "pyi", "go", "c", "cc", "cpp", "h",
        "hpp", "java", "kt", "rb", "toml", "json", "md", "yaml", "yml", "txt",
    ];
    if let Some((_, ext)) = raw.rsplit_once('.')
        && FILE_EXTS.contains(&ext.to_ascii_lowercase().as_str())
    {
        return false;
    }
    let mut chars = raw.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    raw.split("::").flat_map(|seg| seg.split('.')).all(|part| {
        let mut cs = part.chars();
        let Some(c0) = cs.next() else {
            return false;
        };
        (c0.is_ascii_alphabetic() || c0 == '_') && cs.all(|c| c.is_ascii_alphanumeric() || c == '_')
    })
}

/// `ka mcp`: spawn each configured server, list tools, exit.
/// `ka agents`: list discovered markdown agents.
fn run_agents() -> Result<ExitCode, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("cwd: {e}"))?;
    let agents = ka_engine::agents::AgentDef::discover(&cwd);
    if agents.is_empty() {
        println!("no agents configured (.ka/agents/*.md, ~/.config/ka/agents/*.md)");
        return Ok(ExitCode::SUCCESS);
    }
    for a in &agents {
        let desc = if a.description.is_empty() {
            "(no description)"
        } else {
            &a.description
        };
        println!("{:<16} {:<3} steps  {}", a.name, a.max_steps, desc);
    }
    Ok(ExitCode::SUCCESS)
}

/// Whether `ka mcp tools|call` may reach `server` — the fail-closed twin
/// of a session's MCP hands, which the feature toggles hide. A running
/// session exports the servers it admits to its children
/// ([`ka_engine::mcp::SESSION_MCP_ENV`]) and is authoritative: its list
/// already reflects the config layer plus runtime toggles and
/// `--enable`/`--disable` overrides the on-disk config cannot show.
/// Without a session, `[features] disable` applies on its own.
fn mcp_policy_refusal(cfg: &Config, server: &str) -> Option<String> {
    let session = std::env::var(ka_engine::mcp::SESSION_MCP_ENV).ok();
    mcp_policy_decision(cfg, session.as_deref(), server)
}

/// [`mcp_policy_refusal`] with the session export injected (pure seam for
/// tests): a present export is authoritative, absent falls back to the
/// config disable list.
fn mcp_policy_decision(cfg: &Config, session: Option<&str>, server: &str) -> Option<String> {
    if let Some(reason) = session_mcp_refusal(session, server) {
        return Some(reason);
    }
    if session.is_some() {
        return None;
    }
    let want = ka_engine::mcp::wire_prefix(server);
    let disabled = cfg.features.disable.iter().any(|spec| {
        spec.as_str() == "mcp"
            || spec
                .strip_prefix("mcp:")
                .is_some_and(|raw| ka_engine::mcp::wire_prefix(raw) == want)
    });
    disabled.then(|| format!("mcp {server}: disabled by [features] disable (mcp:{server})"))
}

/// The session half of [`mcp_policy_refusal`]: `session` is the
/// `KA_SESSION_MCP` value a running ka exported to this child (a JSON
/// array of admitted server names; `None` = run by hand). An unreadable
/// export is treated as "nothing admitted" — fail closed.
fn session_mcp_refusal(session: Option<&str>, server: &str) -> Option<String> {
    let admitted = session?;
    let names: Vec<String> = serde_json::from_str(admitted).unwrap_or_default();
    let want = ka_engine::mcp::wire_prefix(server);
    if names
        .iter()
        .any(|name| ka_engine::mcp::wire_prefix(name) == want)
    {
        return None;
    }
    Some(format!(
        "mcp {server}: not available in this ka session (disabled by a feature toggle, \
         the session allowlist or --safe-mode)"
    ))
}
/// Connect to `srv` (20 s gate) and check its live tool list against the
/// pin (WP-11) — the `ka mcp` surfaces' shared front door. A first-sight
/// pin is recorded; a configured `pin_sha256` mismatch is a hard refusal
/// (the error is the full report).
async fn mcp_connect_pinned(
    srv: &ka_engine::mcp::McpServerConfig,
) -> Result<
    (
        ka_engine::mcp::McpClient,
        Vec<ka_engine::mcp::McpTool>,
        ka_engine::mcp_pins::Observation,
    ),
    String,
> {
    let (client, tools) = tokio::time::timeout(
        std::time::Duration::from_secs(20),
        ka_engine::mcp::McpClient::spawn_connect(srv),
    )
    .await
    .map_err(|_| format!("mcp {}: connect timed out", srv.name))?
    .map_err(|e| format!("mcp {}: {e}", srv.name))?;
    let observation = ka_engine::mcp_pins::observe(srv, &tools);
    if let ka_engine::mcp_pins::Observation::Refused(refusal) = &observation {
        return Err(refusal.to_string());
    }
    Ok((client, tools, observation))
}

/// One line for `ka mcp` output: the pin verdict beside the live
/// `tools/list` digest — the exact value `pin_sha256` takes.
fn pin_line(
    tools: &[ka_engine::mcp::McpTool],
    observation: &ka_engine::mcp_pins::Observation,
) -> String {
    use ka_engine::mcp_pins::Observation;
    let digest = ka_engine::mcp_pins::list_sha256(tools);
    match observation {
        Observation::Trusted => format!("tools/list sha256 {digest} — pin ok"),
        Observation::Pinned { tools, .. } => {
            format!("tools/list sha256 {digest} — pin recorded ({tools} tools)")
        }
        Observation::Drift(_) => format!(
            "tools/list sha256 {digest} — SCHEMA DRIFT: differs from the pin; review, then \
             `ka mcp re-pin`"
        ),
        Observation::Refused(_) => format!("tools/list sha256 {digest} — refused"),
    }
}

async fn run_mcp(cmd: Option<McpCmd>) -> Result<ExitCode, String> {
    let trust = trust_for_cwd(false);
    // a session's child resolves the chain its session was built from
    let session = split_session_config(
        std::env::var_os(ka_engine::mcp::SESSION_CONFIG_ENV),
        std::env::var_os(ka_engine::mcp::SESSION_PROFILE_ENV),
        std::env::var_os(ka_engine::mcp::SESSION_NO_USER_CONFIG_ENV),
    );
    let cfg = load_config(
        &session.configs,
        None,
        None,
        trusted_project_cwd(trust),
        &FeatureFlags::default(),
        session.skip_user,
        session.profile,
    )?;
    match cmd {
        None => {
            if cfg.mcp.is_empty() {
                println!("no [[mcp]] servers configured (~/.config/ka/ka.toml or .ka/ka.toml)");
                return Ok(ExitCode::SUCCESS);
            }
            // one read for the whole arm: a session's export is authoritative
            let session_env = std::env::var(ka_engine::mcp::SESSION_MCP_ENV).ok();
            for server in &cfg.mcp {
                if let Some(reason) =
                    mcp_policy_decision(&cfg, session_env.as_deref(), &server.name)
                {
                    println!("{:<16} refused: {reason}", server.name);
                    continue;
                }
                println!(
                    "{:<16} {} {}",
                    server.name,
                    server
                        .command
                        .clone()
                        .unwrap_or_else(|| server.url.clone().unwrap_or_default()),
                    server.args.join(" ")
                );
                match mcp_connect_pinned(server).await {
                    Ok((_client, tools, observation)) => {
                        println!("  {}", pin_line(&tools, &observation));
                        for t in &tools {
                            let desc: String = t.description.chars().take(60).collect();
                            println!("  {:<34} {}", t.name, desc);
                        }
                        if tools.is_empty() {
                            println!("  (no tools)");
                        }
                    }
                    Err(e) => {
                        for line in e.lines() {
                            println!("  ✗ {line}");
                        }
                    }
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Some(McpCmd::Tools { server, tool, json }) => {
            let Some(srv) = cfg.mcp.iter().find(|s| s.name == server) else {
                return Err(format!("no configured [[mcp]] server named {server:?}"));
            };
            if let Some(reason) = mcp_policy_refusal(&cfg, &server) {
                return Err(reason);
            }
            let (_client, tools, observation) = mcp_connect_pinned(srv).await?;
            // the digest to pin, and the pin verdict — the review step
            // before `ka mcp re-pin` (plain output only: `--json` stays
            // machine-readable)
            if !json {
                println!("{}", pin_line(&tools, &observation));
                if let ka_engine::mcp_pins::Observation::Drift(report) = &observation {
                    println!("  {report}");
                }
            }
            let visible: Vec<&ka_engine::mcp::McpTool> = tools
                .iter()
                .filter(|t| srv.tool_enabled(&t.raw_name, &t.name))
                .collect();
            if let Some(wanted) = tool {
                let Some(t) = visible
                    .iter()
                    .find(|t| t.raw_name == wanted || t.name == wanted)
                else {
                    return Err(format!(
                        "mcp {server}: tool {wanted:?} not found (or disabled by policy)"
                    ));
                };
                if json {
                    let obj = serde_json::json!({
                        "name": t.raw_name,
                        "description": t.description,
                        "inputSchema": t.schema,
                    });
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&obj).unwrap_or_else(|_| obj.to_string())
                    );
                } else {
                    println!("{}", t.raw_name);
                    if !t.description.is_empty() {
                        println!("{}", t.description);
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&t.schema)
                            .unwrap_or_else(|_| t.schema.to_string())
                    );
                }
            } else if json {
                let list: Vec<serde_json::Value> = visible
                    .iter()
                    .map(|t| {
                        serde_json::json!({
                            "name": t.raw_name,
                            "description": t.description,
                        })
                    })
                    .collect();
                println!(
                    "{}",
                    serde_json::to_string_pretty(&list).unwrap_or_else(|_| "[]".to_string())
                );
            } else if visible.is_empty() {
                println!("(no enabled tools on {server})");
            } else {
                for t in visible {
                    let desc: String = t.description.chars().take(80).collect();
                    println!("{:<32} {}", t.raw_name, desc);
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        Some(McpCmd::Call { server, tool, args }) => {
            let Some(srv) = cfg.mcp.iter().find(|s| s.name == server) else {
                return Err(format!("no configured [[mcp]] server named {server:?}"));
            };
            if let Some(reason) = mcp_policy_refusal(&cfg, &server) {
                return Err(reason);
            }
            let parsed: serde_json::Value = serde_json::from_str(&args)
                .map_err(|e| format!("mcp call: invalid JSON arguments: {e}"))?;
            if !parsed.is_object() {
                return Err("mcp call: arguments must be a JSON object".to_string());
            }
            let (mut client, tools, observation) = mcp_connect_pinned(srv).await?;
            // WP-11: a drifted list is not called blind — the user
            // reviews and re-pins first (the session twin asks instead)
            if let ka_engine::mcp_pins::Observation::Drift(report) = &observation {
                return Err(format!(
                    "{report}\n\nThe call was NOT run: review the change with `ka mcp tools \
                     {server}`, then `ka mcp re-pin {server}` if it is legitimate."
                ));
            }
            let matched = tools
                .iter()
                .find(|t| t.raw_name == tool || t.name == tool)
                .ok_or_else(|| format!("mcp {server}: tool {tool:?} not found"))?;
            if !srv.tool_enabled(&matched.raw_name, &matched.name) {
                return Err(format!(
                    "mcp {server}: tool {:?} is disabled by config policy",
                    matched.raw_name
                ));
            }
            let mut out = client
                .call_tool_timeout(&matched.raw_name, parsed, srv.effective_tool_timeout())
                .await
                .map_err(|e| format!("mcp {server} {}: {e}", matched.raw_name))?;
            if let Some(cap) = srv.effective_output_limit() {
                if out.chars().count() > cap {
                    let cut: String = out.chars().take(cap).collect();
                    out = format!("{cut}\n[truncated at {cap} chars by output_limit]");
                }
            }
            println!("{out}");
            Ok(ExitCode::SUCCESS)
        }
        Some(McpCmd::RePin { server }) => {
            let Some(srv) = cfg.mcp.iter().find(|s| s.name == server) else {
                return Err(format!("no configured [[mcp]] server named {server:?}"));
            };
            if let Some(reason) = mcp_policy_refusal(&cfg, &server) {
                return Err(reason);
            }
            let (_client, tools) = tokio::time::timeout(
                std::time::Duration::from_secs(20),
                ka_engine::mcp::McpClient::spawn_connect(srv),
            )
            .await
            .map_err(|_| format!("mcp {server}: connect timed out"))?
            .map_err(|e| format!("mcp {server}: {e}"))?;
            // the explicit accept: the live list becomes the pin, whatever
            // it was before
            let re = ka_engine::mcp_pins::re_pin(srv, &tools);
            let digest = &re.pin.sha256;
            if let Some(configured) = &re.configured_mismatch {
                return Err(format!(
                    "mcp {server}: pin store updated to {digest}, but `pin_sha256` in ka.toml \
                     still names {configured} — set `pin_sha256 = \"{digest}\"` to accept this \
                     list"
                ));
            }
            match &re.previous {
                Some(previous) if previous.sha256 == *digest => {
                    println!(
                        "mcp {server}: pin unchanged (tools/list sha256 {digest}, {} tools)",
                        tools.len()
                    );
                }
                Some(previous) => {
                    println!(
                        "mcp {server}: re-pinned tools/list sha256 {digest} ({} tools; was {})",
                        tools.len(),
                        previous.sha256
                    );
                    let changes = ka_engine::mcp_pins::diff(previous, &tools);
                    if !changes.is_empty() {
                        println!("  accepted: {}", ka_engine::mcp_pins::describe(&changes));
                    }
                }
                None => println!(
                    "mcp {server}: pinned tools/list sha256 {digest} ({} tools) — first pin",
                    tools.len()
                ),
            }
            println!("a running session picks the new pin up on `/mcp refresh`");
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn run_providers() -> Result<ExitCode, String> {
    let header = format!(
        "{:<24} {:<26} {:<8} {}",
        "provider", "api key env", "key", "endpoint"
    );
    println!("{header}");
    // curated registry first, then catalog-derived vendors (models.dev:
    // coding plans, provider tiers, ...) the registry does not know
    let mut seen: Vec<String> = Vec::new();
    let mut rows: Vec<(String, String, bool, String)> = Vec::new();
    for p in ka_dialect::providers::PROVIDERS {
        let env = p.key_env.unwrap_or("-").to_string();
        let set = p.key_env.is_some_and(ka_dialect::auth::key_is_set);
        seen.push(p.name.to_string());
        rows.push((p.name.to_string(), env, set, p.base_url.to_string()));
    }
    let catalog = ka_dialect::dialects::Catalog::embedded();
    for (id, d) in catalog.dialects.iter() {
        let Some(vendor) = id.split('/').next() else {
            continue;
        };
        if seen.iter().any(|s| s == vendor) || vendor.len() > 24 {
            continue;
        }
        let Some(base_url) = d.base_url.clone() else {
            continue;
        };
        if base_url.is_empty() {
            continue;
        }
        let env = d.api_key_env.clone().unwrap_or_else(|| "-".to_string());
        let set = d
            .api_key_env
            .as_deref()
            .is_some_and(ka_dialect::auth::key_is_set);
        seen.push(vendor.to_string());
        rows.push((vendor.to_string(), env, set, base_url));
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, env, set, base_url) in rows {
        let set = if env == "-" {
            "n/a"
        } else if set {
            "yes"
        } else {
            "no"
        };
        println!("{:<24} {:<26} {:<8} {}", name, env, set, base_url);
    }
    println!("\nany provider/<model> selector works against these vendors, catalog row or not");
    Ok(ExitCode::SUCCESS)
}

/// The gate already found this project untrusted in this process. The
/// TUI and the child paths re-check the gate while they run; a refusal
/// stands for the process, and is said once.
static TRUST_ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether this project ships gateable content — anything ka loads
/// only for a trusted project: `.ka/` (config, skills, hooks, agents,
/// rules, commands, styles, themes, scripts), the repo-local
/// instruction files, `MEMORY.md`, `.env`, and the `.agents/` /
/// `.claude/` directories. Nothing gateable → nothing to trust, and no
/// prompt: without this a project whose only content is an
/// `AGENTS.md` could never be approved.
fn has_gateable_ka(cwd: &std::path::Path) -> bool {
    ka_engine::conventions::has_gateable_layers(cwd, &pre_trust_fallbacks())
}

/// Whether the project layer of `cwd` may load: its instructions,
/// `MEMORY.md`, `.env`, config, skills and hooks. Prompts on a TTY (on
/// first sighting, and again when the pinned `.ka/` content drifted),
/// skips with a note otherwise. `--trust` forces. The store itself
/// lives in [`ka_engine::trust`]; the project root (nearest `.git`
/// ancestor, else `cwd`) is what gets approved, so one approval covers
/// every session inside the same project.
fn project_config_trusted(cwd: &std::path::Path, force_trust: bool) -> bool {
    // nothing to trust — and no prompt — without gateable content
    if !has_gateable_ka(cwd) {
        return false;
    }
    let status = ka_engine::trust::trust_status(cwd);
    if status == ka_engine::trust::TrustStatus::Trusted {
        ka_dialect::auth::allow_project_dotenv();
        return true;
    }
    if force_trust {
        return trust_approved(cwd);
    }
    if TRUST_ASKED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    // prompt only when interactive
    if std::io::IsTerminal::is_terminal(&std::io::stdin()) {
        eprintln!("{}", trust_prompt(cwd, &status));
        let mut line = String::new();
        if std::io::stdin().read_line(&mut line).is_ok() {
            let ans = line.trim().to_lowercase();
            if ans == "y" || ans == "yes" {
                return trust_approved(cwd);
            }
        }
    }
    warn_untrusted_conventions(cwd);
    false
}

/// Record the approval and open, in this process, the layers that need
/// it beyond the store: the dotenv scan is lazy and one-shot, so the
/// project `.env` is admitted before any token can resolve.
fn trust_approved(cwd: &std::path::Path) -> bool {
    ka_engine::trust::approve(cwd);
    ka_dialect::auth::allow_project_dotenv();
    true
}

/// The interactive trust prompt: what the project carries, why it is
/// asked (first sighting, or drift since the last approval), and what
/// trusting loads.
fn trust_prompt(cwd: &std::path::Path, status: &ka_engine::trust::TrustStatus) -> String {
    let root = ka_engine::project_root(cwd);
    let canonical = ka_engine::canonicalize(&root).unwrap_or(root);
    let why = match status {
        ka_engine::trust::TrustStatus::Drift { .. } => format!(
            "was trusted before, but {}",
            status.drift_summary().unwrap_or_default()
        ),
        _ => format!(
            "has project content ka loads only for trusted projects: {}",
            ka_engine::conventions::untrusted_gateable_layers_with(cwd, &pre_trust_fallbacks())
                .join(", ")
        ),
    };
    format!(
        "ka: this project (root: {}) {why}.\n   Trust it (loads its instructions \
         (AGENTS.md/CLAUDE.md/MEMORY.md), .env, config, skills and hooks)? [y/N]",
        canonical.display()
    )
}

/// Note on stderr for a project whose layers the engine skips —
/// [`untrusted_conventions_note`], when there is one.
fn warn_untrusted_conventions(cwd: &std::path::Path) {
    if let Some(note) = untrusted_conventions_note(cwd, &ka_engine::trust::trust_status(cwd)) {
        eprintln!("{note}");
    }
}

/// The note for a project whose layers the engine skips: every layer by
/// name, and the fix. `None` when the project is trusted or carries
/// nothing gateable.
fn untrusted_conventions_note(
    cwd: &std::path::Path,
    status: &ka_engine::trust::TrustStatus,
) -> Option<String> {
    let layers =
        ka_engine::conventions::untrusted_gateable_layers_with(cwd, &pre_trust_fallbacks());
    if layers.is_empty() {
        return None;
    }
    let list = layers.join(", ");
    let it = if layers.len() == 1 { "it" } else { "them" };
    Some(match status {
        ka_engine::trust::TrustStatus::Drift { .. } => format!(
            "ka: project NOT trusted — {}; skipping {it} (pass --trust to re-approve)",
            status.drift_summary().unwrap_or_default()
        ),
        _ => format!(
            "ka: project {list} present but NOT trusted; skipping {it} (pass --trust to enable)"
        ),
    })
}

#[cfg(test)]
mod trust_gate_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use ka_engine::trust::TrustStatus;

    /// A fresh temp project (`git`: with a `.git` marker), for the caller
    /// to fill and remove.
    fn temp_project(tag: &str, git: bool) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ka-gate-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        if git {
            std::fs::create_dir_all(dir.join(".git")).unwrap();
        }
        dir
    }

    fn write(root: &Path, rel: &str, body: &str) {
        let path = root.join(rel);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, body).unwrap();
    }

    #[test]
    fn has_gateable_ka_covers_every_trusted_only_layer() {
        // nothing ka gates on: not gateable, empty directories included
        let plain = temp_project("plain", false);
        assert!(!has_gateable_ka(&plain));
        for dir in [
            ".ka/skills",
            ".ka/hooks",
            ".ka/agents",
            ".ka/rules",
            ".agents",
            ".claude",
        ] {
            std::fs::create_dir_all(plain.join(dir)).unwrap();
        }
        assert!(!has_gateable_ka(&plain));
        std::fs::remove_dir_all(&plain).unwrap();

        // each layer on its own makes a project gateable
        for rel in [
            ".ka/ka.toml",
            ".ka/skills/ship/SKILL.md",
            ".ka/hooks/pre-commit.sh",
            ".ka/agents/reviewer.md",
            ".ka/rules/style.md",
            ".ka/commands/ship.md",
            ".ka/styles/terse.md",
            ".ka/themes/x.toml",
            ".ka/scripts/macro.js",
            ".agents/skills/x/SKILL.md",
            ".claude/rules/x.md",
            "AGENTS.md",
            "AGENTS.override.md",
            "CLAUDE.md",
            "MEMORY.md",
            ".env",
        ] {
            let proj = temp_project("layer", true);
            write(&proj, rel, "content\n");
            assert!(
                has_gateable_ka(&proj),
                "{rel} alone makes the project gateable"
            );
            std::fs::remove_dir_all(&proj).unwrap();
        }
    }

    #[test]
    fn has_gateable_ka_sees_layers_between_the_root_and_the_launch_dir() {
        let proj = temp_project("launch", true);
        let deep = proj.join("crates/ka/src");
        std::fs::create_dir_all(&deep).unwrap();
        assert!(!has_gateable_ka(&deep));
        // a layer between the root and the launch dir
        write(&proj, "crates/AGENTS.md", "mid rules\n");
        assert!(has_gateable_ka(&deep));
        assert!(
            !has_gateable_ka(&proj),
            "the root's own view stops at itself"
        );
        std::fs::remove_dir_all(&proj).unwrap();

        // the .env ka reads is the launch dir's
        let other = temp_project("launch-env", true);
        let sub = other.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        write(&sub, ".env", "K=1\n");
        assert!(has_gateable_ka(&sub));
        assert!(!has_gateable_ka(&other));
        std::fs::remove_dir_all(&other).unwrap();
    }

    #[test]
    fn has_gateable_ka_counts_configured_fallback_names() {
        let dir = temp_project("fallbacks", false);
        let layer = dir.join("extra.toml");
        std::fs::write(
            &layer,
            "project_doc_fallback_filenames = [\"CONTEXT.md\"]\n",
        )
        .unwrap();
        let proj = temp_project("fallback-proj", true);
        write(&proj, "CONTEXT.md", "context\n");
        assert!(!has_gateable_ka(&proj), "unknown names are not gateable");
        set_pre_trust_fallbacks(&[layer], true, None);
        assert!(pre_trust_fallbacks().iter().any(|n| n == "CONTEXT.md"));
        assert!(
            has_gateable_ka(&proj),
            "a configured fallback file is gateable"
        );
        set_pre_trust_fallbacks(&[], true, None);
        assert!(pre_trust_fallbacks().iter().all(|n| n != "CONTEXT.md"));
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&proj).unwrap();
    }

    #[test]
    fn ungated_fallbacks_drop_a_broken_layer() {
        // the real load fails loudly on it; for the gate it contributes
        // nothing (nothing gets approved on a config ka cannot read)
        let dir = temp_project("broken", false);
        let layer = dir.join("extra.toml");
        std::fs::write(&layer, "project_doc_fallback_filenames = [\"CONTEXT.md\"\n").unwrap();
        assert!(
            ungated_fallbacks(std::slice::from_ref(&layer), true, None)
                .iter()
                .all(|n| n != "CONTEXT.md")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn note_names_every_skipped_layer_and_the_fix() {
        let proj = temp_project("note", true);
        for (rel, body) in [
            ("AGENTS.md", "rules\n"),
            ("MEMORY.md", "memory\n"),
            (".env", "K=1\n"),
            (".ka/hooks/pre-commit.sh", "exit 0\n"),
        ] {
            write(&proj, rel, body);
        }
        assert_eq!(
            untrusted_conventions_note(&proj, &TrustStatus::Untrusted).as_deref(),
            Some(
                "ka: project AGENTS.md, MEMORY.md, .env, .ka/hooks present but NOT trusted; \
                 skipping them (pass --trust to enable)"
            )
        );
        // one layer: "it"
        let single = temp_project("note-single", true);
        write(&single, "CLAUDE.md", "rules\n");
        assert_eq!(
            untrusted_conventions_note(&single, &TrustStatus::Untrusted).as_deref(),
            Some(
                "ka: project CLAUDE.md present but NOT trusted; skipping it (pass --trust to enable)"
            )
        );
        // drift: what changed, and re-approval as the fix
        assert_eq!(
            untrusted_conventions_note(
                &proj,
                &TrustStatus::Drift {
                    changed: vec![".ka/hooks/pre-commit.sh".to_string()]
                }
            )
            .as_deref(),
            Some(
                "ka: project NOT trusted — its .ka/ content changed since it was trusted: \
                 .ka/hooks/pre-commit.sh; skipping them (pass --trust to re-approve)"
            )
        );
        // nothing gateable: nothing to say
        let plain = temp_project("note-plain", false);
        assert_eq!(
            untrusted_conventions_note(&plain, &TrustStatus::Untrusted),
            None
        );
        std::fs::remove_dir_all(&proj).unwrap();
        std::fs::remove_dir_all(&single).unwrap();
        std::fs::remove_dir_all(&plain).unwrap();
    }

    #[test]
    fn prompt_says_what_trusting_loads_and_why_it_is_asked() {
        const ASK: &str = "Trust it (loads its instructions (AGENTS.md/CLAUDE.md/MEMORY.md), .env, config, skills and hooks)? [y/N]";
        let proj = temp_project("prompt", true);
        write(&proj, ".env", "K=1\n");
        let prompt = trust_prompt(&proj, &TrustStatus::Untrusted);
        assert_eq!(
            prompt,
            format!(
                "ka: this project (root: {}) has project content ka loads only for trusted \
                 projects: .env.\n   {ASK}",
                ka_engine::canonicalize(&proj).unwrap().display()
            )
        );
        let drift = trust_prompt(
            &proj,
            &TrustStatus::Drift {
                changed: vec![".ka/ka.toml".to_string()],
            },
        );
        assert_eq!(
            drift,
            format!(
                "ka: this project (root: {}) was trusted before, but its .ka/ content changed \
                 since it was trusted: .ka/ka.toml.\n   {ASK}",
                ka_engine::canonicalize(&proj).unwrap().display()
            )
        );
        std::fs::remove_dir_all(&proj).unwrap();
    }
}

/// Deterministic starter AGENTS.md from repo shape (no model call).
/// Generated at the root project — the nearest `.git` ancestor of the
/// launch dir, else the launch dir — where ka and other agents read it.
///
/// GIT-06: when foreign agent rule files exist (.cursorrules,
/// .cursor/rules/*.mdc, .github/copilot-instructions.md), their content
/// is imported into the generated AGENTS.md under clearly marked
/// `## Imported rules (…)` sections — the originals are never touched.
/// `--no-import` skips the merge entirely.
fn run_init(no_import: bool) -> Result<ExitCode, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("cwd: {e}"))?;
    let root = ka_engine::project_root(&cwd);
    let (target, imported) = init_agents_md(&root, !no_import)?;
    println!("wrote {}", target.display());
    println!(
        "edit it to describe real conventions; ka reads it automatically once you trust the project"
    );
    for src in imported {
        println!(
            "imported rules from {} (original left untouched)",
            src.display()
        );
    }
    Ok(ExitCode::SUCCESS)
}

/// Generate AGENTS.md at `root` (refusing to overwrite) and, when
/// `import_rules`, append the foreign rule sections. Returns the written
/// path and the source files whose content was imported.
fn init_agents_md(root: &Path, import_rules: bool) -> Result<(PathBuf, Vec<PathBuf>), String> {
    let target = root.join("AGENTS.md");
    if target.exists() {
        return Err(format!(
            "AGENTS.md already exists at {}; refusing to overwrite",
            target.display()
        ));
    }

    let mut langs = Vec::new();
    if root.join("Cargo.toml").exists() {
        langs.push(("Rust", "cargo build", "cargo test"));
    }
    if root.join("package.json").exists() {
        langs.push(("TypeScript/JavaScript", "npm install", "npm test"));
    }
    if root.join("go.mod").exists() {
        langs.push(("Go", "go build ./...", "go test ./..."));
    }
    if root.join("pyproject.toml").is_file() || root.join("requirements.txt").is_file() {
        langs.push(("Python", "pip install -e .", "pytest"));
    }
    let git = root.join(".git").exists();

    let mut body =
        String::from("# AGENTS.md\n\nGuidance for AI agents working in this repository.\n\n");
    if let Some((lang, build, test)) = langs.first() {
        body.push_str(&format!(
            "## Project\n\n- Language: {lang}\n- Build: `{build}`\n- Test: `{test}`\n{}\n",
            if git {
                "- VCS: git (never commit directly to main)\n"
            } else {
                ""
            }
        ));
    }
    if langs.len() > 1 {
        body.push_str("(Multiple build systems detected — refine this list.)\n\n");
    }
    body.push_str(
        "## Conventions\n\n- Describe code style, naming, and layout rules here.\n- List commands that must pass before finishing a task.\n\n## Notes\n\n- Anything an agent should know (quirks, forbidden areas, deployment).\n",
    );

    let mut imported = Vec::new();
    if import_rules {
        append_imported_rules(&mut body, root, &mut imported)?;
    }
    std::fs::write(&target, body).map_err(|e| format!("write: {e}"))?;
    Ok((target, imported))
}

/// Append the foreign rule sections onto `body`: cursor sources first
/// (.cursorrules, then .cursor/rules/*.mdc sorted by name), then
/// copilot (.github/copilot-instructions.md). Every source is marked
/// with its origin; the source files themselves are read-only inputs.
fn append_imported_rules(
    body: &mut String,
    root: &Path,
    imported: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let mut cursor_sources: Vec<PathBuf> = Vec::new();
    let cursorrules = root.join(".cursorrules");
    if cursorrules.is_file() {
        cursor_sources.push(cursorrules);
    }
    let rules_dir = root.join(".cursor").join("rules");
    if rules_dir.is_dir() {
        let mut mdc: Vec<PathBuf> = std::fs::read_dir(&rules_dir)
            .map_err(|e| format!("read {}: {e}", rules_dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "mdc"))
            .collect();
        mdc.sort();
        cursor_sources.extend(mdc);
    }
    append_rule_family(body, root, "cursor", &cursor_sources, imported)?;
    let copilot = root.join(".github").join("copilot-instructions.md");
    let copilot_sources = if copilot.is_file() {
        vec![copilot]
    } else {
        Vec::new()
    };
    append_rule_family(body, root, "copilot", &copilot_sources, imported)?;
    Ok(())
}

/// One `## Imported rules (<family>)` section listing every source and
/// embedding each file's content behind an origin marker. Sources whose
/// content is empty/whitespace are skipped entirely (no empty section).
fn append_rule_family(
    body: &mut String,
    root: &Path,
    family: &str,
    sources: &[PathBuf],
    imported: &mut Vec<PathBuf>,
) -> Result<(), String> {
    let mut blocks: Vec<(String, String)> = Vec::new();
    for src in sources {
        let rel = src
            .strip_prefix(root)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| src.to_string_lossy().into_owned());
        let content = std::fs::read_to_string(src).map_err(|e| format!("read {rel}: {e}"))?;
        let trimmed = content.trim();
        if trimmed.is_empty() {
            continue;
        }
        blocks.push((rel, trimmed.to_string()));
    }
    if blocks.is_empty() {
        return Ok(());
    }
    body.push_str(&format!("\n## Imported rules ({family})\n\n"));
    body.push_str(&format!(
        "Imported by `ka init` from the {family} rule file(s) below — \
         ka reads AGENTS.md, not the sources. The original files are \
         untouched: edit one side or the other, not both.\n"
    ));
    for (rel, content) in blocks {
        body.push_str(&format!(
            "\n<!-- from {rel} — imported by `ka init`; the original file is untouched -->\n\n{content}\n"
        ));
        imported.push(root.join(&rel));
    }
    Ok(())
}

/// `--var k=v` overrides for `ka recipe`: split on the first `=`, the
/// key must be non-empty. Values may contain `=`.
fn parse_var_overrides(args: &[String]) -> Result<Vec<(String, String)>, String> {
    args.iter()
        .map(|arg| {
            let (k, v) = arg
                .split_once('=')
                .ok_or_else(|| format!("--var expects k=v, got {arg:?}"))?;
            if k.is_empty() {
                return Err(format!("--var key must be non-empty, got {arg:?}"));
            }
            Ok((k.to_string(), v.to_string()))
        })
        .collect()
}

/// Headless rewind: attach to the latest strand and drop N turns.
async fn run_rewind(turns: u32) -> Result<ExitCode, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("cwd: {e}"))?;
    let latest = ka_strand::latest(&cwd)
        .map_err(|e| format!("listing strands: {e}"))?
        .ok_or_else(|| "no strands for this directory".to_string())?;
    println!("rewinding {} turn(s) in {}", turns, latest.path.display());

    let choice = match ka_engine::read_waypoint() {
        Some((way_cwd, path)) if same_dir(&way_cwd, &cwd) && path.exists() => {
            ka_engine::StrandChoice::Path(path)
        }
        _ => ka_engine::StrandChoice::Path(latest.path.clone()),
    };
    // rewind only reads strand files — it must not silently approve the
    // project's .ka layer (trust is a side effect no reader should trip)
    let cfg = load_config(&[], None, None, None, &FeatureFlags::default(), false, None)?;
    let catalog = build_catalog(&[], true).await?;
    let mut handle = ka_engine::spawn_full(cfg, catalog, choice);
    handle
        .commands
        .send(ka_protocol::Command::Rewind { turns })
        .await
        .map_err(|_| "engine closed")?;
    while let Some(evt) = handle.events.recv().await {
        match evt {
            ka_protocol::Event::Note { message } => println!("  {message}"),
            ka_protocol::Event::Error { message, .. } => {
                eprintln!("ka: {message}");
                return Ok(ExitCode::FAILURE);
            }
            ka_protocol::Event::Idle => break,
            _ => {}
        }
    }
    Ok(ExitCode::SUCCESS)
}

/// Export the latest (or waypoint) strand as markdown, HTML, JSONL, or a
/// foreign session format (`claude`, `codex`, `pi`, `opencode`). Every
/// foreign format writes the strand's active logical view — rewound,
/// collapsed and pre-edit content stays in the file, never in the export.
fn run_export(
    out: Option<PathBuf>,
    session: Option<String>,
    format: Option<&str>,
    html: bool,
    jsonl: bool,
) -> Result<ExitCode, String> {
    if html && jsonl {
        return Err("--html and --jsonl are mutually exclusive".to_string());
    }
    if format.is_some() && (html || jsonl) {
        return Err("--format cannot be combined with --html or --jsonl".to_string());
    }
    let fmt = match (format, html, jsonl) {
        (Some(f), _, _) => f,
        (None, true, false) => "html",
        (None, false, true) => "jsonl",
        (None, false, false) => "markdown",
        (None, true, true) => unreachable!("checked above"),
    };
    if !matches!(
        fmt,
        "markdown" | "md" | "html" | "jsonl" | "claude" | "codex" | "pi" | "opencode"
    ) {
        return Err(format!(
            "unknown export format {fmt:?}; supported formats: markdown, html, jsonl, claude, codex, pi, opencode"
        ));
    }
    let cwd = std::env::current_dir().map_err(|e| format!("cwd: {e}"))?;
    let target = match session {
        Some(id) => match resolve_session(&cwd, &id)? {
            ka_engine::StrandChoice::Path(path) => path,
            _ => unreachable!("resolve_session returns a path"),
        },
        None => match ka_engine::read_waypoint() {
            Some((way_cwd, path)) if same_dir(&way_cwd, &cwd) && path.exists() => path,
            _ => {
                ka_strand::latest(&cwd)
                    .map_err(|e| format!("listing strands: {e}"))?
                    .ok_or_else(|| "no strands for this directory".to_string())?
                    .path
            }
        },
    };
    let records = ka_strand::read(&target).map_err(|e| format!("{}: {e}", target.display()))?;
    if matches!(fmt, "jsonl" | "claude" | "codex" | "pi" | "opencode") {
        let text = match fmt {
            "jsonl" => {
                ka_strand::render_jsonl(&records).map_err(|e| format!("render jsonl: {e}"))?
            }
            "claude" => session_import::export_claude(&records),
            "codex" => session_import::export_codex(&records),
            "pi" => session_import::export_pi(&records),
            "opencode" => session_import::export_opencode(&records),
            _ => unreachable!("matched above"),
        };
        return match out {
            Some(path) => {
                std::fs::write(&path, &text).map_err(|e| format!("{}: {e}", path.display()))?;
                println!("wrote {}", path.display());
                Ok(ExitCode::SUCCESS)
            }
            None => {
                print!("{text}");
                Ok(ExitCode::SUCCESS)
            }
        };
    }
    let is_html = fmt == "html";
    let md = ka_strand::render_markdown(&records);
    // the html path derives its output name from the strand when -o is
    // omitted, so `ka export --html` just works
    let out = match (out, is_html) {
        (Some(path), _) => Some(path),
        (None, true) => Some(cwd.join(format!(
            "{}.html",
            target
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "ka-export".to_string())
        ))),
        (None, false) => None,
    };
    match out {
        Some(path) => {
            if is_html {
                let title = ka_strand::title_of(&records);
                let page = ka_strand::render_html(&title, &md);
                std::fs::write(&path, page).map_err(|e| format!("{}: {e}", path.display()))?;
            } else {
                std::fs::write(&path, &md).map_err(|e| format!("{}: {e}", path.display()))?;
            }
            println!("wrote {}", path.display());
        }
        None => print!("{md}"),
    }
    Ok(ExitCode::SUCCESS)
}

/// Generate a structured Change Receipt from a strand and its workspace diff.
fn run_receipt(
    strand: Option<String>,
    format: &str,
    output: Option<PathBuf>,
) -> Result<ExitCode, String> {
    let cwd = std::env::current_dir().map_err(|e| format!("cwd: {e}"))?;
    let target = match strand {
        Some(id) => match resolve_session(&cwd, &id)? {
            ka_engine::StrandChoice::Path(path) => path,
            _ => unreachable!("resolve_session returns a path"),
        },
        None => match ka_engine::read_waypoint() {
            Some((way_cwd, path)) if same_dir(&way_cwd, &cwd) && path.exists() => path,
            _ => {
                ka_strand::latest(&cwd)
                    .map_err(|e| format!("listing strands: {e}"))?
                    .ok_or_else(|| "no strands for this directory".to_string())?
                    .path
            }
        },
    };
    let records = ka_strand::read(&target).map_err(|e| format!("{}: {e}", target.display()))?;
    let diff_cwd = records
        .iter()
        .find_map(|r| match r {
            ka_strand::Record::Header { cwd: h_cwd, .. } if !h_cwd.is_empty() => {
                let p = PathBuf::from(h_cwd);
                p.exists().then_some(p)
            }
            _ => None,
        })
        .unwrap_or(cwd);
    let since_ts = records.iter().find_map(|r| match r {
        ka_strand::Record::Header { ts, .. } if !ts.is_empty() => Some(ts.as_str()),
        _ => None,
    });
    let cfg = load_config(
        &[],
        None,
        None,
        Some(diff_cwd.clone()),
        &FeatureFlags::default(),
        false,
        None,
    )
    .ok();
    let budget = receipt::diff_budget_for(cfg.as_ref(), &diff_cwd);
    let git_stats = receipt::collect_git_diff_stats_since(&diff_cwd, since_ts);
    let change_receipt = receipt::build_receipt(&records, &git_stats, budget);
    let rendered = match format {
        "json" => serde_json::to_string_pretty(&change_receipt)
            .map_err(|e| format!("serialize receipt: {e}"))?,
        _ => receipt::format_markdown(&change_receipt),
    };
    match output {
        Some(path) => {
            std::fs::write(&path, &rendered).map_err(|e| format!("{}: {e}", path.display()))?;
            println!("wrote {}", path.display());
        }
        None => {
            if rendered.ends_with('\n') {
                print!("{rendered}");
            } else {
                println!("{rendered}");
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn read_stdin() -> Result<String, String> {
    use std::io::Read;
    let mut buf = String::new();
    std::io::stdin()
        .read_to_string(&mut buf)
        .map_err(|e| format!("stdin: {e}"))?;
    Ok(buf)
}

#[cfg(test)]
mod feature_flag_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn spec(s: &str) -> ka_protocol::FeatureSpec {
        s.parse().unwrap()
    }

    #[test]
    fn disable_flags_union_and_enable_removes() {
        // config disabled skills; flags add agents and re-enable skills
        let mut cfg = Config::parse_layer("[features]\ndisable = [\"skills\"]\n", "user").unwrap();
        let flags = FeatureFlags {
            disable: vec![spec("agents"), spec("mcp:github")],
            enable: vec![spec("skills")],
            sandbox: Some("fs".to_string()),
        };
        flags.apply(&mut cfg);
        assert_eq!(
            cfg.features.disable,
            vec!["agents".to_string(), "mcp:github".to_string()],
            "union minus enable"
        );
        assert_eq!(cfg.sandbox.mode.as_deref(), Some("fs"));
    }

    #[test]
    fn enable_over_nothing_is_a_noop() {
        let mut cfg = Config::default();
        FeatureFlags {
            disable: Vec::new(),
            enable: vec![spec("web")],
            sandbox: None,
        }
        .apply(&mut cfg);
        assert!(cfg.features.disable.is_empty());
    }

    #[test]
    fn cli_parses_comma_separated_specs_and_rejects_unknown() {
        use clap::Parser;
        let cli = Cli::try_parse_from(["ka", "--disable", "agents,mcp:github", "--sandbox", "fs"])
            .unwrap();
        assert_eq!(cli.disable, vec![spec("agents"), spec("mcp:github")]);
        assert_eq!(cli.sandbox.as_deref(), Some("fs"));
        assert!(
            Cli::try_parse_from(["ka", "--disable", "bogus"]).is_err(),
            "unknown specs fail at flag parse"
        );
        assert!(
            Cli::try_parse_from(["ka", "--sandbox", "jail"]).is_err(),
            "unknown sandbox modes fail at flag parse"
        );
        // the run subcommand carries the same grammar
        let cli = Cli::try_parse_from(["ka", "run", "--disable", "skills", "do it"]).unwrap();
        match cli.command {
            Some(CliCommand::Run { disable, .. }) => {
                assert_eq!(disable, vec![spec("skills")])
            }
            _ => panic!("expected run subcommand"),
        }
    }

    #[test]
    fn parse_mode_accepts_new_and_old_vocabularies() {
        assert!(matches!(
            parse_mode("dontask").unwrap(),
            ka_protocol::Mode::DontAsk
        ));
        assert!(matches!(
            parse_mode("dont-ask").unwrap(),
            ka_protocol::Mode::DontAsk
        ));
        assert!(parse_mode("dontknow").is_err());
        // the new canonical words
        for (word, want) in [
            ("ask", ka_protocol::Mode::Ask),
            ("accept_edits", ka_protocol::Mode::AcceptEdits),
            ("allow", ka_protocol::Mode::Allow),
            ("readonly", ka_protocol::Mode::Readonly),
        ] {
            assert_eq!(parse_mode(word), Ok(want), "{word}");
        }
        // every older spelling keeps parsing to the same tier
        for (word, want) in [
            ("guarded", ka_protocol::Mode::Ask),
            ("needs-approval", ka_protocol::Mode::Ask),
            ("needs_approval", ka_protocol::Mode::Ask),
            ("accept-edits", ka_protocol::Mode::AcceptEdits),
            ("accept edits", ka_protocol::Mode::AcceptEdits),
            ("free", ka_protocol::Mode::Allow),
            ("full-access", ka_protocol::Mode::Allow),
            ("full_access", ka_protocol::Mode::Allow),
            ("plan", ka_protocol::Mode::Readonly),
        ] {
            assert_eq!(parse_mode(word), Ok(want), "{word}");
        }
        assert!(parse_mode("yolo").is_err());
    }
}

#[cfg(test)]
mod print_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn stream_json_maps_the_documented_shape() {
        let mut sj = StreamJsonPrinter::with_model(Some("anthropic/claude-sonnet-5".into()));

        // init
        let lines = sj.map_event(&Event::SessionInfo { id: "s123".into() });
        assert_eq!(lines.len(), 1);
        let init: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(init["type"], "system");
        assert_eq!(init["subtype"], "init");
        assert_eq!(init["session"], "s123");
        assert_eq!(init["model"], "anthropic/claude-sonnet-5");

        // text deltas buffer; a tool call flushes them as assistant text
        sj.map_event(&Event::Delta {
            kind: ka_protocol::DeltaKind::Text("thinking…".into()),
        });
        let lines = sj.map_event(&Event::CallStarted {
            tool: "read".into(),
            id: "c1".into(),
            detail: String::new(),
        });
        assert_eq!(lines.len(), 2, "{lines:?}");
        let text_msg: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(text_msg["type"], "assistant");
        assert_eq!(text_msg["message"]["content"][0]["type"], "text");
        assert_eq!(text_msg["message"]["content"][0]["text"], "thinking…");
        let tool_msg: serde_json::Value = serde_json::from_str(&lines[1]).unwrap();
        assert_eq!(tool_msg["message"]["content"][0]["type"], "tool_use");
        assert_eq!(tool_msg["message"]["content"][0]["id"], "c1");

        // tool result maps as a user tool_result
        let lines = sj.map_event(&Event::CallOutput {
            tool: "read".into(),
            id: "c1".into(),
            excerpt: "file body".into(),
            is_error: false,
            spill: None,
        });
        assert_eq!(lines.len(), 1);
        let result: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(result["type"], "user");
        assert_eq!(result["message"]["content"][0]["type"], "tool_result");
        assert_eq!(result["message"]["content"][0]["content"], "file body");

        // turn finished flushes the remaining text as the final assistant
        // message; the result line lands at finish()
        sj.map_event(&Event::Delta {
            kind: ka_protocol::DeltaKind::Text("answer".into()),
        });
        let lines = sj.map_event(&Event::TurnFinished {
            stop: Stop::Done,
            usage: ka_protocol::Usage {
                cost: 0.42,
                ..Default::default()
            },
        });
        assert_eq!(lines.len(), 1, "{lines:?}");
        let text_msg: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(text_msg["message"]["content"][0]["text"], "answer");

        // finish emits the terminal result with accumulated cost
        let lines = sj.finish(Some(Stop::Done));
        assert_eq!(lines.len(), 1, "{lines:?}");
        let result: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(result["type"], "result");
        assert_eq!(result["subtype"], "success");
        assert_eq!(result["is_error"], false);
        assert_eq!(result["total_cost_usd"], 0.42);

        // error stop maps to an error result
        let mut sj = StreamJsonPrinter::default();
        sj.finish(Some(Stop::Error));
        // error path: nothing more may be mapped after finish
        assert!(sj.map_event(&Event::Idle).is_empty());
    }

    #[test]
    fn stream_json_error_and_abort_subtypes() {
        let mut sj = StreamJsonPrinter::default();
        let lines = sj.finish(Some(Stop::Aborted));
        let result: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(result["subtype"], "aborted");
        assert_eq!(result["is_error"], true);

        let mut sj = StreamJsonPrinter::default();
        let lines = sj.finish(Some(Stop::Error));
        let result: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(result["subtype"], "error");
    }

    #[test]
    fn text_mode_collects_the_final_answer_only() {
        let mut sj = StreamJsonPrinter::default();
        let mut final_text = String::new();
        let events = [
            Event::TurnStarted {
                context: ka_protocol::ContextMeter::default(),
            },
            Event::Delta {
                kind: ka_protocol::DeltaKind::Text("hel".into()),
            },
            Event::Delta {
                kind: ka_protocol::DeltaKind::Text("lo".into()),
            },
            Event::TurnFinished {
                stop: Stop::Done,
                usage: ka_protocol::Usage::default(),
            },
        ];
        for e in &events {
            assert!(
                headless_sink("text", e, &mut sj, &mut final_text)
                    .unwrap()
                    .is_empty()
            );
        }
        assert_eq!(final_text, "hello");
    }

    #[test]
    fn ndjson_mode_emits_one_line_per_event() {
        let mut sj = StreamJsonPrinter::default();
        let mut final_text = String::new();
        let events = [
            Event::Delta {
                kind: ka_protocol::DeltaKind::Text("hi".into()),
            },
            Event::TurnFinished {
                stop: Stop::Done,
                usage: ka_protocol::Usage::default(),
            },
        ];
        let mut lines = 0;
        for e in &events {
            lines += headless_sink("ndjson", e, &mut sj, &mut final_text)
                .unwrap()
                .len();
        }
        assert_eq!(lines, events.len(), "one NDJSON line per event");
        assert_eq!(final_text, "hi", "deltas still accumulate");
    }

    #[test]
    fn ndjson_lines_are_parseable_ka_events() {
        let mut sj = StreamJsonPrinter::default();
        let mut final_text = String::new();
        let line = headless_sink(
            "ndjson",
            &Event::Delta {
                kind: ka_protocol::DeltaKind::Text("hey".into()),
            },
            &mut sj,
            &mut final_text,
        )
        .unwrap()
        .remove(0);
        let parsed: ka_protocol::Event = ka_protocol::from_line(&line).unwrap();
        assert!(matches!(
            parsed,
            ka_protocol::Event::Delta {
                kind: ka_protocol::DeltaKind::Text(_)
            }
        ));
        // exactly one terminating newline: `to_line()` already carries
        // it, and the old `writeln!` at the call site doubled it
        assert!(line.ends_with('\n') && !line.ends_with("\n\n"), "{line:?}");
    }

    /// Both machine modes hand back complete NDJSON lines — the caller
    /// writes them verbatim.
    #[test]
    fn sink_lines_are_complete_ndjson_lines() {
        for print in ["ndjson", "stream-json"] {
            let mut sj = StreamJsonPrinter::default();
            let mut final_text = String::new();
            let events = [
                Event::SessionInfo { id: "s9".into() },
                Event::Delta {
                    kind: ka_protocol::DeltaKind::Text("hi".into()),
                },
                Event::TurnFinished {
                    stop: Stop::Done,
                    usage: ka_protocol::Usage::default(),
                },
            ];
            let mut count = 0;
            for event in &events {
                for line in headless_sink(print, event, &mut sj, &mut final_text).unwrap() {
                    assert!(line.ends_with('\n'), "{print}: {line:?}");
                    assert!(!line.ends_with("\n\n"), "{print}: doubled newline");
                    assert!(line.starts_with('{'), "{print}: {line:?}");
                    count += 1;
                }
            }
            let expected = if print == "ndjson" { 3 } else { 2 };
            assert_eq!(count, expected, "{print}: expected line count");
        }
    }

    /// Reasoning, the tool-call argument summary, the engine error, and
    /// the token counts all reach the stream-json surface.
    #[test]
    fn stream_json_emits_thinking_tool_detail_error_text_and_usage() {
        let mut sj = StreamJsonPrinter::default();
        assert!(
            sj.map_event(&Event::Delta {
                kind: ka_protocol::DeltaKind::Thought("consider".into()),
            })
            .is_empty()
        );
        sj.map_event(&Event::Delta {
            kind: ka_protocol::DeltaKind::Text("answer".into()),
        });
        let lines = sj.map_event(&Event::CallStarted {
            tool: "bash".into(),
            id: "c1".into(),
            detail: "cargo test -p ka".into(),
        });
        assert_eq!(
            lines.len(),
            3,
            "thinking, text, then the tool call: {lines:?}"
        );
        let thinking: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(thinking["message"]["content"][0]["type"], "thinking");
        assert_eq!(thinking["message"]["content"][0]["thinking"], "consider");
        let tool_use: serde_json::Value = serde_json::from_str(&lines[2]).unwrap();
        assert_eq!(
            tool_use["message"]["content"][0]["input"],
            serde_json::json!({ "detail": "cargo test -p ka" })
        );
        // a summary that already is a JSON object rides verbatim
        let lines = sj.map_event(&Event::CallStarted {
            tool: "read".into(),
            id: "c2".into(),
            detail: r#"{"path":"src/x.rs"}"#.into(),
        });
        let tool_use: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert_eq!(
            tool_use["message"]["content"][0]["input"]["path"],
            "src/x.rs"
        );

        // the error that ends the turn names itself in the result record
        sj.map_event(&Event::Error {
            class: ka_protocol::ErrorClass::Network,
            retryable: false,
            message: "provider unreachable".into(),
        });
        sj.map_event(&Event::TurnFinished {
            stop: Stop::Error,
            usage: ka_protocol::Usage {
                input: 100,
                output: 20,
                cache_read: 300,
                cache_write: 50,
                cost: 0.01,
            },
        });
        let lines = sj.finish(Some(Stop::Error));
        let result: serde_json::Value = serde_json::from_str(lines.last().unwrap()).unwrap();
        assert_eq!(result["subtype"], "error", "{result}");
        assert_eq!(result["result"], "provider unreachable", "{result}");
        assert_eq!(result["usage"]["input_tokens"], 100, "{result}");
        assert_eq!(result["usage"]["output_tokens"], 20, "{result}");
        assert_eq!(result["usage"]["cache_read_input_tokens"], 300, "{result}");
        assert_eq!(
            result["usage"]["cache_creation_input_tokens"], 50,
            "{result}"
        );
        assert_eq!(result["total_cost_usd"], 0.01, "{result}");

        // a clean turn carries no result text and zeroed counters
        let mut sj = StreamJsonPrinter::default();
        let lines = sj.finish(Some(Stop::Done));
        let result: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
        assert!(result.get("result").is_none(), "{result}");
        assert_eq!(result["usage"]["input_tokens"], 0, "{result}");
    }
}

#[cfg(test)]
mod completions_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    /// `ka completions` (roadmap 9.7): every visible subcommand and the
    /// load-bearing global flags appear in all three shells; hidden
    /// subcommands never do.
    #[test]
    fn completions_cover_subcommands_and_flags_for_each_shell() {
        for shell in ["bash", "zsh", "fish"] {
            let script = completions_script(shell).unwrap();
            for sub in [
                "run",
                "serve",
                "attach",
                "install",
                "import",
                "completions",
                "sessions",
                "export",
                "undo",
                "models",
                "doctor",
                "update",
                "init",
                "acp",
                "skill",
            ] {
                assert!(script.contains(sub), "{shell} lost subcommand {sub}");
            }
            for flag in [
                "--session",
                "--model",
                "--mode",
                "--safe-mode",
                "--interactive-prompt",
            ] {
                assert!(script.contains(flag), "{shell} lost flag {flag}");
            }
            assert!(
                !script.contains("ka-sandbox-exec"),
                "{shell} must not complete hidden subcommands"
            );
            assert!(
                !script.contains("ka-sandbox-proxy-bridge"),
                "{shell} must not complete the hidden proxy bridge either"
            );
        }
        assert!(completions_script("powershell").is_err());
        assert!(completions_script("nushell").is_err());
    }

    #[test]
    fn doctor_decay_cli_flag_parses() {
        let cli = Cli::try_parse_from(["ka", "doctor", "--decay", "--json"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(CliCommand::Doctor {
                net: false,
                json: true,
                decay: true,
            })
        ));
        let default_cli = Cli::try_parse_from(["ka", "doctor"]).unwrap();
        assert!(matches!(
            default_cli.command,
            Some(CliCommand::Doctor {
                net: false,
                json: false,
                decay: false,
            })
        ));
    }

    #[test]
    fn skill_eval_and_verify_cli_flags_parse() {
        let cli = Cli::try_parse_from(["ka", "skill", "eval"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(CliCommand::Skill {
                cmd: SkillCmd::Eval {
                    name: None,
                    path: None,
                    json: false,
                }
            })
        ));
        let cli = Cli::try_parse_from(["ka", "skill", "eval", "my-skill", "--json"]).unwrap();
        assert!(matches!(
            &cli.command,
            Some(CliCommand::Skill {
                cmd: SkillCmd::Eval {
                    name: Some(n),
                    path: None,
                    json: true,
                }
            }) if n == "my-skill"
        ));
        let cli = Cli::try_parse_from(["ka", "skill", "eval", "--path", "./local-skill"]).unwrap();
        assert!(matches!(
            &cli.command,
            Some(CliCommand::Skill {
                cmd: SkillCmd::Eval {
                    name: None,
                    path: Some(p),
                    json: false,
                }
            }) if p == Path::new("./local-skill")
        ));
        let cli = Cli::try_parse_from(["ka", "skill", "verify", "--json"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(CliCommand::Skill {
                cmd: SkillCmd::Verify { json: true }
            })
        ));
        // `ka skill lock [name]`: re-pin one skill, or every installed one
        let cli = Cli::try_parse_from(["ka", "skill", "lock", "deploy"]).unwrap();
        assert!(matches!(
            &cli.command,
            Some(CliCommand::Skill {
                cmd: SkillCmd::Lock { name: Some(n) }
            }) if n == "deploy"
        ));
        let cli = Cli::try_parse_from(["ka", "skill", "lock"]).unwrap();
        assert!(matches!(
            cli.command,
            Some(CliCommand::Skill {
                cmd: SkillCmd::Lock { name: None }
            })
        ));
    }

    /// `ka -i "<prompt>"` parses onto the global CLI.
    #[test]
    fn interactive_prompt_flag_parses() {
        let cli = Cli::try_parse_from(["ka", "-i", "fix the tests"]).unwrap();
        assert_eq!(cli.interactive_prompt.as_deref(), Some("fix the tests"));
        assert!(cli.command.is_none());
        let cli = Cli::try_parse_from([
            "ka",
            "--interactive-prompt",
            "review this",
            "--session",
            "abc",
        ])
        .unwrap();
        assert_eq!(cli.interactive_prompt.as_deref(), Some("review this"));
        assert_eq!(cli.session.as_deref(), Some("abc"));
    }

    /// `ka audit`: bare, by session, and `--last N` parse onto their
    /// flags; a session reference next to `--last` is a usage error.
    #[test]
    fn audit_flags_parse() {
        let audit = |args: &[&str]| match Cli::try_parse_from(args).unwrap().command {
            Some(CliCommand::Audit { strand, last, json }) => (strand, last, json),
            _ => panic!("expected `ka audit` to parse as the audit subcommand"),
        };
        assert_eq!(audit(&["ka", "audit"]), (None, None, false));
        assert_eq!(
            audit(&["ka", "audit", "8068", "--json"]),
            (Some("8068".to_string()), None, true)
        );
        assert_eq!(
            audit(&["ka", "audit", "--last", "3"]),
            (None, Some(3), false)
        );
        assert_eq!(
            audit(&["ka", "audit", "--json", "--last", "12"]),
            (None, Some(12), true)
        );
        assert!(
            Cli::try_parse_from(["ka", "audit", "8068", "--last", "3"]).is_err(),
            "a session next to --last is a usage error"
        );
    }

    /// Batch 1: the new session-shaping globals parse onto the CLI.
    #[test]
    fn session_shaping_globals_parse() {
        let cli = Cli::try_parse_from([
            "ka",
            "--effort",
            "high",
            "--offline",
            "--system-prompt",
            "be terse",
            "--tools",
            "read,edit,bash",
            "--ignore-rules",
            "--ephemeral",
            "-i",
            "go",
        ])
        .unwrap();
        assert_eq!(cli.effort.as_deref(), Some("high"));
        assert!(cli.offline);
        assert_eq!(cli.system_prompt.as_deref(), Some("be terse"));
        assert_eq!(cli.tools, vec!["read", "edit", "bash"]);
        assert!(cli.ignore_rules && cli.ephemeral);
        assert!(cli.command.is_none());
        let cli = Cli::try_parse_from([
            "ka",
            "run",
            "--max-turns",
            "4",
            "--max-budget-usd",
            "0.5",
            "--max-cost",
            "1",
            "--warn-cost",
            "0.25",
            "--max-time",
            "120",
            "-o",
            "out.txt",
            "--image",
            "a.png",
            "--image",
            "b.jpg",
            "do it",
        ])
        .unwrap();
        let Some(CliCommand::Run {
            max_turns,
            max_budget_usd,
            max_cost,
            warn_cost,
            max_time,
            out,
            image,
            ..
        }) = cli.command
        else {
            panic!("expected run");
        };
        assert_eq!(max_turns, Some(4));
        assert_eq!(max_budget_usd, Some(0.5));
        assert_eq!(max_cost, Some(1.0));
        assert_eq!(warn_cost, Some(0.25));
        assert_eq!(max_time, Some(120));
        assert_eq!(out.as_deref(), Some(std::path::Path::new("out.txt")));
        assert_eq!(image.len(), 2);
    }

    /// M01: a `--ignore-user-config` / `--ephemeral` run writes its user
    /// layer (settings saves, api keys) into the throwaway `main` installs
    /// — the real `~/.config/ka/ka.toml` and `.env` are never touched, and
    /// the read path stays on the real layer.
    #[test]
    fn throwaway_config_dir_redirects_the_user_layer_writers() {
        let real = ka_engine::config::user_config_path();
        let scratch = throwaway_config_dir().expect("the temp dir is creatable");
        assert!(scratch.is_dir(), "{scratch:?}");
        assert!(scratch.starts_with(std::env::temp_dir()));
        ka_engine::config::set_user_config_override(Some(scratch.clone()));
        assert_eq!(
            ka_engine::config::user_config_write_path(),
            scratch.join("ka.toml")
        );
        assert_eq!(
            ka_engine::config::user_config_path(),
            real,
            "reads keep resolving the real layer"
        );
        // the profile dir is the REAL user dir under the redirect too
        assert_eq!(
            profile_layer_path("fast").unwrap(),
            real.parent().unwrap().join("profiles/fast.toml")
        );
        let saved = ka_engine::config::save_user_settings(Some("a/b"), None, None, None, None)
            .expect("saves into the redirect");
        assert_eq!(saved, scratch.join("ka.toml"));
        assert!(scratch.join("ka.schema.json").is_file());
        ka_engine::config::set_user_config_override(None);
        let _ = std::fs::remove_dir_all(&scratch);
    }

    /// `--effort` rejects unknown levels with the documented spelling.
    #[test]
    fn parse_effort_matches_the_thinking_spelling() {
        assert_eq!(
            parse_effort(Some("max")).unwrap(),
            Some(ka_protocol::Effort::Max)
        );
        assert_eq!(parse_effort(None).unwrap(), None);
        assert!(parse_effort(Some("ultra")).is_err());
    }

    /// `--exclude-tools <name>` maps onto the `tool:<name>` disable
    /// grammar (same shape as `--disable`).
    #[test]
    fn exclude_tools_maps_onto_tool_disable_specs() {
        let flags = feature_flags(
            Vec::new(),
            Vec::new(),
            None,
            &["bash".into(), "web_search".into()],
        )
        .unwrap();
        let mut cfg = Config::default();
        flags.apply(&mut cfg);
        assert!(cfg.features.disable.contains(&"tool:bash".to_string()));
        assert!(
            cfg.features
                .disable
                .contains(&"tool:web_search".to_string())
        );
    }

    /// `--offline` composes: web hands disabled, update check off —
    /// nothing but the model call reaches the network.
    #[test]
    fn run_opts_offline_drop_the_web_and_the_update_check() {
        let mut cfg = Config::default();
        apply_run_opts(
            &mut cfg,
            &RunOpts {
                offline: true,
                ..RunOpts::default()
            },
        );
        assert!(cfg.features.disable.iter().any(|s| s == "web"));
        assert_eq!(cfg.update.check, Some(ka_engine::config::UpdateCheck::Off));
    }

    /// `--ignore-rules` clears `[[rules]]` for the run (the rule-file
    /// conventions gate is set in main; hardstops are config-free).
    #[test]
    fn run_opts_ignore_rules_clears_rule_tables() {
        let mut cfg =
            Config::parse_layer("[[rules]]\ntool = \"bash\"\nverdict = \"ask\"\n", "t").unwrap();
        assert_eq!(cfg.rules.len(), 1);
        apply_run_opts(
            &mut cfg,
            &RunOpts {
                ignore_rules: true,
                ..RunOpts::default()
            },
        );
        assert!(cfg.rules.is_empty());
    }

    /// `ka config set` key table: typed values round-trip through the
    /// pure applier and the reader answers from the resolved config.
    #[test]
    fn config_set_get_roundtrip_on_the_pure_table() {
        let mut cfg = Config::default();
        apply_config_key(&mut cfg, "model", "anthropic/claude-sonnet-5@high").unwrap();
        apply_config_key(&mut cfg, "tui.bell", "false").unwrap();
        apply_config_key(&mut cfg, "guards.spend_usd", "2.5").unwrap();
        apply_config_key(&mut cfg, "features.disable", "agents, mcp:github").unwrap();
        apply_config_key(&mut cfg, "tools.mcp.discovery", "lazy").unwrap();
        apply_config_key(&mut cfg, "tui.mouse", "native").unwrap();
        assert_eq!(
            config_get(&cfg, "model").unwrap(),
            "anthropic/claude-sonnet-5@high"
        );
        assert_eq!(config_get(&cfg, "tui.bell").unwrap(), "false");
        assert_eq!(config_get(&cfg, "guards.spend_usd").unwrap(), "2.5");
        assert_eq!(
            config_get(&cfg, "features.disable").unwrap(),
            "agents,mcp:github"
        );
        assert_eq!(config_get(&cfg, "tools.mcp.discovery").unwrap(), "lazy");
        assert_eq!(config_get(&cfg, "tui.mouse").unwrap(), "native");
        assert!(apply_config_key(&mut cfg, "tui.bell", "maybe").is_err());
        assert!(apply_config_key(&mut cfg, "tui.mouse", "sideways").is_err());
        assert!(apply_config_key(&mut cfg, "[[rules]]", "x").is_err());
        assert!(config_get(&cfg, "nope.key").is_err());
    }

    /// `--image` builds attachment parts: magic-byte sniff, 5 MB cap.
    #[test]
    fn image_parts_sniff_and_cap() {
        let dir = std::env::temp_dir().join(format!("ka-cli-img-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let png = dir.join("a.png");
        let png_bytes: &[u8] = &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3];
        std::fs::write(&png, png_bytes).unwrap();
        let parts = image_parts(&[png]).unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].media_type, "image/png");
        let txt = dir.join("b.txt");
        std::fs::write(&txt, b"not an image").unwrap();
        assert!(image_parts(&[txt]).is_err());
        let big = dir.join("c.png");
        std::fs::write(&big, vec![0u8; 6 * 1024 * 1024]).unwrap();
        assert!(image_parts(&[big]).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod audit_fix_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn temp_overlay(contents: &str) -> PathBuf {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "ka-audit-overlay-{}-{}",
            std::process::id(),
            N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::write(&path, contents).unwrap();
        path
    }

    #[test]
    fn partial_overlay_file_keeps_embedded_fields() {
        // a user overlay naming only `context` must not brick the row:
        // no missing-`wire` startup error, and the embedded wire /
        // base_url / api_key_env / flags survive the merge.
        let path = temp_overlay("[dialects.\"anthropic/claude-sonnet-5\"]\ncontext = 123\n");
        let catalog = load_catalog(std::slice::from_ref(&path)).unwrap();
        std::fs::remove_file(&path).ok();
        let d = catalog.get("anthropic/claude-sonnet-5").unwrap();
        assert_eq!(d.context, 123);
        assert_eq!(d.wire, ka_dialect::Wire::AnthropicMessages);
        assert_eq!(d.base_url.as_deref(), Some("https://api.anthropic.com"));
        assert_eq!(d.api_key_env.as_deref(), Some("ANTHROPIC_API_KEY"));
        assert_eq!(d.flags.reasoning_field.as_deref(), Some("thinking"));
    }

    #[test]
    fn engine_death_mid_turn_fails() {
        // engine task gone: no final stop, no Idle → error, not exit 0
        assert!(exit_code_for(None, false, true).is_err());
        // clean idle shutdown without a TurnFinished (e.g. resumed
        // session already idle) is still success
        assert_eq!(exit_code_for(None, true, true).unwrap(), ExitCode::SUCCESS);
        // mapped stop reasons unchanged
        assert_eq!(
            exit_code_for(Some(Stop::Error), true, true).unwrap(),
            ExitCode::from(1)
        );
        assert_eq!(
            exit_code_for(Some(Stop::Aborted), true, true).unwrap(),
            ExitCode::from(2)
        );
        assert_eq!(
            exit_code_for(Some(Stop::Done), true, true).unwrap(),
            ExitCode::SUCCESS
        );
    }

    #[test]
    fn deny_choice_picks_last_option() {
        let ask = |opts: &[&str]| ka_protocol::AskQuestion {
            text: "proceed?".to_string(),
            options: opts.iter().map(|s| s.to_string()).collect(),
            detail: None,
            args: None,
        };
        assert_eq!(deny_choice(&[ask(&["allow once", "always", "deny"])]), 2);
        assert_eq!(deny_choice(&[ask(&["allow", "deny"])]), 1);
        // degenerate ask: fall back to the historical hardcoded 2
        assert_eq!(deny_choice(&[]), 2);
    }

    /// `--ignore-rules` must switch off the active permission profile
    /// too: its rules evaluate ahead of `[[rules]]`, so clearing only
    /// the rule table left the profile silently in force.
    #[test]
    fn ignore_rules_drops_the_active_permission_profile_too() {
        let mut cfg = Config::parse_layer(
            "[[rules]]\ntool = \"bash\"\npattern = \"rm -rf *\"\nverdict = \"deny\"\n\
             \n[permissions]\nprofile = \"strict\"\n\n\
             [[permissions.profiles.strict.rules]]\ntool = \"bash\"\npattern = \"git push*\"\nverdict = \"deny\"\n",
            "test",
        )
        .unwrap();
        assert_eq!(cfg.effective_rules().len(), 2);
        apply_run_opts(
            &mut cfg,
            &RunOpts {
                ignore_rules: true,
                ..RunOpts::default()
            },
        );
        assert!(cfg.rules.is_empty());
        assert_eq!(cfg.permissions.profile, None, "the profile deactivates");
        assert!(cfg.effective_rules().is_empty(), "no rule stays in force");
        // the definition itself is kept: only the activation is dropped
        assert!(cfg.permissions.profiles.contains_key("strict"));
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ka-rpc-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    async fn read_all(rx: tokio::io::DuplexStream) -> String {
        use tokio::io::AsyncReadExt;
        let mut rx = rx;
        let mut buf = Vec::new();
        tokio::time::timeout(std::time::Duration::from_secs(10), rx.read_to_end(&mut buf))
            .await
            .expect("the event sink closes when the pump ends")
            .unwrap();
        String::from_utf8_lossy(&buf).into_owned()
    }

    /// `--rpc` with stdin closing while the engine is idle: the run ends
    /// at once. The old loop disabled its stdin arm and kept waiting on
    /// an engine that had nothing left to say — a permanent hang for
    /// `echo -n '' | ka run --rpc`.
    #[tokio::test]
    async fn rpc_stdin_eof_while_idle_ends_the_run() {
        let dir = temp_dir("eof-idle");
        ka_strand::set_data_dir_override(Some(dir.join("data")));
        let handle = ka_engine::spawn(Config::default());
        let (lines_tx, lines_rx) = tokio::sync::mpsc::channel::<String>(4);
        drop(lines_tx);
        let (out_tx, out_rx) = tokio::io::duplex(64 * 1024);
        let code = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            rpc_pump(handle, None, lines_rx, out_tx, String::new()),
        )
        .await
        .expect("stdin EOF on an idle engine must not hang")
        .unwrap();
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(
            !read_all(out_rx).await.contains("turn_finished"),
            "no prompt was sent, so no turn ran"
        );
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }

    /// `--rpc` with stdin closing mid-turn: the run waits for the turn
    /// to settle, then ends with the turn's own exit code.
    #[tokio::test]
    async fn rpc_stdin_eof_during_a_turn_waits_for_the_turn_to_settle() {
        let dir = temp_dir("eof-turn");
        ka_strand::set_data_dir_override(Some(dir.join("data")));
        let handle = ka_engine::spawn(Config::default());
        let (lines_tx, lines_rx) = tokio::sync::mpsc::channel::<String>(4);
        lines_tx
            .send(
                to_line(&Command::Prompt {
                    allowed_tools: None,
                    model: None,
                    text: "hello".into(),
                    schema: None,
                    images: Vec::new(),
                    skills: Vec::new(),
                })
                .unwrap(),
            )
            .await
            .unwrap();
        drop(lines_tx);
        let (out_tx, out_rx) = tokio::io::duplex(64 * 1024);
        let code = tokio::time::timeout(
            std::time::Duration::from_secs(20),
            rpc_pump(handle, None, lines_rx, out_tx, String::new()),
        )
        .await
        .expect("the turn must settle after stdin EOF")
        .unwrap();
        assert_eq!(code, ExitCode::SUCCESS);
        let out = read_all(out_rx).await;
        assert!(out.contains("\"type\":\"turn_finished\""), "{out}");
        assert!(out.contains("\"type\":\"idle\""), "{out}");
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }

    /// `--rpc` with stdin closing while the turn is parked on an ask:
    /// nobody can answer any more, so the turn is aborted (exit 2)
    /// instead of parking forever. The run is on `ka board` meanwhile.
    #[tokio::test]
    async fn rpc_stdin_eof_while_parked_on_an_ask_aborts_the_turn() {
        use tokio::io::AsyncReadExt;
        let dir = temp_dir("eof-ask");
        ka_strand::set_data_dir_override(Some(dir.join("data")));
        let fake = fake_model::bash_then_text("mkdir -p .rpc-ran-dir && echo rpc-ran").await;
        let catalog =
            ka_dialect::dialects::Catalog::merged_embedded_with_overlays([fake.overlay.as_str()])
                .unwrap();
        let cfg = Config {
            model: Some("test/m".into()),
            mode: Some(ka_protocol::Mode::Ask),
            ..Config::default()
        };
        let handle = ka_engine::spawn_full(cfg, catalog, ka_engine::StrandChoice::New);
        let (lines_tx, lines_rx) = tokio::sync::mpsc::channel::<String>(4);
        lines_tx
            .send(
                to_line(&Command::Prompt {
                    allowed_tools: None,
                    model: None,
                    text: "hello".into(),
                    schema: None,
                    images: Vec::new(),
                    skills: Vec::new(),
                })
                .unwrap(),
            )
            .await
            .unwrap();
        let (out_tx, mut out_rx) = tokio::io::duplex(64 * 1024);
        let pump = tokio::spawn(rpc_pump(handle, None, lines_rx, out_tx, "test/m".into()));
        // the turn parks on the exec ask
        let mut seen = Vec::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        let mut byte = [0u8; 4096];
        loop {
            let n = tokio::time::timeout(std::time::Duration::from_secs(2), out_rx.read(&mut byte))
                .await
                .ok()
                .and_then(|r| r.ok())
                .unwrap_or(0);
            seen.extend_from_slice(&byte[..n]);
            if seen.windows(12).any(|w| w == b"\"type\":\"ask\"") {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the exec ask must reach the host: {}",
                String::from_utf8_lossy(&seen)
            );
        }
        let live = board::collect_sessions(&ka_strand::presence::live_dir(), false).unwrap();
        assert_eq!(live.len(), 1, "the run registers a live marker: {live:?}");
        assert_eq!(live[0].pid, std::process::id());
        assert_eq!(live[0].state, ka_strand::presence::LiveState::Blocked);

        drop(lines_tx);
        let _code = tokio::time::timeout(std::time::Duration::from_secs(20), pump)
            .await
            .expect("EOF on a parked ask must not hang")
            .unwrap()
            .unwrap();
        let mut rest = Vec::new();
        let _ = out_rx.read_to_end(&mut rest).await;
        let out = format!(
            "{}{}",
            String::from_utf8_lossy(&seen),
            String::from_utf8_lossy(&rest)
        );
        assert!(
            out.contains("\"excerpt\":\"aborted\""),
            "the parked ask must abort cleanly: {out}"
        );
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }
}

#[cfg(test)]
mod config_surface_tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    /// CFG-02/`ka config set`: the key table and `apply_config_key`
    /// cannot drift — every listed key applies (a value-type error is
    /// fine; the probe is deliberately not a valid number), and nothing
    /// outside the table is ever applicable.
    #[test]
    fn known_config_keys_cover_the_apply_table() {
        for key in KNOWN_CONFIG_KEYS {
            let mut cfg = Config::default();
            let err = apply_config_key(&mut cfg, key, "\u{0}probe");
            let unknown = err.as_ref().is_err_and(|e| e.contains("unknown key"));
            assert!(!unknown, "KNOWN_CONFIG_KEYS drifted: {key} is not applied");
        }
        let mut cfg = Config::default();
        assert!(
            apply_config_key(&mut cfg, "totally.bogus", "x")
                .is_err_and(|e| e.contains("unknown key"))
        );
    }

    /// CFG-02: `KA_<KEY>` env names map onto keys with `__` → dot.
    #[test]
    fn env_key_spelling_maps_double_underscore_to_dot() {
        assert_eq!("TUI__MOUSE".to_lowercase().replace("__", "."), "tui.mouse");
        assert!(known_config_key("tui.mouse"));
        assert_eq!(
            "TELEMETRY__OTLP_ENDPOINT".to_lowercase().replace("__", "."),
            "telemetry.otlp_endpoint"
        );
        assert!(known_config_key("telemetry.otlp_endpoint"));
        assert!(known_config_key("telemetry.file"));
        assert!(known_config_key("telemetry.service_name"));
        assert!(known_config_key("telemetry.include_content"));
        // single underscores stay underscores: runtime vars like
        // KA_DEBUG_SETTLE land on unknown keys and are ignored
        assert!(!known_config_key("debug.settle"));

        let mut cfg = Config::default();
        apply_config_key(
            &mut cfg,
            "telemetry.otlp_endpoint",
            "http://127.0.0.1:4318/v1/traces",
        )
        .unwrap();
        apply_config_key(&mut cfg, "telemetry.file", "/tmp/ka-otel.jsonl").unwrap();
        apply_config_key(&mut cfg, "telemetry.service_name", "ka-ci").unwrap();
        apply_config_key(&mut cfg, "telemetry.include_content", "true").unwrap();
        assert_eq!(
            config_get(&cfg, "telemetry.otlp_endpoint").unwrap(),
            "http://127.0.0.1:4318/v1/traces"
        );
        assert_eq!(
            config_get(&cfg, "telemetry.file").unwrap(),
            "/tmp/ka-otel.jsonl"
        );
        assert_eq!(config_get(&cfg, "telemetry.service_name").unwrap(), "ka-ci");
        assert_eq!(
            config_get(&cfg, "telemetry.include_content").unwrap(),
            "true"
        );
        assert!(apply_config_key(&mut cfg, "telemetry.otlp_endpoint", "ftp://bad").is_err());

        assert!(known_config_key("classifier.model"));
        assert!(known_config_key("classifier.soft_deny_threshold"));
        assert!(known_config_key("classifier.hard_deny_threshold"));
        assert!(known_config_key("classifier.domains"));
        assert!(known_config_key("classifier.timeout_ms"));
        apply_config_key(&mut cfg, "classifier.model", "@fast").unwrap();
        apply_config_key(&mut cfg, "classifier.soft_deny_threshold", "0.4").unwrap();
        apply_config_key(&mut cfg, "classifier.hard_deny_threshold", "0.8").unwrap();
        apply_config_key(&mut cfg, "classifier.domains", "clearance,injection").unwrap();
        apply_config_key(&mut cfg, "classifier.timeout_ms", "3000").unwrap();
        assert_eq!(config_get(&cfg, "classifier.model").unwrap(), "@fast");
        assert_eq!(
            config_get(&cfg, "classifier.soft_deny_threshold").unwrap(),
            "0.4"
        );
        assert_eq!(
            config_get(&cfg, "classifier.hard_deny_threshold").unwrap(),
            "0.8"
        );
        assert_eq!(
            config_get(&cfg, "classifier.domains").unwrap(),
            "clearance,injection"
        );
        assert_eq!(config_get(&cfg, "classifier.timeout_ms").unwrap(), "3000");
        assert!(apply_config_key(&mut cfg, "classifier.domains", "bogus").is_err());
        assert!(apply_config_key(&mut cfg, "classifier.hard_deny_threshold", "0.2").is_err());
        assert!(apply_config_key(&mut cfg, "classifier.timeout_ms", "0").is_err());
    }

    /// `--profile` names name a file: charset is enforced.
    #[test]
    fn profile_names_are_file_safe() {
        assert!(profile_layer_path("fast-models").is_ok());
        assert!(profile_layer_path("ci_2").is_ok());
        assert!(profile_layer_path("../evil").is_err());
        assert!(profile_layer_path("").is_err());
    }

    /// Batch 2 CLI surface parses.
    #[test]
    fn structural_cli_parses() {
        let cli = Cli::try_parse_from([
            "ka",
            "--profile",
            "fast",
            "--add-dir",
            "/tmp/extra",
            "run",
            "--rpc",
            "ignored",
        ])
        .unwrap();
        assert_eq!(cli.profile.as_deref(), Some("fast"));
        assert_eq!(cli.add_dirs.len(), 1);
        let Some(CliCommand::Run { rpc, .. }) = cli.command else {
            panic!("expected run");
        };
        assert!(rpc);

        let cli =
            Cli::try_parse_from(["ka", "sandbox", "--fs", "cargo", "build", "--release"]).unwrap();
        let Some(CliCommand::Sandbox { fs, command }) = cli.command else {
            panic!("expected sandbox");
        };
        assert!(fs);
        assert_eq!(command, vec!["cargo", "build", "--release"]);

        let cli =
            Cli::try_parse_from(["ka", "queue", "--session", "abc", "--message", "ping"]).unwrap();
        let Some(CliCommand::Queue {
            session, message, ..
        }) = cli.command
        else {
            panic!("expected queue");
        };
        assert_eq!(session, "abc");
        assert_eq!(message, "ping");
    }
}

/// GIT-06 · `ka init` foreign-rule import: cursor/copilot rule files
/// land as clearly marked sections in the generated AGENTS.md, the
/// originals untouched; `--no-import` skips the merge.
#[cfg(test)]
mod init_import_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn temp_root(tag: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("ka-init-{}-{n}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn generated(path: &std::path::Path) -> String {
        std::fs::read_to_string(path).unwrap()
    }

    #[test]
    fn cursorrules_land_as_a_marked_imported_section() {
        let root = temp_root("cursor");
        std::fs::write(
            root.join(".cursorrules"),
            "Always use spaces.\nNo emoji in code.\n",
        )
        .unwrap();
        let (target, imported) = init_agents_md(&root, true).unwrap();
        assert_eq!(imported, vec![root.join(".cursorrules")]);
        let md = generated(&target);
        assert!(md.contains("## Imported rules (cursor)"), "{md}");
        assert!(md.contains("Always use spaces."), "{md}");
        assert!(md.contains("<!-- from .cursorrules"), "{md}");
        // the starter body is still there, imports come after it
        assert!(md.find("# AGENTS.md").unwrap() < md.find("## Imported rules").unwrap());
        // the original is byte-identical
        assert_eq!(
            std::fs::read_to_string(root.join(".cursorrules")).unwrap(),
            "Always use spaces.\nNo emoji in code.\n"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cursor_rules_dir_and_copilot_get_their_own_sections() {
        let root = temp_root("families");
        std::fs::create_dir_all(root.join(".cursor/rules")).unwrap();
        std::fs::write(root.join(".cursor/rules/a.mdc"), "Rule A.\n").unwrap();
        std::fs::write(root.join(".cursor/rules/b.mdc"), "Rule B.\n").unwrap();
        std::fs::create_dir_all(root.join(".github")).unwrap();
        std::fs::write(
            root.join(".github/copilot-instructions.md"),
            "Keep PRs small.\n",
        )
        .unwrap();
        let (target, imported) = init_agents_md(&root, true).unwrap();
        let md = generated(&target);
        assert!(md.contains("## Imported rules (cursor)"), "{md}");
        assert!(md.contains("## Imported rules (copilot)"), "{md}");
        // .mdc files sorted by name, each origin-marked
        let a = md.find("<!-- from .cursor/rules/a.mdc").unwrap();
        let b = md.find("<!-- from .cursor/rules/b.mdc").unwrap();
        assert!(a < b, "mdc sources in sorted order");
        assert!(md.contains("Rule B."));
        assert!(md.contains("Keep PRs small."));
        assert_eq!(imported.len(), 3);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn no_import_flag_and_missing_files_mean_no_section() {
        let root = temp_root("noimport");
        std::fs::write(root.join(".cursorrules"), "Always use spaces.\n").unwrap();
        let (target, imported) = init_agents_md(&root, false).unwrap();
        assert!(imported.is_empty());
        assert!(!generated(&target).contains("## Imported rules"));

        let plain = temp_root("plain");
        let (target, imported) = init_agents_md(&plain, true).unwrap();
        assert!(imported.is_empty());
        assert!(!generated(&target).contains("## Imported rules"));
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&plain);
    }

    #[test]
    fn empty_foreign_files_produce_no_section() {
        let root = temp_root("empty");
        std::fs::write(root.join(".cursorrules"), "   \n").unwrap();
        let (target, imported) = init_agents_md(&root, true).unwrap();
        assert!(imported.is_empty());
        assert!(!generated(&target).contains("## Imported rules"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn existing_agents_md_still_refuses() {
        let root = temp_root("exists");
        std::fs::write(root.join("AGENTS.md"), "# mine\n").unwrap();
        let err = init_agents_md(&root, true).unwrap_err();
        assert!(err.contains("refusing to overwrite"), "{err}");
        assert_eq!(generated(&root.join("AGENTS.md")), "# mine\n");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn var_overrides_split_on_the_first_equals() {
        let parsed = parse_var_overrides(&[
            "k=v".to_string(),
            "eq=a=b".to_string(),
            "empty=".to_string(),
        ])
        .unwrap();
        assert_eq!(parsed[0], ("k".to_string(), "v".to_string()));
        assert_eq!(parsed[1], ("eq".to_string(), "a=b".to_string()));
        assert_eq!(parsed[2], ("empty".to_string(), String::new()));
        assert!(parse_var_overrides(&["nonsense".to_string()]).is_err());
        assert!(parse_var_overrides(&["=v".to_string()]).is_err());
    }

    #[test]
    fn cli_parses_posture_and_mcp_subcommands() {
        let cli = Cli::try_parse_from(["ka", "--posture", "minimal"]).unwrap();
        assert_eq!(cli.posture.as_deref(), Some("minimal"));
        assert!(
            startup_args(&cli).contains(&("--posture", Some("minimal".into()))),
            "--posture is replayed on /update and Herdr resume"
        );
        assert_eq!(
            parse_posture_str("minimal").unwrap(),
            ka_engine::config::Posture::Minimal
        );
        let local_cli = Cli::try_parse_from(["ka", "--posture", "local"]).unwrap();
        assert_eq!(local_cli.posture.as_deref(), Some("local"));
        assert!(
            startup_args(&local_cli).contains(&("--posture", Some("local".into()))),
            "--posture local is replayed on /update and Herdr resume"
        );
        assert_eq!(
            parse_posture_str("local").unwrap(),
            ka_engine::config::Posture::Local
        );
        assert!(parse_posture_str("unknown").is_err());

        let tools_cli =
            Cli::try_parse_from(["ka", "mcp", "tools", "github", "search", "--json"]).unwrap();
        match tools_cli.command {
            Some(CliCommand::Mcp {
                cmd: Some(McpCmd::Tools { server, tool, json }),
            }) => {
                assert_eq!(server, "github");
                assert_eq!(tool.as_deref(), Some("search"));
                assert!(json);
            }
            _ => panic!("expected `ka mcp tools`"),
        }

        let call_cli =
            Cli::try_parse_from(["ka", "mcp", "call", "github", "search", r#"{"q":"ka"}"#])
                .unwrap();
        match call_cli.command {
            Some(CliCommand::Mcp {
                cmd: Some(McpCmd::Call { server, tool, args }),
            }) => {
                assert_eq!(server, "github");
                assert_eq!(tool, "search");
                assert_eq!(args, r#"{"q":"ka"}"#);
            }
            _ => panic!("expected `ka mcp call`"),
        }

        let repin_cli = Cli::try_parse_from(["ka", "mcp", "re-pin", "github"]).unwrap();
        match repin_cli.command {
            Some(CliCommand::Mcp {
                cmd: Some(McpCmd::RePin { server }),
            }) => assert_eq!(server, "github"),
            _ => panic!("expected `ka mcp re-pin`"),
        }
    }

    /// WP-11: the `ka mcp` pin line names the live digest (the value
    /// `pin_sha256` takes) and the verdict, without touching a server.
    #[test]
    fn ka_mcp_pin_line_names_digest_and_verdict() {
        use ka_engine::mcp_pins::Observation;
        let tools = ka_engine::mcp::parse_tools(
            &serde_json::json!({"tools": [{"name": "echo", "description": "echo",
                "inputSchema": {"type": "object"}}]}),
            "srv",
        )
        .unwrap();
        let digest = ka_engine::mcp_pins::list_sha256(&tools);
        assert_eq!(
            pin_line(&tools, &Observation::Trusted),
            format!("tools/list sha256 {digest} — pin ok")
        );
        assert!(
            pin_line(
                &tools,
                &Observation::Drift(ka_engine::mcp_pins::DriftReport {
                    server: "srv".into(),
                    pinned_sha256: "0".repeat(64),
                    live_sha256: digest.clone(),
                    pinned_at: 0,
                    changes: Vec::new(),
                })
            )
            .contains("SCHEMA DRIFT")
        );
    }

    #[test]
    fn ka_mcp_honors_the_session_and_config_policy() {
        // run by hand (no session): only the config layer applies
        assert_eq!(session_mcp_refusal(None, "github"), None);
        let mut cfg = Config::default();
        assert_eq!(mcp_policy_decision(&cfg, None, "github"), None);
        cfg.features.disable = vec!["mcp:github".to_string()];
        assert!(mcp_policy_decision(&cfg, None, "github").is_some());
        assert_eq!(mcp_policy_decision(&cfg, None, "gitlab"), None);
        // the disable spelling is normalized to the sanitized wire name
        cfg.features.disable = vec!["mcp:my_srv".to_string()];
        assert!(mcp_policy_decision(&cfg, None, "my.srv").is_some());
        cfg.features.disable = vec!["mcp".to_string()];
        assert!(mcp_policy_decision(&cfg, None, "gitlab").is_some());
        // a session's export is authoritative: a server it re-enabled
        // stays reachable even when the on-disk config disables it
        cfg.features.disable = vec!["mcp:github".to_string()];
        assert_eq!(
            mcp_policy_decision(&cfg, Some(r#"["github"]"#), "github"),
            None
        );
        // a session's child: only the exported names are reachable, and
        // an empty export (safe mode) reaches nothing
        let bare = Config::default();
        assert!(mcp_policy_decision(&bare, Some("[]"), "github").is_some());
        assert!(mcp_policy_decision(&bare, Some("[]"), "gitlab").is_some());
        assert_eq!(
            session_mcp_refusal(Some(r#"["github","gitlab"]"#), "github"),
            None
        );
        assert!(session_mcp_refusal(Some(r#"["github","gitlab"]"#), "other").is_some());
        assert!(session_mcp_refusal(Some("[]"), "github").is_some());
        // an unreadable export fails closed
        assert!(session_mcp_refusal(Some("github,gitlab"), "github").is_some());
        assert!(session_mcp_refusal(Some(""), "github").is_some());
    }

    #[test]
    fn session_config_layers_split_from_the_child_env() {
        let list = std::env::join_paths(["/a.toml", "/b.toml"]).unwrap();
        let parsed = split_session_config(
            Some(list),
            Some(std::ffi::OsString::from("/p.toml")),
            Some(std::ffi::OsString::from("1")),
        );
        assert_eq!(
            parsed.configs,
            vec![PathBuf::from("/a.toml"), PathBuf::from("/b.toml")]
        );
        assert_eq!(parsed.profile, Some(PathBuf::from("/p.toml")));
        assert!(parsed.skip_user);
        // run by hand: nothing exported
        let hand = split_session_config(None, None, None);
        assert!(hand.configs.is_empty() && hand.profile.is_none() && !hand.skip_user);
    }

    #[test]
    fn config_get_reports_posture_effective_values() {
        let standard = Config::default();
        assert_eq!(config_get(&standard, "pokes.max").unwrap(), "3");
        assert_eq!(
            config_get(&standard, "features.allow").unwrap(),
            "(all tools)"
        );

        let minimal = Config::parse_layer("posture = \"minimal\"\n", "user").unwrap();
        assert_eq!(config_get(&minimal, "pokes.max").unwrap(), "0");
        // an unset pct under minimal is overflow-only, not a silent default
        assert_eq!(
            config_get(&minimal, "context.autocompact_pct").unwrap(),
            "overflow only"
        );
        assert_eq!(
            config_get(&standard, "context.autocompact_pct").unwrap(),
            "default"
        );
        let core = ka_engine::config::MINIMAL_CORE_HANDS.join(",");
        assert_eq!(config_get(&minimal, "features.allow").unwrap(), core);

        let local = Config::parse_layer("posture = \"local\"\n", "user").unwrap();
        assert_eq!(config_get(&local, "posture").unwrap(), "local");
        assert_eq!(config_get(&local, "pokes.max").unwrap(), "0");
        assert_eq!(config_get(&local, "context.autocompact_pct").unwrap(), "75");
        assert_eq!(config_get(&local, "tools.max_parallel").unwrap(), "1");
        assert_eq!(config_get(&local, "context.model_meter").unwrap(), "true");
        let local_core = ka_engine::config::LOCAL_CORE_HANDS.join(",");
        assert_eq!(config_get(&local, "features.allow").unwrap(), local_core);

        // `ka config set posture=…` reports like its sibling keys
        let err = apply_config_key(&mut Config::default(), "posture", "vibes").unwrap_err();
        assert!(err.starts_with("-- posture: unknown posture"), "{err}");
    }

    #[test]
    fn cli_contract_flag_parses_and_config_key_roundtrips() {
        let top = Cli::try_parse_from(["ka", "--contract", ".ka/task.toml"]).unwrap();
        assert_eq!(top.contract, Some(PathBuf::from(".ka/task.toml")));
        let forwarded = startup_args(&top);
        assert!(
            forwarded.iter().any(|(flag, val)| *flag == "--contract"
                && val.as_deref() == Some(std::ffi::OsStr::new(".ka/task.toml"))),
            "startup_args must forward --contract: {forwarded:?}"
        );

        let sub =
            Cli::try_parse_from(["ka", "run", "--contract", "specs/fix.md", "do it"]).unwrap();
        match sub.command {
            Some(CliCommand::Run {
                contract, prompt, ..
            }) => {
                assert_eq!(contract, Some(PathBuf::from("specs/fix.md")));
                assert_eq!(prompt.as_deref(), Some("do it"));
            }
            _ => panic!("expected Run subcommand"),
        }

        let mut cfg = Config::default();
        apply_config_key(&mut cfg, "spec.contract", "specs/task.toml").unwrap();
        assert_eq!(
            config_get(&cfg, "spec.contract").unwrap(),
            "specs/task.toml"
        );
    }

    #[test]
    fn cli_parses_map_subcommand_and_resolves_path_or_symbol() {
        let cli = Cli::try_parse_from([
            "ka",
            "map",
            "crates/ka-engine",
            "--symbol",
            "Engine::run",
            "--max-files",
            "40",
            "--max-lines",
            "50",
        ])
        .unwrap();
        let Some(CliCommand::Map {
            path,
            symbol,
            max_files,
            max_lines,
        }) = cli.command
        else {
            panic!("expected `ka map`");
        };
        assert_eq!(path.as_deref(), Some("crates/ka-engine"));
        assert_eq!(symbol.as_deref(), Some("Engine::run"));
        assert_eq!(max_files, Some(40));
        assert_eq!(max_lines, 50);

        let root = temp_root("map-cli");
        std::fs::create_dir_all(root.join("src")).unwrap();

        // Existing path stays a path
        let opts = resolve_map_options(&root, Some("src".into()), None, None, 120).unwrap();
        assert_eq!(opts.root, root.join("src"));
        assert_eq!(opts.symbol, None);

        // Non-existing identifier becomes a positional symbol query against cwd
        let opts = resolve_map_options(&root, Some("Engine::run".into()), None, None, 120).unwrap();
        assert_eq!(opts.root, root);
        assert_eq!(opts.symbol.as_deref(), Some("Engine::run"));

        // Non-existing path-like input returns a clear error
        assert!(
            resolve_map_options(&root, Some("src/missing.rs".into()), None, None, 120).is_err()
        );
        assert!(resolve_map_options(&root, Some("missing.rs".into()), None, None, 120).is_err());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(feature = "index")]
    #[test]
    fn fts_history_index_finds_indexed_past_session() {
        use ka_engine::hands::history::HistoryIndex;
        let dir = temp_root("fts-history");
        ka_strand::set_data_dir_override(Some(dir.join("data")));
        let work = dir.join("work");
        std::fs::create_dir_all(&work).unwrap();
        let mut strand = ka_strand::StrandFile::create(&work, None).unwrap();
        strand
            .append(ka_strand::Record::Message {
                id: ka_strand::new_record_id(),
                role: ka_strand::Role::User,
                content: "remember the emerald needle".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
                images: Vec::new(),
            })
            .unwrap();
        drop(strand);
        let hits = FtsHistoryIndex.search(&work, "emerald", 5).unwrap();
        assert!(
            hits.iter().any(|h| h.snippet.contains("emerald")),
            "indexed past session must be searchable: {hits:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
        ka_strand::set_data_dir_override(None);
    }
}

#[cfg(test)]
mod wp04b_config_keys_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    #[test]
    fn all_missing_config_keys_roundtrip_through_apply_and_get() {
        let mut cfg = Config::default();
        let set: &[(&str, &str)] = &[
            ("tui.diff_dock", "true"),
            ("tui.diff_budget_lines", "250"),
            ("prompt.identity_inline", "Be terse."),
            ("service_tier", "auto"),
            ("max_steps", "42"),
            ("cwd", "/tmp/ka-work"),
            ("permissions.allow", "bash,edit"),
            ("permissions.profile", "strict"),
            ("permissions.prompt_policy", "deny"),
            ("guards.auto_review_tier", "exec+write"),
            ("guards.injection_check", "true"),
            ("context.prewalk", "true"),
            ("context.cache_warming", "idle"),
            ("context.cache_firewall", "false"),
            ("generate_image.provider", "openai"),
            ("generate_image.api_key_env", "OPENAI_IMG"),
            ("generate_image.model", "gpt-image-1"),
            ("generate_image.output_dir", "images/out"),
            ("generate_image.base_url", "http://127.0.0.1:9"),
            ("sandbox.net_allow_domains", "example.com,docs.rs"),
            ("sandbox.net_deny_domains", "evil.example"),
            ("sandbox.protect_git_internals", "false"),
            ("tui.theme", "solarized"),
            ("tui.image_preview", "sixel"),
            ("tui.title", "false"),
            ("tui.osc_resume", "false"),
            ("tui.status_line", "model,diff,cost"),
            ("tui.notify_on", "turn_finished,ask"),
            ("tui.notify_unfocused", "true"),
            ("tools.bash.output_filter", "false"),
            ("tools.read.line_hashes", "false"),
            ("shell.env_keep", "FOO,BAR"),
            ("git.commit_role", "fast"),
            ("git.trailers", "Assisted-by: ka,Co-authored-by: x"),
            ("delegate.team_max", "4"),
            ("code.timeout_ms", "5000"),
            ("code.memory_mb", "8"),
            ("code.interactive_asks", "true"),
            ("routing.explore_effort", "low"),
            ("routing.edit_effort", "medium"),
            ("routing.debug_effort", "high"),
            ("routing.escalate.to", "openai/gpt-5.1@high"),
            ("routing.escalate.on", "doom_loop,verify_fail_streak:2"),
            ("routing.escalate.return_on", "turn_end"),
            ("routing.escalate.max_escalations", "2"),
            ("history.persistence", "none"),
            ("history.max_bytes", "1048576"),
            ("telemetry.otlp_headers", "X-Trace=abc,X-Env=!env:FOO"),
        ];
        for (key, value) in set {
            assert!(known_config_key(key), "{key} must be in KNOWN_CONFIG_KEYS");
            apply_config_key(&mut cfg, key, value)
                .unwrap_or_else(|e| panic!("apply {key}={value}: {e}"));
        }
        let expect: &[(&str, &str)] = &[
            ("tui.diff_dock", "true"),
            ("tui.diff_budget_lines", "250"),
            ("prompt.identity_inline", "Be terse."),
            ("service_tier", "auto"),
            ("max_steps", "42"),
            ("cwd", "/tmp/ka-work"),
            ("permissions.allow", "bash,edit"),
            ("permissions.profile", "strict"),
            ("permissions.prompt_policy", "deny"),
            ("guards.auto_review_tier", "exec+write"),
            ("guards.injection_check", "true"),
            ("context.prewalk", "true"),
            ("context.cache_warming", "idle"),
            ("context.cache_firewall", "false"),
            ("generate_image.provider", "openai"),
            ("generate_image.api_key_env", "OPENAI_IMG"),
            ("generate_image.model", "gpt-image-1"),
            ("generate_image.output_dir", "images/out"),
            ("generate_image.base_url", "http://127.0.0.1:9"),
            ("sandbox.net_allow_domains", "example.com,docs.rs"),
            ("sandbox.net_deny_domains", "evil.example"),
            ("sandbox.protect_git_internals", "false"),
            ("tui.theme", "solarized"),
            ("tui.image_preview", "sixel"),
            ("tui.title", "false"),
            ("tui.osc_resume", "false"),
            ("tui.status_line", "model,diff,cost"),
            ("tui.notify_on", "turn_finished,ask"),
            ("tui.notify_unfocused", "true"),
            ("tools.bash.output_filter", "false"),
            ("tools.read.line_hashes", "false"),
            ("shell.env_keep", "FOO,BAR"),
            ("git.commit_role", "fast"),
            ("git.trailers", "Assisted-by: ka,Co-authored-by: x"),
            ("delegate.team_max", "4"),
            ("code.timeout_ms", "5000"),
            ("code.memory_mb", "8"),
            ("code.interactive_asks", "true"),
            ("routing.explore_effort", "low"),
            ("routing.edit_effort", "medium"),
            ("routing.debug_effort", "high"),
            ("routing.escalate.to", "openai/gpt-5.1@high"),
            ("routing.escalate.on", "doom_loop,verify_fail_streak:2"),
            ("routing.escalate.return_on", "turn_end"),
            ("routing.escalate.max_escalations", "2"),
            ("history.persistence", "none"),
            ("history.max_bytes", "1048576"),
            ("telemetry.otlp_headers", "X-Trace=abc,X-Env=!env:FOO"),
        ];
        for (key, expected) in expect {
            assert_eq!(config_get(&cfg, key).unwrap(), *expected, "get {key}");
        }
        // Invalid values fail closed.
        assert!(apply_config_key(&mut cfg, "context.autocompact_pct", "0").is_err());
        assert!(apply_config_key(&mut cfg, "context.idle_compact_pct", "101").is_err());
        assert!(apply_config_key(&mut cfg, "guards.context_pct", "0").is_err());
        assert!(apply_config_key(&mut cfg, "guards.spend_usd", "-1").is_err());
        assert!(apply_config_key(&mut cfg, "tui.status_line", "bogus").is_err());
        assert!(apply_config_key(&mut cfg, "tui.notify_on", "bogus").is_err());
        assert!(apply_config_key(&mut cfg, "tui.image_preview", "bogus").is_err());
        assert!(apply_config_key(&mut cfg, "routing.escalate.on", "vibes").is_err());
        assert!(apply_config_key(&mut cfg, "routing.escalate.return_on", "always").is_err());
        assert!(apply_config_key(&mut cfg, "history.persistence", "forever").is_err());
        assert!(apply_config_key(&mut cfg, "telemetry.otlp_headers", "broken").is_err());
        assert!(apply_config_key(&mut cfg, "code.timeout_ms", "0").is_err());
        assert!(apply_config_key(&mut cfg, "code.memory_mb", "0").is_err());
    }

    /// The `KA_*` env layer is order-independent: paired classifier
    /// thresholds apply together and validate once after all keys land.
    #[test]
    fn ka_env_layer_is_deterministic_and_validates_once() {
        // Unsorted input that used to fail when HARD landed before SOFT:
        // HARD=0.20 < default SOFT=0.45.
        let vars = vec![
            (
                "KA_CLASSIFIER__HARD_DENY_THRESHOLD".to_string(),
                "0.20".to_string(),
            ),
            (
                "KA_CLASSIFIER__SOFT_DENY_THRESHOLD".to_string(),
                "0.10".to_string(),
            ),
            ("KA_TUI__MOUSE".to_string(), "native".to_string()),
        ];
        let mut cfg = Config::default();
        apply_ka_env_layer(&mut cfg, &vars).unwrap();
        assert!((cfg.classifier.soft_deny_threshold.unwrap() - 0.10).abs() < 1e-9);
        assert!((cfg.classifier.hard_deny_threshold.unwrap() - 0.20).abs() < 1e-9);
        assert_eq!(cfg.tui.mouse, Some(ka_engine::config::MouseMode::Native));

        // Inverted merged thresholds still fail after the final validate.
        let bad = vec![
            (
                "KA_CLASSIFIER__SOFT_DENY_THRESHOLD".to_string(),
                "0.90".to_string(),
            ),
            (
                "KA_CLASSIFIER__HARD_DENY_THRESHOLD".to_string(),
                "0.20".to_string(),
            ),
        ];
        let mut cfg = Config::default();
        let err = apply_ka_env_layer(&mut cfg, &bad).unwrap_err();
        assert!(err.contains("hard_deny_threshold"), "{err}");
    }
}

#[cfg(test)]
mod wp04b_restore_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn user_message(content: &str) -> ka_strand::Record {
        ka_strand::Record::Message {
            id: ka_strand::new_record_id(),
            role: ka_strand::Role::User,
            content: content.to_string(),
            calls: Vec::new(),
            results: Vec::new(),
            thinking: None,
            images: Vec::new(),
        }
    }

    /// Headless restore refuses when step 1 completed a non-idempotent
    /// tool (Started+Finished) and the turn later crashed with no
    /// unfinished intents left on disk.
    #[test]
    fn headless_restore_refuses_completed_mutating_step() {
        let base = std::env::temp_dir().join(format!(
            "ka-headless-restore-multistep-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let dir = base.join("work");
        std::fs::create_dir_all(&dir).unwrap();
        ka_strand::set_data_dir_override(Some(base.join("data")));

        let mut strand = ka_strand::StrandFile::create(&dir, None).unwrap();
        strand.append(user_message("edit a then read b")).unwrap();
        strand
            .record_tool_started("w1", "edit", "a.rs", false)
            .unwrap();
        strand
            .record_tool_finished("w1", "edit", false, true)
            .unwrap();
        let path = strand.path().map(std::path::Path::to_path_buf).unwrap();
        drop(strand);
        let opened = ka_strand::StrandFile::open(&path).unwrap();
        assert!(opened.unfinished_tool_intents().is_empty());
        let err = headless_restore_prompt(&opened).unwrap_err();
        assert!(err.contains("refused in headless mode"), "{err}");
        assert!(err.contains("edit") && err.contains("a.rs"), "{err}");
        assert!(err.contains("[completed]"), "{err}");
        drop(opened);

        // A clean dangling turn (no non-idempotent intents) restores.
        let clean_dir = dir.join("clean");
        std::fs::create_dir_all(&clean_dir).unwrap();
        let mut clean = ka_strand::StrandFile::create(&clean_dir, None).unwrap();
        clean.append(user_message("read only")).unwrap();
        let clean_path = clean.path().map(std::path::Path::to_path_buf).unwrap();
        drop(clean);
        let opened = ka_strand::StrandFile::open(&clean_path).unwrap();
        assert_eq!(
            headless_restore_prompt(&opened).unwrap(),
            "read only".to_string()
        );
        drop(opened);

        ka_strand::set_data_dir_override(None);
        let _ = std::fs::remove_dir_all(&base);
    }
}
