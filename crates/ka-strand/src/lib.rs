//! Strand store: one session = one append-only JSONL file ("strand"), a tree
//! of [`Record`]s with a single live tip. Branching ("offshoot") is a tip
//! move; splitting copies a prefix into a new file. Phase 3 adds the
//! session-file management used by the engine: ids, settings replay,
//! listing, and dangling-turn synthesis.

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use ka_protocol::{Effort, ImagePart, Mode, RecordId, StrandId};
use serde::{Deserialize, Serialize};

pub mod audit;
pub mod presence;

/// Git snapshot carried in the strand header (read-only awareness).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepoSnapshot {
    /// Current branch name (`HEAD` when detached).
    pub branch: String,
    /// Dirty (modified/untracked) file paths, capped in count.
    pub dirty: Vec<String>,
}

/// Who authored a message record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// The human user.
    User,
    /// The assistant/model.
    Assistant,
    /// Tool output rendered as a message.
    Tool,
    /// System-level text.
    System,
}

/// A tool call persisted with an assistant message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredCall {
    /// Provider call id.
    pub id: String,
    /// Tool name.
    pub tool: String,
    /// Parsed arguments.
    pub arguments: serde_json::Value,
}

/// A tool result persisted with a tool-role message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredResult {
    /// The call this answers.
    pub call_id: String,
    /// Output text.
    pub content: String,
    /// Whether the tool reported an error.
    pub is_error: bool,
    /// Images carried by this result (e.g. the read hand on an image
    /// file). Base64 rides the JSONL, bounded by the hand's size cap.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImagePart>,
}

/// One line of a strand file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "snake_case")]
pub enum Record {
    /// First line of every strand.
    Header {
        /// Strand identifier.
        id: StrandId,
        /// Creation timestamp (RFC 3339).
        ts: String,
        /// Working directory at creation.
        cwd: String,
        /// Strand format version.
        version: u32,
        /// Repo state at creation, if inside a work tree.
        repo: Option<RepoSnapshot>,
        /// Parent strand (forks); absent for fresh sessions.
        #[serde(default)]
        parent: Option<String>,
    },
    /// A conversation message (with tool calls/results when present).
    Message {
        /// Record identifier.
        id: RecordId,
        /// Authoring role.
        role: Role,
        /// Message content.
        content: String,
        /// Tool calls issued with this assistant message.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        calls: Vec<StoredCall>,
        /// Tool results carried by a tool-role message.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        results: Vec<StoredResult>,
        /// Assistant reasoning captured with this message.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        thinking: Option<String>,
        /// Images attached to this message (user prompts, tool outputs).
        /// Additive: strands recorded before the field parse as empty.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        images: Vec<ImagePart>,
    },
    /// A settings change (model / effort / mode / feature toggles).
    Change {
        /// Record identifier.
        id: RecordId,
        /// New model selector, if changed.
        model: Option<String>,
        /// New effort, if changed.
        effort: Option<Effort>,
        /// New permission mode, if changed.
        mode: Option<Mode>,
        /// Feature-toggle snapshot, if changed: the full disabled-spec
        /// list in the shared grammar (`agents`, `mcp:github`, …).
        /// Presence replaces the whole set; absent leaves it alone.
        /// Additive.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        features: Option<Vec<String>>,
        /// New sandbox mode, if changed (`"off"` | `"fs"`). Additive.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sandbox: Option<String>,
    },
    /// A digest (compaction) boundary.
    Digest {
        /// Record identifier.
        id: RecordId,
        /// Summary replacing the collapsed history.
        summary: String,
        /// Kept history starts at this record.
        kept_from: RecordId,
    },
    /// A clear/reset boundary marker.
    Boundary {
        /// Record identifier.
        id: RecordId,
    },
    /// Conversation rewind: history is truncated after `kept_from`.
    Rewind {
        /// Record identifier.
        id: RecordId,
        /// Last kept message record; everything after it is discarded.
        kept_from: RecordId,
    },
    /// SES-09 context-view edit, append-only (like every record, the
    /// line itself never mutates): replay applies `new_content` onto the
    /// target message's slot in the live window — `Some(text)`
    /// replaces its content, `None` drops the message from the window.
    /// The underlying [`Record::Message`] line stays in the file either
    /// way. Edits are never retracted (a later Rewind leaves them, like
    /// [`Record::Custom`]); they replay positionally, so an edit only
    /// affects the window while the target survives in it.
    ContextEdit {
        /// Record identifier.
        id: RecordId,
        /// The message record being edited.
        target: RecordId,
        /// The replacement content, or None to drop it from context.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        new_content: Option<String>,
    },
    /// Extension-owned opaque record (namespaced; engine reserves `x.ka.*`).
    Custom {
        /// Record identifier.
        id: RecordId,
        /// Reverse-domain-ish namespace.
        ns: String,
        /// Opaque payload.
        data: serde_json::Value,
    },
    /// A stored title override (forks mark themselves this way; the
    /// summary title comes from here instead of the first user message).
    Title {
        /// Record identifier.
        id: RecordId,
        /// The display title.
        title: String,
    },
    /// A stored session name (memorable alias): set by the user, last
    /// one wins, resolvable by `ka --session <name>` (exact, then
    /// unique prefix) before title matching.
    Name {
        /// Record identifier.
        id: RecordId,
        /// The session's memorable name.
        name: String,
    },
    /// Per-turn token/cost accounting, appended by the engine at each
    /// TurnFinished. `list()` sums these into the summary fields.
    Usage {
        /// Record identifier.
        id: RecordId,
        /// Turn cost in USD (0.0 when unpriced/unknown).
        cost: f64,
        /// Input tokens.
        input: u64,
        /// Output tokens.
        output: u64,
        /// Cache-read tokens.
        cache_read: u64,
        /// Cache-write tokens.
        cache_write: u64,
    },
}

impl Record {
    /// The record's identifier, regardless of kind.
    pub fn id(&self) -> Option<&RecordId> {
        match self {
            Record::Header { .. } => None,
            Record::Message { id, .. }
            | Record::Change { id, .. }
            | Record::Digest { id, .. }
            | Record::Boundary { id, .. }
            | Record::Rewind { id, .. }
            | Record::ContextEdit { id, .. }
            | Record::Title { id, .. }
            | Record::Name { id, .. }
            | Record::Usage { id, .. }
            | Record::Custom { id, .. } => Some(id),
        }
    }
}

static RECORD_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Generate a fresh, roughly-sortable record id.
pub fn new_record_id() -> RecordId {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let n = RECORD_COUNTER.fetch_add(1, Ordering::Relaxed);
    RecordId(format!("r{millis:x}-{n:x}"))
}

/// Generate a fresh strand id: `s{millis:x}-{seq:02x}{rand:010x}` — the
/// millis head keeps listing order stable across seconds, the per-process
/// sequence orders bursts inside one millisecond, and the 40 random bits
/// make ids referenceable by prefix (`ka --session 806890f4`).
pub fn new_strand_id() -> StrandId {
    static NONCE: AtomicU64 = AtomicU64::new(0);
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let n = NONCE.fetch_add(1, Ordering::Relaxed);
    // RandomState seeds differ per process (and per call); mixing in the
    // counter keeps same-process ids distinct too.
    use std::hash::{BuildHasher, Hasher as _};
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u64(millis.rotate_left(32) ^ n);
    let rand40 = hasher.finish() & 0xFF_FFFF_FFFF;
    StrandId(format!("s{millis:x}-{n:02x}{rand40:010x}"))
}

thread_local! {
    static DATA_DIR_OVERRIDE: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

/// Override the data root for this thread (engine tests).
#[doc(hidden)]
pub fn set_data_dir_for_tests(dir: PathBuf) {
    DATA_DIR_OVERRIDE.with(|d| *d.borrow_mut() = Some(dir));
}

/// Set or clear a thread data-root override at runtime — the
/// `--ephemeral` harness path: strands, spills and snapshots land in a
/// temp dir the caller removes at exit, so nothing persists. Same
/// thread-local as [`set_data_dir_for_tests`] (the current-thread
/// runtime runs every task on the calling thread), plus a `None` clear.
pub fn set_data_dir_override(dir: Option<PathBuf>) {
    DATA_DIR_OVERRIDE.with(|d| *d.borrow_mut() = dir);
}

/// Data root: `KA_DATA_DIR` (tests) > platform data base (see
/// [`data_base`]) + `ka`.
pub fn data_dir() -> PathBuf {
    if let Some(dir) = DATA_DIR_OVERRIDE.with(|d| d.borrow().clone()) {
        return dir;
    }
    if let Ok(dir) = std::env::var("KA_DATA_DIR") {
        return PathBuf::from(dir);
    }
    data_base(
        std::env::var("XDG_DATA_HOME").ok().as_deref(),
        std::env::var("HOME").ok().as_deref(),
        std::env::var("LOCALAPPDATA").ok().as_deref(),
        cfg!(windows),
    )
    .join("ka")
}

/// Platform data base, factored pure for tests. Unix: `XDG_DATA_HOME` >
/// `~/.local/share` > temp. Windows: `%LOCALAPPDATA%` first — the store
/// must not depend on the shell (Git Bash sets `HOME`, PowerShell does
/// not, so a HOME-first chain flip-flops the store between terminals) —
/// then the same HOME fallback, then temp.
pub fn data_base(
    xdg: Option<&str>,
    home: Option<&str>,
    localappdata: Option<&str>,
    windows: bool,
) -> PathBuf {
    let home_dir = home.map(|h| PathBuf::from(h).join(".local/share"));
    if windows {
        return localappdata
            .map(PathBuf::from)
            .or(home_dir)
            .unwrap_or_else(std::env::temp_dir);
    }
    xdg.map(PathBuf::from)
        .or(home_dir)
        .unwrap_or_else(std::env::temp_dir)
}

/// Encode a cwd into one flat store-key component. '/' and '-' are both
/// legal in paths and would otherwise collide ("/code/rust" vs
/// "/code-rust" shared a key under the old '/'→'-' encoding): '/' maps
/// to "--" and '-' to "~-", which is injective — every '~' in the key
/// starts a '-' codeword and every bare '-' is a '/' tail, so distinct
/// cwds always get distinct keys.
fn encode_cwd(cwd: &Path) -> String {
    let mut s = String::new();
    for c in cwd.to_string_lossy().chars() {
        match c {
            '/' => s.push_str("--"),
            '-' => s.push_str("~-"),
            _ => s.push(c),
        }
    }
    let s = if cfg!(windows) {
        sanitize_windows_key(s)
    } else {
        s
    };
    format!("-{s}")
}

/// The pre-injective encoding ('/' and '-' both became '-'), kept only
/// to migrate legacy store keys on access.
fn encode_cwd_legacy(cwd: &Path) -> String {
    let s = cwd.to_string_lossy().replace('/', "-");
    let s = if cfg!(windows) {
        sanitize_windows_key(s)
    } else {
        s
    };
    format!("-{s}")
}

/// Windows store-key sanitizing: `\` would nest components under the
/// strand dir and `:` is an illegal NTFS name character (`C:\x\y` would
/// otherwise encode to the unusable `-C:\x\y`). Both become `-`. Unix
/// cwd strings never contain `\`, and `:` is legal-but-rare there, so
/// Unix encodings stay byte-identical.
fn sanitize_windows_key(s: String) -> String {
    s.replace(['\\', ':'], "-")
}

/// The strand directory for a working directory. Migrates a legacy
/// (colliding) store key to the injective encoding on first access —
/// best-effort: any rename failure (including the destination already
/// existing) leaves the old key in place for a later attempt.
pub fn strand_dir(cwd: &Path) -> PathBuf {
    let base = data_dir().join("strands");
    let dir = base.join(encode_cwd(cwd));
    if !dir.exists() {
        let legacy = base.join(encode_cwd_legacy(cwd));
        if legacy.exists() {
            // best-effort rename; if it fails (AV/indexer sharing
            // violation, EACCES, EIO), hand back the LEGACY path — the
            // caller's create_dir_all would otherwise make the new key
            // exist and this migration would never be retried, leaving
            // every legacy session permanently invisible
            if std::fs::rename(&legacy, &dir).is_err() {
                return legacy;
            }
        }
    }
    dir
}

/// The archived-strand sibling of [`strand_dir`]: the same cwd encoding
/// under a parallel `strands-archived` tree, so [`archive`] moves a
/// session out of the live listing's reach without renaming keys.
fn archived_strand_dir(cwd: &Path) -> PathBuf {
    data_dir().join("strands-archived").join(encode_cwd(cwd))
}

/// Windows long paths: past ~240 chars, std::fs calls fail at MAX_PATH
/// unless the path carries the `\\?\` verbatim prefix (which skips Win32
/// normalization). Apply it only when needed — short paths keep the
/// normal spelling, so the conversion's blast radius is exactly the
/// deep-cwd case it exists for. Non-Windows: identity.
fn store_path(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        const THRESHOLD: usize = 240;
        if path.as_os_str().len() >= THRESHOLD {
            if let Some(v) = verbatim(path) {
                return v;
            }
        }
        path.to_path_buf()
    }
    #[cfg(not(windows))]
    {
        path.to_path_buf()
    }
}

/// Lexical `\\?\` conversion for absolute Windows paths. `None` for
/// anything unusual (relative paths, device prefixes) — the caller then
/// keeps the plain spelling rather than guessing.
#[cfg(windows)]
fn verbatim(path: &Path) -> Option<PathBuf> {
    use std::path::{Component, Prefix};
    let mut out = PathBuf::from(r"\\?\");
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => match p.kind() {
                Prefix::Disk(letter) | Prefix::VerbatimDisk(letter) => {
                    out.push(format!("{}:", letter));
                }
                Prefix::UNC(server, share) | Prefix::VerbatimUNC(server, share) => {
                    out =
                        PathBuf::from(format!(r"\\?\UNC\{}\{}", server.display(), share.display()));
                }
                _ => return None,
            },
            Component::RootDir | Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(s) => out.push(s),
        }
    }
    Some(out)
}

/// A strand under management: path (None until first append for fresh
/// strands — opening the TUI no longer litters empty session files),
/// records, live settings.
#[derive(Debug)]
pub struct StrandFile {
    path: Option<PathBuf>,
    /// Working directory, kept for lazy materialization.
    cwd: PathBuf,
    records: Vec<Record>,
    settings: Settings,
    /// `[history] persistence = "none"`: records stay in memory only —
    /// `append` never materializes the file, so the session leaves no
    /// persistent trace (default: persist).
    persist: bool,
    /// `[history] max_bytes`: once the on-disk strand reaches this
    /// ceiling, appends stop writing (the session continues in
    /// memory). `None` = unlimited.
    max_bytes: Option<u64>,
    /// Synced appends this strand made (tests pin the durability policy:
    /// which appends carry the fsync).
    #[cfg(test)]
    durable_appends: usize,
}

/// Namespace of two-phase tool-intent WAL records (`x.ka.tool_intent`).
/// Engine-reserved `x.ka.*` prefix; backward-compatible via [`Record::Custom`].
pub const NS_TOOL_INTENT: &str = "x.ka.tool_intent";

/// Lifecycle phase of a two-phase tool-intent WAL record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolIntentPhase {
    /// Appended and fsynced BEFORE executing a tool call.
    Started,
    /// Appended and fsynced AFTER tool execution returns.
    Finished,
    /// Appended on crash recovery to resolve an interrupted `Started` intent.
    Aborted,
}

/// Payload of a [`Record::Custom`] entry under [`NS_TOOL_INTENT`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolIntent {
    /// Provider tool call identifier.
    pub call_id: String,
    /// Tool name (e.g. `"bash"`, `"write"`, `"read"`).
    pub tool: String,
    /// Concise redacted summary of tool arguments.
    #[serde(default)]
    pub arg_summary: String,
    /// True iff the tool is read-only / idempotent and safe to re-run on recovery.
    pub idempotent: bool,
    /// Lifecycle phase of this intent record.
    pub phase: ToolIntentPhase,
    /// Tool execution outcome (`Some(true)` = ok, `Some(false)` = error); present on `Finished`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ok: Option<bool>,
}

impl ToolIntent {
    /// Wrap this intent in a backward-compatible [`Record::Custom`].
    pub fn into_record(self) -> std::io::Result<Record> {
        let data = serde_json::to_value(self)
            .map_err(|e| std::io::Error::other(format!("tool intent serialize: {e}")))?;
        Ok(Record::Custom {
            id: new_record_id(),
            ns: NS_TOOL_INTENT.to_string(),
            data,
        })
    }

    /// Extract a [`ToolIntent`] from `record` if it carries [`NS_TOOL_INTENT`].
    pub fn from_record(record: &Record) -> Option<Self> {
        let Record::Custom { ns, data, .. } = record else {
            return None;
        };
        if ns != NS_TOOL_INTENT {
            return None;
        }
        serde_json::from_value(data.clone()).ok()
    }
}

/// Apply one record's effect on the live set of unfinished tool intents.
fn apply_intent_record(pending: &mut Vec<ToolIntent>, record: &Record) {
    match record {
        Record::Boundary { .. } | Record::Digest { .. } | Record::Rewind { .. } => {
            pending.clear();
        }
        Record::Message { results, .. } => {
            if !results.is_empty() && !pending.is_empty() {
                pending.retain(|intent| !results.iter().any(|r| r.call_id == intent.call_id));
            }
        }
        Record::Custom { ns, .. } if ns == NS_TOOL_INTENT => {
            if let Some(intent) = ToolIntent::from_record(record) {
                match intent.phase {
                    ToolIntentPhase::Started => {
                        if let Some(existing) =
                            pending.iter_mut().find(|i| i.call_id == intent.call_id)
                        {
                            *existing = intent;
                        } else {
                            pending.push(intent);
                        }
                    }
                    ToolIntentPhase::Finished | ToolIntentPhase::Aborted => {
                        pending.retain(|i| i.call_id != intent.call_id);
                    }
                }
            }
        }
        _ => {}
    }
}

/// Scan `records` for unfinished two-phase tool intents: `Started`
/// intents not yet closed by a subsequent `Finished`/`Aborted` intent or
/// a matching [`StoredResult`] in a subsequent [`Record::Message`], and
/// not cleared by a later `Boundary`, `Digest`, or `Rewind`. Preserves
/// start order.
pub fn unfinished_tool_intents(records: &[Record]) -> Vec<ToolIntent> {
    let mut pending = Vec::new();
    for record in records {
        apply_intent_record(&mut pending, record);
    }
    pending
}

/// Non-idempotent tool intents (`Started` or `Finished`) appended after
/// the dangling `Role::User` message, when the strand ends on a dangling
/// user turn. A mutating tool that completed in step 1 leaves a
/// `Finished` intent behind even though `unfinished_tool_intents()` is
/// empty; the workspace may already be mutated, so restore must treat
/// this turn as unsafe to auto-replay. Empty when not dangling.
pub fn mutated_intents_since_last_assistant(records: &[Record]) -> Vec<ToolIntent> {
    let (live, _) = window_slots(records);
    let Some(&last) = live.last() else {
        return Vec::new();
    };
    if !matches!(
        records[last],
        Record::Message {
            role: Role::User,
            ..
        }
    ) {
        return Vec::new();
    }
    let mut ordered: Vec<ToolIntent> = Vec::new();
    for record in &records[last + 1..] {
        if !matches!(record, Record::Custom { ns, .. } if ns == NS_TOOL_INTENT) {
            continue;
        }
        let Some(intent) = ToolIntent::from_record(record) else {
            continue;
        };
        if intent.idempotent {
            continue;
        }
        match intent.phase {
            ToolIntentPhase::Aborted => {
                ordered.retain(|i| i.call_id != intent.call_id);
            }
            ToolIntentPhase::Started => {
                if let Some(existing) = ordered.iter_mut().find(|i| i.call_id == intent.call_id) {
                    *existing = intent;
                } else {
                    ordered.push(intent);
                }
            }
            ToolIntentPhase::Finished => {
                if let Some(existing) = ordered.iter_mut().find(|i| i.call_id == intent.call_id) {
                    existing.phase = ToolIntentPhase::Finished;
                    existing.ok = intent.ok;
                } else {
                    ordered.push(intent);
                }
            }
        }
    }
    ordered
}

/// Restore assessment for a strand opened from disk: the dangling prompt,
/// interrupted unfinished intents, and completed mutating intents since
/// the dangling user message. Headless restore must refuse when
/// [`RestorePlan::requires_confirmation`] holds; interactive restore asks.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RestorePlan {
    /// Stranded user prompt of the dangling turn, if any.
    pub pending_prompt: Option<String>,
    /// Two-phase WAL intents still `Started` (interrupted mid-call).
    pub unfinished: Vec<ToolIntent>,
    /// Non-idempotent intents (`Started` or `Finished`) appended after the
    /// dangling user record: completed mutations from earlier steps of the
    /// crashed turn.
    pub completed_mutating: Vec<ToolIntent>,
}

impl RestorePlan {
    /// Unfinished read-only / idempotent calls safe to re-run.
    pub fn safe_to_retry(&self) -> Vec<ToolIntent> {
        self.unfinished
            .iter()
            .filter(|i| i.idempotent)
            .cloned()
            .collect()
    }

    /// Every non-idempotent intent (interrupted or already completed)
    /// that makes blind auto-replay unsafe. Deduplicated by call id,
    /// preserving order; a completed intent supersedes an unfinished one.
    pub fn unsafe_intents(&self) -> Vec<ToolIntent> {
        let mut out: Vec<ToolIntent> = Vec::new();
        for intent in self
            .unfinished
            .iter()
            .chain(self.completed_mutating.iter())
            .filter(|i| !i.idempotent)
        {
            if let Some(existing) = out.iter_mut().find(|i| i.call_id == intent.call_id) {
                if existing.phase != ToolIntentPhase::Finished
                    && intent.phase == ToolIntentPhase::Finished
                {
                    *existing = intent.clone();
                }
            } else {
                out.push(intent.clone());
            }
        }
        out
    }

    /// True when blind automatic replay is unsafe (non-idempotent
    /// interrupted or completed tool intent on a dangling turn).
    pub fn requires_confirmation(&self) -> bool {
        !self.unsafe_intents().is_empty()
    }
}

/// Replayed session settings.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Settings {
    /// Last-set model selector.
    pub model: Option<String>,
    /// Last-set effort.
    pub effort: Option<Effort>,
    /// Last-set permission mode.
    pub mode: Option<Mode>,
    /// Last feature-toggle snapshot: the full disabled-spec list. None
    /// until the session records one (presence matters — an empty
    /// snapshot is a real "everything on").
    pub features: Option<Vec<String>>,
    /// Last-set sandbox mode (`"off"` | `"fs"`).
    pub sandbox: Option<String>,
    /// True when the file ended on a dangling (user-tail) turn.
    pub dangling: bool,
    /// Unfinished two-phase tool intents left on disk (crash mid-tool).
    pub unfinished_intents: Vec<ToolIntent>,
}

impl Settings {
    /// Fold one `Record::Change` into the settings (shared by open-time
    /// replay and live append). Feature/sandbox fields are snapshots:
    /// presence replaces, absence leaves the accumulated value alone.
    fn apply(&mut self, change: &Record) {
        let Record::Change {
            model,
            effort,
            mode,
            features,
            sandbox,
            ..
        } = change
        else {
            return;
        };
        if let Some(m) = model {
            self.model = Some(m.clone());
        }
        if let Some(e) = effort {
            self.effort = Some(*e);
        }
        if let Some(m) = mode {
            self.mode = Some(*m);
        }
        if let Some(list) = features {
            self.features = Some(list.clone());
        }
        if let Some(s) = sandbox {
            self.sandbox = Some(s.clone());
        }
    }
}

impl StrandFile {
    /// Create a fresh strand for `cwd`. The file is materialized on the
    /// first append — a session that never gets a message leaves nothing
    /// on disk.
    pub fn create(cwd: &Path, repo: Option<RepoSnapshot>) -> std::io::Result<Self> {
        let id = new_strand_id();
        let header = Record::Header {
            id: id.clone(),
            ts: now_rfc3339(),
            cwd: cwd.to_string_lossy().into_owned(),
            version: 1,
            repo,
            parent: None,
        };
        Ok(Self {
            path: None,
            cwd: cwd.to_path_buf(),
            records: vec![header],
            settings: Settings::default(),
            persist: true,
            max_bytes: None,
            #[cfg(test)]
            durable_appends: 0,
        })
    }

    /// Mark this strand as a fork of `parent` (tree navigation).
    pub fn set_parent(&mut self, parent: &str) {
        if let Some(Record::Header { parent: p, .. }) = self.records.first_mut() {
            *p = Some(parent.to_string());
        }
    }

    /// Materialize the strand file on first use: directory + header.
    fn materialize(&mut self) -> std::io::Result<PathBuf> {
        if let Some(path) = &self.path {
            return Ok(path.clone());
        }
        let dir = store_path(&strand_dir(&self.cwd));
        std::fs::create_dir_all(&dir)?;
        let header = self
            .records
            .first()
            .and_then(|r| match r {
                Record::Header { id, ts, .. } => {
                    Some(format!("{}_{}.jsonl", ts.replace(':', ""), id.0))
                }
                _ => None,
            })
            .ok_or_else(|| std::io::Error::other("strand missing header"))?;
        let path = dir.join(header);
        let mut writer = StrandWriter::open(&path)?;
        let first = self
            .records
            .first()
            .ok_or_else(|| std::io::Error::other("strand missing header"))?;
        // the header rides the durability of the append that materialized
        // the strand (its own write follows immediately in `append_batch`):
        // a strand nothing was appended to is not worth a sync of its own
        writer.append_lines_unsynced(&[jsonl_line(first)?])?;
        // record the path BEFORE the best-effort dirent sync: a failed
        // dir fsync (EINVAL on some FUSE/NFS, fd exhaustion) must not
        // leave self.path unset — the next append would re-materialize
        // and append the header a second time
        self.path = Some(path.clone());
        // fsync the strand dir so the new dirent survives power loss
        // (the file's own bytes reach disk with the append that follows).
        // Windows' FlushFileBuffers needs write access a directory
        // handle can't carry, so the dirent sync is Unix-only.
        #[cfg(not(windows))]
        File::open(&dir)?.sync_all()?;
        Ok(path)
    }

    /// Open an existing strand, replaying settings and detecting dangling
    /// turns. Missing file is an error (use listing to pick paths).
    pub fn open(path: &Path) -> std::io::Result<Self> {
        let records = read(path)?;
        if records.is_empty() || !matches!(records[0], Record::Header { .. }) {
            return Err(std::io::Error::other(
                "not a strand file (missing header record)",
            ));
        }
        let mut settings = Settings::default();
        for record in &records {
            settings.apply(record);
        }
        let (live, _) = window_slots(&records);
        settings.dangling = live.last().is_some_and(|&idx| {
            matches!(
                records[idx],
                Record::Message {
                    role: Role::User,
                    ..
                }
            )
        });
        settings.unfinished_intents = unfinished_tool_intents(&records);
        Ok(Self {
            path: Some(path.to_path_buf()),
            cwd: path.parent().map(|p| p.to_path_buf()).unwrap_or_default(),
            records,
            settings,
            persist: true,
            max_bytes: None,
            #[cfg(test)]
            durable_appends: 0,
        })
    }

    /// Synthesize an aborted marker for a dangling turn, if present.
    pub fn synthesize_aborted(&mut self) -> std::io::Result<bool> {
        if !self.settings.dangling {
            return Ok(false);
        }
        let record = Record::Message {
            images: Vec::new(),
            id: new_record_id(),
            role: Role::Assistant,
            content: "(turn interrupted)".to_string(),
            calls: Vec::new(),
            results: Vec::new(),
            thinking: None,
        };
        self.append(record)?;
        self.settings.dangling = false;
        Ok(true)
    }

    /// SES-04: the stranded user prompt of a dangling turn — the content
    /// of the LAST User message in the live context window (see
    /// [`context_window`]) when the session ended on a hung turn
    /// (`settings().dangling`, true right after `open()` of a file whose
    /// last record is a user message). `ka --restore` re-sends this
    /// prompt to resume the interrupted turn. `None` when the session is
    /// not dangling, or when the window holds no User message (e.g. the
    /// dangling prompt was itself dropped by a
    /// [`Record::ContextEdit`]); in that case there is nothing to
    /// re-send.
    pub fn pending_user_prompt(&self) -> Option<String> {
        if !self.settings.dangling {
            return None;
        }
        let (live, edited) = window_slots(&self.records);
        live.iter().rev().find_map(|&idx| match &self.records[idx] {
            Record::Message {
                role: Role::User,
                content,
                ..
            } => Some(edited.get(&idx).cloned().unwrap_or_else(|| content.clone())),
            _ => None,
        })
    }

    /// Append a `Started` two-phase tool-intent WAL record BEFORE executing
    /// a tool call — on disk when this returns, unless the call is
    /// `idempotent`: a read-only call has no side effect for the WAL to
    /// protect, so its record only reaches the OS here and turns durable
    /// with the strand's next synced append.
    pub fn record_tool_started(
        &mut self,
        call_id: &str,
        tool: &str,
        arg_summary: &str,
        idempotent: bool,
    ) -> std::io::Result<()> {
        let intent = ToolIntent {
            call_id: call_id.to_string(),
            tool: tool.to_string(),
            arg_summary: arg_summary.to_string(),
            idempotent,
            phase: ToolIntentPhase::Started,
            ok: None,
        };
        self.append_batch([intent.into_record()?], !idempotent)
    }

    /// Append a `Finished` two-phase tool-intent WAL record AFTER tool
    /// execution completes — synced exactly like [`Self::record_tool_started`]
    /// (only a non-idempotent call's record needs to be on disk at once).
    pub fn record_tool_finished(
        &mut self,
        call_id: &str,
        tool: &str,
        idempotent: bool,
        ok: bool,
    ) -> std::io::Result<()> {
        let intent = ToolIntent {
            call_id: call_id.to_string(),
            tool: tool.to_string(),
            arg_summary: String::new(),
            idempotent,
            phase: ToolIntentPhase::Finished,
            ok: Some(ok),
        };
        self.append_batch([intent.into_record()?], !idempotent)
    }

    /// Append and fsync an `Aborted` two-phase tool-intent WAL record when
    /// recovery resolves an interrupted `Started` intent.
    pub fn record_tool_aborted(
        &mut self,
        call_id: &str,
        tool: &str,
        idempotent: bool,
    ) -> std::io::Result<()> {
        let intent = ToolIntent {
            call_id: call_id.to_string(),
            tool: tool.to_string(),
            arg_summary: String::new(),
            idempotent,
            phase: ToolIntentPhase::Aborted,
            ok: None,
        };
        self.append(intent.into_record()?)
    }

    /// Unfinished `Started` tool intents in this strand (not yet closed by
    /// `Finished`, `Aborted`, or a matching `StoredResult`, nor cleared by
    /// a subsequent `Boundary`, `Digest`, or `Rewind`).
    pub fn unfinished_tool_intents(&self) -> Vec<ToolIntent> {
        unfinished_tool_intents(&self.records)
    }

    /// Non-idempotent mutating intents appended after the dangling user
    /// message (completed mutations from an earlier step of a crashed
    /// turn). Empty unless the strand ends on a dangling user turn.
    pub fn mutated_intents_since_last_assistant(&self) -> Vec<ToolIntent> {
        mutated_intents_since_last_assistant(&self.records)
    }

    /// Full crash-recovery assessment for this strand.
    pub fn restore_plan(&self) -> RestorePlan {
        RestorePlan {
            pending_prompt: self.pending_user_prompt(),
            unfinished: self.unfinished_tool_intents(),
            completed_mutating: self.mutated_intents_since_last_assistant(),
        }
    }

    /// Append a record (writes through to disk; memory-only when
    /// persistence is off, skipped past the `max_bytes` ceiling).
    pub fn append(&mut self, record: Record) -> std::io::Result<()> {
        self.append_all([record])
    }

    /// Append several records under one open and one sync. Each record
    /// is treated exactly as [`append`] treats it (replayed settings,
    /// the byte ceiling, memory-only mode); only the visits to the file
    /// are shared. A turn's records are persisted together, so a turn
    /// syncs once instead of once per record.
    pub fn append_all(&mut self, records: impl IntoIterator<Item = Record>) -> std::io::Result<()> {
        self.append_batch(records, true)
    }

    /// Append one record write-through WITHOUT the fsync: visible to every
    /// reader at once and durable with the strand's next synced append, or
    /// with an explicit [`sync_strand`]. The engine's prompt write uses it
    /// so a slow disk never sits between a prompt and its first token.
    pub fn append_unsynced(&mut self, record: Record) -> std::io::Result<()> {
        self.append_batch([record], false)
    }

    /// The writer under [`append`] / [`append_all`] / [`append_unsynced`].
    /// `sync` is the durability of the batch: a synced batch is on disk
    /// when this returns; an unsynced one has reached the OS (visible to
    /// every reader, and to a reopen after a process crash) and turns
    /// durable with the strand's next synced append. Unsynced writers are
    /// the ones with nothing to protect right now — the engine's prompt
    /// write and the read-only tool-intent log
    /// ([`Self::record_tool_started`]) — plus the header at
    /// materialization, which rides the batch that follows it.
    fn append_batch(
        &mut self,
        records: impl IntoIterator<Item = Record>,
        sync: bool,
    ) -> std::io::Result<()> {
        // in arrival order, each with whether it goes to disk
        let mut batch: Vec<(Record, bool)> = Vec::new();
        let mut lines: Vec<Vec<u8>> = Vec::new();
        // Stage settings updates on a clone so a failed write/materialize
        // leaves `self.settings` unchanged.
        let mut next_settings = self.settings.clone();
        // the ceiling is checked record by record, against the size
        // the file has reached once the records before it are written
        let mut size: Option<u64> = None;
        for record in records {
            next_settings.apply(&record);
            apply_intent_record(&mut next_settings.unfinished_intents, &record);
            if matches!(
                record,
                Record::Message {
                    role: Role::User,
                    ..
                }
            ) {
                next_settings.dangling = true;
            } else if matches!(
                record,
                Record::Message { .. } | Record::Boundary { .. } | Record::Digest { .. }
            ) {
                next_settings.dangling = false;
            }
            if !self.persist {
                batch.push((record, false));
                continue;
            }
            let line = jsonl_line(&record)?;
            let past_ceiling = match self.max_bytes {
                None => false,
                Some(max) => {
                    let reached = size.get_or_insert_with(|| {
                        self.path
                            .as_deref()
                            .and_then(|p| std::fs::metadata(p).ok())
                            .map(|m| m.len())
                            .unwrap_or(0)
                    });
                    if *reached >= max {
                        true
                    } else {
                        *reached += line.len() as u64;
                        false
                    }
                }
            };
            // the ceiling is a policy, not an error: the session
            // continues, records past it stay in memory
            batch.push((record, !past_ceiling));
            if !past_ceiling {
                lines.push(line);
            }
        }
        if !lines.is_empty() {
            let path = self.materialize()?;
            let mut writer = StrandWriter::open(&path)?;
            if sync {
                writer.append_lines(&lines)?;
                #[cfg(test)]
                {
                    self.durable_appends += 1;
                }
            } else {
                writer.append_lines_unsynced(&lines)?;
            }
        }
        self.settings = next_settings;
        self.records
            .extend(batch.into_iter().map(|(record, _)| record));
        Ok(())
    }

    /// Set the persistence policy (`[history] persistence`).
    pub fn set_persist(&mut self, persist: bool) {
        self.persist = persist;
    }

    /// Set the strand byte ceiling (`[history] max_bytes`).
    pub fn set_max_bytes(&mut self, max: Option<u64>) {
        self.max_bytes = max;
    }

    /// The strand's file path (None until the first append).
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// All records in order.
    pub fn records(&self) -> &[Record] {
        &self.records
    }

    /// Replayed settings.
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Take the settings (for engine bootstrap).
    pub fn into_settings(self) -> Settings {
        self.settings
    }

    /// Records appended after `since` (index into records).
    pub fn records_since(&self, since: usize) -> &[Record] {
        self.records.get(since..).unwrap_or(&[])
    }

    /// Current record count.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether the strand holds only its header.
    pub fn is_empty(&self) -> bool {
        self.records.len() <= 1
    }
}

/// Hard cap on a single JSONL line read from disk (64 MiB), preventing
/// unbounded allocations on corrupt files without newlines.
const MAX_LINE_BYTES: usize = 64 * 1024 * 1024;

/// One line of the writer. Kept separate so raw appending stays cheap.
///
/// Single-writer-per-strand: opening the same strand from two processes
/// at once is unsupported — there is no cross-process lock; the last
/// appender wins the tail.
pub struct StrandWriter {
    file: File,
    /// True when the file is 0 bytes (freshly created or truncated to 0
    /// by `heal_torn_tail`), requiring line 1 to be a `Record::Header`.
    needs_header: bool,
}

impl StrandWriter {
    /// Open (or create) a strand file for appending, healing any torn
    /// tail left by a crash mid-append (SIGKILL, power loss, ENOSPC).
    pub fn open(path: &Path) -> std::io::Result<Self> {
        // Windows: append-only handles drop FILE_WRITE_DATA, which
        // FlushFileBuffers (sync_data) and FileEndOfFileInfo (set_len in
        // the heal) require — open with write access there and rely on
        // the single-writer invariant (every heal path leaves the
        // pointer at EOF, so writes stay append-shaped).
        #[cfg(windows)]
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(store_path(path))?;
        #[cfg(not(windows))]
        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(store_path(path))?;
        heal_torn_tail(&mut file)?;
        let needs_header = file.metadata()?.len() == 0;
        Ok(Self { file, needs_header })
    }

    /// Append one record, fsync its bytes, and flush.
    pub fn append(&mut self, record: &Record) -> std::io::Result<()> {
        if self.needs_header && !matches!(record, Record::Header { .. }) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "cannot append non-header record to empty strand file",
            ));
        }
        self.append_lines(&[jsonl_line(record)?])
    }

    /// Append record lines (each newline-terminated) as one write and
    /// fsync once: the batch is on disk when this returns. A crash
    /// mid-write can leave a torn last line, which the next open heals,
    /// so every record before it stays resumable. Appends are the only
    /// writes strands get.
    pub fn append_lines(&mut self, lines: &[Vec<u8>]) -> std::io::Result<()> {
        self.write_lines(lines, true)
    }

    /// Append record lines as one write WITHOUT the fsync: they are
    /// visible to every reader at once and become durable with the next
    /// [`append_lines`] on this file (fdatasync flushes all of the file's
    /// unsynced bytes). Torn-tail healing applies exactly as for synced
    /// appends.
    pub fn append_lines_unsynced(&mut self, lines: &[Vec<u8>]) -> std::io::Result<()> {
        self.write_lines(lines, false)
    }

    fn write_lines(&mut self, lines: &[Vec<u8>], sync: bool) -> std::io::Result<()> {
        if lines.is_empty() {
            return Ok(());
        }
        if self.needs_header {
            let is_header = lines
                .iter()
                .find(|l| !l.is_empty())
                .and_then(|l| std::str::from_utf8(l).ok())
                .and_then(|s| serde_json::from_str::<Record>(s.trim_end_matches('\n')).ok())
                .is_some_and(|r| matches!(r, Record::Header { .. }));
            if !is_header {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "cannot append non-header record to empty strand file",
                ));
            }
        }
        let mut bytes = Vec::new();
        for line in lines {
            // the reader rejects >64 MiB lines; refuse to CREATE one and
            // wedge the session into "never opens again"
            if line.len() > MAX_LINE_BYTES {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "record exceeds the 64 MiB strand line cap",
                ));
            }
            bytes.extend_from_slice(line);
        }
        self.file.write_all(&bytes)?;
        if sync {
            self.file.sync_data()?;
        }
        self.file.flush()?;
        self.needs_header = false;
        Ok(())
    }
}

/// fsync an existing strand file where it lies: the durability half of an
/// unsynced append ([`StrandFile::append_unsynced`]), for a caller that
/// wants it off its own thread. `sync_data` flushes every unsynced byte of
/// the file, so appends made since the caller's ride along.
pub fn sync_strand(path: &Path) -> std::io::Result<()> {
    let file = OpenOptions::new().append(true).open(store_path(path))?;
    file.sync_data()
}

/// One record as a newline-terminated JSONL line.
fn jsonl_line(record: &Record) -> std::io::Result<Vec<u8>> {
    let mut line = serde_json::to_vec(record)
        .map_err(|e| std::io::Error::other(format!("record serialize: {e}")))?;
    line.push(b'\n');
    Ok(line)
}

/// Heal an unterminated trailing line so the next append lands after a clean
/// record boundary instead of gluing onto the tail. If the trailing bytes
/// already parse as a valid JSON [`Record`], append `\n` to preserve it
/// (matching [`read`]); otherwise truncate the torn fragment away.
/// Files ending in `\n` are left untouched.
fn heal_torn_tail(file: &mut File) -> std::io::Result<()> {
    let len = file.metadata()?.len();
    if len == 0 {
        return Ok(());
    }
    let mut last = [0u8; 1];
    file.seek(SeekFrom::Start(len - 1))?;
    file.read_exact(&mut last)?;
    if last[0] == b'\n' {
        return Ok(());
    }
    // scan back for the last record boundary; the window grows until it
    // finds one or the file is exhausted (entirely one torn line → 0)
    let mut buf = vec![0u8; 64 * 1024];
    let mut unscanned = len;
    let mut cut = 0u64;
    while unscanned > 0 {
        let chunk = unscanned.min(buf.len() as u64) as usize;
        let start = unscanned - chunk as u64;
        file.seek(SeekFrom::Start(start))?;
        file.read_exact(&mut buf[..chunk])?;
        if let Some(pos) = buf[..chunk].iter().rposition(|&b| b == b'\n') {
            cut = start + pos as u64 + 1;
            break;
        }
        unscanned = start;
    }
    let tail_len = len - cut;
    if tail_len <= MAX_LINE_BYTES as u64 {
        let mut tail = vec![0u8; tail_len as usize];
        file.seek(SeekFrom::Start(cut))?;
        file.read_exact(&mut tail)?;
        if let Ok(text) = std::str::from_utf8(&tail)
            && !text.trim().is_empty()
            && serde_json::from_str::<Record>(text).is_ok()
        {
            file.seek(SeekFrom::End(0))?;
            file.write_all(b"\n")?;
            file.sync_data()?;
            return Ok(());
        }
    }
    file.set_len(cut)?;
    file.seek(SeekFrom::End(0))?;
    Ok(())
}

/// Summary of a strand for pickers.
#[derive(Debug, Clone, PartialEq)]
pub struct StrandSummary {
    /// File path.
    pub path: PathBuf,
    /// Strand id.
    pub id: String,
    /// Creation timestamp.
    pub ts: String,
    /// Stored title, first user message (truncated), or "(empty)".
    pub title: String,
    /// Message count.
    pub messages: usize,
    /// Summed cost in USD across the strand's Usage records.
    pub cost: f64,
    /// Parent strand id when this strand is a fork.
    pub parent: Option<String>,
    /// Memorable name (last `Name` record wins); `ka --session <name>`
    /// resolves on it before title matching.
    pub name: Option<String>,
    /// Summed tokens (input + output + cache reads/writes) across the
    /// strand's Usage records; 0 for strands without usage accounting.
    pub tokens: u64,
    /// Whether the session is pinned: the state carried by the LAST
    /// `x.ka.pin` record wins (see [`set_pinned`]). Pickers star/sort
    /// pinned sessions first.
    pub pinned: bool,
    /// The most recent recap text (last `x.ka.recap` record wins, see
    /// [`append_recap`]); `None` until the first recap. Surfaces in
    /// session columns and search.
    pub recap: Option<String>,
}

/// List strands for a working directory, newest first. Scans cheaply:
/// full parse for the header line only, `"record":…` prefix tests for
/// counting/summing, and one partial probe for the title — no
/// per-record deserialization of calls/results.
/// Just the fields a summary needs off a message line.
#[derive(serde::Deserialize)]
struct TitleProbe {
    role: Option<Role>,
    content: Option<String>,
}

/// Just the fields a summary needs off a usage line.
#[derive(serde::Deserialize, Default)]
#[serde(default)]
struct UsageProbe {
    cost: f64,
    input: u64,
    output: u64,
    cache_read: u64,
    cache_write: u64,
}

/// Just the fields a summary needs off a namespaced custom line (the
/// engine-reserved `x.ka.*` session flags: pins, recaps). Payloads that
/// are not objects with these optional keys fail the probe harmlessly —
/// the record is simply not a pin or a recap.
#[derive(serde::Deserialize)]
struct CustomProbe {
    ns: String,
    data: CustomDataProbe,
}

/// The payload keys a summary reads off a custom record; both are
/// optional because the three namespaces carry different shapes.
#[derive(serde::Deserialize, Default)]
#[serde(default)]
struct CustomDataProbe {
    /// `x.ka.pin`: the session pin state.
    pinned: bool,
    /// `x.ka.recap`: the recap text.
    text: Option<String>,
}

const SUMMARIES_CACHE_FILE: &str = ".summaries-cache.json";
const SUMMARIES_CACHE_VERSION: u32 = 1;

#[derive(Serialize, Deserialize)]
struct SummariesCache {
    version: u32,
    entries: HashMap<String, CachedSummaryEntry>,
}

#[derive(Clone, Serialize, Deserialize)]
struct CachedSummaryEntry {
    len: u64,
    mtime_ns: u128,
    id: String,
    ts: String,
    title: String,
    messages: usize,
    cost: f64,
    parent: Option<String>,
    name: Option<String>,
    tokens: u64,
    pinned: bool,
    recap: Option<String>,
}

impl CachedSummaryEntry {
    fn from_summary(len: u64, mtime_ns: u128, s: &StrandSummary) -> Self {
        Self {
            len,
            mtime_ns,
            id: s.id.clone(),
            ts: s.ts.clone(),
            title: s.title.clone(),
            messages: s.messages,
            cost: s.cost,
            parent: s.parent.clone(),
            name: s.name.clone(),
            tokens: s.tokens,
            pinned: s.pinned,
            recap: s.recap.clone(),
        }
    }

    fn into_summary(self, path: PathBuf) -> StrandSummary {
        StrandSummary {
            path,
            id: self.id,
            ts: self.ts,
            title: self.title,
            messages: self.messages,
            cost: self.cost,
            parent: self.parent,
            name: self.name,
            tokens: self.tokens,
            pinned: self.pinned,
            recap: self.recap,
        }
    }
}

fn load_summaries_cache(dir: &Path) -> HashMap<String, CachedSummaryEntry> {
    let cache_path = store_path(&dir.join(SUMMARIES_CACHE_FILE));
    let Ok(bytes) = std::fs::read(&cache_path) else {
        return HashMap::new();
    };
    let Ok(parsed) = serde_json::from_slice::<SummariesCache>(&bytes) else {
        return HashMap::new();
    };
    if parsed.version != SUMMARIES_CACHE_VERSION {
        return HashMap::new();
    }
    parsed.entries
}

fn save_summaries_cache(dir: &Path, entries: HashMap<String, CachedSummaryEntry>) {
    let cache_path = store_path(&dir.join(SUMMARIES_CACHE_FILE));
    if entries.is_empty() {
        let _ = std::fs::remove_file(&cache_path);
        return;
    }
    let payload = SummariesCache {
        version: SUMMARIES_CACHE_VERSION,
        entries,
    };
    let Ok(bytes) = serde_json::to_vec(&payload) else {
        return;
    };
    let tmp_name = format!(
        "{SUMMARIES_CACHE_FILE}.tmp.{}.{}",
        std::process::id(),
        RECORD_COUNTER.fetch_add(1, Ordering::Relaxed)
    );
    let tmp_path = store_path(&dir.join(tmp_name));
    let written =
        std::fs::write(&tmp_path, &bytes).and_then(|()| std::fs::rename(&tmp_path, &cache_path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
}

/// Summarize every .jsonl strand under `dir`, newest first (shared by
/// [`list`] and [`list_archived`]). Uses a per-directory metadata cache
/// (`.summaries-cache.json`) keyed by filename, byte length, and mtime so
/// unchanged strands are not re-read from disk. A missing directory is an
/// empty listing, like `list` always treated fresh cwds.
fn summaries_in(dir: &Path) -> std::io::Result<Vec<StrandSummary>> {
    let mut summaries = Vec::new();
    let entries = match std::fs::read_dir(store_path(dir)) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(summaries),
        Err(e) => return Err(e),
    };
    let mut cache = load_summaries_cache(dir);
    let initial_cache_len = cache.len();
    let mut next_cache: HashMap<String, CachedSummaryEntry> = HashMap::new();
    let mut dirty = false;

    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().is_none_or(|e| e != "jsonl") {
            continue;
        }
        let file_name = entry.file_name().to_string_lossy().into_owned();
        let meta = entry.metadata().ok();
        let stat = meta.as_ref().and_then(|m| {
            let mtime_ns = m
                .modified()
                .ok()?
                .duration_since(UNIX_EPOCH)
                .ok()?
                .as_nanos();
            Some((m.len(), mtime_ns))
        });

        if let Some((len, mtime_ns)) = stat
            && let Some(cached) = cache.remove(&file_name)
        {
            if cached.len == len && cached.mtime_ns == mtime_ns {
                next_cache.insert(file_name, cached.clone());
                summaries.push(cached.into_summary(path));
                continue;
            }
            dirty = true;
        }

        if let Some(summary) = summarize(&path) {
            if let Some((len, mtime_ns)) = stat {
                next_cache.insert(
                    file_name,
                    CachedSummaryEntry::from_summary(len, mtime_ns, &summary),
                );
                dirty = true;
            }
            summaries.push(summary);
        }
    }

    if next_cache.len() != initial_cache_len {
        dirty = true;
    }
    if dirty {
        save_summaries_cache(dir, next_cache);
    }

    // ids embed millisecond timestamps (s{millis:x}), so they sort newer
    // first even when RFC 3339 timestamps tie at second granularity.
    summaries.sort_by(|a, b| b.id.cmp(&a.id));
    Ok(summaries)
}

/// List strands for a working directory, newest first. Scans cheaply:
/// full parse for the header line only, `"record":…` prefix tests for
/// counting/summing, and one partial probe for the title — no
/// per-record deserialization of calls/results.
pub fn list(cwd: &Path) -> std::io::Result<Vec<StrandSummary>> {
    summaries_in(&strand_dir(cwd))
}

/// The archived mirror of [`list`]: summaries for every strand filed
/// under `<data_dir>/strands-archived/<encoded-cwd>/` (by [`archive`]),
/// newest first. Tolerant by signature — a missing archive tree is an
/// empty vec (nothing archived yet), never an error.
pub fn list_archived(cwd: &Path) -> Vec<StrandSummary> {
    summaries_in(&archived_strand_dir(cwd)).unwrap_or_default()
}

/// Read the first line of `path`, capped at `MAX_LINE_BYTES`.
fn read_first_line(path: &Path) -> Option<String> {
    let file = File::open(store_path(path)).ok()?;
    let mut reader = BufReader::new(file);
    let mut buf = Vec::new();
    let bytes = reader
        .by_ref()
        .take((MAX_LINE_BYTES + 1) as u64)
        .read_until(b'\n', &mut buf)
        .ok()?;
    if bytes == 0 || (buf.len() > MAX_LINE_BYTES && buf.last() != Some(&b'\n')) {
        return None;
    }
    if buf.last() == Some(&b'\n') {
        buf.pop();
    }
    String::from_utf8(buf).ok()
}

/// One strand's header (first line only): `(id, ts, parent)`.
fn header_of(path: &Path) -> Option<(String, String, Option<String>)> {
    let first = read_first_line(path)?;
    let Ok(Record::Header { id, ts, parent, .. }) = serde_json::from_str(&first) else {
        return None;
    };
    Some((id.0, ts, parent))
}

/// Fully summarize one strand file (title/messages/cost/tokens) in a
/// single open + pass: the header comes off the first line and the
/// counters walk the same reader — no second open, no re-read prefix.
fn summarize(path: &Path) -> Option<StrandSummary> {
    let file = File::open(store_path(path)).ok()?;
    let mut reader = BufReader::new(file);
    let mut buf: Vec<u8> = Vec::new();
    let first = read_line_lossy(&mut reader, &mut buf)?;
    let (id, ts, parent) = match serde_json::from_str::<Record>(first) {
        Ok(Record::Header { id, ts, parent, .. }) => (id.0, ts, parent),
        _ => return None,
    };
    let mut title = String::new();
    let mut name: Option<String> = None;
    let mut messages = 0usize;
    let mut cost = 0.0f64;
    let mut tokens = 0u64;
    let mut pinned = false;
    let mut recap: Option<String> = None;
    while let Some(line) = read_line_lossy(&mut reader, &mut buf) {
        if line.starts_with("{\"record\":\"message\"") {
            messages += 1;
            if title.is_empty() {
                if let Ok(probe) = serde_json::from_str::<TitleProbe>(line) {
                    if probe.role == Some(Role::User) {
                        if let Some(content) = probe.content {
                            let first_line = content
                                .lines()
                                .next()
                                .unwrap_or("")
                                .chars()
                                .take(60)
                                .collect::<String>();
                            if !first_line.is_empty() {
                                title = first_line;
                            }
                        }
                    }
                }
            }
        } else if line.starts_with("{\"record\":\"title\"") {
            // stored title (forks): wins over the first-user-message probe
            if let Ok(Record::Title { title: t, .. }) = serde_json::from_str(line) {
                title = t;
            }
        } else if line.starts_with("{\"record\":\"name\"") {
            // memorable name: last one wins, purely an alias (content
            // stays the title's job)
            if let Ok(Record::Name { name: n, .. }) = serde_json::from_str(line) {
                name = Some(n);
            }
        } else if line.starts_with("{\"record\":\"custom\"") {
            // engine-reserved session flags (`x.ka.*`): the last pin
            // record decides the state, the last recap is the recap
            if let Ok(probe) = serde_json::from_str::<CustomProbe>(line) {
                match probe.ns.as_str() {
                    ns if ns == PIN_NS => pinned = probe.data.pinned,
                    ns if ns == RECAP_NS => recap = probe.data.text,
                    _ => {}
                }
            }
        } else if line.starts_with("{\"record\":\"usage\"") {
            if let Ok(probe) = serde_json::from_str::<UsageProbe>(line) {
                cost += probe.cost;
                tokens = tokens
                    .saturating_add(probe.input)
                    .saturating_add(probe.output)
                    .saturating_add(probe.cache_read)
                    .saturating_add(probe.cache_write);
            }
        }
    }
    if title.is_empty() {
        title = "(empty)".to_string();
    }
    Some(StrandSummary {
        path: path.to_path_buf(),
        id,
        ts,
        title,
        messages,
        cost,
        parent,
        name,
        tokens,
        pinned,
        recap,
    })
}

/// Read the next valid-UTF-8 `'\n'`-terminated line as `&str` into `buf`,
/// capping each line at `MAX_LINE_BYTES`. Invalid-UTF-8 or oversized lines
/// are skipped rather than aborting the scan of the rest of the file.
/// Returns `None` at EOF or on an I/O read error.
fn read_line_lossy<'a>(reader: &mut BufReader<File>, buf: &'a mut Vec<u8>) -> Option<&'a str> {
    let valid_len = loop {
        buf.clear();
        let bytes = reader
            .by_ref()
            .take((MAX_LINE_BYTES + 1) as u64)
            .read_until(b'\n', buf)
            .ok()?;
        if bytes == 0 {
            return None;
        }
        if buf.len() > MAX_LINE_BYTES && buf.last() != Some(&b'\n') {
            // Drain the remainder of this oversized line up to and including '\n'.
            loop {
                let avail = reader.fill_buf().ok()?;
                if avail.is_empty() {
                    return None;
                }
                if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
                    reader.consume(pos + 1);
                    break;
                }
                let n = avail.len();
                reader.consume(n);
            }
            continue;
        }
        let len = match buf.last() {
            Some(b'\n') => buf.len() - 1,
            _ => buf.len(),
        };
        if std::str::from_utf8(&buf[..len]).is_ok() {
            break len;
        }
        // Single invalid-UTF-8 line: skip and continue scanning.
    };
    std::str::from_utf8(&buf[..valid_len]).ok()
}

/// Every strand file under `cwd`'s strand dir, header-only (first line
/// each — cheap; ids sort newest-first like [`list`]).
fn headers(cwd: &Path) -> std::io::Result<Vec<(PathBuf, String)>> {
    let dir = strand_dir(cwd);
    let mut out = Vec::new();
    let entries = match std::fs::read_dir(store_path(&dir)) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(out),
        Err(e) => return Err(e),
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().is_none_or(|e| e != "jsonl") {
            continue;
        }
        if let Some((id, _, _)) = header_of(&path) {
            out.push((path, id));
        }
    }
    out.sort_by(|a, b| b.1.cmp(&a.1));
    Ok(out)
}

/// Most recent strand for a working directory. Header-only directory
/// scan; just the newest file is fully parsed.
pub fn latest(cwd: &Path) -> std::io::Result<Option<StrandSummary>> {
    Ok(headers(cwd)?
        .into_iter()
        .next()
        .and_then(|(path, _)| summarize(&path)))
}

/// Validate that `path` is an existing strand file (checking line 1's
/// header cheaply) and append `record` directly via [`StrandWriter`]
/// without deserializing the whole strand into memory.
fn append_to_existing_strand(path: &Path, record: &Record) -> std::io::Result<()> {
    if !path.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("no strand file at {}", path.display()),
        ));
    }
    if header_of(path).is_none() {
        return Err(std::io::Error::other(format!(
            "not a strand file (missing header record): {}",
            path.display()
        )));
    }
    let mut writer = StrandWriter::open(path)?;
    writer.append(record)
}

/// Append a [`Record::Title`] to the strand at `path`: replay and
/// [`list`] then report `title` as the display title, while every other
/// record — messages, the memorable [`Record::Name`] alias, settings —
/// stays untouched (the `ka session rename` contract). Errors when the
/// file is missing or is not a strand (no header record).
pub fn retitle(path: &Path, title: &str) -> std::io::Result<()> {
    append_to_existing_strand(
        path,
        &Record::Title {
            id: new_record_id(),
            title: title.to_string(),
        },
    )
}

/// Namespace of the session pin flag (`set_pinned`): the LAST record
/// in the strand decides. Engine-reserved `x.ka.*` prefix.
pub const PIN_NS: &str = "x.ka.pin";

/// Namespace of session recaps (`append_recap`): the LAST record is
/// the current recap. Engine-reserved `x.ka.*` prefix.
pub const RECAP_NS: &str = "x.ka.recap";

/// Namespace of post-rewind branch summaries
/// (`append_branch_summary`). Engine-reserved `x.ka.*` prefix.
pub const BRANCH_SUMMARY_NS: &str = "x.ka.branch_summary";

/// Namespace of tool-argument repair telemetry (`x.ka.tool_repair`).
/// Engine-reserved `x.ka.*` prefix.
pub const TOOL_REPAIR_NS: &str = "x.ka.tool_repair";

/// Namespace of post-edit verification evidence (`x.ka.verify_run`).
/// Engine-reserved `x.ka.*` prefix.
pub const VERIFY_RUN_NS: &str = "x.ka.verify_run";

/// Namespace of persisted auxiliary model API call records (`x.ka.aux_call`).
/// Engine-reserved `x.ka.*` prefix.
pub const AUX_CALL_NS: &str = "x.ka.aux_call";

/// Namespace of persisted todo-list snapshots (`x.ka.todos`):
/// engine-reserved `x.ka.*` prefix; the last snapshot wins on resume.
pub const TODOS_NS: &str = "x.ka.todos";

/// Namespace of prompt cache-break diagnostics (`x.ka.cache_break`): the
/// voice appends one whenever a request's system prompt or tool catalog
/// changed since the previous request on a caching dialect.
pub const CACHE_BREAK_NS: &str = "x.ka.cache_break";

/// Namespace of the replay companion of an assistant `Record::Message`
/// (`x.ka.reasoning`): the provider reasoning blocks (signed thinking,
/// encrypted reasoning items) the next request must send back verbatim.
/// Always follows the message it belongs to.
pub const REASONING_NS: &str = "x.ka.reasoning";

/// Namespace of the egress-taint marker (`x.ka.taint`): appended once a
/// session has read sensitive/secret material, replayed so a resumed or
/// rewound session stays tainted instead of silently clearing it.
/// Engine-reserved `x.ka.*` prefix.
pub const TAINT_NS: &str = "x.ka.taint";

/// Append one engine-namespaced custom record to the strand at `path`.
/// Shared by the session-flag appenders below; validation matches
/// [`retitle`] (a real file carrying a strand header).
fn append_custom(path: &Path, ns: &str, data: serde_json::Value) -> std::io::Result<()> {
    append_to_existing_strand(
        path,
        &Record::Custom {
            id: new_record_id(),
            ns: ns.to_string(),
            data,
        },
    )
}

/// Pin or unpin the session at `path` by appending a [`Record::Custom`]
/// under [`PIN_NS`] with payload `{"pinned": <bool>}`. The strand stays
/// append-only: pinning twice appends twice, and the LAST pin record
/// wins everywhere the state is read (replay, [`list`], [`latest`]).
/// Errors when the file is missing or is not a strand.
pub fn set_pinned(path: &Path, pinned: bool) -> std::io::Result<()> {
    append_custom(path, PIN_NS, serde_json::json!({ "pinned": pinned }))
}

/// Append a session recap (`x.ka.recap`, payload `{"text": <text>}`):
/// a short "where we left off" note the session columns and search
/// surface. [`StrandSummary::recap`] reports the most recent one.
/// Errors when the file is missing or is not a strand.
pub fn append_recap(path: &Path, text: &str) -> std::io::Result<()> {
    append_custom(path, RECAP_NS, serde_json::json!({ "text": text }))
}

/// Append a branch summary (`x.ka.branch_summary`, payload
/// `{"text": <text>}`) — the engine calls this after a rewind whose
/// retracted tail was not empty, so the abandoned branch stays
/// discoverable from the strand itself. Errors when the file is
/// missing or is not a strand.
pub fn append_branch_summary(path: &Path, text: &str) -> std::io::Result<()> {
    append_custom(path, BRANCH_SUMMARY_NS, serde_json::json!({ "text": text }))
}

/// Delete the strand at `path` and, in cascade, every sibling strand
/// whose header-declared `parent` chain reaches one of the doomed ids.
/// Returns the number of files removed, the original included. Sibling
/// headers are scanned first-line-only (one cheap read per .jsonl);
/// strands without a parent edge into the doomed set — even forked ones
/// whose parent is unrelated — survive. Refuses anything that is not a
/// `.jsonl` file with a strand header.
pub fn delete_cascade(path: &Path) -> std::io::Result<u32> {
    if !path.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("no strand file at {}", path.display()),
        ));
    }
    if path.extension().is_none_or(|e| e != "jsonl") {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "not a strand file (missing .jsonl extension): {}",
                path.display()
            ),
        ));
    }
    let Some((root_id, _, _)) = header_of(path) else {
        return Err(std::io::Error::other(format!(
            "not a strand file (missing header record): {}",
            path.display()
        )));
    };
    let dir = path.parent().ok_or_else(|| {
        std::io::Error::other(format!(
            "strand has no parent directory: {}",
            path.display()
        ))
    })?;
    // one first-line read per sibling .jsonl: id → (file, parent edge)
    let mut strand_of: HashMap<String, (PathBuf, Option<String>)> = HashMap::new();
    for entry in std::fs::read_dir(store_path(dir))?.flatten() {
        let sibling = entry.path();
        if sibling.extension().is_none_or(|e| e != "jsonl") {
            continue;
        }
        if let Some((id, _, parent)) = header_of(&sibling) {
            strand_of.insert(id, (sibling, parent));
        }
    }
    // grow the doomed set to its fixpoint: every strand whose parent
    // chain reaches the deleted root joins. The set only ever grows, so
    // parent-pointer cycles cannot loop the scan — a cycle elsewhere in
    // the dir stays disconnected and untouched.
    let mut doomed: HashSet<&str> = HashSet::new();
    doomed.insert(root_id.as_str());
    loop {
        let mut grew = false;
        for (id, (_, parent)) in &strand_of {
            if doomed.contains(id.as_str()) {
                continue;
            }
            if parent.as_deref().is_some_and(|p| doomed.contains(p)) {
                doomed.insert(id.as_str());
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    let mut removed = 0u32;
    for id in &doomed {
        if let Some((file, _)) = strand_of.get(*id) {
            std::fs::remove_file(store_path(file))?;
            removed += 1;
        }
    }
    Ok(removed)
}

/// Move the strand at `path` between the live store tree and the
/// archived tree: `archived = true` files it under
/// `<data_dir>/strands-archived/<encoded-cwd>/` (the store's own cwd
/// encoding, carried over from the file's strand dir), `false` restores
/// it to `<data_dir>/strands/<encoded-cwd>/`. Both directories are
/// created as needed and the new path is returned. [`list`]/[`latest`]
/// scan the live tree only, so an archived session drops out of resume
/// pickers until unarchived; [`list_archived`] sees it. Refuses
/// anything that is not a strand file with a header record.
pub fn archive(path: &Path, archived: bool) -> std::io::Result<PathBuf> {
    if !path.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("no strand file at {}", path.display()),
        ));
    }
    if header_of(path).is_none() {
        return Err(std::io::Error::other(format!(
            "not a strand file (missing header record): {}",
            path.display()
        )));
    }
    let key = path
        .parent()
        .and_then(|p| p.file_name())
        .ok_or_else(|| {
            std::io::Error::other(format!(
                "strand has no parent directory: {}",
                path.display()
            ))
        })?
        .to_owned();
    let name = path.file_name().ok_or_else(|| {
        std::io::Error::other(format!("strand has no file name: {}", path.display()))
    })?;
    let tree = if archived {
        "strands-archived"
    } else {
        "strands"
    };
    let dest_dir = data_dir().join(tree).join(&key);
    std::fs::create_dir_all(store_path(&dest_dir))?;
    let dest = dest_dir.join(name);
    std::fs::rename(store_path(path), store_path(&dest))?;
    Ok(dest)
}

/// What one [`gc`] pass found. Removed counts are identical between a
/// dry run and the real pass (the same items are counted; only the
/// deletion is skipped).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GcReport {
    /// Spill files removed (or counted, dry-run) under
    /// `<data_root>/spills/` because their mtime passed the threshold.
    pub spills_removed: u64,
    /// Snapshot directories removed (or counted, dry-run): orphaned
    /// ones — no strand left for their cwd — and those past the age
    /// threshold.
    pub snapshots_removed: u64,
    /// Empty strand directories removed (or counted, dry-run).
    pub empty_dirs_removed: u64,
    /// Total bytes of strand files older than the threshold. Reported
    /// only — `gc` never deletes strands; `ka session delete` does.
    pub strand_bytes_reported: u64,
    /// Live-session markers removed (or counted): sessions whose
    /// process is gone, unreadable markers, and the `.tmp` files of
    /// interrupted marker writes.
    pub live_markers_removed: u64,
    /// Rotated hit-counter logs (`metrics.jsonl.1`) removed (or
    /// counted) past the age threshold. The live `metrics.jsonl` is
    /// never touched.
    pub metrics_rotated_removed: u64,
    /// Files removed (or counted) under `mcp-cache/` past the age
    /// threshold, with the directories they emptied.
    pub mcp_cache_removed: u64,
}

/// A strand's header-declared creation cwd (first line only, like
/// [`header_of`]).
fn header_cwd(path: &Path) -> Option<String> {
    let first = read_first_line(path)?;
    let Ok(Record::Header { cwd, .. }) = serde_json::from_str(&first) else {
        return None;
    };
    Some(cwd)
}

/// The snapshot store's cwd encoding (the engine's
/// `hands/snapshots.rs::encode`): `-` plus the cwd with every `/`
/// flattened to `-`. Snapshot directory names are keyed by THIS lossy
/// encoding while strand directories use the injective [`encode_cwd`],
/// so orphan detection has to speak both.
fn encode_cwd_snapshots(cwd: &Path) -> String {
    format!("-{}", cwd.to_string_lossy().replace('/', "-"))
}

/// Read a directory's entries; a missing directory is empty (nothing
/// stored there yet), other read failures propagate.
fn dir_entries(dir: &Path) -> std::io::Result<Vec<std::fs::DirEntry>> {
    let entries = match std::fs::read_dir(store_path(dir)) {
        Ok(e) => e,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    Ok(entries.flatten().collect())
}

/// Whether `mtime` is strictly older than `threshold` before `now`
/// (future mtimes are never old). Mirrors the engine's spill sweep.
fn is_older(now: SystemTime, mtime: SystemTime, threshold: std::time::Duration) -> bool {
    now.duration_since(mtime).is_ok_and(|age| age > threshold)
}

/// Reclaim session storage under `data_root` (the strand store's
/// `data_dir()`): spill files, snapshot directories and empty strand
/// directories past `max_age_days` (or orphaned) are deleted — unless
/// `dry_run`, which counts the same items without touching them.
/// Strands themselves are NEVER deleted here: only the bytes of files
/// past the threshold are reported in `GcReport::strand_bytes_reported`;
/// `ka session delete` owns strand removal.
///
/// Areas: spill files (streamed outputs and `.done` markers) are swept
/// flat from every directory in `spills_roots` — the engine passes its
/// real spill store (`$XDG_STATE_HOME/ka/spills`, see ka-engine
/// `hands::spills_root`); the harness convention adds
/// `<data_dir>/spills/`. `<data_root>/snapshots/<cwd-key>/` holds the
/// per-cwd undo journals and blobs; `<data_root>/strands/` (and its
/// `strands-archived/` mirror) hold the strand files. A snapshot
/// directory is orphaned when neither strand tree has a strand left for
/// its cwd — matched across the snapshot store's legacy cwd encoding
/// ([`encode_cwd_snapshots`]) and the strand store's injective one.
/// `<data_root>/live/` holds `ka board`'s session markers (dead
/// sessions, unreadable markers, and interrupted-write `.tmp` files go
/// whatever their age), `<data_root>/metrics.jsonl.1` is the rotated
/// hit-counter log (age-based; the live `metrics.jsonl` stays), and
/// `<data_root>/mcp-cache/` is swept age-based, files first, then the
/// directories they emptied. The scan is tolerant of entries vanishing
/// mid-pass; deletion failures propagate.
pub fn gc(
    data_root: &Path,
    spills_roots: &[PathBuf],
    max_age_days: u64,
    dry_run: bool,
) -> std::io::Result<GcReport> {
    let threshold = std::time::Duration::from_secs(max_age_days.saturating_mul(24 * 60 * 60));
    let now = SystemTime::now();
    let mut report = GcReport::default();
    let strands = data_root.join("strands");
    let archived = data_root.join("strands-archived");

    // Single consolidated walk across live (`strands`) and archived
    // (`strands-archived`) trees:
    // - (c) remove empty strand directories (ignoring any leftover
    //       `.summaries-cache.json`),
    // - collect `live_keys` for snapshot orphan detection,
    // - (d) sum bytes of live strand files older than `threshold`.
    let mut live_keys: HashSet<String> = HashSet::new();
    for (tree, is_live_tree) in [(&strands, true), (&archived, false)] {
        for entry in dir_entries(tree)? {
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if !meta.is_dir() {
                continue;
            }
            let dir_path = entry.path();
            let children = dir_entries(&dir_path)?;
            let is_empty = children
                .iter()
                .all(|c| c.file_name().to_str() == Some(SUMMARIES_CACHE_FILE));
            if is_empty {
                report.empty_dirs_removed += 1;
                if !dry_run {
                    if !children.is_empty() {
                        let _ =
                            std::fs::remove_file(store_path(&dir_path.join(SUMMARIES_CACHE_FILE)));
                    }
                    std::fs::remove_dir(store_path(&dir_path))?;
                }
                continue;
            }

            let mut has_strand = false;
            for strand in children {
                let path = strand.path();
                if path.extension().is_none_or(|e| e != "jsonl") {
                    continue;
                }
                if is_live_tree
                    && let Ok(smeta) = strand.metadata()
                    && smeta
                        .modified()
                        .ok()
                        .is_some_and(|m| is_older(now, m, threshold))
                {
                    report.strand_bytes_reported += smeta.len();
                }
                let Some(cwd) = header_cwd(&path) else {
                    continue;
                };
                has_strand = true;
                let cwd = PathBuf::from(cwd);
                live_keys.insert(encode_cwd(&cwd));
                live_keys.insert(encode_cwd_legacy(&cwd));
                live_keys.insert(encode_cwd_snapshots(&cwd));
            }
            if has_strand {
                live_keys.insert(entry.file_name().to_string_lossy().into_owned());
            }
        }
    }

    // (b) snapshot dirs: orphaned (their cwd has no strands anywhere)
    // or past the age threshold go — journal and blobs together.
    for entry in dir_entries(&data_root.join("snapshots"))? {
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_dir() {
            continue;
        }
        let key = entry.file_name().to_string_lossy().into_owned();
        let aged = meta
            .modified()
            .ok()
            .is_some_and(|m| is_older(now, m, threshold));
        if live_keys.contains(&key) && !aged {
            continue;
        }
        report.snapshots_removed += 1;
        if !dry_run {
            std::fs::remove_dir_all(store_path(&entry.path()))?;
        }
    }

    // (a) spill files: age-based sweep, like the engine's startup one.
    // spills live wherever the caller says: the engine's real spill
    // store ($XDG_STATE_HOME/ka/spills, see ka-engine hands::spills_root)
    // plus any harness-written convention roots. All scan; the union
    // covers engine-written spills and harness-written ones.
    for spills_dir in spills_roots {
        for entry in dir_entries(spills_dir)? {
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            if meta
                .modified()
                .ok()
                .is_some_and(|m| is_older(now, m, threshold))
            {
                report.spills_removed += 1;
                if !dry_run {
                    std::fs::remove_file(store_path(&entry.path()))?;
                }
            }
        }
    }

    // (e) live markers: `ka board`'s `<data_root>/live/` — dead
    // sessions, unreadable markers, and the `.tmp` files of interrupted
    // marker writes (age-independent: the writer is gone).
    let (_, swept) = crate::presence::sweep(&data_root.join("live"), dry_run)?;
    report.live_markers_removed = (swept.markers_removed + swept.tmp_removed) as u64;

    // (f) the rotated hit-counter log past the threshold: the live
    // `metrics.jsonl` keeps every hit still inside `ka doctor`'s
    // lookback, so the demoted generation is pure history by then.
    let rotated = data_root.join("metrics.jsonl.1");
    if std::fs::metadata(&rotated)
        .ok()
        .and_then(|meta| meta.modified().ok())
        .is_some_and(|m| is_older(now, m, threshold))
    {
        report.metrics_rotated_removed = 1;
        if !dry_run {
            std::fs::remove_file(store_path(&rotated))?;
        }
    }

    // (g) `mcp-cache/`: whatever a cache left there past the threshold
    // goes, files first, then the directories they emptied.
    sweep_aged_tree(
        &data_root.join("mcp-cache"),
        now,
        threshold,
        dry_run,
        &mut report.mcp_cache_removed,
    )?;

    Ok(report)
}

/// Remove (or count) every regular file under `dir` older than
/// `threshold`, then every directory the sweep emptied. Tolerant of a
/// missing directory and of entries vanishing mid-pass.
fn sweep_aged_tree(
    dir: &Path,
    now: SystemTime,
    threshold: std::time::Duration,
    dry_run: bool,
    removed: &mut u64,
) -> std::io::Result<bool> {
    let entries = match dir_entries(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e),
    };
    let mut kept_any = false;
    for entry in entries {
        let path = store_path(&entry.path());
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() {
            // a subdirectory survives while anything inside it does
            match sweep_aged_tree(&path, now, threshold, dry_run, removed) {
                Ok(false) if !dry_run => {
                    let _ = std::fs::remove_dir(&path);
                }
                Ok(false) => {}
                Ok(true) => kept_any = true,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
            continue;
        }
        if meta
            .modified()
            .ok()
            .is_some_and(|m| is_older(now, m, threshold))
        {
            *removed += 1;
            if !dry_run {
                std::fs::remove_file(&path)?;
            }
        } else {
            kept_any = true;
        }
    }
    // whether anything (a kept file, or a kept subdirectory) remains
    Ok(kept_any)
}

/// Outcome of resolving a user-supplied session reference.
#[derive(Debug, Clone, PartialEq)]
pub enum IdMatch {
    /// No strand matched.
    None,
    /// Exactly one strand matched the prefix.
    Unique(StrandSummary),
    /// Several matched; the user must be more specific.
    Ambiguous(Vec<StrandSummary>),
}

/// Resolve a session reference: full id, id prefix, or an existing file
/// path. Ids embed their creation millis, so any prefix of the random
/// tail (or the whole id) works.
pub fn resolve_id(cwd: &Path, needle: &str) -> std::io::Result<IdMatch> {
    let needle = needle.trim();
    if needle.is_empty() {
        return Ok(IdMatch::None);
    }
    let path = Path::new(needle);
    if path.exists() {
        return Ok(IdMatch::Unique(StrandSummary {
            path: path.to_path_buf(),
            id: needle.to_string(),
            ts: String::new(),
            title: String::new(),
            messages: 0,
            cost: 0.0,
            tokens: 0,
            name: None,
            parent: None,
            pinned: false,
            recap: None,
        }));
    }
    let mut matches: Vec<StrandSummary> = strands_filter(cwd, needle)?;
    match matches.len() {
        0 => Ok(IdMatch::None),
        1 => Ok(IdMatch::Unique(matches.swap_remove(0))),
        _ => Ok(IdMatch::Ambiguous(matches)),
    }
}

fn strands_filter(cwd: &Path, needle: &str) -> std::io::Result<Vec<StrandSummary>> {
    // header-only scan (first line per file); full summaries are built
    // only for actual matches — a prefix resolve must not read every
    // byte of every strand
    Ok(headers(cwd)?
        .into_iter()
        .filter(|(_, id)| {
            id.starts_with(needle)
                || id
                    .split_once('-')
                    .is_some_and(|(_, tail)| tail.starts_with(needle))
        })
        .filter_map(|(path, _)| summarize(&path))
        .collect())
}

/// Resolve a session reference by its memorable name: exact match
/// first (newest strand wins on collisions), then a unique name
/// prefix. Callers try this after [`resolve_id`] and before any
/// title-substring matching.
pub fn resolve_name(cwd: &Path, needle: &str) -> std::io::Result<IdMatch> {
    let needle = needle.trim();
    if needle.is_empty() {
        return Ok(IdMatch::None);
    }
    let named: Vec<StrandSummary> = list(cwd)?
        .into_iter()
        .filter(|s| s.name.as_deref().is_some_and(|n| !n.is_empty()))
        .collect();
    // exact: newest wins (list is newest-first)
    if let Some(exact) = named.iter().find(|s| s.name.as_deref() == Some(needle)) {
        return Ok(IdMatch::Unique(exact.clone()));
    }
    let mut prefix: Vec<StrandSummary> = named
        .into_iter()
        .filter(|s| s.name.as_deref().is_some_and(|n| n.starts_with(needle)))
        .collect();
    match prefix.len() {
        0 => Ok(IdMatch::None),
        1 => Ok(IdMatch::Unique(prefix.swap_remove(0))),
        _ => Ok(IdMatch::Ambiguous(prefix)),
    }
}

impl IdMatch {
    /// The matched summary (None/Ambiguous → None).
    pub fn into_summary(self) -> Option<StrandSummary> {
        match self {
            IdMatch::Unique(s) => Some(s),
            _ => None,
        }
    }
}

/// The display title for a strand's records: the last stored [`Record::Title`]
/// when present, else the first user message (truncated), else
/// `"(empty)"`. Shared by [`list`] and the engine's fork path.
pub fn title_of(records: &[Record]) -> String {
    let mut title = String::new();
    for record in records {
        match record {
            Record::Title { title: t, .. } => title = t.clone(),
            Record::Message {
                role: Role::User,
                content,
                ..
            } if title.is_empty() => {
                let first_line = content
                    .lines()
                    .next()
                    .unwrap_or("")
                    .chars()
                    .take(60)
                    .collect::<String>();
                if !first_line.is_empty() {
                    title = first_line;
                }
            }
            _ => {}
        }
    }
    if title.is_empty() {
        "(empty)".to_string()
    } else {
        title
    }
}

/// Current time as RFC 3339 UTC (shared by strand headers and
/// checkpoint labels).
pub fn now_rfc3339() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // days→date civil algorithm (Howard Hinnant) compressed
    let days = secs / 86_400;
    let rem = secs % 86_400;
    let (h, m, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mth = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if mth <= 2 { y + 1 } else { y };
    format!("{y:04}-{mth:02}-{d:02}T{h:02}:{m:02}:{s:02}Z")
}

/// Read every record from a strand file. Malformed lines fail with the
/// offending line number; a missing file is an empty vec (fresh strand).
/// An UNterminated final line (a torn append — including one that cuts
/// a multibyte UTF-8 character) is skipped so the session stays
/// resumable; a `\n`-terminated malformed line is real corruption and
/// errors, wherever it sits.
pub fn read(path: &Path) -> std::io::Result<Vec<Record>> {
    let file = match File::open(store_path(path)) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut out = Vec::new();
    let mut reader = BufReader::new(file);
    let mut buf: Vec<u8> = Vec::new();
    let mut idx = 0usize;
    loop {
        buf.clear();
        let bytes = reader
            .by_ref()
            .take((MAX_LINE_BYTES + 1) as u64)
            .read_until(b'\n', &mut buf)?;
        if bytes == 0 {
            break;
        }
        idx += 1;
        if buf.len() > MAX_LINE_BYTES && buf.last() != Some(&b'\n') {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "{}:{}: record exceeds {} byte limit",
                    path.display(),
                    idx,
                    MAX_LINE_BYTES
                ),
            ));
        }
        // an unterminated chunk is necessarily the file's last: a torn
        // append. Everything else carries its newline.
        let terminated = buf.last() == Some(&b'\n');
        let line: &str = match std::str::from_utf8(if terminated {
            &buf[..buf.len() - 1]
        } else {
            &buf[..]
        }) {
            Ok(line) => line,
            // a multibyte char cut mid-encode in the torn tail is the
            // same crash class as an ASCII torn tail — skip it. A
            // terminated invalid-UTF-8 line is real corruption.
            Err(e) => {
                if !terminated {
                    break;
                }
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("{}:{}: malformed record: {e}", path.display(), idx),
                ));
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        let record: Record = match serde_json::from_str(line) {
            Ok(r) => r,
            Err(e) => {
                // a torn FINAL line (crash mid-append) must not make
                // the whole session unresumable — skip it. A
                // newline-TERMINATED malformed line cannot come from a
                // torn append (serialized records carry exactly one
                // trailing newline), so it stays a hard error.
                if !terminated {
                    break;
                }
                return Err(std::io::Error::other(format!(
                    "{}:{}: malformed record: {e}",
                    path.display(),
                    idx
                )));
            }
        };
        out.push(record);
    }
    Ok(out)
}

/// Resolve a SES-09 [`Record::ContextEdit`] target against the live
/// window's message ids: the LAST match scanning backwards from the
/// window tip (ids are unique in practice; a duplicate resolves to the
/// copy closest to the tip). `None` when the target is not in the
/// window — already retracted by a Rewind/Boundary/Digest, or unknown —
/// and the edit is silently ignored, like the engine's unknown rewind
/// anchor rule. The single resolution rule every fold shares (this
/// crate's [`context_window`] and the engine's `history_from_records`).
pub fn resolve_context_edit(ids: &[RecordId], target: &RecordId) -> Option<usize> {
    ids.iter().rposition(|i| i == target)
}

/// The live context window of a record slice: the message records a
/// resumed session puts back in front of the model, in order, after
/// replay applies the view records. Shared fold core with the engine's
/// `history_from_records` (`window_slots` carries the same retract and
/// edit rules over record indices). Edits surface as the message's
/// content; the slice itself is never mutated.
///
/// Replay semantics (strictly positional — each record folds onto the
/// window as it is at that point in the stream):
/// - [`Record::Message`] joins the window.
/// - [`Record::Digest`] empties it (the summary carries the past) and
///   [`Record::Boundary`] empties it (rewind-to-zero).
/// - [`Record::Rewind`] truncates after `kept_from`; an unknown anchor
///   empties the window (never keeps an abandoned tail logically live).
/// - [`Record::ContextEdit`] resolves its target with
///   [`resolve_context_edit`]: `Some(text)` replaces the message's
///   content from that point on, `None` removes it. An edit whose
///   target is out of the window is silently ignored, and a later
///   Rewind never retracts the edit RECORD — the edit simply stops
///   having an effect once its target leaves the window.
pub fn context_window(records: &[Record]) -> Vec<Record> {
    let (live, edited) = window_slots(records);
    live.into_iter()
        .map(|idx| {
            let mut record = records[idx].clone();
            if let (Record::Message { content, .. }, Some(text)) = (&mut record, edited.get(&idx)) {
                *content = text.clone();
            }
            record
        })
        .collect()
}

/// Fold core behind [`context_window`]: the surviving message record
/// indices in window order plus their content overrides (record index →
/// replacement text), so callers that only need positions or one lookup
/// (e.g. [`StrandFile::pending_user_prompt`]) skip cloning messages.
fn window_slots(records: &[Record]) -> (Vec<usize>, HashMap<usize, String>) {
    let mut live: Vec<usize> = Vec::new();
    let mut ids: Vec<RecordId> = Vec::new();
    let mut edited: HashMap<usize, String> = HashMap::new();
    for (idx, record) in records.iter().enumerate() {
        match record {
            Record::Message { id, .. } => {
                live.push(idx);
                ids.push(id.clone());
            }
            Record::Digest { .. } | Record::Boundary { .. } => {
                live.clear();
                ids.clear();
                edited.clear();
            }
            Record::Rewind { kept_from, .. } => match ids.iter().position(|i| i == kept_from) {
                Some(pos) => {
                    live.truncate(pos + 1);
                    ids.truncate(pos + 1);
                }
                None => {
                    live.clear();
                    ids.clear();
                    edited.clear();
                }
            },
            Record::ContextEdit {
                target,
                new_content,
                ..
            } => {
                if let Some(pos) = resolve_context_edit(&ids, target) {
                    let idx = live[pos];
                    match new_content {
                        Some(text) => {
                            edited.insert(idx, text.clone());
                        }
                        None => {
                            live.remove(pos);
                            ids.remove(pos);
                            edited.remove(&idx);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    (live, edited)
}

/// Render records as markdown — the exact shape the CLI's `ka export`
/// writes to a file or stdout (shared with the TUI's `/export`).
pub fn render_markdown(records: &[Record]) -> String {
    let mut md = String::from("# ka session\n\n");
    for r in records {
        match r {
            Record::Header { id, ts, .. } => {
                md.push_str(&format!("> strand `{}` at {}\n\n", id.0, ts));
            }
            Record::Message { role, content, .. } => {
                let who = match role {
                    Role::User => "**you**",
                    Role::Tool => "*tool*",
                    _ => "**ka**",
                };
                if !content.trim().is_empty() {
                    md.push_str(&format!("### {who}\n\n{}\n\n", content.trim()));
                }
            }
            Record::Digest { summary, .. } => {
                md.push_str(&format!("### *digest*\n\n> {}\n\n", summary.trim()));
            }
            Record::Rewind { .. } => md.push_str("### *rewound*\n\n"),
            _ => {}
        }
    }
    md
}

/// Render a strand export as a self-contained HTML page: the markdown
/// rides in an inert escaped island and a vendored renderer turns it
/// into DOM offline — no dependencies. Shared by the CLI's
/// `ka export --html` and the TUI's `/export --html`.
pub fn render_html(title: &str, markdown: &str) -> String {
    const TEMPLATE: &str = include_str!("export_template.html");
    let esc = |s: &str| {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    };
    TEMPLATE
        .replace("__KA_TITLE__", &esc(title))
        .replace("__KA_MARKDOWN__", &esc(markdown))
}

/// Render the strand's live chain as canonical JSONL: one line per
/// record, the exact serde shape the on-disk file carries, so
/// re-parsing the render with [`read`] replays the same records,
/// settings, listing counters, and tip. Every record from the header
/// through the current tip rides along in file order — surviving lines
/// are the file's own, never reordered or re-shaped — except the
/// conversation siblings a rewind retracted: a [`Record::Rewind`] drops
/// the messages recorded after its `kept_from` (an unknown anchor —
/// e.g. one behind a digest, which clears anchor ids exactly like the
/// engine's replay — drops every message so far, never keeping an
/// abandoned tail logically live), and a [`Record::Boundary`]
/// (rewind-to-zero) drops the messages before it. The markers and every
/// non-conversation record (changes, usage, titles, names) stay in
/// place: replay and [`list`] fold/sum them identically from the render
/// as from the file, so a strand that is already a file renders
/// semantically equivalent to its content up to the tip. Shared by the
/// CLI/TUI JSONL export, like [`render_markdown`].
pub fn render_jsonl(records: &[Record]) -> std::io::Result<String> {
    // The live chain in file order, plus the chain slots of messages a
    // rewind/boundary retracted (filled during the walk).
    let mut chain: Vec<&Record> = Vec::with_capacity(records.len());
    // Every chain message so far: (record id, slot in `chain`) — the
    // anchors a Rewind can name (`kept_from` can name any message
    // record, Tool/empty-content included). Cleared by Digest exactly
    // like the engine's replay clears its id list, so anchors behind a
    // digest miss and fall to the unknown-anchor rule.
    let mut msg_anchors: Vec<(&RecordId, usize)> = Vec::new();
    let mut retracted: Vec<usize> = Vec::new();
    for record in records {
        match record {
            Record::Message { id, .. } => {
                msg_anchors.push((id, chain.len()));
                chain.push(record);
            }
            Record::Digest { .. } => {
                // everything before rides in the summary; anchors behind
                // it must miss (engine parity) — but the lines stay: the
                // file keeps them and the fold clears them anyway.
                msg_anchors.clear();
                chain.push(record);
            }
            Record::Rewind { kept_from, .. } => {
                match msg_anchors.iter().position(|(id, _)| *id == kept_from) {
                    // the abandoned branch: the messages after the kept
                    // anchor are the tip's siblings, not its ancestors
                    Some(pos) => {
                        retracted.extend(msg_anchors[pos + 1..].iter().map(|(_, slot)| *slot));
                        msg_anchors.truncate(pos + 1);
                    }
                    // unknown anchor: drop everything replayable — never
                    // keep the abandoned tail logically live
                    None => {
                        retracted.extend(msg_anchors.iter().map(|(_, slot)| *slot));
                        msg_anchors.clear();
                    }
                }
                chain.push(record);
            }
            Record::Boundary { .. } => {
                // rewind-to-zero: no message survives it
                retracted.extend(msg_anchors.iter().map(|(_, slot)| *slot));
                msg_anchors.clear();
                chain.push(record);
            }
            _ => chain.push(record),
        }
    }
    let mut dead = vec![false; chain.len()];
    for slot in retracted {
        dead[slot] = true;
    }
    let mut out = String::new();
    for (slot, record) in chain.iter().enumerate() {
        if dead[slot] {
            continue;
        }
        let mut line = serde_json::to_string(record)
            .map_err(|e| std::io::Error::other(format!("record serialize: {e}")))?;
        line.push('\n');
        out.push_str(&line);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn windows_cwd_keys_are_flat_and_legal() {
        // `C:\Users\x\proj` must not survive as `-C:\Users\x\proj`: the
        // backslashes would nest components under strands/ and `-C:` is
        // an illegal NTFS name (colon), so persistence would fail with
        // os error 123 on every append.
        assert_eq!(
            sanitize_windows_key("C:\\Users\\x\\proj".to_string()),
            "C--Users-x-proj"
        );
        // Unix encodings are untouched by the Windows branch.
        assert_eq!(
            sanitize_windows_key("/home/u/proj".to_string()),
            "/home/u/proj"
        );
    }

    #[test]
    fn data_base_orders_by_platform() {
        let (xdg, home, local) = (
            Some("/xdg".to_string()),
            Some("/home/u".to_string()),
            Some("C:\\Users\\u\\AppData\\Local".to_string()),
        );
        // Unix: XDG > HOME > temp (historical behavior, unchanged).
        assert_eq!(
            data_base(xdg.as_deref(), home.as_deref(), local.as_deref(), false),
            PathBuf::from("/xdg")
        );
        assert_eq!(
            data_base(None, home.as_deref(), local.as_deref(), false),
            PathBuf::from("/home/u/.local/share")
        );
        // Windows: LOCALAPPDATA first — shell-independent (Git Bash sets
        // HOME, PowerShell does not; the store must not move between
        // them) — then HOME, then temp.
        assert_eq!(
            data_base(xdg.as_deref(), home.as_deref(), local.as_deref(), true),
            PathBuf::from("C:\\Users\\u\\AppData\\Local")
        );
        assert_eq!(
            data_base(None, home.as_deref(), None, true),
            PathBuf::from("/home/u/.local/share")
        );
        assert_eq!(data_base(None, None, None, true), std::env::temp_dir());
    }

    fn temp_data(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("ka-strand3-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        DATA_DIR_OVERRIDE.with(|d| *d.borrow_mut() = Some(dir.clone()));
        dir
    }

    #[test]
    fn strandfile_roundtrip_with_tools_and_settings() {
        let data = temp_data("roundtrip");
        let cwd = PathBuf::from("/tmp/proj");
        let mut strand = StrandFile::create(
            &cwd,
            Some(RepoSnapshot {
                branch: "main".into(),
                dirty: vec!["x".into()],
            }),
        )
        .unwrap();
        strand
            .append(Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::User,
                content: "go".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            })
            .unwrap();
        strand
            .append(Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::Assistant,
                content: "working".into(),
                calls: vec![StoredCall {
                    id: "c1".into(),
                    tool: "read".into(),
                    arguments: serde_json::json!({"path": "x"}),
                }],
                results: Vec::new(),
                thinking: None,
            })
            .unwrap();
        strand
            .append(Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::Tool,
                content: String::new(),
                calls: Vec::new(),
                results: vec![StoredResult {
                    images: Vec::new(),
                    call_id: "c1".into(),
                    content: "file body".into(),
                    is_error: false,
                }],
                thinking: None,
            })
            .unwrap();
        strand
            .append(Record::Change {
                id: new_record_id(),
                model: Some("openai/gpt-5.1@high".into()),
                effort: Some(Effort::High),
                mode: Some(Mode::Allow),
                features: None,
                sandbox: None,
            })
            .unwrap();

        let reopened = StrandFile::open(strand.path().unwrap()).unwrap();
        assert_eq!(reopened.records().len(), 5);
        let settings = reopened.settings();
        assert_eq!(settings.model.as_deref(), Some("openai/gpt-5.1@high"));
        assert_eq!(settings.mode, Some(Mode::Allow));
        assert!(!settings.dangling);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn feature_toggles_replay_as_snapshots() {
        let data = temp_data("features");
        let mut strand = StrandFile::create(&PathBuf::from("/tmp/proj"), None).unwrap();
        // first snapshot disables two specs
        strand
            .append(Record::Change {
                id: new_record_id(),
                model: None,
                effort: None,
                mode: None,
                features: Some(vec!["agents".into(), "mcp:github".into()]),
                sandbox: Some("fs".into()),
            })
            .unwrap();
        // a model change in between must not touch the toggle set
        strand
            .append(Record::Change {
                id: new_record_id(),
                model: Some("zai/glm-5.3".into()),
                effort: None,
                mode: None,
                features: None,
                sandbox: None,
            })
            .unwrap();
        // second snapshot replaces the whole set
        strand
            .append(Record::Change {
                id: new_record_id(),
                model: None,
                effort: None,
                mode: None,
                features: Some(vec!["tool:bash".into()]),
                sandbox: None,
            })
            .unwrap();
        let settings = StrandFile::open(strand.path().unwrap())
            .unwrap()
            .into_settings();
        assert_eq!(settings.features, Some(vec!["tool:bash".to_string()]));
        assert_eq!(settings.sandbox.as_deref(), Some("fs"));
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn legacy_change_lines_still_decode() {
        // strands recorded before the additive fields existed
        let data = temp_data("legacy-change");
        let dir = store_path(&strand_dir(&PathBuf::from("/tmp/legacy")));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("20260101T000000_s.jsonl");
        std::fs::write(
            &path,
            concat!(
                r#"{"record":"header","id":"s","ts":"2026-01-01T00:00:00Z","cwd":"/tmp","#,
                r#""version":1}"#,
                "\n",
                r#"{"record":"change","id":"r1","model":"m","effort":"high","mode":"free"}"#,
                "\n",
            ),
        )
        .unwrap();
        let settings = StrandFile::open(&path).unwrap().into_settings();
        assert_eq!(settings.model.as_deref(), Some("m"));
        assert_eq!(settings.features, None);
        assert_eq!(settings.sandbox, None);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn dangling_turn_detected_and_synthesized() {
        let data = temp_data("dangling");
        let cwd = PathBuf::from("/tmp/proj2");
        let mut strand = StrandFile::create(&cwd, None).unwrap();
        strand
            .append(Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::User,
                content: "hello?".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            })
            .unwrap();
        assert!(
            StrandFile::open(strand.path().unwrap())
                .unwrap()
                .settings()
                .dangling
        );

        let mut resumed = StrandFile::open(strand.path().unwrap()).unwrap();
        assert!(resumed.synthesize_aborted().unwrap());
        let clean = StrandFile::open(strand.path().unwrap()).unwrap();
        assert!(!clean.settings().dangling);
        match clean.records().last() {
            Some(Record::Message { content, .. }) => assert_eq!(content, "(turn interrupted)"),
            other => panic!("expected synthesized message, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn listing_newest_first_with_titles() {
        let data = temp_data("listing");
        let cwd = PathBuf::from("/tmp/proj3");
        for prompt in ["first session query", "second session query"] {
            let mut strand = StrandFile::create(&cwd, None).unwrap();
            strand
                .append(Record::Message {
                    images: Vec::new(),
                    id: new_record_id(),
                    role: Role::User,
                    content: prompt.into(),
                    calls: Vec::new(),
                    results: Vec::new(),
                    thinking: None,
                })
                .unwrap();
        }
        let listed = list(&cwd).unwrap();
        assert_eq!(listed.len(), 2);
        assert!(listed[0].title.contains("second"), "{}", listed[0].title);
        assert!(listed[0].messages >= 1);
        assert!(latest(&cwd).unwrap().is_some());
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn fresh_strand_materializes_on_first_append() {
        let data = temp_data("lazy");
        let cwd = PathBuf::from("/tmp/proj-lazy");
        let mut strand = StrandFile::create(&cwd, None).unwrap();
        assert!(strand.path().is_none(), "no file before the first message");
        strand
            .append(Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::User,
                content: "first message".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            })
            .unwrap();
        let path = strand.path().expect("materialized").to_path_buf();
        assert!(path.exists());
        let records = read(&path).unwrap();
        assert!(matches!(records[0], Record::Header { .. }));
        assert_eq!(records.len(), 2, "header + first message");
        let _ = std::fs::remove_dir_all(&data);
    }

    /// A batch is one visit to the file: its records land as
    /// consecutive lines in arrival order and read back whole, and the
    /// byte ceiling still stops it record by record, keeping the
    /// records past the ceiling in memory, in order.
    #[test]
    fn appended_batch_lands_in_order_and_meets_the_ceiling_per_record() {
        let data = temp_data("batch");
        let cwd = PathBuf::from("/tmp/proj-batch");
        let message = |content: &str| Record::Message {
            images: Vec::new(),
            id: new_record_id(),
            role: Role::User,
            content: content.into(),
            calls: Vec::new(),
            results: Vec::new(),
            thinking: None,
        };
        fn contents(records: &[Record]) -> Vec<&str> {
            records
                .iter()
                .filter_map(|r| match r {
                    Record::Message { content, .. } => Some(content.as_str()),
                    _ => None,
                })
                .collect()
        }
        let mut strand = StrandFile::create(&cwd, None).unwrap();
        strand
            .append_all([message("one"), message("two"), message("three")])
            .unwrap();
        let path = strand.path().expect("materialized").to_path_buf();
        let on_disk = read(&path).unwrap();
        assert_eq!(contents(&on_disk), ["one", "two", "three"]);
        assert_eq!(contents(strand.records()), ["one", "two", "three"]);

        // a ceiling the file has reached: the next batch stays in memory
        let size = std::fs::metadata(&path).unwrap().len();
        strand.set_max_bytes(Some(size));
        strand
            .append_all([message("four"), message("five")])
            .unwrap();
        assert_eq!(
            read(&path).unwrap().len(),
            4,
            "nothing past the ceiling is written"
        );
        assert_eq!(
            contents(strand.records()),
            ["one", "two", "three", "four", "five"],
            "every record is kept, in arrival order"
        );

        // a ceiling the batch crosses: the record under it is written, the rest stay in memory
        strand.set_max_bytes(Some(size + 10));
        strand
            .append_all([message("six"), message("seven")])
            .unwrap();
        assert_eq!(
            read(&path).unwrap().len(),
            5,
            "only the record under the ceiling lands"
        );
        assert_eq!(
            contents(strand.records()),
            ["one", "two", "three", "four", "five", "six", "seven"],
            "still in arrival order"
        );
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn listing_survives_a_corrupted_tail() {
        let data = temp_data("corrupt");
        let cwd = PathBuf::from("/tmp/proj-corrupt");
        let mut strand = StrandFile::create(&cwd, None).unwrap();
        strand
            .append(Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::User,
                content: "survives corruption".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            })
            .unwrap();
        let path = strand.path().unwrap().to_path_buf();
        // append garbage mid-file (simulates a torn write)
        let mut writer = StrandWriter::open(&path).unwrap();
        writer
            .append(&Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::Assistant,
                content: "fine".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            })
            .unwrap();
        drop(writer);
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .unwrap();
            f.write_all(b"{not json at all\n").unwrap();
        }
        let listed = list(&cwd).unwrap();
        assert_eq!(listed.len(), 1, "corrupted tail must not hide the strand");
        assert!(listed[0].title.contains("survives corruption"));
        assert!(listed[0].messages >= 2);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn read_skips_torn_final_line_but_errors_midfile() {
        let data = temp_data("torn");
        let cwd = PathBuf::from("/tmp/proj-torn");
        let mut strand = StrandFile::create(&cwd, None).unwrap();
        strand
            .append(Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::User,
                content: "kept".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            })
            .unwrap();
        let path = strand.path().unwrap().to_path_buf();
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .unwrap();
            f.write_all(b"{\"record\":\"mes").unwrap(); // torn final line
        }
        let records = read(&path).unwrap();
        assert!(records.len() >= 2, "torn tail skipped, session resumable");
        // mid-file garbage stays a hard error (real corruption)
        let mut mangled = std::fs::read_to_string(&path).unwrap();
        mangled.push_str("{\"record\":\"message\"}\n{\"record\":\"usage\"}\n");
        std::fs::write(&path, mangled).unwrap();
        assert!(read(&path).is_err(), "mid-file malformed record errors");
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn strand_ids_are_long_hashed_and_distinct() {
        let a = new_strand_id().0;
        let b = new_strand_id().0;
        assert_ne!(a, b);
        assert!(a.starts_with('s'));
        // s{millis:x}-{12 hex}
        let (head, tail) = a.split_once('-').unwrap();
        assert!(head.starts_with('s') && head.len() > 1, "{a}");
        assert_eq!(tail.len(), 12, "random tail is 12 hex chars: {a}");
        assert!(tail.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn resolve_id_matches_full_prefix_and_tail() {
        let data = temp_data("resolve");
        let cwd = PathBuf::from("/tmp/proj-resolve");
        let mut strands = Vec::new();
        for prompt in ["alpha session", "beta session"] {
            let mut s = StrandFile::create(&cwd, None).unwrap();
            s.append(Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::User,
                content: prompt.into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            })
            .unwrap();
            strands.push(s);
        }
        let listed = list(&cwd).unwrap();
        let target = &listed[1]; // oldest = "alpha"
        // full id
        match resolve_id(&cwd, &target.id).unwrap() {
            IdMatch::Unique(s) => assert_eq!(s.id, target.id),
            other => panic!("full id must resolve uniquely: {other:?}"),
        }
        // leading prefix (millis heads collide for same-ms sessions, so
        // include the tail start to pin one session)
        let head: String = target.id.chars().take(6).collect();
        match resolve_id(&cwd, &head).unwrap() {
            IdMatch::Ambiguous(cands) => assert_eq!(cands.len(), 2),
            other => panic!("same-millis head should be ambiguous: {other:?}"),
        }
        let (head_part, tail_part) = target.id.split_once('-').unwrap();
        let pinned = format!("{head_part}-{tail_part}");
        match resolve_id(&cwd, &pinned).unwrap() {
            IdMatch::Unique(s) => assert_eq!(s.id, target.id),
            other => panic!("full id must resolve: {other:?}"),
        }
        // random-tail prefix
        let tail = target.id.split_once('-').unwrap().1;
        let tail4: String = tail.chars().take(4).collect();
        match resolve_id(&cwd, &tail4).unwrap() {
            IdMatch::Unique(s) => assert_eq!(s.id, target.id),
            other => panic!("tail prefix must resolve: {other:?}"),
        }
        // garbage
        assert!(matches!(
            resolve_id(&cwd, "zz-nothing").unwrap(),
            IdMatch::None
        ));
        // empty
        assert!(matches!(resolve_id(&cwd, "  ").unwrap(), IdMatch::None));
        drop(strands);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn name_records_surface_in_summaries_and_resolve() {
        let data = temp_data("names");
        let cwd = PathBuf::from("/tmp/proj-names");
        let mut a = StrandFile::create(&cwd, None).unwrap();
        a.append(Record::Message {
            images: Vec::new(),
            id: new_record_id(),
            role: Role::User,
            content: "fix the pump".into(),
            calls: Vec::new(),
            results: Vec::new(),
            thinking: None,
        })
        .unwrap();
        a.append(Record::Name {
            id: new_record_id(),
            name: "pump".into(),
        })
        .unwrap();
        // a rename later in the file wins
        a.append(Record::Name {
            id: new_record_id(),
            name: "fox".into(),
        })
        .unwrap();
        let mut b = StrandFile::create(&cwd, None).unwrap();
        b.append(Record::Name {
            id: new_record_id(),
            name: "ferret".into(),
        })
        .unwrap();
        drop((a, b));
        // summaries carry the LAST name; the title stays content
        let listed = list(&cwd).unwrap();
        let fox = listed
            .iter()
            .find(|s| s.name.as_deref() == Some("fox"))
            .expect("last name wins");
        assert_eq!(fox.title, "fix the pump", "name is an alias, not a title");
        // exact resolution
        match resolve_name(&cwd, "fox").unwrap() {
            IdMatch::Unique(s) => assert_eq!(s.id, fox.id),
            other => panic!("exact name must resolve: {other:?}"),
        }
        // unique prefix resolution
        match resolve_name(&cwd, "fer").unwrap() {
            IdMatch::Unique(s) => assert_eq!(s.name.as_deref(), Some("ferret")),
            other => panic!("name prefix must resolve: {other:?}"),
        }
        // shared prefix of "fox"/"ferret" is ambiguous
        assert!(matches!(
            resolve_name(&cwd, "f").unwrap(),
            IdMatch::Ambiguous(_)
        ));
        // unknown and empty
        assert!(matches!(
            resolve_name(&cwd, "badger").unwrap(),
            IdMatch::None
        ));
        assert!(matches!(resolve_name(&cwd, "  ").unwrap(), IdMatch::None));
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn duplicate_exact_names_resolve_newest() {
        let data = temp_data("names-dup");
        let cwd = PathBuf::from("/tmp/proj-names-dup");
        for _ in 0..2 {
            let mut s = StrandFile::create(&cwd, None).unwrap();
            s.append(Record::Name {
                id: new_record_id(),
                name: "twin".into(),
            })
            .unwrap();
        }
        // list() is newest-first, so exact matches resolve the newest
        let listed = list(&cwd).unwrap();
        assert_eq!(listed.len(), 2);
        let newest = listed.first().unwrap();
        match resolve_name(&cwd, "twin").unwrap() {
            IdMatch::Unique(s) => assert_eq!(s.id, newest.id),
            other => panic!("exact duplicate name must resolve newest: {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn ids_are_fresh_and_sortableish() {
        let a = new_record_id();
        let b = new_record_id();
        assert_ne!(a, b);
        assert!(a.0.starts_with('r'));
        assert!(new_strand_id().0.starts_with('s'));
    }

    #[test]
    fn render_markdown_roundtrips_the_export_shape() {
        let records = vec![
            Record::Header {
                id: StrandId("s1".into()),
                ts: "2026-09-02T10:00:00Z".into(),
                cwd: "/tmp/proj".into(),
                version: 1,
                repo: None,
                parent: None,
            },
            Record::Message {
                id: new_record_id(),
                images: Vec::new(),
                role: Role::User,
                content: "hi\n there".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            },
            Record::Message {
                id: new_record_id(),
                images: Vec::new(),
                role: Role::Assistant,
                content: "**bold**".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            },
            Record::Digest {
                id: new_record_id(),
                summary: "compacted".into(),
                kept_from: new_record_id(),
            },
            Record::Message {
                id: new_record_id(),
                images: Vec::new(),
                role: Role::Tool,
                content: "  ".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            },
        ];
        let md = render_markdown(&records);
        assert!(md.starts_with("# ka session\n\n"));
        assert!(md.contains("> strand `s1` at 2026-09-02T10:00:00Z"));
        assert!(md.contains("### **you**\n\nhi\n there"));
        assert!(md.contains("### **ka**\n\n**bold**"));
        assert!(md.contains("### *digest*\n\n> compacted"));
        assert!(!md.contains("*tool*"), "blank tool content is skipped");
    }

    /// Mirror of the engine's replay fold (`history_from_records`): the
    /// conversation contents a strand replays with. Shared by the JSONL
    /// render tests to pin "re-parse reproduces the same state".
    fn fold_contents(records: &[Record]) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut ids: Vec<RecordId> = Vec::new();
        for r in records {
            match r {
                Record::Message { id, content, .. } => {
                    ids.push(id.clone());
                    out.push(content.clone());
                }
                Record::Digest { .. } | Record::Boundary { .. } => {
                    out.clear();
                    ids.clear();
                }
                Record::Rewind { kept_from, .. } => match ids.iter().position(|i| i == kept_from) {
                    Some(pos) => {
                        out.truncate(pos + 1);
                        ids.truncate(pos + 1);
                    }
                    None => {
                        out.clear();
                        ids.clear();
                    }
                },
                // SES-09: the same resolution rule as
                // `resolve_context_edit` — backwards scan, miss ignores.
                Record::ContextEdit {
                    target,
                    new_content,
                    ..
                } => {
                    if let Some(pos) = ids.iter().rposition(|i| i == target) {
                        match new_content {
                            Some(text) => out[pos] = text.clone(),
                            None => {
                                out.remove(pos);
                                ids.remove(pos);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// Short tag per record so re-parsed chains compare by order and
    /// identity without cloning constructors around.
    fn outline(r: &Record) -> String {
        match r {
            Record::Header { id, .. } => format!("header:{}", id.0),
            Record::Message { id, content, .. } => format!("message:{}:{content}", id.0),
            Record::Change { id, model, .. } => {
                format!("change:{}:{}", id.0, model.clone().unwrap_or_default())
            }
            Record::Rewind { id, kept_from } => format!("rewind:{}:{}", id.0, kept_from.0),
            Record::Usage { id, cost, .. } => format!("usage:{}:{cost}", id.0),
            Record::Boundary { id } => format!("boundary:{}", id.0),
            _ => format!("other:{}", r.id().map(|i| i.0.clone()).unwrap_or_default()),
        }
    }

    #[test]
    fn render_jsonl_renders_file_lines_and_reparses_the_tip() {
        let data = temp_data("jsonl-file");
        let cwd = PathBuf::from("/tmp/proj");
        let mut strand = StrandFile::create(&cwd, None).unwrap();
        // fork marker on the header, like fork_strand leaves behind
        strand.set_parent("s-origin");
        for record in [
            Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::User,
                content: "export me".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            },
            Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::Assistant,
                content: "rendered back".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            },
            Record::Change {
                id: new_record_id(),
                model: Some("ka-model-2".into()),
                effort: None,
                mode: None,
                features: None,
                sandbox: None,
            },
            Record::Title {
                id: new_record_id(),
                title: "export me (fork)".into(),
            },
        ] {
            strand.append(record).unwrap();
        }
        let path = strand.path().unwrap().to_path_buf();

        let rendered = render_jsonl(strand.records()).unwrap();

        // an opened strand renders byte-equivalent to its content up to
        // the tip: same record lines, same key order
        assert_eq!(rendered, std::fs::read_to_string(&path).unwrap());
        assert!(rendered.contains("\"parent\":\"s-origin\""), "{rendered}");

        // roundtrip: re-parse reproduces the same records and same tip
        let reparse = data.join("reparse.jsonl");
        std::fs::write(&reparse, &rendered).unwrap();
        let reparsed = read(&reparse).unwrap();
        assert_eq!(reparsed, strand.records());
        assert_eq!(reparsed.last(), strand.records().last());
        // and opening it replays the same settings state
        let reopened = StrandFile::open(&reparse).unwrap();
        assert_eq!(reopened.settings().model.as_deref(), Some("ka-model-2"));
        assert_eq!(reopened.records().last(), strand.records().last());
    }

    #[test]
    fn render_jsonl_drops_rewound_siblings_and_keeps_tip() {
        let m1 = new_record_id();
        let m2 = new_record_id();
        let m3 = new_record_id();
        let records = vec![
            Record::Header {
                id: StrandId("s-rw".into()),
                ts: "2026-11-22T00:00:00Z".into(),
                cwd: "/tmp/proj".into(),
                version: 1,
                repo: None,
                parent: None,
            },
            Record::Message {
                images: Vec::new(),
                id: m1.clone(),
                role: Role::User,
                content: "kept question".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            },
            Record::Change {
                id: new_record_id(),
                model: Some("m-one".into()),
                effort: None,
                mode: None,
                features: None,
                sandbox: None,
            },
            Record::Message {
                images: Vec::new(),
                id: m2.clone(),
                role: Role::Assistant,
                content: "abandoned answer".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            },
            // usage of the dead turn stays: listing sums it from the
            // raw log the same way before and after the render
            Record::Usage {
                id: new_record_id(),
                cost: 0.5,
                input: 10,
                output: 5,
                cache_read: 0,
                cache_write: 0,
            },
            Record::Rewind {
                id: new_record_id(),
                kept_from: m1.clone(),
            },
            Record::Change {
                id: new_record_id(),
                model: Some("m-two".into()),
                effort: None,
                mode: None,
                features: None,
                sandbox: None,
            },
            Record::Message {
                images: Vec::new(),
                id: m3.clone(),
                role: Role::User,
                content: "retry question".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            },
        ];

        let rendered = render_jsonl(&records).unwrap();
        // the abandoned sibling branch is gone; the kept chain, both
        // changes, the dead turn's usage, and the marker remain
        assert!(!rendered.contains("abandoned answer"), "{rendered}");
        assert!(rendered.contains("kept question"));
        assert!(rendered.contains("retry question"));
        assert_eq!(rendered.lines().count(), records.len() - 1);

        // re-parse: same chain order and identity, same tip
        let reparse = temp_data("jsonl-rewind").join("rendered.jsonl");
        std::fs::write(&reparse, &rendered).unwrap();
        let reparsed = read(&reparse).unwrap();
        let outlines: Vec<String> = reparsed.iter().map(outline).collect();
        assert_eq!(
            outlines,
            vec![
                "header:s-rw".to_string(),
                format!("message:{}:kept question", m1.0),
                "change:".to_string() + &reparsed[2].id().unwrap().0 + ":m-one",
                "usage:".to_string() + &reparsed[3].id().unwrap().0 + ":0.5",
                format!("rewind:{}:{}", reparsed[4].id().unwrap().0, m1.0),
                "change:".to_string() + &reparsed[5].id().unwrap().0 + ":m-two",
                format!("message:{}:retry question", m3.0),
            ]
        );
        assert_eq!(reparsed.last(), records.last());

        // replay parity: the render folds to the same conversation
        assert_eq!(
            fold_contents(&records),
            vec!["kept question".to_string(), "retry question".to_string()]
        );
        assert_eq!(fold_contents(&records), fold_contents(&reparsed));
    }

    #[test]
    fn render_jsonl_boundary_truncates_messages_but_keeps_settings() {
        let records = vec![
            Record::Header {
                id: StrandId("s-boundary".into()),
                ts: "2026-11-22T00:00:00Z".into(),
                cwd: "/tmp/proj".into(),
                version: 1,
                repo: None,
                parent: None,
            },
            Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::User,
                content: "before clear".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            },
            Record::Change {
                id: new_record_id(),
                model: Some("kept-model".into()),
                effort: None,
                mode: None,
                features: None,
                sandbox: None,
            },
            Record::Boundary {
                id: new_record_id(),
            },
            Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::User,
                content: "after clear".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            },
        ];

        let rendered = render_jsonl(&records).unwrap();
        // rewind-to-zero: no message before the boundary survives; the
        // marker, the change recorded before it, and the new branch do
        assert!(!rendered.contains("before clear"), "{rendered}");
        assert!(rendered.contains("\"record\":\"boundary\""));
        assert!(rendered.contains("kept-model"));
        assert!(rendered.contains("after clear"));

        let reparse = temp_data("jsonl-boundary").join("rendered.jsonl");
        std::fs::write(&reparse, &rendered).unwrap();
        let reparsed = read(&reparse).unwrap();
        assert_eq!(reparsed.last(), records.last());
        // truncation respected on replay: same cleared conversation
        assert_eq!(fold_contents(&records), vec!["after clear".to_string()]);
        assert_eq!(fold_contents(&records), fold_contents(&reparsed));
        // settings survive the truncation, like the file's replay
        let reopened = StrandFile::open(&reparse).unwrap();
        assert_eq!(reopened.settings().model.as_deref(), Some("kept-model"));
    }

    #[test]
    fn render_jsonl_unknown_rewind_anchor_drops_replayable_tail() {
        let records = vec![
            Record::Header {
                id: StrandId("s-digest".into()),
                ts: "2026-11-22T00:00:00Z".into(),
                cwd: "/tmp/proj".into(),
                version: 1,
                repo: None,
                parent: None,
            },
            Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::User,
                content: "pre-digest question".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            },
            Record::Digest {
                id: new_record_id(),
                summary: "collapsed".into(),
                kept_from: new_record_id(),
            },
            Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::User,
                content: "post-digest question".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            },
            // anchor names a message behind the digest: the engine's
            // replay misses it and clears everything replayable
            Record::Rewind {
                id: new_record_id(),
                kept_from: new_record_id(),
            },
            Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::User,
                content: "fresh question".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            },
        ];

        let rendered = render_jsonl(&records).unwrap();
        // digest-collapsed history keeps its lines (the log is never
        // rewritten for a digest — list sums it, the fold clears it);
        // the rewind's replay window (post-digest messages) is what an
        // unknown anchor retracts
        assert!(rendered.contains("pre-digest question"), "{rendered}");
        assert!(!rendered.contains("post-digest question"), "{rendered}");
        assert!(rendered.contains("\"record\":\"digest\""));
        assert!(rendered.contains("\"record\":\"rewind\""));
        assert!(rendered.contains("fresh question"));
        assert_eq!(rendered.lines().count(), records.len() - 1);

        let reparse = temp_data("jsonl-digest").join("rendered.jsonl");
        std::fs::write(&reparse, &rendered).unwrap();
        let reparsed = read(&reparse).unwrap();
        // replay parity with the original file: both fold to the same
        // digest-cleared, rewound conversation
        assert_eq!(fold_contents(&records), vec!["fresh question".to_string()]);
        assert_eq!(fold_contents(&records), fold_contents(&reparsed));
        assert_eq!(reparsed.last(), records.last());
    }

    #[test]
    fn usage_record_serde_roundtrip() {
        let record = Record::Usage {
            id: new_record_id(),
            cost: 0.0125,
            input: 1_234,
            output: 567,
            cache_read: 89,
            cache_write: 12,
        };
        let line = serde_json::to_string(&record).unwrap();
        assert!(line.starts_with("{\"record\":\"usage\""), "{line}");
        let back: Record = serde_json::from_str(&line).unwrap();
        assert_eq!(back, record);
    }

    #[test]
    fn images_roundtrip_and_legacy_lines_decode() {
        let record = Record::Message {
            id: new_record_id(),
            role: Role::Tool,
            content: String::new(),
            calls: Vec::new(),
            results: vec![StoredResult {
                call_id: "c1".into(),
                content: "[image pic.png]".into(),
                is_error: false,
                images: vec![ImagePart {
                    data: "aW1n".into(),
                    media_type: "image/png".into(),
                }],
            }],
            thinking: None,
            images: vec![ImagePart {
                data: "aW1nLXVzZXI=".into(),
                media_type: "image/jpeg".into(),
            }],
        };
        let text = serde_json::to_string(&record).unwrap();
        assert!(text.contains(r#""media_type":"image/png""#), "{text}");
        assert_eq!(serde_json::from_str::<Record>(&text).unwrap(), record);

        // strands recorded before the field: images default to empty at
        // both levels
        let legacy = concat!(
            r#"{"record":"message","id":"r1","role":"tool","content":"","#,
            r#""results":[{"call_id":"c1","content":"x","is_error":false}]}"#
        );
        match serde_json::from_str::<Record>(legacy).unwrap() {
            Record::Message {
                images, results, ..
            } => {
                assert!(images.is_empty());
                assert!(results[0].images.is_empty());
            }
            other => panic!("expected message, got {other:?}"),
        }
    }

    #[test]
    fn thinking_roundtrips_and_stays_absent_when_none() {
        let record = Record::Message {
            images: Vec::new(),
            id: new_record_id(),
            role: Role::Assistant,
            content: "answer".into(),
            calls: Vec::new(),
            results: Vec::new(),
            thinking: Some("pondering".into()),
        };
        let line = serde_json::to_string(&record).unwrap();
        assert!(line.contains("pondering"), "{line}");
        let back: Record = serde_json::from_str(&line).unwrap();
        assert_eq!(back, record);

        // None never serializes (the JSONL stays minimal)…
        let bare = serde_json::to_string(&Record::Message {
            images: Vec::new(),
            id: new_record_id(),
            role: Role::Assistant,
            content: "plain".into(),
            calls: Vec::new(),
            results: Vec::new(),
            thinking: None,
        })
        .unwrap();
        assert!(!bare.contains("thinking"), "{bare}");
        // …and old strands written before the field parse as None
        let old = r#"{"record":"message","id":"r1","role":"assistant","content":"old"}"#;
        let parsed: Record = serde_json::from_str(old).unwrap();
        match parsed {
            Record::Message { thinking, .. } => assert!(thinking.is_none()),
            other => panic!("expected message, got {other:?}"),
        }
    }

    #[test]
    fn list_sums_usage_and_honors_title_override() {
        let data = temp_data("usage-sum");
        let cwd = data.join("proj");
        std::fs::create_dir_all(&cwd).unwrap();
        let mut strand = StrandFile::create(&cwd, None).unwrap();
        for (cost, input, output) in [(0.01, 100, 50), (0.02, 200, 80)] {
            strand
                .append(Record::Message {
                    images: Vec::new(),
                    id: new_record_id(),
                    role: Role::User,
                    content: "question".into(),
                    calls: Vec::new(),
                    results: Vec::new(),
                    thinking: None,
                })
                .unwrap();
            strand
                .append(Record::Usage {
                    id: new_record_id(),
                    cost,
                    input,
                    output,
                    cache_read: 10,
                    cache_write: 5,
                })
                .unwrap();
        }
        let path = strand.path().unwrap().to_path_buf();
        drop(strand);

        let summaries = list(&cwd).unwrap();
        assert_eq!(summaries.len(), 1);
        let s = &summaries[0];
        assert_eq!(s.messages, 2);
        assert!((s.cost - 0.03).abs() < 1e-9, "cost {}", s.cost);
        assert_eq!(s.tokens, 100 + 50 + 10 + 5 + 200 + 80 + 10 + 5);

        // title override (the fork marker) wins over the message probe
        let mut titled = StrandFile::open(&path).unwrap();
        titled
            .append(Record::Title {
                id: new_record_id(),
                title: "question (fork)".into(),
            })
            .unwrap();
        drop(titled);
        let summaries = list(&cwd).unwrap();
        assert_eq!(summaries[0].title, "question (fork)");
    }

    #[test]
    fn summary_defaults_are_zero_without_usage_records() {
        let data = temp_data("usage-zero");
        let cwd = data.join("proj");
        std::fs::create_dir_all(&cwd).unwrap();
        let mut strand = StrandFile::create(&cwd, None).unwrap();
        strand
            .append(Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::User,
                content: "plain".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            })
            .unwrap();
        let s = list(&cwd).unwrap().remove(0);
        assert_eq!((s.cost, s.tokens), (0.0, 0));
    }

    #[test]
    fn html_export_escapes_and_marks_the_island() {
        let page = render_html(
            "t<title>",
            "# Head\n\n<script>alert(1)</script>\n\n- item `code`",
        );
        assert!(!page.contains("__KA_TITLE__"), "title is filled");
        assert!(page.contains("t&lt;title&gt;"), "title is html-escaped");
        assert!(page.contains("&lt;script&gt;"), "markdown is inert");
        assert!(
            !page.contains("<script>alert"),
            "raw script must not pass through"
        );
        assert!(page.contains("text/markdown"), "island present");
    }

    #[test]
    fn html_export_neutralizes_malicious_link_hrefs() {
        // Rendering happens client-side, so the static contract is on
        // the inert island plus the vendored renderer's guards: the
        // malicious markdown rides escaped text (never an attribute
        // context), quotes are html-escaped everywhere, URLs are
        // percent-encoded against attribute breakout, and hrefs are
        // emitted only for an allowlist of safe schemes.
        let page = render_html(
            "t",
            "[a](javascript:alert(1)) [b](x\"onmouseover=\"alert(1))",
        );
        assert!(page.contains("text/markdown"), "island present");
        // markdown source stays inert text — quotes escaped by esc()
        assert!(page.contains(".replace(/\"/g,\"&quot;\")"));
        // URLs: percent-encode quotes/control chars …
        assert!(
            page.contains("charCodeAt(0).toString(16)"),
            "URL percent-encoding present"
        );
        // … and scheme allowlist gates every emitted href
        assert!(
            page.contains("function safeHref") && page.contains("https?:"),
            "safe-scheme gate present"
        );
    }

    #[test]
    fn append_after_torn_tail_stays_resumable() {
        let data = temp_data("heal");
        let cwd = data.join("proj");
        std::fs::create_dir_all(&cwd).unwrap();
        let mut strand = StrandFile::create(&cwd, None).unwrap();
        strand
            .append(Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::User,
                content: "before crash".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            })
            .unwrap();
        let path = strand.path().unwrap().to_path_buf();
        drop(strand);
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .unwrap();
            f.write_all(b"{\"record\":\"message\",\"con").unwrap(); // torn
        }
        // reopen (heals), append, reopen+read: everything parses and the
        // torn fragment is gone rather than glued onto.
        let mut writer = StrandWriter::open(&path).unwrap();
        writer
            .append(&Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::Assistant,
                content: "after heal".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            })
            .unwrap();
        drop(writer);
        let reopened = StrandFile::open(&path).unwrap();
        let contents = std::fs::read_to_string(&path).unwrap();
        // a glued torn fragment would leave the appended record
        // unparseable mid-file (read() hard-errors): exactly three
        // lines — header, pre-crash message, post-heal message — is
        // the proof the fragment was truncated, not patched around
        assert_eq!(
            contents.lines().count(),
            3,
            "torn fragment must be truncated away: {contents}"
        );
        assert_eq!(reopened.records().len(), 3);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn torn_tail_heal_handles_no_trailing_newline_at_all() {
        let data = temp_data("heal-all");
        let path = data.join("torn-only.jsonl");
        assert!(std::fs::write(&path, b"{\"record\":\"hea").is_ok()); // no newline
        let Ok(mut writer) = StrandWriter::open(&path) else {
            panic!("StrandWriter::open failed");
        };
        // After line 1 is torn and truncated to 0, a non-header must be rejected.
        assert!(
            writer
                .append(&Record::Title {
                    id: new_record_id(),
                    title: "cannot start with title".into(),
                })
                .is_err(),
            "non-header at line 1 must be rejected after full-file heal"
        );
        // Writing a valid Header at line 1 succeeds.
        assert!(
            writer
                .append(&Record::Header {
                    id: new_strand_id(),
                    ts: now_rfc3339(),
                    cwd: data.to_string_lossy().into_owned(),
                    version: 1,
                    repo: None,
                    parent: None,
                })
                .is_ok()
        );
        drop(writer);
        let Ok(contents) = std::fs::read_to_string(&path) else {
            panic!("read_to_string failed");
        };
        assert_eq!(
            contents.lines().count(),
            1,
            "entirely-torn file truncates to empty before header append"
        );
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn torn_utf8_final_line_is_skipped() {
        let data = temp_data("torn-utf8");
        let cwd = data.join("proj");
        std::fs::create_dir_all(&cwd).unwrap();
        let mut strand = StrandFile::create(&cwd, None).unwrap();
        strand
            .append(Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::User,
                content: "kept".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            })
            .unwrap();
        let path = strand.path().unwrap().to_path_buf();
        drop(strand);
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .unwrap();
            // "héllo" cut mid-é: invalid UTF-8 AND unterminated
            f.write_all(b"{\"record\":\"message\",\"content\":\"h\xc3")
                .unwrap();
        }
        let records = read(&path).unwrap();
        assert!(records.len() >= 2, "multibyte torn tail skipped");
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn terminated_garbage_final_line_errors() {
        let data = temp_data("garbage-tail");
        let cwd = data.join("proj");
        std::fs::create_dir_all(&cwd).unwrap();
        let mut strand = StrandFile::create(&cwd, None).unwrap();
        strand
            .append(Record::Message {
                images: Vec::new(),
                id: new_record_id(),
                role: Role::User,
                content: "kept".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
            })
            .unwrap();
        let path = strand.path().unwrap().to_path_buf();
        drop(strand);
        {
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .unwrap();
            // newline-terminated: a torn O_APPEND write can never end
            // in \n, so this is real corruption, not a torn tail
            f.write_all(b"{not json at all\n").unwrap();
        }
        assert!(
            read(&path).is_err(),
            "terminated garbage final line must be a hard error"
        );
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn cwd_keys_do_not_collide() {
        let corpus = ["/code/rust", "/code-rust", "/code--rust", "/code~-rust"];
        let keys: Vec<String> = corpus.iter().map(|c| encode_cwd(Path::new(c))).collect();
        for i in 0..keys.len() {
            for j in i + 1..keys.len() {
                assert_ne!(
                    keys[i], keys[j],
                    "{} and {} collide: {} vs {}",
                    corpus[i], corpus[j], keys[i], keys[j]
                );
            }
        }
        // spot-check the shape: '-' dir prefix, then '/' → '--', '-' → '~-'
        assert_eq!(encode_cwd(Path::new("/code/rust")), "---code--rust");
        assert_eq!(encode_cwd(Path::new("/code-rust")), "---code~-rust");
    }

    #[test]
    fn legacy_dir_migrates_on_access() {
        let data = temp_data("migrate");
        let cwd = PathBuf::from("/code/rust");
        let legacy = data_dir().join("strands").join(encode_cwd_legacy(&cwd));
        std::fs::create_dir_all(&legacy).unwrap();
        std::fs::write(legacy.join("marker.txt"), b"x").unwrap();
        let migrated = strand_dir(&cwd);
        assert!(migrated.exists(), "new-key dir exists after access");
        assert!(migrated.join("marker.txt").exists(), "contents moved");
        assert!(!legacy.exists(), "legacy dir renamed away");
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn valid_json_without_trailing_newline_survives_reopen_and_append() {
        let data = temp_data("valid-no-nl");
        let path = data.join("no-nl.jsonl");
        let header = Record::Header {
            id: new_strand_id(),
            ts: now_rfc3339(),
            cwd: data.to_string_lossy().into_owned(),
            version: 1,
            repo: None,
            parent: None,
        };
        let msg1 = Record::Message {
            images: Vec::new(),
            id: new_record_id(),
            role: Role::User,
            content: "valid json missing newline".into(),
            calls: Vec::new(),
            results: Vec::new(),
            thinking: None,
        };
        let Ok(h_line) = serde_json::to_string(&header) else {
            panic!("serialize header");
        };
        let Ok(m1_line) = serde_json::to_string(&msg1) else {
            panic!("serialize msg1");
        };
        // Deliberately omit the trailing '\n' after msg1.
        assert!(std::fs::write(&path, format!("{h_line}\n{m1_line}")).is_ok());

        let Ok(mut writer) = StrandWriter::open(&path) else {
            panic!("StrandWriter::open failed");
        };
        let msg2 = Record::Message {
            images: Vec::new(),
            id: new_record_id(),
            role: Role::Assistant,
            content: "appended after heal".into(),
            calls: Vec::new(),
            results: Vec::new(),
            thinking: None,
        };
        assert!(writer.append(&msg2).is_ok());
        drop(writer);

        let Ok(reopened) = StrandFile::open(&path) else {
            panic!("StrandFile::open failed");
        };
        assert_eq!(reopened.records().len(), 3);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn title_of_matches_summarize_after_multiple_retitles() {
        let data = temp_data("retitle-match");
        let cwd = data.join("proj");
        assert!(std::fs::create_dir_all(&cwd).is_ok());
        let Ok(mut strand) = StrandFile::create(&cwd, None) else {
            panic!("create failed");
        };
        assert!(
            strand
                .append(Record::Message {
                    images: Vec::new(),
                    id: new_record_id(),
                    role: Role::User,
                    content: "initial prompt".into(),
                    calls: Vec::new(),
                    results: Vec::new(),
                    thinking: None,
                })
                .is_ok()
        );
        let Some(path) = strand.path().map(Path::to_path_buf) else {
            panic!("missing path");
        };
        assert!(retitle(&path, "first title").is_ok());
        assert!(retitle(&path, "second title").is_ok());

        let Ok(reopened) = StrandFile::open(&path) else {
            panic!("open failed");
        };
        let Some(summary) = summarize(&path) else {
            panic!("summarize returned None");
        };
        assert_eq!(summary.title, "second title");
        assert_eq!(title_of(reopened.records()), summary.title);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn summarize_saturates_token_overflow() {
        let data = temp_data("tok-sat");
        let path = data.join("overflow.jsonl");
        let header = Record::Header {
            id: new_strand_id(),
            ts: now_rfc3339(),
            cwd: data.to_string_lossy().into_owned(),
            version: 1,
            repo: None,
            parent: None,
        };
        let u1 = Record::Usage {
            id: new_record_id(),
            cost: 0.0,
            input: u64::MAX - 10,
            output: 100,
            cache_read: 50,
            cache_write: 25,
        };
        let u2 = Record::Usage {
            id: new_record_id(),
            cost: 0.0,
            input: u64::MAX,
            output: u64::MAX,
            cache_read: 0,
            cache_write: 0,
        };
        let Ok(mut writer) = StrandWriter::open(&path) else {
            panic!("open failed");
        };
        assert!(writer.append(&header).is_ok());
        assert!(writer.append(&u1).is_ok());
        assert!(writer.append(&u2).is_ok());
        drop(writer);

        let Some(summary) = summarize(&path) else {
            panic!("summarize returned None");
        };
        assert_eq!(summary.tokens, u64::MAX);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn summarize_survives_mid_file_invalid_utf8_line() {
        let data = temp_data("bad-utf8-mid");
        let path = data.join("mid-utf8.jsonl");
        let header = Record::Header {
            id: new_strand_id(),
            ts: now_rfc3339(),
            cwd: data.to_string_lossy().into_owned(),
            version: 1,
            repo: None,
            parent: None,
        };
        let m1 = Record::Message {
            images: Vec::new(),
            id: new_record_id(),
            role: Role::User,
            content: "before bad utf8".into(),
            calls: Vec::new(),
            results: Vec::new(),
            thinking: None,
        };
        let t1 = Record::Title {
            id: new_record_id(),
            title: "after bad utf8".into(),
        };
        let Ok(h_line) = serde_json::to_string(&header) else {
            panic!("serialize header");
        };
        let Ok(m_line) = serde_json::to_string(&m1) else {
            panic!("serialize msg");
        };
        let Ok(t_line) = serde_json::to_string(&t1) else {
            panic!("serialize title");
        };
        let mut raw = Vec::new();
        raw.extend_from_slice(h_line.as_bytes());
        raw.push(b'\n');
        raw.extend_from_slice(m_line.as_bytes());
        raw.push(b'\n');
        raw.extend_from_slice(b"{\"record\":\"message\",\"content\":\"\xff\xfe\"}\n");
        raw.extend_from_slice(t_line.as_bytes());
        raw.push(b'\n');
        assert!(std::fs::write(&path, raw).is_ok());

        let Some(summary) = summarize(&path) else {
            panic!("summarize returned None");
        };
        assert_eq!(summary.messages, 1);
        assert_eq!(summary.title, "after bad utf8");
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn summaries_metadata_cache_hits_invalidates_and_recovers_from_corruption() {
        let data = temp_data("meta-cache");
        let cwd = data.join("proj");
        assert!(std::fs::create_dir_all(&cwd).is_ok());
        let Ok(mut strand) = StrandFile::create(&cwd, None) else {
            panic!("create failed");
        };
        assert!(
            strand
                .append(Record::Message {
                    images: Vec::new(),
                    id: new_record_id(),
                    role: Role::User,
                    content: "original title".into(),
                    calls: Vec::new(),
                    results: Vec::new(),
                    thinking: None,
                })
                .is_ok()
        );
        let Some(path) = strand.path().map(Path::to_path_buf) else {
            panic!("missing path");
        };

        // First list builds the cache file.
        let Ok(first) = list(&cwd) else {
            panic!("first list failed");
        };
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].title, "original title");
        let cache_file = strand_dir(&cwd).join(SUMMARIES_CACHE_FILE);
        assert!(cache_file.exists(), "metadata cache file should be written");

        // Second list hits the cache and returns identical summary.
        let Ok(second) = list(&cwd) else {
            panic!("second list failed");
        };
        assert_eq!(second, first);

        // Append a new title -> file len changes -> cache invalidates.
        assert!(retitle(&path, "updated title").is_ok());
        let Ok(third) = list(&cwd) else {
            panic!("third list failed");
        };
        assert_eq!(third.len(), 1);
        assert_eq!(third[0].title, "updated title");

        // Corrupt the cache file -> list gracefully ignores and rebuilds it.
        assert!(std::fs::write(&cache_file, b"{corrupt json").is_ok());
        let Ok(fourth) = list(&cwd) else {
            panic!("fourth list failed");
        };
        assert_eq!(fourth.len(), 1);
        assert_eq!(fourth[0].title, "updated title");
        let Ok(rebuilt) = std::fs::read_to_string(&cache_file) else {
            panic!("cache file missing after rebuild");
        };
        assert!(serde_json::from_str::<SummariesCache>(&rebuilt).is_ok());

        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn tool_intent_started_without_finished_is_unfinished_and_persists_across_reopen() {
        let data = std::env::temp_dir().join(format!("ka-intent-open-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data);
        set_data_dir_for_tests(data.clone());
        let cwd = data.join("proj");
        std::fs::create_dir_all(&cwd).unwrap();

        let mut strand = StrandFile::create(&cwd, None).unwrap();
        strand
            .append(Record::Message {
                id: new_record_id(),
                role: Role::User,
                content: "deploy release".into(),
                calls: Vec::new(),
                results: Vec::new(),
                thinking: None,
                images: Vec::new(),
            })
            .unwrap();
        strand
            .record_tool_started("c1", "bash", "cargo build --release", false)
            .unwrap();
        strand
            .record_tool_started("c2", "read", "Cargo.toml", true)
            .unwrap();

        let unfinished = strand.unfinished_tool_intents();
        assert_eq!(unfinished.len(), 2);
        assert_eq!(unfinished[0].call_id, "c1");
        assert_eq!(unfinished[0].tool, "bash");
        assert_eq!(unfinished[0].arg_summary, "cargo build --release");
        assert!(!unfinished[0].idempotent);
        assert_eq!(unfinished[0].phase, ToolIntentPhase::Started);
        assert_eq!(unfinished[0].ok, None);
        assert_eq!(unfinished[1].call_id, "c2");
        assert!(unfinished[1].idempotent);

        // Reopen from disk: unfinished_intents and dangling user prompt both survive.
        let path = strand.path().unwrap().to_path_buf();
        drop(strand);
        let reopened = StrandFile::open(&path).unwrap();
        assert!(reopened.settings().dangling);
        assert_eq!(
            reopened.pending_user_prompt().as_deref(),
            Some("deploy release")
        );
        assert_eq!(reopened.settings().unfinished_intents, unfinished);
        assert_eq!(reopened.unfinished_tool_intents(), unfinished);

        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn tool_intent_cleared_by_finished_aborted_stored_result_and_boundaries() {
        let data = std::env::temp_dir().join(format!("ka-intent-clear-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data);
        set_data_dir_for_tests(data.clone());
        let cwd = data.join("proj");
        std::fs::create_dir_all(&cwd).unwrap();

        let mut strand = StrandFile::create(&cwd, None).unwrap();
        // 1. Cleared by Finished
        strand
            .record_tool_started("c-fin", "write", "a.txt", false)
            .unwrap();
        assert_eq!(strand.unfinished_tool_intents().len(), 1);
        strand
            .record_tool_finished("c-fin", "write", false, true)
            .unwrap();
        assert!(strand.unfinished_tool_intents().is_empty());
        assert!(strand.settings().unfinished_intents.is_empty());

        // 2. Cleared by Aborted
        strand
            .record_tool_started("c-abt", "bash", "rm -rf tmp", false)
            .unwrap();
        assert_eq!(strand.unfinished_tool_intents().len(), 1);
        strand.record_tool_aborted("c-abt", "bash", false).unwrap();
        assert!(strand.unfinished_tool_intents().is_empty());

        // 3. Cleared by StoredResult in a subsequent Record::Message
        strand
            .record_tool_started("c-res", "read", "lib.rs", true)
            .unwrap();
        assert_eq!(strand.unfinished_tool_intents().len(), 1);
        strand
            .append(Record::Message {
                id: new_record_id(),
                role: Role::Tool,
                content: String::new(),
                calls: Vec::new(),
                results: vec![StoredResult {
                    call_id: "c-res".into(),
                    content: "ok".into(),
                    is_error: false,
                    images: Vec::new(),
                }],
                thinking: None,
                images: Vec::new(),
            })
            .unwrap();
        assert!(strand.unfinished_tool_intents().is_empty());

        // 4. Cleared by Boundary and Rewind
        strand
            .record_tool_started("c-bnd", "edit", "src/main.rs", false)
            .unwrap();
        strand
            .append(Record::Boundary {
                id: new_record_id(),
            })
            .unwrap();
        assert!(strand.unfinished_tool_intents().is_empty());

        let anchor = new_record_id();
        strand
            .record_tool_started("c-rew", "bash", "echo hi", false)
            .unwrap();
        strand
            .append(Record::Rewind {
                id: new_record_id(),
                kept_from: anchor,
            })
            .unwrap();
        assert!(strand.unfinished_tool_intents().is_empty());

        let _ = std::fs::remove_dir_all(&data);
    }

    /// The durability policy behind the two-phase WAL: an append syncs
    /// exactly when something has to be on disk — a turn record, a
    /// non-idempotent intent before and after its call, recovery's
    /// `Aborted` — while a read-only (idempotent) intent is logged for the
    /// transcript without the fsync. Nothing is skipped: every record
    /// still lands in the file.
    #[test]
    fn tool_intents_sync_only_around_side_effecting_calls() {
        let data = std::env::temp_dir().join(format!("ka-intent-sync-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&data);
        set_data_dir_for_tests(data.clone());
        let cwd = data.join("proj");
        std::fs::create_dir_all(&cwd).unwrap();

        let mut strand = StrandFile::create(&cwd, None).unwrap();
        let turn_record = |role, content: &str| Record::Message {
            id: new_record_id(),
            role,
            content: content.to_string(),
            calls: Vec::new(),
            results: Vec::new(),
            thinking: None,
            images: Vec::new(),
        };
        // the prompt: one synced append (the header materialization rides
        // it instead of syncing on its own), and one per record after
        strand
            .append(turn_record(Role::User, "read, then write"))
            .unwrap();
        assert_eq!(strand.durable_appends, 1, "one fsync for the first record");
        strand
            .append(turn_record(Role::Assistant, "on it"))
            .unwrap();
        assert_eq!(strand.durable_appends, 2, "one fsync per turn record");

        // read-only call: both phases logged, neither synced
        strand
            .record_tool_started("r1", "read", "Cargo.toml", true)
            .unwrap();
        strand
            .record_tool_finished("r1", "read", true, true)
            .unwrap();
        assert_eq!(strand.durable_appends, 2, "idempotent intents never fsync");

        // side-effecting call: `Started` is on disk before it runs,
        // `Finished` once it returned
        strand
            .record_tool_started("w1", "write", "a.txt", false)
            .unwrap();
        assert_eq!(strand.durable_appends, 3, "non-idempotent Started syncs");
        strand
            .record_tool_finished("w1", "write", false, true)
            .unwrap();
        assert_eq!(strand.durable_appends, 4, "non-idempotent Finished syncs");

        // recovery's resolution is durable whatever the intent was
        strand.record_tool_aborted("r2", "read", true).unwrap();
        assert_eq!(strand.durable_appends, 5, "Aborted always syncs");

        // the engine's prompt write: on the file at once, fsynced
        // separately (off the caller's thread) by `sync_strand`
        strand
            .append_unsynced(turn_record(Role::User, "next prompt"))
            .unwrap();
        assert_eq!(strand.durable_appends, 5, "an unsynced append never fsyncs");
        let path = strand.path().map(std::path::Path::to_path_buf).unwrap();
        sync_strand(&path).unwrap();
        assert_eq!(strand.durable_appends, 5, "sync_strand adds no append");

        // nothing was skipped: a reopen reads every record back
        drop(strand);
        let reopened = StrandFile::open(&path).unwrap();
        let logged: Vec<(String, ToolIntentPhase)> = reopened
            .records()
            .iter()
            .filter_map(ToolIntent::from_record)
            .map(|intent| (intent.call_id, intent.phase))
            .collect();
        assert_eq!(
            logged,
            [
                ("r1".to_string(), ToolIntentPhase::Started),
                ("r1".to_string(), ToolIntentPhase::Finished),
                ("w1".to_string(), ToolIntentPhase::Started),
                ("w1".to_string(), ToolIntentPhase::Finished),
                ("r2".to_string(), ToolIntentPhase::Aborted),
            ],
            "every intent record reached the strand"
        );
        assert!(reopened.unfinished_tool_intents().is_empty());

        let _ = std::fs::remove_dir_all(&data);
    }
    #[test]
    fn mutated_intents_since_last_assistant_surfaces_completed_writes() {
        let data = temp_data("multi-step-wal");
        let cwd = data.join("proj");
        assert!(std::fs::create_dir_all(&cwd).is_ok());
        let Ok(mut strand) = StrandFile::create(&cwd, None) else {
            panic!("create strand");
        };
        let msg = |role, content: &str| Record::Message {
            id: new_record_id(),
            role,
            content: content.to_string(),
            calls: Vec::new(),
            results: Vec::new(),
            thinking: None,
            images: Vec::new(),
        };
        strand.append(msg(Role::User, "edit then read")).unwrap();
        strand
            .record_tool_started("w1", "write", "src/a.rs", false)
            .unwrap();
        strand
            .record_tool_finished("w1", "write", false, true)
            .unwrap();
        strand
            .record_tool_started("r1", "read", "src/b.rs", true)
            .unwrap();
        strand
            .record_tool_finished("r1", "read", true, true)
            .unwrap();
        // compacted finished turns leave no unfinished intents, but the
        // dangling turn still carries a completed mutating intent
        assert!(strand.unfinished_tool_intents().is_empty());
        let mutated = strand.mutated_intents_since_last_assistant();
        assert_eq!(mutated.len(), 1, "{mutated:?}");
        assert_eq!(mutated[0].call_id, "w1");
        assert_eq!(mutated[0].tool, "write");
        assert_eq!(mutated[0].arg_summary, "src/a.rs");
        assert_eq!(mutated[0].phase, ToolIntentPhase::Finished);
        assert_eq!(mutated[0].ok, Some(true));
        let plan = strand.restore_plan();
        assert!(plan.requires_confirmation());
        assert_eq!(plan.unsafe_intents().len(), 1);
        assert!(plan.safe_to_retry().is_empty());

        // reopening from disk sees the same assessment
        let path = strand.path().map(std::path::Path::to_path_buf).unwrap();
        drop(strand);
        let reopened = StrandFile::open(&path).unwrap();
        assert_eq!(reopened.mutated_intents_since_last_assistant(), mutated);
        assert!(reopened.restore_plan().requires_confirmation());

        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn mutated_intents_requires_dangling_user_turn() {
        let data = temp_data("multi-step-wal-clean");
        let cwd = data.join("proj");
        assert!(std::fs::create_dir_all(&cwd).is_ok());
        let Ok(mut strand) = StrandFile::create(&cwd, None) else {
            panic!("create strand");
        };
        let msg = |role, content: &str| Record::Message {
            id: new_record_id(),
            role,
            content: content.to_string(),
            calls: Vec::new(),
            results: Vec::new(),
            thinking: None,
            images: Vec::new(),
        };
        strand.append(msg(Role::User, "edit")).unwrap();
        strand
            .record_tool_started("w1", "edit", "a.rs", false)
            .unwrap();
        strand
            .record_tool_finished("w1", "edit", false, true)
            .unwrap();
        // assistant message closes the turn: not dangling, no unsafe plan
        strand.append(msg(Role::Assistant, "done")).unwrap();
        assert!(strand.mutated_intents_since_last_assistant().is_empty());
        let plan = strand.restore_plan();
        assert!(!plan.requires_confirmation());
        assert!(plan.completed_mutating.is_empty());

        // a dangling user turn with only idempotent reads stays safe
        strand.append(msg(Role::User, "read only")).unwrap();
        strand
            .record_tool_started("r1", "read", "a.rs", true)
            .unwrap();
        strand
            .record_tool_finished("r1", "read", true, true)
            .unwrap();
        assert!(strand.mutated_intents_since_last_assistant().is_empty());
        let plan = strand.restore_plan();
        assert!(!plan.requires_confirmation());
        assert_eq!(plan.safe_to_retry().len(), 0);
        assert_eq!(plan.unfinished.len(), 0);

        // unfinished non-idempotent Started still counts and is unsafe
        strand
            .record_tool_started("w2", "bash", "rm -rf tmp", false)
            .unwrap();
        let plan = strand.restore_plan();
        assert!(plan.requires_confirmation());
        assert_eq!(plan.unsafe_intents().len(), 1);
        assert_eq!(plan.unsafe_intents()[0].call_id, "w2");

        let _ = std::fs::remove_dir_all(&data);
    }
}
