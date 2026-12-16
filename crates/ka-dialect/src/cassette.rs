//! Portable NDJSON cassette recording and deterministic offline playback for
//! any [`Speaker`].
//!
//! Each line in a `.jsonl` cassette represents one completed model round-trip
//! (`model_id` + normalized [`StreamEvent`] sequence). [`RecordingSpeaker`]
//! transparently tees a live wire while applying a caller-provided redactor
//! (e.g. `ka_engine::hands::secrets::redact`) so credentials never hit disk.
//! [`PlaybackSpeaker`] replays recorded turns sequentially at $0 API cost,
//! enabling deterministic CI testing of hooks, recipes, and regressions.

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use ka_protocol::{ErrorClass, Stop, Usage};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;

use crate::speaker::{SpeakFuture, SpeakRequest, Speaker, StreamEvent, ToolCall};

/// Serializable mirror of one [`StreamEvent`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CassetteEvent {
    Text {
        text: String,
    },
    Thought {
        text: String,
    },
    /// A provider reasoning block kept for byte-exact replay. Opaque
    /// fields (`signature`, `data`, `encrypted_content`, ids) stay
    /// verbatim; readable text is redacted like any other.
    ReasoningBlock {
        block: Value,
    },
    Call {
        id: String,
        tool: String,
        arguments: Value,
    },
    Finished {
        stop: Stop,
        usage: Usage,
    },
    Failed {
        class: ErrorClass,
        retryable: bool,
        message: String,
    },
}

impl CassetteEvent {
    fn from_stream(ev: &StreamEvent, redact: &(dyn Fn(&str) -> String + Send + Sync)) -> Self {
        match ev {
            StreamEvent::Text(t) => Self::Text { text: redact(t) },
            StreamEvent::Thought(t) => Self::Thought { text: redact(t) },
            StreamEvent::ReasoningBlock(block) => Self::ReasoningBlock {
                block: redact_reasoning_block(block, redact),
            },
            StreamEvent::Call(c) => {
                let raw_args = serde_json::to_string(&c.arguments).unwrap_or_default();
                let clean_args = redact(&raw_args);
                let arguments =
                    serde_json::from_str(&clean_args).unwrap_or(Value::String(clean_args));
                Self::Call {
                    id: c.id.clone(),
                    tool: c.tool.clone(),
                    arguments,
                }
            }
            StreamEvent::Finished { stop, usage } => Self::Finished {
                stop: *stop,
                usage: *usage,
            },
            StreamEvent::Failed {
                class,
                retryable,
                message,
            } => Self::Failed {
                class: *class,
                retryable: *retryable,
                message: redact(message),
            },
        }
    }

    fn into_stream(self) -> StreamEvent {
        match self {
            Self::Text { text } => StreamEvent::Text(text),
            Self::Thought { text } => StreamEvent::Thought(text),
            Self::ReasoningBlock { block } => StreamEvent::ReasoningBlock(block),
            Self::Call {
                id,
                tool,
                arguments,
            } => StreamEvent::Call(ToolCall {
                id,
                tool,
                arguments,
            }),
            Self::Finished { stop, usage } => StreamEvent::Finished { stop, usage },
            Self::Failed {
                class,
                retryable,
                message,
            } => StreamEvent::Failed {
                class,
                retryable,
                message,
            },
        }
    }
}

/// Redact the readable text of a replayed reasoning block, leaving the
/// provider's opaque fields untouched (a redacted signature would be
/// rejected on replay).
fn redact_reasoning_block(block: &Value, redact: &(dyn Fn(&str) -> String + Send + Sync)) -> Value {
    fn walk(v: &Value, opaque: bool, redact: &(dyn Fn(&str) -> String + Send + Sync)) -> Value {
        match v {
            Value::String(s) if opaque => Value::String(s.clone()),
            Value::String(s) => Value::String(redact(s)),
            Value::Array(items) => {
                Value::Array(items.iter().map(|v| walk(v, false, redact)).collect())
            }
            Value::Object(map) => Value::Object(
                map.iter()
                    .map(|(k, v)| {
                        (
                            k.clone(),
                            walk(
                                v,
                                matches!(
                                    k.as_str(),
                                    "signature" | "data" | "encrypted_content" | "id"
                                ),
                                redact,
                            ),
                        )
                    })
                    .collect(),
            ),
            other => other.clone(),
        }
    }
    walk(block, false, redact)
}

/// One recorded model round-trip (one JSONL line in a cassette file).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CassetteTurn {
    /// Model id that answered this request.
    pub model_id: String,
    /// Ordered normalized stream events emitted during the response.
    pub events: Vec<CassetteEvent>,
}

/// Recording wrapper around any live [`Speaker`]: forwards every event live
/// and appends each completed turn (redacted) to `path` as one NDJSON line.
pub struct RecordingSpeaker {
    inner: Arc<dyn Speaker>,
    path: PathBuf,
    writer_lock: Arc<Mutex<()>>,
    redact: Arc<dyn Fn(&str) -> String + Send + Sync>,
}

impl RecordingSpeaker {
    /// Wrap `inner` to record every response to `path`, scrubbing strings with
    /// `redact` before writing to disk.
    pub fn new(
        inner: Arc<dyn Speaker>,
        path: PathBuf,
        redact: Arc<dyn Fn(&str) -> String + Send + Sync>,
    ) -> Self {
        Self {
            inner,
            path,
            writer_lock: Arc::new(Mutex::new(())),
            redact,
        }
    }

    fn append_turn(&self, turn: &CassetteTurn) {
        let _guard = self.writer_lock.lock();
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let Ok(line) = serde_json::to_string(turn) else {
            return;
        };
        if let Ok(mut file) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
        {
            let _ = writeln!(file, "{line}");
        }
    }
}

impl Speaker for RecordingSpeaker {
    fn speak<'a>(&'a self, req: SpeakRequest, out: mpsc::Sender<StreamEvent>) -> SpeakFuture<'a> {
        Box::pin(async move {
            let model_id = req.model_id.clone();
            let (tap_tx, mut tap_rx) = mpsc::channel::<StreamEvent>(64);
            let inner = self.inner.clone();
            let driver = tokio::spawn(async move {
                inner.speak(req, tap_tx).await;
            });
            let mut recorded = Vec::new();
            while let Some(ev) = tap_rx.recv().await {
                recorded.push(CassetteEvent::from_stream(&ev, &*self.redact));
                if out.send(ev).await.is_err() {
                    break;
                }
            }
            let _ = driver.await;
            if !recorded.is_empty() {
                self.append_turn(&CassetteTurn {
                    model_id,
                    events: recorded,
                });
            }
        })
    }
}

/// Deterministic offline [`Speaker`] that replays turns recorded in a JSONL
/// cassette file at $0 cost with zero network calls.
pub struct PlaybackSpeaker {
    turns: Mutex<VecDeque<CassetteTurn>>,
}

impl PlaybackSpeaker {
    /// Load every NDJSON turn from `path`.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("cassette {}: {e}", path.display()))?;
        let reader = BufReader::new(file);
        let mut turns = VecDeque::new();
        for (idx, line) in reader.lines().enumerate() {
            let line = line.map_err(|e| format!("cassette {}:{}: {e}", path.display(), idx + 1))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let turn: CassetteTurn = serde_json::from_str(trimmed).map_err(|e| {
                format!(
                    "cassette {}:{}: invalid record: {e}",
                    path.display(),
                    idx + 1
                )
            })?;
            turns.push_back(turn);
        }
        if turns.is_empty() {
            return Err(format!(
                "cassette {}: contains no recorded turns",
                path.display()
            ));
        }
        Ok(Self {
            turns: Mutex::new(turns),
        })
    }

    /// Remaining unplayed turns in the cassette.
    pub fn remaining(&self) -> usize {
        self.turns.lock().map(|q| q.len()).unwrap_or(0)
    }
}

impl Speaker for PlaybackSpeaker {
    fn speak<'a>(&'a self, _req: SpeakRequest, out: mpsc::Sender<StreamEvent>) -> SpeakFuture<'a> {
        Box::pin(async move {
            let next = self.turns.lock().ok().and_then(|mut q| q.pop_front());
            match next {
                Some(turn) => {
                    for ev in turn.events {
                        if out.send(ev.into_stream()).await.is_err() {
                            break;
                        }
                    }
                }
                None => {
                    let _ = out
                        .send(StreamEvent::Failed {
                            class: ErrorClass::Protocol,
                            retryable: false,
                            message: "cassette exhausted: no more recorded turns to replay"
                                .to_string(),
                        })
                        .await;
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use crate::dialects::Dialect;

    struct StaticSpeaker;
    impl Speaker for StaticSpeaker {
        fn speak<'a>(
            &'a self,
            _req: SpeakRequest,
            out: mpsc::Sender<StreamEvent>,
        ) -> SpeakFuture<'a> {
            Box::pin(async move {
                let _ = out
                    .send(StreamEvent::Text("token sk-secret-123 ok".into()))
                    .await;
                let _ = out
                    .send(StreamEvent::Call(ToolCall {
                        id: "c1".into(),
                        tool: "read".into(),
                        arguments: serde_json::json!({"path": "README.md"}),
                    }))
                    .await;
                let _ = out
                    .send(StreamEvent::Finished {
                        stop: Stop::Done,
                        usage: Usage {
                            input: 120,
                            output: 30,
                            cache_read: 80,
                            ..Default::default()
                        },
                    })
                    .await;
            })
        }
    }

    fn dummy_req() -> SpeakRequest {
        SpeakRequest {
            model_id: "test/m".into(),
            dialect: Dialect::default_for_discovery(),
            effort: None,
            system: String::new(),
            messages: Vec::new(),
            tools: Vec::new(),
            token: None,
            alt_tokens: Vec::new(),
            cache_key: None,
            session_id: None,
            schema: None,
            native_search: false,
            service_tier: None,
        }
    }

    #[tokio::test]
    async fn record_redacts_and_playback_replays_exact_events() {
        let path = std::env::temp_dir().join(format!("ka-cassette-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&path);

        let rec = RecordingSpeaker::new(
            Arc::new(StaticSpeaker),
            path.clone(),
            Arc::new(|s| s.replace("sk-secret-123", "[REDACTED]")),
        );
        let (tx, mut rx) = mpsc::channel(16);
        rec.speak(dummy_req(), tx).await;
        let mut live = Vec::new();
        while let Some(ev) = rx.recv().await {
            live.push(ev);
        }
        assert_eq!(live.len(), 3);

        // Disk file must be redacted!
        let disk = std::fs::read_to_string(&path).unwrap();
        assert!(!disk.contains("sk-secret-123"), "secret leaked: {disk}");
        assert!(disk.contains("[REDACTED]"), "{disk}");

        // Playback replays the exact redacted stream offline
        let play = PlaybackSpeaker::from_file(&path).unwrap();
        assert_eq!(play.remaining(), 1);
        let (ptx, mut prx) = mpsc::channel(16);
        play.speak(dummy_req(), ptx).await;
        let mut replayed = Vec::new();
        while let Some(ev) = prx.recv().await {
            replayed.push(ev);
        }
        assert_eq!(replayed.len(), 3);
        assert_eq!(replayed[0], StreamEvent::Text("token [REDACTED] ok".into()));
        assert_eq!(play.remaining(), 0);
        let _ = std::fs::remove_file(&path);
    }
}
