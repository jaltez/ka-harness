//! Interactive hunk-level review overlay (`/review`) for `ka-term`.
//!
//! Users walk session diff hunks one by one, mark individual hunks Accept (`a`)
//! or Reject (`r`), attach inline comments (`c`), and commit (`s` / `Enter`) to
//! surgically revert only rejected hunks while sending comments as one crisp
//! follow-up steering turn.

use ka_protocol::{Command, ReviewComment, ReviewHunk};

/// Per-hunk disposition inside `/review`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Keep this hunk (default).
    Accept,
    /// Surgically reverse-apply this hunk on commit.
    Reject,
}

/// Live state for `Modal::Review`.
#[derive(Debug, Clone)]
pub struct ReviewState {
    pub hunks: Vec<ReviewHunk>,
    pub verdicts: Vec<Verdict>,
    pub comments: Vec<Option<String>>,
    pub cursor: usize,
    pub scroll: usize,
    /// When `Some`, the user is typing an inline comment for `hunks[cursor]`.
    pub comment_draft: Option<String>,
}

impl ReviewState {
    pub fn new(hunks: Vec<ReviewHunk>) -> Self {
        let n = hunks.len();
        Self {
            hunks,
            verdicts: vec![Verdict::Accept; n],
            comments: vec![None; n],
            cursor: 0,
            scroll: 0,
            comment_draft: None,
        }
    }

    pub fn next(&mut self) {
        if self.cursor + 1 < self.hunks.len() {
            self.cursor += 1;
            self.scroll = 0;
        }
    }

    pub fn prev(&mut self) {
        if self.cursor > 0 {
            self.cursor -= 1;
            self.scroll = 0;
        }
    }

    pub fn set_verdict(&mut self, v: Verdict) {
        if let Some(slot) = self.verdicts.get_mut(self.cursor) {
            *slot = v;
        }
    }

    pub fn toggle_reject(&mut self) {
        if let Some(slot) = self.verdicts.get_mut(self.cursor) {
            *slot = match *slot {
                Verdict::Accept => Verdict::Reject,
                Verdict::Reject => Verdict::Accept,
            };
        }
    }

    pub fn start_comment(&mut self) {
        let existing = self
            .comments
            .get(self.cursor)
            .and_then(|c| c.clone())
            .unwrap_or_default();
        self.comment_draft = Some(existing);
    }

    pub fn save_comment(&mut self) {
        if let Some(draft) = self.comment_draft.take() {
            let trimmed = draft.trim().to_string();
            if let Some(slot) = self.comments.get_mut(self.cursor) {
                *slot = (!trimmed.is_empty()).then_some(trimmed);
            }
        }
    }

    pub fn cancel_comment(&mut self) {
        self.comment_draft = None;
    }

    pub fn counts(&self) -> (usize, usize, usize) {
        let rejected = self
            .verdicts
            .iter()
            .filter(|&&v| v == Verdict::Reject)
            .count();
        let accepted = self.verdicts.len().saturating_sub(rejected);
        let commented = self.comments.iter().filter(|c| c.is_some()).count();
        (accepted, rejected, commented)
    }

    /// Build the `Command::ReviewApply` payload (`None` when nothing was
    /// rejected and no comments were added).
    pub fn into_apply_command(&self) -> Option<Command> {
        let mut rejected = Vec::new();
        let mut comments = Vec::new();
        for (i, h) in self.hunks.iter().enumerate() {
            if self.verdicts.get(i) == Some(&Verdict::Reject) {
                rejected.push((h.file.clone(), h.hunk_index));
            }
            if let Some(Some(comment)) = self.comments.get(i) {
                let snippet: String = h
                    .lines
                    .iter()
                    .take(12)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("\n");
                comments.push(ReviewComment {
                    file: h.file.clone(),
                    header: h.header.clone(),
                    snippet,
                    comment: comment.clone(),
                });
            }
        }
        if rejected.is_empty() && comments.is_empty() {
            None
        } else {
            Some(Command::ReviewApply { rejected, comments })
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    fn sample_hunks() -> Vec<ReviewHunk> {
        vec![
            ReviewHunk {
                file: "src/a.rs".into(),
                hunk_index: 0,
                header: "@@ -1,2 +1,2 @@".into(),
                lines: vec!["-old".into(), "+new".into()],
            },
            ReviewHunk {
                file: "src/b.rs".into(),
                hunk_index: 0,
                header: "@@ -5,1 +5,2 @@".into(),
                lines: vec!["+added".into()],
            },
        ]
    }

    #[test]
    fn review_state_tracks_verdicts_and_comments() {
        let mut st = ReviewState::new(sample_hunks());
        assert!(st.into_apply_command().is_none());
        st.toggle_reject();
        st.next();
        st.start_comment();
        st.comment_draft = Some("use parking_lot".into());
        st.save_comment();
        assert_eq!(st.counts(), (1, 1, 1));
        match st.into_apply_command().unwrap() {
            Command::ReviewApply { rejected, comments } => {
                assert_eq!(rejected, vec![("src/a.rs".to_string(), 0)]);
                assert_eq!(comments.len(), 1);
                assert_eq!(comments[0].comment, "use parking_lot");
            }
            other => panic!("unexpected: {other:?}"),
        }
    }
}
