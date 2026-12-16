//! Repairing JSON parser for streamed tool-call arguments. Providers emit
//! fragments that can end mid-string, mid-number, or with unbalanced
//! brackets; we close what's open and re-parse before giving up.

use serde_json::Value;

/// Best-effort parse of a possibly-truncated JSON object. Returns `{}` for
/// empty/garbage input rather than failing — an unparsable argument set is
/// a model bug, not a reason to crash the turn.
pub fn repair_json(raw: &str) -> Value {
    let s = raw.trim();
    if s.is_empty() {
        return Value::Object(Default::default());
    }
    if let Ok(v) = serde_json::from_str::<Value>(s) {
        return v;
    }
    // Complete whatever token the stream died in (a cut key, literal,
    // number or `\u` escape), then close what is still open.
    let repaired = complete_truncated(s);
    if let Ok(v) = serde_json::from_str::<Value>(&repaired) {
        return v;
    }
    // Truncated right after a key's CLOSING quote (`{"a": 1, "b"`): the
    // key is complete but its `: value` never came. Complete the pair
    // and re-close before salvage.
    if s.ends_with('"') && !quote_escaped(s, s.len() - 1) {
        let completed = close_open(&format!("{s}: null"));
        if let Ok(v) = serde_json::from_str::<Value>(&completed) {
            return v;
        }
    }
    // A trailing ESCAPED quote means the stream died inside a key string
    // (`{"a": 1, "b\` + `"`): the quote above cannot be a closing one, so
    // close the string first, then complete the dangling pair.
    if s.ends_with('"') && quote_escaped(s, s.len() - 1) {
        let completed = close_open(&format!("{s}\": null"));
        if let Ok(v) = serde_json::from_str::<Value>(&completed) {
            return v;
        }
    }
    // Last resort: salvage `key: "value"` pairs by wrapping and closing.
    // A prefix that already opens an object must be closed, not re-wrapped
    // (double-`{` never parses).
    let stripped = strip_trailing_garbage(s);
    let salvaged = if stripped.starts_with('{') {
        close_open(&stripped)
    } else {
        format!("{{{stripped}}}")
    };
    serde_json::from_str::<Value>(&salvaged).unwrap_or(Value::Object(Default::default()))
}

/// Is the quote at `quote_end` escaped? Only an ODD run of
/// backslashes escapes it — `\\"` is an escaped backslash followed
/// by a real closing quote.
fn quote_escaped(s: &str, quote_end: usize) -> bool {
    s.as_bytes()[..quote_end]
        .iter()
        .rev()
        .take_while(|b| **b == b'\\')
        .count()
        % 2
        == 1
}

const MAX_NESTING_DEPTH: usize = 128;

/// Where a scan of the text leaves the parser.
struct Scan {
    /// Open containers, outermost first (capped at [`MAX_NESTING_DEPTH`]).
    stack: Vec<char>,
    /// A string is open at the end of the text.
    in_string: bool,
    /// The open string began as an object KEY — the stream died before
    /// its `: value` arrived, so the whole pair never started.
    open_key: bool,
    /// Byte offset of the open string's opening quote.
    string_start: usize,
}

fn scan(s: &str) -> Scan {
    let mut stack: Vec<char> = Vec::new();
    // per container: the next token is an object key
    let mut key_next: Vec<bool> = Vec::new();
    let mut in_string = false;
    let mut escape = false;
    let mut open_key = false;
    let mut string_start = 0;
    for (at, ch) in s.char_indices() {
        if in_string {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => {
                in_string = true;
                string_start = at;
                open_key = key_next.last() == Some(&true);
            }
            '{' | '[' => {
                if stack.len() < MAX_NESTING_DEPTH {
                    stack.push(ch);
                    key_next.push(ch == '{');
                }
            }
            '}' if stack.last() == Some(&'{') => {
                stack.pop();
                key_next.pop();
            }
            ']' if stack.last() == Some(&'[') => {
                stack.pop();
                key_next.pop();
            }
            ':' => {
                if let Some(last) = key_next.last_mut() {
                    *last = false;
                }
            }
            ',' => {
                if stack.last() == Some(&'{')
                    && let Some(last) = key_next.last_mut()
                {
                    *last = true;
                }
            }
            _ => {}
        }
    }
    Scan {
        stack,
        in_string,
        open_key: in_string && open_key,
        string_start,
    }
}

/// Complete a stream that died mid-token, then close what is open. A
/// partial KEY is dropped with its separator (the pair never started:
/// `{"a": 1, "b` → `{"a": 1}`, never `{}`); a partial VALUE keeps what
/// arrived, minus a dangling `\`, a cut `\uXX` escape or the lone high
/// surrogate its low half never followed; a cut bare literal completes
/// (`tru` → `true`); a cut number falls back to its last valid prefix
/// (`1e-` → `1`).
fn complete_truncated(s: &str) -> String {
    let scan = scan(s);
    if scan.in_string {
        if scan.open_key {
            let mut cut = s.to_string();
            cut.truncate(scan.string_start);
            return close_open(&cut);
        }
        return close_open(&trim_partial_escape(s));
    }
    close_open(&complete_tail_token(s))
}

/// Drop the unterminated tail of an open string: a dangling `\`, a
/// `\u` escape with fewer than four hex digits, and a high surrogate
/// whose low half was the cut escape.
fn trim_partial_escape(s: &str) -> String {
    if s.ends_with('\\') && !quote_escaped(s, s.len() - 1) {
        return s[..s.len() - 1].to_string();
    }
    // `\u`, `\uH`, `\uHH`, `\uHHH` — a full `\uHHHH` is complete
    for len in (2..=5).rev() {
        let Some(start) = s.len().checked_sub(len) else {
            continue;
        };
        if !s.is_char_boundary(start) || !s[start..].bytes().all(|b| b.is_ascii()) {
            continue;
        }
        let tail = &s[start..];
        if tail.starts_with("\\u")
            && tail[2..].bytes().all(|b| b.is_ascii_hexdigit())
            && !quote_escaped(s, start)
        {
            let mut out = s[..start].to_string();
            if let Some(head) = out.len().checked_sub(6)
                && out.is_char_boundary(head)
                && out[head..].starts_with("\\u")
                && out[head + 2..].bytes().all(|b| b.is_ascii_hexdigit())
                && !quote_escaped(&out, head)
                && matches!(out.as_bytes()[head + 2], b'd' | b'D')
                && matches!(
                    out.as_bytes()[head + 3],
                    b'8'..=b'9' | b'a'..=b'b' | b'A'..=b'B'
                )
            {
                out.truncate(head);
            }
            return out;
        }
    }
    s.to_string()
}

/// Complete the bare token the stream died in (only outside a string):
/// a cut `true`/`false`/`null` completes, a cut number (`1e`, `1e-`,
/// `1.`, a bare `-`) falls back to its longest valid prefix — `null`
/// when nothing of it is valid. Anything else is returned unchanged.
fn complete_tail_token(s: &str) -> String {
    let boundary = |before: &str| {
        before
            .chars()
            .next_back()
            .is_none_or(|c| c.is_whitespace() || matches!(c, ':' | ',' | '['))
    };
    let num_start = s
        .char_indices()
        .rev()
        .find(|(_, c)| !(c.is_ascii_digit() || matches!(c, 'e' | 'E' | '+' | '-' | '.')))
        .map_or(0, |(i, c)| i + c.len_utf8());
    if num_start < s.len() && boundary(&s[..num_start]) {
        let token = &s[num_start..];
        let mut end = token.len();
        while end > 0 && serde_json::from_str::<serde_json::Number>(&token[..end]).is_err() {
            end -= 1;
        }
        if end < token.len() {
            return format!(
                "{}{}",
                &s[..num_start],
                if end == 0 { "null" } else { &token[..end] }
            );
        }
        return s.to_string();
    }
    let lit_start = s
        .char_indices()
        .rev()
        .find(|(_, c)| !c.is_ascii_lowercase())
        .map_or(0, |(i, c)| i + c.len_utf8());
    let tail = &s[lit_start..];
    if !tail.is_empty() && boundary(&s[..lit_start]) {
        for word in ["true", "false", "null"] {
            if tail.len() < word.len() && word.starts_with(tail) {
                return format!("{}{word}", &s[..lit_start]);
            }
        }
    }
    s.to_string()
}

fn close_open(s: &str) -> String {
    let scan = scan(s);
    let mut out = s.to_string();
    if scan.in_string {
        // a dangling `\` must go or it would escape the closing quote
        out = trim_partial_escape(&out);
        out.push('"');
    } else {
        // Drop a trailing fragment that cannot be part of a complete
        // value: e.g. `"key": 12.` or a trailing `,`.
        loop {
            let trimmed = out.trim_end();
            if trimmed.ends_with(',') {
                out.truncate(trimmed.len() - 1);
                continue;
            }
            if trimmed.ends_with(':') {
                // dangling key — drop the key entirely is hard; neutralize value
                out.truncate(trimmed.len());
                out.push_str(" null");
                continue;
            }
            if trimmed.ends_with('.') {
                out.truncate(trimmed.len() - 1);
                continue;
            }
            break;
        }
    }
    let mut stack = scan.stack;
    while let Some(open) = stack.pop() {
        out.push(match open {
            '{' => '}',
            _ => ']',
        });
    }
    out
}

fn strip_trailing_garbage(s: &str) -> String {
    // Cut at the last complete `"..."` pair boundary we can find.
    match s.rfind('"') {
        Some(pos) if pos > 0 && !quote_escaped(s, pos) => s[..=pos].to_string(),
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;

    #[test]
    fn valid_json_passes_through() {
        let v = repair_json("{\"a\": 1}");
        assert_eq!(v.get("a").and_then(Value::as_i64), Some(1));
    }

    #[test]
    fn empty_becomes_empty_object() {
        assert!(repair_json("").as_object().unwrap().is_empty());
        assert!(repair_json("   ").as_object().unwrap().is_empty());
    }

    #[test]
    fn closes_unbalanced_braces_and_trailing_comma() {
        let v = repair_json("{\"path\": \"src/main.rs\",");
        assert_eq!(v.get("path").and_then(Value::as_str), Some("src/main.rs"));
    }

    #[test]
    fn closes_open_string() {
        let v = repair_json("{\"note\": \"half written");
        assert_eq!(v.get("note").and_then(Value::as_str), Some("half written"));
    }

    #[test]
    fn nested_containers_closed() {
        let v = repair_json("{\"outer\": {\"inner\": [1, 2");
        let inner = v
            .get("outer")
            .unwrap()
            .get("inner")
            .cloned()
            .unwrap_or_default();
        assert!(inner.is_array());
    }

    #[test]
    fn garbage_becomes_empty_object() {
        assert!(
            repair_json("total nonsense !!")
                .as_object()
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn dangling_key_neutralized() {
        let v = repair_json("{\"a\": 1, \"b\":");
        assert_eq!(v.get("a").and_then(Value::as_i64), Some(1));
    }

    #[test]
    fn truncated_mid_key_preserves_earlier_pairs() {
        // stream cut after the key but before the colon
        let v = repair_json("{\"a\": 1, \"b\"");
        assert_eq!(v.get("a").and_then(Value::as_i64), Some(1));
    }

    #[test]
    fn salvage_does_not_double_open() {
        // close_open cannot fix the juxtaposed garbage; salvage must close
        // the existing `{`, not wrap a second one around it
        let v = repair_json("{\"cmd\": \"run\" trailing junk");
        assert_eq!(v.get("cmd").and_then(Value::as_str), Some("run"));
    }

    #[test]
    fn escaped_backslash_before_quote_is_a_real_quote() {
        // `\\"` is an escaped backslash followed by a REAL closing quote:
        // the key `b\` is complete and only the `: value` was cut. The old
        // single-char lookbehind saw `\"` and wrongly skipped the fix-up,
        // collapsing the whole repair to `{}`.
        let v = repair_json(r#"{"a":1,"b\\""#);
        assert_eq!(v.get("a").and_then(Value::as_i64), Some(1));
        assert_eq!(v.get("b\\").and_then(Value::as_null), Some(()));
    }

    #[test]
    fn quote_escaped_counts_the_backslash_run() {
        assert!(quote_escaped("\\\"", 1)); // one backslash escapes
        assert!(!quote_escaped("\\\\\"", 2)); // escaped backslash + real quote
        assert!(quote_escaped("\\\\\\\"", 3)); // three: escapes
        assert!(!quote_escaped("\"", 0)); // bare quote
    }

    #[test]
    fn partial_key_is_dropped_with_its_separator() {
        // the stream died inside a key string: the pair never started, so
        // salvage keeps every complete pair instead of collapsing to `{}`
        let v = repair_json(r#"{"a": 1, "b"#);
        assert_eq!(v, serde_json::json!({"a": 1}));
        // a partial key as the very first entry leaves an empty object
        assert_eq!(repair_json(r#"{"ke"#), serde_json::json!({}));
        // nested: the outer pairs and containers survive
        let v = repair_json(r#"{"a": {"x": 1, "y"#);
        assert_eq!(v, serde_json::json!({"a": {"x": 1}}));
        // an escaped quote INSIDE the partial key still reads as one key
        let v = repair_json(r#"{"a": 1, "b\"c"#);
        assert_eq!(v, serde_json::json!({"a": 1}));
        // a partial VALUE keeps its text — only a key is ever dropped
        let v = repair_json(r#"{"a": "half"#);
        assert_eq!(v, serde_json::json!({"a": "half"}));
    }

    #[test]
    fn trailing_comma_inside_a_cut_value_string_survives() {
        // the comma belongs to the string being written, not to the object
        let v = repair_json(r#"{"note": "a, b,"#);
        assert_eq!(v, serde_json::json!({"note": "a, b,"}));
    }

    #[test]
    fn truncated_bare_literals_complete() {
        for (cut, want) in [
            (r#"{"a": t"#, serde_json::json!(true)),
            (r#"{"a": tru"#, serde_json::json!(true)),
            (r#"{"a": f"#, serde_json::json!(false)),
            (r#"{"a": fals"#, serde_json::json!(false)),
            (r#"{"a": n"#, serde_json::Value::Null),
            (r#"{"a": nul"#, serde_json::Value::Null),
        ] {
            assert_eq!(repair_json(cut)["a"], want, "{cut}");
        }
        // earlier pairs survive the completion
        assert_eq!(
            repair_json(r#"{"a": 1, "b": tru"#),
            serde_json::json!({"a": 1, "b": true})
        );
        // inside an array too
        assert_eq!(repair_json(r#"[1, fals"#), serde_json::json!([1, false]));
        // a complete literal is not touched
        assert_eq!(
            repair_json(r#"{"a": true, "#),
            serde_json::json!({"a": true})
        );
    }

    #[test]
    fn truncated_numbers_fall_back_to_the_valid_prefix() {
        for (cut, want) in [
            (r#"{"a": 1e"#, serde_json::json!(1)),
            (r#"{"a": 1e-"#, serde_json::json!(1)),
            (r#"{"a": 1e+"#, serde_json::json!(1)),
            (r#"{"a": 1."#, serde_json::json!(1)),
            (r#"{"a": 2.5e"#, serde_json::json!(2.5)),
            (r#"{"a": 12"#, serde_json::json!(12)),
        ] {
            assert_eq!(repair_json(cut), serde_json::json!({"a": want}), "{cut}");
        }
        // a bare sign carries no value at all
        assert_eq!(repair_json(r#"{"a": -"#), serde_json::json!({"a": null}));
        assert_eq!(
            repair_json(r#"{"a": 1, "b": 1e"#),
            serde_json::json!({"a": 1, "b": 1})
        );
        assert_eq!(repair_json(r#"[1, 2."#), serde_json::json!([1, 2]));
    }

    #[test]
    fn truncated_unicode_escapes_are_dropped() {
        // a `\u` with fewer than four hex digits cannot stand
        assert_eq!(repair_json(r#"{"a": "\u4e"#), serde_json::json!({"a": ""}));
        assert_eq!(repair_json(r#"{"a": "x\u4"#), serde_json::json!({"a": "x"}));
        assert_eq!(
            repair_json(r#"{"a": "\uD83D"#),
            serde_json::json!({"a": ""})
        );
        assert_eq!(repair_json(r#"{"a": "\u"#), serde_json::json!({"a": ""}));
        // a high surrogate whose low half was the cut escape goes too
        assert_eq!(
            repair_json(r#"{"a": "\ud83d\ude0"#),
            serde_json::json!({"a": ""})
        );
        // a complete pair survives untouched
        assert_eq!(
            repair_json(r#"{"a": "\ud83d\ude00"#),
            serde_json::json!({"a": "😀"})
        );
        // an escaped backslash before a literal `u` is not an escape
        assert_eq!(
            repair_json(r#"{"a": "\\u12"#),
            serde_json::json!({"a": "\\u12"})
        );
    }

    // ---- hand-rolled property/fuzz tests (no new dependencies) ----

    /// Fixed-seed xorshift64* PRNG: deterministic across runs and machines.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            // xorshift cannot escape a zero state.
            Self(seed | 1)
        }

        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next_u64() % n
        }

        fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
            xs[self.below(xs.len() as u64) as usize]
        }
    }

    const SEEDS: [u64; 3] = [
        0x9E37_79B9_7F4A_7C15,
        0xDEAD_BEEF_CAFE_F00D,
        0x0123_4567_89AB_CDEF,
    ];

    /// Charset of a JSON-ish stream: structure, quotes, escapes, digits.
    const JUNK_CHARS: &[char] = &[
        '{', '}', '[', ']', '"', ':', ',', '\\', ' ', 'a', 'b', 'c', '0', '1', '\n',
    ];

    fn random_text(rng: &mut Rng, max_len: usize) -> String {
        let len = rng.below(max_len as u64 + 1) as usize;
        (0..len).map(|_| rng.pick(JUNK_CHARS)).collect()
    }

    /// String payloads that stress escaping, including non-ASCII.
    const STRING_CHARS: &[char] = &[
        'a', 'Z', '0', ' ', '"', '\\', '\n', '\t', '/', '\u{7f}', 'é', 'ß', '中', '😀',
    ];

    fn gen_string(rng: &mut Rng) -> String {
        let len = rng.below(12) as usize;
        (0..len).map(|_| rng.pick(STRING_CHARS)).collect()
    }

    fn gen_number(rng: &mut Rng) -> Value {
        match rng.below(4) {
            0 => Value::from(rng.below(2_000_001) as i64 - 1_000_000),
            1 => Value::from(-(rng.below(1_000_000) as i64)),
            // Short (< 15 significant digit) decimals only: serde_json's
            // default float parser (feature `float_roundtrip` is off) is not
            // bit-exact for 17-digit shortest representations.
            2 => {
                let magnitude = rng.below(1_000_000) as f64 / 1000.0;
                Value::from(if rng.below(2) == 0 {
                    -magnitude
                } else {
                    magnitude
                })
            }
            _ => Value::from(rng.next_u64()),
        }
    }

    fn gen_value(rng: &mut Rng, depth: u32) -> Value {
        // Depth <= 4; at the limit only leaves are emitted.
        let choice = rng.below(if depth >= 4 { 4 } else { 7 });
        match choice {
            0 => Value::Null,
            1 => Value::Bool(rng.below(2) == 0),
            2 | 3 => gen_number(rng),
            4 => Value::String(gen_string(rng)),
            5 => {
                let len = rng.below(4);
                Value::Array((0..len).map(|_| gen_value(rng, depth + 1)).collect())
            }
            _ => {
                let len = rng.below(4);
                let mut map = serde_json::Map::new();
                for _ in 0..len {
                    map.insert(gen_string(rng), gen_value(rng, depth + 1));
                }
                Value::Object(map)
            }
        }
    }

    #[test]
    fn identity_on_valid_documents() {
        for seed in SEEDS {
            let mut rng = Rng::new(seed);
            for _ in 0..150 {
                let v = gen_value(&mut rng, 0);
                let text = v.to_string();
                assert_eq!(repair_json(&text), v, "seed={seed} text={text}");
            }
        }
    }

    #[test]
    fn no_panic_on_every_char_boundary_prefix() {
        for seed in SEEDS {
            let mut rng = Rng::new(seed);
            let mut docs: Vec<String> = (0..18).map(|_| random_text(&mut rng, 200)).collect();
            for _ in 0..6 {
                docs.push(gen_value(&mut rng, 0).to_string());
            }
            for doc in &docs {
                // Every char boundary is a valid `&str` slice point.
                for (i, _) in doc.char_indices().take(200) {
                    let _ = repair_json(&doc[..i]);
                }
                let _ = repair_json(doc);
            }
        }
    }

    #[test]
    fn escaped_quote_never_collapses_object() {
        // `{"k":1,"` + n backslashes + `"`: whether the trailing quote is
        // escaped (odd n) or real (even n), the earlier pair must survive.
        for n in 1..=8 {
            let input = format!("{{\"k\":1,\"{}\"", "\\".repeat(n));
            let v = repair_json(&input);
            assert_eq!(
                v.get("k").and_then(Value::as_i64),
                Some(1),
                "n={n} input={input:?} repaired={v}"
            );
        }
    }

    #[test]
    fn escaped_string_values_round_trip() {
        const CHARS: &[char] = &['a', '"', '\\'];
        for seed in SEEDS {
            let mut rng = Rng::new(seed);
            for _ in 0..150 {
                let len = rng.below(10);
                let s: String = (0..len).map(|_| rng.pick(CHARS)).collect();
                let encoded = serde_json::to_string(&s).unwrap();
                let inner = &encoded[1..encoded.len() - 1];
                let doc = format!("{{\"k\":\"{inner}\"}}");
                let v = repair_json(&doc);
                assert_eq!(
                    v.get("k").and_then(Value::as_str),
                    Some(s.as_str()),
                    "seed={seed} doc={doc}"
                );
            }
        }
    }

    #[test]
    fn junk_fuzz_never_panics() {
        for seed in SEEDS {
            let mut rng = Rng::new(seed);
            for _ in 0..500 {
                let s = random_text(&mut rng, 200);
                let _ = repair_json(&s);
            }
        }
    }

    #[test]
    fn trailing_odd_and_even_backslashes_in_open_string() {
        // Odd trailing backslash inside an open string must be stripped before
        // closing the quote so the repaired JSON is valid.
        let v1 = repair_json(r#"{"a": "foo\"#);
        assert_eq!(v1.get("a").and_then(Value::as_str), Some("foo"));

        // Even trailing backslashes represent literal backslash(es) and stay intact.
        let v2 = repair_json(r#"{"a": "foo\\"#);
        assert_eq!(v2.get("a").and_then(Value::as_str), Some(r"foo\"));

        // 3 backslashes: 2 form one literal `\`, the 3rd dangling `\` is stripped.
        let v3 = repair_json(r#"{"a": "foo\\\"#);
        assert_eq!(v3.get("a").and_then(Value::as_str), Some(r"foo\"));

        // 4 backslashes: 2 literal `\\`.
        let v4 = repair_json(r#"{"a": "foo\\\\"#);
        assert_eq!(v4.get("a").and_then(Value::as_str), Some(r"foo\\"));
    }

    #[test]
    fn deep_nesting_is_capped_and_does_not_amplify() {
        let deep = "{".repeat(500);
        let repaired = close_open(&deep);
        assert!(
            repaired.len() <= deep.len() + MAX_NESTING_DEPTH,
            "closing brackets must be capped at {MAX_NESTING_DEPTH}"
        );
        // repair_json must not panic and falls back cleanly to `{}`.
        let v = repair_json(&deep);
        assert!(v.is_object());
    }
}
