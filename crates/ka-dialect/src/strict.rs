//! Strict-schema normalization for OpenAI structured outputs.
//!
//! When `flags.strict_tools` is on, the OpenAI wires stamp `"strict": true`
//! on tool parameters. OpenAI strict mode then enforces, on EVERY object
//! schema in the tree (Chat Completions and Responses alike):
//!
//! - `additionalProperties: false` on every object;
//! - every property listed in `required`;
//! - optional properties expressed as nullable (`"type": ["T", "null"]`,
//!   an extra `{"type": "null"}` branch in `anyOf`, or — for enum
//!   properties, where a type-array widening still forbids null by
//!   intersection — `anyOf: [<enum node>, {"type": "null"}]`).
//!
//! Ka's hand schemas are written in plain JSON Schema (partial `required`,
//! no `additionalProperties`) and would 400 on every turn. This module
//! recursively rewrites them into strict-valid form. Anything outside the
//! keyword subset strict mode understands (`oneOf`, `$ref`, `allOf`,
//! `default`, open schemas with no type…) fails closed: the caller drops
//! `"strict": true` for that tool rather than shipping an invalid request.

use serde_json::{Map, Value};

/// Keywords we can safely carry into a strict schema. Anything else
/// (`oneOf`, `allOf`, `$ref`, `$defs`, `default`, `examples`, `pattern`,
/// `min*`/`max*`, …) is either rejected by strict mode or changes
/// semantics we cannot preserve → normalize fails.
const CARRIED_KEYS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "description",
    "anyOf",
];

/// Rewrite `schema` into OpenAI strict-mode form. Returns `None` when the
/// schema uses constructs strict mode cannot express, so the caller can
/// skip `"strict": true` instead of emitting an invalid request.
pub(crate) fn strict_schema(schema: &Value) -> Option<Value> {
    // OpenAI strict tool parameters must be an object schema at the root.
    let root_object = schema.get("type").and_then(Value::as_str) == Some("object")
        || schema.get("properties").is_some();
    if !root_object {
        return None;
    }
    normalize_node(schema)
}

/// Normalize one schema node. `nullable` is applied by the parent object
/// for its optional properties, never here.
fn normalize_node(schema: &Value) -> Option<Value> {
    let map = schema.as_object()?;
    for key in map.keys() {
        if !CARRIED_KEYS.contains(&key.as_str()) {
            return None;
        }
    }

    let mut out = map.clone();

    if let Some(any_of) = map.get("anyOf") {
        // Union: normalize every branch; the parent adds the null branch
        // for optional properties.
        let branches = any_of.as_array()?;
        let mut normalized = Vec::with_capacity(branches.len());
        for branch in branches {
            normalized.push(normalize_node(branch)?);
        }
        out.insert("anyOf".to_string(), Value::Array(normalized));
        out.remove("type");
        out.remove("properties");
        out.remove("required");
        out.remove("additionalProperties");
        out.remove("items");
        return Some(Value::Object(out));
    }

    let is_object = map
        .get("type")
        .and_then(Value::as_str)
        .map(|t| t == "object")
        // A node with `properties` but no explicit `type` is still an
        // object schema.
        .unwrap_or(false)
        || map.contains_key("properties");

    if is_object {
        // Open dictionaries (no `properties`) cannot exclude unknown
        // keys once additionalProperties:false is forced → fail closed.
        if !map.contains_key("properties") {
            return None;
        }
        out.insert("type".to_string(), Value::String("object".to_string()));
        // additionalProperties: false is mandatory in strict mode. A
        // schema-valued (non-bool) additionalProperties cannot be
        // normalized → fail closed.
        if let Some(ap) = map.get("additionalProperties") {
            if ap.as_bool() != Some(false) {
                return None;
            }
        }
        out.insert("additionalProperties".to_string(), Value::Bool(false));

        let mut properties = Map::new();
        if let Some(props) = map.get("properties").and_then(Value::as_object) {
            properties = props.clone();
        }
        let required = map
            .get("required")
            .and_then(Value::as_array)
            .map(|r| {
                r.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        let mut required_out = required.clone();
        let mut props_out = Map::new();
        for (name, def) in &properties {
            let normalized = normalize_node(def)?;
            let value = if required.iter().any(|r| r == name) {
                normalized
            } else {
                make_nullable(&normalized)?
            };
            props_out.insert(name.clone(), value);
            if !required.iter().any(|r| r == name) {
                required_out.push(name.clone());
            }
        }
        out.insert("properties".to_string(), Value::Object(props_out));
        out.insert(
            "required".to_string(),
            Value::Array(required_out.into_iter().map(Value::String).collect()),
        );
        out.remove("items");
        return Some(Value::Object(out));
    }

    // Arrays without `items` accept anything — strict mode cannot
    // express that → fail closed. This also catches a nullable type
    // array like `["array", "null"]` lacking `items`.
    let is_array = match map.get("type") {
        Some(Value::String(t)) => t == "array",
        Some(Value::Array(types)) => types.iter().any(|v| v.as_str() == Some("array")),
        _ => false,
    };
    if is_array && !map.contains_key("items") {
        return None;
    }

    // An empty (or non-array) enum constrains nothing validly; strict
    // mode rejects it → fail closed.
    if let Some(enum_vals) = map.get("enum") {
        match enum_vals.as_array() {
            Some(vals) if !vals.is_empty() => {}
            _ => return None,
        }
    }

    // Non-object node: still normalize `items` (arrays of objects/arrays).
    if let Some(items) = map.get("items") {
        out.insert("items".to_string(), normalize_node(items)?);
    }
    Some(Value::Object(out))
}

/// Make a normalized schema node nullable so strict mode permits absence:
/// `"type": "T"` → `["T", "null"]`, add `"null"` to an existing type
/// array, or append a `{"type": "null"}` branch to `anyOf`. An `enum`
/// node is wrapped as `anyOf: [<node untouched>, {"type": "null"}]` —
/// `enum` intersects the type union, so a type-array widening would
/// still forbid null and break constrained decoding of the optional
/// property. `None` when the node has no expressible type (open
/// schema) — fail closed.
fn make_nullable(schema: &Value) -> Option<Value> {
    if let Some(enum_vals) = schema.get("enum") {
        match enum_vals.as_array() {
            Some(vals) if !vals.is_empty() => {}
            _ => return None,
        }
        let mut wrapped = Map::new();
        if let Some(desc) = schema.get("description") {
            wrapped.insert("description".to_string(), desc.clone());
        }
        wrapped.insert(
            "anyOf".to_string(),
            Value::Array(vec![schema.clone(), serde_json::json!({ "type": "null" })]),
        );
        return Some(Value::Object(wrapped));
    }
    let mut out = schema.clone();
    let map = out.as_object_mut()?;
    if let Some(t) = map.get("type") {
        match t {
            Value::String(s) if s == "null" => return Some(out),
            Value::String(s) => {
                map.insert(
                    "type".to_string(),
                    Value::Array(vec![
                        Value::String(s.clone()),
                        Value::String("null".to_string()),
                    ]),
                );
                return Some(out);
            }
            Value::Array(types) => {
                let has_null = types
                    .iter()
                    .any(|v| v.as_str().map(|t| t == "null").unwrap_or(false));
                if !has_null {
                    let mut with_null = types.clone();
                    with_null.push(Value::String("null".to_string()));
                    map.insert("type".to_string(), Value::Array(with_null));
                }
                return Some(out);
            }
            _ => return None,
        }
    }
    if let Some(any_of) = map.get("anyOf").and_then(Value::as_array).cloned() {
        let has_null = any_of
            .iter()
            .any(|b| b.get("type").and_then(Value::as_str) == Some("null"));
        if !has_null {
            let mut branches = any_of;
            branches.push(serde_json::json!({"type": "null"}));
            map.insert("anyOf".to_string(), Value::Array(branches));
        }
        return Some(out);
    }
    None
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use serde_json::{Value, json};

    /// Assert the strict-mode invariants recursively: every object has
    /// `additionalProperties: false`, `required` covers all properties,
    /// and properties absent from the ORIGINAL required are nullable.
    fn assert_strict(schema: &Value, original: &Value) {
        if schema.get("properties").is_some()
            || schema.get("type").and_then(Value::as_str) == Some("object")
        {
            assert_eq!(schema["additionalProperties"], json!(false));
            let props = schema["properties"].as_object().expect("properties object");
            let required = schema["required"].as_array().expect("required array");
            for name in props.keys() {
                assert!(
                    required.iter().any(|r| r.as_str() == Some(name)),
                    "{name} missing from required"
                );
                let orig_required = original
                    .get("required")
                    .and_then(Value::as_array)
                    .map(|r| r.iter().filter_map(Value::as_str).any(|s| s == name))
                    .unwrap_or(false);
                let prop = &props[name];
                if !orig_required {
                    assert!(
                        is_nullable(prop),
                        "optional property {name} must be nullable: {prop}"
                    );
                }
                let orig_prop = original
                    .get("properties")
                    .and_then(Value::as_object)
                    .and_then(|p| p.get(name));
                // The enum domain survives normalization verbatim —
                // carried at the top level, or inside the nullable
                // anyOf wrapper — and an OPTIONAL enum must actually
                // allow null: a type-array widening beside an enum
                // without null still forbids null by intersection.
                if let Some(enum_vals) = orig_prop.and_then(|o| o.get("enum")) {
                    let branches = prop.get("anyOf").and_then(Value::as_array);
                    let kept = prop.get("enum") == Some(enum_vals)
                        || branches
                            .is_some_and(|a| a.iter().any(|b| b.get("enum") == Some(enum_vals)));
                    assert!(kept, "enum domain lost on {name}: {prop}");
                    assert!(
                        !enum_vals.as_array().is_some_and(|a| a.is_empty()),
                        "empty enum must fail closed, never normalize"
                    );
                    if !orig_required {
                        let allows_null = prop
                            .get("enum")
                            .and_then(Value::as_array)
                            .is_some_and(|a| a.iter().any(Value::is_null))
                            || branches.is_some_and(|a| {
                                a.iter().any(|b| {
                                    b.get("type").and_then(Value::as_str) == Some("null")
                                        || b.get("enum")
                                            .and_then(Value::as_array)
                                            .is_some_and(|a| a.iter().any(Value::is_null))
                                })
                            });
                        assert!(allows_null, "optional enum {name} must allow null: {prop}");
                    }
                }
                if let (Some(op), Some(orig)) =
                    (prop.as_object(), orig_prop.and_then(Value::as_object))
                {
                    for (k, v) in orig {
                        if k == "type"
                            || k == "anyOf"
                            || k == "enum"
                            || k == "additionalProperties"
                            || k == "required"
                            || k == "properties"
                            || k == "items"
                        {
                            continue;
                        }
                        assert_eq!(&op[k], v, "carried key {k} changed on {name}");
                    }
                }
                assert_strict(prop, orig_prop.unwrap_or(&Value::Null));
            }
        }
        if let Some(items) = schema.get("items") {
            let orig_items = original.get("items").unwrap_or(&Value::Null);
            assert_strict(items, orig_items);
        }
        if let Some(any_of) = schema.get("anyOf").and_then(Value::as_array) {
            let orig = original
                .get("anyOf")
                .and_then(Value::as_array)
                .map(|a| a.as_slice())
                .unwrap_or(&[]);
            for (branch, orig_branch) in any_of
                .iter()
                .zip(orig.iter().chain(std::iter::repeat(&Value::Null)))
            {
                assert_strict(branch, orig_branch);
            }
        }
    }

    fn is_nullable(schema: &Value) -> bool {
        match schema.get("type") {
            Some(Value::String(t)) => t == "null",
            Some(Value::Array(types)) => types.iter().any(|t| t.as_str() == Some("null")),
            _ => schema
                .get("anyOf")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .any(|b| b.get("type").and_then(Value::as_str) == Some("null"))
                })
                .unwrap_or(false),
        }
    }

    #[test]
    fn flat_object_gains_additional_properties_and_required() {
        let schema = json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "limit": { "type": "integer" }
            },
            "required": ["path"]
        });
        let out = strict_schema(&schema).expect("normalizes");
        assert_eq!(out["additionalProperties"], json!(false));
        assert_eq!(out["required"], json!(["path", "limit"]));
        assert_eq!(out["properties"]["path"]["type"], json!("string"));
        assert_eq!(
            out["properties"]["limit"]["type"],
            json!(["integer", "null"])
        );
        assert_strict(&out, &schema);
    }

    #[test]
    fn nested_objects_and_arrays_of_objects_normalize_recursively() {
        let schema = json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "ops": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": { "type": "string", "enum": ["replace", "insert_after", "delete"] },
                            "start": { "type": "string" },
                            "content": { "type": "string" }
                        },
                        "required": ["op"]
                    }
                },
                "edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "path": { "type": "string" },
                            "nested": {
                                "type": "object",
                                "properties": { "deep": { "type": "boolean" } }
                            }
                        },
                        "required": ["path"]
                    }
                }
            },
            "required": ["path"]
        });
        let out = strict_schema(&schema).expect("normalizes");
        let op_item = &out["properties"]["ops"]["items"];
        assert_eq!(op_item["additionalProperties"], json!(false));
        let required = op_item["required"].as_array().expect("required array");
        let mut names: Vec<&str> = required.iter().filter_map(Value::as_str).collect();
        names.sort_unstable();
        assert_eq!(names, ["content", "op", "start"]);
        assert_eq!(
            op_item["properties"]["op"]["enum"],
            json!(["replace", "insert_after", "delete"])
        );
        let deep = &out["properties"]["edits"]["items"]["properties"]["nested"];
        assert_eq!(deep["additionalProperties"], json!(false));
        assert_eq!(deep["required"], json!(["deep"]));
        assert_strict(&out, &schema);
    }

    #[test]
    fn anyof_union_normalizes_branches_and_optional_adds_null_branch() {
        let schema = json!({
            "type": "object",
            "properties": {
                "value": { "anyOf": [ { "type": "string" }, { "type": "integer" } ] }
            }
        });
        let out = strict_schema(&schema).expect("normalizes");
        let prop = &out["properties"]["value"];
        assert_eq!(
            prop["anyOf"],
            json!([{"type": "string"}, {"type": "integer"}, {"type": "null"}])
        );
        assert_strict(&out, &schema);
    }

    #[test]
    fn already_nullable_optional_property_is_untouched() {
        let schema = json!({
            "type": "object",
            "properties": { "limit": { "type": ["integer", "null"] } }
        });
        let out = strict_schema(&schema).expect("normalizes");
        assert_eq!(
            out["properties"]["limit"]["type"],
            json!(["integer", "null"])
        );
    }

    #[test]
    fn object_without_properties_fails_closed() {
        let schema = json!({
            "type": "object",
            "properties": {
                "args": { "type": "object", "description": "open dict" }
            },
            "required": ["args"]
        });
        assert!(
            strict_schema(&schema).is_none(),
            "an object property without `properties` must fail closed"
        );
    }

    #[test]
    fn array_without_items_fails_closed() {
        let schema = json!({
            "type": "object",
            "properties": { "ops": { "type": "array" } }
        });
        assert!(
            strict_schema(&schema).is_none(),
            "an array without `items` must fail closed"
        );
    }

    #[test]
    fn empty_enum_fails_closed() {
        let schema = json!({
            "type": "object",
            "properties": { "mode": { "type": "string", "enum": [] } }
        });
        assert!(
            strict_schema(&schema).is_none(),
            "an empty enum must fail closed"
        );
    }

    #[test]
    fn optional_enum_survives_nullable_encoding() {
        let schema = json!({
            "type": "object",
            "properties": {
                "agent": { "type": "string", "enum": ["quick", "deep"] }
            }
        });
        let out = strict_schema(&schema).expect("normalizes");
        let prop = &out["properties"]["agent"];
        assert_eq!(
            prop["anyOf"],
            json!([
                { "type": "string", "enum": ["quick", "deep"] },
                { "type": "null" }
            ]),
            "optional enum is nullable via a union branch: a type array \
             beside an unchanged enum would still forbid null"
        );
        assert!(
            prop.get("type").is_none(),
            "no type array beside an optional enum: {prop}"
        );
        assert_strict(&out, &schema);
    }

    #[test]
    fn required_enum_is_carried_without_nullability() {
        let schema = json!({
            "type": "object",
            "properties": {
                "action": { "type": "string", "enum": ["launch", "attach"] }
            },
            "required": ["action"]
        });
        let out = strict_schema(&schema).expect("normalizes");
        assert_eq!(
            out["properties"]["action"],
            json!({ "type": "string", "enum": ["launch", "attach"] }),
            "a required enum needs no null branch and stays untouched"
        );
        assert_strict(&out, &schema);
    }

    #[test]
    fn nullable_array_without_items_fails_closed() {
        let schema = json!({
            "type": "object",
            "properties": { "ops": { "type": ["array", "null"] } }
        });
        assert!(
            strict_schema(&schema).is_none(),
            "a nullable array without `items` must fail closed"
        );
    }

    #[test]
    fn unsupported_keywords_fail_closed() {
        for schema in [
            json!({ "type": "object", "properties": { "a": { "$ref": "#/x" } } }),
            json!({ "type": "object", "properties": { "a": { "type": "string", "default": "x" } } }),
            json!({ "type": "object", "properties": { "a": { "oneOf": [ { "type": "string" } ] } } }),
            json!({ "type": "object", "properties": { "a": { "allOf": [ { "type": "string" } ] } } }),
        ] {
            assert!(strict_schema(&schema).is_none(), "must refuse: {schema}");
        }
    }

    #[test]
    fn open_optional_property_fails_closed() {
        // No type and no anyOf: cannot express "optional but anything".
        let schema = json!({
            "type": "object",
            "properties": { "a": {} }
        });
        assert!(strict_schema(&schema).is_none());
    }

    #[test]
    fn object_valued_additional_properties_fail_closed() {
        let schema = json!({
            "type": "object",
            "properties": { "a": { "type": "string" } },
            "required": ["a"],
            "additionalProperties": { "type": "string" }
        });
        assert!(strict_schema(&schema).is_none());
    }

    #[test]
    fn non_object_root_is_refused() {
        assert!(strict_schema(&json!({ "type": "string" })).is_none());
    }
}
