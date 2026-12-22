//! WP-15 integration contracts: pure-Rust `.xlsx`, `.docx` and
//! `.sqlite`/`.sqlite3`/`.db` readers wired through the `read` hand —
//! semantic rendering, offset/limit windows, `spill://` overflow,
//! zip-bomb caps, corrupt-file errors, and no edit-ledger minting.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ka_engine::hands::read::ReadHand;
use ka_engine::hands::{Hand, HandContext, Ledger, Spill, jobs::JobTable, snapshots::Snapshots};
use ka_engine::readers::fixtures as fx;
use serde_json::json;

fn ctx_for(dir: &Path) -> HandContext {
    HandContext {
        extra_dirs: Vec::new(),
        cwd: dir.to_path_buf(),
        ledger: Arc::new(parking_lot::Mutex::new(Ledger::default())),
        spill: Arc::new(Spill::new()),
        snapshots: Arc::new(parking_lot::Mutex::new(Snapshots::inert())),
        jobs: Arc::new(JobTable::new()),
        bash_background_ms: 0,
        bash_output_filter: true,
        max_image_mb: 5,
        web_allow_private: false,
        sandbox: ka_sandbox::Policy::Off,
        shell_env: Default::default(),
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ka-wp15-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn col_letter(mut index: u32) -> String {
    let mut out = Vec::new();
    loop {
        out.push(b'A' + (index % 26) as u8);
        if index < 26 {
            break;
        }
        index = index / 26 - 1;
    }
    out.reverse();
    String::from_utf8(out).unwrap()
}

fn xlsx_fixture() -> Vec<u8> {
    let shared = fx::sst(&[
        "<t>Name</t>",
        "<r><rPr><b/></rPr><t>Alice</t></r><r><t> &amp; Bob</t></r>",
        "<t>Note &lt;1&gt;</t>",
    ]);
    let people = fx::worksheet(
        "<row r=\"1\"><c r=\"A1\" t=\"s\"><v>0</v></c><c r=\"B1\" t=\"s\"><v>1</v></c></row>\
         <row r=\"2\"><c r=\"A2\" t=\"s\"><v>2</v></c><c r=\"D2\" t=\"inlineStr\"><is><t>sparse &amp; inline</t></is></c></row>\
         <row r=\"3\"><c r=\"B3\"><v>42</v></c><c r=\"C3\" t=\"b\"><v>1</v></c><c r=\"E3\" t=\"str\"><f>CONCAT(A1)</f><v>cached</v></c><c r=\"F3\"><f>SUM(B3:C3)</f></c></row>\
         <row r=\"4\"><c r=\"A4\" t=\"e\"><v>#N/A</v></c><c r=\"B4\" t=\"b\"><v>0</v></c></row>",
    );
    let totals = fx::worksheet(
        "<row r=\"1\"><c r=\"A1\" t=\"inlineStr\"><is><t>Metric</t></is></c><c r=\"B1\" t=\"inlineStr\"><is><t>Value</t></is></c></row>\
         <row r=\"2\"><c r=\"A2\" t=\"inlineStr\"><is><t>Total</t></is></c><c r=\"B2\"><v>12.5</v></c></row>",
    );
    let workbook = fx::workbook(&[("People &amp; Pay", "rId1"), ("Totals", "rId2")]);
    let rels = fx::workbook_rels(&[
        ("rId1", "/xl/worksheets/sheet1.xml"),
        ("rId2", "worksheets/sheet2.xml"),
    ]);
    fx::ooxml(&[
        (
            "[Content_Types].xml",
            "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\"/>",
        ),
        ("xl/workbook.xml", &workbook),
        ("xl/_rels/workbook.xml.rels", &rels),
        ("xl/sharedStrings.xml", &shared),
        ("xl/worksheets/sheet1.xml", &people),
        ("xl/worksheets/sheet2.xml", &totals),
    ])
}

fn docx_fixture() -> Vec<u8> {
    let body = "\
<w:p><w:pPr><w:pStyle w:val=\"Title\"/></w:pPr><w:r><w:t>Quarterly &amp; Annual Report</w:t></w:r></w:p>\
<w:p><w:pPr><w:pStyle w:val=\"Heading2\"/></w:pPr><w:r><w:t>Revenue &lt;plan&gt;</w:t></w:r></w:p>\
<w:p><w:r><w:t>Revenue &lt;plan&gt; &amp; costs</w:t></w:r><w:r><w:footnoteReference w:id=\"1\"/></w:r></w:p>\
<w:p><w:pPr><w:numPr><w:ilvl w:val=\"0\"/></w:numPr></w:pPr><w:r><w:t>first bullet</w:t></w:r></w:p>\
<w:p><w:pPr><w:numPr><w:ilvl w:val=\"1\"/></w:numPr></w:pPr><w:r><w:t>nested bullet</w:t></w:r></w:p>\
<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Item</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Amount</w:t></w:r></w:p></w:tc></w:tr>\
<w:tr><w:tc><w:p><w:r><w:t>Coffee | tea</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>4</w:t></w:r></w:p></w:tc></w:tr></w:tbl>";
    let footnotes = "<w:footnotes xmlns:w=\"u\">\
<w:footnote w:type=\"separator\" w:id=\"-1\"><w:p><w:r><w:separator/></w:r></w:p></w:footnote>\
<w:footnote w:id=\"1\"><w:p><w:r><w:t>Budget note &amp; caveat</w:t></w:r></w:p></w:footnote></w:footnotes>";
    let document = fx::document(body);
    fx::ooxml(&[
        ("word/document.xml", &document),
        ("word/footnotes.xml", footnotes),
    ])
}

fn sqlite_fixture() -> Vec<u8> {
    let users = fx::SqlObject::table(
        "users",
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, score REAL, payload BLOB, note TEXT)",
        (1..=7)
            .map(|i| {
                vec![
                    fx::Val::Null,
                    fx::Val::text(&format!("user{i}")),
                    fx::Val::Real(i as f64 / 2.0),
                    if i == 3 {
                        fx::Val::blob(16)
                    } else {
                        fx::Val::Null
                    },
                    if i % 2 == 0 {
                        fx::Val::text("even & noted")
                    } else {
                        fx::Val::Null
                    },
                ]
            })
            .collect(),
    )
    .rows_per_page(3);
    let long = "L".repeat(3000);
    let events = fx::SqlObject::table(
        "events",
        "CREATE TABLE events (id INTEGER PRIMARY KEY, body TEXT)",
        vec![
            vec![fx::Val::Null, fx::Val::text(&long)],
            vec![fx::Val::Null, fx::Val::text("short")],
        ],
    );
    let idx = fx::SqlObject::index(
        "idx_users_name",
        "users",
        "CREATE INDEX idx_users_name ON users(name)",
        (1..=7)
            .map(|i| vec![fx::Val::text(&format!("user{i}")), fx::Val::Int(i)])
            .collect(),
    );
    let view = fx::SqlObject::other(
        "view",
        "user_names",
        "users",
        "CREATE VIEW user_names AS SELECT name FROM users",
    );
    fx::sqlite_db(&[users, events, idx, view])
}

#[tokio::test]
async fn xlsx_renders_sheets_cells_sparse_entities_and_windowing_without_minting() {
    let dir = temp_dir("xlsx");
    let path = dir.join("report.xlsx");
    std::fs::write(&path, xlsx_fixture()).unwrap();
    let ctx = ctx_for(&dir);

    let out = ReadHand
        .execute(&json!({"path": "report.xlsx"}), &ctx)
        .await;
    assert!(!out.is_error, "{}", out.content);
    for needle in [
        "# Workbook (2 sheets)",
        "## Sheet: People & Pay (4 rows × 6 cols)",
        "| Name | Alice & Bob |  |  |  |  |",
        "| Note <1> |  |  | sparse & inline |  |  |",
        "|  | 42 | TRUE |  | cached | =SUM(B3:C3) |",
        "| #N/A | FALSE |  |  |  |  |",
        "## Sheet: Totals (2 rows × 2 cols)",
        "| Total | 12.5 |",
    ] {
        assert!(
            out.content.contains(needle),
            "missing {needle:?} in:\n{}",
            out.content
        );
    }
    assert!(
        !ctx.ledger.lock().is_tracked(&path),
        "xlsx reads must not mint the edit ledger"
    );

    // offset/limit windows the rendered markdown lines
    let window = ReadHand
        .execute(
            &json!({"path": "report.xlsx", "offset": 3, "limit": 2}),
            &ctx,
        )
        .await;
    assert!(!window.is_error, "{}", window.content);
    assert!(
        window
            .content
            .starts_with("3\t## Sheet: People & Pay (4 rows × 6 cols)\n"),
        "{}",
        window.content
    );
    assert!(
        window.content.contains("4\t| Name | Alice & Bob |"),
        "{}",
        window.content
    );
    assert!(
        window.content.contains("[...2 of "),
        "window footer: {}",
        window.content
    );
    assert!(!window.content.contains("Totals"), "{}", window.content);

    // an explicit archive member still reads the raw XML, never minting
    let raw = ReadHand
        .execute(
            &json!({"path": "report.xlsx", "archive_entry": "xl/workbook.xml"}),
            &ctx,
        )
        .await;
    assert!(!raw.is_error, "{}", raw.content);
    assert!(raw.content.contains("<workbook"), "{}", raw.content);
    assert!(
        raw.content.contains("sheet name=\"People &amp; Pay\""),
        "{}",
        raw.content
    );
    assert!(!ctx.ledger.lock().is_tracked(&path));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn docx_renders_headings_lists_tables_footnotes_and_windowing_without_minting() {
    let dir = temp_dir("docx");
    let path = dir.join("brief.docx");
    std::fs::write(&path, docx_fixture()).unwrap();
    let ctx = ctx_for(&dir);

    let out = ReadHand.execute(&json!({"path": "brief.docx"}), &ctx).await;
    assert!(!out.is_error, "{}", out.content);
    for needle in [
        "# Quarterly & Annual Report",
        "## Revenue <plan>",
        "Revenue <plan> & costs[^1]",
        "- first bullet\n",
        "  - nested bullet",
        "| Item | Amount |",
        "| --- | --- |",
        "| Coffee \\| tea | 4 |",
        "## Footnotes",
        "[^1]: Budget note & caveat",
    ] {
        assert!(
            out.content.contains(needle),
            "missing {needle:?} in:\n{}",
            out.content
        );
    }
    assert!(
        !ctx.ledger.lock().is_tracked(&path),
        "docx reads must not mint the edit ledger"
    );

    let window = ReadHand
        .execute(
            &json!({"path": "brief.docx", "offset": 1, "limit": 1}),
            &ctx,
        )
        .await;
    assert!(!window.is_error, "{}", window.content);
    assert!(
        window
            .content
            .starts_with("1\t# Quarterly & Annual Report\n"),
        "{}",
        window.content
    );
    assert!(window.content.contains("[...1 of "), "{}", window.content);
    assert!(!window.content.contains("Revenue"), "{}", window.content);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn sqlite_renders_schema_counts_samples_blobs_and_aliases_without_minting() {
    let dir = temp_dir("sqlite");
    let bytes = sqlite_fixture();
    let sqlite_path = dir.join("app.sqlite");
    let sqlite3_path = dir.join("copy.sqlite3");
    let db_path = dir.join("copy.db");
    std::fs::write(&sqlite_path, &bytes).unwrap();
    std::fs::write(&sqlite3_path, &bytes).unwrap();
    std::fs::write(&db_path, &bytes).unwrap();
    let ctx = ctx_for(&dir);

    let out = ReadHand.execute(&json!({"path": "app.sqlite"}), &ctx).await;
    assert!(!out.is_error, "{}", out.content);
    for needle in [
        "# SQLite 3 Database",
        "page size 512",
        "UTF-8 · user_version 0 · application_id 0",
        "2 tables, 1 indexes, 1 views, 0 triggers",
        "## Schema",
        "- table `users` — CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, score REAL, payload BLOB, note TEXT);",
        "- index `idx_users_name` on `users` — CREATE INDEX idx_users_name ON users(name);",
        "- view `user_names` on `users` — CREATE VIEW user_names AS SELECT name FROM users;",
        "## Tables",
        "### `users` (7 rows)",
        "| id | name | score | payload | note |",
        "| --- | --- | --- | --- | --- |",
        "| 1 | user1 | 0.5 | NULL | NULL |",
        "| 2 | user2 | 1 | NULL | even & noted |",
        "| 3 | user3 | 1.5 | <blob 16 bytes> | NULL |",
        "| 5 | user5 | 2.5 | NULL | NULL |",
        "(5 of 7 rows shown)",
        "### `events` (2 rows)",
        "| 2 | short |",
    ] {
        assert!(
            out.content.contains(needle),
            "missing {needle:?} in:\n{}",
            out.content
        );
    }
    let clipped = format!("| 1 | {}… |", "L".repeat(200));
    assert!(out.content.contains(&clipped), "{}", out.content);
    assert!(
        !out.content.contains("| 6 | user6"),
        "only five sample rows render: {}",
        out.content
    );
    assert!(
        !ctx.ledger.lock().is_tracked(&sqlite_path),
        "sqlite reads must not mint the edit ledger"
    );

    // all three documented extensions route by magic bytes
    for name in ["copy.sqlite3", "copy.db"] {
        let alias = ReadHand.execute(&json!({"path": name}), &ctx).await;
        assert!(!alias.is_error, "{name}: {}", alias.content);
        assert!(
            alias.content.contains("# SQLite 3 Database"),
            "{name}: {}",
            alias.content
        );
        assert!(
            alias.content.contains("### `users` (7 rows)"),
            "{name}: {}",
            alias.content
        );
    }

    // offset/limit windows the rendered lines
    let window = ReadHand
        .execute(
            &json!({"path": "app.sqlite", "offset": 1, "limit": 2}),
            &ctx,
        )
        .await;
    assert!(!window.is_error, "{}", window.content);
    assert!(
        window.content.starts_with("1\t# SQLite 3 Database\n"),
        "{}",
        window.content
    );
    assert!(
        window.content.contains("2\tpage size 512"),
        "{}",
        window.content
    );
    assert!(window.content.contains("[...2 of "), "{}", window.content);
    assert!(!window.content.contains("## Schema"), "{}", window.content);

    // archive_entry is only for zip/tar/gzip containers
    let bad_entry = ReadHand
        .execute(
            &json!({"path": "app.sqlite", "archive_entry": "anything"}),
            &ctx,
        )
        .await;
    assert!(bad_entry.is_error);
    assert!(
        bad_entry.content.contains("not an archive"),
        "{}",
        bad_entry.content
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn sqlite_corrupt_and_truncated_files_error_clearly_without_minting() {
    let dir = temp_dir("sqlite-bad");
    let valid = sqlite_fixture();
    let ctx = ctx_for(&dir);

    let header_cut = dir.join("header.sqlite");
    std::fs::write(&header_cut, &valid[..60]).unwrap();
    let out = ReadHand
        .execute(&json!({"path": "header.sqlite"}), &ctx)
        .await;
    assert!(out.is_error, "{}", out.content);
    assert!(
        out.content.contains("100-byte header is incomplete"),
        "{}",
        out.content
    );
    assert!(!ctx.ledger.lock().is_tracked(&header_cut));

    let page_cut = dir.join("page.sqlite");
    std::fs::write(&page_cut, &valid[..300]).unwrap();
    let out = ReadHand
        .execute(&json!({"path": "page.sqlite"}), &ctx)
        .await;
    assert!(out.is_error, "{}", out.content);
    assert!(out.content.contains("file is truncated"), "{}", out.content);
    assert!(!ctx.ledger.lock().is_tracked(&page_cut));

    let bad_page_size = dir.join("pgsize.sqlite");
    let mut bytes = valid.clone();
    bytes[16..18].copy_from_slice(&300u16.to_be_bytes());
    std::fs::write(&bad_page_size, &bytes).unwrap();
    let out = ReadHand
        .execute(&json!({"path": "pgsize.sqlite"}), &ctx)
        .await;
    assert!(out.is_error, "{}", out.content);
    assert!(
        out.content.contains("invalid page size 300"),
        "{}",
        out.content
    );
    assert!(!ctx.ledger.lock().is_tracked(&bad_page_size));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn ooxml_zip_bombs_hit_the_part_and_shared_budget_caps_through_read_hand() {
    let dir = temp_dir("bomb");
    let ctx = ctx_for(&dir);

    // one part over the 8 MiB per-part cap
    let big = "y".repeat(9 * 1024 * 1024);
    let single = fx::ooxml(&[("xl/worksheets/sheet1.xml", &big)]);
    let single_path = dir.join("single.xlsx");
    std::fs::write(&single_path, single).unwrap();
    let out = ReadHand
        .execute(&json!({"path": "single.xlsx"}), &ctx)
        .await;
    assert!(out.is_error, "{}", out.content);
    assert!(out.content.contains("8 MB part cap"), "{}", out.content);
    assert!(!ctx.ledger.lock().is_tracked(&single_path));

    // three parts under the per-part cap but over the shared 16 MiB budget
    let pad = " ".repeat(7 * 1024 * 1024);
    let sheet = format!("{}{}", fx::worksheet(""), pad);
    let workbook = fx::workbook(&[("A", "rId1"), ("B", "rId2"), ("C", "rId3")]);
    let rels = fx::workbook_rels(&[
        ("rId1", "worksheets/sheet1.xml"),
        ("rId2", "worksheets/sheet2.xml"),
        ("rId3", "worksheets/sheet3.xml"),
    ]);
    let shared = fx::ooxml(&[
        ("xl/workbook.xml", &workbook),
        ("xl/_rels/workbook.xml.rels", &rels),
        ("xl/worksheets/sheet1.xml", &sheet),
        ("xl/worksheets/sheet2.xml", &sheet),
        ("xl/worksheets/sheet3.xml", &sheet),
    ]);
    let shared_path = dir.join("shared.xlsx");
    std::fs::write(&shared_path, shared).unwrap();
    let out = ReadHand
        .execute(&json!({"path": "shared.xlsx"}), &ctx)
        .await;
    assert!(out.is_error, "{}", out.content);
    assert!(out.content.contains("16 MB budget"), "{}", out.content);
    assert!(!ctx.ledger.lock().is_tracked(&shared_path));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn xlsx_docx_and_sqlite_spill_over_the_32kib_gate() {
    let dir = temp_dir("spill");
    let ctx = ctx_for(&dir);

    let mut rows = String::new();
    for r in 1..=500u32 {
        rows.push_str(&format!("<row r=\"{r}\">"));
        for c in 0..50u32 {
            rows.push_str(&format!(
                "<c r=\"{}{r}\"><v>{}</v></c>",
                col_letter(c),
                r * 1000 + c
            ));
        }
        rows.push_str("</row>");
    }
    let sheet = fx::worksheet(&rows);
    let workbook = fx::workbook(&[("Big", "rId1")]);
    let rels = fx::workbook_rels(&[("rId1", "worksheets/sheet1.xml")]);
    std::fs::write(
        dir.join("big.xlsx"),
        fx::ooxml(&[
            ("xl/workbook.xml", &workbook),
            ("xl/_rels/workbook.xml.rels", &rels),
            ("xl/worksheets/sheet1.xml", &sheet),
        ]),
    )
    .unwrap();

    let mut body = String::new();
    for i in 0..1200 {
        body.push_str(&fx::para(&format!(
            "Paragraph filler line {i:04} with some text"
        )));
    }
    let document = fx::document(&body);
    std::fs::write(
        dir.join("big.docx"),
        fx::ooxml(&[("word/document.xml", &document)]),
    )
    .unwrap();

    let mut columns = Vec::new();
    let mut create = String::from("CREATE TABLE wide (");
    for c in 0..25 {
        if c > 0 {
            create.push_str(", ");
        }
        create.push_str(&format!("c{c} TEXT"));
        columns.push(fx::Val::text(&"x".repeat(250)));
    }
    create.push(')');
    let cells: Vec<Vec<fx::Val>> = (0..5).map(|_| columns.clone()).collect();
    let mut wide = Vec::new();
    for name in ["wide_a", "wide_b"] {
        wide.push(
            fx::SqlObject::table(name, &create.replace("wide", name), cells.clone())
                .rows_per_page(1),
        );
    }
    std::fs::write(dir.join("big.sqlite"), fx::sqlite_db(&wide)).unwrap();

    for (name, label, header) in [
        ("big.xlsx", "[workbook is", "# Workbook (1 sheets)"),
        (
            "big.docx",
            "[document is",
            "Paragraph filler line 0000 with some text",
        ),
        ("big.sqlite", "[database is", "# SQLite 3 Database"),
    ] {
        let out = ReadHand.execute(&json!({"path": name}), &ctx).await;
        assert!(!out.is_error, "{name}: {}", out.content);
        assert!(
            out.spill.is_some(),
            "{name} must spill over the 32 KiB gate: {} bytes output",
            out.content.len()
        );
        assert!(out.content.contains("spill://"), "{name}: {}", out.content);
        assert!(out.content.contains(label), "{name}: {}", out.content);
        let ptr = out.spill.as_deref().unwrap();
        let parked = ka_engine::hands::spills_root().join(ptr.trim_start_matches("spill://"));
        let full = std::fs::read_to_string(&parked).unwrap();
        assert!(
            full.starts_with(header),
            "{name}: parked text starts {full:.80?}"
        );
        assert!(
            full.len() > 32 * 1024,
            "{name}: parked {} bytes",
            full.len()
        );
        let _ = std::fs::remove_file(&parked);
        assert!(
            !ctx.ledger.lock().is_tracked(&dir.join(name)),
            "{name} must not mint the ledger"
        );
    }

    // offset/limit still windows the excerpt returned alongside the pointer
    let window = ReadHand
        .execute(&json!({"path": "big.xlsx", "offset": 1, "limit": 2}), &ctx)
        .await;
    assert!(!window.is_error, "{}", window.content);
    assert!(
        window.content.starts_with("1\t# Workbook (1 sheets)\n"),
        "{}",
        window.content
    );
    assert!(window.content.contains("[...2 of "), "{}", window.content);
    assert!(window.content.contains("spill://"), "{}", window.content);
    if let Some(ptr) = window.spill.as_deref() {
        let parked = ka_engine::hands::spills_root().join(ptr.trim_start_matches("spill://"));
        let _ = std::fs::remove_file(parked);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
