//! Transactional runtime metadata on the shared system SQLite WAL driver.
use std::path::{Path, PathBuf};

use serde_json::Value;
use sofuu_ffi::sqlite::{SqliteDb, SqliteError};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS sessions (
  namespace TEXT NOT NULL, id TEXT NOT NULL, body TEXT NOT NULL,
  PRIMARY KEY (namespace, id)
);
CREATE TABLE IF NOT EXISTS approvals (
  namespace TEXT NOT NULL, id TEXT NOT NULL, body TEXT NOT NULL,
  expires_ms INTEGER NOT NULL, consumed INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (namespace, id)
);
CREATE TABLE IF NOT EXISTS run_journal (
  run_id TEXT NOT NULL, seq INTEGER NOT NULL, kind TEXT NOT NULL, body TEXT NOT NULL,
  PRIMARY KEY (run_id, seq)
);";

pub(crate) fn project_path(project: &str) -> PathBuf {
    Path::new(project).join(".sofuu").join("runtime.sqlite3")
}

pub(crate) fn open(path: &Path, create: bool) -> Result<Option<SqliteDb>, String> {
    if !create && !path.try_exists().map_err(io_error)? {
        return Ok(None);
    }
    if create {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(io_error)?;
        }
        let mut opts = std::fs::OpenOptions::new();
        opts.create_new(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(path) {
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(io_error(e)),
        }
    }
    check_metadata(path)?;
    let db = SqliteDb::open_rw(path).map_err(db_error)?;
    db.set_busy_timeout(5000).map_err(db_error)?;
    db.exec_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;")
        .map_err(db_error)?;
    db.exec_batch(SCHEMA).map_err(db_error)?;
    db.exec_batch(OP_LEDGER_SCHEMA).map_err(db_error)?;
    Ok(Some(db))
}

fn check_metadata(path: &Path) -> Result<(), String> {
    let metadata = std::fs::symlink_metadata(path).map_err(io_error)?;
    if !metadata.is_file() {
        return Err("E_STORAGE: operational SQLite path must be a regular file".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o077 != 0 {
            return Err("E_STORAGE: operational SQLite file must be private (0600)".into());
        }
    }
    Ok(())
}

fn reader(path: &Path) -> Result<Option<SqliteDb>, String> {
    if !path.try_exists().map_err(io_error)? {
        return Ok(None);
    }
    check_metadata(path)?;
    let db = SqliteDb::open_ro(path).map_err(db_error)?;
    db.set_busy_timeout(5000).map_err(db_error)?;
    Ok(Some(db))
}

fn io_error(e: std::io::Error) -> String {
    format!("E_STORAGE: {e}")
}

fn db_error(e: SqliteError) -> String {
    format!("E_STORAGE: {e}")
}

fn parse(body: &str) -> Result<Value, String> {
    serde_json::from_str(body).map_err(|e| format!("E_CORRUPT: operational SQLite JSON: {e}"))
}

fn writer(path: &Path) -> Result<SqliteDb, String> {
    open(path, true)?
        .ok_or_else(|| "E_STORAGE: operational SQLite store could not be opened".into())
}

pub(crate) fn put_session(
    path: &Path,
    namespace: &str,
    id: &str,
    value: &Value,
) -> Result<PathBuf, String> {
    let db = writer(path)?;
    let mut stmt = db
        .prepare(
            "INSERT INTO sessions VALUES (?1, ?2, ?3)
        ON CONFLICT(namespace,id) DO UPDATE SET body=excluded.body",
        )
        .map_err(db_error)?;
    stmt.bind_text(1, namespace).map_err(db_error)?;
    stmt.bind_text(2, id).map_err(db_error)?;
    stmt.bind_text(3, &value.to_string()).map_err(db_error)?;
    stmt.step().map_err(db_error)?;
    Ok(path.to_owned())
}

pub(crate) fn get_session(path: &Path, namespace: &str, id: &str) -> Result<Option<Value>, String> {
    let Some(db) = reader(path)? else {
        return Ok(None);
    };
    let mut stmt = db
        .prepare("SELECT body FROM sessions WHERE namespace=?1 AND id=?2")
        .map_err(db_error)?;
    stmt.bind_text(1, namespace).map_err(db_error)?;
    stmt.bind_text(2, id).map_err(db_error)?;
    if stmt.step().map_err(db_error)? {
        Ok(Some(parse(&stmt.column_text(0))?))
    } else {
        Ok(None)
    }
}

pub(crate) fn delete_session(path: &Path, namespace: &str, id: &str) -> Result<(), String> {
    let Some(db) = open(path, false)? else {
        return Ok(());
    };
    let mut stmt = db
        .prepare("DELETE FROM sessions WHERE namespace=?1 AND id=?2")
        .map_err(db_error)?;
    stmt.bind_text(1, namespace).map_err(db_error)?;
    stmt.bind_text(2, id).map_err(db_error)?;
    stmt.step().map_err(db_error)?;
    Ok(())
}

pub(crate) fn sessions(path: &Path, namespace: &str) -> Result<Vec<(String, Value)>, String> {
    let Some(db) = reader(path)? else {
        return Ok(Vec::new());
    };
    let mut stmt = db
        .prepare("SELECT id, body FROM sessions WHERE namespace=?1 ORDER BY id")
        .map_err(db_error)?;
    stmt.bind_text(1, namespace).map_err(db_error)?;
    let mut rows = Vec::new();
    while stmt.step().map_err(db_error)? {
        rows.push((stmt.column_text(0), parse(&stmt.column_text(1))?));
    }
    Ok(rows)
}

pub(crate) fn append_serve_turn(
    path: &Path,
    id: &str,
    tenant: &str,
    mut turn: Value,
) -> Result<Value, String> {
    let db = writer(path)?;
    db.transaction(|db| {
        let mut select =
            db.prepare("SELECT body FROM sessions WHERE namespace='serve' AND id=?1")?;
        select.bind_text(1, id)?;
        if !select.step()? {
            return Err(SqliteError::new(0, 0, "session unavailable"));
        }
        let mut doc: Value = serde_json::from_str(&select.column_text(0))
            .map_err(|_| SqliteError::new(0, 0, "session body is corrupt"))?;
        if doc["tenant"].as_str().unwrap_or("default") != tenant {
            return Err(SqliteError::new(0, 0, "session unavailable"));
        }
        let turns = doc["turns"]
            .as_array_mut()
            .ok_or_else(|| SqliteError::new(0, 0, "session turns are corrupt"))?;
        let body = turn
            .as_object_mut()
            .ok_or_else(|| SqliteError::new(0, 0, "invalid session turn"))?;
        body.insert("index".into(), serde_json::json!(turns.len()));
        turns.push(turn);
        let mut update =
            db.prepare("UPDATE sessions SET body=?2 WHERE namespace='serve' AND id=?1")?;
        update.bind_text(1, id)?;
        update.bind_text(2, &doc.to_string())?;
        update.step()?;
        Ok(doc)
    })
    .map_err(db_error)
}

pub(crate) fn store_approval(
    path: &Path,
    namespace: &str,
    id: &str,
    value: &Value,
    expires: i64,
) -> Result<bool, String> {
    let db = writer(path)?;
    let body = value.to_string();
    let unique = value["approvalId"].as_str().unwrap_or(id);
    let scope = format!("approval:{namespace}");
    db.transaction(|db| {
        if op_get(db, &scope, unique)?.is_some() {
            return Ok(false);
        }
        let mut stmt = db.prepare(
            "INSERT INTO approvals (namespace,id,body,expires_ms)
            VALUES (?1,?2,?3,?4) ON CONFLICT(namespace,id) DO UPDATE SET
            body=excluded.body, expires_ms=excluded.expires_ms, consumed=0
            WHERE approvals.consumed=1 OR approvals.expires_ms<?5",
        )?;
        stmt.bind_text(1, namespace)?;
        stmt.bind_text(2, id)?;
        stmt.bind_text(3, &body)?;
        stmt.bind_int64(4, expires)?;
        stmt.bind_int64(5, super::state::now_ms())?;
        stmt.step()?;
        if db.changes() != 1 {
            return Ok(false);
        }
        op_insert(db, &scope, unique, "minted")
    })
    .map_err(db_error)
}

pub(crate) fn get_approval(
    path: &Path,
    namespace: &str,
    id: &str,
) -> Result<Option<(bool, Value)>, String> {
    let Some(db) = reader(path)? else {
        return Ok(None);
    };
    let mut stmt = db
        .prepare("SELECT consumed, body FROM approvals WHERE namespace=?1 AND id=?2")
        .map_err(db_error)?;
    stmt.bind_text(1, namespace).map_err(db_error)?;
    stmt.bind_text(2, id).map_err(db_error)?;
    if stmt.step().map_err(db_error)? {
        Ok(Some((
            stmt.column_int64(0) != 0,
            parse(&stmt.column_text(1))?,
        )))
    } else {
        Ok(None)
    }
}

pub(crate) fn consume_approval(
    path: &Path,
    namespace: &str,
    id: &str,
    value: &Value,
) -> Result<bool, String> {
    let Some(db) = open(path, false)? else {
        return Ok(false);
    };
    let mut stmt = db
        .prepare(
            "UPDATE approvals SET consumed=1, body='null'
        WHERE namespace=?1 AND id=?2 AND body=?3 AND consumed=0 AND expires_ms>=?4",
        )
        .map_err(db_error)?;
    stmt.bind_text(1, namespace).map_err(db_error)?;
    stmt.bind_text(2, id).map_err(db_error)?;
    stmt.bind_text(3, &value.to_string()).map_err(db_error)?;
    stmt.bind_int64(4, super::state::now_ms())
        .map_err(db_error)?;
    stmt.step().map_err(db_error)?;
    Ok(db.changes() == 1)
}

pub(crate) fn run_tail(project: &str, run_id: &str) -> Result<u64, String> {
    let Some(db) = reader(&project_path(project))? else {
        return Ok(0);
    };
    let mut stmt = db
        .prepare("SELECT COALESCE(MAX(seq),0) FROM run_journal WHERE run_id=?1")
        .map_err(db_error)?;
    stmt.bind_text(1, run_id).map_err(db_error)?;
    if stmt.step().map_err(db_error)? {
        Ok(stmt.column_int64(0) as u64)
    } else {
        Ok(0)
    }
}

pub(crate) fn append_run(project: &str, run_id: &str, events: &[Value]) -> Result<(), String> {
    if events.is_empty() {
        return Ok(());
    }
    let db = writer(&project_path(project))?;
    db.transaction(|db| {
        let mut stmt = db.prepare("INSERT INTO run_journal VALUES (?1,?2,?3,?4)")?;
        for event in events {
            let seq = event.get("seq").and_then(Value::as_i64).ok_or_else(|| {
                SqliteError::new(0, 0, "event sequence is outside SQLite's integer range")
            })?;
            let kind = event
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or_default();
            stmt.bind_text(1, run_id)?;
            stmt.bind_int64(2, seq)?;
            stmt.bind_text(3, kind)?;
            stmt.bind_text(4, &event.to_string())?;
            stmt.step()?;
            stmt.reset()?;
        }
        Ok(())
    })
    .map_err(db_error)
}

pub(crate) fn run_events(project: &str, run_id: &str) -> Result<Vec<Value>, String> {
    let Some(db) = reader(&project_path(project))? else {
        return Ok(Vec::new());
    };
    let mut stmt = db
        .prepare("SELECT body FROM run_journal WHERE run_id=?1 ORDER BY seq DESC LIMIT 1024")
        .map_err(db_error)?;
    stmt.bind_text(1, run_id).map_err(db_error)?;
    let mut result = Vec::new();
    while stmt.step().map_err(db_error)? {
        result.push(parse(&stmt.column_text(0))?);
    }
    result.reverse();
    Ok(result)
}

pub(crate) const BRAIN_SCOPE: &str = "W_BRAIN";
pub(crate) const OP_LEDGER_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS op_ledger (
  scope TEXT NOT NULL, op_id TEXT NOT NULL, body TEXT NOT NULL,
  PRIMARY KEY (scope, op_id)
);";

pub(crate) fn op_get(db: &SqliteDb, scope: &str, id: &str) -> Result<Option<String>, SqliteError> {
    let mut stmt = db.prepare("SELECT body FROM op_ledger WHERE scope=?1 AND op_id=?2")?;
    stmt.bind_text(1, scope)?;
    stmt.bind_text(2, id)?;
    if stmt.step()? {
        Ok(Some(stmt.column_text(0)))
    } else {
        Ok(None)
    }
}

pub(crate) fn op_insert(
    db: &SqliteDb,
    scope: &str,
    id: &str,
    body: &str,
) -> Result<bool, SqliteError> {
    let mut stmt = db.prepare("INSERT INTO op_ledger VALUES (?1,?2,?3) ON CONFLICT DO NOTHING")?;
    stmt.bind_text(1, scope)?;
    stmt.bind_text(2, id)?;
    stmt.bind_text(3, body)?;
    stmt.step()?;
    Ok(db.changes() == 1)
}

fn replace_op(db: &SqliteDb, scope: &str, id: &str, body: &str) -> Result<(), SqliteError> {
    let mut stmt = db.prepare("UPDATE op_ledger SET body=?3 WHERE scope=?1 AND op_id=?2")?;
    stmt.bind_text(1, scope)?;
    stmt.bind_text(2, id)?;
    stmt.bind_text(3, body)?;
    stmt.step()?;
    Ok(())
}

pub(crate) fn operation(
    path: &Path,
    scope: &str,
    id: &str,
    op: &str,
    digest: &str,
) -> Result<&'static str, String> {
    let db = writer(path)?;
    let pending = format!("pending:{digest}");
    let committed = format!("committed:{digest}");
    db.transaction(|db| {
        let prev = op_get(db, scope, id)?;
        match (op, prev.as_deref()) {
            ("op_begin", None) => {
                op_insert(db, scope, id, &pending)?;
                Ok("started")
            }
            ("op_commit", Some(prev)) if prev == pending => {
                replace_op(db, scope, id, &committed)?;
                Ok("committed")
            }
            (_, Some(prev)) if prev == pending => Ok("pending"),
            (_, Some(prev)) if prev == committed => Ok("committed"),
            _ => Ok("conflict"),
        }
    })
    .map_err(db_error)
}

fn invalid_effect(message: &str) -> SqliteError {
    SqliteError::new(0, 0, message)
}

pub(crate) fn agent_effects(path: &Path, run: &str) -> Result<Vec<Value>, String> {
    let Some(db) = reader(path)? else {
        return Ok(Vec::new());
    };
    let mut stmt = db
        .prepare("SELECT body FROM op_ledger WHERE scope=?1 ORDER BY rowid")
        .map_err(db_error)?;
    stmt.bind_text(1, &format!("W_AGENT:{run}"))
        .map_err(db_error)?;
    let mut records = Vec::new();
    while stmt.step().map_err(db_error)? {
        let row: Vec<Value> = serde_json::from_str(&stmt.column_text(0))
            .map_err(|e| format!("E_CORRUPT: agent operation: {e}"))?;
        records.extend(row);
    }
    Ok(records)
}

pub(crate) fn append_agent_effect(
    path: &Path,
    run: &str,
    record: &Value,
    legacy: &[Value],
) -> Result<PathBuf, String> {
    let db = writer(path)?;
    let scope = format!("W_AGENT:{run}");
    db.transaction(|db| {
        let mut existing = db.prepare("SELECT 1 FROM op_ledger WHERE scope=?1 LIMIT 1")?;
        existing.bind_text(1, &scope)?;
        if !existing.step()? {
            let mut imported = std::collections::BTreeMap::<&str, Vec<&Value>>::new();
            for row in legacy {
                if let Some(id) = row["effectId"].as_str() {
                    imported.entry(id).or_default().push(row);
                }
            }
            for (id, rows) in imported {
                let body = serde_json::to_string(&rows)
                    .map_err(|_| invalid_effect("invalid legacy effect"))?;
                op_insert(db, &scope, id, &body)?;
            }
        }
        let id = record["effectId"]
            .as_str()
            .filter(|id| !id.is_empty() && id.len() <= 512)
            .ok_or_else(|| invalid_effect("effect id is required"))?;
        let mut history: Vec<Value> = match op_get(db, &scope, id)? {
            Some(history) => serde_json::from_str(&history)
                .map_err(|_| invalid_effect("corrupt effect history"))?,
            None => Vec::new(),
        };
        let prior = history.last().and_then(|row| row["kind"].as_str());
        match (prior, record["kind"].as_str()) {
            (None | Some("aborted"), Some("intent"))
            | (Some("intent"), Some("committed" | "aborted")) => {}
            _ => return Err(invalid_effect("effect transition refused")),
        }
        history.push(record.clone());
        let body = serde_json::to_string(&history)
            .map_err(|_| invalid_effect("invalid effect history"))?;
        if !op_insert(db, &scope, id, &body)? {
            replace_op(db, &scope, id, &body)?;
        }
        Ok(())
    })
    .map_err(db_error)?;
    Ok(path.to_owned())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::{BufRead, Write};
    use std::os::unix::process::ExitStatusExt;
    use std::process::{Command, Stdio};

    #[test]
    fn sigkill_preserves_sessions_approvals_and_operations() {
        let child_path = std::env::var_os("SOFUU_OPERATIONAL_WAL_TEST_CHILD");
        if let Some(path) = child_path {
            let db = open(Path::new(&path), false).unwrap().unwrap();
            db.exec_batch(
                "
                BEGIN IMMEDIATE;
                UPDATE sessions SET body='2';
                UPDATE approvals SET consumed=1, body='null';
                UPDATE op_ledger SET body='committed:hash' WHERE scope='W_MCP';
            ",
            )
            .unwrap();
            println!("TRANSACTION_OPEN");
            std::io::stdout().flush().unwrap();
            loop {
                std::thread::park();
            }
        }
        let dir = std::env::temp_dir().join(format!(
            "sofuu-operational-{}",
            super::super::crypto::generate_uuid_v4().unwrap(),
        ));
        let path = dir.join("runtime.sqlite3");
        let receipt = json!({"approvalId": "receipt"});
        put_session(&path, "serve", "session", &json!(1)).unwrap();
        assert!(store_approval(&path, "agent", "run", &receipt, i64::MAX).unwrap());
        assert_eq!(
            operation(&path, "W_MCP", "call", "op_begin", "hash").unwrap(),
            "started"
        );

        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "rt::operational_store::tests::sigkill_preserves_sessions_approvals_and_operations",
                "--nocapture",
            ])
            .env("SOFUU_OPERATIONAL_WAL_TEST_CHILD", &path)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let line = std::io::BufReader::new(child.stdout.take().unwrap())
            .lines()
            .find(|line| line.as_ref().is_ok_and(|line| line == "TRANSACTION_OPEN"));
        assert!(line.is_some());
        child.kill().unwrap();
        assert_eq!(child.wait().unwrap().signal(), Some(libc::SIGKILL));

        assert_eq!(
            get_session(&path, "serve", "session").unwrap(),
            Some(json!(1))
        );
        assert_eq!(
            operation(&path, "W_MCP", "call", "op_begin", "hash").unwrap(),
            "pending"
        );
        let consumed = std::thread::scope(|scope| {
            let a = scope.spawn(|| consume_approval(&path, "agent", "run", &receipt).unwrap());
            let b = scope.spawn(|| consume_approval(&path, "agent", "run", &receipt).unwrap());
            usize::from(a.join().unwrap()) + usize::from(b.join().unwrap())
        });
        assert_eq!(consumed, 1);
        assert!(!store_approval(&path, "agent", "run", &receipt, i64::MAX).unwrap());
        let db = open(&path, false).unwrap().unwrap();
        let mut integrity = db.prepare("PRAGMA integrity_check").unwrap();
        assert!(integrity.step().unwrap());
        assert_eq!(integrity.column_text(0), "ok");
        drop(integrity);
        drop(db);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn effect_intents_are_reserved_once_and_terminal_results_survive_reopen() {
        let dir = std::env::temp_dir().join(format!(
            "sofuu-effects-{}",
            super::super::crypto::generate_uuid_v4().unwrap(),
        ));
        let path = dir.join("runtime.sqlite3");
        let intent = json!({"kind":"intent", "effectId":"call", "argsHash":"digest"});
        let committed = json!({"kind":"committed", "effectId":"call", "resultRef":"digest"});
        append_agent_effect(&path, "run", &intent, &[]).unwrap();
        assert!(append_agent_effect(&path, "run", &intent, &[]).is_err());
        append_agent_effect(&path, "run", &committed, &[]).unwrap();
        assert_eq!(agent_effects(&path, "run").unwrap(), [intent, committed]);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
