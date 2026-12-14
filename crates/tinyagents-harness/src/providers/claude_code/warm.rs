//! One warm Claude Code process (tiny, 2026-12-14).
//!
//! Every turn used to start a new `claude` CLI and close its stdin, so every message paid the CLI's start-up
//! (Node, settings, MCP connect, `--resume` reading the transcript): median 5.8 s on mochi-core, before the
//! model saw a word. In `--input-format stream-json` the CLI keeps reading stdin after a turn's `result`, so
//! the driver now leaves stdin open after a turn of a durable conversation and parks the process here. The
//! next turn on the same conversation, with the same launch (session, model, agent, system prompt, MCP),
//! writes its message into it: measured 0.3-1.2 s of start-up instead of 4.7 s.
//!
//! One process at most (the newest finished turn's), closed after `OPENHUMAN_CLAUDE_WARM_SECS` of quiet.
//! OFF unless that is set above 0 (the host's service file turns it on): every other host and every test that
//! drives the CLI with a fake reading stdin to its end keeps the old one-process-per-turn shape.
//! Waiting costs no tokens: the CLI calls the model only when a message comes.
//! Anything that doesn't match, or a process that died, means a normal fresh start.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::process::{Child, ChildStdin, ChildStdout};


/// A parked CLI: the process, its open pipes, and the scratch dir its launch files live in.
pub(crate) struct Warm {
    pub key: u64,
    pub child: Child,
    pub stdin: ChildStdin,
    pub stdout: ChildStdout,
    /// The CLI's stderr, drained in the background (bounded), for a failing turn's message.
    pub stderr: Arc<Mutex<String>>,
    pub _scratch: tempfile::TempDir,
    generation: u64,
}

static SLOT: Mutex<Option<Warm>> = Mutex::new(None);
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// How long a parked process waits for the next turn; None = warm processes are off.
pub(crate) fn idle_for() -> Option<Duration> {
    // Tests: off unless the test turns it on for its own thread (the fake CLIs read stdin to its end).
    #[cfg(test)]
    {
        TEST_IDLE.with(|c| c.get()).map(Duration::from_secs)
    }
    #[cfg(not(test))]
    {
        let secs = std::env::var("OPENHUMAN_CLAUDE_WARM_SECS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(0);
        (secs > 0).then(|| Duration::from_secs(secs))
    }
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_IDLE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// Everything a launch depends on: a parked process serves a turn only if this matches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_key(
    bin: &std::path::Path,
    project_dir: &std::path::Path,
    thread_id: &str,
    session_id: &str,
    model: &str,
    agent: Option<&str>,
    system_prompt: Option<&str>,
    permission_mode: &str,
    mcp: Option<(&std::net::SocketAddr, &str)>,
) -> u64 {
    let mut h = DefaultHasher::new();
    (bin, project_dir, thread_id, session_id, model, agent, system_prompt, permission_mode).hash(&mut h);
    mcp.map(|(addr, token)| (addr.to_string(), token.to_string())).hash(&mut h);
    h.finish()
}

/// The parked process for `key`, taken out of the slot (one turn uses it at a time). A parked process for a
/// different launch stays parked: the newest finished turn replaces it.
pub(crate) fn take(key: u64) -> Option<Warm> {
    let mut slot = SLOT.lock().unwrap_or_else(|e| e.into_inner());
    if slot.as_ref().is_some_and(|w| w.key == key) {
        return slot.take();
    }
    None
}

/// Park `warm` (replacing, and so ending, any other) and close it after `idle` with no turn.
pub(crate) fn park(mut warm: Warm, idle: Duration) {
    let generation = GENERATION.fetch_add(1, Ordering::SeqCst) + 1;
    warm.generation = generation;
    let old = SLOT.lock().unwrap_or_else(|e| e.into_inner()).replace(warm);
    drop(old); // kill_on_drop: a replaced process ends here
    tokio::spawn(async move {
        tokio::time::sleep(idle).await;
        let mut slot = SLOT.lock().unwrap_or_else(|e| e.into_inner());
        if slot.as_ref().is_some_and(|w| w.generation == generation) {
            tracing::info!("[claude-code][warm] closed after {}s quiet", idle.as_secs());
            slot.take();
        }
    });
}

/// Build a `Warm` from a finished launch (its generation is set by `park`).
pub(crate) fn new(
    key: u64,
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
    stderr: Arc<Mutex<String>>,
    scratch: tempfile::TempDir,
) -> Warm {
    Warm { key, child, stdin, stdout, stderr, _scratch: scratch, generation: 0 }
}

#[cfg(test)]
pub(crate) fn clear() {
    SLOT.lock().unwrap_or_else(|e| e.into_inner()).take();
}
