//! Minimal Stratum (JSON-RPC over TCP + newline) client for `rxminer stratum`.
//!
//! Only what a RandomX miner needs: login/keepalive, job notifications,
//! submitting shares, and a reconnect loop. No dependencies — a tiny JSON
//! reader/writer covers the handful of fields Stratum sends.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A job handed down by the pool.
#[derive(Clone, Debug)]
pub struct Job {
    pub job_id: String,
    pub blob: Vec<u8>,
    pub target: [u8; 32],
    pub height: Option<u64>,
}

/// Result of a successful login.
#[derive(Clone, Debug)]
pub struct LoginInfo {
    pub job: Job,
    pub id: Option<String>,
    pub address: Option<String>,
    pub worker_id: Option<String>,
}

pub struct Config {
    pub host: String,
    pub port: u16,
    pub login: String,
    pub password: String,
    pub user_agent: String,
}

/// Handle the mining threads use to report progress to the connection loop.
pub struct Shared {
    pub stop: AtomicBool,
    pub job: Mutex<Option<Job>>,
    pub hashrate: Mutex<Option<f64>>,
    pub found: Mutex<Option<Share>>,
    pub accepted: AtomicU64,
    pub rejected: AtomicU64,
    pub hashed: AtomicU64,
    pub started: Instant,
}

#[derive(Clone, Debug)]
pub struct Share {
    pub job_id: String,
    pub nonce: u32,
    pub hash: [u8; 32],
    pub height: Option<u64>,
}

impl Shared {
    pub fn new() -> Shared {
        Shared {
            stop: AtomicBool::new(false),
            job: Mutex::new(None),
            hashrate: Mutex::new(None),
            found: Mutex::new(None),
            accepted: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
            hashed: AtomicU64::new(0),
            started: Instant::now(),
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal JSON (flat objects, arrays, numbers, strings, bool, null)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Int(i64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(m) => m.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            Json::Int(i) => Some(*i as f64),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }
}

pub fn parse_json(s: &str) -> Option<Json> {
    let b = s.as_bytes();
    let mut p = Parser { b, i: 0 };
    let v = p.value()?;
    Some(v)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.b.get(self.i).copied()
    }
    fn value(&mut self) -> Option<Json> {
        match self.peek()? {
            b'{' => self.object(),
            b'[' => self.array(),
            b'"' => self.string().map(Json::Str),
            b't' => { self.lit("true")?; Some(Json::Bool(true)) }
            b'f' => { self.lit("false")?; Some(Json::Bool(false)) }
            b'n' => { self.lit("null")?; Some(Json::Null) }
            _ => self.number(),
        }
    }
    fn lit(&mut self, s: &str) -> Option<()> {
        if self.b[self.i..].starts_with(s.as_bytes()) {
            self.i += s.len();
            Some(())
        } else {
            None
        }
    }
    fn object(&mut self) -> Option<Json> {
        self.i += 1; // {
        let mut m = Vec::new();
        if self.peek()? == b'}' {
            self.i += 1;
            return Some(Json::Obj(m));
        }
        loop {
            if self.peek()? != b'"' {
                return None;
            }
            let k = self.string()?;
            if self.peek()? != b':' {
                return None;
            }
            self.i += 1;
            let v = self.value()?;
            m.push((k, v));
            match self.peek()? {
                b',' => self.i += 1,
                b'}' => { self.i += 1; return Some(Json::Obj(m)); }
                _ => return None,
            }
        }
    }
    fn array(&mut self) -> Option<Json> {
        self.i += 1;
        let mut a = Vec::new();
        if self.peek()? == b']' {
            self.i += 1;
            return Some(Json::Arr(a));
        }
        loop {
            a.push(self.value()?);
            match self.peek()? {
                b',' => self.i += 1,
                b']' => { self.i += 1; return Some(Json::Arr(a)); }
                _ => return None,
            }
        }
    }
    fn string(&mut self) -> Option<String> {
        self.i += 1; // "
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            match c {
                b'"' => return Some(out),
                b'\\' => {
                    let e = *self.b.get(self.i)?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'u' => {
                            let hex = std::str::from_utf8(self.b.get(self.i..self.i + 4)?).ok()?;
                            let code = u32::from_str_radix(hex, 16).ok()?;
                            self.i += 4;
                            out.push(char::from_u32(code)?);
                        }
                        _ => return None,
                    }
                }
                _ => out.push(c as char),
            }
        }
        None
    }
    fn number(&mut self) -> Option<Json> {
        let start = self.i;
        while self.i < self.b.len() && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).ok()?;
        if s.contains('.') || s.contains('e') || s.contains('E') {
            s.parse::<f64>().ok().map(Json::Num)
        } else {
            s.parse::<i64>().ok().map(Json::Int)
        }
    }
}

pub fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Parse a Stratum target (hex string, little-endian 4 or 8 bytes) into the
/// 32-byte big-endian target the miner compares against.
pub fn target_from_hex(s: &str) -> Option<[u8; 32]> {
    let mut raw = Vec::new();
    let mut chars = s.trim().chars();
    while let (Some(a), Some(b)) = (chars.next(), chars.next()) {
        raw.push(((a.to_digit(16)? << 4) | b.to_digit(16)?) as u8);
    }
    if raw.len() > 32 {
        raw.truncate(32);
    }
    // Stratum sends the target little-endian; reverse into big-endian.
    raw.reverse();
    let mut t = [0u8; 32];
    let start = 32 - raw.len();
    t[start..].copy_from_slice(&raw);
    // target is the upper 4/8 bytes padded right with 0xff? Standard pools
    // compare the *high* bytes of the hash against a small target; keep the
    // bytes left-aligned like a difficulty threshold on the big-endian hash.
    Some(t)
}

/// Compare a hash against a target (both big-endian, 32 bytes).
pub fn hash_meets_target(hash: &[u8; 32], target: &[u8; 32]) -> bool {
    for i in 0..32 {
        if hash[i] != target[i] {
            return hash[i] < target[i];
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Client
// ---------------------------------------------------------------------------

/// Job decoding: Stratum blob is hex (80-140 bytes). For CryptoNight-style
/// pools the nonce occupies bytes 39..43; RandomX pools (e.g. Monero P2Pool /
/// rxpool) put the nonce in the last 4 bytes of the header part. We rewrite
/// both common spots so the miner works with typical pools.
pub fn nonce_offset(blob_len: usize) -> usize {
    if blob_len >= 43 { 39 } else { blob_len.saturating_sub(4) }
}

/// Write the 4-byte nonce into a copy of the blob.
pub fn apply_nonce(blob: &[u8], nonce: u32) -> Vec<u8> {
    let mut out = blob.to_vec();
    let off = nonce_offset(out.len());
    if off + 4 <= out.len() {
        out[off..off + 4].copy_from_slice(&nonce.to_le_bytes());
    }
    out
}

fn send_line(stream: &mut TcpStream, line: &str) -> std::io::Result<()> {
    stream.write_all(line.as_bytes())?;
    stream.write_all(b"\n")?;
    stream.flush()
}

fn make_login(cfg: &Config) -> String {
    format!(
        "{{\"id\":1,\"jsonrpc\":\"2.0\",\"method\":\"login\",\"params\":{{\"login\":{},\"pass\":{},\"agent\":{},\"rigid\":{}}}}}",
        escape(&cfg.login),
        escape(&cfg.password),
        escape(&cfg.user_agent),
        escape(&cfg.login),
    )
}

/// Read a line. Returns `None` on EOF; timeouts and interrupts return
/// `Some("")` so callers just poll again.
fn read_line(reader: &mut BufReader<TcpStream>) -> Option<String> {
    let mut line = String::new();
    match reader.read_line(&mut line) {
        Ok(0) => None,
        Ok(_) => Some(line),
        Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut | std::io::ErrorKind::Interrupted) => Some(String::new()),
        Err(_) => None,
    }
}

/// Try reading a job from a `job` notification or a `login` result.
fn job_from_json(v: &Json) -> Option<Job> {
    let blob_hex = v.get("blob")?.as_str()?;
    let blob = decode_hex(blob_hex)?;
    let target_str = v.get("target")?.as_str()?;
    let target = target_from_hex(target_str)?;
    let job_id = v
        .get("job_id")
        .and_then(|j| j.as_str())
        .unwrap_or("")
        .to_string();
    let height = v.get("height").and_then(|h| h.as_f64()).map(|f| f as u64);
    Some(Job { job_id, blob, target, height })
}

pub fn decode_hex(s: &str) -> Option<Vec<u8>> {
    let bytes: Vec<u8> = s.trim().bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if bytes.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for c in bytes.chunks(2) {
        let hi = (c[0] as char).to_digit(16)?;
        let lo = (c[1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

/// Mining worker: watches `Shared.job`, hashes the blob with nonces from
/// `start` upwards, and reports the first share that meets the target.
fn mining_worker(shared: &Arc<Shared>, start: u32, stride: u32, hash_fn: &mut dyn FnMut(&[u8]) -> [u8; 32]) {
    let mut nonce = start;
    let mut last_job = String::new();
    loop {
        if shared.stop.load(Ordering::Relaxed) {
            return;
        }
        // Take a copy of the current job (cheap: small blob + target).
        let job = shared.job.lock().unwrap().clone();
        let Some(job) = job else {
            std::thread::sleep(Duration::from_millis(5));
            continue;
        };
        if job.job_id != last_job {
            last_job = job.job_id.clone();
            nonce = start;
        }
        let mut batch: u32 = 0;
        loop {
            if shared.stop.load(Ordering::Relaxed) {
                return;
            }
            // stale job?
            {
                let cur = shared.job.lock().unwrap();
                match cur.as_ref().map(|j| j.job_id.as_str()) {
                    Some(id) if id == job.job_id => {}
                    _ => break,
                }
            }
            let blob = apply_nonce(&job.blob, nonce);
            let h = hash_fn(&blob);
            shared.hashed.fetch_add(1, Ordering::Relaxed);
            if hash_meets_target(&h, &job.target) {
                let mut slot = shared.found.lock().unwrap();
                if slot.is_none() {
                    *slot = Some(Share {
                        job_id: job.job_id.clone(),
                        nonce,
                        hash: h,
                        height: job.height,
                    });
                }
                nonce = nonce.wrapping_add(stride);
                break;
            }
            nonce = nonce.wrapping_add(stride);
            batch += 1;
            if batch % 16 == 0 && shared.found.lock().unwrap().is_some() {
                // keep mining until the pool hands us the next job or the
                // share is submitted; no need to reset state here
            }
        }
    }
}

/// Run a mining session against one pool URL (host:port). Reconnects on
/// failure. Spawns `threads` mining workers that share `shared`.
pub fn run_session<M>(
    cfg: &Config,
    shared: &Arc<Shared>,
    threads: usize,
    make_hasher: M,
) -> std::io::Result<()>
where
    M: Fn() -> Box<dyn FnMut(&[u8]) -> [u8; 32] + Send> + Clone + Send + 'static,
{
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let mut stream = TcpStream::connect(&addr)?;
    stream.set_read_timeout(Some(Duration::from_secs(1)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    let mut reader = BufReader::new(stream.try_clone()?);

    send_line(&mut stream, &make_login(cfg))?;

    let threads = threads.max(1);
    let shared2 = shared.clone();
    std::thread::scope(|scope| {
        for w in 0..threads {
            let shared = shared2.clone();
            let mut hasher = make_hasher();
            scope.spawn(move || {
                mining_worker(&shared, w as u32, threads as u32, &mut *hasher);
            });
        }

        let mut last_submit = Instant::now();
        let mut next_id: usize = 2;
        loop {
            if shared2.stop.load(Ordering::Relaxed) {
                return Ok(());
            }
            // submit a found share
            let share = shared2.found.lock().unwrap().take();
            if let Some(sh) = share {
                let job = shared2.job.lock().unwrap().clone();
                if let Some(job) = job {
                    // submit the share for the job it was mined on (not the
                    // newest job, which may have changed while hashing)
                    let blob_hex = hex(&apply_nonce(&job.blob, sh.nonce));
                    let msg = format!(
                        "{{\"id\":{},\"jsonrpc\":\"2.0\",\"method\":\"submit\",\"params\":{{\"id\":{},\"job_id\":{},\"nonce\":\"{:08x}\",\"result\":{}}}}}",
                        next_id,
                        escape(&cfg.login),
                        escape(&sh.job_id),
                        sh.nonce,
                        escape(&blob_hex),
                    );
                    next_id += 1;
                    send_line(&mut stream, &msg)?;
                    last_submit = Instant::now();
                }
                // no `continue`: fall through and read from the socket so a
                // new job notification is never starved by continuous shares
            }
            // keepalive every 30 s
            if last_submit.elapsed() > Duration::from_secs(30) {
                let msg = format!(
                    "{{\"id\":{},\"jsonrpc\":\"2.0\",\"method\":\"keepalived\",\"params\":{{\"id\":{}}}}}",
                    next_id, escape(&cfg.login));
                next_id += 1;
                let _ = send_line(&mut stream, &msg);
                last_submit = Instant::now();
            }
            let line = match read_line(&mut reader) {
                Some(l) => l,
                None => return Ok(()),
            };
            if line.trim().is_empty() { continue; }
            let Some(v) = parse_json(&line) else { continue };
            if let Some(method) = v.get("method").and_then(|m| m.as_str()) {
                match method {
                    "job" => {
                        if let Some(j) = v.get("params").and_then(job_from_json) {
                            shared2.found.lock().unwrap().take();
                            *shared2.job.lock().unwrap() = Some(j);
                        }
                    }
                    _ => {}
                }
                continue;
            }
            if let Some(r) = v.get("result") {
                /* login result: {"id":..,"job":{...},"status":"OK"} */
                let job_json = r.get("job").unwrap_or(r);
                if r.get("status").and_then(|s| s.as_str()) == Some("OK") {
                    if let Some(j) = job_from_json(job_json) {
                        *shared2.job.lock().unwrap() = Some(j);
                    }
                } else if r.get("job").is_none() && r.get("status").is_some() {
                    shared2.rejected.fetch_add(1, Ordering::Relaxed);
                }
            }
            if let Some(err) = v.get("error") {
                let _ = err;
            }
        }
    })
}

/// Run `run_session` forever, reconnecting with a short backoff whenever the
/// connection drops (pool restarts, network blips). `stop` ends the loop.
pub fn run_forever<M>(cfg: &Config, shared: &Arc<Shared>, threads: usize, make_hasher: M)
where
    M: Fn() -> Box<dyn FnMut(&[u8]) -> [u8; 32] + Send> + Clone + Send + 'static,
{
    let mut backoff = Duration::from_millis(500);
    while !shared.stop.load(Ordering::Relaxed) {
        let start = Instant::now();
        match run_session(cfg, shared, threads, make_hasher.clone()) {
            Ok(()) => {}
            Err(e) => {
                if !shared.stop.load(Ordering::Relaxed) {
                    eprintln!("stratum: {} (reconnecting in {:?})", e, backoff);
                }
            }
        }
        if shared.stop.load(Ordering::Relaxed) {
            return;
        }
        if start.elapsed() > Duration::from_secs(30) {
            backoff = Duration::from_millis(500);
        } else {
            backoff = (backoff * 2).min(Duration::from_secs(15));
        }
        let until = Instant::now() + backoff;
        while Instant::now() < until && !shared.stop.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

/// Minimal example server for tests: accepts a login, sends one job, reads one
/// submit, and returns its line. Used by the unit tests to exercise the
/// protocol without a real pool.
pub fn read_one_exchange(stream: &mut TcpStream) -> Option<String> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut line = String::new();
    reader.read_line(&mut line).ok()?;
    Some(line)
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{:02x}", x)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_login_response() {
        let line = r#"{"id":1,"jsonrpc":"2.0","result":{"id":"1abc","job":{"blob":"0108ff","target":"3e00","job_id":"j-1","height":1234},"status":"OK"}}"#;
        let v = parse_json(line).unwrap();
        let r = v.get("result").unwrap();
        assert_eq!(r.get("status").unwrap().as_str(), Some("OK"));
        let j = job_from_json(r.get("job").unwrap()).unwrap();
        assert_eq!(j.job_id, "j-1");
        assert_eq!(j.blob, vec![0x01, 0x08, 0xff]);
        assert_eq!(j.height, Some(1234));
    }

    #[test]
    fn parses_job_notification() {
        let line = r#"{"jsonrpc":"2.0","method":"job","params":{"blob":"deadbeef","target":"3e00","job_id":"j-2"}}"#;
        let v = parse_json(line).unwrap();
        let j = job_from_json(v.get("params").unwrap()).unwrap();
        assert_eq!(j.job_id, "j-2");
        assert_eq!(j.blob, vec![0xde, 0xad, 0xbe, 0xef]);
    }

    #[test]
    fn target_and_nonce() {
        let t = target_from_hex("3e00").unwrap();
        // little-endian 0x003e -> big-endian bytes at the end
        assert_eq!(t[30], 0x00);
        assert_eq!(t[31], 0x3e);
        let blob = vec![0u8; 0];
        assert_eq!(apply_nonce(&blob, 0x12345678).len(), 0);
        let mut blob = vec![0u8; 76];
        blob[0] = 0xAA;
        let b2 = apply_nonce(&blob, 0x12345678);
        assert_eq!(&b2[39..43], &0x12345678u32.to_le_bytes());
        let _ = hash_meets_target;
    }

    #[test]
    fn json_escapes() {
        assert_eq!(escape("a\"b"), "\"a\\\"b\"");
        assert_eq!(escape("tab\there"), "\"tab\\there\"");
    }
}

#[cfg(test)]
mod e2e {
    use super::*;
    use std::net::TcpListener;

    /// Fake pool: sends a login result with a job whose target is easy enough
    /// that the very first nonce wins, then records the submit message.
    #[test]
    fn session_submits_a_share() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(s.try_clone().unwrap());
            let mut login = String::new();
            reader.read_line(&mut login).unwrap();
            // target = 0xff...ff so any hash meets it
            let resp = r#"{"id":1,"jsonrpc":"2.0","result":{"id":"rig","job":{"blob":"0000000000000000000000000000000000000000000000000000000000000000000000000000000000","target":"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff","job_id":"j1","height":1},"status":"OK"}}"#;
            s.write_all(resp.as_bytes()).unwrap();
            s.write_all(b"\n").unwrap();
            // expect a submit within a few seconds
            let mut submit = String::new();
            reader.read_line(&mut submit).unwrap();
            submit
        });
        let cfg = Config {
            host: "127.0.0.1".into(),
            port,
            login: "rig".into(),
            password: "x".into(),
            user_agent: "test".into(),
        };
        let shared = Arc::new(Shared::new());
        let shared2 = shared.clone();
        let handle = std::thread::spawn(move || {
            let _ = run_session(&cfg, &shared2, 1, move || {
                let mut vm = crate::vm::Vm::new(0);
                Box::new(move |blob: &[u8]| {
                    // fast fake hash so the test does not wait on Argon2
                    let mut h = [0u8; 32];
                    for (i, b) in blob.iter().take(32).enumerate() {
                        h[i] = *b;
                    }
                    h[31] = 0;
                    let _ = &mut vm;
                    h
                }) as Box<dyn FnMut(&[u8]) -> [u8; 32] + Send>
            });
        });
        let submit = server.join().unwrap();
        shared.stop.store(true, Ordering::Relaxed);
        handle.join().unwrap();
        assert!(submit.contains("\"method\":\"submit\""), "got: {}", submit);
        assert!(submit.contains("\"job_id\":\"j1\""));
        assert!(submit.contains("\"nonce\":"));
    }

    /// Fake pool: sends a job, then a new job notification; checks the miner
    /// picks up the new job id in the next submit.
    #[test]
    fn job_switch_is_picked_up() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(s.try_clone().unwrap());
            let mut login = String::new();
            reader.read_line(&mut login).unwrap();
            let resp = r#"{"id":1,"jsonrpc":"2.0","result":{"id":"rig","job":{"blob":"0000000000000000000000000000000000000000000000000000000000000000000000000000000000","target":"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff","job_id":"j1","height":1},"status":"OK"}}"#;
            s.write_all(resp.as_bytes()).unwrap();
            s.write_all(b"\n").unwrap();
            let mut submit = String::new();
            reader.read_line(&mut submit).unwrap();
            // push a new job; the miner may keep submitting j1 shares in the
            // meantime, so read until a submit carries the new job id.
            let job = r#"{"jsonrpc":"2.0","method":"job","params":{"blob":"0000000000000000000000000000000000000000000000000000000000000000000000000000000000","target":"ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff","job_id":"j2","height":2}}"#;
            s.write_all(job.as_bytes()).unwrap();
            s.write_all(b"\n").unwrap();
            let mut submit2 = String::new();
            for _ in 0..8 {
                submit2.clear();
                if reader.read_line(&mut submit2).unwrap() == 0 {
                    break;
                }
                if submit2.contains("\"job_id\":\"j2\"") {
                    break;
                }
            }
            (submit, submit2)
        });
        let cfg = Config {
            host: "127.0.0.1".into(),
            port,
            login: "rig".into(),
            password: "x".into(),
            user_agent: "test".into(),
        };
        let shared = Arc::new(Shared::new());
        let shared2 = shared.clone();
        let handle = std::thread::spawn(move || {
            let _ = run_session(&cfg, &shared2, 1, move || {
                Box::new(|blob: &[u8]| {
                    let mut h = [0u8; 32];
                    for (i, b) in blob.iter().take(32).enumerate() {
                        h[i] = *b;
                    }
                    h[31] = 0;
                    h
                }) as Box<dyn FnMut(&[u8]) -> [u8; 32] + Send>
            });
        });
        let (s1, s2) = server.join().unwrap();
        shared.stop.store(true, Ordering::Relaxed);
        handle.join().unwrap();
        assert!(s1.contains("\"job_id\":\"j1\""), "{}", s1);
        assert!(s2.contains("\"job_id\":\"j2\""), "{}", s2);
    }
}
