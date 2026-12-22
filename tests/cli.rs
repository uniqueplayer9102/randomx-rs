//! End-to-end tests for the rxminer CLI (run the built binary).

use std::process::Command;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_rxminer"))
}

fn out(cmd: &mut Command) -> (String, String, bool) {
    let o = cmd.output().expect("spawn rxminer");
    (
        String::from_utf8_lossy(&o.stdout).to_string(),
        String::from_utf8_lossy(&o.stderr).to_string(),
        o.status.success(),
    )
}

#[test]
fn cli_hash_and_verify_vectors() {
    let (so, _, ok) = out(bin().args(["--key", "test key 000", "hash", "This is a test"]));
    assert!(ok);
    assert_eq!(so.trim(), "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f");

    let (so, _, ok) = out(bin().args(["--key", "test key 000", "--v2", "hash", "This is a test"]));
    assert!(ok);
    assert_eq!(so.trim(), "22ec6b861b3eb23686b2efbad69513c967ecfce80983df66c9c5b4fbfb4cdb6f");

    // hex input is decoded as bytes: "5468697320697320612074657374" == "This is a test"
    let (so, _, ok) = out(bin().args(["--key", "test key 000", "hash", "5468697320697320612074657374"]));
    assert!(ok);
    assert_eq!(so.trim(), "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f");

    // verify takes the key as an argument
    let (so, _, ok) = out(bin().args(["verify", "test key 000", "This is a test"]));
    assert!(ok);
    assert_eq!(so.trim(), "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f");
}

#[test]
fn cli_commit_and_info() {
    let (so, _, ok) = out(bin().args(["--key", "test key 000", "commit", "This is a test"]));
    assert!(ok);
    assert!(so.contains("d53ccf348b75291b7be76f0a7ac8208bbced734b912f6fca60539ab6f86be919"), "{}", so);

    let (so, _, ok) = out(bin().args(["info"]));
    assert!(ok);
    assert!(so.contains("jit"), "{}", so);
    assert!(so.contains("dataset items"), "{}", so);
}

#[test]
fn cli_bench_and_mine() {
    let (so, _, ok) = out(bin().args(["--key", "test key 000", "bench", "2"]));
    assert!(ok);
    assert!(so.contains("H/s"), "{}", so);

    let (so, _, ok) = out(bin().args(["--key", "test key 000", "mine", "8", "2000"]));
    assert!(ok);
    assert!(so.contains("found nonce"), "{}", so);
    // the hash printed must really have at least 8 leading zero bits
    let hash_hex = so.split("-> ").nth(1).unwrap().split(' ').next().unwrap();
    assert!(hash_hex.starts_with("00"), "{}", so);
}


#[test]
fn cli_cache_file_roundtrip() {
    let dir = std::env::temp_dir();
    let path = dir.join(format!("rxc_{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let p = path.to_str().unwrap();
    let (a, _, ok) = out(bin().args(["--key", "test key 000", "--cache-file", p, "hash", "This is a test"]));
    assert!(ok);
    assert_eq!(a.trim(), "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f");
    // second run loads the cache from disk instead of refilling Argon2
    let (b, _, ok) = out(bin().args(["--key", "test key 000", "--cache-file", p, "hash", "This is a test"]));
    assert!(ok);
    assert_eq!(b.trim(), a.trim());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn cli_soft_aes_and_no_batch_match() {
    let (a, _, ok) = out(bin().args(["--key", "test key 000", "--soft-aes", "hash", "This is a test"]));
    assert!(ok);
    assert_eq!(a.trim(), "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f");

    let (b, _, ok) = out(bin().args(["--key", "test key 000", "--no-batch", "bench", "2"]));
    assert!(ok);
    assert!(b.contains("H/s"), "{}", b);
}


#[test]
fn cli_verify_dataset_rejects_a_bogus_file() {
    // A file that is not a dataset should be rejected with a non-zero exit.
    let dir = std::env::temp_dir();
    let path = dir.join(format!("rxds_{}.bin", std::process::id()));
    std::fs::write(&path, b"not a dataset").unwrap();
    let o = bin()
        .args(["--key", "test key 000", "verify-dataset", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!o.status.success());
    let _ = std::fs::remove_file(&path);
}


#[test]
fn cli_selftest_and_batch() {
    let (so, _, ok) = out(bin().args(["selftest"]));
    assert!(ok);
    assert!(so.contains("all vectors passed"), "{}", so);

    // batch reads lines from stdin
    use std::io::Write;
    let mut child = bin()
        .args(["--key", "test key 000", "batch"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"This is a test\nLorem ipsum dolor sit amet\n")
        .unwrap();
    let o = child.wait_with_output().unwrap();
    let so = String::from_utf8_lossy(&o.stdout);
    let lines: Vec<&str> = so.lines().collect();
    assert_eq!(lines.len(), 2, "{}", so);
    assert_eq!(lines[0], "639183aae1bf4c9a35884cb46b09cad9175f04efd7684e7262a0ac1c2f0b4e3f");
    assert_eq!(lines[1], "300a0adb47603dedb42228ccb2b211104f4da45af709cd7547cd049e9489c969");
}


#[test]
fn cli_bench_commit_and_seed() {
    let (so, _, ok) = out(bin().args(["--key", "test key 000", "--commit", "bench", "2"]));
    assert!(ok);
    assert!(so.contains("H/s"), "{}", so);

    let (so, _, ok) = out(bin().args(["--seed", "0", "bench", "2"]));
    assert!(ok);
    assert!(so.contains("H/s"), "{}", so);
}
