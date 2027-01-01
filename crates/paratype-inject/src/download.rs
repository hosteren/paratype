//! Verified HTTPS downloader with pure-Rust streaming SHA-256 (FIPS 180-4).
//!
//! Zero extra crate dependencies so the workspace lockfile stays minimal.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use reqwest::blocking::Client;
use reqwest::redirect::Policy;
use reqwest::Url;

const PROGRESS_INTERVAL: Duration = Duration::from_millis(80);
const PROGRESS_BYTES: u64 = 128 * 1024;
const CHUNK_SIZE: usize = 64 * 1024;
const DEFAULT_MAX_DOWNLOAD_BYTES: u64 = 16 * 1024 * 1024 * 1024;
static PART_SEQ: AtomicU64 = AtomicU64::new(0);

fn validate_download_url(url: &Url) -> Result<(), String> {
    if url.scheme() != "https" {
        return Err("refusing non-HTTPS download URL".to_string());
    }
    let Some(host) = url.host_str() else {
        return Err("download URL missing host".to_string());
    };
    let clean = host
        .trim_matches(|c| c == '[' || c == ']')
        .to_ascii_lowercase();
    if clean == "localhost" || clean.ends_with(".localhost") {
        return Err("refusing loopback download host".to_string());
    }
    if let Ok(ip) = clean.parse::<IpAddr>() {
        let disallowed = match ip {
            IpAddr::V4(v4) => v4.is_loopback() || v4.is_unspecified() || v4.is_link_local(),
            IpAddr::V6(v6) => {
                v6.is_loopback() || v6.is_unspecified() || (v6.segments()[0] & 0xffc0) == 0xfe80
            }
        };
        if disallowed {
            return Err("refusing loopback or link-local download host".to_string());
        }
    }
    Ok(())
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

struct Sha256 {
    state: [u32; 8],
    bit_len: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            bit_len: 0,
            buf: [0u8; 64],
            buf_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.bit_len = self.bit_len.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.bit_len;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = String::with_capacity(64);
        for word in self.state {
            for b in word.to_be_bytes() {
                out.push(hex_nibble(b >> 4));
                out.push(hex_nibble(b & 0x0f));
            }
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

fn hex_nibble(n: u8) -> char {
    match n {
        0..=9 => (b'0' + n) as char,
        10..=15 => (b'a' + (n - 10)) as char,
        _ => unreachable!(),
    }
}

/// Computes the lowercase hex SHA-256 digest of a file on disk.
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; CHUNK_SIZE];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

/// Streams an HTTPS URL to `<dest>.part`, checks SHA-256, and atomically moves it into `dest`.
///
/// If `dest` already exists and is non-empty, its SHA-256 is verified without overwriting it.
pub fn download_verified(
    url: &str,
    dest: &Path,
    expected_sha256: &str,
    cancel: &AtomicBool,
    on_progress: impl FnMut(u64, Option<u64>),
) -> Result<PathBuf, String> {
    download_verified_with_limit(
        url,
        dest,
        expected_sha256,
        DEFAULT_MAX_DOWNLOAD_BYTES,
        cancel,
        on_progress,
    )
}

pub fn download_verified_with_limit(
    url: &str,
    dest: &Path,
    expected_sha256: &str,
    max_bytes: u64,
    cancel: &AtomicBool,
    mut on_progress: impl FnMut(u64, Option<u64>),
) -> Result<PathBuf, String> {
    let parsed_url = Url::parse(url).map_err(|_| "invalid download URL".to_string())?;
    validate_download_url(&parsed_url)?;
    let expected = expected_sha256.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("invalid expected SHA-256 checksum".to_string());
    }

    if let Ok(meta) = fs::metadata(dest) {
        if meta.is_file() && meta.len() > 0 {
            let actual = sha256_file(dest)?;
            if actual == expected {
                on_progress(meta.len(), Some(meta.len()));
                return Ok(dest.to_path_buf());
            }
            return Err(format!(
                "file already exists with a different checksum (left untouched): {}",
                dest.display()
            ));
        }
    }

    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }

    let seq = PART_SEQ.fetch_add(1, Ordering::Relaxed);
    let part = PathBuf::from(format!(
        "{}.part.{}.{}",
        dest.display(),
        std::process::id(),
        seq
    ));
    let _ = fs::remove_file(&part);

    let redirect_policy = Policy::custom(|attempt| {
        if attempt.previous().len() >= 10 {
            return attempt.error("too many redirects");
        }
        if let Err(msg) = validate_download_url(attempt.url()) {
            return attempt.error(msg);
        }
        attempt.follow()
    });
    let client = Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(3600))
        .redirect(redirect_policy)
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let mut resp = client
        .get(parsed_url)
        .send()
        .map_err(|e| format!("download failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("download failed: HTTP {}", resp.status()));
    }
    let total = resp.content_length();
    if let Some(len) = total {
        if len > max_bytes {
            return Err("download exceeds maximum allowed size".to_string());
        }
    }

    let result = (|| -> Result<PathBuf, String> {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut out = opts
            .open(&part)
            .map_err(|e| format!("create temp file: {e}"))?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; CHUNK_SIZE];
        let mut downloaded: u64 = 0;
        let mut last_bytes: u64 = 0;
        let mut last_tick = Instant::now();

        on_progress(0, total);
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err("download cancelled".to_string());
            }
            let n = resp
                .read(&mut buf)
                .map_err(|e| format!("download interrupted: {e}"))?;
            if n == 0 {
                break;
            }
            downloaded = downloaded.saturating_add(n as u64);
            if downloaded > max_bytes {
                return Err("download exceeds maximum allowed size".to_string());
            }
            out.write_all(&buf[..n])
                .map_err(|e| format!("write error: {e}"))?;
            hasher.update(&buf[..n]);

            if downloaded - last_bytes >= PROGRESS_BYTES || last_tick.elapsed() >= PROGRESS_INTERVAL
            {
                on_progress(downloaded, total);
                last_bytes = downloaded;
                last_tick = Instant::now();
            }
        }
        out.sync_all().map_err(|e| format!("sync error: {e}"))?;
        drop(out);

        on_progress(downloaded, total.or(Some(downloaded)));
        let actual = hasher.finalize_hex();
        if actual != expected {
            return Err("SHA-256 checksum mismatch; download discarded".to_string());
        }
        fs::rename(&part, dest).map_err(|e| format!("install downloaded file: {e}"))?;
        Ok(dest.to_path_buf())
    })();

    if result.is_err() {
        let _ = fs::remove_file(&part);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha256_bytes(data: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(data);
        h.finalize_hex()
    }

    #[test]
    fn nist_sha256_vectors() {
        assert_eq!(
            sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Streaming across block boundary
        let mut h = Sha256::new();
        h.update(b"abcdbcdecdefdefgefghfghighij");
        h.update(b"hijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            h.finalize_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn rejects_non_https_url() {
        let dest = std::env::temp_dir().join("paratype-non-https.bin");
        let cancel = AtomicBool::new(false);
        let err = download_verified(
            "http://example.com/model.gguf",
            &dest,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            &cancel,
            |_, _| {},
        )
        .unwrap_err();
        assert!(err.contains("HTTPS"));
    }

    #[test]
    fn existing_file_match_and_mismatch() {
        let dir = std::env::temp_dir().join(format!("paratype-dl-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("abc.bin");
        fs::write(&file, b"abc").unwrap();

        let abc_sha = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let cancel = AtomicBool::new(false);
        let mut seen = Vec::new();
        let ok = download_verified(
            "https://example.com/abc.bin",
            &file,
            abc_sha,
            &cancel,
            |done, total| seen.push((done, total)),
        )
        .unwrap();
        assert_eq!(ok, file);
        assert_eq!(seen, vec![(3, Some(3))]);

        let wrong_sha = "0000000000000000000000000000000000000000000000000000000000000000";
        let err = download_verified(
            "https://example.com/abc.bin",
            &file,
            wrong_sha,
            &cancel,
            |_, _| {},
        )
        .unwrap_err();
        assert!(err.contains("different checksum"));
        // File must be left untouched
        assert_eq!(fs::read(&file).unwrap(), b"abc");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_loopback_and_link_local_download_urls() {
        for bad in [
            "http://example.com/m.gguf",
            "https://127.0.0.1/m.gguf",
            "https://localhost/m.gguf",
            "https://[::1]/m.gguf",
            "https://169.254.169.254/latest/meta-data",
            "https://0.0.0.0/m.gguf",
        ] {
            let url = Url::parse(bad).unwrap();
            assert!(
                validate_download_url(&url).is_err(),
                "expected rejection for {bad}"
            );
        }
        let ok = Url::parse("https://huggingface.co/owner/repo/resolve/main/m.gguf").unwrap();
        assert!(validate_download_url(&ok).is_ok());
    }
}
