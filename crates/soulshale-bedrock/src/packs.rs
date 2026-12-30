//! Bedrock resource pack (`.mcpack` / `.zip`) loading, manifest parsing, and chunk slicing.
//!
//! Reads bounded archives from disk, extracts `manifest.json` using a minimal pure-Rust ZIP
//! central-directory parser (zero extra dependencies), computes the SHA-256 hash expected by
//! `ResourcePackDataInfo`, and slices payloads into fixed-size chunks for
//! `ResourcePackChunkData`.

use std::collections::HashSet;
use std::fmt;
use std::io::Read;
use std::path::Path;

use flate2::read::DeflateDecoder;
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Chunk size advertised in `ResourcePackDataInfo` (128 KiB).
pub const CHUNK_SIZE: u32 = 128 * 1024;
/// Maximum number of resource packs loaded from one directory.
pub const MAX_PACKS: usize = 16;
/// Maximum uncompressed `.mcpack` file size accepted (64 MiB).
pub const MAX_PACK_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum uncompressed `manifest.json` size accepted (256 KiB).
const MAX_MANIFEST_BYTES: u64 = 256 * 1024;
/// Maximum ZIP central-directory entries scanned when locating `manifest.json`.
const MAX_ZIP_ENTRIES: usize = 100_000;
/// Maximum EOCD search tail (`22`-byte fixed record + `65_535`-byte ZIP comment).
const MAX_EOCD_SEARCH: usize = 22 + 65_535;
/// EOCD signature (`PK\x05\x06`).
const SIG_EOCD: [u8; 4] = [0x50, 0x4b, 0x05, 0x06];
/// Central directory file header signature (`PK\x01\x02`).
const SIG_CD: [u8; 4] = [0x50, 0x4b, 0x01, 0x02];
/// Local file header signature (`PK\x03\x04`).
const SIG_LOCAL: [u8; 4] = [0x50, 0x4b, 0x03, 0x04];

/// One validated Bedrock resource pack ready to serve over RakNet or NetherNet.
#[derive(Clone)]
pub struct ResourcePack {
    /// Pack UUID as 128-bit integer (matches `io::write_uuid` order: `hi`, `lo` as LE `u64`s).
    pub uuid: u128,
    /// Canonical lowercase hyphenated UUID string.
    pub uuid_str: String,
    /// Dotted semantic version string (`"major.minor.patch"`).
    pub version: String,
    /// Human-readable pack name from `manifest.json`.
    pub name: String,
    /// Raw SHA-256 digest of `data` (32 bytes, sent in `ResourcePackDataInfo`).
    pub sha256: [u8; 32],
    /// Raw `.mcpack` archive bytes.
    pub data: Vec<u8>,
    /// Precomputed key `"<uuid_str>_<version>"`.
    key: String,
}

impl fmt::Debug for ResourcePack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResourcePack")
            .field("uuid", &self.uuid_str)
            .field("version", &self.version)
            .field("name", &self.name)
            .field("bytes", &self.data.len())
            .finish_non_exhaustive()
    }
}

impl ResourcePack {
    /// Parses and validates an `.mcpack` archive already in memory.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self, String> {
        let len_u64 = u64::try_from(data.len()).map_err(|_| "pack size overflow".to_owned())?;
        if len_u64 == 0 {
            return Err("pack archive is empty".to_owned());
        }
        if len_u64 > MAX_PACK_BYTES {
            return Err(format!(
                "pack archive is {len_u64} bytes, above limit {MAX_PACK_BYTES}"
            ));
        }

        let manifest_bytes = extract_zip_entry(&data, "manifest.json")?;
        let manifest: Value = serde_json::from_slice(&manifest_bytes)
            .map_err(|e| format!("invalid manifest.json: {e}"))?;
        let header = manifest
            .get("header")
            .and_then(Value::as_object)
            .ok_or_else(|| "manifest.json missing header object".to_owned())?;

        let raw_uuid = header
            .get("uuid")
            .and_then(Value::as_str)
            .ok_or_else(|| "manifest.json missing header.uuid".to_owned())?;
        let (uuid, uuid_str) = parse_uuid(raw_uuid)?;

        let version_arr = header
            .get("version")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 3)
            .ok_or_else(|| "manifest.json header.version must be [major, minor, patch]".to_owned())?;
        let mut parts = [0u64; 3];
        for (dst, val) in parts.iter_mut().zip(version_arr.iter()) {
            *dst = val
                .as_u64()
                .ok_or_else(|| "manifest.json header.version elements must be non-negative integers".to_owned())?;
        }
        let [major, minor, patch] = parts;
        let version = format!("{major}.{minor}.{patch}");
        let name = header
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("Bedrock Resource Pack")
            .chars()
            .filter(|c| !c.is_control())
            .take(128)
            .collect();

        let digest = Sha256::digest(&data);
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&digest);
        let key = format!("{uuid_str}_{version}");

        Ok(Self {
            uuid,
            uuid_str,
            version,
            name,
            sha256,
            data,
            key,
        })
    }

    /// Reads and validates a single `.mcpack` / `.zip` file from disk.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let meta = std::fs::metadata(path)
            .map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
        if !meta.is_file() {
            return Err(format!("{} is not a regular file", path.display()));
        }
        if meta.len() > MAX_PACK_BYTES {
            return Err(format!(
                "{} is {} bytes, above limit {MAX_PACK_BYTES}",
                path.display(),
                meta.len()
            ));
        }
        let bytes = std::fs::read(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        Self::from_bytes(bytes)
    }

    /// Identifier used in `ResourcePackDataInfo` / `ResourcePackChunk*` (`"<uuid>_<version>"`).
    pub fn key(&self) -> &str {
        &self.key
    }

    /// Archive byte length as `u64`.
    pub fn size(&self) -> u64 {
        u64::try_from(self.data.len()).unwrap_or(u64::MAX)
    }

    /// Total number of [`CHUNK_SIZE`] chunks required to transfer this pack.
    pub fn chunk_count(&self) -> u32 {
        let chunk_sz = usize::try_from(CHUNK_SIZE).unwrap_or(131_072);
        let count = self.data.len().div_ceil(chunk_sz);
        u32::try_from(count).unwrap_or(u32::MAX)
    }

    /// Returns `(byte_offset, chunk_slice)` for `index`, or `None` if out of range.
    pub fn chunk(&self, index: u32) -> Option<(u64, &[u8])> {
        let chunk_sz = usize::try_from(CHUNK_SIZE).ok()?;
        let idx = usize::try_from(index).ok()?;
        let start = idx.checked_mul(chunk_sz)?;
        if start >= self.data.len() {
            return None;
        }
        let end = start.saturating_add(chunk_sz).min(self.data.len());
        let slice = self.data.get(start..end)?;
        let offset = u64::try_from(start).ok()?;
        Some((offset, slice))
    }

    /// Matches a client-requested pack ID (`"<uuid>_<version>"` or bare `"<uuid>"`).
    pub fn matches_id(&self, id: &str) -> bool {
        id == self.key || id.eq_ignore_ascii_case(&self.key) || id.eq_ignore_ascii_case(&self.uuid_str)
    }

    /// Lowercase 64-character hex SHA-256 string (for logs and diagnostics).
    pub fn sha256_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for b in self.sha256 {
            use fmt::Write as _;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }
}

/// Loads up to [`MAX_PACKS`] valid `.mcpack` / `.zip` resource packs from `dir`.
///
/// Entries are sorted by filename for deterministic stack ordering. Invalid archives and duplicate
/// pack keys are skipped with a warning log so one bad file cannot block server startup.
pub fn load_packs_from_dir(dir: &Path) -> Result<Vec<ResourcePack>, String> {
    if !dir.exists() {
        return Err(format!("directory {} does not exist", dir.display()));
    }
    let rd = std::fs::read_dir(dir)
        .map_err(|e| format!("cannot read directory {}: {e}", dir.display()))?;

    let mut paths = Vec::new();
    for entry in rd {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let ext = path
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .unwrap_or_default();
        if ext == "mcpack" || ext == "zip" {
            paths.push(path);
        }
    }
    paths.sort();

    let mut packs = Vec::new();
    let mut seen = HashSet::new();
    for path in paths {
        if packs.len() >= MAX_PACKS {
            log::warn!(
                "Bedrock resource pack limit ({MAX_PACKS}) reached; skipping {}",
                path.display()
            );
            break;
        }
        match ResourcePack::from_file(&path) {
            Ok(pack) => {
                if !seen.insert(pack.key.clone()) {
                    log::warn!(
                        "Duplicate Bedrock resource pack {} in {}; skipped",
                        pack.key,
                        path.display()
                    );
                    continue;
                }
                log::info!(
                    "Loaded Bedrock resource pack '{}' ({}, {} bytes, {} chunks, sha256={})",
                    pack.name,
                    pack.key,
                    pack.data.len(),
                    pack.chunk_count(),
                    pack.sha256_hex()
                );
                packs.push(pack);
            }
            Err(e) => {
                log::warn!(
                    "Skipping invalid Bedrock resource pack {}: {e}",
                    path.display()
                );
            }
        }
    }
    Ok(packs)
}

/// Parses a hyphenated or bare 32-hex UUID into `(u128, canonical_lowercase_hyphenated)`.
fn parse_uuid(raw: &str) -> Result<(u128, String), String> {
    let hex: String = raw.trim().chars().filter(|c| *c != '-').collect();
    if hex.len() != 32 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("invalid UUID {raw:?}"));
    }
    let val = u128::from_str_radix(&hex, 16).map_err(|_| format!("invalid UUID {raw:?}"))?;
    let low = hex.to_ascii_lowercase();
    let g1 = low.get(0..8).unwrap_or_default();
    let g2 = low.get(8..12).unwrap_or_default();
    let g3 = low.get(12..16).unwrap_or_default();
    let g4 = low.get(16..20).unwrap_or_default();
    let g5 = low.get(20..32).unwrap_or_default();
    Ok((val, format!("{g1}-{g2}-{g3}-{g4}-{g5}")))
}

fn read_u16_le(data: &[u8], offset: usize) -> Option<u16> {
    let end = offset.checked_add(2)?;
    let slice = data.get(offset..end)?;
    let arr: [u8; 2] = slice.try_into().ok()?;
    Some(u16::from_le_bytes(arr))
}

fn read_u32_le(data: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = data.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

/// Extracts a single bounded file (such as `manifest.json`) from a ZIP archive in memory.
fn extract_zip_entry(zip: &[u8], target: &str) -> Result<Vec<u8>, String> {
    if zip.len() < 22 {
        return Err("archive too small to be a valid ZIP".to_owned());
    }
    let search_start = zip.len().saturating_sub(MAX_EOCD_SEARCH);
    let mut eocd_pos = None;
    let mut pos = zip.len().saturating_sub(22);
    loop {
        if let Some(sig_end) = pos.checked_add(4)
            && zip.get(pos..sig_end) == Some(SIG_EOCD.as_slice())
        {
            eocd_pos = Some(pos);
            break;
        }
        if pos <= search_start {
            break;
        }
        pos = pos.saturating_sub(1);
    }
    let eocd = eocd_pos.ok_or_else(|| "missing ZIP end-of-central-directory record".to_owned())?;
    let total_entries = usize::from(
        read_u16_le(zip, eocd.saturating_add(10))
            .ok_or_else(|| "truncated ZIP EOCD entry count".to_owned())?,
    );
    if total_entries > MAX_ZIP_ENTRIES {
        return Err(format!("ZIP entry count {total_entries} exceeds limit {MAX_ZIP_ENTRIES}"));
    }
    let cd_size = usize::try_from(
        read_u32_le(zip, eocd.saturating_add(12))
            .ok_or_else(|| "truncated ZIP EOCD directory size".to_owned())?,
    )
    .map_err(|_| "ZIP directory size overflow".to_owned())?;
    let cd_offset = usize::try_from(
        read_u32_le(zip, eocd.saturating_add(16))
            .ok_or_else(|| "truncated ZIP EOCD directory offset".to_owned())?,
    )
    .map_err(|_| "ZIP directory offset overflow".to_owned())?;
    let cd_end = cd_offset
        .checked_add(cd_size)
        .filter(|&e| e <= zip.len())
        .ok_or_else(|| "ZIP central directory out of bounds".to_owned())?;

    let mut cur = cd_offset;
    for _ in 0..total_entries {
        let header_end = cur.checked_add(46).filter(|&e| e <= cd_end)
            .ok_or_else(|| "truncated ZIP central directory header".to_owned())?;
        if zip.get(cur..cur.saturating_add(4)) != Some(SIG_CD.as_slice()) {
            return Err("corrupt ZIP central directory signature".to_owned());
        }
        let method = read_u16_le(zip, cur.saturating_add(10)).unwrap_or(u16::MAX);
        let comp_size = usize::try_from(read_u32_le(zip, cur.saturating_add(20)).unwrap_or(0))
            .map_err(|_| "ZIP compressed size overflow".to_owned())?;
        let uncomp_size = u64::from(read_u32_le(zip, cur.saturating_add(24)).unwrap_or(0));
        let name_len = usize::from(read_u16_le(zip, cur.saturating_add(28)).unwrap_or(0));
        let extra_len = usize::from(read_u16_le(zip, cur.saturating_add(30)).unwrap_or(0));
        let comment_len = usize::from(read_u16_le(zip, cur.saturating_add(32)).unwrap_or(0));
        let local_offset = usize::try_from(read_u32_le(zip, cur.saturating_add(42)).unwrap_or(0))
            .map_err(|_| "ZIP local offset overflow".to_owned())?;

        let name_end = header_end
            .checked_add(name_len)
            .filter(|&e| e <= cd_end)
            .ok_or_else(|| "truncated ZIP entry name".to_owned())?;
        let next = name_end
            .checked_add(extra_len)
            .and_then(|v| v.checked_add(comment_len))
            .filter(|&e| e <= cd_end)
            .ok_or_else(|| "truncated ZIP central directory metadata".to_owned())?;

        let name_bytes = zip.get(header_end..name_end).unwrap_or_default();
        if let Ok(name) = std::str::from_utf8(name_bytes)
            && name == target
        {
            if uncomp_size > MAX_MANIFEST_BYTES {
                return Err(format!("{target} exceeds limit {MAX_MANIFEST_BYTES} bytes"));
            }
            return read_local_payload(zip, local_offset, method, comp_size, target);
        }
        cur = next;
    }

    Err(format!("{target} not found in archive"))
}

fn read_local_payload(
    zip: &[u8],
    local_offset: usize,
    method: u16,
    comp_size: usize,
    target: &str,
) -> Result<Vec<u8>, String> {
    if local_offset.checked_add(30).is_none_or(|e| e > zip.len()) {
        return Err(format!("invalid local header offset for {target}"));
    }
    if zip.get(local_offset..local_offset.saturating_add(4)) != Some(SIG_LOCAL.as_slice()) {
        return Err(format!("corrupt local header signature for {target}"));
    }
    let local_name_len = usize::from(read_u16_le(zip, local_offset.saturating_add(26)).unwrap_or(0));
    let local_extra_len = usize::from(read_u16_le(zip, local_offset.saturating_add(28)).unwrap_or(0));
    let data_start = local_offset
        .checked_add(30)
        .and_then(|v| v.checked_add(local_name_len))
        .and_then(|v| v.checked_add(local_extra_len))
        .ok_or_else(|| format!("local data offset overflow for {target}"))?;
    let data_end = data_start
        .checked_add(comp_size)
        .filter(|&e| e <= zip.len())
        .ok_or_else(|| format!("compressed payload out of bounds for {target}"))?;
    let raw = zip.get(data_start..data_end).unwrap_or_default();

    match method {
        0 => {
            if u64::try_from(raw.len()).unwrap_or(u64::MAX) > MAX_MANIFEST_BYTES {
                return Err(format!("{target} exceeds limit {MAX_MANIFEST_BYTES} bytes"));
            }
            Ok(raw.to_vec())
        }
        8 => {
            let cap = MAX_MANIFEST_BYTES.saturating_add(1);
            let mut out = Vec::new();
            let mut dec = DeflateDecoder::new(raw).take(cap);
            dec.read_to_end(&mut out)
                .map_err(|e| format!("failed to deflate {target}: {e}"))?;
            if u64::try_from(out.len()).unwrap_or(u64::MAX) > MAX_MANIFEST_BYTES {
                return Err(format!(
                    "{target} expanded past limit {MAX_MANIFEST_BYTES} bytes"
                ));
            }
            Ok(out)
        }
        other => Err(format!("unsupported ZIP compression method {other} for {target}")),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::DeflateEncoder;
    use std::io::Write;

    /// Builds a minimal single-file (or multi-file) ZIP archive in memory for unit tests.
    pub(crate) fn build_test_zip(files: &[(&str, &[u8], bool)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, payload, deflate) in files {
            let local_off = u32::try_from(out.len()).unwrap_or(0);
            let compressed = if deflate {
                let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
                let _ = enc.write_all(payload);
                enc.finish().unwrap_or_default()
            } else {
                payload.to_vec()
            };
            let method: u16 = if deflate { 8 } else { 0 };
            let name_b = name.as_bytes();
            let name_len = u16::try_from(name_b.len()).unwrap_or(0);
            let comp_len = u32::try_from(compressed.len()).unwrap_or(0);
            let uncomp_len = u32::try_from(payload.len()).unwrap_or(0);

            out.extend_from_slice(&SIG_LOCAL);
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&method.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes()); // crc unused by manifest extractor
            out.extend_from_slice(&comp_len.to_le_bytes());
            out.extend_from_slice(&uncomp_len.to_le_bytes());
            out.extend_from_slice(&name_len.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name_b);
            out.extend_from_slice(&compressed);

            cd.extend_from_slice(&SIG_CD);
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&method.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&comp_len.to_le_bytes());
            cd.extend_from_slice(&uncomp_len.to_le_bytes());
            cd.extend_from_slice(&name_len.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&local_off.to_le_bytes());
            cd.extend_from_slice(name_b);
        }
        let cd_off = u32::try_from(out.len()).unwrap_or(0);
        let cd_sz = u32::try_from(cd.len()).unwrap_or(0);
        let entries = u16::try_from(files.len()).unwrap_or(0);
        out.extend_from_slice(&cd);
        out.extend_from_slice(&SIG_EOCD);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&entries.to_le_bytes());
        out.extend_from_slice(&entries.to_le_bytes());
        out.extend_from_slice(&cd_sz.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn parses_stored_and_deflated_mcpack_and_slices_chunks() {
        let manifest = br#"{
            "format_version": 2,
            "header": {
                "name": "Demo Pack",
                "uuid": "e6f7d9a9-d687-4eed-bee6-af8c64cfbd00",
                "version": [1, 2, 3]
            }
        }"#;
        let big = vec![0xABu8; 300_000];
        for deflate in [false, true] {
            let zip = build_test_zip(&[("manifest.json", manifest, deflate), ("blob.bin", &big, false)]);
            let pack = ResourcePack::from_bytes(zip.clone()).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(pack.uuid_str, "e6f7d9a9-d687-4eed-bee6-af8c64cfbd00");
            assert_eq!(pack.version, "1.2.3");
            assert_eq!(pack.key(), "e6f7d9a9-d687-4eed-bee6-af8c64cfbd00_1.2.3");
            assert!(pack.chunk_count() >= 3);

            let mut reassembled = Vec::with_capacity(pack.data.len());
            for idx in 0..pack.chunk_count() {
                let (off, chunk) = pack.chunk(idx).unwrap_or_else(|| panic!("missing chunk {idx}"));
                assert_eq!(off, u64::try_from(reassembled.len()).unwrap_or(u64::MAX));
                reassembled.extend_from_slice(chunk);
            }
            assert!(pack.chunk(pack.chunk_count()).is_none());
            assert_eq!(reassembled, zip);
        }
    }

    #[test]
    fn rejects_invalid_archives_and_bad_uuids() {
        assert!(ResourcePack::from_bytes(Vec::new()).is_err());
        assert!(ResourcePack::from_bytes(b"not a zip archive at all".to_vec()).is_err());
        let bad_uuid = build_test_zip(&[(
            "manifest.json",
            br#"{"header":{"uuid":"not-a-uuid","version":[1,0,0]}}"#,
            false,
        )]);
        assert!(ResourcePack::from_bytes(bad_uuid).is_err());
    }

    #[test]
    fn raknet_pe_client_downloads_multi_chunk_mcpack_and_verifies_sha256() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let manifest = br#"{
            "format_version": 2,
            "header": {
                "name": "Loopback Test Pack",
                "uuid": "e6f7d9a9-d687-4eed-bee6-af8c64cfbd00",
                "version": [1, 4, 2]
            }
        }"#;
        let mut blob = vec![0u8; 320_000];
        for (i, b) in blob.iter_mut().enumerate() {
            *b = u8::try_from(i.checked_rem(251).unwrap_or(0)).unwrap_or(0);
        }
        let mcpack = build_test_zip(&[
            ("manifest.json", manifest, true),
            ("textures/test.bin", &blob, false),
        ]);
        let pack = ResourcePack::from_bytes(mcpack.clone()).unwrap_or_else(|e| panic!("{e}"));
        let expected_key = pack.key().to_owned();
        let expected_sha = pack.sha256;

        let joined = Arc::new(AtomicBool::new(false));
        let joined_flag = Arc::clone(&joined);
        let connector: crate::Connector = Arc::new(move |_profile, _addr| {
            joined_flag.store(true, Ordering::SeqCst);
            let (to_server, _from_client) = tokio::sync::mpsc::channel(16);
            let (_to_client, from_server) = soulshale_net::body_channel(16, 65_536);
            soulshale_net::VirtualConnection {
                to_server,
                from_server,
            }
        });
        let config = crate::BedrockConfig {
            bind: std::net::SocketAddr::from(([127, 0, 0, 1], 0)),
            online_mode: false,
            resource_packs: Arc::new(vec![pack]),
            resource_packs_required: true,
            ..crate::BedrockConfig::default()
        };
        let status = Arc::new(crate::Status::new("Pack Test", 10));
        let frontend =
            crate::Frontend::start(config, connector, status, 1).unwrap_or_else(|e| panic!("{e}"));
        let addr = frontend.local_addr();

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_io()
            .enable_time()
            .build()
            .unwrap_or_else(|e| panic!("{e}"));
        let downloaded = rt
            .block_on(crate::client::Client::connect_and_download_packs(
                addr,
                "2535400000000099",
                "PeTester",
                crate::Version::latest(),
            ))
            .unwrap_or_else(|e| panic!("PE download failed: {e}"))
            .1;
        assert_eq!(downloaded.len(), 1);
        let got = downloaded.first().unwrap_or_else(|| panic!("missing pack"));
        assert_eq!(got.key, expected_key);
        assert_eq!(got.sha256, expected_sha);
        assert_eq!(got.data, mcpack);

        // Give the server task a moment to process `Completed (3)` and invoke `connector`.
        rt.block_on(async {
            for _ in 0..50 {
                if joined.load(Ordering::SeqCst) {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        });
        assert!(
            joined.load(Ordering::SeqCst),
            "connector must run after RESOURCE_PACK_CLIENT_RESPONSE Completed(3)"
        );
        frontend.shutdown();
    }

    #[test]
    fn raknet_pe_client_downloads_real_lab_nieko_mcpack_if_present() {
        use std::sync::Arc;

        let path = Path::new(
            r"D:\MC\MC_Soulshale_Test\run\plugins\Nieko\Geyser-RSP\packs\nieko_bedrock_pack.mcpack",
        );
        if !path.is_file() {
            return;
        }
        let pack = ResourcePack::from_file(path).unwrap_or_else(|e| panic!("{e}"));
        let expected_key = pack.key().to_owned();
        let expected_sha = pack.sha256;
        let expected_len = pack.data.len();
        let expected_chunks = pack.chunk_count();
        let expected_hex = pack.sha256_hex();

        let connector: crate::Connector = Arc::new(|_profile, _addr| {
            let (to_server, _from_client) = tokio::sync::mpsc::channel(16);
            let (_to_client, from_server) = soulshale_net::body_channel(16, 65_536);
            soulshale_net::VirtualConnection {
                to_server,
                from_server,
            }
        });
        let config = crate::BedrockConfig {
            bind: std::net::SocketAddr::from(([127, 0, 0, 1], 0)),
            online_mode: false,
            resource_packs: Arc::new(vec![pack]),
            resource_packs_required: false,
            ..crate::BedrockConfig::default()
        };
        let status = Arc::new(crate::Status::new("Real Lab Pack Test", 10));
        let frontend =
            crate::Frontend::start(config, connector, status, 1).unwrap_or_else(|e| panic!("{e}"));
        let addr = frontend.local_addr();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_io()
            .enable_time()
            .build()
            .unwrap_or_else(|e| panic!("{e}"));
        let downloaded = rt
            .block_on(crate::client::Client::connect_and_download_packs(
                addr,
                "2535400000000100",
                "RealPeTester",
                crate::Version::latest(),
            ))
            .unwrap_or_else(|e| panic!("Real lab PE download failed: {e}"))
            .1;
        let got = downloaded.first().unwrap_or_else(|| panic!("missing pack"));
        assert_eq!(downloaded.len(), 1);
        assert_eq!(got.key, expected_key);
        assert_eq!(got.data.len(), expected_len);
        assert_eq!(got.sha256, expected_sha);
        println!(
            "REAL_LAB_PE_DOWNLOAD_OK: key={expected_key} bytes={expected_len} chunks={expected_chunks} sha256={expected_hex}"
        );
        frontend.shutdown();
    }
}
