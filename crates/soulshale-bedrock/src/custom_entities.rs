//! Custom Bedrock `ModelEngine` entity definitions loaded from `modelengine_models.json`.
//!
//! When `modelengine` exports a Bedrock entity pack (`modelengine_bedrock_pack.mcpack`) and
//! companion index (`custom_mappings/modelengine_models.json`), Soulshale appends every
//! `meg:<key>` identifier to `AVAILABLE_ACTOR_IDENTIFIERS` and maps Java `ModelEngine` bone
//! `minecraft:item_display` hosts (identified by their `modelengine:<raw_id>/<bone>`
//! `minecraft:item_model` component) to a single native animated Bedrock actor.

use std::path::{Path, PathBuf};

use rustc_hash::{FxBuildHasher, FxHashMap};
use serde_json::Value;

use crate::io::{self, Reader};
use crate::nbt::Compound;

/// First runtime entity numeric ID (`rid`) allocated for custom `ModelEngine` actors.
/// Vanilla IDs fit below `1000`.
const FIRST_MEG_RID: i32 = 10_000;
/// Maximum custom entity models registered per frontend.
const MAX_MEG_MODELS: usize = 2048;
/// Maximum `modelengine_models.json` file size (8 MiB).
const MAX_INDEX_BYTES: u64 = 8 * 1024 * 1024;

/// Metadata for one registered Bedrock `ModelEngine` entity.
#[derive(Debug, Clone, PartialEq)]
pub struct CustomEntityDef {
    /// Numeric runtime ID inside `AVAILABLE_ACTOR_IDENTIFIERS`.
    pub rid: i32,
    /// Lowercase `ModelEngine` blueprint ID (`"lr_owlbear"`).
    pub raw_id: Box<str>,
    /// Lowercase Bedrock entity identifier (`"meg:lr_owlbear"`).
    pub identifier: Box<str>,
    /// Hitbox width in blocks.
    pub width: f32,
    /// Hitbox height in blocks.
    pub height: f32,
}

/// Collection of `ModelEngine` custom Bedrock entity definitions.
#[derive(Debug, Default, Clone)]
pub struct CustomEntities {
    entries: Vec<CustomEntityDef>,
    by_raw_id: FxHashMap<Box<str>, usize>,
}

impl CustomEntities {
    /// Locates `<mappings_dir>/modelengine_models.json` if present.
    pub fn discover_in_mappings_dir(mappings_dir: &Path) -> Option<PathBuf> {
        let path = mappings_dir.join("modelengine_models.json");
        path.is_file().then_some(path)
    }

    /// Loads `modelengine_models.json` emitted by `modelengine`'s Bedrock exporter.
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let meta = std::fs::metadata(path)
            .map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
        if meta.len() > MAX_INDEX_BYTES {
            return Err(format!(
                "{} is {} bytes, above limit {MAX_INDEX_BYTES}",
                path.display(),
                meta.len()
            ));
        }
        let raw = std::fs::read(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let val: Value = serde_json::from_slice(&raw)
            .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
        Self::from_index_json(&val)
    }

    /// Parses a `modelengine_models.json` document.
    pub(crate) fn from_index_json(val: &Value) -> Result<Self, String> {
        let Some(models) = val.get("models").and_then(Value::as_array) else {
            return Err("missing 'models' array in modelengine_models.json".to_owned());
        };
        let mut entries = Vec::with_capacity(models.len().min(MAX_MEG_MODELS));
        let mut by_raw_id =
            FxHashMap::with_capacity_and_hasher(models.len().min(MAX_MEG_MODELS), FxBuildHasher);
        for item in models.iter().take(MAX_MEG_MODELS) {
            let Some(raw_id) = item
                .get("raw_id")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let Some(identifier) = item
                .get("identifier")
                .and_then(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| s.contains(':') && s.len() <= 128)
            else {
                continue;
            };
            if by_raw_id.contains_key(raw_id.as_str()) {
                continue;
            }
            let width = item
                .get("width")
                .and_then(Value::as_f64)
                .map_or(1.0, crate::num::f32_of)
                .clamp(0.2, 8.0);
            let height = item
                .get("height")
                .and_then(Value::as_f64)
                .map_or(1.0, crate::num::f32_of)
                .clamp(0.2, 8.0);
            let rid = FIRST_MEG_RID.saturating_add(i32::try_from(entries.len()).unwrap_or(0));
            let idx = entries.len();
            let raw_box: Box<str> = Box::from(raw_id);
            by_raw_id.insert(raw_box.clone(), idx);
            entries.push(CustomEntityDef {
                rid,
                raw_id: raw_box,
                identifier: Box::from(identifier),
                width,
                height,
            });
        }
        Ok(Self { entries, by_raw_id })
    }

    /// Whether no custom entities are loaded.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of custom `ModelEngine` entities.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Resolves a Java `minecraft:item_model` string (e.g. `"modelengine:lr_owlbear/body"`) to its
    /// registered Bedrock `ModelEngine` entity definition.
    pub fn resolve_item_model(&self, item_model: &str) -> Option<&CustomEntityDef> {
        let lower = item_model.trim().to_ascii_lowercase();
        let (_, path) = lower.split_once(':')?;
        let raw_id = path.split('/').next()?;
        let &idx = self.by_raw_id.get(raw_id)?;
        self.entries.get(idx)
    }

    /// Appends every custom `meg:*` entry into Bedrock's `AVAILABLE_ACTOR_IDENTIFIERS` NBT list.
    pub fn append_to_identifiers(&self, base: &[u8]) -> Result<Vec<u8>, String> {
        if self.entries.is_empty() {
            return Ok(base.to_vec());
        }
        // `entity_identifiers.bin` is a root Compound `{ idlist: [Compound, ...] }` terminated
        // by a single `0x00` end-tag byte.
        let mut r = Reader::new(base);
        let root_tag = r.u8().map_err(|e| format!("bad identifiers root: {e}"))?;
        if root_tag != 10 {
            return Err(format!("expected compound root (10), got {root_tag}"));
        }
        let _root_name = r
            .bytes("root name", 128)
            .map_err(|e| format!("bad root name: {e}"))?;
        let list_tag = r.u8().map_err(|e| format!("bad list tag: {e}"))?;
        if list_tag != 9 {
            return Err(format!("expected list tag (9), got {list_tag}"));
        }
        let _list_name = r
            .bytes("list name", 128)
            .map_err(|e| format!("bad list name: {e}"))?;
        let elem_tag = r.u8().map_err(|e| format!("bad elem tag: {e}"))?;
        if elem_tag != 10 {
            return Err(format!("expected compound elements (10), got {elem_tag}"));
        }
        let count_pos = base.len().saturating_sub(r.remaining());
        let old_count = r
            .vari32()
            .map_err(|e| format!("bad idlist count: {e}"))?;
        let body_start = base.len().saturating_sub(r.remaining());
        if base.last() != Some(&0) || body_start >= base.len() {
            return Err("unexpected entity_identifiers.bin terminator".to_owned());
        }
        let body = base
            .get(body_start..base.len().saturating_sub(1))
            .ok_or_else(|| "entity_identifiers.bin slice error".to_owned())?;
        let add_count = i32::try_from(self.entries.len())
            .map_err(|_| "custom entity count overflow".to_owned())?;
        let new_count = old_count
            .checked_add(add_count)
            .ok_or_else(|| "entity identifier count overflow".to_owned())?;

        let mut out = Vec::with_capacity(
            base.len()
                .saturating_add(self.entries.len().saturating_mul(64)),
        );
        out.extend_from_slice(base.get(..count_pos).unwrap_or_default());
        io::write_vari32(&mut out, new_count);
        out.extend_from_slice(body);
        for def in &self.entries {
            let mut c = Compound::default();
            c.string("bid", "")
                .byte("hasspawnegg", 0)
                .string("id", &def.identifier)
                .int("rid", def.rid)
                .byte("summonable", 0);
            let encoded = c.root();
            // Strip leading `[10, 0]` nameless root header to embed as list element.
            if let Some(elem) = encoded.get(2..) {
                out.extend_from_slice(elem);
            }
        }
        out.push(0); // end of root compound
        Ok(out)
    }

    /// Iterator over registered custom entity identifiers.
    pub fn identifiers(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|e| e.identifier.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn loads_index_resolves_bone_and_appends_actor_identifiers() {
        let idx = json!({
            "format_version": 1,
            "models": [{
                "raw_id": "lr_owlbear",
                "identifier": "meg:lr_owlbear",
                "width": 1.6,
                "height": 2.1,
                "animations": ["idle", "walk"]
            }]
        });
        let ce = CustomEntities::from_index_json(&idx).expect("parse");
        assert_eq!(ce.len(), 1);
        let found = ce
            .resolve_item_model("modelengine:lr_owlbear/body")
            .expect("resolve");
        assert_eq!(found.identifier.as_ref(), "meg:lr_owlbear");
        assert!(ce.resolve_item_model("nieko:apple").is_none());

        let base = crate::data::ENTITY_IDENTIFIERS;
        let merged = ce.append_to_identifiers(base).expect("append");
        assert!(merged.len() > base.len());
        let mut r = Reader::new(&merged);
        crate::nbt::skip_root(&mut r).expect("merged NBT must stay strictly valid");
        assert_eq!(r.remaining(), 0);
        assert!(
            merged
                .windows(b"meg:lr_owlbear".len())
                .any(|w| w == b"meg:lr_owlbear")
        );
    }
}
