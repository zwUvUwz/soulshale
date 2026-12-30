//! General-purpose RAM-only world/temporal overlay layer for full chunks.
//!
//! Tracks first-write-wins original block states and section biome containers before
//! overlay mutations so that:
//! - Live chunks in RAM present the overlay to players, physics, and lighting.
//! - Overlay-only chunks are never marked dirty for disk persistence.
//! - When a chunk with real edits is saved or unloaded, a stripped snapshot reverts
//!   all remaining overlay entries so `<world>/` stays clean base truth.
//! - Normal (non-overlay) edits forget their coordinate so player/plugin changes
//!   persist permanently.

use std::sync::Arc;

use soulshale_base::{BlockMask, BlockPos, ChunkPos, SectionPos, hash::FxHashMap, jcast};
use soulshale_chunk::container::{BlockBiomes, PalettedContainer};
use soulshale_chunk::{BlockStateId, ProtoChunk, SectionWrite};

use super::Chunks;

/// Per-chunk record of original base blocks and biomes displaced by overlay writes.
#[derive(Debug, Clone, Default)]
pub(super) struct ChunkOverlay {
    /// Original base block state keyed by `(section_index, block_index_0..4096)`.
    /// First-write-wins: never overwritten while an overlay owns the coordinate.
    pub(super) orig_blocks: FxHashMap<(usize, u16), BlockStateId>,
    /// Original base biome container keyed by `section_index`.
    /// First-write-wins: cloned once before the first overlay biome write to that section.
    pub(super) orig_biomes: FxHashMap<usize, PalettedContainer<BlockBiomes>>,
}

impl ChunkOverlay {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.orig_blocks.is_empty() && self.orig_biomes.is_empty()
    }

    #[inline]
    pub(super) fn has_biomes(&self) -> bool {
        !self.orig_biomes.is_empty()
    }

    /// Records an overlay block change (first-write-wins).
    /// If `new` equals the originally recorded base state, removes the entry.
    #[inline]
    pub(super) fn record_block(
        &mut self,
        section_idx: usize,
        block_idx: u16,
        old: BlockStateId,
        new: BlockStateId,
    ) {
        if old == new {
            return;
        }
        let key = (section_idx, block_idx);
        if let Some(&orig) = self.orig_blocks.get(&key) {
            if new == orig {
                self.orig_blocks.remove(&key);
            }
        } else {
            self.orig_blocks.insert(key, old);
        }
    }

    /// Forgets an overlay entry because a normal (non-overlay) edit now owns the coordinate.
    #[inline]
    pub(super) fn forget_block(&mut self, section_idx: usize, block_idx: u16) {
        self.orig_blocks.remove(&(section_idx, block_idx));
    }

    /// Records the original biome container of `section_idx` (first-write-wins).
    #[inline]
    pub(super) fn record_biome(
        &mut self,
        section_idx: usize,
        original: &PalettedContainer<BlockBiomes>,
    ) {
        self.orig_biomes
            .entry(section_idx)
            .or_insert_with(|| original.clone());
    }

    /// Forgets the original biome container of `section_idx` after a normal biome write.
    #[inline]
    pub(super) fn forget_biome(&mut self, section_idx: usize) {
        self.orig_biomes.remove(&section_idx);
    }

    /// Produces a copy of `proto` with all remaining overlay blocks and biomes reverted
    /// to their original base values. Modified sections have their summaries recalculated
    /// and live heightmaps are re-primed when any block is reverted.
    pub(super) fn strip_chunk(&self, proto: &ProtoChunk) -> Arc<ProtoChunk> {
        let mut stripped = ProtoChunk::clone(proto);
        let chunk = &mut stripped.chunk;
        let mut touched_blocks = false;
        let mut modified_sections: FxHashMap<usize, Vec<(u16, BlockStateId)>> =
            FxHashMap::default();

        for (&(section_idx, block_idx), &orig_state) in &self.orig_blocks {
            if section_idx < chunk.section_count() {
                modified_sections
                    .entry(section_idx)
                    .or_default()
                    .push((block_idx, orig_state));
            }
        }

        if chunk.is_dense() {
            // Unlikely on a full chunk, but keep safe by packing first.
            chunk.pack_blocks();
        }

        for (section_idx, entries) in modified_sections {
            let section = chunk.section_mut(section_idx);
            for (block_idx, orig_state) in entries {
                let (x, y, z) = local_coords(block_idx);
                section.set_block(x, y, z, orig_state);
                touched_blocks = true;
            }
            section.recalculate_summary();
        }

        for (&section_idx, orig_biomes) in &self.orig_biomes {
            if section_idx < chunk.section_count() {
                *chunk.biomes_mut(section_idx) = orig_biomes.clone();
            }
        }

        if touched_blocks {
            chunk.prime_live_heightmaps();
        }

        Arc::new(stripped)
    }
}

/// Returns a clean `Arc<ProtoChunk>` snapshot with any remaining overlay entries reverted.
/// If the chunk has no active overlay, simply clones the `Arc` with zero data copying.
#[inline]
pub(super) fn strip_overlay_if_present(
    chunk: &Arc<ProtoChunk>,
    overlay: Option<&ChunkOverlay>,
) -> Arc<ProtoChunk> {
    match overlay {
        Some(ov) if !ov.is_empty() => ov.strip_chunk(chunk),
        _ => Arc::clone(chunk),
    }
}

#[inline]
fn local_coords(block_idx: u16) -> (u32, u32, u32) {
    let idx = u32::from(block_idx);
    (idx & 15, (idx >> 8) & 15, (idx >> 4) & 15)
}

#[inline]
#[allow(
    clippy::cast_possible_truncation,
    reason = "section-relative block index is always in 0..4096"
)]
pub(super) fn block_index(x: u32, y: i32, z: u32) -> u16 {
    ((((y & 15).cast_unsigned()) << 8) | ((z & 15) << 4) | (x & 15)) as u16
}

impl Chunks {
    /// Whether the full chunk at `pos` currently has any active overlay block or biome entry.
    pub fn has_overlay(&self, pos: ChunkPos) -> bool {
        self.holders
            .get(&pos)
            .and_then(|h| h.overlay.as_deref())
            .is_some_and(|ov| !ov.is_empty())
    }

    /// Whether the full chunk at `pos` currently has any active biome overlay.
    /// Used by precipitation ticks to avoid random snow/ice blotches over overlaid biomes.
    pub fn has_biome_overlay(&self, pos: ChunkPos) -> bool {
        self.holders
            .get(&pos)
            .and_then(|h| h.overlay.as_deref())
            .is_some_and(ChunkOverlay::has_biomes)
    }

    /// Forgets overlay biome backups for the given section indices because a normal
    /// (non-overlay) biome write now owns them.
    pub fn forget_overlay_biomes(&mut self, pos: ChunkPos, section_indices: &[usize]) {
        if let Some(holder) = self.holders.map_mut().get_mut(&pos)
            && let Some(ov) = holder.overlay.as_deref_mut()
        {
            for &idx in section_indices {
                ov.forget_biome(idx);
            }
            if ov.is_empty() {
                holder.overlay = None;
            }
        }
    }

    /// Applies a batch of overlay block mutations to one section of a full chunk in RAM
    /// without marking `holder.dirty = true` or `holder.as_generated = false`.
    /// Records original base states (first-write-wins) in `ChunkOverlay`.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "section-relative block index is always in 0..4096"
    )]
    pub fn set_section_blocks_overlay(
        &mut self,
        section: SectionPos,
        new: impl FnMut(usize) -> Option<BlockStateId>,
        write: &mut SectionWrite,
    ) -> Option<usize> {
        let pos = section.chunk();
        let chunk = &self.holders.get(&pos)?.chunk.as_ref()?.chunk;
        let index = usize::try_from(section.y - chunk.min_section())
            .ok()
            .filter(|&index| index < chunk.section_count());
        let count = index.map_or(0, |index| chunk.compare_section(index, new, write));
        if count == 0 {
            return Some(0);
        }
        let section_idx = index?;
        let holder = self.holders.map_mut().get_mut(&pos)?;
        let overlay = holder.overlay.get_or_insert_with(Box::default);
        for (entry, old, new_state) in write.changes() {
            overlay.record_block(section_idx, entry as u16, old, new_state);
        }
        if overlay.is_empty() {
            holder.overlay = None;
        }
        Arc::make_mut(holder.chunk.as_mut()?)
            .chunk
            .apply_section(write);
        if write.is_bulk() {
            self.block_changes
                .push_section(section, write.changed().clone());
        } else {
            for block in write.changed().positions(section) {
                self.block_changes.push(block);
            }
        }
        let mut last = None;
        let mut relight = write.changed().clone();
        let mut left = count;
        for (entry, old, new_state) in write.changes() {
            let changes_light = match last {
                Some((states, known)) if states == (old, new_state) => known,
                _ => self.slots.light.changes_light(old, new_state),
            };
            last = Some(((old, new_state), changes_light));
            if !changes_light {
                relight.remove(entry);
                left -= 1;
            }
        }
        self.relight.add_section(section, &relight, left);
        Some(count)
    }

    /// Applies overlay biome mutations to sections of a full chunk in RAM without marking
    /// `holder.dirty = true` or `holder.as_generated = false`.
    /// Records original biome containers (first-write-wins) in `ChunkOverlay`.
    /// Returns `Some(true)` if any biome changed, `Some(false)` if unchanged, `None` if not loaded.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "biome ids and local coordinates are bounded by section/registry size"
    )]
    pub fn set_section_biomes_overlay(
        &mut self,
        pos: ChunkPos,
        updates: &[(usize, &[u32])],
    ) -> Option<bool> {
        let holder = self.holders.map_mut().get_mut(&pos)?;
        let proto = holder.chunk.as_mut()?;
        let proto_mut = Arc::make_mut(proto);
        let mut any = false;
        let mut saved_originals: Vec<(usize, PalettedContainer<BlockBiomes>)> = Vec::new();
        for &(section_idx, biomes) in updates {
            if section_idx >= proto_mut.chunk.section_count() {
                continue;
            }
            let already_saved = holder
                .overlay
                .as_deref()
                .is_some_and(|ov| ov.orig_biomes.contains_key(&section_idx));
            let snapshot = (!already_saved)
                .then(|| proto_mut.chunk.biome_sections()[section_idx].biomes().clone());
            let container = proto_mut.chunk.biomes_mut(section_idx);
            let mut section_changed = false;
            if biomes.len() == 4096 {
                for (i, &b) in biomes.iter().enumerate() {
                    if b != u32::MAX {
                        let (x, y, z) = ((i & 15) as u32, (i >> 8) as u32, ((i >> 4) & 15) as u32);
                        let target = b as u16;
                        if container.set_at(x, y, z, target) != target {
                            section_changed = true;
                        }
                    }
                }
            } else if biomes.len() == 64 {
                let mut cells = [None; 64];
                for (cell, &b) in cells.iter_mut().zip(biomes) {
                    *cell = (b != u32::MAX).then_some(b as u16);
                }
                section_changed = container.set_cells(&cells);
            }
            if section_changed {
                any = true;
                if let Some(orig) = snapshot {
                    saved_originals.push((section_idx, orig));
                }
            }
        }
        if !saved_originals.is_empty() {
            let overlay = holder.overlay.get_or_insert_with(Box::default);
            for (section_idx, orig) in saved_originals {
                overlay.record_biome(section_idx, &orig);
            }
        }
        if any {
            // Drop cached chunk packets without marking the chunk dirty on disk.
            self.block_changes
                .push(BlockPos::new(pos.x << 4, self.info.min_y, pos.z << 4));
        }
        Some(any)
    }

    /// Restores every remaining entry in `ChunkOverlay` (`orig_blocks` + `orig_biomes`) back
    /// onto the live `Holder.chunk` in RAM and clears `ChunkOverlay`, without marking
    /// `holder.dirty = true` or `holder.as_generated = false`.
    /// Returns `(restored_section_masks, biomes_changed, blocks_restored)` or `None` if not loaded.
    pub fn clear_overlay(
        &mut self,
        pos: ChunkPos,
    ) -> Option<(Vec<(SectionPos, BlockMask)>, bool, usize)> {
        let holder = self.holders.map_mut().get_mut(&pos)?;
        let Some(overlay) = holder.overlay.take() else {
            return Some((Vec::new(), false, 0));
        };
        if overlay.is_empty() {
            return Some((Vec::new(), false, 0));
        }
        let chunk = &mut Arc::make_mut(holder.chunk.as_mut()?).chunk;
        let min_section = chunk.min_section();
        let section_count = chunk.section_count();

        let mut by_section: FxHashMap<usize, Vec<(u16, BlockStateId)>> = FxHashMap::default();
        for (k, v) in overlay.orig_blocks {
            if k.0 < section_count {
                by_section.entry(k.0).or_default().push((k.1, v));
            }
        }

        let mut restored_blocks = 0usize;
        let mut masks: Vec<(SectionPos, BlockMask)> = Vec::new();
        let mut relight_items: Vec<(SectionPos, BlockMask, usize)> = Vec::new();

        for (section_idx, entries) in by_section {
            let section_y = min_section + jcast::len(section_idx);
            let section_pos = SectionPos::new(pos.x, section_y, pos.z);
            let section = chunk.section_mut(section_idx);
            let mut changed_mask = BlockMask::EMPTY;
            let mut relight_mask = BlockMask::EMPTY;
            let mut relight_count = 0usize;
            for (block_idx, orig_state) in entries {
                let (x, y, z) = local_coords(block_idx);
                let current = section.set_block(x, y, z, orig_state);
                if current != orig_state {
                    let entry = usize::from(block_idx);
                    changed_mask.insert(entry);
                    restored_blocks += 1;
                    if self.slots.light.changes_light(current, orig_state) {
                        relight_mask.insert(entry);
                        relight_count += 1;
                    }
                }
            }
            section.recalculate_summary();
            if changed_mask.count() > 0 {
                masks.push((section_pos, changed_mask));
            }
            if relight_count > 0 {
                relight_items.push((section_pos, relight_mask, relight_count));
            }
        }

        if restored_blocks > 0 {
            chunk.prime_live_heightmaps();
        }

        let mut biomes_changed = false;
        for (section_idx, orig_biomes) in overlay.orig_biomes {
            if section_idx < section_count {
                *chunk.biomes_mut(section_idx) = orig_biomes;
                biomes_changed = true;
            }
        }

        for (section_pos, mask) in &masks {
            self.block_changes.push_section(*section_pos, mask.clone());
        }
        for (section_pos, mask, count) in relight_items {
            self.relight.add_section(section_pos, &mask, count);
        }
        if biomes_changed && masks.is_empty() {
            // Drop cached chunk packets when only biomes were restored.
            self.block_changes
                .push(BlockPos::new(pos.x << 4, self.info.min_y, pos.z << 4));
        }

        Some((masks, biomes_changed, restored_blocks))
    }
}
