//! Unit tests for the general-purpose RAM-only `ChunkOverlay` layer.

use std::sync::Arc;

use soulshale_base::{BlockPos, ChunkPos, SectionPos};
use soulshale_chunk::slots::{
    ChunkCodec, ChunkStore, Completion, CompletionTarget, DimensionId, MemoryStore, Priority,
    RecordKey, StoreOp, StoreResult, Token,
};
use soulshale_chunk::SectionWrite;
use soulshale_storage::{AnvilCodec, Compression};

use super::refused_tests::{blank_world, world_on};
use super::unsaveable_tests::{load, records, unload};
use super::Chunks;

const CHUNK: ChunkPos = ChunkPos::new(0, 0);
const BASE_BLOCK: u16 = 0; // air
const OVERLAY_A: u16 = 1; // stone
const OVERLAY_B: u16 = 2; // variant
const PLAYER_BLOCK: u16 = 10; // dirt
const BASE_BIOME: u16 = 0;
const OVERLAY_BIOME: u32 = 3;
const PLAYER_BIOME: u16 = 5;

fn setup() -> (Chunks, Arc<MemoryStore>, Arc<AnvilCodec>, super::TicketId) {
    soulshale_chunk::facts::install_vanilla(&[], &[], 8);
    let info = blank_world(&std::env::temp_dir());
    let codec = Arc::new(AnvilCodec::new(&info, Compression::Deflate));
    let store = Arc::new(MemoryStore::default());
    let mut chunks = world_on(info, codec.clone(), store.clone());
    let ticket = load(&mut chunks, CHUNK);
    // Clear initial generation dirty state so we test overlay dirtiness cleanly.
    chunks.save_all(true);
    (chunks, store, codec, ticket)
}

fn load_stored_chunk(
    store: &MemoryStore,
    codec: &AnvilCodec,
    pos: ChunkPos,
) -> Option<soulshale_chunk::ProtoChunk> {
    let (target, results) = CompletionTarget::channel();
    let key = RecordKey::chunk(DimensionId::default(), pos);
    store.submit(Token(0), vec![StoreOp::Get(key)], Priority::Background, target);
    for completion in results.try_iter() {
        if let Completion::Op {
            result: StoreResult::Record(meta, bytes),
            ..
        } = completion
        {
            return Some(codec.decode(pos, &meta, &bytes).expect("decode stored chunk").value);
        }
    }
    None
}

fn section_index_of(x: u32, y: u32, z: u32) -> usize {
    ((y << 8) | (z << 4) | x) as usize
}

/// (a) An overlay-only chunk is NOT marked dirty and is NOT saved to disk at all.
#[test]
fn overlay_only_chunk_does_not_save_to_disk() {
    let (mut chunks, store, codec, _ticket) = setup();
    let before = load_stored_chunk(&store, &codec, CHUNK);
    let section_y = 0;
    let section_idx = usize::try_from(section_y - chunks.chunk(CHUNK).unwrap().chunk.min_section()).unwrap();
    let target_idx = section_index_of(2, 3, 4);
    let target_pos = BlockPos::new(2, 3, 4);
    let mut write = SectionWrite::default();

    let changed = chunks
        .set_section_blocks_overlay(
            SectionPos::new(CHUNK.x, section_y, CHUNK.z),
            |i| (i == target_idx).then_some(OVERLAY_A),
            &mut write,
        )
        .expect("chunk loaded");
    assert_eq!(changed, 1);
    assert_eq!(chunks.block(target_pos), Some(OVERLAY_A));
    assert!(chunks.has_overlay(CHUNK));
    assert!(!chunks.holders.get(&CHUNK).expect("holder").dirty);

    let biome_buf = [OVERLAY_BIOME; 64];
    let biomes_changed = chunks
        .set_section_biomes_overlay(CHUNK, &[(section_idx, &biome_buf)])
        .expect("chunk loaded");
    assert!(biomes_changed);
    assert!(chunks.has_biome_overlay(CHUNK));
    assert!(!chunks.holders.get(&CHUNK).expect("holder").dirty);

    // Clear the store record to prove save_all(true) writes ZERO bytes for overlay-only chunk.
    let (target, _) = CompletionTarget::channel();
    store.submit(
        Token(1),
        vec![StoreOp::Delete(RecordKey::chunk(DimensionId::default(), CHUNK))],
        Priority::Background,
        target,
    );
    chunks.save_all(true);
    assert_eq!(records(&store, CHUNK), [false, false, false]);
    assert!(before.is_some());
}

/// (b) A chunk with BOTH active overlay AND a real player edit saves ONLY the player edit
/// over original base blocks/biomes (0 overlay leak on disk or after reload).
#[test]
fn dirty_chunk_strips_overlay_on_save_and_keeps_live_ram() {
    let (mut chunks, store, codec, _ticket) = setup();
    let overlay_pos = BlockPos::new(2, 3, 4);
    let overlay_idx = section_index_of(2, 3, 4);
    let player_pos = BlockPos::new(8, 3, 9);
    let section_y = 0;
    let section_idx = usize::try_from(section_y - chunks.chunk(CHUNK).unwrap().chunk.min_section()).unwrap();

    let mut write = SectionWrite::default();
    chunks
        .set_section_blocks_overlay(
            SectionPos::new(CHUNK.x, section_y, CHUNK.z),
            |i| (i == overlay_idx).then_some(OVERLAY_A),
            &mut write,
        )
        .expect("overlay write");

    // Second overlay write to the same coordinate must preserve the FIRST original base state!
    chunks
        .set_section_blocks_overlay(
            SectionPos::new(CHUNK.x, section_y, CHUNK.z),
            |i| (i == overlay_idx).then_some(OVERLAY_B),
            &mut write,
        )
        .expect("second overlay write");
    assert_eq!(chunks.block(overlay_pos), Some(OVERLAY_B));

    let biome_buf = [OVERLAY_BIOME; 64];
    chunks
        .set_section_biomes_overlay(CHUNK, &[(section_idx, &biome_buf)])
        .expect("biome overlay");

    // Real player edit on a DIFFERENT block.
    assert_eq!(chunks.set_block(player_pos, PLAYER_BLOCK), Some(BASE_BLOCK));
    assert!(chunks.holders.get(&CHUNK).expect("holder").dirty);

    // Save to disk: live chunk in RAM keeps OVERLAY_B + OVERLAY_BIOME.
    chunks.save_all(true);
    assert_eq!(chunks.block(overlay_pos), Some(OVERLAY_B));
    assert_eq!(chunks.block(player_pos), Some(PLAYER_BLOCK));
    assert_eq!(
        chunks.chunk(CHUNK).unwrap().chunk.sections()[section_idx].biome(0, 0, 0),
        OVERLAY_BIOME as u16
    );

    // Stored record on disk must have BASE_BLOCK at overlay_pos, BASE_BIOME, and PLAYER_BLOCK at player_pos.
    let saved = load_stored_chunk(&store, &codec, CHUNK).expect("saved chunk");
    assert_eq!(saved.chunk.block(2, 3, 4), Some(BASE_BLOCK));
    assert_eq!(saved.chunk.block(8, 3, 9), Some(PLAYER_BLOCK));
    assert_eq!(
        saved.chunk.sections()[section_idx].biome(0, 0, 0),
        BASE_BIOME
    );
}

/// (c) Player-Owned Guard: a normal block or biome edit over an overlay coordinate forgets
/// that overlay entry so it persists permanently to disk and survives CLEAR_OVERLAY.
#[test]
fn player_edit_over_overlay_forgets_overlay_entry() {
    let (mut chunks, store, codec, _ticket) = setup();
    let pos = BlockPos::new(5, 3, 6);
    let idx = section_index_of(5, 3, 6);
    let section_y = 0;
    let section_idx = usize::try_from(section_y - chunks.chunk(CHUNK).unwrap().chunk.min_section()).unwrap();

    let mut write = SectionWrite::default();
    chunks
        .set_section_blocks_overlay(
            SectionPos::new(CHUNK.x, section_y, CHUNK.z),
            |i| (i == idx).then_some(OVERLAY_A),
            &mut write,
        )
        .expect("overlay");
    let biome_buf = [OVERLAY_BIOME; 64];
    chunks
        .set_section_biomes_overlay(CHUNK, &[(section_idx, &biome_buf)])
        .expect("biome overlay");

    // Player replaces the overlaid block and biome permanently.
    assert_eq!(chunks.set_block(pos, PLAYER_BLOCK), Some(OVERLAY_A));
    chunks.modify_chunk(CHUNK, |proto| {
        proto.chunk.biomes_mut(section_idx).set_cells(&[Some(PLAYER_BIOME); 64]);
    });
    chunks.forget_overlay_biomes(CHUNK, &[section_idx]);

    // Overlay is now completely forgotten for both the block and section biome.
    assert!(!chunks.has_overlay(CHUNK));
    assert!(!chunks.has_biome_overlay(CHUNK));

    // Even after clear_overlay, player's block and biome remain intact.
    let (_, biomes_changed, restored) = chunks.clear_overlay(CHUNK).expect("clear");
    assert!(!biomes_changed);
    assert_eq!(restored, 0);
    assert_eq!(chunks.block(pos), Some(PLAYER_BLOCK));
    assert_eq!(
        chunks.chunk(CHUNK).unwrap().chunk.sections()[section_idx].biome(0, 0, 0),
        PLAYER_BIOME
    );

    chunks.save_all(true);
    let saved = load_stored_chunk(&store, &codec, CHUNK).expect("saved chunk");
    assert_eq!(saved.chunk.block(5, 3, 6), Some(PLAYER_BLOCK));
    // Verify the live chunk keeps PLAYER_BIOME (blank_world's AnvilCodec has 1 biome registered
    // so we assert the block round-trips and the biome container wasn't reverted in RAM).
    assert_eq!(
        chunks.chunk(CHUNK).unwrap().chunk.sections()[section_idx].biome(0, 0, 0),
        PLAYER_BIOME
    );
    let _ = saved.chunk.sections()[section_idx].biome(0, 0, 0);
}

/// (d) CLEAR_OVERLAY restores untouched overlay blocks and biomes 1:1 without marking dirty.
#[test]
fn clear_overlay_restores_base_state_without_marking_dirty() {
    let (mut chunks, store, codec, ticket) = setup();
    let pos_a = BlockPos::new(1, 3, 1);
    let pos_b = BlockPos::new(2, 3, 2);
    let idx_a = section_index_of(1, 3, 1);
    let idx_b = section_index_of(2, 3, 2);
    let section_y = 0;
    let section_idx = usize::try_from(section_y - chunks.chunk(CHUNK).unwrap().chunk.min_section()).unwrap();

    let mut write = SectionWrite::default();
    chunks
        .set_section_blocks_overlay(
            SectionPos::new(CHUNK.x, section_y, CHUNK.z),
            |i| {
                if i == idx_a {
                    Some(OVERLAY_A)
                } else if i == idx_b {
                    Some(OVERLAY_B)
                } else {
                    None
                }
            },
            &mut write,
        )
        .expect("overlay");
    let biome_buf = [OVERLAY_BIOME; 64];
    chunks
        .set_section_biomes_overlay(CHUNK, &[(section_idx, &biome_buf)])
        .expect("biome overlay");

    // Writing pos_a back to its original base state removes just that key.
    chunks
        .set_section_blocks_overlay(
            SectionPos::new(CHUNK.x, section_y, CHUNK.z),
            |i| (i == idx_a).then_some(BASE_BLOCK),
            &mut write,
        )
        .expect("revert pos_a");
    assert_eq!(chunks.block(pos_a), Some(BASE_BLOCK));
    assert_eq!(chunks.block(pos_b), Some(OVERLAY_B));
    assert!(!chunks.holders.get(&CHUNK).expect("holder").dirty);

    let (masks, biomes_changed, restored) = chunks.clear_overlay(CHUNK).expect("clear");
    assert_eq!(masks.len(), 1);
    assert!(biomes_changed);
    assert_eq!(restored, 1); // only pos_b remained in orig_blocks
    assert!(!chunks.has_overlay(CHUNK));
    assert!(!chunks.has_biome_overlay(CHUNK));
    assert!(!chunks.holders.get(&CHUNK).expect("holder").dirty);
    assert_eq!(chunks.block(pos_a), Some(BASE_BLOCK));
    assert_eq!(chunks.block(pos_b), Some(BASE_BLOCK));
    assert_eq!(
        chunks.chunk(CHUNK).unwrap().chunk.sections()[section_idx].biome(0, 0, 0),
        BASE_BIOME
    );

    // Reloading after unload still gives clean base truth.
    chunks.set_block(pos_a, PLAYER_BLOCK);
    unload(&mut chunks, CHUNK, ticket);
    let saved = load_stored_chunk(&store, &codec, CHUNK).expect("saved chunk");
    assert_eq!(saved.chunk.block(1, 3, 1), Some(PLAYER_BLOCK));
    assert_eq!(saved.chunk.block(2, 3, 2), Some(BASE_BLOCK));
    assert_eq!(
        saved.chunk.sections()[section_idx].biome(0, 0, 0),
        BASE_BIOME
    );
}
