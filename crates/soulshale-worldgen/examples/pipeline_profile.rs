//! Deterministic pipeline profiler separating terrain, features/structures,
//! lighting, block packing, and own-format chunk encoding + zstd compression.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use serde_json::json;
use soulshale_base::ChunkPos;
use soulshale_chunk::facts;
use soulshale_chunk::slots::{ChunkStatus, LightEngine, Neighbours, ProtoChunk as SlotProtoChunk, WorldInfo};
use soulshale_chunk::{Chunk, Heightmap};
use soulshale_data::block::{BlockState, STATE_COUNT};
use soulshale_datapack::LoadedPacks;
use soulshale_light::BfsLightEngine;
use soulshale_storage::own_codec::{DEFAULT_LEVEL, OwnCodec};
use soulshale_storage::compression::zstd_compress;
use soulshale_worldgen::settings::NoiseGeneratorSettings;
use soulshale_worldgen::template::StructureTemplateManager;
use soulshale_worldgen::parts::SharedParts;
use soulshale_worldgen::{
    DimensionSpec, NeighbourBiomes, ProtoChunk, ReferencedStarts, TerrainGenerator, TerrainJob,
};

fn init_packs() -> Result<LoadedPacks, Box<dyn std::error::Error>> {
    let cache = std::env::var_os("SOULSHALE_CACHE").map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/vanilla-cache"),
        PathBuf::from,
    );
    let jar = std::env::var_os("SOULSHALE_SERVER_JAR").map(PathBuf::from);
    let pack = soulshale_datapack::vanilla::ensure_vanilla_pack(&cache, jar.as_deref())?;
    let packs = soulshale_datapack::load(&[pack.as_path()])?;
    let motion = soulshale_worldgen::blocks::BlockSet::from_tag(
        &packs,
        "minecraft:blocks_motion_in_heightmap",
    );
    let motion_no_leaves = soulshale_worldgen::blocks::BlockSet::from_tag(
        &packs,
        "minecraft:blocks_motion_in_heightmap_no_leaves",
    );
    let flags: Vec<u8> = (0..STATE_COUNT)
        .map(|id| {
            let state = BlockState(u16::try_from(id).unwrap_or(0));
            let mut f = 0;
            if state.is_air() {
                f |= facts::AIR;
            }
            if state.random_ticks() {
                f |= facts::RANDOM_TICKING;
            }
            if !state.fluid_state().is_empty() {
                f |= facts::FLUID;
            }
            if motion.contains(state) {
                f |= facts::BLOCKS_MOTION;
            }
            if motion_no_leaves.contains(state) {
                f |= facts::BLOCKS_MOTION_NO_LEAVES;
            }
            f
        })
        .collect();
    let biome_count = packs
        .registry("minecraft:worldgen/biome")
        .map_or(0, |r| u32::try_from(r.entries().len()).unwrap_or(0));
    facts::install(facts::Tables {
        block_flags: Box::leak(flags.into_boxed_slice()),
        biome_count,
    });
    Ok(packs)
}

fn make_overworld(packs: &LoadedPacks, seed: i64) -> Result<TerrainGenerator, Box<dyn std::error::Error>> {
    let source = json!({"type": "minecraft:multi_noise", "preset": "minecraft:overworld"});
    let settings = NoiseGeneratorSettings::load(packs, "minecraft:overworld")?;
    let parts = SharedParts::new(Arc::new(StructureTemplateManager::new(packs)));
    Ok(TerrainGenerator::with_settings(
        packs,
        DimensionSpec {
            noise_settings: "minecraft:overworld",
            biome_source: &source,
            min_y: -64,
            height: 384,
            has_sky_light: true,
        },
        settings,
        seed,
        &parts,
    )?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let packs = init_packs()?;
    let generator = make_overworld(&packs, 42)?;
    let side = 8_i32; // 8x8 = 64 core chunks, need padded grid for features (side+2) and biomes (side+4)
    let pad = side + 4;
    let total = (pad * pad) as usize;

    let mut biome_chunks: Vec<ProtoChunk> = Vec::with_capacity(total);
    for z in -2..=(side + 1) {
        for x in -2..=(side + 1) {
            biome_chunks.push(generator.new_chunk(ChunkPos::new(x, z)));
        }
    }
    let t_biomes = Instant::now();
    generator.generate_biomes(&mut biome_chunks);
    let biomes_ms = t_biomes.elapsed().as_secs_f64() * 1000.0;

    let idx = |x: i32, z: i32| -> usize { ((z + 2) * pad + (x + 2)) as usize };

    // Terrain on (side+2)x(side+2) grid (-1..=side)
    let tside = side + 2;
    let mut tjobs = Vec::with_capacity((tside * tside) as usize);
    for z in -1..=side {
        for x in -1..=side {
            let neighbours = NeighbourBiomes::collect(|dx, dz| &biome_chunks[idx(x + dx, z + dz)]);
            let chunk = biome_chunks[idx(x, z)].clone();
            tjobs.push(TerrainJob {
                chunk,
                neighbours,
                structures: ReferencedStarts::empty(),
                blender: None,
            });
        }
    }
    let t_terrain = Instant::now();
    generator.generate_terrain(&mut tjobs);
    let terrain_ms = t_terrain.elapsed().as_secs_f64() * 1000.0;

    let mut grid: Vec<ProtoChunk> = tjobs.into_iter().map(|j| j.chunk).collect();
    let gidx = |x: i32, z: i32| -> usize { ((z + 1) * tside + (x + 1)) as usize };

    // Features on core side x side grid (0..side)
    let t_feat = Instant::now();
    for z in 0..side {
        for x in 0..side {
            // Take 3x3 mutable refs via split_at_mut trick using Option vec
            let mut area_opts: Vec<Option<ProtoChunk>> = Vec::with_capacity(9);
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let gi = gidx(x + dx, z + dz);
                    area_opts.push(Some(std::mem::replace(
                        &mut grid[gi],
                        generator.new_chunk(ChunkPos::new(x + dx, z + dz)),
                    )));
                }
            }
            let [a0, a1, a2, a3, a4, a5, a6, a7, a8] = area_opts.as_mut_slice() else {
                unreachable!()
            };
            generator.generate_features(
                [
                    a0.as_mut().unwrap(),
                    a1.as_mut().unwrap(),
                    a2.as_mut().unwrap(),
                    a3.as_mut().unwrap(),
                    a4.as_mut().unwrap(),
                    a5.as_mut().unwrap(),
                    a6.as_mut().unwrap(),
                    a7.as_mut().unwrap(),
                    a8.as_mut().unwrap(),
                ],
                &ReferencedStarts::empty(),
            );
            let mut k = 0;
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let gi = gidx(x + dx, z + dz);
                    grid[gi] = area_opts[k].take().unwrap();
                    k += 1;
                }
            }
        }
    }
    let feat_ms = t_feat.elapsed().as_secs_f64() * 1000.0;

    // Build WorldInfo and convert grid to SlotProtoChunk for LightEngine & OwnCodec
    let biome_names: Arc<[String]> = packs
        .registry("minecraft:worldgen/biome")
        .map(|r| r.entries().iter().map(|e| e.id.clone()).collect())
        .unwrap_or_else(|| Arc::from(vec!["minecraft:plains".to_owned()]));
    let info = WorldInfo {
        dimension: "minecraft:overworld".to_owned(),
        dir: PathBuf::new(),
        min_y: -64,
        height: 384,
        seed: 42,
        has_sky_light: true,
        biomes: biome_names,
        default_biome: 0,
        air: BlockState::AIR.0,
    };

    let t_pack = Instant::now();
    let mut slot_chunks: Vec<Arc<SlotProtoChunk>> = Vec::with_capacity(grid.len());
    for mut proto in grid {
        let pos = proto.pos();
        let (sections, dense) = proto.take_parts();
        let stored: [Option<Heightmap>; 6] = [None, None, None, None, None, None];
        let mut chunk = match dense {
            Some(dense) => Chunk::from_dense(-4, sections, dense, soulshale_chunk::light::ChunkLight::new(24), stored),
            None => Chunk::from_stored(-4, sections, soulshale_chunk::light::ChunkLight::new(24), stored),
        };
        chunk.pack_blocks();
        let mut sc = SlotProtoChunk::empty(pos, &info);
        sc.chunk = chunk;
        sc.status = ChunkStatus::Features;
        sc.light_on = false;
        slot_chunks.push(Arc::new(sc));
    }
    let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;

    // Initialize light on all
    let light_engine = BfsLightEngine::new(&info);
    let t_init_light = Instant::now();
    for c in &mut slot_chunks {
        let mut one = vec![SlotProtoChunk::clone(c)];
        light_engine.initialize_light(&mut one);
        one[0].status = ChunkStatus::InitializeLight;
        *c = Arc::new(one.pop().unwrap());
    }
    let init_light_ms = t_init_light.elapsed().as_secs_f64() * 1000.0;

    // Light core side x side chunks (mirrors live ChunkSystem::light_chunks)
    let t_light = Instant::now();
    for z in 0..side {
        for x in 0..side {
            let _center = ChunkPos::new(x, z);
            let mut area_arcs: Vec<Arc<SlotProtoChunk>> = Vec::with_capacity(8);
            let mut target = None;
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let gi = gidx(x + dx, z + dz);
                    if dx == 0 && dz == 0 {
                        target = Some(SlotProtoChunk::clone(&slot_chunks[gi]));
                    } else {
                        area_arcs.push(Arc::clone(&slot_chunks[gi]));
                    }
                }
            }
            let mut targets = [target.unwrap()];
            let mut nb = Neighbours::new(&mut area_arcs);
            light_engine.light_chunks(&mut targets, &mut nb);
            targets[0].status = ChunkStatus::Light;
            slot_chunks[gidx(x, z)] = Arc::new(targets.into_iter().next().unwrap());
            let mut k = 0;
            for dz in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dz == 0 {
                        continue;
                    }
                    slot_chunks[gidx(x + dx, z + dz)] = Arc::clone(&area_arcs[k]);
                    k += 1;
                }
            }
        }
    }
    let light_ms = t_light.elapsed().as_secs_f64() * 1000.0;

    // Encode + zstd compress core side x side chunks
    let codec = OwnCodec::new(&info, DEFAULT_LEVEL);
    let mut raw_records = Vec::with_capacity((side * side) as usize);
    let t_enc = Instant::now();
    for z in 0..side {
        for x in 0..side {
            let (_, raw) = codec.encode_raw(&slot_chunks[gidx(x, z)]);
            raw_records.push(raw);
        }
    }
    let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

    let t_zstd = Instant::now();
    let mut total_raw = 0usize;
    let mut total_comp = 0usize;
    for raw in &raw_records {
        total_raw += raw.len();
        let comp = zstd_compress(raw, DEFAULT_LEVEL)?;
        total_comp += comp.len();
    }
    let zstd_ms = t_zstd.elapsed().as_secs_f64() * 1000.0;

    let n_core = (side * side) as f64;
    let n_terr = (tside * tside) as f64;
    let n_bio = total as f64;
    let sum_per_ch = biomes_ms / n_bio + terrain_ms / n_terr + feat_ms / n_core + pack_ms / n_terr + init_light_ms / n_terr + light_ms / n_core + enc_ms / n_core + zstd_ms / n_core;

    println!("=== ST PIPELINE BREAKDOWN (seed 42, core {}x{} = {} chunks) ===", side, side, n_core as usize);
    println!("biomes      : {:7.2} ms total ({:.3} ms/ch, {:5.1}%)", biomes_ms, biomes_ms / n_bio, (biomes_ms / n_bio) / sum_per_ch * 100.0);
    println!("terrain     : {:7.2} ms total ({:.3} ms/ch, {:5.1}%)", terrain_ms, terrain_ms / n_terr, (terrain_ms / n_terr) / sum_per_ch * 100.0);
    println!("features    : {:7.2} ms total ({:.3} ms/ch, {:5.1}%)", feat_ms, feat_ms / n_core, (feat_ms / n_core) / sum_per_ch * 100.0);
    println!("pack_blocks : {:7.2} ms total ({:.3} ms/ch, {:5.1}%)", pack_ms, pack_ms / n_terr, (pack_ms / n_terr) / sum_per_ch * 100.0);
    println!("init_light  : {:7.2} ms total ({:.3} ms/ch, {:5.1}%)", init_light_ms, init_light_ms / n_terr, (init_light_ms / n_terr) / sum_per_ch * 100.0);
    println!("light_chunks: {:7.2} ms total ({:.3} ms/ch, {:5.1}%)", light_ms, light_ms / n_core, (light_ms / n_core) / sum_per_ch * 100.0);
    println!("own_encode  : {:7.2} ms total ({:.3} ms/ch, {:5.1}%)", enc_ms, enc_ms / n_core, (enc_ms / n_core) / sum_per_ch * 100.0);
    println!("zstd_l3     : {:7.2} ms total ({:.3} ms/ch, {:5.1}%)", zstd_ms, zstd_ms / n_core, (zstd_ms / n_core) / sum_per_ch * 100.0);
    println!("TOTAL/ch    : {:.3} ms/ch ({:.1} ch/s ST) | raw={} B/ch, zstd={} B/ch", sum_per_ch, 1000.0 / sum_per_ch, total_raw / n_core as usize, total_comp / n_core as usize);

    Ok(())
}
