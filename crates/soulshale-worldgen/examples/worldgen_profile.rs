//! Deterministic single- and multi-threaded worldgen profiler for A/B benchmarking.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use serde_json::json;
use soulshale_base::ChunkPos;
use soulshale_chunk::facts;
use soulshale_data::block::{BlockState, STATE_COUNT};
use soulshale_datapack::LoadedPacks;
use soulshale_worldgen::parts::SharedParts;
use soulshale_worldgen::settings::NoiseGeneratorSettings;
use soulshale_worldgen::template::StructureTemplateManager;
use soulshale_worldgen::{
    DimensionSpec, NeighbourBiomes, ProtoChunk, ReferencedStarts, TerrainGenerator, TerrainJob,
    TerrainStep, TerrainSteps,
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

fn fnv1a_update(hash: &mut u64, val: u64) {
    *hash ^= val;
    *hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
}

fn build_grid(generator: &TerrainGenerator, side: i32, origin: (i32, i32)) -> (u128, Vec<TerrainJob>) {
    let pad = side + 2;
    let mut chunks: Vec<Option<ProtoChunk>> = Vec::with_capacity((pad * pad) as usize);
    let mut biome_chunks: Vec<ProtoChunk> = Vec::with_capacity((pad * pad) as usize);
    for z in -1..=side {
        for x in -1..=side {
            biome_chunks.push(generator.new_chunk(ChunkPos::new(origin.0 + x, origin.1 + z)));
        }
    }
    let t0 = Instant::now();
    generator.generate_biomes(&mut biome_chunks);
    let biome_ns = t0.elapsed().as_nanos();
    chunks.extend(biome_chunks.into_iter().map(Some));
    let idx = |x: i32, z: i32| -> usize { ((z + 1) * pad + (x + 1)) as usize };
    let mut jobs = Vec::with_capacity((side * side) as usize);
    for z in 0..side {
        for x in 0..side {
            let neighbours = NeighbourBiomes::collect(|dx, dz| {
                chunks[idx(x + dx, z + dz)].as_ref().unwrap_or_else(|| unreachable!())
            });
            let chunk = chunks[idx(x, z)].as_ref().unwrap_or_else(|| unreachable!()).clone();
            jobs.push(TerrainJob {
                chunk,
                neighbours,
                structures: ReferencedStarts::empty(),
                blender: None,
            });
        }
    }
    (biome_ns, jobs)
}

fn hash_chunks(jobs: &[TerrainJob]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for job in jobs {
        let c = &job.chunk;
        fnv1a_update(&mut h, c.pos().x as u64);
        fnv1a_update(&mut h, c.pos().z as u64);
        for y in (c.min_y()..=c.max_y()).step_by(2) {
            for z in (0..16).step_by(2) {
                for x in (0..16).step_by(2) {
                    let bx = (c.pos().x << 4) + x;
                    let bz = (c.pos().z << 4) + z;
                    fnv1a_update(&mut h, u64::from(c.block(bx, y, bz).0));
                }
            }
        }
    }
    h
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let packs = init_packs()?;
    let side_st = 16_i32;
    let side_mt = 24_i32;
    let threads: usize = std::env::var("WORLDGEN_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16);

    // Warmup run (stabilizes CPU boost clock and allocator)
    {
        let g = make_overworld(&packs, 42)?;
        let (_, mut j) = build_grid(&g, 8, (-20, -20));
        g.generate_terrain(&mut j);
    }

    // 1. Single-threaded 16x16 with step breakdown (warmed cache + exact checksum)
    let generator_st = make_overworld(&packs, 42)?;
    let (biome_st_ns, mut jobs_st) = build_grid(&generator_st, side_st, (0, 0));
    let mut noise_ns: u128 = 0;
    let mut surface_ns: u128 = 0;
    let t_total_st = Instant::now();
    for job in &mut jobs_st {
        let mut last = Instant::now();
        generator_st.generate_terrain_steps(
            std::slice::from_mut(job),
            TerrainSteps::ALL,
            &mut |step, _| {
                let now = Instant::now();
                let dt = now.duration_since(last).as_nanos();
                match step {
                    TerrainStep::Noise => noise_ns += dt,
                    TerrainStep::Surface => surface_ns += dt,
                    TerrainStep::Carvers => {}
                }
                last = now;
            },
        );
    }
    let total_st_ns = t_total_st.elapsed().as_nanos();
    let checksum_st = hash_chunks(&jobs_st);

    // 1b. Isolate carvers cost: noise + surface WITHOUT carvers on the same 16x16 grid
    let generator_nc = make_overworld(&packs, 42)?;
    let (_, mut jobs_nc) = build_grid(&generator_nc, side_st, (0, 0));
    let steps_no_carvers = TerrainSteps {
        noise: true,
        surface: true,
        carvers: false,
    };
    let mut noise_nc_ns: u128 = 0;
    let mut surface_nc_ns: u128 = 0;
    let t_nc = Instant::now();
    for job in &mut jobs_nc {
        let mut last = Instant::now();
        generator_nc.generate_terrain_steps(
            std::slice::from_mut(job),
            steps_no_carvers,
            &mut |step, _| {
                let now = Instant::now();
                let dt = now.duration_since(last).as_nanos();
                match step {
                    TerrainStep::Noise => noise_nc_ns += dt,
                    TerrainStep::Surface => surface_nc_ns += dt,
                    TerrainStep::Carvers => {}
                }
                last = now;
            },
        );
    }
    let total_nc_ns = t_nc.elapsed().as_nanos();
    let n_st = jobs_st.len() as f64;
    let carvers_est_ms = (surface_ns as f64 - surface_nc_ns as f64) / 1e6;
    println!("=== ST {}x{} ({} chunks, seed 42) ===", side_st, side_st, jobs_st.len());
    println!("biomes:            {:.2} ms ({:.3} ms/chunk)", biome_st_ns as f64 / 1e6, biome_st_ns as f64 / 1e6 / ((side_st + 2) * (side_st + 2)) as f64);
    println!("noise:             {:.2} ms ({:.3} ms/chunk)", noise_ns as f64 / 1e6, noise_ns as f64 / 1e6 / n_st);
    println!("surface+carvers:   {:.2} ms ({:.3} ms/chunk)", surface_ns as f64 / 1e6, surface_ns as f64 / 1e6 / n_st);
    println!("  surface_only:    {:.2} ms ({:.3} ms/chunk)", surface_nc_ns as f64 / 1e6, surface_nc_ns as f64 / 1e6 / n_st);
    println!("  carvers_delta:   {:.2} ms ({:.3} ms/chunk)", carvers_est_ms, carvers_est_ms / n_st);
    println!("total_no_carvers:  {:.2} ms ({:.3} ms/chunk, {:.1} chunks/s)", total_nc_ns as f64 / 1e6, total_nc_ns as f64 / 1e6 / n_st, n_st / (total_nc_ns as f64 / 1e9));
    println!("total:             {:.2} ms ({:.3} ms/chunk, {:.1} chunks/s)", total_st_ns as f64 / 1e6, total_st_ns as f64 / 1e6 / n_st, n_st / (total_st_ns as f64 / 1e9));
    println!("hash_st: {:016x}", checksum_st);

    // 2. Single-threaded NO-CARVERS isolated chunk (matches benches/worldgen.rs style, deterministic)
    let generator_iso = make_overworld(&packs, 42)?;
    let (_, mut jobs_iso) = build_grid(&generator_iso, 16, (100, 100));
    let t_iso = Instant::now();
    for job in jobs_iso.iter_mut().step_by(3) {
        generator_iso.generate_terrain(std::slice::from_mut(job));
    }
    let iso_ns = t_iso.elapsed().as_nanos();
    let iso_count = jobs_iso.iter().step_by(3).count() as f64;
    println!("=== ST_STRIDE3 ({} chunks, no shared borders) ===", iso_count as usize);
    println!("total:   {:.2} ms ({:.3} ms/chunk, {:.1} chunks/s)", iso_ns as f64 / 1e6, iso_ns as f64 / 1e6 / iso_count, iso_count / (iso_ns as f64 / 1e9));

    // 3. Multi-threaded 24x24 (576 chunks) across N threads (neighbor contention), 5 runs
    let mut mt_runs = Vec::new();
    let mut checksum_mt = 0u64;
    for run in 0..5 {
        let gen_mt = make_overworld(&packs, 42)?;
        let (biome_mt_ns, jobs_mt) = build_grid(&gen_mt, side_mt, (run * 40, -run * 40));
        let slots: Vec<std::sync::Mutex<Option<TerrainJob>>> =
            jobs_mt.into_iter().map(|j| std::sync::Mutex::new(Some(j))).collect();
        let next = AtomicUsize::new(0);
        let t_mt = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= slots.len() {
                            break;
                        }
                        let taken = slots[i].lock().ok().and_then(|mut g| g.take());
                        if let Some(mut job) = taken {
                            gen_mt.generate_terrain(std::slice::from_mut(&mut job));
                            if let Ok(mut g) = slots[i].lock() {
                                *g = Some(job);
                            }
                        }
                    }
                });
            }
        });
        let mt_ns = t_mt.elapsed().as_nanos();
        mt_runs.push((biome_mt_ns, mt_ns));
        if run == 0 {
            let done: Vec<TerrainJob> = slots
                .into_iter()
                .filter_map(|m| m.into_inner().ok().flatten())
                .collect();
            checksum_mt = hash_chunks(&done);
        }
    }
    let n_mt = (side_mt * side_mt) as f64;
    let mut sorted_mt: Vec<u128> = mt_runs.iter().map(|&(_, t)| t).collect();
    sorted_mt.sort_unstable();
    let med_mt = sorted_mt[sorted_mt.len() / 2];
    println!("=== MT {}t {}x{} ({} chunks, 3 runs) ===", threads, side_mt, side_mt, side_mt * side_mt);
    for (r, (b, t)) in mt_runs.iter().enumerate() {
        println!("run {}: biomes={:.2} ms, terrain={:.2} ms ({:.1} chunks/s)", r, *b as f64 / 1e6, *t as f64 / 1e6, n_mt / (*t as f64 / 1e9));
    }
    println!("median_terrain: {:.2} ms ({:.3} ms/chunk, {:.1} chunks/s)", med_mt as f64 / 1e6, med_mt as f64 / 1e6 / n_mt, n_mt / (med_mt as f64 / 1e9));
    println!("hash_mt_run0: {:016x}", checksum_mt);
    Ok(())
}
