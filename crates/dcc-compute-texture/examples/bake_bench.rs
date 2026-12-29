use dcc_compute_texture::{
    bake_material_report, preset_brushed_finish, preset_stone_joint, BakeRequest,
};
use std::time::Instant;

fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() {
    let presets = [preset_stone_joint(), preset_brushed_finish()];
    let sizes = [512u32, 1024, 2048];
    let runs = 5usize;
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert!(
        args.is_empty()
            || (args.len() == 2
                && presets.iter().any(|p| p.recipe_id == args[0])
                && sizes.iter().any(|s| s.to_string() == args[1])),
        "use [preset_id 512|1024|2048]"
    );

    for recipe in &presets {
        for &size in &sizes {
            if !args.is_empty() && (args[0] != recipe.recipe_id || args[1] != size.to_string()) {
                continue;
            }
            let mut times_ms = Vec::with_capacity(runs);
            let mut last = None;
            for _ in 0..runs {
                let start = Instant::now();
                let report = bake_material_report(BakeRequest {
                    recipe: recipe.clone(),
                    width: size,
                    height: size,
                    tile_size: None,
                    reverse_tile_order: false,
                })
                .expect("preset bake should succeed");
                times_ms.push(start.elapsed().as_secs_f64() * 1000.0);
                if let Some(previous) = &last {
                    let prior: &dcc_compute_texture::BakeReport = previous;
                    assert_eq!(prior.payload_digest, report.payload_digest);
                }
                last = Some(report);
            }
            times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let r = last.unwrap();
            println!(
                "{} {}x{}: P50={:.2}ms P95={:.2}ms recipe_bytes={} encoded_u8_bytes={} decoded_f32_bytes={} recipe_digest={} payload_digest={}",
                r.recipe_id,
                r.width,
                r.height,
                percentile_ms(&times_ms, 0.50),
                percentile_ms(&times_ms, 0.95),
                r.payload_size.recipe_json_bytes,
                r.payload_size.encoded_u8_total_bytes,
                r.payload_size.decoded_f32_total_bytes,
                &r.recipe_digest[..12],
                &r.payload_digest[..12],
            );
        }
    }
}
