//! Deterministic height composition, wrapped tangent-space normal derivation,
//! tile-partitioned CPU baking, and bounded reporting with explicit export diagnostics.

use crate::digest::Sha256;
use crate::field::{
    evaluate_field_uv, evaluate_field_world, has_aliasing_risk, FieldSpec, FilterMode,
};
use crate::recipe::{
    ChannelRole, ColorSpace, ExportTarget, MaterialRecipe, NormalConvention, ScalarChannelSpec,
    ALGORITHM_VERSION, SCHEMA_VERSION,
};
use serde::{Deserialize, Serialize};

pub const MAX_BAKE_DIMENSION: u32 = 4096;
pub const MAX_SAMPLE_POINTS: usize = 16_384;
pub const GLTF_2_0_SPEC_URL: &str = "https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html";

/// Inline request to sample a single deterministic periodic field at explicit world coordinates.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FieldEvalRequest {
    pub schema_version: u32,
    pub seed: u64,
    pub physical_size_m: [f64; 2],
    #[serde(default)]
    pub footprint_m: [f64; 2],
    pub filter_mode: FilterMode,
    pub field: FieldSpec,
    pub sample_points_m: Vec<[f64; 2]>,
}

/// Result of deterministic field point sampling.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FieldEvalReport {
    pub schema_version: u32,
    pub algorithm_version: String,
    pub seed: u64,
    pub physical_size_m: [f64; 2],
    pub footprint_m: [f64; 2],
    pub filter_mode: FilterMode,
    pub values: Vec<f64>,
    pub rms: f64,
    pub min_value: f64,
    pub max_value: f64,
    pub payload_digest: String,
    pub diagnostics: Vec<String>,
}

/// Request to bake a `MaterialRecipe` into typed PBR channels.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BakeRequest {
    pub recipe: MaterialRecipe,
    pub width: u32,
    pub height: u32,
    /// Optional square tile size for partitioned evaluation (0 or None = full-frame scan).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tile_size: Option<u32>,
    /// When true and `tile_size` is set, evaluate tiles in reverse order to verify equivalence.
    #[serde(default)]
    pub reverse_tile_order: bool,
}

/// Metadata summary for a single baked PBR channel.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChannelSummary {
    pub role: ChannelRole,
    pub color_space: ColorSpace,
    pub components: u8,
    pub encoding: String,
    pub min_value: f64,
    pub max_value: f64,
    pub rms_value: f64,
    pub decoded_f32_bytes: usize,
    pub encoded_u8_bytes: usize,
    pub channel_digest: String,
}

/// Explicit compatibility diagnostic for an export target (e.g. glTF 2.0 core).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExportCompatibility {
    pub target: ExportTarget,
    pub spec_url: String,
    pub unsupported_channels: Vec<ChannelRole>,
    pub fallback_strategy: String,
    pub note: String,
}

/// Footprint comparison between editable recipe definition and baked payload.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PayloadSizeSummary {
    pub recipe_json_bytes: usize,
    pub decoded_f32_total_bytes: usize,
    pub encoded_u8_total_bytes: usize,
}

/// Bounded report returned by CLI/MCP/SDK without embedding raw multi-megabyte buffers.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BakeReport {
    pub schema_version: u32,
    pub algorithm_version: String,
    pub recipe_id: String,
    pub recipe_revision: String,
    pub recipe_digest: String,
    pub payload_digest: String,
    pub seed: u64,
    pub width: u32,
    pub height: u32,
    pub physical_size_m: [f64; 2],
    pub texel_size_m: [f64; 2],
    pub height_amplitude_m: f64,
    pub normal_convention: NormalConvention,
    pub filter_mode: FilterMode,
    pub tile_size: u32,
    pub reverse_tile_order: bool,
    pub normal_max_unit_error: f64,
    pub channels: Vec<ChannelSummary>,
    pub payload_size: PayloadSizeSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub export_compatibility: Option<ExportCompatibility>,
    pub diagnostics: Vec<String>,
}

/// Full CPU-baked material buffers (used by Rust SDK and tests).
#[derive(Clone, Debug, Serialize)]
pub struct BakedMaterial {
    pub report: BakeReport,
    /// Single-channel height values in meters (`width * height`).
    pub height: Vec<f32>,
    /// Tangent-space unit normals (`width * height` of `[nx, ny, nz]`).
    pub normals: Vec<[f32; 3]>,
    /// Linear/sRGB-declared base color RGB (`width * height` of `[r, g, b]`). No baked lighting.
    pub base_color: Vec<[f32; 3]>,
    /// Single-channel roughness in `[0, 1]` (`width * height`).
    pub roughness: Vec<f32>,
    /// Present only when `recipe.metallic` was explicitly supplied.
    pub metallic: Option<Vec<f32>>,
    /// Present only when `recipe.ambient_occlusion` was explicitly supplied.
    pub ambient_occlusion: Option<Vec<f32>>,
}

/// Bounded raw JSON operation for native material and texture adapters.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PixelRequest {
    pub schema_version: u32,
    pub revision: String,
    pub bake: BakeRequest,
}
#[derive(Debug, Serialize)]
pub struct PixelResult {
    pub schema_version: u32,
    pub revision: String,
    pub recipe: MaterialRecipe,
    pub data: BakedMaterial,
}
pub fn pixels(r: PixelRequest) -> Result<PixelResult, String> {
    if r.schema_version != SCHEMA_VERSION
        || r.revision.trim().is_empty()
        || r.revision.chars().count() > 256
        || r.bake.width > 1024
        || r.bake.height > 1024
        || r.bake.width * r.bake.height > 65536
        || r.bake.tile_size.is_some_and(|n| n > MAX_BAKE_DIMENSION)
    {
        return Err("invalid pixel request or raw payload budget".into());
    }
    let recipe = r.bake.recipe.clone();
    let data = bake_material(r.bake)?;
    if data
        .normals
        .iter()
        .flatten()
        .chain(data.base_color.iter().flatten())
        .chain(&data.height)
        .chain(&data.roughness)
        .chain(data.metallic.iter().flatten())
        .chain(data.ambient_occlusion.iter().flatten())
        .any(|v| !v.is_finite())
    {
        return Err("nonfinite pixel payload".into());
    }
    Ok(PixelResult {
        schema_version: SCHEMA_VERSION,
        revision: r.revision,
        recipe,
        data,
    })
}

/// Evaluate a single periodic field at explicit world points.
pub fn evaluate_field(req: FieldEvalRequest) -> Result<FieldEvalReport, String> {
    if req.schema_version != SCHEMA_VERSION {
        return Err(format!(
            "unsupported schema_version {} (expected {SCHEMA_VERSION})",
            req.schema_version
        ));
    }
    for (i, &extent) in req.physical_size_m.iter().enumerate() {
        if !extent.is_finite() || extent <= 0.0 {
            return Err(format!("physical_size_m[{i}] must be finite and > 0"));
        }
    }
    for (i, &fp) in req.footprint_m.iter().enumerate() {
        if !fp.is_finite() || fp < 0.0 {
            return Err(format!("footprint_m[{i}] must be finite and >= 0"));
        }
    }
    crate::field::validate_field_spec(&req.field, "field")?;
    if req.sample_points_m.is_empty() {
        return Err("sample_points_m must be non-empty".into());
    }
    if req.sample_points_m.len() > MAX_SAMPLE_POINTS {
        return Err(format!(
            "sample_points_m length {} exceeds limit {MAX_SAMPLE_POINTS}",
            req.sample_points_m.len()
        ));
    }

    let mut values = Vec::with_capacity(req.sample_points_m.len());
    let mut sum_sq = 0.0;
    let mut min_value = f64::INFINITY;
    let mut max_value = f64::NEG_INFINITY;
    let mut h = Sha256::new();
    h.update_str("dcc-compute-texture-field-eval");
    h.update(&req.seed.to_le_bytes());
    h.update_str(req.filter_mode.as_str());

    for pt in &req.sample_points_m {
        if !pt[0].is_finite() || !pt[1].is_finite() {
            return Err("sample_points_m coordinates must be finite".into());
        }
        let val = evaluate_field_world(
            &req.field,
            req.seed,
            pt[0],
            pt[1],
            req.physical_size_m,
            req.footprint_m,
            req.filter_mode,
        );
        values.push(val);
        sum_sq += val * val;
        min_value = min_value.min(val);
        max_value = max_value.max(val);
        h.update_f64(val);
    }

    let rms = (sum_sq / values.len() as f64).sqrt();
    let du = req.footprint_m[0] / req.physical_size_m[0];
    let dv = req.footprint_m[1] / req.physical_size_m[1];
    let mut diagnostics = Vec::new();
    if req.filter_mode == FilterMode::Point && has_aliasing_risk(&req.field, du, dv) {
        diagnostics.push(
            "high-frequency component exceeds Nyquist for declared footprint under point sampling"
                .into(),
        );
    }

    Ok(FieldEvalReport {
        schema_version: SCHEMA_VERSION,
        algorithm_version: ALGORITHM_VERSION.to_string(),
        seed: req.seed,
        physical_size_m: req.physical_size_m,
        footprint_m: req.footprint_m,
        filter_mode: req.filter_mode,
        values,
        rms,
        min_value,
        max_value,
        payload_digest: h.finalize_hex(),
        diagnostics,
    })
}

/// Derive wrapped centered-difference tangent-space unit normals from a periodic height grid.
///
/// Uses physical texel spacing `texel_size_m = [dx_m, dy_m]` and explicit `+Y/-Y` convention:
/// - `OpenGlPlusY`:  `(-dh_dx, -dh_dy, 1.0).normalize()`
/// - `DirectXMinusY`: `(-dh_dx, +dh_dy, 1.0).normalize()`
#[must_use]
pub fn derive_wrapped_normals(
    height_m: &[f32],
    width: u32,
    height: u32,
    texel_size_m: [f64; 2],
    convention: NormalConvention,
) -> (Vec<[f32; 3]>, f64) {
    let w = width as usize;
    let h = height as usize;
    let inv_2dx = 1.0 / (2.0 * texel_size_m[0]);
    let inv_2dy = 1.0 / (2.0 * texel_size_m[1]);
    let y_sign = convention.y_sign();

    let mut out = vec![[0.0f32, 0.0f32, 1.0f32]; w * h];
    let mut max_unit_err = 0.0f64;

    for y in 0..h {
        let ym = if y == 0 { h - 1 } else { y - 1 };
        let yp = if y + 1 == h { 0 } else { y + 1 };
        for x in 0..w {
            let xm = if x == 0 { w - 1 } else { x - 1 };
            let xp = if x + 1 == w { 0 } else { x + 1 };

            let dh_dx = (height_m[y * w + xp] as f64 - height_m[y * w + xm] as f64) * inv_2dx;
            let dh_dy = (height_m[yp * w + x] as f64 - height_m[ym * w + x] as f64) * inv_2dy;

            let nx = -dh_dx;
            let ny = y_sign * dh_dy;
            let nz = 1.0;
            let len = (nx * nx + ny * ny + nz * nz).sqrt();
            let n = [(nx / len) as f32, (ny / len) as f32, (nz / len) as f32];
            let norm_len = ((n[0] as f64) * (n[0] as f64)
                + (n[1] as f64) * (n[1] as f64)
                + (n[2] as f64) * (n[2] as f64))
                .sqrt();
            max_unit_err = max_unit_err.max((norm_len - 1.0).abs());
            out[y * w + x] = n;
        }
    }

    (out, max_unit_err)
}

/// Bake a `MaterialRecipe` into full CPU buffers and a bounded `BakeReport`.
pub fn bake_material(req: BakeRequest) -> Result<BakedMaterial, String> {
    req.recipe.validate()?;
    if req.width == 0 || req.height == 0 {
        return Err("width and height must be >= 1".into());
    }
    if req.width > MAX_BAKE_DIMENSION || req.height > MAX_BAKE_DIMENSION {
        return Err(format!(
            "bake dimensions {}x{} exceed limit {MAX_BAKE_DIMENSION}x{MAX_BAKE_DIMENSION}",
            req.width, req.height
        ));
    }

    let recipe = &req.recipe;
    let w = req.width as usize;
    let h = req.height as usize;
    let count = w * h;
    let du = 1.0 / req.width as f64;
    let dv = 1.0 / req.height as f64;
    let texel_size_m = [
        recipe.physical_size_m[0] * du,
        recipe.physical_size_m[1] * dv,
    ];

    let tile_size = req.tile_size.unwrap_or(0);
    let tiles = build_tile_rects(req.width, req.height, tile_size, req.reverse_tile_order);

    let mut height_buf = vec![0.0f32; count];
    let mut base_color_buf = vec![[0.0f32; 3]; count];
    let mut roughness_buf = vec![0.0f32; count];
    let mut metallic_buf = recipe.metallic.as_ref().map(|_| vec![0.0f32; count]);
    let mut ao_buf = recipe
        .ambient_occlusion
        .as_ref()
        .map(|_| vec![0.0f32; count]);

    for (tx, ty, tw, th) in tiles {
        for y in ty..(ty + th) {
            let v = (y as f64 + 0.5) * dv;
            for x in tx..(tx + tw) {
                let u = (x as f64 + 0.5) * du;
                let idx = (y as usize) * w + (x as usize);

                let mut h_val = 0.0;
                for layer in &recipe.height_layers {
                    let s = evaluate_field_uv(
                        &layer.field,
                        recipe.seed,
                        u,
                        v,
                        du,
                        dv,
                        recipe.filter_mode,
                    );
                    h_val += layer.weight * s + layer.bias;
                }
                height_buf[idx] = (h_val * recipe.height_amplitude_m) as f32;

                let c_mask = match &recipe.base_color.mask_layer {
                    Some(spec) => {
                        evaluate_field_uv(spec, recipe.seed, u, v, du, dv, recipe.filter_mode)
                            .clamp(0.0, 1.0)
                    }
                    None => 0.0,
                };
                base_color_buf[idx] = [
                    lerp(
                        recipe.base_color.primary_rgb[0],
                        recipe.base_color.secondary_rgb[0],
                        c_mask,
                    ) as f32,
                    lerp(
                        recipe.base_color.primary_rgb[1],
                        recipe.base_color.secondary_rgb[1],
                        c_mask,
                    ) as f32,
                    lerp(
                        recipe.base_color.primary_rgb[2],
                        recipe.base_color.secondary_rgb[2],
                        c_mask,
                    ) as f32,
                ];

                roughness_buf[idx] = eval_scalar_channel(
                    &recipe.roughness,
                    recipe.seed,
                    u,
                    v,
                    du,
                    dv,
                    recipe.filter_mode,
                );

                if let (Some(spec), Some(buf)) = (&recipe.metallic, metallic_buf.as_mut()) {
                    buf[idx] =
                        eval_scalar_channel(spec, recipe.seed, u, v, du, dv, recipe.filter_mode);
                }
                if let (Some(spec), Some(buf)) = (&recipe.ambient_occlusion, ao_buf.as_mut()) {
                    buf[idx] =
                        eval_scalar_channel(spec, recipe.seed, u, v, du, dv, recipe.filter_mode);
                }
            }
        }
    }

    let (normals, normal_max_unit_error) = derive_wrapped_normals(
        &height_buf,
        req.width,
        req.height,
        texel_size_m,
        recipe.normal_convention,
    );

    let mut channels = Vec::with_capacity(6);
    channels.push(summarize_rgb(
        ChannelRole::BaseColor,
        ColorSpace::Srgb,
        &base_color_buf,
    ));
    channels.push(summarize_scalar(
        ChannelRole::Roughness,
        ColorSpace::Linear,
        &roughness_buf,
    ));
    channels.push(summarize_scalar(
        ChannelRole::Height,
        ColorSpace::Linear,
        &height_buf,
    ));
    channels.push(summarize_normals(&normals));
    if let Some(m) = &metallic_buf {
        channels.push(summarize_scalar(
            ChannelRole::Metallic,
            ColorSpace::Linear,
            m,
        ));
    }
    if let Some(ao) = &ao_buf {
        channels.push(summarize_scalar(
            ChannelRole::AmbientOcclusion,
            ColorSpace::Linear,
            ao,
        ));
    }

    let mut payload_hasher = Sha256::new();
    payload_hasher.update_str("dcc-compute-texture-payload");
    payload_hasher.update(&req.width.to_le_bytes());
    payload_hasher.update(&req.height.to_le_bytes());
    payload_hasher.update_str(recipe.normal_convention.as_str());
    payload_hasher.update_str(recipe.filter_mode.as_str());
    for ch in &channels {
        payload_hasher.update_str(&ch.channel_digest);
    }
    let payload_digest = payload_hasher.finalize_hex();

    let recipe_digest = recipe.canonical_digest();
    let recipe_revision = format!("{}:{}", recipe.algorithm_version, &recipe_digest[..12]);
    let recipe_json_bytes = serde_json::to_vec(recipe).map_err(|e| e.to_string())?.len();
    let decoded_f32_total_bytes = channels.iter().map(|c| c.decoded_f32_bytes).sum();
    let encoded_u8_total_bytes = channels.iter().map(|c| c.encoded_u8_bytes).sum();

    let mut diagnostics = Vec::new();
    if recipe.filter_mode == FilterMode::Point {
        for layer in &recipe.height_layers {
            if has_aliasing_risk(&layer.field, du, dv) {
                diagnostics.push(format!(
                    "height layer '{}' exceeds Nyquist for {}x{} under point sampling",
                    layer.id, req.width, req.height
                ));
            }
        }
    }

    let export_compatibility = recipe.export_target.map(|target| match target {
        ExportTarget::GltfCore2_0 => {
            diagnostics.push(
                "glTF 2.0 core has no native height/displacement slot; export height as fallback normal map only or keep editable recipe separate"
                    .into(),
            );
            ExportCompatibility {
                target,
                spec_url: GLTF_2_0_SPEC_URL.to_string(),
                unsupported_channels: vec![ChannelRole::Height],
                fallback_strategy: "normal_map_only".to_string(),
                note: "Save the editable recipe/revision separately from the baked payload digest. glTF 2.0 core supports baseColor, metallicRoughness, normal, and occlusion; height is not a core slot."
                    .to_string(),
            }
        }
    });

    Ok(BakedMaterial {
        report: BakeReport {
            schema_version: SCHEMA_VERSION,
            algorithm_version: ALGORITHM_VERSION.to_string(),
            recipe_id: recipe.recipe_id.clone(),
            recipe_revision,
            recipe_digest,
            payload_digest,
            seed: recipe.seed,
            width: req.width,
            height: req.height,
            physical_size_m: recipe.physical_size_m,
            texel_size_m,
            height_amplitude_m: recipe.height_amplitude_m,
            normal_convention: recipe.normal_convention,
            filter_mode: recipe.filter_mode,
            tile_size,
            reverse_tile_order: req.reverse_tile_order,
            normal_max_unit_error,
            channels,
            payload_size: PayloadSizeSummary {
                recipe_json_bytes,
                decoded_f32_total_bytes,
                encoded_u8_total_bytes,
            },
            export_compatibility,
            diagnostics,
        },
        height: height_buf,
        normals,
        base_color: base_color_buf,
        roughness: roughness_buf,
        metallic: metallic_buf,
        ambient_occlusion: ao_buf,
    })
}

/// Bake a `MaterialRecipe` and return only the bounded `BakeReport` (safe for CLI/MCP).
pub fn bake_material_report(req: BakeRequest) -> Result<BakeReport, String> {
    Ok(bake_material(req)?.report)
}

fn build_tile_rects(
    width: u32,
    height: u32,
    tile_size: u32,
    reverse: bool,
) -> Vec<(u32, u32, u32, u32)> {
    if tile_size == 0 {
        return vec![(0, 0, width, height)];
    }
    let mut rects = Vec::new();
    let mut y = 0;
    while y < height {
        let th = tile_size.min(height - y);
        let mut x = 0;
        while x < width {
            let tw = tile_size.min(width - x);
            rects.push((x, y, tw, th));
            x += tile_size;
        }
        y += tile_size;
    }
    if reverse {
        rects.reverse();
    }
    rects
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

fn eval_scalar_channel(
    spec: &ScalarChannelSpec,
    seed: u64,
    u: f64,
    v: f64,
    du: f64,
    dv: f64,
    filter_mode: FilterMode,
) -> f32 {
    let t = match &spec.mask_layer {
        Some(mask) => evaluate_field_uv(mask, seed, u, v, du, dv, filter_mode).clamp(0.0, 1.0),
        None => 0.0,
    };
    lerp(spec.base_value, spec.variation_value, t).clamp(0.0, 1.0) as f32
}

fn summarize_scalar(role: ChannelRole, color_space: ColorSpace, data: &[f32]) -> ChannelSummary {
    let mut h = Sha256::new();
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut sum_sq = 0.0;
    for &v in data {
        h.update_f32(v);
        let vd = v as f64;
        min_v = min_v.min(vd);
        max_v = max_v.max(vd);
        sum_sq += vd * vd;
    }
    ChannelSummary {
        role,
        color_space,
        components: 1,
        encoding: "f32_linear_buffer".to_string(),
        min_value: min_v,
        max_value: max_v,
        rms_value: (sum_sq / data.len() as f64).sqrt(),
        decoded_f32_bytes: std::mem::size_of_val(data),
        encoded_u8_bytes: data.len(),
        channel_digest: h.finalize_hex(),
    }
}

fn summarize_rgb(role: ChannelRole, color_space: ColorSpace, data: &[[f32; 3]]) -> ChannelSummary {
    let mut h = Sha256::new();
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut sum_sq = 0.0;
    for px in data {
        for &c in px {
            h.update_f32(c);
            let cd = c as f64;
            min_v = min_v.min(cd);
            max_v = max_v.max(cd);
            sum_sq += cd * cd;
        }
    }
    ChannelSummary {
        role,
        color_space,
        components: 3,
        encoding: "f32_rgb_buffer".to_string(),
        min_value: min_v,
        max_value: max_v,
        rms_value: (sum_sq / (data.len() * 3) as f64).sqrt(),
        decoded_f32_bytes: data.len() * 3 * std::mem::size_of::<f32>(),
        encoded_u8_bytes: data.len() * 3,
        channel_digest: h.finalize_hex(),
    }
}

fn summarize_normals(data: &[[f32; 3]]) -> ChannelSummary {
    let mut h = Sha256::new();
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut sum_sq = 0.0;
    for n in data {
        for &c in n {
            h.update_f32(c);
            let cd = c as f64;
            min_v = min_v.min(cd);
            max_v = max_v.max(cd);
            sum_sq += cd * cd;
        }
    }
    ChannelSummary {
        role: ChannelRole::Normal,
        color_space: ColorSpace::Linear,
        components: 3,
        encoding: "f32_tangent_xyz_unit".to_string(),
        min_value: min_v,
        max_value: max_v,
        rms_value: (sum_sq / (data.len() * 3) as f64).sqrt(),
        decoded_f32_bytes: data.len() * 3 * std::mem::size_of::<f32>(),
        encoded_u8_bytes: data.len() * 3,
        channel_digest: h.finalize_hex(),
    }
}
