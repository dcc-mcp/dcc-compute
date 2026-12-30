//! Opt-in acceptance gates over a completed, independently audited mesh.
use super::{adaptive::Sequence, contour, surface::Surface, Report, Request};
pub use super::{
    adaptive::{Frame, Sampling},
    signal::Signal,
};
use crate::{dot, len, mul, reference_projection::raster_triangle, sub, Object, V};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    pub sampling: Option<Sampling>,
    #[serde(default)]
    pub signals: BTreeMap<String, Signal>,
    #[serde(default)]
    pub texture_weight_m: f64,
    pub max_mask_error: Option<f64>,
    pub max_uv_p95_texels: Option<f64>,
    pub max_color_p95: Option<f64>,
    pub max_surface_p95_m: Option<f64>,
    #[serde(default)]
    pub retry: bool,
}
#[derive(Debug, Serialize)]
pub struct Review {
    pub accepted: bool,
    pub failures: Vec<&'static str>,
    pub selected: Vec<String>,
    pub residual_m: Option<f64>,
    pub frames: Vec<Frame>,
    pub surface_p95_m: f64,
    pub mask_error: Option<f64>,
    pub uv_p95_texels: Option<f64>,
    pub color_p95: Option<f64>,
    pub common_pixels: usize,
    pub matched_pixels: usize,
    pub attempts: usize,
    pub chosen_attempt: usize,
    pub texture_weight_m: f64,
    pub silhouette_weight: f64,
}
impl Policy {
    fn validate(&self, r: &Request) -> Result<(), String> {
        let surface = r.attributes.as_ref().and_then(|a| a.surface.as_ref());
        if !(0.0..=1e3).contains(&self.texture_weight_m)
            || [self.max_mask_error, self.max_color_p95]
                .into_iter()
                .flatten()
                .any(|v| !(0.0..=1.).contains(&v))
            || [self.max_uv_p95_texels, self.max_surface_p95_m]
                .into_iter()
                .flatten()
                .any(|v| !v.is_finite() || v < 0.)
            || self.max_uv_p95_texels.is_some() && surface.is_none()
            || (self.max_color_p95.is_some() || self.texture_weight_m > 0.)
                && self.signals.is_empty()
        {
            return Err("invalid review limits or missing input fields".into());
        }
        if !self.signals.is_empty() {
            let s = surface.ok_or("texture signals require a UV surface")?;
            if self.signals.len() != s.textures.len()
                || s.textures.keys().any(|m| !self.signals.contains_key(m))
            {
                return Err("signals must cover all materials".into());
            }
            let mut pixels = 48_000_000usize;
            for image in self.signals.values() {
                pixels = pixels
                    .checked_sub(image.validate()?)
                    .ok_or("texture signal budget exceeded")?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Pixel {
    z: f64,
    face: usize,
    uv: [f64; 2],
}
const SIDE: usize = 256;
fn render(
    o: &Object,
    positions: &[V],
    s: Option<&Surface>,
    work: &mut u64,
) -> Result<Vec<Pixel>, String> {
    let mut pixels = vec![
        Pixel {
            z: f64::NEG_INFINITY,
            face: usize::MAX,
            uv: [0.; 2]
        };
        SIDE * SIDE
    ];
    for (i, f) in o.faces.iter().enumerate() {
        let xyz = f.vertices.map(|v| positions[v]);
        let uv = s.map(|s| s.faces[&f.id].corners.each_ref().map(|c| c.uv[0]));
        raster_triangle(
            xyz.map(|[x, y, _]| [x, y]),
            SIDE as u32,
            SIDE as u32,
            work,
            |k, w| {
                let z = dot(w, xyz.map(|p| p[2]));
                if z > pixels[k].z {
                    pixels[k] = Pixel {
                        z,
                        face: i,
                        uv: uv.map_or([0.; 2], |c| {
                            std::array::from_fn(|d| dot(w, c.map(|p| p[d])))
                        }),
                    };
                }
            },
        )?;
    }
    Ok(pixels)
}
fn p95(a: &mut [f64]) -> Option<f64> {
    if a.is_empty() {
        return None;
    }
    let i = (95 * a.len()).div_ceil(100) - 1;
    Some(*a.select_nth_unstable_by(i, f64::total_cmp).1)
}
fn compare(
    policy: &Policy,
    input: &Request,
    out: &Report,
    stats: &mut Review,
) -> Result<(), String> {
    let src = &input.object;
    let dst = &out.object;
    let (mut lo, mut hi) = (src.vertices[0].position, src.vertices[0].position);
    for v in &src.vertices {
        for k in 0..3 {
            lo[k] = lo[k].min(v.position[k]);
            hi[k] = hi[k].max(v.position[k]);
        }
    }
    let extent = sub(hi, lo);
    let scale = (SIDE - 4) as f64 / len(extent);
    let surface = input.attributes.as_ref().and_then(|a| a.surface.as_ref());
    let other = out
        .attributes
        .as_ref()
        .and_then(|a| a.fields.surface.as_ref());
    let mut work = 512_000_000u64;
    let (mut union, mut diff) = (0usize, 0usize);
    let mut uv = Vec::new();
    let mut color = Vec::new();
    for i in 0..12 {
        let [x, y, z] = contour::frame(i * 2 + 1);
        let project = |o: &Object| -> Vec<V> {
            o.vertices
                .iter()
                .map(|v| {
                    let p = sub(sub(v.position, lo), mul(extent, 0.5));
                    [
                        dot(p, x) * scale + SIDE as f64 / 2.,
                        dot(p, y) * scale + SIDE as f64 / 2.,
                        dot(p, z) * if i % 2 == 0 { 1. } else { -1. },
                    ]
                })
                .collect()
        };
        let a = render(src, &project(src), surface, &mut work)?;
        let b = render(dst, &project(dst), other, &mut work)?;
        for (l, r) in a.into_iter().zip(b) {
            if l.face == usize::MAX && r.face == usize::MAX {
                continue;
            }
            union += 1;
            if l.face == usize::MAX || r.face == usize::MAX {
                diff += 1;
                continue;
            }
            stats.common_pixels += 1;
            let material = input.face_materials.get(&src.faces[l.face].id);
            if material != out.face_materials.get(&dst.faces[r.face].id) {
                continue;
            }
            stats.matched_pixels += 1;
            if let Some(s) = surface {
                let [w, h] = s.sets[0].size_px;
                uv.push(((l.uv[0] - r.uv[0]) * w as f64).hypot((l.uv[1] - r.uv[1]) * h as f64));
            }
            if let Some(sig) = material.and_then(|k| policy.signals.get(k)) {
                color.push(len(sub(sig.sample(l.uv), sig.sample(r.uv))) / 3_f64.sqrt());
            }
        }
    }
    stats.mask_error = (union > 0).then(|| diff as f64 / union as f64);
    stats.uv_p95_texels = p95(&mut uv);
    stats.color_p95 = p95(&mut color);
    Ok(())
}

pub(super) fn run(mut r: Request, policy: Policy) -> Result<Report, String> {
    policy.validate(&r)?;
    let sequence = if let Some(sampling) = &policy.sampling {
        let s = r
            .attributes
            .as_mut()
            .and_then(|a| a.skin.as_mut())
            .ok_or("motion sampling needs skinning")?;
        Some(Sequence::select(&r.object, r.unit, s, sampling)?)
    } else {
        None
    };
    let mut best: Option<Report> = None;
    let mut current = policy;
    for attempt in 1..=if current.retry { 2 } else { 1 } {
        let (mut out, p95_m) = super::solve(r.clone(), Some(&current), sequence.as_ref())?;
        let mut review = Review {
            accepted: false,
            failures: vec![],
            selected: vec![],
            residual_m: None,
            frames: vec![],
            surface_p95_m: p95_m,
            mask_error: None,
            uv_p95_texels: None,
            color_p95: None,
            common_pixels: 0,
            matched_pixels: 0,
            attempts: attempt,
            chosen_attempt: attempt,
            texture_weight_m: current.texture_weight_m,
            silhouette_weight: r.silhouette_weight,
        };
        if out
            .layer_audit
            .as_ref()
            .is_some_and(|a| a.scope.fails(&a.rest))
        {
            review.failures.push("layer_crossing");
        }
        if out.stop_reason != "target_reached" {
            review.failures.push("face_target");
        }
        if let Some(seq) = &sequence {
            review.residual_m = Some(seq.residual);
            if seq.residual > current.sampling.as_ref().unwrap().tolerance_m {
                review.failures.push("sampling_limit");
            }
            let skin = out
                .attributes
                .as_mut()
                .unwrap()
                .fields
                .skin
                .as_mut()
                .unwrap();
            review.selected = skin.poses.iter().map(|p| p.id.clone()).collect();
            review.frames = seq.audit(
                &r.object,
                &out.object,
                r.unit,
                skin,
                r.layer_crossing_tolerance_m,
            )?;
            if review
                .frames
                .iter()
                .any(|f| f.layers.as_ref().is_some_and(|c| r.layer_scope.fails(c)))
            {
                review.failures.push("frame_crossing");
            }
            if review.frames.iter().any(|f| !f.orientation_ok) {
                review.failures.push("frame_orientation");
            }
            if review.frames.iter().any(|f| f.max_m > skin.max_deviation_m) {
                review.failures.push("frame_distance");
            }
            skin.poses.clone_from(&seq.poses);
        }
        if current.max_mask_error.is_some()
            || current.max_uv_p95_texels.is_some()
            || !current.signals.is_empty()
        {
            compare(&current, &r, &out, &mut review)?;
        }
        for (value, limit, key) in [
            (
                Some(review.surface_p95_m),
                current.max_surface_p95_m,
                "surface_p95",
            ),
            (review.mask_error, current.max_mask_error, "mask_error"),
            (review.uv_p95_texels, current.max_uv_p95_texels, "uv_p95"),
            (review.color_p95, current.max_color_p95, "color_p95"),
        ] {
            if limit.is_some_and(|t| value.is_none_or(|v| !v.is_finite() || v > t)) {
                review.failures.push(key);
            }
        }
        review.accepted = review.failures.is_empty();
        let pass = review.accepted;
        let retry_color = review
            .failures
            .iter()
            .any(|k| matches!(*k, "uv_p95" | "color_p95"))
            && !current.signals.is_empty();
        let retry_mask = review.failures.contains(&"mask_error");
        out.review = Some(review);
        if pass {
            return Ok(out);
        }
        if best.as_ref().is_none_or(|b| {
            b.review.as_ref().unwrap().failures.len() > out.review.as_ref().unwrap().failures.len()
        }) {
            best = Some(out);
        }
        best.as_mut().unwrap().review.as_mut().unwrap().attempts = attempt;
        if !retry_color && !retry_mask {
            break;
        }
        if retry_color {
            current.texture_weight_m = (current.texture_weight_m * 2.).clamp(0.00001, 1e3);
        }
        if retry_mask {
            r.silhouette_weight = (r.silhouette_weight * 2.).clamp(1., 1e6);
        }
    }
    best.ok_or_else(|| "no review candidate".into())
}
