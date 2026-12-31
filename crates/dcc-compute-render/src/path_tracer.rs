//! Headless CPU reference physically based path tracer.
//!
//! Consumes the versioned [`crate::renderer`] contracts alongside in-memory
//! triangle mesh geometry and environment maps, returning scene-linear radiance
//! inside typed [`crate::Frame`] buffers with a deterministic [`RenderReceipt`].
//!
//! Supported scope:
//! - Triangle mesh instances with a two-level BVH (TLAS over world bounds, BLAS per mesh)
//! - Lambert diffuse and GGX metallic-roughness microfacet BSDFs (near-grazing safe)
//! - Single-sided rectangular area lights, emissive mesh instances, and equirectangular environment lights
//! - Shadow visibility rays and power-heuristic multiple importance sampling (MIS)
//! - Bounded path depth and deterministic SplitMix64 sampling seeded from `RenderJob::seed`
//!
//! Explicitly unsupported (not implemented or claimed): GPU backends, spectral
//! transport, hair/volume BSDFs, hardware ray tracing, scheduling, and file IO.

use crate::renderer::{
    validate_job, Camera, CameraProjection, LightKind, MaterialModel, OutputPassKind, RenderJob,
    RenderReceipt, RenderStatus, COLOR_SPACE_SCENE_LINEAR, SCHEMA_VERSION,
};
use crate::{id as is_valid_id, Frame, Metadata};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::PI;
use std::time::{Duration, Instant};

const EPS_COS: f64 = 1e-6;
const MIN_ALPHA: f64 = 1e-4;
const EPS_RAY_MIN: f64 = 1e-7;
const EPS_RAY_REL: f64 = 1e-9;
const MAX_FRAME_PIXELS: usize = 262_144;
const MAX_FRAME_CHANNELS: usize = 32;
const MAX_FRAME_ELEMENTS: usize = 1_048_576;
const INV_PI: f64 = 1.0 / PI;
const FOUR_PI: f64 = 4.0 * PI;
const INV_FOUR_PI: f64 = 1.0 / FOUR_PI;
const MAX_BVH_LEAF_SIZE: usize = 4;
const MAX_BVH_STACK: usize = 64;

// ---------------------------------------------------------------------------
// Minimal portable f64 math
// ---------------------------------------------------------------------------

#[derive(Debug, Copy, Clone, Default, PartialEq)]
struct Vec3 {
    x: f64,
    y: f64,
    z: f64,
}

impl Vec3 {
    const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    const ONE: Self = Self {
        x: 1.0,
        y: 1.0,
        z: 1.0,
    };

    #[inline]
    fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    fn from_array(a: [f64; 3]) -> Self {
        Self::new(a[0], a[1], a[2])
    }

    #[inline]
    fn to_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.x * rhs.x, self.y * rhs.y, self.z * rhs.z)
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }

    #[inline]
    fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    #[inline]
    fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }

    #[inline]
    fn length_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    fn length(self) -> f64 {
        self.length_sq().sqrt()
    }

    #[inline]
    fn normalize(self) -> Self {
        let len = self.length();
        if len > 0.0 && len.is_finite() {
            self.scale(1.0 / len)
        } else {
            Self::ZERO
        }
    }

    #[inline]
    fn min(self, rhs: Self) -> Self {
        Self::new(self.x.min(rhs.x), self.y.min(rhs.y), self.z.min(rhs.z))
    }

    #[inline]
    fn max(self, rhs: Self) -> Self {
        Self::new(self.x.max(rhs.x), self.y.max(rhs.y), self.z.max(rhs.z))
    }

    #[inline]
    fn lerp(self, rhs: Self, t: f64) -> Self {
        self.scale(1.0 - t).add(rhs.scale(t))
    }

    #[inline]
    fn luminance(self) -> f64 {
        0.2126 * self.x + 0.7152 * self.y + 0.0722 * self.z
    }

    #[inline]
    fn max_component(self) -> f64 {
        self.x.max(self.y).max(self.z)
    }

    #[inline]
    fn abs_max(self) -> f64 {
        self.x.abs().max(self.y.abs()).max(self.z.abs())
    }

    #[inline]
    fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    #[inline]
    fn is_zero(self) -> bool {
        self.x == 0.0 && self.y == 0.0 && self.z == 0.0
    }

    #[inline]
    fn axis(self, i: usize) -> f64 {
        match i {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }
}

/// Column-major 4x4 homogeneous transform matrix.
/// Translation resides in indices `12`, `13`, `14`.
#[derive(Debug, Copy, Clone)]
struct Mat4([f64; 16]);

impl Mat4 {
    #[inline]
    fn get(&self, col: usize, row: usize) -> f64 {
        self.0[col * 4 + row]
    }

    #[inline]
    fn transform_point(&self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.0[0] * p.x + self.0[4] * p.y + self.0[8] * p.z + self.0[12],
            self.0[1] * p.x + self.0[5] * p.y + self.0[9] * p.z + self.0[13],
            self.0[2] * p.x + self.0[6] * p.y + self.0[10] * p.z + self.0[14],
        )
    }

    #[inline]
    fn transform_dir(&self, d: Vec3) -> Vec3 {
        Vec3::new(
            self.0[0] * d.x + self.0[4] * d.y + self.0[8] * d.z,
            self.0[1] * d.x + self.0[5] * d.y + self.0[9] * d.z,
            self.0[2] * d.x + self.0[6] * d.y + self.0[10] * d.z,
        )
    }

    /// Transform a normal using the transpose of this matrix (pass `world_to_local`
    /// to obtain the inverse-transpose normal transform).
    #[inline]
    fn transform_normal_transposed(&self, n: Vec3) -> Vec3 {
        Vec3::new(
            self.0[0] * n.x + self.0[1] * n.y + self.0[2] * n.z,
            self.0[4] * n.x + self.0[5] * n.y + self.0[6] * n.z,
            self.0[8] * n.x + self.0[9] * n.y + self.0[10] * n.z,
        )
    }

    fn inverse(&self, label: &str) -> Result<Self, String> {
        let m = &self.0;
        let mut inv = [0.0_f64; 16];

        inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15]
            + m[9] * m[7] * m[14]
            + m[13] * m[6] * m[11]
            - m[13] * m[7] * m[10];
        inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15]
            - m[8] * m[7] * m[14]
            - m[12] * m[6] * m[11]
            + m[12] * m[7] * m[10];
        inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15]
            + m[8] * m[7] * m[13]
            + m[12] * m[5] * m[11]
            - m[12] * m[7] * m[9];
        inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14]
            - m[8] * m[6] * m[13]
            - m[12] * m[5] * m[10]
            + m[12] * m[6] * m[9];

        inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15]
            - m[9] * m[3] * m[14]
            - m[13] * m[2] * m[11]
            + m[13] * m[3] * m[10];
        inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15]
            + m[8] * m[3] * m[14]
            + m[12] * m[2] * m[11]
            - m[12] * m[3] * m[10];
        inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15]
            - m[8] * m[3] * m[13]
            - m[12] * m[1] * m[11]
            + m[12] * m[3] * m[9];
        inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14]
            + m[8] * m[2] * m[13]
            + m[12] * m[1] * m[10]
            - m[12] * m[2] * m[9];

        inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15]
            + m[5] * m[3] * m[14]
            + m[13] * m[2] * m[7]
            - m[13] * m[3] * m[6];
        inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15]
            - m[4] * m[3] * m[14]
            - m[12] * m[2] * m[7]
            + m[12] * m[3] * m[6];
        inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15]
            + m[4] * m[3] * m[13]
            + m[12] * m[1] * m[7]
            - m[12] * m[3] * m[5];
        inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14]
            - m[4] * m[2] * m[13]
            - m[12] * m[1] * m[6]
            + m[12] * m[2] * m[5];

        inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11]
            - m[5] * m[3] * m[10]
            - m[9] * m[2] * m[7]
            + m[9] * m[3] * m[6];
        inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11]
            + m[4] * m[3] * m[10]
            + m[8] * m[2] * m[7]
            - m[8] * m[3] * m[6];
        inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11]
            - m[4] * m[3] * m[9]
            - m[8] * m[1] * m[7]
            + m[8] * m[3] * m[5];
        inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10]
            + m[4] * m[2] * m[9]
            + m[8] * m[1] * m[6]
            - m[8] * m[2] * m[5];

        let det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
        let is_affine = m[3] == 0.0 && m[7] == 0.0 && m[11] == 0.0;
        let det_scale = if is_affine {
            let c0 = Vec3::new(m[0], m[1], m[2]).length();
            let c1 = Vec3::new(m[4], m[5], m[6]).length();
            let c2 = Vec3::new(m[8], m[9], m[10]).length();
            c0 * c1 * c2 * m[15].abs()
        } else {
            let c0 = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2] + m[3] * m[3]).sqrt();
            let c1 = (m[4] * m[4] + m[5] * m[5] + m[6] * m[6] + m[7] * m[7]).sqrt();
            let c2 = (m[8] * m[8] + m[9] * m[9] + m[10] * m[10] + m[11] * m[11]).sqrt();
            let c3 = (m[12] * m[12] + m[13] * m[13] + m[14] * m[14] + m[15] * m[15]).sqrt();
            c0 * c1 * c2 * c3
        };
        if !det.is_finite()
            || !det_scale.is_finite()
            || det_scale == 0.0
            || det.abs() <= 1e-12 * det_scale
        {
            return Err(format!("singular or non-invertible transform in {label}"));
        }
        let inv_det = 1.0 / det;
        for v in &mut inv {
            *v *= inv_det;
            if !v.is_finite() {
                return Err(format!("non-finite inverse transform in {label}"));
            }
        }
        Ok(Self(inv))
    }

    fn basis_columns(&self) -> (Vec3, Vec3, Vec3) {
        (
            Vec3::new(self.get(0, 0), self.get(0, 1), self.get(0, 2)),
            Vec3::new(self.get(1, 0), self.get(1, 1), self.get(1, 2)),
            Vec3::new(self.get(2, 0), self.get(2, 1), self.get(2, 2)),
        )
    }
}

/// Branchless orthonormal basis (Duff et al. 2017).
#[derive(Debug, Copy, Clone)]
struct OrthonormalBasis {
    tangent: Vec3,
    bitangent: Vec3,
    normal: Vec3,
}

impl OrthonormalBasis {
    fn from_normal(n: Vec3) -> Self {
        let sign = if n.z >= 0.0 { 1.0 } else { -1.0 };
        let a = -1.0 / (sign + n.z);
        let b = n.x * n.y * a;
        let tangent = Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
        let bitangent = Vec3::new(b, sign + n.y * n.y * a, -n.y);
        Self {
            tangent,
            bitangent,
            normal: n,
        }
    }

    #[inline]
    fn to_world(self, v: Vec3) -> Vec3 {
        self.tangent
            .scale(v.x)
            .add(self.bitangent.scale(v.y))
            .add(self.normal.scale(v.z))
    }

    #[inline]
    fn to_local(self, v: Vec3) -> Vec3 {
        Vec3::new(
            v.dot(self.tangent),
            v.dot(self.bitangent),
            v.dot(self.normal),
        )
    }
}

// ---------------------------------------------------------------------------
// Deterministic RNG (SplitMix64)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn from_pixel(job_seed: u64, frame: i32, x: u32, y: u32, sample: u32) -> Self {
        let mut h = job_seed;
        h = mix64(h ^ (frame as i64 as u64).wrapping_mul(0x9e3779b97f4a7c15));
        h = mix64(h ^ u64::from(x).wrapping_mul(0xbf58476d1ce4e5b9));
        h = mix64(h ^ u64::from(y).wrapping_mul(0x94d049bb133111eb));
        h = mix64(h ^ u64::from(sample).wrapping_mul(0xd6e8feb86659fd93));
        Self::new(h)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        mix64(self.state)
    }

    /// Uniform f64 in `[0, 1)`.
    #[inline]
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[inline]
fn ray_epsilon(p: Vec3) -> f64 {
    (p.abs_max() * EPS_RAY_REL).max(EPS_RAY_MIN)
}

#[inline]
fn offset_origin(p: Vec3, n: Vec3) -> Vec3 {
    p.add(n.scale(ray_epsilon(p)))
}

#[inline]
fn check_deadline(deadline: Option<Instant>) -> Result<(), String> {
    if let Some(d) = deadline {
        if Instant::now() >= d {
            return Err("render exceeded job budget timeout_ms".into());
        }
    }
    Ok(())
}

#[inline]
fn power_heuristic(pdf_a: f64, pdf_b: f64) -> f64 {
    let a2 = pdf_a * pdf_a;
    let b2 = pdf_b * pdf_b;
    let denom = a2 + b2;
    if denom <= 0.0 || !denom.is_finite() {
        0.0
    } else {
        a2 / denom
    }
}

// ---------------------------------------------------------------------------
// Public asset & result types
// ---------------------------------------------------------------------------

/// In-memory triangle mesh payload corresponding to a [`crate::renderer::MeshAsset`].
#[derive(Debug, Clone, PartialEq)]
pub struct TriangleMeshData {
    pub id: String,
    pub positions: Vec<[f64; 3]>,
    pub indices: Vec<[u32; 3]>,
}

/// Equirectangular `scene_linear` environment map corresponding to a
/// [`crate::renderer::LightKind::Environment`] resource.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvironmentMap {
    pub resource_id: String,
    pub width: u32,
    pub height: u32,
    pub radiance: Vec<[f64; 3]>,
}

/// In-memory geometry and environment payloads supplied to [`render_job`].
#[derive(Debug, Clone, Default)]
pub struct RenderAssets {
    pub meshes: Vec<TriangleMeshData>,
    pub environments: Vec<EnvironmentMap>,
}

/// Execution telemetry recorded during a CPU reference render.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderStats {
    pub width: usize,
    pub height: usize,
    pub samples_per_pixel: u32,
    pub max_path_depth: u32,
    pub primary_rays: u64,
    pub shadow_rays: u64,
    pub indirect_rays: u64,
    pub bvh_node_count: usize,
    pub elapsed_ms: u64,
}

/// Output produced by [`render_job`].
#[derive(Debug, Clone)]
pub struct RenderOutput {
    pub frame: Frame,
    pub receipt: RenderReceipt,
    pub stats: RenderStats,
}

/// Output of analytic / numerical BSDF evaluation used by energy-conservation checks.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct BsdfEval {
    pub f: [f64; 3],
    pub pdf: f64,
}

/// Evaluates the renderer's Lambert or GGX metallic-roughness BSDF in local tangent
/// space (`normal = (0, 0, 1)`). Returns zero value and PDF when `wo.z <= 0` or `wi.z <= 0`.
pub fn evaluate_bsdf(model: &MaterialModel, wo: [f64; 3], wi: [f64; 3]) -> BsdfEval {
    let wo_v = Vec3::from_array(wo).normalize();
    let wi_v = Vec3::from_array(wi).normalize();
    let (f_diff, f_spec, pdf) = bsdf_eval_pdf(model, wo_v, wi_v);
    BsdfEval {
        f: f_diff.add(f_spec).to_array(),
        pdf,
    }
}

/// Computes an unbiased Monte Carlo estimate of the directional-hemispherical
/// reflectance (albedo) of `model` for a given view cosine `cos_theta` in `(0, 1]`
/// using a deterministic seed. Useful for furnace / energy-conservation tests.
pub fn estimate_directional_albedo(
    model: &MaterialModel,
    cos_theta: f64,
    samples: u32,
    seed: u64,
) -> [f64; 3] {
    let n_dot_v = cos_theta.clamp(EPS_COS, 1.0);
    let sin_theta = (1.0 - n_dot_v * n_dot_v).max(0.0).sqrt();
    let wo = Vec3::new(sin_theta, 0.0, n_dot_v);
    let mut rng = Rng::new(seed);
    let mut sum = Vec3::ZERO;
    for _ in 0..samples {
        if let Some(s) = bsdf_sample(model, wo, &mut rng) {
            if s.pdf > 0.0 && s.wi.z > 0.0 {
                let w = s.f_total().scale(s.wi.z / s.pdf);
                if w.is_finite() {
                    sum = sum.add(w);
                }
            }
        }
    }
    if samples == 0 {
        [0.0; 3]
    } else {
        sum.scale(1.0 / f64::from(samples)).to_array()
    }
}

// ---------------------------------------------------------------------------
// BSDF: Lambert & GGX metallic-roughness (Heitz VNDF)
// ---------------------------------------------------------------------------

struct BsdfSample {
    wi: Vec3,
    f_diff: Vec3,
    f_spec: Vec3,
    pdf: f64,
}

impl BsdfSample {
    #[inline]
    fn f_total(&self) -> Vec3 {
        self.f_diff.add(self.f_spec)
    }
}

#[inline]
fn fresnel_schlick(cos_theta: f64, f0: Vec3) -> Vec3 {
    let c = (1.0 - cos_theta.clamp(0.0, 1.0)).powi(5);
    f0.add(Vec3::ONE.sub(f0).scale(c))
}

#[inline]
fn dielectric_f0(ior: f64) -> f64 {
    let r = (ior - 1.0) / (ior + 1.0);
    r * r
}

#[inline]
fn ggx_d(n_dot_h: f64, alpha: f64) -> f64 {
    let a2 = alpha * alpha;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    a2 / (PI * denom * denom).max(1e-30)
}

#[inline]
fn ggx_g1(n_dot_x: f64, alpha: f64) -> f64 {
    let n_dot_x = n_dot_x.max(EPS_COS);
    let a2 = alpha * alpha;
    let denom = n_dot_x + (a2 + (1.0 - a2) * n_dot_x * n_dot_x).sqrt();
    (2.0 * n_dot_x) / denom.max(1e-30)
}

#[inline]
fn sample_cosine_hemisphere(u1: f64, u2: f64) -> Vec3 {
    let r = u1.clamp(0.0, 1.0).sqrt();
    let phi = 2.0 * PI * u2;
    let x = r * phi.cos();
    let y = r * phi.sin();
    let z = (1.0 - x * x - y * y).max(0.0).sqrt();
    Vec3::new(x, y, z)
}

/// Heitz (2018) Sampling the GGX Distribution of Visible Normals (isotropic).
fn sample_ggx_vndf(wo: Vec3, alpha: f64, u1: f64, u2: f64) -> Vec3 {
    let vh = Vec3::new(alpha * wo.x, alpha * wo.y, wo.z).normalize();
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = if lensq > 0.0 {
        Vec3::new(-vh.y, vh.x, 0.0).scale(1.0 / lensq.sqrt())
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let t2 = vh.cross(t1);

    let r = u1.clamp(0.0, 1.0).sqrt();
    let phi = 2.0 * PI * u2;
    let p1 = r * phi.cos();
    let mut p2 = r * phi.sin();
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * p2;

    let nh = t1
        .scale(p1)
        .add(t2.scale(p2))
        .add(vh.scale((1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt()));
    Vec3::new(alpha * nh.x, alpha * nh.y, nh.z.max(0.0)).normalize()
}

fn ggx_params(base_color: [f64; 3], metallic: f64, roughness: f64, ior: f64) -> (Vec3, Vec3, f64) {
    let base = Vec3::from_array(base_color);
    let m = metallic.clamp(0.0, 1.0);
    let r = roughness.clamp(0.0, 1.0);
    let alpha = (r * r).max(MIN_ALPHA);
    let f0_d = dielectric_f0(ior.max(1.0));
    let f0 = Vec3::new(f0_d, f0_d, f0_d).lerp(base, m);
    let diffuse_color = base.scale(1.0 - m);
    (diffuse_color, f0, alpha)
}

fn specular_pick_prob(diffuse_color: Vec3, f0: Vec3, n_dot_v: f64) -> f64 {
    let diff_w = diffuse_color.luminance();
    let spec_w = fresnel_schlick(n_dot_v, f0).luminance();
    let total = diff_w + spec_w;
    if diff_w <= 1e-12 {
        1.0
    } else if total <= 1e-12 {
        0.5
    } else {
        (spec_w / total).clamp(0.05, 0.95)
    }
}

fn bsdf_eval_pdf(model: &MaterialModel, wo: Vec3, wi: Vec3) -> (Vec3, Vec3, f64) {
    if wo.z <= 0.0 || wi.z <= 0.0 {
        return (Vec3::ZERO, Vec3::ZERO, 0.0);
    }
    match *model {
        MaterialModel::Lambert { albedo } => {
            let f_diff = Vec3::from_array(albedo).scale(INV_PI);
            let pdf = wi.z * INV_PI;
            (f_diff, Vec3::ZERO, pdf)
        }
        MaterialModel::GgxMetallicRoughness {
            base_color,
            metallic,
            roughness,
            ior,
        } => {
            let (diffuse_color, f0, alpha) = ggx_params(base_color, metallic, roughness, ior);
            let n_dot_v = wo.z.max(EPS_COS);
            let n_dot_l = wi.z.max(EPS_COS);
            let h = wo.add(wi).normalize();
            if h.z <= 0.0 || h.is_zero() {
                return (Vec3::ZERO, Vec3::ZERO, 0.0);
            }
            let n_dot_h = h.z.clamp(EPS_COS, 1.0);
            let v_dot_h = wo.dot(h).clamp(EPS_COS, 1.0);

            let d = ggx_d(n_dot_h, alpha);
            let g1_v = ggx_g1(n_dot_v, alpha);
            let g1_l = ggx_g1(n_dot_l, alpha);
            let f_h = fresnel_schlick(v_dot_h, f0);
            let f_spec = f_h.scale((d * g1_v * g1_l) / (4.0 * n_dot_v * n_dot_l).max(1e-30));

            // Fresnel-attenuated diffuse preserves energy across all view angles and roughnesses.
            let f_v = fresnel_schlick(n_dot_v, f0);
            let f_l = fresnel_schlick(n_dot_l, f0);
            let kd = Vec3::ONE.sub(f_v.max(f_l)).max(Vec3::ZERO);
            let f_diff = diffuse_color.mul(kd).scale(INV_PI);

            let p_spec = specular_pick_prob(diffuse_color, f0, n_dot_v);
            let pdf_spec = (d * g1_v) / (4.0 * n_dot_v).max(1e-30);
            let pdf_diff = wi.z * INV_PI;
            let pdf = p_spec * pdf_spec + (1.0 - p_spec) * pdf_diff;
            if f_diff.is_finite() && f_spec.is_finite() && pdf.is_finite() {
                (f_diff, f_spec, pdf)
            } else {
                (Vec3::ZERO, Vec3::ZERO, 0.0)
            }
        }
    }
}

fn bsdf_sample(model: &MaterialModel, wo: Vec3, rng: &mut Rng) -> Option<BsdfSample> {
    if wo.z <= 0.0 {
        return None;
    }
    match *model {
        MaterialModel::Lambert { albedo } => {
            let wi = sample_cosine_hemisphere(rng.next_f64(), rng.next_f64());
            if wi.z <= 0.0 {
                return None;
            }
            let f_diff = Vec3::from_array(albedo).scale(INV_PI);
            let pdf = wi.z * INV_PI;
            Some(BsdfSample {
                wi,
                f_diff,
                f_spec: Vec3::ZERO,
                pdf,
            })
        }
        MaterialModel::GgxMetallicRoughness {
            base_color,
            metallic,
            roughness,
            ior,
        } => {
            let (diffuse_color, f0, alpha) = ggx_params(base_color, metallic, roughness, ior);
            let n_dot_v = wo.z.max(EPS_COS);
            let p_spec = specular_pick_prob(diffuse_color, f0, n_dot_v);
            let pick_spec = rng.next_f64() < p_spec;
            let wi = if pick_spec {
                let h = sample_ggx_vndf(wo, alpha, rng.next_f64(), rng.next_f64());
                let v_dot_h = wo.dot(h);
                if v_dot_h <= 0.0 {
                    return None;
                }
                h.scale(2.0 * v_dot_h).sub(wo).normalize()
            } else {
                sample_cosine_hemisphere(rng.next_f64(), rng.next_f64())
            };
            if wi.z <= 0.0 {
                return None;
            }
            let (f_diff, f_spec, pdf) = bsdf_eval_pdf(model, wo, wi);
            if pdf <= 0.0 || !f_diff.is_finite() || !f_spec.is_finite() || !pdf.is_finite() {
                return None;
            }
            Some(BsdfSample {
                wi,
                f_diff,
                f_spec,
                pdf,
            })
        }
    }
}

fn material_base_albedo(model: &MaterialModel) -> Vec3 {
    match *model {
        MaterialModel::Lambert { albedo } => Vec3::from_array(albedo),
        MaterialModel::GgxMetallicRoughness { base_color, .. } => Vec3::from_array(base_color),
    }
}

// ---------------------------------------------------------------------------
// Ray, AABB, BVH (BLAS & TLAS)
// ---------------------------------------------------------------------------

#[derive(Debug, Copy, Clone)]
struct Ray {
    origin: Vec3,
    dir: Vec3,
}

#[derive(Debug, Copy, Clone)]
struct Aabb {
    min: Vec3,
    max: Vec3,
}

impl Aabb {
    fn empty() -> Self {
        Self {
            min: Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
            max: Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
        }
    }

    fn expand_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    fn expand_aabb(&mut self, other: Aabb) {
        self.min = self.min.min(other.min);
        self.max = self.max.max(other.max);
    }

    fn centroid(&self) -> Vec3 {
        self.min.add(self.max).scale(0.5)
    }

    fn longest_axis(&self) -> usize {
        let ext = self.max.sub(self.min);
        if ext.y > ext.x && ext.y >= ext.z {
            1
        } else if ext.z > ext.x && ext.z > ext.y {
            2
        } else {
            0
        }
    }

    fn intersect(&self, ray: Ray, t_min: f64, t_max: f64) -> bool {
        let mut t0 = t_min;
        let mut t1 = t_max;
        for axis in 0..3 {
            let dir = ray.dir.axis(axis);
            let orig = ray.origin.axis(axis);
            let bmin = self.min.axis(axis);
            let bmax = self.max.axis(axis);
            if dir.abs() < 1e-30 {
                if orig < bmin || orig > bmax {
                    return false;
                }
            } else {
                let inv_d = 1.0 / dir;
                let mut near = (bmin - orig) * inv_d;
                let mut far = (bmax - orig) * inv_d;
                if near > far {
                    std::mem::swap(&mut near, &mut far);
                }
                t0 = t0.max(near);
                t1 = t1.min(far);
                if t0 > t1 {
                    return false;
                }
            }
        }
        true
    }

    fn transform(&self, m: &Mat4) -> Self {
        let mut out = Self::empty();
        for xi in 0..2 {
            for yi in 0..2 {
                for zi in 0..2 {
                    let p = Vec3::new(
                        if xi == 0 { self.min.x } else { self.max.x },
                        if yi == 0 { self.min.y } else { self.max.y },
                        if zi == 0 { self.min.z } else { self.max.z },
                    );
                    out.expand_point(m.transform_point(p));
                }
            }
        }
        out
    }
}

#[derive(Debug, Copy, Clone)]
struct BvhNode {
    bounds: Aabb,
    /// Left child index for interior nodes; start index into primitive list for leaves.
    left_or_first: usize,
    /// `0` denotes an interior node (right child is `left_or_first + 1`); `> 0` is leaf primitive count.
    count: usize,
}

#[derive(Debug, Clone)]
struct Bvh {
    nodes: Vec<BvhNode>,
    prim_indices: Vec<usize>,
}

impl Bvh {
    fn build(bounds: &[Aabb]) -> Self {
        let mut prim_indices: Vec<usize> = (0..bounds.len()).collect();
        let mut nodes = Vec::with_capacity(bounds.len().saturating_mul(2).max(1));
        if !bounds.is_empty() {
            nodes.push(BvhNode {
                bounds: Aabb::empty(),
                left_or_first: 0,
                count: 0,
            });
            Self::build_node(&mut nodes, &mut prim_indices, bounds, 0, 0, bounds.len());
        }
        Self {
            nodes,
            prim_indices,
        }
    }

    fn build_node(
        nodes: &mut Vec<BvhNode>,
        prim_indices: &mut [usize],
        bounds: &[Aabb],
        node_idx: usize,
        start: usize,
        end: usize,
    ) {
        let mut node_bounds = Aabb::empty();
        let mut centroid_bounds = Aabb::empty();
        for &idx in &prim_indices[start..end] {
            node_bounds.expand_aabb(bounds[idx]);
            centroid_bounds.expand_point(bounds[idx].centroid());
        }
        nodes[node_idx].bounds = node_bounds;

        let count = end - start;
        if count <= MAX_BVH_LEAF_SIZE {
            nodes[node_idx].left_or_first = start;
            nodes[node_idx].count = count;
            return;
        }

        let axis = centroid_bounds.longest_axis();
        let split_pos = centroid_bounds.centroid().axis(axis);
        let mut mid = start;
        for i in start..end {
            if bounds[prim_indices[i]].centroid().axis(axis) < split_pos {
                prim_indices.swap(i, mid);
                mid += 1;
            }
        }
        if mid == start || mid == end {
            prim_indices[start..end].sort_by(|&a, &b| {
                bounds[a]
                    .centroid()
                    .axis(axis)
                    .total_cmp(&bounds[b].centroid().axis(axis))
            });
            mid = start + count / 2;
        }

        let left_idx = nodes.len();
        nodes.push(BvhNode {
            bounds: Aabb::empty(),
            left_or_first: 0,
            count: 0,
        });
        nodes.push(BvhNode {
            bounds: Aabb::empty(),
            left_or_first: 0,
            count: 0,
        });
        nodes[node_idx].left_or_first = left_idx;
        nodes[node_idx].count = 0;

        Self::build_node(nodes, prim_indices, bounds, left_idx, start, mid);
        Self::build_node(nodes, prim_indices, bounds, left_idx + 1, mid, end);
    }

    fn traverse<F>(&self, ray: Ray, t_min: f64, mut t_max: f64, mut on_prim: F)
    where
        F: FnMut(usize, &mut f64),
    {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [0usize; MAX_BVH_STACK];
        let mut sp = 1usize;
        let mut overflow: Option<Vec<usize>> = None;
        while let Some(node_idx) = if let Some(ref mut ov) = overflow {
            ov.pop()
        } else if sp > 0 {
            sp -= 1;
            Some(stack[sp])
        } else {
            None
        } {
            let node = &self.nodes[node_idx];
            if !node.bounds.intersect(ray, t_min, t_max) {
                continue;
            }
            if node.count > 0 {
                for &prim_idx in
                    &self.prim_indices[node.left_or_first..node.left_or_first + node.count]
                {
                    on_prim(prim_idx, &mut t_max);
                }
            } else if let Some(ref mut ov) = overflow {
                ov.push(node.left_or_first);
                ov.push(node.left_or_first + 1);
            } else if sp + 2 <= MAX_BVH_STACK {
                stack[sp] = node.left_or_first;
                stack[sp + 1] = node.left_or_first + 1;
                sp += 2;
            } else {
                let mut ov = Vec::with_capacity(sp + 16);
                ov.extend_from_slice(&stack[..sp]);
                ov.push(node.left_or_first);
                ov.push(node.left_or_first + 1);
                overflow = Some(ov);
            }
        }
    }

    fn traverse_any<F>(&self, ray: Ray, t_min: f64, t_max: f64, mut on_prim: F) -> bool
    where
        F: FnMut(usize) -> bool,
    {
        if self.nodes.is_empty() {
            return false;
        }
        let mut stack = [0usize; MAX_BVH_STACK];
        let mut sp = 1usize;
        let mut overflow: Option<Vec<usize>> = None;
        while let Some(node_idx) = if let Some(ref mut ov) = overflow {
            ov.pop()
        } else if sp > 0 {
            sp -= 1;
            Some(stack[sp])
        } else {
            None
        } {
            let node = &self.nodes[node_idx];
            if !node.bounds.intersect(ray, t_min, t_max) {
                continue;
            }
            if node.count > 0 {
                for &prim_idx in
                    &self.prim_indices[node.left_or_first..node.left_or_first + node.count]
                {
                    if on_prim(prim_idx) {
                        return true;
                    }
                }
            } else if let Some(ref mut ov) = overflow {
                ov.push(node.left_or_first);
                ov.push(node.left_or_first + 1);
            } else if sp + 2 <= MAX_BVH_STACK {
                stack[sp] = node.left_or_first;
                stack[sp + 1] = node.left_or_first + 1;
                sp += 2;
            } else {
                let mut ov = Vec::with_capacity(sp + 16);
                ov.extend_from_slice(&stack[..sp]);
                ov.push(node.left_or_first);
                ov.push(node.left_or_first + 1);
                overflow = Some(ov);
            }
        }
        false
    }
}

struct PreparedMesh {
    positions: Vec<Vec3>,
    indices: Vec<[u32; 3]>,
    bvh: Bvh,
    local_bounds: Aabb,
}

impl PreparedMesh {
    fn from_data(data: &TriangleMeshData) -> Result<Self, String> {
        if data.positions.is_empty() || data.indices.is_empty() {
            return Err(format!("mesh {} must have non-empty geometry", data.id));
        }
        let mut positions = Vec::with_capacity(data.positions.len());
        for p in &data.positions {
            let v = Vec3::from_array(*p);
            if !v.is_finite() {
                return Err(format!(
                    "mesh {} contains non-finite vertex position",
                    data.id
                ));
            }
            positions.push(v);
        }
        let mut tri_bounds = Vec::with_capacity(data.indices.len());
        let mut local_bounds = Aabb::empty();
        for tri in &data.indices {
            let i0 = tri[0] as usize;
            let i1 = tri[1] as usize;
            let i2 = tri[2] as usize;
            if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
                return Err(format!(
                    "mesh {} contains out-of-bounds triangle index",
                    data.id
                ));
            }
            let mut b = Aabb::empty();
            b.expand_point(positions[i0]);
            b.expand_point(positions[i1]);
            b.expand_point(positions[i2]);
            local_bounds.expand_aabb(b);
            tri_bounds.push(b);
        }
        let bvh = Bvh::build(&tri_bounds);
        Ok(Self {
            positions,
            indices: data.indices.clone(),
            bvh,
            local_bounds,
        })
    }

    #[inline]
    fn intersect_triangle(
        &self,
        tri_idx: usize,
        ray: Ray,
        t_min: f64,
        t_max: f64,
    ) -> Option<(f64, Vec3)> {
        let tri = self.indices[tri_idx];
        let v0 = self.positions[tri[0] as usize];
        let v1 = self.positions[tri[1] as usize];
        let v2 = self.positions[tri[2] as usize];
        let e1 = v1.sub(v0);
        let e2 = v2.sub(v0);
        let h = ray.dir.cross(e2);
        let a = e1.dot(h);
        let scale = e1.length() * e2.length() * ray.dir.length();
        if !scale.is_finite() || scale == 0.0 || a.abs() <= 1e-12 * scale {
            return None;
        }
        let f = 1.0 / a;
        let s = ray.origin.sub(v0);
        let u = f * s.dot(h);
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = s.cross(e1);
        let v = f * ray.dir.dot(q);
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = f * e2.dot(q);
        if t <= t_min || t >= t_max {
            return None;
        }
        let normal = e1.cross(e2).normalize();
        if normal.is_zero() {
            return None;
        }
        Some((t, normal))
    }
}

struct PreparedInstance {
    object_id: u32,
    mesh_idx: usize,
    material_idx: usize,
    local_to_world: Mat4,
    world_to_local: Mat4,
    emissive_light_indices: Vec<usize>,
}

struct PreparedAreaLight {
    light_idx: usize,
    local_to_world: Mat4,
    world_to_local: Mat4,
    width: f64,
    height: f64,
    area: f64,
    normal: Vec3,
    emission: Vec3,
}

struct PreparedEnvMap {
    width: u32,
    height: u32,
    radiance: Vec<Vec3>,
    rotation_rad: f64,
    scale: Vec3,
}

impl PreparedEnvMap {
    fn sample_dir(&self, dir: Vec3) -> Vec3 {
        let d = dir.normalize();
        let theta = d.y.clamp(-1.0, 1.0).acos();
        let mut phi = d.z.atan2(d.x) + self.rotation_rad;
        if phi < 0.0 {
            phi += 2.0 * PI;
        }
        let u = (phi / (2.0 * PI)).rem_euclid(1.0);
        let v = (theta / PI).clamp(0.0, 1.0);
        let x = ((u * f64::from(self.width)) as u32).min(self.width - 1);
        let y = ((v * f64::from(self.height)) as u32).min(self.height - 1);
        let idx = (y * self.width + x) as usize;
        self.radiance[idx].mul(self.scale)
    }
}

struct PreparedEmissiveLight {
    instance_idx: usize,
    emission: Vec3,
    total_area: f64,
    cdf: Vec<f64>,
}

enum PreparedLight {
    Area(Box<PreparedAreaLight>),
    Environment(PreparedEnvMap),
    Emissive(PreparedEmissiveLight),
}

struct SurfaceHit {
    t: f64,
    pos: Vec3,
    normal: Vec3,
    instance_idx: usize,
    area_light_idx: Option<usize>,
}

struct PreparedScene {
    meshes: Vec<PreparedMesh>,
    materials: Vec<(MaterialModel, Vec3)>,
    instances: Vec<PreparedInstance>,
    tlas: Bvh,
    lights: Vec<PreparedLight>,
    env_light_indices: Vec<usize>,
    area_light_indices: Vec<usize>,
    bvh_node_count: usize,
}

impl PreparedScene {
    fn build(
        job: &RenderJob,
        assets: &RenderAssets,
        deadline: Option<Instant>,
    ) -> Result<Self, String> {
        let scene = &job.scene;
        check_deadline(deadline)?;

        let mut mesh_payload_map: HashMap<&str, &TriangleMeshData> = HashMap::new();
        for m in &assets.meshes {
            if mesh_payload_map.insert(m.id.as_str(), m).is_some() {
                return Err(format!("duplicate mesh payload id: {}", m.id));
            }
        }
        let mut env_payload_map: HashMap<&str, &EnvironmentMap> = HashMap::new();
        for e in &assets.environments {
            if env_payload_map.insert(e.resource_id.as_str(), e).is_some() {
                return Err(format!(
                    "duplicate environment payload resource_id: {}",
                    e.resource_id
                ));
            }
        }

        let mut meshes = Vec::with_capacity(scene.meshes.len());
        let mut mesh_idx_map = HashMap::new();
        for asset in &scene.meshes {
            check_deadline(deadline)?;
            let payload = mesh_payload_map.get(asset.id.as_str()).ok_or_else(|| {
                format!("missing triangle geometry payload for mesh: {}", asset.id)
            })?;
            if payload.positions.len() as u64 != asset.vertex_count
                || payload.indices.len() as u64 != asset.triangle_count
            {
                return Err(format!(
                    "mesh payload topology mismatch for {}: expected ({}v, {}t), got ({}v, {}t)",
                    asset.id,
                    asset.vertex_count,
                    asset.triangle_count,
                    payload.positions.len(),
                    payload.indices.len()
                ));
            }
            let idx = meshes.len();
            meshes.push(PreparedMesh::from_data(payload)?);
            mesh_idx_map.insert(asset.id.as_str(), idx);
        }

        let mut materials = Vec::with_capacity(scene.materials.len());
        let mut mat_idx_map = HashMap::new();
        for mat in &scene.materials {
            let idx = materials.len();
            let emission = mat.emission.map(Vec3::from_array).unwrap_or(Vec3::ZERO);
            materials.push((mat.model.clone(), emission));
            mat_idx_map.insert(mat.id.as_str(), idx);
        }

        let mut instances = Vec::with_capacity(scene.instances.len());
        let mut inst_idx_map = HashMap::new();
        let mut inst_bounds = Vec::with_capacity(scene.instances.len());
        for (i, inst) in scene.instances.iter().enumerate() {
            check_deadline(deadline)?;
            let l2w = Mat4(inst.transform);
            let w2l = l2w.inverse(&format!("instance {}", inst.id))?;
            let mesh_idx = mesh_idx_map[inst.mesh_id.as_str()];
            let material_idx = mat_idx_map[inst.material_id.as_str()];
            let world_bounds = meshes[mesh_idx].local_bounds.transform(&l2w);
            inst_bounds.push(world_bounds);
            instances.push(PreparedInstance {
                object_id: (i + 1) as u32,
                mesh_idx,
                material_idx,
                local_to_world: l2w,
                world_to_local: w2l,
                emissive_light_indices: Vec::new(),
            });
            inst_idx_map.insert(inst.id.as_str(), i);
        }

        let tlas = Bvh::build(&inst_bounds);
        let mut bvh_node_count = tlas.nodes.len();
        for m in &meshes {
            bvh_node_count += m.bvh.nodes.len();
        }

        let mut lights = Vec::with_capacity(scene.lights.len());
        let mut env_light_indices = Vec::new();
        let mut area_light_indices = Vec::new();

        for light in &scene.lights {
            check_deadline(deadline)?;
            let emission = Vec3::from_array(light.color).scale(light.intensity);
            match &light.kind {
                LightKind::Area {
                    transform,
                    width,
                    height,
                } => {
                    let l2w = Mat4(*transform);
                    let w2l = l2w.inverse(&format!("area light {}", light.id))?;
                    let (cx, cy, _cz) = l2w.basis_columns();
                    let area = cx.cross(cy).length() * (*width) * (*height);
                    if !area.is_finite() || area <= 0.0 {
                        return Err(format!("degenerate area light: {}", light.id));
                    }
                    let normal = w2l
                        .transform_normal_transposed(Vec3::new(0.0, 0.0, 1.0))
                        .normalize();
                    if normal.is_zero() || !normal.is_finite() {
                        return Err(format!("degenerate area light normal: {}", light.id));
                    }
                    let light_idx = lights.len();
                    area_light_indices.push(light_idx);
                    lights.push(PreparedLight::Area(Box::new(PreparedAreaLight {
                        light_idx,
                        local_to_world: l2w,
                        world_to_local: w2l,
                        width: *width,
                        height: *height,
                        area,
                        normal,
                        emission,
                    })));
                }
                LightKind::Environment {
                    resource_id,
                    rotation_rad,
                    ..
                } => {
                    let env = env_payload_map
                        .get(resource_id.as_str())
                        .ok_or_else(|| format!("missing environment map payload: {resource_id}"))?;
                    let expected = (env.width as usize)
                        .checked_mul(env.height as usize)
                        .ok_or("environment map dimensions overflow")?;
                    if env.width == 0 || env.height == 0 || env.radiance.len() != expected {
                        return Err(format!(
                            "invalid environment map dimensions for {resource_id}"
                        ));
                    }
                    let mut radiance = Vec::with_capacity(expected);
                    for rgb in &env.radiance {
                        let c = Vec3::from_array(*rgb);
                        if !c.is_finite() || c.x < 0.0 || c.y < 0.0 || c.z < 0.0 {
                            return Err(format!(
                                "environment map {resource_id} contains invalid radiance"
                            ));
                        }
                        radiance.push(c);
                    }
                    let light_idx = lights.len();
                    env_light_indices.push(light_idx);
                    lights.push(PreparedLight::Environment(PreparedEnvMap {
                        width: env.width,
                        height: env.height,
                        radiance,
                        rotation_rad: *rotation_rad,
                        scale: emission,
                    }));
                }
                LightKind::Emissive { instance_id } => {
                    let inst_idx = inst_idx_map[instance_id.as_str()];
                    let inst = &instances[inst_idx];
                    let mesh = &meshes[inst.mesh_idx];
                    let mut cdf = Vec::with_capacity(mesh.indices.len());
                    let mut total_area = 0.0;
                    for tri in &mesh.indices {
                        let p0 = inst
                            .local_to_world
                            .transform_point(mesh.positions[tri[0] as usize]);
                        let p1 = inst
                            .local_to_world
                            .transform_point(mesh.positions[tri[1] as usize]);
                        let p2 = inst
                            .local_to_world
                            .transform_point(mesh.positions[tri[2] as usize]);
                        let a = 0.5 * p1.sub(p0).cross(p2.sub(p0)).length();
                        total_area += a;
                        cdf.push(total_area);
                    }
                    if total_area <= 0.0 || !total_area.is_finite() {
                        return Err(format!("emissive instance {instance_id} has zero area"));
                    }
                    let light_idx = lights.len();
                    instances[inst_idx].emissive_light_indices.push(light_idx);
                    lights.push(PreparedLight::Emissive(PreparedEmissiveLight {
                        instance_idx: inst_idx,
                        emission,
                        total_area,
                        cdf,
                    }));
                }
            }
        }

        Ok(Self {
            meshes,
            materials,
            instances,
            tlas,
            lights,
            env_light_indices,
            area_light_indices,
            bvh_node_count,
        })
    }

    fn intersect(&self, ray: Ray, t_min: f64, t_max_init: f64) -> Option<SurfaceHit> {
        let mut best_t = t_max_init;
        let mut best_hit: Option<SurfaceHit> = None;

        self.tlas
            .traverse(ray, t_min, best_t, |inst_idx, cur_t_max| {
                let inst = &self.instances[inst_idx];
                let local_ray = Ray {
                    origin: inst.world_to_local.transform_point(ray.origin),
                    dir: inst.world_to_local.transform_dir(ray.dir),
                };
                let mesh = &self.meshes[inst.mesh_idx];
                mesh.bvh
                    .traverse(local_ray, t_min, *cur_t_max, |tri_idx, local_t_max| {
                        if let Some((t, local_n)) =
                            mesh.intersect_triangle(tri_idx, local_ray, t_min, *local_t_max)
                        {
                            *local_t_max = t;
                            if t < best_t {
                                best_t = t;
                                let pos = ray.origin.add(ray.dir.scale(t));
                                let mut world_n = inst
                                    .world_to_local
                                    .transform_normal_transposed(local_n)
                                    .normalize();
                                if world_n.dot(ray.dir) > 0.0 {
                                    world_n = world_n.neg();
                                }
                                best_hit = Some(SurfaceHit {
                                    t,
                                    pos,
                                    normal: world_n,
                                    instance_idx: inst_idx,
                                    area_light_idx: None,
                                });
                            }
                        }
                    });
                *cur_t_max = best_t;
            });

        for &light_idx in &self.area_light_indices {
            if let PreparedLight::Area(area_light) = &self.lights[light_idx] {
                if let Some(t) = intersect_area_light(area_light, ray, t_min, best_t) {
                    best_t = t;
                    let pos = ray.origin.add(ray.dir.scale(t));
                    let n = if area_light.normal.dot(ray.dir) > 0.0 {
                        area_light.normal.neg()
                    } else {
                        area_light.normal
                    };
                    best_hit = Some(SurfaceHit {
                        t,
                        pos,
                        normal: n,
                        instance_idx: usize::MAX,
                        area_light_idx: Some(area_light.light_idx),
                    });
                }
            }
        }

        best_hit
    }

    fn occluded(&self, ray: Ray, t_max: f64) -> bool {
        if self.tlas.traverse_any(ray, 0.0, t_max, |inst_idx| {
            let inst = &self.instances[inst_idx];
            let local_ray = Ray {
                origin: inst.world_to_local.transform_point(ray.origin),
                dir: inst.world_to_local.transform_dir(ray.dir),
            };
            let mesh = &self.meshes[inst.mesh_idx];
            mesh.bvh.traverse_any(local_ray, 0.0, t_max, |tri_idx| {
                mesh.intersect_triangle(tri_idx, local_ray, 0.0, t_max)
                    .is_some()
            })
        }) {
            return true;
        }
        self.area_light_indices.iter().any(|&light_idx| {
            matches!(
                &self.lights[light_idx],
                PreparedLight::Area(area_light)
                    if intersect_area_light(area_light, ray, 0.0, t_max).is_some()
            )
        })
    }

    fn eval_environment(&self, dir: Vec3) -> Vec3 {
        let mut rad = Vec3::ZERO;
        for &idx in &self.env_light_indices {
            if let PreparedLight::Environment(env) = &self.lights[idx] {
                rad = rad.add(env.sample_dir(dir));
            }
        }
        rad
    }
}

fn intersect_area_light(
    light: &PreparedAreaLight,
    ray: Ray,
    t_min: f64,
    t_max: f64,
) -> Option<f64> {
    let local_o = light.world_to_local.transform_point(ray.origin);
    let local_d = light.world_to_local.transform_dir(ray.dir);
    if local_d.z.abs() < 1e-12 {
        return None;
    }
    let t = -local_o.z / local_d.z;
    if t <= t_min || t >= t_max {
        return None;
    }
    let hx = local_o.x + t * local_d.x;
    let hy = local_o.y + t * local_d.y;
    if hx.abs() <= 0.5 * light.width && hy.abs() <= 0.5 * light.height {
        Some(t)
    } else {
        None
    }
}

fn sample_uniform_sphere(u1: f64, u2: f64) -> Vec3 {
    let z = 1.0 - 2.0 * u1;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let phi = 2.0 * PI * u2;
    Vec3::new(r * phi.cos(), r * phi.sin(), z)
}

struct LightSample {
    wi: Vec3,
    dist: f64,
    emission: Vec3,
    pdf: f64,
}

fn sample_light(
    scene: &PreparedScene,
    light_idx: usize,
    hit_pos: Vec3,
    rng: &mut Rng,
) -> Option<LightSample> {
    match &scene.lights[light_idx] {
        PreparedLight::Area(area) => {
            let lx = (rng.next_f64() - 0.5) * area.width;
            let ly = (rng.next_f64() - 0.5) * area.height;
            let light_pos = area.local_to_world.transform_point(Vec3::new(lx, ly, 0.0));
            let to_light = light_pos.sub(hit_pos);
            let dist_sq = to_light.length_sq();
            if dist_sq <= 1e-12 {
                return None;
            }
            let dist = dist_sq.sqrt();
            let wi = to_light.scale(1.0 / dist);
            let cos_light = area.normal.dot(wi.neg());
            if cos_light <= EPS_COS {
                return None;
            }
            let pdf = dist_sq / (area.area * cos_light);
            if pdf <= 0.0 || !pdf.is_finite() {
                return None;
            }
            Some(LightSample {
                wi,
                dist,
                emission: area.emission,
                pdf,
            })
        }
        PreparedLight::Environment(env) => {
            let wi = sample_uniform_sphere(rng.next_f64(), rng.next_f64());
            let emission = env.sample_dir(wi);
            if emission.is_zero() {
                return None;
            }
            Some(LightSample {
                wi,
                dist: f64::INFINITY,
                emission,
                pdf: INV_FOUR_PI,
            })
        }
        PreparedLight::Emissive(em) => {
            let inst = &scene.instances[em.instance_idx];
            let mesh = &scene.meshes[inst.mesh_idx];
            let target = rng.next_f64() * em.total_area;
            let tri_idx = em
                .cdf
                .partition_point(|&a| a < target)
                .min(em.cdf.len() - 1);
            let tri = mesh.indices[tri_idx];
            let p0 = inst
                .local_to_world
                .transform_point(mesh.positions[tri[0] as usize]);
            let p1 = inst
                .local_to_world
                .transform_point(mesh.positions[tri[1] as usize]);
            let p2 = inst
                .local_to_world
                .transform_point(mesh.positions[tri[2] as usize]);
            let su = rng.next_f64().sqrt();
            let b0 = 1.0 - su;
            let b1 = rng.next_f64() * su;
            let b2 = 1.0 - b0 - b1;
            let light_pos = p0.scale(b0).add(p1.scale(b1)).add(p2.scale(b2));
            let tri_n = p1.sub(p0).cross(p2.sub(p0)).normalize();
            let to_light = light_pos.sub(hit_pos);
            let dist_sq = to_light.length_sq();
            if dist_sq <= 1e-12 {
                return None;
            }
            let dist = dist_sq.sqrt();
            let wi = to_light.scale(1.0 / dist);
            let cos_light = tri_n.dot(wi.neg()).abs();
            if cos_light <= EPS_COS {
                return None;
            }
            let pdf = dist_sq / (em.total_area * cos_light);
            if pdf <= 0.0 || !pdf.is_finite() {
                return None;
            }
            Some(LightSample {
                wi,
                dist,
                emission: em.emission,
                pdf,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Camera ray generation
// ---------------------------------------------------------------------------

fn generate_camera_ray(cam: &Camera, x: f64, y: f64) -> Ray {
    let dw = f64::from(cam.display_window[2] - cam.display_window[0]);
    let dh = f64::from(cam.display_window[3] - cam.display_window[1]);
    let u = (x - f64::from(cam.display_window[0])) / dw;
    let v = (y - f64::from(cam.display_window[1])) / dh;
    let ndc_x = u * 2.0 - 1.0;
    let ndc_y = 1.0 - v * 2.0;
    let aspect = dw / dh;
    let l2w = Mat4(cam.transform);

    match cam.projection {
        CameraProjection::Perspective => {
            let half_h = (cam.vertical_fov_deg.unwrap_or(45.0).to_radians() * 0.5).tan();
            let half_w = half_h * aspect;
            let local_dir = Vec3::new(ndc_x * half_w, ndc_y * half_h, -1.0).normalize();
            Ray {
                origin: l2w.transform_point(Vec3::ZERO),
                dir: l2w.transform_dir(local_dir).normalize(),
            }
        }
        CameraProjection::Orthographic => {
            let half_h = cam.ortho_height.unwrap_or(2.0) * 0.5;
            let half_w = half_h * aspect;
            let local_o = Vec3::new(ndc_x * half_w, ndc_y * half_h, 0.0);
            let local_d = Vec3::new(0.0, 0.0, -1.0);
            Ray {
                origin: l2w.transform_point(local_o),
                dir: l2w.transform_dir(local_d).normalize(),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Path integrator
// ---------------------------------------------------------------------------

#[derive(Default)]
struct SampleAovs {
    beauty: Vec3,
    albedo: Vec3,
    normal: Vec3,
    depth: f64,
    object_id: f64,
    emission: Vec3,
    direct_diffuse: Vec3,
    direct_specular: Vec3,
    indirect_diffuse: Vec3,
    indirect_specular: Vec3,
}

#[derive(Default)]
struct RayCounters {
    primary: u64,
    shadow: u64,
    indirect: u64,
}

fn accumulate_light_hit_aov(
    aovs: &mut SampleAovs,
    radiance: Vec3,
    throughput: Vec3,
    throughput_diff: Vec3,
    throughput_spec: Vec3,
    depth: u32,
) {
    aovs.beauty = aovs.beauty.add(throughput.mul(radiance));
    if depth == 0 {
        aovs.emission = aovs.emission.add(throughput.mul(radiance));
    } else if depth == 1 {
        aovs.direct_diffuse = aovs.direct_diffuse.add(throughput_diff.mul(radiance));
        aovs.direct_specular = aovs.direct_specular.add(throughput_spec.mul(radiance));
    } else {
        aovs.indirect_diffuse = aovs.indirect_diffuse.add(throughput_diff.mul(radiance));
        aovs.indirect_specular = aovs.indirect_specular.add(throughput_spec.mul(radiance));
    }
}

fn trace_sample(
    scene: &PreparedScene,
    primary_ray: Ray,
    near_clip: f64,
    far_clip: f64,
    max_depth: u32,
    rng: &mut Rng,
    counters: &mut RayCounters,
) -> SampleAovs {
    let mut aovs = SampleAovs::default();
    let mut ray = primary_ray;
    let mut throughput = Vec3::ONE;
    let mut throughput_diff = Vec3::ZERO;
    let mut throughput_spec = Vec3::ZERO;
    let mut prev_bsdf_pdf = 0.0;
    let light_count = scene.lights.len();
    let light_pick_prob = if light_count > 0 {
        1.0 / light_count as f64
    } else {
        0.0
    };

    counters.primary += 1;

    for depth in 0..max_depth {
        let (min_t, max_t) = if depth == 0 {
            (near_clip, far_clip)
        } else {
            (0.0, f64::INFINITY)
        };
        let Some(hit) = scene.intersect(ray, min_t, max_t) else {
            let env_rad = scene.eval_environment(ray.dir);
            if !env_rad.is_zero() {
                let mis_w = if depth == 0 || light_count == 0 {
                    1.0
                } else {
                    power_heuristic(prev_bsdf_pdf, INV_FOUR_PI * light_pick_prob)
                };
                let scaled_rad = env_rad.scale(mis_w);
                accumulate_light_hit_aov(
                    &mut aovs,
                    scaled_rad,
                    throughput,
                    throughput_diff,
                    throughput_spec,
                    depth,
                );
            }
            break;
        };

        // Direct hit on an analytical area light.
        if let Some(area_idx) = hit.area_light_idx {
            if let PreparedLight::Area(area) = &scene.lights[area_idx] {
                let cos_light = area.normal.dot(ray.dir.neg());
                if cos_light > EPS_COS {
                    let mis_w = if depth == 0 || light_count == 0 {
                        1.0
                    } else {
                        let dist_sq = hit.t * hit.t;
                        let light_pdf = dist_sq / (area.area * cos_light) * light_pick_prob;
                        power_heuristic(prev_bsdf_pdf, light_pdf)
                    };
                    if depth == 0 {
                        aovs.normal = hit.normal;
                        aovs.depth = hit.t;
                    }
                    accumulate_light_hit_aov(
                        &mut aovs,
                        area.emission.scale(mis_w),
                        throughput,
                        throughput_diff,
                        throughput_spec,
                        depth,
                    );
                }
            }
            break;
        }

        let inst = &scene.instances[hit.instance_idx];
        let (model, mat_emission) = &scene.materials[inst.material_idx];

        if depth == 0 {
            aovs.albedo = material_base_albedo(model);
            aovs.normal = hit.normal;
            aovs.depth = hit.t;
            aovs.object_id = f64::from(inst.object_id);
        }

        // Material emission (not MIS-sampled separately unless also linked via LightKind::Emissive).
        if !mat_emission.is_zero() {
            accumulate_light_hit_aov(
                &mut aovs,
                *mat_emission,
                throughput,
                throughput_diff,
                throughput_spec,
                depth,
            );
        }

        // All emissive lights linked to this mesh instance.
        for &em_idx in &inst.emissive_light_indices {
            if let PreparedLight::Emissive(em) = &scene.lights[em_idx] {
                let cos_light = hit.normal.dot(ray.dir.neg()).abs();
                let mis_w = if depth == 0 || light_count == 0 {
                    1.0
                } else if cos_light > EPS_COS {
                    let dist_sq = hit.t * hit.t;
                    let light_pdf = dist_sq / (em.total_area * cos_light) * light_pick_prob;
                    power_heuristic(prev_bsdf_pdf, light_pdf)
                } else {
                    0.0
                };
                if mis_w > 0.0 {
                    accumulate_light_hit_aov(
                        &mut aovs,
                        em.emission.scale(mis_w),
                        throughput,
                        throughput_diff,
                        throughput_spec,
                        depth,
                    );
                }
            }
        }

        if depth + 1 >= max_depth {
            break;
        }

        let basis = OrthonormalBasis::from_normal(hit.normal);
        let wo_local = basis.to_local(ray.dir.neg()).normalize();
        if wo_local.z <= 0.0 {
            break;
        }

        // Next Event Estimation (direct lighting with MIS).
        if light_count > 0 {
            let chosen = ((rng.next_f64() * light_count as f64) as usize).min(light_count - 1);
            if let Some(ls) = sample_light(scene, chosen, hit.pos, rng) {
                let wi_local = basis.to_local(ls.wi).normalize();
                if wi_local.z > 0.0 {
                    let shadow_origin = offset_origin(hit.pos, hit.normal);
                    let (shadow_dir, shadow_max_t) = if ls.dist.is_finite() {
                        let light_pos = hit.pos.add(ls.wi.scale(ls.dist));
                        let to_light = light_pos.sub(shadow_origin);
                        let dist = to_light.length();
                        let end_eps = ray_epsilon(light_pos);
                        if to_light.dot(ls.wi) > 0.0 && dist > end_eps {
                            (to_light.scale(1.0 / dist), dist - end_eps)
                        } else {
                            (ls.wi, 0.0)
                        }
                    } else {
                        (ls.wi, f64::INFINITY)
                    };
                    counters.shadow += 1;
                    let visible = shadow_max_t == 0.0
                        || !scene.occluded(
                            Ray {
                                origin: shadow_origin,
                                dir: shadow_dir,
                            },
                            shadow_max_t,
                        );
                    if visible {
                        let (f_diff, f_spec, bsdf_pdf) = bsdf_eval_pdf(model, wo_local, wi_local);
                        let f_total = f_diff.add(f_spec);
                        if bsdf_pdf > 0.0 && !f_total.is_zero() {
                            let effective_light_pdf = ls.pdf * light_pick_prob;
                            let mis_w = power_heuristic(effective_light_pdf, bsdf_pdf);
                            let scale = (wi_local.z * mis_w) / effective_light_pdf;
                            let contrib = throughput.mul(f_total).mul(ls.emission).scale(scale);
                            if contrib.is_finite() {
                                aovs.beauty = aovs.beauty.add(contrib);
                                if depth == 0 {
                                    let c_diff =
                                        throughput.mul(f_diff).mul(ls.emission).scale(scale);
                                    let c_spec =
                                        throughput.mul(f_spec).mul(ls.emission).scale(scale);
                                    aovs.direct_diffuse = aovs.direct_diffuse.add(c_diff);
                                    aovs.direct_specular = aovs.direct_specular.add(c_spec);
                                } else {
                                    let factor = f_total.mul(ls.emission).scale(scale);
                                    aovs.indirect_diffuse =
                                        aovs.indirect_diffuse.add(throughput_diff.mul(factor));
                                    aovs.indirect_specular =
                                        aovs.indirect_specular.add(throughput_spec.mul(factor));
                                }
                            }
                        }
                    }
                }
            }
        }

        // BSDF continuation bounce.
        let Some(sample) = bsdf_sample(model, wo_local, rng) else {
            break;
        };
        let inv_pdf_cos = sample.wi.z / sample.pdf;
        let step_total = sample.f_total().scale(inv_pdf_cos);
        if !step_total.is_finite() || step_total.max_component() <= 0.0 {
            break;
        }
        if depth == 0 {
            let step_diff = sample.f_diff.scale(inv_pdf_cos);
            let step_spec = sample.f_spec.scale(inv_pdf_cos);
            throughput_diff = throughput.mul(step_diff);
            throughput_spec = throughput.mul(step_spec);
        } else {
            throughput_diff = throughput_diff.mul(step_total);
            throughput_spec = throughput_spec.mul(step_total);
        }
        throughput = throughput.mul(step_total);
        prev_bsdf_pdf = sample.pdf;
        let next_dir = basis.to_world(sample.wi).normalize();
        ray = Ray {
            origin: offset_origin(hit.pos, hit.normal),
            dir: next_dir,
        };
        counters.indirect += 1;
    }

    aovs
}

// ---------------------------------------------------------------------------
// Memory budget estimation
// ---------------------------------------------------------------------------

fn estimate_scene_memory_bytes(job: &RenderJob, assets: &RenderAssets) -> Result<u64, String> {
    let mut total: u64 = 0;
    let mut add = |bytes: u64| -> Result<(), String> {
        total = total
            .checked_add(bytes)
            .ok_or_else(|| "estimated memory budget overflow".to_string())?;
        Ok(())
    };

    let vec3_sz = std::mem::size_of::<Vec3>() as u64;
    let tri_sz = std::mem::size_of::<[u32; 3]>() as u64;
    let aabb_sz = std::mem::size_of::<Aabb>() as u64;
    let bvh_node_sz = std::mem::size_of::<BvhNode>() as u64;
    let usize_sz = std::mem::size_of::<usize>() as u64;
    let f64_sz = std::mem::size_of::<f64>() as u64;

    let mut mesh_tri_counts: HashMap<&str, u64> = HashMap::new();
    for mesh in &job.scene.meshes {
        let v = mesh.vertex_count;
        let t = mesh.triangle_count;
        mesh_tri_counts.insert(mesh.id.as_str(), t);
        add(v.saturating_mul(vec3_sz))?;
        add(t.saturating_mul(tri_sz))?;
        add(t.saturating_mul(aabb_sz))?;
        add(t.saturating_mul(usize_sz))?;
        add(t.saturating_mul(2).saturating_mul(bvh_node_sz))?;
    }

    let mat_sz = std::mem::size_of::<(MaterialModel, Vec3)>() as u64;
    add((job.scene.materials.len() as u64).saturating_mul(mat_sz))?;

    let inst_count = job.scene.instances.len() as u64;
    let mut inst_mesh_tris: HashMap<&str, u64> = HashMap::new();
    for inst in &job.scene.instances {
        if let Some(&t) = mesh_tri_counts.get(inst.mesh_id.as_str()) {
            inst_mesh_tris.insert(inst.id.as_str(), t);
        }
    }
    add(inst_count.saturating_mul(std::mem::size_of::<PreparedInstance>() as u64))?;
    add(inst_count.saturating_mul(aabb_sz))?;
    add(inst_count.saturating_mul(usize_sz))?;
    add(inst_count.saturating_mul(2).saturating_mul(bvh_node_sz))?;

    let env_map_by_id: HashMap<&str, &EnvironmentMap> = assets
        .environments
        .iter()
        .map(|e| (e.resource_id.as_str(), e))
        .collect();
    for light in &job.scene.lights {
        match &light.kind {
            LightKind::Area { .. } => {
                add(std::mem::size_of::<PreparedAreaLight>() as u64)?;
            }
            LightKind::Environment { resource_id, .. } => {
                if let Some(env) = env_map_by_id.get(resource_id.as_str()) {
                    let pixels = u64::from(env.width).saturating_mul(u64::from(env.height));
                    add(pixels.saturating_mul(vec3_sz))?;
                }
            }
            LightKind::Emissive { instance_id } => {
                if let Some(&t) = inst_mesh_tris.get(instance_id.as_str()) {
                    add(t.saturating_mul(f64_sz))?;
                }
            }
        }
    }

    Ok(total)
}

enum PassBinding {
    Rgb {
        kind: OutputPassKind,
        ch: [usize; 3],
    },
    Scalar {
        kind: OutputPassKind,
        ch: usize,
    },
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Renders a validated [`RenderJob`] on the headless CPU reference path tracer
/// using the supplied in-memory [`RenderAssets`].
///
/// Requires a single-frame `job.frame_range` and outputs a validated `scene_linear`
/// [`Frame`] containing channels for every requested output pass, plus a
/// deterministic [`RenderReceipt`].
pub fn render_job(job: &RenderJob, assets: &RenderAssets) -> Result<RenderOutput, String> {
    let start = Instant::now();
    let deadline = if job.budget.timeout_ms > 0 {
        start.checked_add(Duration::from_millis(job.budget.timeout_ms))
    } else {
        None
    };

    let summary = validate_job(job)?;
    if summary.frame_count != 1 {
        return Err(format!(
            "single-frame CPU path tracer requires a 1-frame range, got {} frames",
            summary.frame_count
        ));
    }
    let frame_num = job.frame_range.start_frame;

    let cam = job
        .scene
        .cameras
        .iter()
        .find(|c| c.id == job.camera_id)
        .ok_or_else(|| format!("job references unknown camera: {}", job.camera_id))?;

    let w = (cam.data_window[2] - cam.data_window[0]) as usize;
    let h = (cam.data_window[3] - cam.data_window[1]) as usize;
    let pixel_count = w.checked_mul(h).ok_or("pixel count overflow")?;
    if pixel_count > MAX_FRAME_PIXELS {
        return Err(format!(
            "frame pixel count {pixel_count} exceeds Frame contract limit {MAX_FRAME_PIXELS}"
        ));
    }

    // Build output channel names, validate uniqueness and Frame contract limits before allocation.
    let mut channel_names: Vec<String> = Vec::new();
    let mut seen_names: HashSet<String> = HashSet::new();
    let mut bindings: Vec<PassBinding> = Vec::with_capacity(job.output_passes.len());
    let mut push_channel = |name: String| -> Result<usize, String> {
        if !is_valid_id(&name) {
            return Err(format!("invalid output channel identifier: {name}"));
        }
        if !seen_names.insert(name.clone()) {
            return Err(format!("duplicate output channel name: {name}"));
        }
        let idx = channel_names.len();
        channel_names.push(name);
        Ok(idx)
    };
    for pass in &job.output_passes {
        match pass.kind {
            OutputPassKind::Beauty
            | OutputPassKind::Albedo
            | OutputPassKind::Emission
            | OutputPassKind::DirectDiffuse
            | OutputPassKind::DirectSpecular
            | OutputPassKind::IndirectDiffuse
            | OutputPassKind::IndirectSpecular => {
                let r = push_channel(format!("{}.R", pass.id))?;
                let g = push_channel(format!("{}.G", pass.id))?;
                let b = push_channel(format!("{}.B", pass.id))?;
                bindings.push(PassBinding::Rgb {
                    kind: pass.kind,
                    ch: [r, g, b],
                });
            }
            OutputPassKind::Normal => {
                let x = push_channel(format!("{}.X", pass.id))?;
                let y = push_channel(format!("{}.Y", pass.id))?;
                let z = push_channel(format!("{}.Z", pass.id))?;
                bindings.push(PassBinding::Rgb {
                    kind: pass.kind,
                    ch: [x, y, z],
                });
            }
            OutputPassKind::Depth | OutputPassKind::ObjectId => {
                let c = push_channel(pass.id.clone())?;
                bindings.push(PassBinding::Scalar {
                    kind: pass.kind,
                    ch: c,
                });
            }
        }
    }

    let channel_count = channel_names.len();
    if !(1..=MAX_FRAME_CHANNELS).contains(&channel_count) {
        return Err(format!(
            "output channel count {channel_count} exceeds Frame contract limit {MAX_FRAME_CHANNELS}"
        ));
    }
    let total_elements = pixel_count
        .checked_mul(channel_count)
        .ok_or("channel element count overflow")?;
    if total_elements > MAX_FRAME_ELEMENTS {
        return Err(format!(
            "output channel element count {total_elements} exceeds Frame contract limit {MAX_FRAME_ELEMENTS}"
        ));
    }

    let frame_id = format!("{}-f{frame_num}", job.job_id);
    let config_digest = format!("seed:{}:rev:{}", job.seed, summary.scene_revision);
    if !is_valid_id(&frame_id) {
        return Err(format!("invalid frame_id: {frame_id}"));
    }
    if !is_valid_id(&config_digest) {
        return Err(format!("invalid config_digest: {config_digest}"));
    }

    let output_bytes = (total_elements as u64)
        .saturating_mul(std::mem::size_of::<f64>() as u64)
        .saturating_add(pixel_count as u64);
    let scene_bytes = estimate_scene_memory_bytes(job, assets)?;
    let estimated_bytes = output_bytes.saturating_add(scene_bytes);
    if estimated_bytes > job.budget.max_memory_bytes {
        return Err("estimated peak memory exceeds job budget max_memory_bytes".into());
    }

    let scene = PreparedScene::build(job, assets, deadline)?;
    let exposure_scale = 2.0_f64.powf(cam.exposure_ev);
    let spp = job.samples_per_pixel;
    let inv_spp = 1.0 / f64::from(spp);

    let mut channel_bufs: Vec<Vec<f64>> =
        (0..channel_count).map(|_| vec![0.0; pixel_count]).collect();
    let valid = vec![true; pixel_count];
    let mut counters = RayCounters::default();

    for py in 0..h {
        check_deadline(deadline)?;
        let world_py = f64::from(cam.data_window[1]) + py as f64;
        for px in 0..w {
            let world_px = f64::from(cam.data_window[0]) + px as f64;
            let idx = py * w + px;
            let mut acc = SampleAovs::default();

            for s in 0..spp {
                check_deadline(deadline)?;
                let mut rng = Rng::from_pixel(job.seed, frame_num, px as u32, py as u32, s);
                let jx = rng.next_f64();
                let jy = rng.next_f64();
                let ray = generate_camera_ray(cam, world_px + jx, world_py + jy);
                let sample = trace_sample(
                    &scene,
                    ray,
                    cam.near_clip,
                    cam.far_clip,
                    job.max_path_depth,
                    &mut rng,
                    &mut counters,
                );
                acc.beauty = acc.beauty.add(sample.beauty);
                acc.albedo = acc.albedo.add(sample.albedo);
                acc.normal = acc.normal.add(sample.normal);
                acc.depth += sample.depth;
                acc.object_id = sample.object_id;
                acc.emission = acc.emission.add(sample.emission);
                acc.direct_diffuse = acc.direct_diffuse.add(sample.direct_diffuse);
                acc.direct_specular = acc.direct_specular.add(sample.direct_specular);
                acc.indirect_diffuse = acc.indirect_diffuse.add(sample.indirect_diffuse);
                acc.indirect_specular = acc.indirect_specular.add(sample.indirect_specular);
            }

            let beauty = acc.beauty.scale(inv_spp * exposure_scale);
            let albedo = acc.albedo.scale(inv_spp);
            let normal = acc.normal.scale(inv_spp);
            let depth = acc.depth * inv_spp;
            let emission = acc.emission.scale(inv_spp * exposure_scale);
            let direct_diff = acc.direct_diffuse.scale(inv_spp * exposure_scale);
            let direct_spec = acc.direct_specular.scale(inv_spp * exposure_scale);
            let indirect_diff = acc.indirect_diffuse.scale(inv_spp * exposure_scale);
            let indirect_spec = acc.indirect_specular.scale(inv_spp * exposure_scale);

            for binding in &bindings {
                match *binding {
                    PassBinding::Rgb { kind, ch } => {
                        let v = match kind {
                            OutputPassKind::Beauty => beauty,
                            OutputPassKind::Albedo => albedo,
                            OutputPassKind::Normal => normal,
                            OutputPassKind::Emission => emission,
                            OutputPassKind::DirectDiffuse => direct_diff,
                            OutputPassKind::DirectSpecular => direct_spec,
                            OutputPassKind::IndirectDiffuse => indirect_diff,
                            OutputPassKind::IndirectSpecular => indirect_spec,
                            OutputPassKind::Depth | OutputPassKind::ObjectId => continue,
                        };
                        channel_bufs[ch[0]][idx] = v.x;
                        channel_bufs[ch[1]][idx] = v.y;
                        channel_bufs[ch[2]][idx] = v.z;
                    }
                    PassBinding::Scalar { kind, ch } => {
                        channel_bufs[ch][idx] = match kind {
                            OutputPassKind::Depth => depth,
                            OutputPassKind::ObjectId => acc.object_id,
                            _ => continue,
                        };
                    }
                }
            }
        }
    }

    let mut channels: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (name, buf) in channel_names.into_iter().zip(channel_bufs) {
        channels.insert(name, buf);
    }

    let elapsed_ms = start.elapsed().as_millis() as u64;
    let total_samples = (pixel_count as u64).saturating_mul(u64::from(spp));
    let projection = match cam.projection {
        CameraProjection::Perspective => "perspective",
        CameraProjection::Orthographic => "orthographic",
    };

    let frame = Frame {
        frame_id,
        metadata: Metadata {
            view: "main".into(),
            camera_id: cam.id.clone(),
            projection: projection.into(),
            config_digest,
            display_window: cam.display_window,
            data_window: cam.data_window,
            exposure_ev: cam.exposure_ev,
            color_space: COLOR_SPACE_SCENE_LINEAR.into(),
            alpha: "opaque".into(),
            time_s: f64::from(frame_num),
        },
        valid,
        channels,
    };
    frame.validate()?;

    let receipt = RenderReceipt {
        schema_version: SCHEMA_VERSION,
        job_id: job.job_id.clone(),
        revision: job.revision.clone(),
        status: RenderStatus::Completed,
        samples_completed: total_samples,
        samples_total: total_samples,
        elapsed_ms,
        cancelled: false,
        checkpoint_key: None,
        error: None,
    };

    let stats = RenderStats {
        width: w,
        height: h,
        samples_per_pixel: spp,
        max_path_depth: job.max_path_depth,
        primary_rays: counters.primary,
        shadow_rays: counters.shadow,
        indirect_rays: counters.indirect,
        bvh_node_count: scene.bvh_node_count,
        elapsed_ms,
    };

    Ok(RenderOutput {
        frame,
        receipt,
        stats,
    })
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::{
        FrameRange, Instance, LengthUnit, Light, Material, MeshAsset, OutputPass, RenderBudget,
        Scene,
    };

    fn identity() -> [f64; 16] {
        [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ]
    }

    fn translation(x: f64, y: f64, z: f64) -> [f64; 16] {
        let mut m = identity();
        m[12] = x;
        m[13] = y;
        m[14] = z;
        m
    }

    fn rot_x_then_translate(angle_rad: f64, x: f64, y: f64, z: f64) -> [f64; 16] {
        let c = angle_rad.cos();
        let s = angle_rad.sin();
        [
            1.0, 0.0, 0.0, 0.0, //
            0.0, c, s, 0.0, //
            0.0, -s, c, 0.0, //
            x, y, z, 1.0,
        ]
    }

    fn quad_mesh(id: &str, half: f64) -> (MeshAsset, TriangleMeshData) {
        let positions = vec![
            [-half, -half, 0.0],
            [half, -half, 0.0],
            [half, half, 0.0],
            [-half, half, 0.0],
        ];
        let indices = vec![[0, 1, 2], [0, 2, 3]];
        (
            MeshAsset {
                id: id.into(),
                revision: "m1".into(),
                vertex_count: 4,
                triangle_count: 2,
            },
            TriangleMeshData {
                id: id.into(),
                positions,
                indices,
            },
        )
    }

    fn cube_mesh(id: &str, half: f64) -> (MeshAsset, TriangleMeshData) {
        let h = half;
        let positions = vec![
            [-h, -h, h],
            [h, -h, h],
            [h, h, h],
            [-h, h, h],
            [-h, -h, -h],
            [h, -h, -h],
            [h, h, -h],
            [-h, h, -h],
        ];
        let indices = vec![
            [0, 1, 2],
            [0, 2, 3], // front
            [5, 4, 7],
            [5, 7, 6], // back
            [4, 0, 3],
            [4, 3, 7], // left
            [1, 5, 6],
            [1, 6, 2], // right
            [3, 2, 6],
            [3, 6, 7], // top
            [4, 5, 1],
            [4, 1, 0], // bottom
        ];
        (
            MeshAsset {
                id: id.into(),
                revision: "m1".into(),
                vertex_count: 8,
                triangle_count: 12,
            },
            TriangleMeshData {
                id: id.into(),
                positions,
                indices,
            },
        )
    }

    fn base_budget(max_pixels: u64, max_samples: u32) -> RenderBudget {
        RenderBudget {
            max_pixels,
            max_samples,
            max_path_depth: 8,
            max_memory_bytes: 64 * 1024 * 1024,
            timeout_ms: 30_000,
        }
    }

    fn beauty_pass() -> Vec<OutputPass> {
        vec![OutputPass {
            id: "beauty".into(),
            kind: OutputPassKind::Beauty,
            color_space: COLOR_SPACE_SCENE_LINEAR.into(),
        }]
    }

    fn beauty_rmse(a: &Frame, b: &Frame) -> f64 {
        let mut sq_sum = 0.0;
        let mut count = 0usize;
        for ch in ["beauty.R", "beauty.G", "beauty.B"] {
            for (va, vb) in a.channels[ch].iter().zip(&b.channels[ch]) {
                let d = va - vb;
                sq_sum += d * d;
                count += 1;
            }
        }
        (sq_sum / count as f64).sqrt()
    }

    #[test]
    fn analytic_lambert_energy_conservation() {
        let mat = MaterialModel::Lambert {
            albedo: [0.8, 0.5, 0.2],
        };
        for cos_theta in [0.01, 0.15, 0.5, 0.85, 1.0] {
            let alb = estimate_directional_albedo(&mat, cos_theta, 2_000, 7);
            for (c, expected) in alb.iter().zip([0.8, 0.5, 0.2]) {
                assert!(
                    (c - expected).abs() < 1e-10,
                    "Lambert albedo mismatch at cos_theta={cos_theta}: got {c}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn ggx_furnace_energy_conservation_and_near_grazing_stability() {
        for metallic in [0.0, 0.5, 1.0] {
            for roughness in [0.0, 0.001, 0.1, 0.5, 1.0] {
                let mat = MaterialModel::GgxMetallicRoughness {
                    base_color: [1.0, 1.0, 1.0],
                    metallic,
                    roughness,
                    ior: 1.5,
                };
                for cos_theta in [0.001, 0.05, 0.3, 0.7, 1.0] {
                    let alb = estimate_directional_albedo(&mat, cos_theta, 2_048, 123);
                    for c in alb {
                        assert!(
                            c.is_finite(),
                            "non-finite albedo for m={metallic} r={roughness} cos={cos_theta}"
                        );
                        assert!(
                            (0.0..=1.01).contains(&c),
                            "energy conservation violated for m={metallic} r={roughness} cos={cos_theta}: {c}"
                        );
                    }
                    // Direct eval stability at grazing view & light angles.
                    let wo = [
                        (1.0 - cos_theta * cos_theta).max(0.0).sqrt(),
                        0.0,
                        cos_theta,
                    ];
                    let eval = evaluate_bsdf(&mat, wo, wo);
                    assert!(eval.pdf.is_finite() && eval.pdf >= 0.0);
                    assert!(eval.f.iter().all(|v| v.is_finite() && *v >= 0.0));
                }
            }
        }
    }

    #[test]
    fn deterministic_repeatability_for_same_seed() {
        let (mesh_asset, mesh_data) = quad_mesh("quad", 1.0);
        let job = RenderJob {
            schema_version: SCHEMA_VERSION,
            job_id: "det-job".into(),
            revision: "r1".into(),
            scene: Scene {
                schema_version: SCHEMA_VERSION,
                id: "det-scene".into(),
                revision: "s1".into(),
                length_unit: LengthUnit::Meters,
                color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                meshes: vec![mesh_asset],
                materials: vec![Material {
                    id: "mat".into(),
                    revision: "mt1".into(),
                    model: MaterialModel::Lambert {
                        albedo: [0.6, 0.4, 0.3],
                    },
                    emission: None,
                }],
                instances: vec![Instance {
                    id: "inst".into(),
                    revision: "i1".into(),
                    mesh_id: "quad".into(),
                    material_id: "mat".into(),
                    transform: translation(0.0, 0.0, -3.0),
                }],
                lights: vec![Light {
                    id: "area".into(),
                    revision: "l1".into(),
                    color: [1.0, 1.0, 1.0],
                    intensity: 4.0,
                    kind: LightKind::Area {
                        transform: rot_x_then_translate(PI, 0.0, 0.0, 1.0),
                        width: 2.0,
                        height: 2.0,
                    },
                }],
                cameras: vec![Camera {
                    id: "cam".into(),
                    revision: "c1".into(),
                    projection: CameraProjection::Perspective,
                    transform: identity(),
                    vertical_fov_deg: Some(45.0),
                    ortho_height: None,
                    near_clip: 0.1,
                    far_clip: 50.0,
                    exposure_ev: 0.0,
                    display_window: [0, 0, 8, 8],
                    data_window: [0, 0, 8, 8],
                }],
            },
            camera_id: "cam".into(),
            frame_range: FrameRange {
                start_frame: 1,
                end_frame: 1,
            },
            samples_per_pixel: 8,
            max_path_depth: 3,
            seed: 999,
            budget: base_budget(64, 64),
            output_passes: beauty_pass(),
        };
        let assets = RenderAssets {
            meshes: vec![mesh_data],
            environments: vec![],
        };
        let a = render_job(&job, &assets).unwrap();
        let b = render_job(&job, &assets).unwrap();
        assert_eq!(a.frame.channels, b.frame.channels);
        assert_eq!(a.receipt.status, RenderStatus::Completed);
        assert!(crate::renderer::validate_receipt(&a.receipt).is_ok());
    }

    #[test]
    fn visibility_shadow_occluder_blocks_direct_light() {
        let (quad_asset, quad_data) = quad_mesh("quad", 4.0);
        let (blocker_asset, blocker_data) = quad_mesh("blocker", 0.5);
        let make_job = |with_blocker: bool| {
            let mut meshes = vec![quad_asset.clone()];
            let mut instances = vec![Instance {
                id: "floor".into(),
                revision: "i1".into(),
                mesh_id: "quad".into(),
                material_id: "matte".into(),
                transform: rot_x_then_translate(-PI * 0.5, 0.0, -1.0, -4.0),
            }];
            if with_blocker {
                meshes.push(blocker_asset.clone());
                instances.push(Instance {
                    id: "blocker".into(),
                    revision: "i2".into(),
                    mesh_id: "blocker".into(),
                    material_id: "matte".into(),
                    transform: rot_x_then_translate(-PI * 0.5, 0.0, 0.5, -4.0),
                });
            }
            RenderJob {
                schema_version: SCHEMA_VERSION,
                job_id: "shadow".into(),
                revision: "r1".into(),
                scene: Scene {
                    schema_version: SCHEMA_VERSION,
                    id: "shadow-scene".into(),
                    revision: "s1".into(),
                    length_unit: LengthUnit::Meters,
                    color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                    meshes,
                    materials: vec![Material {
                        id: "matte".into(),
                        revision: "mt1".into(),
                        model: MaterialModel::Lambert {
                            albedo: [0.8, 0.8, 0.8],
                        },
                        emission: None,
                    }],
                    instances,
                    lights: vec![Light {
                        id: "env".into(),
                        revision: "l1".into(),
                        color: [1.0, 1.0, 1.0],
                        intensity: 1.0,
                        kind: LightKind::Environment {
                            resource_id: "env-white".into(),
                            resource_revision: "e1".into(),
                            rotation_rad: 0.0,
                        },
                    }],
                    cameras: vec![Camera {
                        id: "cam".into(),
                        revision: "c1".into(),
                        projection: CameraProjection::Perspective,
                        transform: rot_x_then_translate(-0.25, 0.0, 0.4, 0.0),
                        vertical_fov_deg: Some(45.0),
                        ortho_height: None,
                        near_clip: 0.1,
                        far_clip: 50.0,
                        exposure_ev: 0.0,
                        display_window: [0, 0, 1, 1],
                        data_window: [0, 0, 1, 1],
                    }],
                },
                camera_id: "cam".into(),
                frame_range: FrameRange {
                    start_frame: 1,
                    end_frame: 1,
                },
                samples_per_pixel: 32,
                max_path_depth: 2,
                seed: 7,
                budget: base_budget(16, 64),
                output_passes: beauty_pass(),
            }
        };
        let assets = RenderAssets {
            meshes: vec![quad_data, blocker_data],
            environments: vec![EnvironmentMap {
                resource_id: "env-white".into(),
                width: 1,
                height: 1,
                radiance: vec![[1.0, 1.0, 1.0]],
            }],
        };
        let lit = render_job(&make_job(false), &assets).unwrap();
        let shadowed = render_job(&make_job(true), &assets).unwrap();
        assert!(
            shadowed.frame.channels["beauty.R"][0] < lit.frame.channels["beauty.R"][0],
            "expected blocker to cast shadow: shadowed={} lit={}",
            shadowed.frame.channels["beauty.R"][0],
            lit.frame.channels["beauty.R"][0]
        );
    }

    #[test]
    fn minimal_scenes_and_rmse_convergence() {
        // Scene 1: Diffuse box with emissive area light and instanced cubes
        let (cube_asset, cube_data) = cube_mesh("cube", 0.4);
        let (wall_asset, wall_data) = quad_mesh("wall", 2.0);
        let make_scene_job = |spp: u32| RenderJob {
            schema_version: SCHEMA_VERSION,
            job_id: "showcase".into(),
            revision: "r1".into(),
            scene: Scene {
                schema_version: SCHEMA_VERSION,
                id: "diffuse-box-ladder".into(),
                revision: "s1".into(),
                length_unit: LengthUnit::Meters,
                color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                meshes: vec![cube_asset.clone(), wall_asset.clone()],
                materials: vec![
                    Material {
                        id: "matte-wall".into(),
                        revision: "m1".into(),
                        model: MaterialModel::Lambert {
                            albedo: [0.7, 0.7, 0.7],
                        },
                        emission: None,
                    },
                    Material {
                        id: "metal-smooth".into(),
                        revision: "m2".into(),
                        model: MaterialModel::GgxMetallicRoughness {
                            base_color: [0.9, 0.75, 0.3],
                            metallic: 1.0,
                            roughness: 0.15,
                            ior: 1.5,
                        },
                        emission: None,
                    },
                    Material {
                        id: "dielectric-rough".into(),
                        revision: "m3".into(),
                        model: MaterialModel::GgxMetallicRoughness {
                            base_color: [0.2, 0.5, 0.8],
                            metallic: 0.0,
                            roughness: 0.65,
                            ior: 1.5,
                        },
                        emission: None,
                    },
                    Material {
                        id: "emissive-mat".into(),
                        revision: "m4".into(),
                        model: MaterialModel::Lambert {
                            albedo: [0.0, 0.0, 0.0],
                        },
                        emission: Some([2.0, 2.0, 2.0]),
                    },
                ],
                instances: vec![
                    Instance {
                        id: "back".into(),
                        revision: "i1".into(),
                        mesh_id: "wall".into(),
                        material_id: "matte-wall".into(),
                        transform: translation(0.0, 0.0, -5.0),
                    },
                    Instance {
                        id: "cube-metal".into(),
                        revision: "i2".into(),
                        mesh_id: "cube".into(),
                        material_id: "metal-smooth".into(),
                        transform: translation(-0.7, 0.0, -3.5),
                    },
                    Instance {
                        id: "cube-dielectric".into(),
                        revision: "i3".into(),
                        mesh_id: "cube".into(),
                        material_id: "dielectric-rough".into(),
                        transform: translation(0.7, 0.0, -3.5),
                    },
                    Instance {
                        id: "emitter-panel".into(),
                        revision: "i4".into(),
                        mesh_id: "cube".into(),
                        material_id: "emissive-mat".into(),
                        transform: translation(0.0, 1.4, -3.5),
                    },
                ],
                lights: vec![
                    Light {
                        id: "area-top".into(),
                        revision: "l1".into(),
                        color: [1.0, 0.95, 0.9],
                        intensity: 6.0,
                        kind: LightKind::Area {
                            transform: rot_x_then_translate(PI * 0.5, 0.0, 1.8, -3.5),
                            width: 1.2,
                            height: 1.2,
                        },
                    },
                    Light {
                        id: "emissive-light".into(),
                        revision: "l2".into(),
                        color: [1.0, 0.8, 0.6],
                        intensity: 3.0,
                        kind: LightKind::Emissive {
                            instance_id: "emitter-panel".into(),
                        },
                    },
                ],
                cameras: vec![Camera {
                    id: "cam".into(),
                    revision: "c1".into(),
                    projection: CameraProjection::Perspective,
                    transform: identity(),
                    vertical_fov_deg: Some(45.0),
                    ortho_height: None,
                    near_clip: 0.1,
                    far_clip: 50.0,
                    exposure_ev: 0.0,
                    display_window: [0, 0, 8, 8],
                    data_window: [0, 0, 8, 8],
                }],
            },
            camera_id: "cam".into(),
            frame_range: FrameRange {
                start_frame: 1,
                end_frame: 1,
            },
            samples_per_pixel: spp,
            max_path_depth: 4,
            seed: 42,
            budget: base_budget(64, 256),
            output_passes: vec![
                OutputPass {
                    id: "beauty".into(),
                    kind: OutputPassKind::Beauty,
                    color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                },
                OutputPass {
                    id: "depth".into(),
                    kind: OutputPassKind::Depth,
                    color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                },
                OutputPass {
                    id: "obj".into(),
                    kind: OutputPassKind::ObjectId,
                    color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                },
            ],
        };
        let assets = RenderAssets {
            meshes: vec![cube_data, wall_data],
            environments: vec![],
        };

        let low = render_job(&make_scene_job(2), &assets).unwrap();
        let mid = render_job(&make_scene_job(16), &assets).unwrap();
        let reference = render_job(&make_scene_job(64), &assets).unwrap();

        assert!(low.stats.primary_rays > 0);
        assert!(low.stats.shadow_rays > 0);
        assert!(low.stats.indirect_rays > 0);
        assert!(low.stats.bvh_node_count > 0);
        assert!(reference
            .frame
            .channels
            .values()
            .flatten()
            .all(|v| v.is_finite() && *v >= 0.0));

        let rmse_low = beauty_rmse(&low.frame, &reference.frame);
        let rmse_mid = beauty_rmse(&mid.frame, &reference.frame);
        assert!(
            rmse_mid < rmse_low,
            "expected convergence vs 64-spp reference: rmse_mid={rmse_mid} rmse_low={rmse_low}"
        );
    }

    #[test]
    fn rejects_missing_assets_and_singular_transforms() {
        let (mesh_asset, mesh_data) = quad_mesh("quad", 1.0);
        let mut job = RenderJob {
            schema_version: SCHEMA_VERSION,
            job_id: "err-job".into(),
            revision: "r1".into(),
            scene: Scene {
                schema_version: SCHEMA_VERSION,
                id: "err-scene".into(),
                revision: "s1".into(),
                length_unit: LengthUnit::Meters,
                color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                meshes: vec![mesh_asset],
                materials: vec![Material {
                    id: "m".into(),
                    revision: "m1".into(),
                    model: MaterialModel::Lambert {
                        albedo: [0.5, 0.5, 0.5],
                    },
                    emission: None,
                }],
                instances: vec![Instance {
                    id: "i".into(),
                    revision: "i1".into(),
                    mesh_id: "quad".into(),
                    material_id: "m".into(),
                    transform: identity(),
                }],
                lights: vec![],
                cameras: vec![Camera {
                    id: "cam".into(),
                    revision: "c1".into(),
                    projection: CameraProjection::Perspective,
                    transform: identity(),
                    vertical_fov_deg: Some(45.0),
                    ortho_height: None,
                    near_clip: 0.1,
                    far_clip: 50.0,
                    exposure_ev: 0.0,
                    display_window: [0, 0, 2, 2],
                    data_window: [0, 0, 2, 2],
                }],
            },
            camera_id: "cam".into(),
            frame_range: FrameRange {
                start_frame: 1,
                end_frame: 1,
            },
            samples_per_pixel: 1,
            max_path_depth: 1,
            seed: 1,
            budget: base_budget(4, 16),
            output_passes: beauty_pass(),
        };

        // Missing mesh payload.
        assert!(render_job(&job, &RenderAssets::default()).is_err());

        let assets = RenderAssets {
            meshes: vec![mesh_data],
            environments: vec![],
        };

        // Singular instance transform.
        job.scene.instances[0].transform = [0.0; 16];
        assert!(render_job(&job, &assets).is_err());

        // Missing environment payload.
        job.scene.instances[0].transform = identity();
        job.scene.lights.push(Light {
            id: "env".into(),
            revision: "l1".into(),
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            kind: LightKind::Environment {
                resource_id: "missing-env".into(),
                resource_revision: "e1".into(),
                rotation_rad: 0.0,
            },
        });
        assert!(render_job(&job, &assets).is_err());
    }

    #[test]
    fn scale_aware_inverse_and_triangle_intersection() {
        let mut m = identity();
        m[0] = 1e-7;
        m[5] = 1e-7;
        m[10] = 1e-7;
        let mat = Mat4(m);
        let inv = mat
            .inverse("small-scale")
            .expect("well-conditioned small scale");
        assert!((inv.get(0, 0) - 1e7).abs() < 1.0);

        let mut singular = identity();
        singular[5] = 0.0;
        assert!(Mat4(singular).inverse("singular").is_err());

        let tiny = TriangleMeshData {
            id: "tiny".into(),
            positions: vec![
                [-1e-5, -1e-5, -1e-5],
                [1e-5, -1e-5, -1e-5],
                [0.0, 1e-5, -1e-5],
            ],
            indices: vec![[0, 1, 2]],
        };
        let mesh = PreparedMesh::from_data(&tiny).unwrap();
        let ray = Ray {
            origin: Vec3::new(0.0, 0.0, 1e-4),
            dir: Vec3::new(0.0, 0.0, -1.0),
        };
        assert!(mesh.intersect_triangle(0, ray, 0.0, 1.0).is_some());
    }

    #[test]
    fn deep_bvh_traversal_never_drops_children() {
        let count = 90usize;
        let mut bounds = Vec::with_capacity(count);
        for i in 0..count {
            let x = if i == 0 {
                -1.0
            } else {
                2.0_f64.powi(-(i as i32))
            };
            bounds.push(Aabb {
                min: Vec3::new(x - 0.01, -0.01, -0.01),
                max: Vec3::new(x + 0.01, 0.01, 0.01),
            });
        }
        let bvh = Bvh::build(&bounds);
        let ray = Ray {
            origin: Vec3::new(-1.0, 0.0, 2.0),
            dir: Vec3::new(0.0, 0.0, -1.0),
        };
        let mut hit_zero = false;
        bvh.traverse(ray, 0.0, 10.0, |idx, _| {
            if idx == 0 {
                hit_zero = true;
            }
        });
        assert!(hit_zero, "deep BVH traverse must visit leaf 0 at x = -1");
        assert!(bvh.traverse_any(ray, 0.0, 10.0, |idx| idx == 0));
    }

    #[test]
    fn translated_scene_preserves_shadow_and_area_light_occludes() {
        let offset_x = 10_000.0;
        let (wall_asset, wall_data) = quad_mesh("wall", 8.0);
        let (blocker_asset, blocker_data) = quad_mesh("blocker", 1.0);
        let job = RenderJob {
            schema_version: SCHEMA_VERSION,
            job_id: "tx-shadow".into(),
            revision: "r1".into(),
            scene: Scene {
                schema_version: SCHEMA_VERSION,
                id: "tx-scene".into(),
                revision: "s1".into(),
                length_unit: LengthUnit::Meters,
                color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                meshes: vec![wall_asset, blocker_asset],
                materials: vec![Material {
                    id: "diffuse".into(),
                    revision: "m1".into(),
                    model: MaterialModel::Lambert {
                        albedo: [0.8, 0.8, 0.8],
                    },
                    emission: None,
                }],
                instances: vec![
                    Instance {
                        id: "wall".into(),
                        revision: "i1".into(),
                        mesh_id: "wall".into(),
                        material_id: "diffuse".into(),
                        transform: translation(offset_x, 0.0, -2.0),
                    },
                    Instance {
                        id: "blocker".into(),
                        revision: "i2".into(),
                        mesh_id: "blocker".into(),
                        material_id: "diffuse".into(),
                        transform: translation(offset_x, 1.2, -1.5),
                    },
                ],
                lights: vec![Light {
                    id: "area".into(),
                    revision: "l1".into(),
                    color: [1.0, 1.0, 1.0],
                    intensity: 10.0,
                    kind: LightKind::Area {
                        transform: rot_x_then_translate(PI, offset_x, 2.0, -1.0),
                        width: 0.4,
                        height: 0.4,
                    },
                }],
                cameras: vec![Camera {
                    id: "cam".into(),
                    revision: "c1".into(),
                    projection: CameraProjection::Orthographic,
                    transform: translation(offset_x, 0.0, 1.0),
                    vertical_fov_deg: None,
                    ortho_height: Some(0.1),
                    near_clip: 0.1,
                    far_clip: 20.0,
                    exposure_ev: 0.0,
                    display_window: [0, 0, 1, 1],
                    data_window: [0, 0, 1, 1],
                }],
            },
            camera_id: "cam".into(),
            frame_range: FrameRange {
                start_frame: 1,
                end_frame: 1,
            },
            samples_per_pixel: 4,
            max_path_depth: 2,
            seed: 7,
            budget: base_budget(1, 64),
            output_passes: beauty_pass(),
        };
        let assets = RenderAssets {
            meshes: vec![wall_data, blocker_data],
            environments: vec![],
        };
        let prepared = PreparedScene::build(&job, &assets, None).unwrap();
        // Shadow ray straight through the analytical area light rectangle must be occluded.
        assert!(prepared.occluded(
            Ray {
                origin: Vec3::new(offset_x, 2.0, -2.0 + 1e-4),
                dir: Vec3::new(0.0, 0.0, 1.0),
            },
            1.5,
        ));
        // Translated scene shadow ray from wall (y=0,z=-2) to area light (y=2,z=-1) hits blocker (y=1,z=-1.5).
        let out = render_job(&job, &assets).unwrap();
        assert_eq!(out.frame.channels["beauty.R"][0], 0.0);
    }

    #[test]
    fn near_clip_and_specular_aov_and_emissive_routing_and_compare_compat() {
        let (wall_asset, wall_data) = quad_mesh("wall", 4.0);
        let (near_asset, near_data) = quad_mesh("near", 4.0);
        let (em_asset, em_data) = quad_mesh("em", 2.0);
        let job = RenderJob {
            schema_version: SCHEMA_VERSION,
            job_id: "aov-check".into(),
            revision: "r1".into(),
            scene: Scene {
                schema_version: SCHEMA_VERSION,
                id: "aov-scene".into(),
                revision: "s1".into(),
                length_unit: LengthUnit::Meters,
                color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                meshes: vec![wall_asset, near_asset, em_asset],
                materials: vec![
                    Material {
                        id: "metal".into(),
                        revision: "m1".into(),
                        model: MaterialModel::GgxMetallicRoughness {
                            base_color: [0.9, 0.9, 0.9],
                            metallic: 1.0,
                            roughness: 0.25,
                            ior: 1.5,
                        },
                        emission: None,
                    },
                    Material {
                        id: "emit".into(),
                        revision: "m2".into(),
                        model: MaterialModel::Lambert {
                            albedo: [0.0, 0.0, 0.0],
                        },
                        emission: None,
                    },
                ],
                instances: vec![
                    Instance {
                        id: "near_wall".into(),
                        revision: "i0".into(),
                        mesh_id: "near".into(),
                        material_id: "metal".into(),
                        transform: translation(0.0, 0.0, -0.2),
                    },
                    Instance {
                        id: "back_wall".into(),
                        revision: "i1".into(),
                        mesh_id: "wall".into(),
                        material_id: "metal".into(),
                        transform: translation(0.0, 0.0, -3.0),
                    },
                    Instance {
                        id: "em_panel".into(),
                        revision: "i2".into(),
                        mesh_id: "em".into(),
                        material_id: "emit".into(),
                        transform: rot_x_then_translate(PI, 0.0, 2.0, -1.0),
                    },
                ],
                lights: vec![
                    Light {
                        id: "em1".into(),
                        revision: "l1".into(),
                        color: [1.0, 1.0, 1.0],
                        intensity: 4.0,
                        kind: LightKind::Emissive {
                            instance_id: "em_panel".into(),
                        },
                    },
                    Light {
                        id: "em2".into(),
                        revision: "l2".into(),
                        color: [1.0, 1.0, 1.0],
                        intensity: 2.0,
                        kind: LightKind::Emissive {
                            instance_id: "em_panel".into(),
                        },
                    },
                ],
                cameras: vec![Camera {
                    id: "cam".into(),
                    revision: "c1".into(),
                    projection: CameraProjection::Orthographic,
                    transform: identity(),
                    vertical_fov_deg: None,
                    ortho_height: Some(2.0),
                    near_clip: 0.5,
                    far_clip: 20.0,
                    exposure_ev: 0.0,
                    display_window: [0, 0, 2, 2],
                    data_window: [0, 0, 2, 2],
                }],
            },
            camera_id: "cam".into(),
            frame_range: FrameRange {
                start_frame: 1,
                end_frame: 1,
            },
            samples_per_pixel: 8,
            max_path_depth: 3,
            seed: 9,
            budget: base_budget(4, 64),
            output_passes: vec![
                OutputPass {
                    id: "beauty".into(),
                    kind: OutputPassKind::Beauty,
                    color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                },
                OutputPass {
                    id: "emit".into(),
                    kind: OutputPassKind::Emission,
                    color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                },
                OutputPass {
                    id: "dd".into(),
                    kind: OutputPassKind::DirectDiffuse,
                    color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                },
                OutputPass {
                    id: "ds".into(),
                    kind: OutputPassKind::DirectSpecular,
                    color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                },
                OutputPass {
                    id: "idiff".into(),
                    kind: OutputPassKind::IndirectDiffuse,
                    color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                },
                OutputPass {
                    id: "ispec".into(),
                    kind: OutputPassKind::IndirectSpecular,
                    color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                },
                OutputPass {
                    id: "depth".into(),
                    kind: OutputPassKind::Depth,
                    color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                },
            ],
        };
        let assets = RenderAssets {
            meshes: vec![wall_data, near_data, em_data],
            environments: vec![],
        };
        let out = render_job(&job, &assets).unwrap();
        // near_wall at z=-0.2 is clipped by near_clip=0.5, so we hit back_wall or em_panel (>= 1.0).
        assert!(out.frame.channels["depth"].iter().all(|&d| d >= 0.99));
        // Pure metal produces specular, not diffuse.
        assert!(out.frame.channels["ds.R"].iter().any(|&v| v > 0.0));
        assert!(out.frame.channels["dd.R"].iter().all(|&v| v == 0.0));
        // Beauty == emission + direct + indirect across all pixels.
        for i in 0..4 {
            let sum = out.frame.channels["emit.R"][i]
                + out.frame.channels["dd.R"][i]
                + out.frame.channels["ds.R"][i]
                + out.frame.channels["idiff.R"][i]
                + out.frame.channels["ispec.R"][i];
            assert!((out.frame.channels["beauty.R"][i] - sum).abs() < 1e-6);
        }
        // Frame must satisfy crate::compare contract.
        let diff = crate::Difference {
            schema_version: 1,
            revision: "cmp-1".into(),
            threshold: 1e-6,
            reference: out.frame.clone(),
            candidate: out.frame,
            sums: BTreeMap::new(),
        };
        crate::compare(diff).unwrap();
    }

    #[test]
    fn enforces_multiframe_channel_collision_frame_limits_budget_and_sheared_area_light() {
        let (mesh_asset, mesh_data) = quad_mesh("quad", 1.0);
        let assets = RenderAssets {
            meshes: vec![mesh_data],
            environments: vec![],
        };
        let base_job = || RenderJob {
            schema_version: SCHEMA_VERSION,
            job_id: "guard".into(),
            revision: "r1".into(),
            scene: Scene {
                schema_version: SCHEMA_VERSION,
                id: "s".into(),
                revision: "s1".into(),
                length_unit: LengthUnit::Meters,
                color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                meshes: vec![mesh_asset.clone()],
                materials: vec![Material {
                    id: "m".into(),
                    revision: "m1".into(),
                    model: MaterialModel::Lambert {
                        albedo: [0.5, 0.5, 0.5],
                    },
                    emission: None,
                }],
                instances: vec![Instance {
                    id: "i".into(),
                    revision: "i1".into(),
                    mesh_id: "quad".into(),
                    material_id: "m".into(),
                    transform: identity(),
                }],
                lights: vec![],
                cameras: vec![Camera {
                    id: "cam".into(),
                    revision: "c1".into(),
                    projection: CameraProjection::Perspective,
                    transform: identity(),
                    vertical_fov_deg: Some(45.0),
                    ortho_height: None,
                    near_clip: 0.1,
                    far_clip: 50.0,
                    exposure_ev: 0.0,
                    display_window: [0, 0, 2, 2],
                    data_window: [0, 0, 2, 2],
                }],
            },
            camera_id: "cam".into(),
            frame_range: FrameRange {
                start_frame: 1,
                end_frame: 1,
            },
            samples_per_pixel: 1,
            max_path_depth: 1,
            seed: 1,
            budget: base_budget(4, 16),
            output_passes: beauty_pass(),
        };

        // Multi-frame range rejected.
        let mut mf = base_job();
        mf.frame_range.end_frame = 2;
        assert!(render_job(&mf, &assets).is_err());

        // Generated channel name collision rejected.
        let mut dup = base_job();
        dup.output_passes.push(OutputPass {
            id: "beauty.R".into(),
            kind: OutputPassKind::Depth,
            color_space: COLOR_SPACE_SCENE_LINEAR.into(),
        });
        assert!(render_job(&dup, &assets).is_err());

        // Frame contract element limit rejected before allocation.
        let mut big = base_job();
        big.budget = base_budget(512 * 512, 512 * 512);
        big.scene.cameras[0].display_window = [0, 0, 512, 512];
        big.scene.cameras[0].data_window = [0, 0, 512, 512];
        big.output_passes.push(OutputPass {
            id: "albedo".into(),
            kind: OutputPassKind::Albedo,
            color_space: COLOR_SPACE_SCENE_LINEAR.into(),
        });
        assert!(render_job(&big, &assets).is_err());

        // Budget includes scene preparation memory.
        let mut tight = base_job();
        tight.budget.max_memory_bytes = 64;
        assert!(render_job(&tight, &assets).is_err());

        // Deadline check rejects already-expired instants.
        assert!(check_deadline(Some(Instant::now() - Duration::from_millis(1))).is_err());

        // Sheared area light area uses |cx × cy| * w * h.
        let mut sheared = base_job();
        let mut m = identity();
        m[4] = 1.0; // shear x by y; cx=(1,0,0), cy=(1,1,0), |cx × cy|=1.0 (not 1*sqrt(2))
        sheared.scene.lights.push(Light {
            id: "shear_area".into(),
            revision: "l1".into(),
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            kind: LightKind::Area {
                transform: m,
                width: 2.0,
                height: 3.0,
            },
        });
        let prepared = PreparedScene::build(&sheared, &assets, None).unwrap();
        match &prepared.lights[0] {
            PreparedLight::Area(a) => assert!((a.area - 6.0).abs() < 1e-12),
            _ => panic!("expected area light"),
        }
    }
}
