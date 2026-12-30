//! Monocular camera-motion estimation and editable relative camera-track primitive.
//!
//! Pure in-memory, deterministic `f64` geometry kernel with zero OpenUSD dependency.
//! Explicitly records coordinate handedness, lens convention, pixel centers, timebase,
//! scale ambiguity, chosen creative scale, foreground exclusions, and independent
//! held-out reprojection residuals. Never claims absolute metric scale, full scene
//! depth, or physical lens calibration unless explicitly supplied as calibrated input.

use super::id;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Current contract schema version.
pub const SCHEMA_VERSION: u32 = 1;

const MAX_FRAMES: usize = 512;
const MAX_TRACKS: usize = 4096;
const MAX_OBSERVATIONS_PER_FRAME: usize = 4096;
const MAX_BUNDLE_ITERATIONS: usize = 60;

/// Coordinate handedness of the output camera track.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Handedness {
    RightHanded,
    LeftHanded,
}

/// World up axis convention.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpAxis {
    YUp,
    ZUp,
}

/// Camera optical-axis and 3D camera-local coordinate convention.
///
/// Image observations (`FeatureObservation::uv`) always use a top-left image pixel
/// origin (`+u` right, `+v` down) regardless of `LensConvention`; only the 3D
/// camera-local axes change.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LensConvention {
    /// +X right, +Y down, +Z forward (optical axis).
    PinholeOpenCv,
    /// +X right, +Y up, -Z forward (optical axis).
    PinholeOpenGl,
}

/// Image pixel center convention.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PixelCenter {
    /// Integer coordinates lie at pixel corners; centers are at (i + 0.5, j + 0.5).
    HalfInteger,
    /// Integer coordinates lie directly at pixel centers.
    Integer,
}

/// Explicit coordinate and lens conventions carried with every track.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraConvention {
    pub handedness: Handedness,
    pub up_axis: UpAxis,
    pub lens_convention: LensConvention,
    pub pixel_center: PixelCenter,
    pub length_unit_note: String,
}

/// Radial-tangential distortion hypothesis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum DistortionModel {
    None,
    BrownConrady {
        k1: f64,
        k2: f64,
        p1: f64,
        p2: f64,
        #[serde(default)]
        k3: f64,
    },
}

/// Explicit camera intrinsics hypothesis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntrinsicsHypothesis {
    pub focal_length_px: [f64; 2],
    pub principal_point_px: [f64; 2],
    pub image_size: [u32; 2],
    pub distortion: DistortionModel,
    /// False when focal/principal values are an uncalibrated hypothesis.
    pub calibrated: bool,
}

/// Rational frame rate and starting timecode metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Timebase {
    pub fps_num: u32,
    pub fps_den: u32,
    pub start_frame: i32,
}

/// A single tracked 2D feature observation in one frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeatureObservation {
    pub track_id: String,
    /// Observed pixel coordinate in the declared `pixel_center` convention
    /// with a top-left image origin (`+u` right, `+v` down).
    pub uv: [f64; 2],
    /// Tracker confidence in `[0.0, 1.0]`.
    pub confidence: f64,
    /// True when the observation falls inside a foreground exclusion mask.
    #[serde(default)]
    pub is_foreground_masked: bool,
}

/// Observations associated with one video frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameObservations {
    pub frame_index: i32,
    pub timestamp_s: f64,
    pub features: Vec<FeatureObservation>,
}

/// Solver tolerances and rejection thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolveOptions {
    /// Median pixel displacement below which a sequence is classified as static.
    #[serde(default = "default_static_flow_px")]
    pub min_median_flow_px: f64,
    /// Minimum median triangulation angle (degrees) required for non-degenerate parallax.
    #[serde(default = "default_min_parallax_deg")]
    pub min_parallax_deg: f64,
    /// Inlier reprojection error threshold in pixels.
    #[serde(default = "default_reproj_threshold_px")]
    pub reprojection_threshold_px: f64,
    /// Minimum fraction of unmasked observations that must remain inliers.
    #[serde(default = "default_min_inlier_ratio")]
    pub min_inlier_ratio: f64,
    /// Minimum number of unmasked training tracks required to solve.
    #[serde(default = "default_min_tracks")]
    pub min_tracks: usize,
    /// Maximum Gauss-Newton / bundle refinement iterations.
    #[serde(default = "default_max_iterations")]
    pub max_iterations: usize,
    /// Minimum confidence required to include an observation.
    #[serde(default = "default_min_confidence")]
    pub min_confidence: f64,
    /// Rolling-shutter readout time threshold (ms) above which a risk flag is raised.
    #[serde(default = "default_rolling_shutter_warn_ms")]
    pub rolling_shutter_warning_ms: f64,
}

fn default_static_flow_px() -> f64 {
    0.5
}
fn default_min_parallax_deg() -> f64 {
    1.0
}
fn default_reproj_threshold_px() -> f64 {
    2.5
}
fn default_min_inlier_ratio() -> f64 {
    0.5
}
fn default_min_tracks() -> usize {
    8
}
fn default_max_iterations() -> usize {
    20
}
fn default_min_confidence() -> f64 {
    0.1
}
fn default_rolling_shutter_warn_ms() -> f64 {
    5.0
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            min_median_flow_px: default_static_flow_px(),
            min_parallax_deg: default_min_parallax_deg(),
            reprojection_threshold_px: default_reproj_threshold_px(),
            min_inlier_ratio: default_min_inlier_ratio(),
            min_tracks: default_min_tracks(),
            max_iterations: default_max_iterations(),
            min_confidence: default_min_confidence(),
            rolling_shutter_warning_ms: default_rolling_shutter_warn_ms(),
        }
    }
}

/// Top-level request for relative monocular camera tracking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrackRequest {
    pub schema_version: u32,
    pub revision: String,
    pub camera_id: String,
    pub convention: CameraConvention,
    pub intrinsics: IntrinsicsHypothesis,
    pub timebase: Timebase,
    /// Explicit creative scale multiplier applied to the unit-baseline relative translation.
    #[serde(default = "default_creative_scale")]
    pub creative_scale: f64,
    /// Track IDs strictly excluded from estimation and reserved for independent holdout scoring.
    #[serde(default)]
    pub holdout_track_ids: Vec<String>,
    /// Optional sensor rolling-shutter readout duration in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rolling_shutter_readout_ms: Option<f64>,
    #[serde(default)]
    pub options: SolveOptions,
    pub frames: Vec<FrameObservations>,
}

fn default_creative_scale() -> f64 {
    1.0
}

/// Explicit scale status; monocular geometry never silently claims metric scale.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleStatus {
    RelativeUnknownMetric,
}

/// Outcome classification of camera-motion observability and estimation.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotionStatus {
    SolvedRelative,
    RejectedStatic,
    RejectedLowParallax,
    RejectedMovingForeground,
    RejectedUnderconstrained,
}

/// Residual summary statistics in pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReprojectionStats {
    pub count: usize,
    pub median_px: f64,
    pub p95_px: f64,
    pub rmse_px: f64,
    pub max_px: f64,
}

/// Independent held-out correspondence reprojection report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HoldoutReport {
    pub track_count: usize,
    pub total_observations: usize,
    pub scored_observations: usize,
    pub coverage: f64,
    pub stats: Option<ReprojectionStats>,
}

/// Diagnostic flags and measurements explaining acceptance or rejection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackDiagnostics {
    pub median_flow_px: f64,
    pub parallax_deg: f64,
    pub inlier_ratio: f64,
    pub masked_foreground_observations: usize,
    pub rejected_outlier_observations: usize,
    pub low_confidence_observations: usize,
    pub planar_degeneracy_warning: bool,
    pub rolling_shutter_warning: bool,
    pub bundle_iterations: usize,
    pub message: String,
}

/// Solved per-frame camera sample with both W2C and C2W row-major 4x4 matrices.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraFrameSample {
    pub frame_index: i32,
    pub timestamp_s: f64,
    pub valid: bool,
    /// Row-major 4x4 world-to-camera transform in the declared `convention`.
    pub world_to_camera: [f64; 16],
    /// Row-major 4x4 camera-to-world transform (inverse of `world_to_camera`).
    pub camera_to_world: [f64; 16],
    pub focal_length_px: [f64; 2],
    pub principal_point_px: [f64; 2],
    pub inlier_count: usize,
    pub confidence: f64,
    pub reprojection_rmse_px: Option<f64>,
}

/// Triangulated sparse background point in relative scene coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriangulatedPoint {
    pub track_id: String,
    pub position: [f64; 3],
    pub reprojection_rmse_px: f64,
    pub observation_count: usize,
}

/// Versioned output report for relative monocular camera tracking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackReport {
    pub schema_version: u32,
    pub revision: String,
    pub camera_id: String,
    pub status: MotionStatus,
    pub scale_status: ScaleStatus,
    pub scale_ambiguity: bool,
    pub creative_scale: f64,
    pub convention: CameraConvention,
    pub intrinsics: IntrinsicsHypothesis,
    pub timebase: Timebase,
    pub valid_frame_range: Option<[i32; 2]>,
    pub training_residuals: Option<ReprojectionStats>,
    pub holdout: HoldoutReport,
    pub diagnostics: TrackDiagnostics,
    pub frames: Vec<CameraFrameSample>,
    pub points_3d: Vec<TriangulatedPoint>,
}

// ---------- small deterministic linear algebra (f64) ----------

type Vec3 = [f64; 3];
type Mat3 = [[f64; 3]; 3];

fn dot3(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(a: Vec3) -> f64 {
    dot3(a, a).sqrt()
}

fn normalize3(a: Vec3) -> Option<Vec3> {
    let n = norm3(a);
    if !n.is_finite() || n < 1e-12 {
        None
    } else {
        Some([a[0] / n, a[1] / n, a[2] / n])
    }
}

fn sub3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add3(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale3(a: Vec3, s: f64) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn mul_mat3_vec3(m: &Mat3, v: Vec3) -> Vec3 {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mul_mat3(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

fn transpose3(m: &Mat3) -> Mat3 {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

fn det3(m: &Mat3) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn identity3() -> Mat3 {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}

fn skew(w: Vec3) -> Mat3 {
    [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]]
}

/// Rodrigues exponential map SO(3).
fn exp_so3(w: Vec3) -> Mat3 {
    let theta = norm3(w);
    let k = skew(w);
    let k2 = mul_mat3(&k, &k);
    let (a, b) = if theta < 1e-8 {
        (1.0 - theta * theta / 6.0, 0.5 - theta * theta / 24.0)
    } else {
        (theta.sin() / theta, (1.0 - theta.cos()) / (theta * theta))
    };
    let mut r = identity3();
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] += a * k[i][j] + b * k2[i][j];
        }
    }
    r
}

/// Symmetric Jacobi eigendecomposition for an `n x n` matrix.
/// Returns `(eigenvalues, eigenvectors_columns)` sorted in descending eigenvalue order.
fn jacobi_eigen_symmetric(a_in: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a_in.len();
    let mut a = a_in.to_vec();
    let mut v = vec![vec![0.0; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    for _ in 0..(50 * n * n).max(64) {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = 0.0;
        for (i, row) in a.iter().enumerate() {
            for (j, &val) in row.iter().enumerate().skip(i + 1) {
                let av = val.abs();
                if av > max_off {
                    max_off = av;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        #[allow(clippy::needless_range_loop)]
        for i in 0..n {
            if i != p && i != q {
                let aip = a[i][p];
                let aiq = a[i][q];
                a[i][p] = c * aip - s * aiq;
                a[p][i] = a[i][p];
                a[i][q] = s * aip + c * aiq;
                a[q][i] = a[i][q];
            }
        }
        for row in &mut v {
            let vip = row[p];
            let viq = row[q];
            row[p] = c * vip - s * viq;
            row[q] = s * vip + c * viq;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]));
    let evals: Vec<f64> = order.iter().map(|&i| a[i][i]).collect();
    let mut evecs = vec![vec![0.0; n]; n];
    for (col_out, &col_in) in order.iter().enumerate() {
        for r in 0..n {
            evecs[r][col_out] = v[r][col_in];
        }
    }
    (evals, evecs)
}

/// Returns the smallest right singular vector of an `m x n` matrix (`m >= 1`).
fn smallest_right_singular_vector(rows: &[Vec<f64>], n: usize) -> Vec<f64> {
    let mut ata = vec![vec![0.0; n]; n];
    for row in rows {
        for i in 0..n {
            let ri = row[i];
            for j in i..n {
                ata[i][j] += ri * row[j];
            }
        }
    }
    for i in 1..n {
        let (top, bottom) = ata.split_at_mut(i);
        let row_i = &mut bottom[0];
        for (j, cell) in row_i.iter_mut().enumerate().take(i) {
            *cell = top[j][i];
        }
    }
    let (_, evecs) = jacobi_eigen_symmetric(&ata);
    (0..n).map(|r| evecs[r][n - 1]).collect()
}

/// Full 3x3 SVD: `M = U * diag(S) * V^T` with `S[0] >= S[1] >= S[2] >= 0`.
fn svd3(m: &Mat3) -> (Mat3, [f64; 3], Mat3) {
    let mt = transpose3(m);
    let mtm = mul_mat3(&mt, m);
    let mtm_vec: Vec<Vec<f64>> = mtm.iter().map(|r| r.to_vec()).collect();
    let (evals, v_cols) = jacobi_eigen_symmetric(&mtm_vec);

    let mut v = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            v[r][c] = v_cols[r][c];
        }
    }
    if det3(&v) < 0.0 {
        for row in &mut v {
            row[2] = -row[2];
        }
    }

    let s = [
        evals[0].max(0.0).sqrt(),
        evals[1].max(0.0).sqrt(),
        evals[2].max(0.0).sqrt(),
    ];

    let mut u_cols = [[0.0; 3]; 3];
    for c in 0..2 {
        let vc = [v[0][c], v[1][c], v[2][c]];
        let mv = mul_mat3_vec3(m, vc);
        if s[c] > 1e-12 {
            u_cols[c] = [mv[0] / s[c], mv[1] / s[c], mv[2] / s[c]];
        } else {
            u_cols[c] = if c == 0 {
                [1.0, 0.0, 0.0]
            } else {
                let basis = if u_cols[0][0].abs() < 0.9 {
                    [1.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0]
                };
                normalize3(cross3(u_cols[0], basis)).unwrap_or([0.0, 1.0, 0.0])
            };
        }
    }
    u_cols[2] = normalize3(cross3(u_cols[0], u_cols[1])).unwrap_or([0.0, 0.0, 1.0]);

    let mut u = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            u[r][c] = u_cols[c][r];
        }
    }
    (u, s, v)
}

/// Solve `A x = b` via Gaussian elimination with partial pivoting.
fn solve_linear(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut pivot = col;
        let mut max_abs = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            if row[col].abs() > max_abs {
                max_abs = row[col].abs();
                pivot = r;
            }
        }
        if max_abs < 1e-14 || !max_abs.is_finite() {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        let diag = a[col][col];
        let (upper, lower) = a.split_at_mut(col + 1);
        let pivot_row = &upper[col];
        for (offset, row) in lower.iter_mut().enumerate() {
            let r = col + 1 + offset;
            let factor = row[col] / diag;
            row[col] = 0.0;
            for (target, &src) in row[(col + 1)..n].iter_mut().zip(&pivot_row[(col + 1)..n]) {
                *target -= factor * src;
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut sum = b[r];
        for c in (r + 1)..n {
            sum -= a[r][c] * x[c];
        }
        x[r] = sum / a[r][r];
        if !x[r].is_finite() {
            return None;
        }
    }
    Some(x)
}

// ---------- camera pose representation ----------

#[derive(Debug, Clone, Copy)]
struct Pose {
    /// Rotation from world to camera (`p_cam = r * p_world + t`).
    r: Mat3,
    /// Translation in camera frame.
    t: Vec3,
}

impl Pose {
    fn identity() -> Self {
        Self {
            r: identity3(),
            t: [0.0, 0.0, 0.0],
        }
    }

    fn world_to_cam(&self, p: Vec3) -> Vec3 {
        add3(mul_mat3_vec3(&self.r, p), self.t)
    }

    fn cam_center(&self) -> Vec3 {
        let rt = transpose3(&self.r);
        scale3(mul_mat3_vec3(&rt, self.t), -1.0)
    }

    fn projection_matrix(&self) -> [[f64; 4]; 3] {
        [
            [self.r[0][0], self.r[0][1], self.r[0][2], self.t[0]],
            [self.r[1][0], self.r[1][1], self.r[1][2], self.t[1]],
            [self.r[2][0], self.r[2][1], self.r[2][2], self.t[2]],
        ]
    }

    fn to_w2c_matrix(self, creative_scale: f64) -> [f64; 16] {
        let ts = scale3(self.t, creative_scale);
        [
            self.r[0][0],
            self.r[0][1],
            self.r[0][2],
            ts[0], //
            self.r[1][0],
            self.r[1][1],
            self.r[1][2],
            ts[1], //
            self.r[2][0],
            self.r[2][1],
            self.r[2][2],
            ts[2], //
            0.0,
            0.0,
            0.0,
            1.0,
        ]
    }

    fn to_c2w_matrix(self, creative_scale: f64) -> [f64; 16] {
        let rt = transpose3(&self.r);
        let c = scale3(self.cam_center(), creative_scale);
        [
            rt[0][0], rt[0][1], rt[0][2], c[0], //
            rt[1][0], rt[1][1], rt[1][2], c[1], //
            rt[2][0], rt[2][1], rt[2][2], c[2], //
            0.0, 0.0, 0.0, 1.0,
        ]
    }
}

/// Converts a distorted pixel observation (top-left origin: `+u` right, `+v` down)
/// into normalized OpenCV camera-plane `(x, y)` coordinates.
fn undistort_to_normalized(uv: [f64; 2], intr: &IntrinsicsHypothesis) -> [f64; 2] {
    let [fx, fy] = intr.focal_length_px;
    let [cx, cy] = intr.principal_point_px;
    let xd = (uv[0] - cx) / fx;
    let yd = (uv[1] - cy) / fy;

    match intr.distortion {
        DistortionModel::None => [xd, yd],
        DistortionModel::BrownConrady { k1, k2, p1, p2, k3 } => {
            let mut x = xd;
            let mut y = yd;
            for _ in 0..8 {
                let r2 = x * x + y * y;
                let r4 = r2 * r2;
                let r6 = r4 * r2;
                let radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
                if !radial.is_finite() || radial.abs() < 1e-6 {
                    break;
                }
                let dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
                let dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
                let next_x = (xd - dx) / radial;
                let next_y = (yd - dy) / radial;
                if !next_x.is_finite() || !next_y.is_finite() {
                    break;
                }
                x = next_x;
                y = next_y;
            }
            [x, y]
        }
    }
}

/// Projects a 3D world point through internal OpenCV `pose` and `intr` into
/// top-left origin pixel coordinates (`+u` right, `+v` down).
/// Returns `None` if the point is behind or on the camera plane.
fn project_point(p_world: Vec3, pose: &Pose, intr: &IntrinsicsHypothesis) -> Option<[f64; 2]> {
    let pc = pose.world_to_cam(p_world);
    if pc[2] <= 1e-6 || !pc[2].is_finite() {
        return None;
    }
    let x = pc[0] / pc[2];
    let y = pc[1] / pc[2];
    let (xd, yd) = match intr.distortion {
        DistortionModel::None => (x, y),
        DistortionModel::BrownConrady { k1, k2, p1, p2, k3 } => {
            let r2 = x * x + y * y;
            let r4 = r2 * r2;
            let r6 = r4 * r2;
            let radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
            let xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
            let yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
            (xd, yd)
        }
    };
    let [fx, fy] = intr.focal_length_px;
    let [cx, cy] = intr.principal_point_px;
    let u = fx * xd + cx;
    let v = fy * yd + cy;
    if u.is_finite() && v.is_finite() {
        Some([u, v])
    } else {
        None
    }
}

/// Convert a camera pose between OpenCV (`+Y down, +Z forward`) and OpenGL (`+Y up, -Z forward`).
fn pose_to_convention(pose: &Pose, lens: LensConvention) -> Pose {
    match lens {
        LensConvention::PinholeOpenCv => *pose,
        LensConvention::PinholeOpenGl => {
            let flip = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
            Pose {
                r: mul_mat3(&flip, &pose.r),
                t: mul_mat3_vec3(&flip, pose.t),
            }
        }
    }
}

/// Normalized 8-point essential matrix estimation in normalized camera coordinates.
fn estimate_essential_8pt(pairs: &[([f64; 2], [f64; 2])]) -> Option<Mat3> {
    if pairs.len() < 8 {
        return None;
    }
    let mut rows = Vec::with_capacity(pairs.len());
    for &([x1, y1], [x2, y2]) in pairs {
        // Epipolar constraint: x2^T E x1 = 0
        rows.push(vec![
            x2 * x1,
            x2 * y1,
            x2,
            y2 * x1,
            y2 * y1,
            y2,
            x1,
            y1,
            1.0,
        ]);
    }
    let e_vec = smallest_right_singular_vector(&rows, 9);
    let e_raw = [
        [e_vec[0], e_vec[1], e_vec[2]],
        [e_vec[3], e_vec[4], e_vec[5]],
        [e_vec[6], e_vec[7], e_vec[8]],
    ];
    let (u, s, v) = svd3(&e_raw);
    let avg = 0.5 * (s[0] + s[1]);
    if avg < 1e-12 {
        return None;
    }
    let diag = [[avg, 0.0, 0.0], [0.0, avg, 0.0], [0.0, 0.0, 0.0]];
    let vt = transpose3(&v);
    Some(mul_mat3(&u, &mul_mat3(&diag, &vt)))
}

/// Symmetric Sampson squared error for normalized correspondence `(x1, x2)` under `E`.
fn sampson_error_sq(e: &Mat3, x1: [f64; 2], x2: [f64; 2]) -> f64 {
    let v1 = [x1[0], x1[1], 1.0];
    let v2 = [x2[0], x2[1], 1.0];
    let e_x1 = mul_mat3_vec3(e, v1);
    let et = transpose3(e);
    let et_x2 = mul_mat3_vec3(&et, v2);
    let num = dot3(v2, e_x1);
    let denom = e_x1[0] * e_x1[0] + e_x1[1] * e_x1[1] + et_x2[0] * et_x2[0] + et_x2[1] * et_x2[1];
    if denom < 1e-18 || !denom.is_finite() {
        return f64::INFINITY;
    }
    (num * num) / denom
}

/// Bounded deterministic 8-point consensus over normalized correspondences.
/// Evaluates the full set and up to 64 deterministic 8-point samples, selecting
/// the essential matrix with the largest Sampson inlier count (tie-broken by
/// smallest inlier error sum), then refits on the winning inlier set.
fn estimate_essential_consensus(
    pairs: &[([f64; 2], [f64; 2])],
    sampson_thresh_sq: f64,
) -> Option<(Mat3, Vec<bool>)> {
    let n = pairs.len();
    if n < 8 {
        return None;
    }

    let score = |e: &Mat3| -> (usize, f64, Vec<bool>) {
        let mut mask = Vec::with_capacity(n);
        let mut count = 0usize;
        let mut err_sum = 0.0;
        for &(x1, x2) in pairs {
            let err2 = sampson_error_sq(e, x1, x2);
            if err2 <= sampson_thresh_sq {
                mask.push(true);
                count += 1;
                err_sum += err2;
            } else {
                mask.push(false);
            }
        }
        (count, err_sum, mask)
    };

    let mut best: Option<(Mat3, usize, f64, Vec<bool>)> = None;
    let mut consider = |e: Mat3| {
        let (cnt, err_sum, mask) = score(&e);
        let better = match &best {
            None => true,
            Some((_, bc, be, _)) => cnt > *bc || (cnt == *bc && err_sum < *be),
        };
        if better {
            best = Some((e, cnt, err_sum, mask));
        }
    };

    // Fast path candidate: full correspondence set.
    if let Some(e_full) = estimate_essential_8pt(pairs) {
        consider(e_full);
    }

    if n > 8 {
        // Deterministic LCG sampler over unique 8-point subsets (no external RNG).
        let max_trials = 64usize.min(n * 4);
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut sample = Vec::with_capacity(8);
        let mut used = vec![false; n];
        for _ in 0..max_trials {
            sample.clear();
            used.fill(false);
            let mut guard = 0usize;
            while sample.len() < 8 && guard < n * 4 {
                guard += 1;
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let idx = ((state >> 33) as usize) % n;
                if !used[idx] {
                    used[idx] = true;
                    sample.push(pairs[idx]);
                }
            }
            if sample.len() == 8 {
                if let Some(e_cand) = estimate_essential_8pt(&sample) {
                    consider(e_cand);
                }
            }
        }
    }

    let (best_e, best_cnt, best_err, best_mask) = best?;
    if best_cnt >= 8 {
        let inliers: Vec<([f64; 2], [f64; 2])> = pairs
            .iter()
            .zip(best_mask.iter())
            .filter_map(|(&p, &keep)| keep.then_some(p))
            .collect();
        if let Some(e_refit) = estimate_essential_8pt(&inliers) {
            let (rc, re, rmask) = score(&e_refit);
            if rc > best_cnt || (rc == best_cnt && re <= best_err) {
                return Some((e_refit, rmask));
            }
        }
    }
    Some((best_e, best_mask))
}

/// Linear DLT triangulation from two or more normalized observations.
fn triangulate_dlt(obs: &[(&Pose, [f64; 2])]) -> Option<Vec3> {
    if obs.len() < 2 {
        return None;
    }
    let mut rows = Vec::with_capacity(obs.len() * 2);
    for (pose, [x, y]) in obs {
        let p = pose.projection_matrix();
        rows.push(vec![
            x * p[2][0] - p[0][0],
            x * p[2][1] - p[0][1],
            x * p[2][2] - p[0][2],
            x * p[2][3] - p[0][3],
        ]);
        rows.push(vec![
            y * p[2][0] - p[1][0],
            y * p[2][1] - p[1][1],
            y * p[2][2] - p[1][2],
            y * p[2][3] - p[1][3],
        ]);
    }
    let h = smallest_right_singular_vector(&rows, 4);
    if h[3].abs() < 1e-12 {
        return None;
    }
    let pt = [h[0] / h[3], h[1] / h[3], h[2] / h[3]];
    if pt.iter().all(|v| v.is_finite() && v.abs() < 1e6) {
        Some(pt)
    } else {
        None
    }
}

/// Decompose essential matrix into the four `(R, t)` candidates and select by cheirality.
fn decompose_essential_cheirality(
    e: &Mat3,
    pairs: &[([f64; 2], [f64; 2])],
) -> Option<(Pose, usize)> {
    let (u, _, v) = svd3(e);
    let vt = transpose3(&v);
    let w = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let wt = transpose3(&w);

    let r1 = mul_mat3(&u, &mul_mat3(&w, &vt));
    let r2 = mul_mat3(&u, &mul_mat3(&wt, &vt));
    let t_dir = normalize3([u[0][2], u[1][2], u[2][2]])?;
    let t_neg = scale3(t_dir, -1.0);

    let p0 = Pose::identity();
    let mut best: Option<(Pose, usize)> = None;
    for r_cand in [r1, r2] {
        let r = if det3(&r_cand) < 0.0 {
            [
                [-r_cand[0][0], -r_cand[0][1], -r_cand[0][2]],
                [-r_cand[1][0], -r_cand[1][1], -r_cand[1][2]],
                [-r_cand[2][0], -r_cand[2][1], -r_cand[2][2]],
            ]
        } else {
            r_cand
        };
        for t in [t_dir, t_neg] {
            let p1 = Pose { r, t };
            let mut positive = 0usize;
            for &(n0, n1) in pairs {
                if let Some(pt) = triangulate_dlt(&[(&p0, n0), (&p1, n1)]) {
                    let c0 = p0.world_to_cam(pt);
                    let c1 = p1.world_to_cam(pt);
                    if c0[2] > 1e-6 && c1[2] > 1e-6 {
                        positive += 1;
                    }
                }
            }
            if best.is_none_or(|(_, cnt)| positive > cnt) {
                best = Some((p1, positive));
            }
        }
    }
    best
}

/// Computes the maximum pairwise ray angle (degrees) among camera centers viewing `pt`.
fn triangulation_angle_deg(pt: Vec3, centers: &[Vec3]) -> f64 {
    let mut best = 0.0_f64;
    for i in 0..centers.len() {
        let Some(d1) = normalize3(sub3(pt, centers[i])) else {
            continue;
        };
        for c2 in centers.iter().skip(i + 1) {
            let Some(d2) = normalize3(sub3(pt, *c2)) else {
                continue;
            };
            let cos_a = dot3(d1, d2).clamp(-1.0, 1.0);
            let deg = cos_a.acos().to_degrees();
            if deg > best {
                best = deg;
            }
        }
    }
    best
}

/// Convert a world-space point/pose from the internal OpenCV reference gauge
/// (`+X right, +Y down, +Z forward`) into the requested right-handed world up axis.
fn world_up_rotation(up_axis: UpAxis) -> Mat3 {
    match up_axis {
        // 180 deg rotation about X: (x, y, z) -> (x, -y, -z), det = +1.
        // Maps ref camera to (+X right, +Y up, -Z forward).
        UpAxis::YUp => [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
        // +90 deg rotation about X: (x, y, z) -> (x, z, -y), det = +1.
        // Maps ref camera to (+X right, +Y forward, +Z up).
        UpAxis::ZUp => [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
    }
}

/// Returns true if the triangulated 3D point cloud is nearly planar (including
/// tilted planes) based on the ratio of smallest to largest principal std-dev.
fn is_nearly_planar(points: &BTreeMap<String, Vec3>) -> bool {
    let n = points.len();
    if n < 3 {
        return true;
    }
    let inv_n = 1.0 / n as f64;
    let mut mean = [0.0; 3];
    for p in points.values() {
        mean[0] += p[0];
        mean[1] += p[1];
        mean[2] += p[2];
    }
    mean[0] *= inv_n;
    mean[1] *= inv_n;
    mean[2] *= inv_n;

    let mut cov = [[0.0; 3]; 3];
    for p in points.values() {
        let d = [p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]];
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += d[r] * d[c];
            }
        }
    }
    for row in &mut cov {
        for v in row {
            *v *= inv_n;
        }
    }
    let (_, s, _) = svd3(&cov);
    if s[0] < 1e-12 {
        return true;
    }
    (s[2].max(0.0) / s[0]).sqrt() < 0.02
}

/// Minimum inlier count required for a solved frame to be marked valid and exported.
const MIN_FRAME_INLIERS: usize = 4;

/// Damped Gauss-Newton 6-DoF pose refinement (left-multiplicative SE(3) update).
/// Returns `true` if refinement had at least 4 valid projected observations.
fn refine_pose_gn(
    pose: &mut Pose,
    obs: &[(Vec3, [f64; 2])],
    intr: &IntrinsicsHypothesis,
    max_iters: usize,
) -> bool {
    if obs.len() < MIN_FRAME_INLIERS {
        return false;
    }
    let mut succeeded = false;
    let eps = 1e-6;
    let mut lambda = 1e-3;
    for _ in 0..max_iters {
        let mut h = vec![vec![0.0; 6]; 6];
        let mut g = vec![0.0; 6];
        let mut cost = 0.0;
        let mut valid_count = 0usize;

        for &(pt, uv) in obs {
            let Some(pred) = project_point(pt, pose, intr) else {
                continue;
            };
            let r0 = pred[0] - uv[0];
            let r1 = pred[1] - uv[1];
            cost += r0 * r0 + r1 * r1;
            valid_count += 1;

            let mut j_cols = [[0.0; 2]; 6];
            for k in 0..6 {
                let mut delta = [0.0; 6];
                delta[k] = eps;
                let dr = exp_so3([delta[0], delta[1], delta[2]]);
                let cand = Pose {
                    r: mul_mat3(&dr, &pose.r),
                    t: add3(mul_mat3_vec3(&dr, pose.t), [delta[3], delta[4], delta[5]]),
                };
                if let Some(p_eps) = project_point(pt, &cand, intr) {
                    j_cols[k][0] = (p_eps[0] - pred[0]) / eps;
                    j_cols[k][1] = (p_eps[1] - pred[1]) / eps;
                }
            }

            for a in 0..6 {
                g[a] -= j_cols[a][0] * r0 + j_cols[a][1] * r1;
                for b in 0..6 {
                    h[a][b] += j_cols[a][0] * j_cols[b][0] + j_cols[a][1] * j_cols[b][1];
                }
            }
        }
        if valid_count < MIN_FRAME_INLIERS {
            return false;
        }
        succeeded = true;
        for (i, row) in h.iter_mut().enumerate() {
            row[i] += lambda * (row[i].abs().max(1.0));
        }
        let Some(step) = solve_linear(h, g) else {
            return succeeded;
        };
        let dr = exp_so3([step[0], step[1], step[2]]);
        let cand = Pose {
            r: mul_mat3(&dr, &pose.r),
            t: add3(mul_mat3_vec3(&dr, pose.t), [step[3], step[4], step[5]]),
        };
        let mut new_cost = 0.0;
        let mut new_valid = 0usize;
        for &(pt, uv) in obs {
            if let Some(pred) = project_point(pt, &cand, intr) {
                let d0 = pred[0] - uv[0];
                let d1 = pred[1] - uv[1];
                new_cost += d0 * d0 + d1 * d1;
                new_valid += 1;
            }
        }
        if new_valid == valid_count && new_cost <= cost {
            *pose = cand;
            lambda = (lambda * 0.5).max(1e-7);
            if step.iter().map(|v| v * v).sum::<f64>().sqrt() < 1e-8 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e4);
        }
    }
    succeeded
}

/// Damped Gauss-Newton 3D point refinement given fixed camera poses.
fn refine_point_gn(
    pt: &mut Vec3,
    obs: &[(Pose, [f64; 2])],
    intr: &IntrinsicsHypothesis,
    max_iters: usize,
) {
    if obs.len() < 2 {
        return;
    }
    let eps = 1e-6;
    let mut lambda = 1e-3;
    for _ in 0..max_iters {
        let mut h = vec![vec![0.0; 3]; 3];
        let mut g = vec![0.0; 3];
        let mut cost = 0.0;
        let mut valid_count = 0usize;

        for (pose, uv) in obs {
            let Some(pred) = project_point(*pt, pose, intr) else {
                continue;
            };
            let r0 = pred[0] - uv[0];
            let r1 = pred[1] - uv[1];
            cost += r0 * r0 + r1 * r1;
            valid_count += 1;

            let mut j_cols = [[0.0; 2]; 3];
            for k in 0..3 {
                let mut cand_pt = *pt;
                cand_pt[k] += eps;
                if let Some(p_eps) = project_point(cand_pt, pose, intr) {
                    j_cols[k][0] = (p_eps[0] - pred[0]) / eps;
                    j_cols[k][1] = (p_eps[1] - pred[1]) / eps;
                }
            }
            for a in 0..3 {
                g[a] -= j_cols[a][0] * r0 + j_cols[a][1] * r1;
                for b in 0..3 {
                    h[a][b] += j_cols[a][0] * j_cols[b][0] + j_cols[a][1] * j_cols[b][1];
                }
            }
        }
        if valid_count < 2 {
            return;
        }
        for (i, row) in h.iter_mut().enumerate() {
            row[i] += lambda * (row[i].abs().max(1.0));
        }
        let Some(step) = solve_linear(h, g) else {
            return;
        };
        let cand_pt = add3(*pt, [step[0], step[1], step[2]]);
        let mut new_cost = 0.0;
        let mut new_valid = 0usize;
        for (pose, uv) in obs {
            if let Some(pred) = project_point(cand_pt, pose, intr) {
                let d0 = pred[0] - uv[0];
                let d1 = pred[1] - uv[1];
                new_cost += d0 * d0 + d1 * d1;
                new_valid += 1;
            }
        }
        if new_valid == valid_count && new_cost <= cost {
            *pt = cand_pt;
            lambda = (lambda * 0.5).max(1e-7);
            if step.iter().map(|v| v * v).sum::<f64>().sqrt() < 1e-8 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e4);
        }
    }
}

fn compute_stats(mut errors: Vec<f64>) -> Option<ReprojectionStats> {
    if errors.is_empty() {
        return None;
    }
    errors.sort_by(f64::total_cmp);
    let n = errors.len();
    let median_px = if n % 2 == 1 {
        errors[n / 2]
    } else {
        0.5 * (errors[n / 2 - 1] + errors[n / 2])
    };
    let p95_idx = ((95 * n).div_ceil(100)).saturating_sub(1).min(n - 1);
    let p95_px = errors[p95_idx];
    let rmse_px = (errors.iter().map(|e| e * e).sum::<f64>() / n as f64).sqrt();
    let max_px = errors[n - 1];
    Some(ReprojectionStats {
        count: n,
        median_px,
        p95_px,
        rmse_px,
        max_px,
    })
}

fn median(mut values: Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

fn validate_request(req: &TrackRequest) -> Result<(), String> {
    if req.schema_version != SCHEMA_VERSION {
        return Err(format!(
            "unsupported schema_version: expected {SCHEMA_VERSION}"
        ));
    }
    if !id(&req.revision) || !id(&req.camera_id) || !id(&req.convention.length_unit_note) {
        return Err("invalid revision, camera_id, or length_unit_note".into());
    }
    if req.convention.handedness != Handedness::RightHanded {
        return Err("unsupported handedness: only right_handed is supported".into());
    }
    let intr = &req.intrinsics;
    if intr
        .focal_length_px
        .iter()
        .any(|f| !f.is_finite() || *f <= 0.0)
        || intr.principal_point_px.iter().any(|c| !c.is_finite())
        || intr.image_size[0] == 0
        || intr.image_size[1] == 0
    {
        return Err("invalid camera intrinsics hypothesis".into());
    }
    if let DistortionModel::BrownConrady { k1, k2, p1, p2, k3 } = intr.distortion {
        if [k1, k2, p1, p2, k3].iter().any(|v| !v.is_finite()) {
            return Err("non-finite distortion coefficient".into());
        }
    }
    if req.timebase.fps_num == 0 || req.timebase.fps_den == 0 {
        return Err("invalid timebase fps fraction".into());
    }
    if !req.creative_scale.is_finite() || req.creative_scale <= 0.0 {
        return Err("creative_scale must be finite and > 0".into());
    }
    if let Some(rs) = req.rolling_shutter_readout_ms {
        if !rs.is_finite() || rs < 0.0 {
            return Err("rolling_shutter_readout_ms must be finite and >= 0".into());
        }
    }
    let opts = &req.options;
    if !opts.min_median_flow_px.is_finite()
        || opts.min_median_flow_px < 0.0
        || !opts.min_parallax_deg.is_finite()
        || opts.min_parallax_deg < 0.0
        || !opts.reprojection_threshold_px.is_finite()
        || opts.reprojection_threshold_px <= 0.0
        || !opts.min_inlier_ratio.is_finite()
        || !(0.0..=1.0).contains(&opts.min_inlier_ratio)
        || !opts.min_confidence.is_finite()
        || !(0.0..=1.0).contains(&opts.min_confidence)
        || !opts.rolling_shutter_warning_ms.is_finite()
        || opts.rolling_shutter_warning_ms < 0.0
        || opts.max_iterations > MAX_BUNDLE_ITERATIONS
    {
        return Err("invalid solve options".into());
    }
    if req.frames.is_empty() || req.frames.len() > MAX_FRAMES {
        return Err("frame count out of supported bounds".into());
    }

    let mut all_tracks = BTreeSet::new();
    let mut prev_idx: Option<i32> = None;
    let mut prev_ts: Option<f64> = None;
    for frame in &req.frames {
        if let Some(prev) = prev_idx {
            if frame.frame_index <= prev {
                return Err(format!(
                    "frame_index values must be strictly increasing (got {} after {})",
                    frame.frame_index, prev
                ));
            }
        }
        prev_idx = Some(frame.frame_index);
        if !frame.timestamp_s.is_finite() {
            return Err("non-finite frame timestamp_s".into());
        }
        if let Some(prev) = prev_ts {
            if frame.timestamp_s <= prev {
                return Err("frame timestamps must be strictly increasing".into());
            }
        }
        prev_ts = Some(frame.timestamp_s);
        if frame.features.len() > MAX_OBSERVATIONS_PER_FRAME {
            return Err("frame feature count exceeds budget".into());
        }
        let mut frame_tracks = BTreeSet::new();
        for feat in &frame.features {
            if !id(&feat.track_id) {
                return Err("invalid feature track_id".into());
            }
            if !frame_tracks.insert(feat.track_id.as_str()) {
                return Err(format!(
                    "duplicate track_id {} in frame {}",
                    feat.track_id, frame.frame_index
                ));
            }
            all_tracks.insert(feat.track_id.as_str());
            if feat.uv.iter().any(|v| !v.is_finite()) {
                return Err("non-finite feature uv coordinate".into());
            }
            if !feat.confidence.is_finite() || !(0.0..=1.0).contains(&feat.confidence) {
                return Err("feature confidence must be within [0, 1]".into());
            }
        }
    }
    if all_tracks.len() > MAX_TRACKS {
        return Err("total track count exceeds budget".into());
    }
    let mut holdout_seen = BTreeSet::new();
    for hid in &req.holdout_track_ids {
        if !id(hid) || !holdout_seen.insert(hid.as_str()) {
            return Err("invalid or duplicate holdout track_id".into());
        }
    }
    Ok(())
}

fn rejected_report(
    req: &TrackRequest,
    status: MotionStatus,
    holdout_track_count: usize,
    holdout_total_obs: usize,
    diagnostics: TrackDiagnostics,
) -> TrackReport {
    TrackReport {
        schema_version: SCHEMA_VERSION,
        revision: req.revision.clone(),
        camera_id: req.camera_id.clone(),
        status,
        scale_status: ScaleStatus::RelativeUnknownMetric,
        scale_ambiguity: true,
        creative_scale: req.creative_scale,
        convention: req.convention.clone(),
        intrinsics: req.intrinsics.clone(),
        timebase: req.timebase.clone(),
        valid_frame_range: None,
        training_residuals: None,
        holdout: HoldoutReport {
            track_count: holdout_track_count,
            total_observations: holdout_total_obs,
            scored_observations: 0,
            coverage: 0.0,
            stats: None,
        },
        diagnostics,
        frames: Vec::new(),
        points_3d: Vec::new(),
    }
}

type TrackObs = (usize, [f64; 2], [f64; 2]);
type FrameObsMap = BTreeMap<String, ([f64; 2], [f64; 2], f64)>;
type SharedPairItem = (String, [f64; 2], [f64; 2], [f64; 2], [f64; 2]);
type RefPairCandidate = (usize, usize, Vec<SharedPairItem>, f64);

/// Estimates a relative monocular camera track from tracked 2D features.
pub fn track_camera(req: TrackRequest) -> Result<TrackReport, String> {
    validate_request(&req)?;

    let opts = &req.options;
    let intr = &req.intrinsics;
    let lens = req.convention.lens_convention;
    let rolling_shutter_warning = req
        .rolling_shutter_readout_ms
        .is_some_and(|ms| ms > opts.rolling_shutter_warning_ms);

    let holdout_set: BTreeSet<&str> = req.holdout_track_ids.iter().map(String::as_str).collect();

    let mut masked_foreground_observations = 0usize;
    let mut low_confidence_observations = 0usize;
    let mut train_by_frame: Vec<FrameObsMap> = vec![BTreeMap::new(); req.frames.len()];
    let mut holdout_by_track: BTreeMap<String, Vec<TrackObs>> = BTreeMap::new();
    let mut holdout_total_obs = 0usize;

    for (fi, frame) in req.frames.iter().enumerate() {
        for feat in &frame.features {
            if feat.is_foreground_masked {
                masked_foreground_observations += 1;
                continue;
            }
            if feat.confidence < opts.min_confidence {
                low_confidence_observations += 1;
                continue;
            }
            let norm = undistort_to_normalized(feat.uv, intr);
            if holdout_set.contains(feat.track_id.as_str()) {
                holdout_total_obs += 1;
                holdout_by_track
                    .entry(feat.track_id.clone())
                    .or_default()
                    .push((fi, feat.uv, norm));
            } else {
                train_by_frame[fi].insert(feat.track_id.clone(), (feat.uv, norm, feat.confidence));
            }
        }
    }

    if req.frames.len() < 2 {
        return Ok(rejected_report(
            &req,
            MotionStatus::RejectedUnderconstrained,
            holdout_by_track.len(),
            holdout_total_obs,
            TrackDiagnostics {
                median_flow_px: 0.0,
                parallax_deg: 0.0,
                inlier_ratio: 0.0,
                masked_foreground_observations,
                rejected_outlier_observations: 0,
                low_confidence_observations,
                planar_degeneracy_warning: false,
                rolling_shutter_warning,
                bundle_iterations: 0,
                message: "at least two frames are required for monocular camera estimation".into(),
            },
        ));
    }

    // Collect candidate reference frame pairs sorted deterministically by
    // median displacement descending, then shared track count descending.
    let mut candidates: Vec<RefPairCandidate> = Vec::new();
    for i in 0..req.frames.len() {
        for j in (i + 1)..req.frames.len() {
            let mut shared = Vec::new();
            let mut flows = Vec::new();
            for (tid, &(uv0, n0, _)) in &train_by_frame[i] {
                if let Some(&(uv1, n1, _)) = train_by_frame[j].get(tid) {
                    let dx = uv1[0] - uv0[0];
                    let dy = uv1[1] - uv0[1];
                    flows.push((dx * dx + dy * dy).sqrt());
                    shared.push((tid.clone(), uv0, n0, uv1, n1));
                }
            }
            if shared.len() < opts.min_tracks {
                continue;
            }
            let med = median(flows);
            candidates.push((i, j, shared, med));
        }
    }
    candidates.sort_by(|a, b| {
        b.3.total_cmp(&a.3)
            .then_with(|| b.2.len().cmp(&a.2.len()))
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    if candidates.is_empty() {
        return Ok(rejected_report(
            &req,
            MotionStatus::RejectedUnderconstrained,
            holdout_by_track.len(),
            holdout_total_obs,
            TrackDiagnostics {
                median_flow_px: 0.0,
                parallax_deg: 0.0,
                inlier_ratio: 0.0,
                masked_foreground_observations,
                rejected_outlier_observations: 0,
                low_confidence_observations,
                planar_degeneracy_warning: false,
                rolling_shutter_warning,
                bundle_iterations: 0,
                message: "insufficient shared unmasked training tracks across frame pairs".into(),
            },
        ));
    }

    let max_median_flow_px = candidates[0].3;
    if max_median_flow_px < opts.min_median_flow_px {
        return Ok(rejected_report(
            &req,
            MotionStatus::RejectedStatic,
            holdout_by_track.len(),
            holdout_total_obs,
            TrackDiagnostics {
                median_flow_px: max_median_flow_px,
                parallax_deg: 0.0,
                inlier_ratio: 0.0,
                masked_foreground_observations,
                rejected_outlier_observations: 0,
                low_confidence_observations,
                planar_degeneracy_warning: false,
                rolling_shutter_warning,
                bundle_iterations: 0,
                message: "median feature displacement is below static threshold".into(),
            },
        ));
    }

    // Two-view essential matrix estimation with bounded deterministic 8-point
    // Sampson consensus; falls back across candidate pairs so a pure-rotation
    // pair with large flow does not reject an otherwise solvable sequence.
    let avg_f = 0.5 * (intr.focal_length_px[0] + intr.focal_length_px[1]);
    let sampson_thresh_norm = (opts.reprojection_threshold_px * 1.5) / avg_f.max(1.0);
    let sampson_thresh_sq = sampson_thresh_norm * sampson_thresh_norm;

    struct InitPair {
        ref_a: usize,
        ref_b: usize,
        median_flow_px: f64,
        parallax_deg: f64,
        rel_pose: Pose,
        points: BTreeMap<String, Vec3>,
        outlier_track_ids: BTreeSet<String>,
    }

    let mut chosen: Option<InitPair> = None;
    let mut last_status = MotionStatus::RejectedLowParallax;
    let mut last_parallax = 0.0_f64;
    let mut last_msg =
        "insufficient positive-depth correspondences after cheirality check".to_string();

    for (ref_a, ref_b, shared_pair, median_flow_px) in candidates {
        if median_flow_px < opts.min_median_flow_px {
            break;
        }
        let norm_pairs: Vec<([f64; 2], [f64; 2])> =
            shared_pair.iter().map(|p| (p.2, p.4)).collect();
        let Some((e_mat, inlier_mask)) =
            estimate_essential_consensus(&norm_pairs, sampson_thresh_sq)
        else {
            last_status = MotionStatus::RejectedUnderconstrained;
            last_msg = "essential matrix estimation failed (degenerate configuration)".into();
            continue;
        };

        let inlier_norm_pairs: Vec<([f64; 2], [f64; 2])> = norm_pairs
            .iter()
            .zip(inlier_mask.iter())
            .filter_map(|(&p, &keep)| keep.then_some(p))
            .collect();
        let cheirality_pairs = if inlier_norm_pairs.len() >= opts.min_tracks.min(4) {
            &inlier_norm_pairs[..]
        } else {
            &norm_pairs[..]
        };

        let Some((rel_pose, cheirality_ok)) =
            decompose_essential_cheirality(&e_mat, cheirality_pairs)
        else {
            last_status = MotionStatus::RejectedUnderconstrained;
            last_msg = "essential matrix decomposition produced no valid pose".into();
            continue;
        };
        if cheirality_ok < opts.min_tracks.min(4) {
            last_status = MotionStatus::RejectedLowParallax;
            last_msg = "insufficient positive-depth correspondences after cheirality check".into();
            continue;
        }

        let p_a = Pose::identity();
        let p_b = rel_pose;
        let c_a = p_a.cam_center();
        let c_b = p_b.cam_center();
        let use_inlier_filter = inlier_norm_pairs.len() >= opts.min_tracks.min(8);
        let mut points: BTreeMap<String, Vec3> = BTreeMap::new();
        let mut parallax_angles = Vec::new();
        let mut outlier_track_ids: BTreeSet<String> = BTreeSet::new();

        for ((tid, _, n0, _, n1), &is_inlier) in shared_pair.iter().zip(inlier_mask.iter()) {
            if use_inlier_filter && !is_inlier {
                outlier_track_ids.insert(tid.clone());
                continue;
            }
            if let Some(pt) = triangulate_dlt(&[(&p_a, *n0), (&p_b, *n1)]) {
                let ca = p_a.world_to_cam(pt);
                let cb = p_b.world_to_cam(pt);
                if ca[2] > 1e-6 && cb[2] > 1e-6 {
                    parallax_angles.push(triangulation_angle_deg(pt, &[c_a, c_b]));
                    points.insert(tid.clone(), pt);
                }
            }
        }
        let parallax_deg = median(parallax_angles);
        if parallax_deg < opts.min_parallax_deg {
            last_status = MotionStatus::RejectedLowParallax;
            last_parallax = parallax_deg;
            last_msg = "triangulation parallax angle is below minimum threshold".into();
            continue;
        }
        chosen = Some(InitPair {
            ref_a,
            ref_b,
            median_flow_px,
            parallax_deg,
            rel_pose,
            points,
            outlier_track_ids,
        });
        break;
    }

    let Some(init) = chosen else {
        return Ok(rejected_report(
            &req,
            last_status,
            holdout_by_track.len(),
            holdout_total_obs,
            TrackDiagnostics {
                median_flow_px: max_median_flow_px,
                parallax_deg: last_parallax,
                inlier_ratio: 0.0,
                masked_foreground_observations,
                rejected_outlier_observations: 0,
                low_confidence_observations,
                planar_degeneracy_warning: true,
                rolling_shutter_warning,
                bundle_iterations: 0,
                message: last_msg,
            },
        ));
    };

    let ref_a = init.ref_a;
    let ref_b = init.ref_b;
    let median_flow_px = init.median_flow_px;
    let parallax_deg = init.parallax_deg;
    let mut points = init.points;
    let outlier_track_ids = init.outlier_track_ids;

    // Initialize reference pair poses (frame `ref_a` is initial gauge origin; unit baseline).
    let mut poses: Vec<Option<Pose>> = vec![None; req.frames.len()];
    poses[ref_a] = Some(Pose::identity());
    poses[ref_b] = Some(init.rel_pose);

    // Fixed-point loop: register remaining frames and triangulate newly
    // multi-view training tracks until no new frame or 3D point is added.
    let mut train_by_track: BTreeMap<String, Vec<TrackObs>> = BTreeMap::new();
    let mut progress = true;
    while progress {
        progress = false;
        for fi in 0..req.frames.len() {
            if poses[fi].is_some() {
                continue;
            }
            let obs: Vec<(Vec3, [f64; 2])> = train_by_frame[fi]
                .iter()
                .filter_map(|(tid, &(uv, _, _))| points.get(tid).map(|&pt| (pt, uv)))
                .collect();
            if obs.len() < MIN_FRAME_INLIERS {
                continue;
            }
            let nearest = (0..req.frames.len())
                .filter(|&k| poses[k].is_some())
                .min_by_key(|&k| k.abs_diff(fi))
                .unwrap();
            let mut pose = poses[nearest].unwrap();
            if !refine_pose_gn(&mut pose, &obs, intr, 15) {
                continue;
            }
            let inliers = obs
                .iter()
                .filter(|&&(pt, uv)| {
                    project_point(pt, &pose, intr).is_some_and(|p| {
                        ((p[0] - uv[0]).powi(2) + (p[1] - uv[1]).powi(2)).sqrt()
                            <= opts.reprojection_threshold_px * 2.0
                    })
                })
                .count();
            if inliers < MIN_FRAME_INLIERS {
                continue;
            }
            poses[fi] = Some(pose);
            progress = true;
        }

        train_by_track.clear();
        for (fi, map) in train_by_frame.iter().enumerate() {
            if poses[fi].is_some() {
                for (tid, &(uv, norm, _)) in map {
                    train_by_track
                        .entry(tid.clone())
                        .or_default()
                        .push((fi, uv, norm));
                }
            }
        }
        for (tid, obs) in &train_by_track {
            if !points.contains_key(tid) && !outlier_track_ids.contains(tid) && obs.len() >= 2 {
                let dlt_obs: Vec<(&Pose, [f64; 2])> = obs
                    .iter()
                    .filter_map(|(fi, _, norm)| poses[*fi].as_ref().map(|p| (p, *norm)))
                    .collect();
                if let Some(pt) = triangulate_dlt(&dlt_obs) {
                    let all_in_front = dlt_obs.iter().all(|(p, _)| p.world_to_cam(pt)[2] > 1e-6);
                    if all_in_front {
                        points.insert(tid.clone(), pt);
                        progress = true;
                    }
                }
            }
        }
    }

    // Check planar/pure-rotation degeneracy via 3D covariance principal std-dev ratio.
    let planar_degeneracy_warning = is_nearly_planar(&points);

    // Alternating bounded Gauss-Newton bundle adjustment (ref_a stays fixed as world gauge).
    let bundle_iterations = opts.max_iterations;
    for _ in 0..bundle_iterations {
        for (tid, pt) in &mut points {
            if let Some(obs_list) = train_by_track.get(tid) {
                let p_obs: Vec<(Pose, [f64; 2])> = obs_list
                    .iter()
                    .filter_map(|(fi, uv, _)| poses[*fi].map(|p| (p, *uv)))
                    .collect();
                refine_point_gn(pt, &p_obs, intr, 2);
            }
        }
        for (fi, maybe_pose) in poses.iter_mut().enumerate() {
            if fi == ref_a {
                continue;
            }
            let Some(pose) = maybe_pose.as_mut() else {
                continue;
            };
            let obs: Vec<(Vec3, [f64; 2])> = train_by_frame[fi]
                .iter()
                .filter_map(|(tid, &(uv, _, _))| points.get(tid).map(|&pt| (pt, uv)))
                .collect();
            refine_pose_gn(pose, &obs, intr, 2);
        }
    }

    // Normalize relative scale so baseline between `ref_a` and `ref_b` is unit length (1.0).
    let baseline = norm3(sub3(
        poses[ref_b].unwrap().cam_center(),
        poses[ref_a].unwrap().cam_center(),
    ));
    let scale_fix = if baseline > 1e-12 && baseline.is_finite() {
        1.0 / baseline
    } else {
        1.0
    };
    for pose in poses.iter_mut().flatten() {
        pose.t = scale3(pose.t, scale_fix);
    }
    for pt in points.values_mut() {
        *pt = scale3(*pt, scale_fix);
    }

    // Score training observations and reject moving-foreground outliers.
    // Multi-view tracks (>= 2 solved frames) that failed triangulation are counted
    // in the denominator as rejected observations; single-frame tracks are excluded.
    let mut total_train_obs = 0usize;
    let mut inlier_errors = Vec::new();
    let mut rejected_outliers = 0usize;
    let mut per_frame_inliers = vec![0usize; req.frames.len()];
    let mut per_frame_errors: Vec<Vec<f64>> = vec![Vec::new(); req.frames.len()];
    let mut per_track_errors: BTreeMap<String, Vec<f64>> = BTreeMap::new();

    for (fi, map) in train_by_frame.iter().enumerate() {
        let Some(pose) = poses[fi] else {
            continue;
        };
        for (tid, &(uv, _, _)) in map {
            if outlier_track_ids.contains(tid) {
                total_train_obs += 1;
                rejected_outliers += 1;
                continue;
            }
            let Some(&pt) = points.get(tid) else {
                if train_by_track.get(tid).is_some_and(|obs| obs.len() >= 2) {
                    total_train_obs += 1;
                    rejected_outliers += 1;
                }
                continue;
            };
            total_train_obs += 1;
            let err = project_point(pt, &pose, intr)
                .map(|pred| ((pred[0] - uv[0]).powi(2) + (pred[1] - uv[1]).powi(2)).sqrt());
            match err {
                Some(e) if e <= opts.reprojection_threshold_px => {
                    inlier_errors.push(e);
                    per_frame_inliers[fi] += 1;
                    per_frame_errors[fi].push(e);
                    per_track_errors.entry(tid.clone()).or_default().push(e);
                }
                _ => {
                    rejected_outliers += 1;
                }
            }
        }
    }

    let inlier_ratio = if total_train_obs > 0 {
        inlier_errors.len() as f64 / total_train_obs as f64
    } else {
        0.0
    };

    if inlier_ratio < opts.min_inlier_ratio {
        return Ok(rejected_report(
            &req,
            MotionStatus::RejectedMovingForeground,
            holdout_by_track.len(),
            holdout_total_obs,
            TrackDiagnostics {
                median_flow_px,
                parallax_deg,
                inlier_ratio,
                masked_foreground_observations,
                rejected_outlier_observations: rejected_outliers,
                low_confidence_observations,
                planar_degeneracy_warning,
                rolling_shutter_warning,
                bundle_iterations,
                message: "inlier ratio after outlier rejection is below threshold (possible moving foreground)".into(),
            },
        ));
    }

    // Invalidate any frame lacking sufficient reprojection inlier support.
    for (fi, pose_slot) in poses.iter_mut().enumerate() {
        if pose_slot.is_some() && per_frame_inliers[fi] < MIN_FRAME_INLIERS {
            *pose_slot = None;
            per_frame_inliers[fi] = 0;
            per_frame_errors[fi].clear();
        }
    }
    if poses.iter().filter(|p| p.is_some()).count() < 2 {
        return Ok(rejected_report(
            &req,
            MotionStatus::RejectedUnderconstrained,
            holdout_by_track.len(),
            holdout_total_obs,
            TrackDiagnostics {
                median_flow_px,
                parallax_deg,
                inlier_ratio,
                masked_foreground_observations,
                rejected_outlier_observations: rejected_outliers,
                low_confidence_observations,
                planar_degeneracy_warning,
                rolling_shutter_warning,
                bundle_iterations,
                message: "fewer than two frames retained sufficient inlier support".into(),
            },
        ));
    }

    // Independent holdout evaluation: poses remain strictly frozen.
    let mut holdout_errors = Vec::new();
    for obs_list in holdout_by_track.values() {
        let dlt_obs: Vec<(&Pose, [f64; 2])> = obs_list
            .iter()
            .filter_map(|(fi, _, norm)| poses[*fi].as_ref().map(|p| (p, *norm)))
            .collect();
        let Some(mut pt) = triangulate_dlt(&dlt_obs) else {
            continue;
        };
        let gn_obs: Vec<(Pose, [f64; 2])> = obs_list
            .iter()
            .filter_map(|(fi, uv, _)| poses[*fi].map(|p| (p, *uv)))
            .collect();
        refine_point_gn(&mut pt, &gn_obs, intr, 8);
        for (fi, uv, _) in obs_list {
            if let Some(pose) = poses[*fi] {
                if let Some(pred) = project_point(pt, &pose, intr) {
                    let e = ((pred[0] - uv[0]).powi(2) + (pred[1] - uv[1]).powi(2)).sqrt();
                    holdout_errors.push(e);
                }
            }
        }
    }
    let holdout_coverage = if holdout_total_obs > 0 {
        holdout_errors.len() as f64 / holdout_total_obs as f64
    } else {
        0.0
    };
    let holdout = HoldoutReport {
        track_count: holdout_by_track.len(),
        total_observations: holdout_total_obs,
        scored_observations: holdout_errors.len(),
        coverage: holdout_coverage,
        stats: compute_stats(holdout_errors),
    };

    // Rotate the internal OpenCV reference gauge into the requested world up axis
    // while keeping `world_to_camera * point_world == point_cam` invariant.
    let w_up = world_up_rotation(req.convention.up_axis);
    let w_up_t = transpose3(&w_up);
    for pose in poses.iter_mut().flatten() {
        pose.r = mul_mat3(&pose.r, &w_up_t);
    }
    for pt in points.values_mut() {
        *pt = mul_mat3_vec3(&w_up, *pt);
    }

    let mut frame_samples = Vec::with_capacity(req.frames.len());
    let mut valid_indices = Vec::new();
    for (fi, frame) in req.frames.iter().enumerate() {
        if let Some(raw_pose) = poses[fi] {
            let conv_pose = pose_to_convention(&raw_pose, lens);
            let rmse = compute_stats(per_frame_errors[fi].clone()).map(|s| s.rmse_px);
            let denom = train_by_frame[fi].len().max(1) as f64;
            let conf = (per_frame_inliers[fi] as f64 / denom).clamp(0.0, 1.0);
            valid_indices.push(frame.frame_index);
            frame_samples.push(CameraFrameSample {
                frame_index: frame.frame_index,
                timestamp_s: frame.timestamp_s,
                valid: true,
                world_to_camera: conv_pose.to_w2c_matrix(req.creative_scale),
                camera_to_world: conv_pose.to_c2w_matrix(req.creative_scale),
                focal_length_px: intr.focal_length_px,
                principal_point_px: intr.principal_point_px,
                inlier_count: per_frame_inliers[fi],
                confidence: conf,
                reprojection_rmse_px: rmse,
            });
        } else {
            frame_samples.push(CameraFrameSample {
                frame_index: frame.frame_index,
                timestamp_s: frame.timestamp_s,
                valid: false,
                world_to_camera: [
                    1.0, 0.0, 0.0, 0.0, //
                    0.0, 1.0, 0.0, 0.0, //
                    0.0, 0.0, 1.0, 0.0, //
                    0.0, 0.0, 0.0, 1.0,
                ],
                camera_to_world: [
                    1.0, 0.0, 0.0, 0.0, //
                    0.0, 1.0, 0.0, 0.0, //
                    0.0, 0.0, 1.0, 0.0, //
                    0.0, 0.0, 0.0, 1.0,
                ],
                focal_length_px: intr.focal_length_px,
                principal_point_px: intr.principal_point_px,
                inlier_count: 0,
                confidence: 0.0,
                reprojection_rmse_px: None,
            });
        }
    }

    let valid_frame_range = match (
        valid_indices.iter().copied().min(),
        valid_indices.iter().copied().max(),
    ) {
        (Some(start), Some(end)) => Some([start, end]),
        _ => None,
    };

    let points_3d: Vec<TriangulatedPoint> = points
        .into_iter()
        .filter_map(|(tid, pt)| {
            let errs = per_track_errors.get(&tid)?;
            let rmse = compute_stats(errs.clone())?.rmse_px;
            Some(TriangulatedPoint {
                track_id: tid,
                position: scale3(pt, req.creative_scale),
                reprojection_rmse_px: rmse,
                observation_count: errs.len(),
            })
        })
        .collect();

    Ok(TrackReport {
        schema_version: SCHEMA_VERSION,
        revision: req.revision,
        camera_id: req.camera_id,
        status: MotionStatus::SolvedRelative,
        scale_status: ScaleStatus::RelativeUnknownMetric,
        scale_ambiguity: true,
        creative_scale: req.creative_scale,
        convention: req.convention,
        intrinsics: req.intrinsics,
        timebase: req.timebase,
        valid_frame_range,
        training_residuals: compute_stats(inlier_errors),
        holdout,
        diagnostics: TrackDiagnostics {
            median_flow_px,
            parallax_deg,
            inlier_ratio,
            masked_foreground_observations,
            rejected_outlier_observations: rejected_outliers,
            low_confidence_observations,
            planar_degeneracy_warning,
            rolling_shutter_warning,
            bundle_iterations,
            message: "solved relative monocular camera track; metric scale is not claimed".into(),
        },
        frames: frame_samples,
        points_3d,
    })
}

/// Optional camera-only USDA text exporter with zero OpenUSD runtime dependency.
/// Preserves editable transform keyframes, focal hypothesis, and timing metadata.
pub fn export_camera_usda(report: &TrackReport) -> Result<String, String> {
    if report.status != MotionStatus::SolvedRelative || report.frames.is_empty() {
        return Err("cannot export USDA for an unsolved camera track".into());
    }
    let fps = f64::from(report.timebase.fps_num) / f64::from(report.timebase.fps_den);
    let [start, end] = report
        .valid_frame_range
        .ok_or("missing valid_frame_range in solved report")?;
    let up_axis = match report.convention.up_axis {
        UpAxis::YUp => "Y",
        UpAxis::ZUp => "Z",
    };
    let prim_name: String = report
        .camera_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let prim_name = if prim_name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') {
        prim_name
    } else {
        format!("cam_{prim_name}")
    };

    if !matches!(report.intrinsics.distortion, DistortionModel::None) {
        return Err(
            "unsupported distortion model for USDA export: UsdGeomCamera supports pinhole intrinsics only; undistort observations before exporting"
                .into(),
        );
    }

    let h_aperture = 36.0_f64;
    let width = f64::from(report.intrinsics.image_size[0]);
    let height = f64::from(report.intrinsics.image_size[1]);
    let [fx, fy] = report.intrinsics.focal_length_px;
    let [cx, cy] = report.intrinsics.principal_point_px;
    let focal_mm = fx * h_aperture / width;
    let v_aperture = focal_mm * height / fy;
    let h_offset = (width * 0.5 - cx) * (h_aperture / width);
    let v_offset = (cy - height * 0.5) * (v_aperture / height);

    let mut out = String::new();
    out.push_str("#usda 1.0\n(\n");
    out.push_str(&format!("    upAxis = \"{up_axis}\"\n"));
    out.push_str(&format!("    timeCodesPerSecond = {fps:.6}\n"));
    out.push_str(&format!("    startTimeCode = {start}\n"));
    out.push_str(&format!("    endTimeCode = {end}\n"));
    out.push_str("    customLayerData = {\n");
    out.push_str("        string scale_status = \"relative_unknown_metric\"\n");
    out.push_str(&format!(
        "        double creative_scale = {}\n",
        report.creative_scale
    ));
    out.push_str(&format!(
        "        bool intrinsics_calibrated = {}\n",
        report.intrinsics.calibrated
    ));
    out.push_str("    }\n)\n\n");
    out.push_str(&format!("def Camera \"{prim_name}\" (\n"));
    out.push_str("    kind = \"camera\"\n)\n{\n");
    out.push_str(&format!("    float focalLength = {focal_mm:.6}\n"));
    out.push_str(&format!("    float horizontalAperture = {h_aperture:.6}\n"));
    out.push_str(&format!("    float verticalAperture = {v_aperture:.6}\n"));
    out.push_str(&format!(
        "    float horizontalApertureOffset = {h_offset:.6}\n"
    ));
    out.push_str(&format!(
        "    float verticalApertureOffset = {v_offset:.6}\n"
    ));
    out.push_str("    matrix4d xformOp:transform.timeSamples = {\n");

    for f in &report.frames {
        if !f.valid {
            continue;
        }
        // UsdGeomCamera uses local (+X right, +Y up, -Z forward). For OpenCV
        // camera-to-world (+X right, +Y down, +Z forward), right-multiply by
        // diag(1, -1, -1, 1) (negate columns 1 and 2) before transposing for
        // USD row-vector multiplication.
        let m = &f.camera_to_world;
        let s = match report.convention.lens_convention {
            LensConvention::PinholeOpenCv => -1.0,
            LensConvention::PinholeOpenGl => 1.0,
        };
        out.push_str(&format!(
            "        {}: ( ({:.9}, {:.9}, {:.9}, {:.9}), ({:.9}, {:.9}, {:.9}, {:.9}), ({:.9}, {:.9}, {:.9}, {:.9}), ({:.9}, {:.9}, {:.9}, {:.9}) ),\n",
            f.frame_index,
            m[0], m[4], m[8], m[12],
            s * m[1], s * m[5], s * m[9], s * m[13],
            s * m[2], s * m[6], s * m[10], s * m[14],
            m[3], m[7], m[11], m[15],
        ));
    }
    out.push_str("    }\n");
    out.push_str("    uniform token[] xformOpOrder = [\"xformOp:transform\"]\n");
    out.push_str("}\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_convention() -> CameraConvention {
        CameraConvention {
            handedness: Handedness::RightHanded,
            up_axis: UpAxis::YUp,
            lens_convention: LensConvention::PinholeOpenCv,
            pixel_center: PixelCenter::HalfInteger,
            length_unit_note: "relative_scene_units".into(),
        }
    }

    fn default_intrinsics() -> IntrinsicsHypothesis {
        IntrinsicsHypothesis {
            focal_length_px: [800.0, 800.0],
            principal_point_px: [640.0, 360.0],
            image_size: [1280, 720],
            distortion: DistortionModel::None,
            calibrated: false,
        }
    }

    fn synthetic_points() -> Vec<(String, Vec3)> {
        vec![
            ("bg_01".into(), [-1.2, -0.8, 5.0]),
            ("bg_02".into(), [1.1, -0.7, 5.4]),
            ("bg_03".into(), [-1.0, 0.9, 6.2]),
            ("bg_04".into(), [1.3, 0.8, 6.5]),
            ("bg_05".into(), [-0.3, -1.1, 7.1]),
            ("bg_06".into(), [0.4, 1.2, 7.6]),
            ("bg_07".into(), [-1.8, 0.1, 8.2]),
            ("bg_08".into(), [1.7, -0.2, 8.8]),
            ("bg_09".into(), [-0.6, 0.4, 5.8]),
            ("bg_10".into(), [0.6, -0.5, 6.9]),
            ("bg_11".into(), [-0.9, -0.3, 9.2]),
            ("bg_12".into(), [0.9, 0.6, 9.6]),
            ("ho_01".into(), [-0.7, -0.6, 6.0]),
            ("ho_02".into(), [0.8, 0.3, 7.4]),
            ("ho_03".into(), [0.1, 0.9, 8.5]),
        ]
    }

    fn make_pose(yaw_rad: f64, tx: f64, ty: f64, tz: f64) -> Pose {
        Pose {
            r: exp_so3([0.0, yaw_rad, 0.0]),
            t: [tx, ty, tz],
        }
    }

    fn build_synthetic_request(poses: &[Pose], points: &[(String, Vec3)]) -> TrackRequest {
        let intr = default_intrinsics();
        let frames = poses
            .iter()
            .enumerate()
            .map(|(i, pose)| {
                let features = points
                    .iter()
                    .filter_map(|(tid, pt)| {
                        project_point(*pt, pose, &intr).map(|uv| FeatureObservation {
                            track_id: tid.clone(),
                            uv,
                            confidence: 0.95,
                            is_foreground_masked: false,
                        })
                    })
                    .collect();
                FrameObservations {
                    frame_index: i as i32,
                    timestamp_s: i as f64 / 24.0,
                    features,
                }
            })
            .collect();

        TrackRequest {
            schema_version: SCHEMA_VERSION,
            revision: "syn-rev-1".into(),
            camera_id: "cam_main".into(),
            convention: default_convention(),
            intrinsics: intr,
            timebase: Timebase {
                fps_num: 24,
                fps_den: 1,
                start_frame: 0,
            },
            creative_scale: 2.0,
            holdout_track_ids: vec!["ho_01".into(), "ho_02".into(), "ho_03".into()],
            rolling_shutter_readout_ms: Some(1.5),
            options: SolveOptions::default(),
            frames,
        }
    }

    #[test]
    fn solves_synthetic_moving_camera_with_independent_holdout() {
        let poses = [
            make_pose(0.0, 0.0, 0.0, 0.0),
            make_pose(-0.04, -0.35, 0.05, 0.02),
            make_pose(-0.08, -0.75, 0.08, 0.05),
            make_pose(-0.12, -1.15, 0.10, 0.10),
        ];
        let req = build_synthetic_request(&poses, &synthetic_points());
        let report = track_camera(req.clone()).unwrap();

        assert_eq!(report.status, MotionStatus::SolvedRelative);
        assert_eq!(report.scale_status, ScaleStatus::RelativeUnknownMetric);
        assert!(report.scale_ambiguity);
        assert_eq!(report.creative_scale, 2.0);
        assert_eq!(report.valid_frame_range, Some([0, 3]));
        assert_eq!(report.frames.len(), 4);
        assert!(!report.diagnostics.rolling_shutter_warning);

        // Training residuals are tight.
        let train = report.training_residuals.as_ref().unwrap();
        assert!(train.median_px < 0.5, "train median {}", train.median_px);
        assert!(train.p95_px < 1.0, "train p95 {}", train.p95_px);

        // Independent holdout residuals are evaluated without leaking into training.
        assert_eq!(report.holdout.track_count, 3);
        assert_eq!(report.holdout.coverage, 1.0);
        let ho = report.holdout.stats.as_ref().unwrap();
        assert!(ho.median_px < 0.5, "holdout median {}", ho.median_px);
        assert!(ho.p95_px < 1.0, "holdout p95 {}", ho.p95_px);

        // Verify W2C * C2W == I for every frame.
        for f in &report.frames {
            let w = f.world_to_camera;
            let c = f.camera_to_world;
            for r in 0..4 {
                for col in 0..4 {
                    let mut sum = 0.0;
                    for k in 0..4 {
                        sum += w[r * 4 + k] * c[k * 4 + col];
                    }
                    let expected = if r == col { 1.0 } else { 0.0 };
                    assert!((sum - expected).abs() < 1e-9);
                }
            }
        }

        // Deterministic output.
        let report2 = track_camera(req).unwrap();
        assert_eq!(report, report2);

        // Optional camera-only USDA export without OpenUSD dependency.
        let usda = export_camera_usda(&report).unwrap();
        assert!(usda.contains("#usda 1.0"));
        assert!(usda.contains("def Camera \"cam_main\""));
        assert!(usda.contains("relative_unknown_metric"));
        assert!(usda.contains("xformOp:transform.timeSamples"));
    }

    #[test]
    fn rejects_static_camera_sequence() {
        let poses = [
            make_pose(0.0, 0.0, 0.0, 0.0),
            make_pose(0.0, 0.0, 0.0, 0.0),
            make_pose(0.0, 0.0, 0.0, 0.0),
        ];
        let req = build_synthetic_request(&poses, &synthetic_points());
        let report = track_camera(req).unwrap();
        assert_eq!(report.status, MotionStatus::RejectedStatic);
        assert!(report.frames.is_empty());
        assert!(export_camera_usda(&report).is_err());
    }

    #[test]
    fn rejects_low_parallax_pure_rotation() {
        // Pure rotation around camera origin gives zero baseline parallax.
        let poses = [
            make_pose(0.0, 0.0, 0.0, 0.0),
            make_pose(-0.08, 0.0, 0.0, 0.0),
            make_pose(-0.16, 0.0, 0.0, 0.0),
        ];
        let req = build_synthetic_request(&poses, &synthetic_points());
        let report = track_camera(req).unwrap();
        assert!(
            matches!(
                report.status,
                MotionStatus::RejectedLowParallax | MotionStatus::RejectedUnderconstrained
            ),
            "unexpected status: {:?}",
            report.status
        );
        assert!(report.frames.is_empty());
    }

    #[test]
    fn rejects_moving_foreground_dominated_sequence() {
        let poses = [
            make_pose(0.0, 0.0, 0.0, 0.0),
            make_pose(-0.04, -0.4, 0.0, 0.0),
            make_pose(-0.08, -0.8, 0.0, 0.0),
        ];
        let mut req = build_synthetic_request(&poses, &synthetic_points());
        // Corrupt majority of background tracks with inconsistent independent motion.
        for (fi, frame) in req.frames.iter_mut().enumerate() {
            for (ti, feat) in frame.features.iter_mut().enumerate() {
                if !feat.track_id.starts_with("ho_") && ti < 7 {
                    feat.uv[0] += (fi as f64) * (if ti % 2 == 0 { 18.0 } else { -22.0 });
                    feat.uv[1] += (fi as f64) * (if ti % 3 == 0 { -15.0 } else { 14.0 });
                }
            }
        }
        req.options.min_inlier_ratio = 0.7;
        req.options.reprojection_threshold_px = 1.5;
        let report = track_camera(req).unwrap();
        assert_eq!(report.status, MotionStatus::RejectedMovingForeground);
        assert!(report.diagnostics.rejected_outlier_observations > 0);
    }

    #[test]
    fn flags_rolling_shutter_and_excludes_masked_foreground() {
        let poses = [
            make_pose(0.0, 0.0, 0.0, 0.0),
            make_pose(-0.04, -0.4, 0.02, 0.0),
            make_pose(-0.08, -0.8, 0.04, 0.0),
        ];
        let mut req = build_synthetic_request(&poses, &synthetic_points());
        req.rolling_shutter_readout_ms = Some(16.0);
        // Inject a heavily displaced foreground point marked with the exclusion mask.
        for (fi, frame) in req.frames.iter_mut().enumerate() {
            frame.features.push(FeatureObservation {
                track_id: "fg_actor".into(),
                uv: [100.0 + fi as f64 * 120.0, 600.0 - fi as f64 * 80.0],
                confidence: 0.99,
                is_foreground_masked: true,
            });
        }
        let report = track_camera(req).unwrap();
        assert_eq!(report.status, MotionStatus::SolvedRelative);
        assert!(report.diagnostics.rolling_shutter_warning);
        assert_eq!(report.diagnostics.masked_foreground_observations, 3);
        assert!(!report.points_3d.iter().any(|p| p.track_id == "fg_actor"));
    }

    #[test]
    fn rejects_invalid_inputs() {
        let poses = [
            make_pose(0.0, 0.0, 0.0, 0.0),
            make_pose(-0.05, -0.5, 0.0, 0.0),
        ];
        let base = build_synthetic_request(&poses, &synthetic_points());

        let mut bad_ver = base.clone();
        bad_ver.schema_version = 99;
        assert!(track_camera(bad_ver).is_err());

        let mut bad_ts = base.clone();
        bad_ts.frames[1].timestamp_s = bad_ts.frames[0].timestamp_s;
        assert!(track_camera(bad_ts).is_err());

        let mut bad_focal = base.clone();
        bad_focal.intrinsics.focal_length_px[0] = -100.0;
        assert!(track_camera(bad_focal).is_err());

        let mut bad_scale = base;
        bad_scale.creative_scale = 0.0;
        assert!(track_camera(bad_scale).is_err());
    }

    /// Parses `frame_index: ( (r0...), (r1...), (r2...), (r3...) ),` rows from USDA text
    /// and converts each row-vector USD matrix back into a column-vector row-major 4x4 matrix.
    fn parse_usda_c2w_col_vector(usda: &str) -> BTreeMap<i32, [f64; 16]> {
        let mut out = BTreeMap::new();
        for line in usda.lines() {
            let trimmed = line.trim();
            if let Some((idx_str, rest)) = trimmed.split_once(": ( (") {
                if let Ok(fi) = idx_str.trim().parse::<i32>() {
                    let nums: Vec<f64> = rest
                        .replace([')', '(', ','], " ")
                        .split_whitespace()
                        .filter_map(|tok| tok.parse::<f64>().ok())
                        .collect();
                    assert_eq!(nums.len(), 16, "expected 16 matrix entries for frame {fi}");
                    // Transpose row-vector USD matrix back to row-major column-vector C2W.
                    let mut c2w = [0.0; 16];
                    for r in 0..4 {
                        for c in 0..4 {
                            c2w[r * 4 + c] = nums[c * 4 + r];
                        }
                    }
                    out.insert(fi, c2w);
                }
            }
        }
        out
    }

    /// Transforms a world point into camera space given a rigid row-major C2W matrix.
    fn world_to_rigid_cam(c2w: &[f64; 16], p: Vec3) -> Vec3 {
        let dx = p[0] - c2w[3];
        let dy = p[1] - c2w[7];
        let dz = p[2] - c2w[11];
        [
            c2w[0] * dx + c2w[4] * dy + c2w[8] * dz,
            c2w[1] * dx + c2w[5] * dy + c2w[9] * dz,
            c2w[2] * dx + c2w[6] * dy + c2w[10] * dz,
        ]
    }

    fn project_gl_cam_top_left_uv(p_cam: Vec3, intr: &IntrinsicsHypothesis) -> [f64; 2] {
        // In OpenGL/USD camera frame (+X right, +Y up, -Z forward), points in front have z < 0.
        let depth = -p_cam[2];
        let x = p_cam[0] / depth;
        let y = p_cam[1] / depth;
        [
            intr.focal_length_px[0] * x + intr.principal_point_px[0],
            intr.principal_point_px[1] - intr.focal_length_px[1] * y,
        ]
    }

    #[test]
    fn usda_export_reprojects_points_in_usd_camera_frame() {
        let poses = [
            make_pose(0.0, 0.0, 0.0, 0.0),
            make_pose(-0.04, -0.35, 0.05, 0.02),
            make_pose(-0.08, -0.75, 0.08, 0.05),
        ];
        let req = build_synthetic_request(&poses, &synthetic_points());
        let report = track_camera(req.clone()).unwrap();
        assert_eq!(report.status, MotionStatus::SolvedRelative);

        let usda = export_camera_usda(&report).unwrap();
        let c2w_by_frame = parse_usda_c2w_col_vector(&usda);
        assert_eq!(c2w_by_frame.len(), report.frames.len());

        for (fi, frame_obs) in req.frames.iter().enumerate() {
            let c2w_usd = c2w_by_frame[&(fi as i32)];
            for pt in &report.points_3d {
                let p_usd = world_to_rigid_cam(&c2w_usd, pt.position);
                assert!(
                    p_usd[2] < 0.0,
                    "point {} should be in front of USD camera (-Z), got z={}",
                    pt.track_id,
                    p_usd[2]
                );
                let pred = project_gl_cam_top_left_uv(p_usd, &report.intrinsics);
                let obs = frame_obs
                    .features
                    .iter()
                    .find(|f| f.track_id == pt.track_id)
                    .unwrap();
                let err = ((pred[0] - obs.uv[0]).powi(2) + (pred[1] - obs.uv[1]).powi(2)).sqrt();
                assert!(
                    err < 0.5,
                    "USDA reprojection error too high at frame {fi} track {}: {err}",
                    pt.track_id
                );
            }
        }
    }

    #[test]
    fn solves_pinhole_open_gl_with_consistent_reprojection_and_usda_parity() {
        let poses = [
            make_pose(0.0, 0.0, 0.0, 0.0),
            make_pose(-0.04, -0.35, 0.05, 0.02),
            make_pose(-0.08, -0.75, 0.08, 0.05),
        ];
        let req_cv = build_synthetic_request(&poses, &synthetic_points());
        let mut req_gl = req_cv.clone();
        req_gl.convention.lens_convention = LensConvention::PinholeOpenGl;

        let report_cv = track_camera(req_cv).unwrap();
        let report_gl = track_camera(req_gl.clone()).unwrap();
        assert_eq!(report_gl.status, MotionStatus::SolvedRelative);

        // Check W2C_gl * point_3d puts points along -Z and reprojects to top-left uv.
        for (fi, frame) in report_gl.frames.iter().enumerate() {
            let w = frame.world_to_camera;
            let c = frame.camera_to_world;
            for r in 0..4 {
                for col in 0..4 {
                    let mut sum = 0.0;
                    for k in 0..4 {
                        sum += w[r * 4 + k] * c[k * 4 + col];
                    }
                    let expected = if r == col { 1.0 } else { 0.0 };
                    assert!((sum - expected).abs() < 1e-9);
                }
            }
            for pt in &report_gl.points_3d {
                let p = pt.position;
                let p_gl = [
                    w[0] * p[0] + w[1] * p[1] + w[2] * p[2] + w[3],
                    w[4] * p[0] + w[5] * p[1] + w[6] * p[2] + w[7],
                    w[8] * p[0] + w[9] * p[1] + w[10] * p[2] + w[11],
                ];
                assert!(p_gl[2] < 0.0, "OpenGL point must have z < 0");
                let pred = project_gl_cam_top_left_uv(p_gl, &report_gl.intrinsics);
                let obs = req_gl.frames[fi]
                    .features
                    .iter()
                    .find(|f| f.track_id == pt.track_id)
                    .unwrap();
                let err = ((pred[0] - obs.uv[0]).powi(2) + (pred[1] - obs.uv[1]).powi(2)).sqrt();
                assert!(
                    err < 0.5,
                    "OpenGL reprojection error too high at frame {fi} track {}: {err}",
                    pt.track_id
                );
            }
        }

        // OpenCV and OpenGL exports should produce identical UsdGeomCamera transforms.
        let usda_cv = parse_usda_c2w_col_vector(&export_camera_usda(&report_cv).unwrap());
        let usda_gl = parse_usda_c2w_col_vector(&export_camera_usda(&report_gl).unwrap());
        assert_eq!(usda_cv.len(), usda_gl.len());
        for (fi, m_cv) in &usda_cv {
            let m_gl = &usda_gl[fi];
            for k in 0..16 {
                assert!(
                    (m_cv[k] - m_gl[k]).abs() < 1e-6,
                    "USDA mismatch at frame {fi} elem {k}: cv={} gl={}",
                    m_cv[k],
                    m_gl[k]
                );
            }
        }
    }

    #[test]
    fn solves_brown_conrady_distortion_and_guards_singular_undistort() {
        let poses = [
            make_pose(0.0, 0.0, 0.0, 0.0),
            make_pose(-0.04, -0.35, 0.05, 0.02),
            make_pose(-0.08, -0.75, 0.08, 0.05),
        ];
        let mut intr = default_intrinsics();
        intr.distortion = DistortionModel::BrownConrady {
            k1: -0.18,
            k2: 0.04,
            p1: 0.001,
            p2: -0.002,
            k3: 0.0,
        };
        let pts = synthetic_points();
        let frames = poses
            .iter()
            .enumerate()
            .map(|(i, pose)| FrameObservations {
                frame_index: i as i32,
                timestamp_s: i as f64 / 24.0,
                features: pts
                    .iter()
                    .filter_map(|(tid, pt)| {
                        project_point(*pt, pose, &intr).map(|uv| FeatureObservation {
                            track_id: tid.clone(),
                            uv,
                            confidence: 0.95,
                            is_foreground_masked: false,
                        })
                    })
                    .collect(),
            })
            .collect();

        let req = TrackRequest {
            schema_version: SCHEMA_VERSION,
            revision: "syn-bc-1".into(),
            camera_id: "cam_bc".into(),
            convention: default_convention(),
            intrinsics: intr,
            timebase: Timebase {
                fps_num: 24,
                fps_den: 1,
                start_frame: 0,
            },
            creative_scale: 1.0,
            holdout_track_ids: vec!["ho_01".into(), "ho_02".into()],
            rolling_shutter_readout_ms: None,
            options: SolveOptions::default(),
            frames,
        };

        let report = track_camera(req).unwrap();
        assert_eq!(report.status, MotionStatus::SolvedRelative);
        let train = report.training_residuals.as_ref().unwrap();
        assert!(train.median_px < 0.5, "bc train median {}", train.median_px);
        let ho = report.holdout.stats.as_ref().unwrap();
        assert!(ho.median_px < 0.5, "bc holdout median {}", ho.median_px);

        // Extreme radial coefficient where `1 + k1*r2` hits zero must stay finite.
        let mut singular_intr = default_intrinsics();
        singular_intr.distortion = DistortionModel::BrownConrady {
            k1: -4.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
            k3: 0.0,
        };
        let norm = undistort_to_normalized([1040.0, 360.0], &singular_intr);
        assert!(norm[0].is_finite() && norm[1].is_finite());
    }

    #[test]
    fn solves_with_small_number_of_unmasked_moving_foreground_outliers() {
        let poses = [
            make_pose(0.0, 0.0, 0.0, 0.0),
            make_pose(-0.04, -0.35, 0.05, 0.02),
            make_pose(-0.08, -0.75, 0.08, 0.05),
        ];
        let mut req = build_synthetic_request(&poses, &synthetic_points());
        // Inject 2 unmasked moving foreground outlier tracks alongside 12 static background tracks.
        for (fi, frame) in req.frames.iter_mut().enumerate() {
            frame.features.push(FeatureObservation {
                track_id: "unmasked_fg_1".into(),
                uv: [250.0 + fi as f64 * 45.0, 500.0 - fi as f64 * 30.0],
                confidence: 0.95,
                is_foreground_masked: false,
            });
            frame.features.push(FeatureObservation {
                track_id: "unmasked_fg_2".into(),
                uv: [950.0 - fi as f64 * 35.0, 220.0 + fi as f64 * 40.0],
                confidence: 0.95,
                is_foreground_masked: false,
            });
        }
        let report = track_camera(req).unwrap();
        assert_eq!(report.status, MotionStatus::SolvedRelative);
        assert!(report.diagnostics.rejected_outlier_observations >= 4);
        let train = report.training_residuals.as_ref().unwrap();
        assert!(
            train.median_px < 0.5,
            "train median with outliers: {}",
            train.median_px
        );
        let ho = report.holdout.stats.as_ref().unwrap();
        assert!(
            ho.median_px < 0.5,
            "holdout median with outliers: {}",
            ho.median_px
        );
    }

    fn parse_usda_float(usda: &str, name: &str) -> f64 {
        let prefix = format!("float {name} = ");
        for line in usda.lines() {
            if let Some(rest) = line.trim().strip_prefix(&prefix) {
                return rest.trim().parse::<f64>().unwrap();
            }
        }
        panic!("missing USDA attribute {name}");
    }

    #[test]
    fn rejects_left_handed_and_non_increasing_frame_index() {
        let poses = [
            make_pose(0.0, 0.0, 0.0, 0.0),
            make_pose(-0.04, -0.35, 0.05, 0.02),
            make_pose(-0.08, -0.75, 0.08, 0.05),
        ];
        let mut lh_req = build_synthetic_request(&poses, &synthetic_points());
        lh_req.convention.handedness = Handedness::LeftHanded;
        assert!(track_camera(lh_req).is_err());

        let mut bad_idx = build_synthetic_request(&poses, &synthetic_points());
        bad_idx.frames[1].frame_index = 5;
        bad_idx.frames[2].frame_index = 3;
        assert!(track_camera(bad_idx).is_err());
    }

    #[test]
    fn usda_export_preserves_anisotropic_focal_and_principal_point_offset() {
        let poses = [
            make_pose(0.0, 0.0, 0.0, 0.0),
            make_pose(-0.04, -0.35, 0.05, 0.02),
            make_pose(-0.08, -0.75, 0.08, 0.05),
        ];
        let intr = IntrinsicsHypothesis {
            focal_length_px: [900.0, 720.0],
            principal_point_px: [675.0, 330.0],
            image_size: [1280, 720],
            distortion: DistortionModel::None,
            calibrated: true,
        };
        let pts = synthetic_points();
        let frames = poses
            .iter()
            .enumerate()
            .map(|(i, pose)| FrameObservations {
                frame_index: i as i32,
                timestamp_s: i as f64 / 24.0,
                features: pts
                    .iter()
                    .filter_map(|(tid, pt)| {
                        project_point(*pt, pose, &intr).map(|uv| FeatureObservation {
                            track_id: tid.clone(),
                            uv,
                            confidence: 0.95,
                            is_foreground_masked: false,
                        })
                    })
                    .collect(),
            })
            .collect();
        let req = TrackRequest {
            schema_version: SCHEMA_VERSION,
            revision: "syn-aniso-1".into(),
            camera_id: "cam_aniso".into(),
            convention: default_convention(),
            intrinsics: intr.clone(),
            timebase: Timebase {
                fps_num: 24,
                fps_den: 1,
                start_frame: 0,
            },
            creative_scale: 1.0,
            holdout_track_ids: vec!["ho_01".into(), "ho_02".into()],
            rolling_shutter_readout_ms: None,
            options: SolveOptions::default(),
            frames,
        };
        let report = track_camera(req.clone()).unwrap();
        assert_eq!(report.status, MotionStatus::SolvedRelative);

        let usda = export_camera_usda(&report).unwrap();
        let focal_mm = parse_usda_float(&usda, "focalLength");
        let h_ap = parse_usda_float(&usda, "horizontalAperture");
        let v_ap = parse_usda_float(&usda, "verticalAperture");
        let h_off = parse_usda_float(&usda, "horizontalApertureOffset");
        let v_off = parse_usda_float(&usda, "verticalApertureOffset");

        let w = f64::from(intr.image_size[0]);
        let h = f64::from(intr.image_size[1]);
        let fx_rec = focal_mm * w / h_ap;
        let fy_rec = focal_mm * h / v_ap;
        let cx_rec = w * 0.5 - h_off * (w / h_ap);
        let cy_rec = h * 0.5 + v_off * (h / v_ap);
        assert!((fx_rec - intr.focal_length_px[0]).abs() < 1e-2);
        assert!((fy_rec - intr.focal_length_px[1]).abs() < 1e-2);
        assert!((cx_rec - intr.principal_point_px[0]).abs() < 1e-2);
        assert!((cy_rec - intr.principal_point_px[1]).abs() < 1e-2);

        let rec_intr = IntrinsicsHypothesis {
            focal_length_px: [fx_rec, fy_rec],
            principal_point_px: [cx_rec, cy_rec],
            image_size: intr.image_size,
            distortion: DistortionModel::None,
            calibrated: true,
        };
        let c2w_by_frame = parse_usda_c2w_col_vector(&usda);
        for (fi, frame_obs) in req.frames.iter().enumerate() {
            let c2w = c2w_by_frame[&(fi as i32)];
            for pt in &report.points_3d {
                let p_usd = world_to_rigid_cam(&c2w, pt.position);
                let pred = project_gl_cam_top_left_uv(p_usd, &rec_intr);
                let obs = frame_obs
                    .features
                    .iter()
                    .find(|f| f.track_id == pt.track_id)
                    .unwrap();
                let err = ((pred[0] - obs.uv[0]).powi(2) + (pred[1] - obs.uv[1]).powi(2)).sqrt();
                assert!(err < 0.5, "aniso USDA reproj err {err}");
            }
        }
    }

    #[test]
    fn usda_export_rejects_brown_conrady_distortion() {
        let poses = [
            make_pose(0.0, 0.0, 0.0, 0.0),
            make_pose(-0.04, -0.35, 0.05, 0.02),
            make_pose(-0.08, -0.75, 0.08, 0.05),
        ];
        let mut intr = default_intrinsics();
        intr.distortion = DistortionModel::BrownConrady {
            k1: -0.15,
            k2: 0.03,
            p1: 0.0,
            p2: 0.0,
            k3: 0.0,
        };
        let pts = synthetic_points();
        let frames = poses
            .iter()
            .enumerate()
            .map(|(i, pose)| FrameObservations {
                frame_index: i as i32,
                timestamp_s: i as f64 / 24.0,
                features: pts
                    .iter()
                    .filter_map(|(tid, pt)| {
                        project_point(*pt, pose, &intr).map(|uv| FeatureObservation {
                            track_id: tid.clone(),
                            uv,
                            confidence: 0.95,
                            is_foreground_masked: false,
                        })
                    })
                    .collect(),
            })
            .collect();
        let req = TrackRequest {
            schema_version: SCHEMA_VERSION,
            revision: "syn-bc-usda-1".into(),
            camera_id: "cam_bc_usda".into(),
            convention: default_convention(),
            intrinsics: intr,
            timebase: Timebase {
                fps_num: 24,
                fps_den: 1,
                start_frame: 0,
            },
            creative_scale: 1.0,
            holdout_track_ids: vec!["ho_01".into()],
            rolling_shutter_readout_ms: None,
            options: SolveOptions::default(),
            frames,
        };
        let report = track_camera(req).unwrap();
        assert_eq!(report.status, MotionStatus::SolvedRelative);
        assert!(export_camera_usda(&report).is_err());
    }

    #[test]
    fn invalidates_frame_without_inlier_support_and_excludes_from_usda() {
        let poses = [
            make_pose(0.0, 0.0, 0.0, 0.0),
            make_pose(-0.04, -0.35, 0.05, 0.02),
            make_pose(-0.08, -0.75, 0.08, 0.05),
            make_pose(-0.12, -1.15, 0.10, 0.10),
        ];
        let mut req = build_synthetic_request(&poses, &synthetic_points());
        // Keep 5 inconsistently corrupted training observations in frame 3:
        // fewer than `min_tracks` (so frame 3 is never picked as a reference pair)
        // yet >= MIN_FRAME_INLIERS (so it enters pose refinement and must be
        // invalidated when inlier support falls below MIN_FRAME_INLIERS).
        req.frames[3]
            .features
            .retain(|f| !f.track_id.starts_with("ho_"));
        req.frames[3].features.truncate(5);
        for (ti, feat) in req.frames[3].features.iter_mut().enumerate() {
            let sign_x = if ti % 2 == 0 { 1.0 } else { -1.0 };
            let sign_y = if ti % 3 == 0 { -1.0 } else { 1.0 };
            feat.uv[0] += sign_x * (180.0 + ti as f64 * 25.0);
            feat.uv[1] += sign_y * (150.0 + ti as f64 * 17.0);
        }
        req.options.min_inlier_ratio = 0.5;
        let report = track_camera(req).unwrap();
        assert_eq!(report.status, MotionStatus::SolvedRelative);
        assert!(!report.frames[3].valid);
        assert_eq!(report.frames[3].inlier_count, 0);
        assert_eq!(report.valid_frame_range, Some([0, 2]));
        let usda = export_camera_usda(&report).unwrap();
        let c2w = parse_usda_c2w_col_vector(&usda);
        assert!(!c2w.contains_key(&3));
        assert_eq!(c2w.len(), 3);
    }

    #[test]
    fn detects_tilted_plane_degeneracy_warning() {
        // Points lie strictly on a tilted plane (z = 6.0 + 0.8*x + 0.3*y)
        // which has large depth spread along Z yet zero thickness off-plane.
        let mut tilted = BTreeMap::new();
        for i in 0..12 {
            let x = -1.5 + (i % 4) as f64;
            let y = -1.0 + (i / 4) as f64;
            let z = 6.0 + 0.8 * x + 0.3 * y;
            tilted.insert(format!("p_{i}"), [x, y, z]);
        }
        assert!(is_nearly_planar(&tilted));
    }

    #[test]
    fn recovers_when_highest_flow_pair_is_pure_rotation() {
        // Frame 0 and Frame 1 differ by pure large yaw (high flow, zero parallax);
        // Frame 2 translates laterally relative to Frame 0/1 giving valid parallax.
        let poses = [
            make_pose(0.0, 0.0, 0.0, 0.0),
            make_pose(-0.22, 0.0, 0.0, 0.0),
            make_pose(-0.04, -0.8, 0.05, 0.02),
            make_pose(-0.08, -1.5, 0.08, 0.05),
        ];
        let req = build_synthetic_request(&poses, &synthetic_points());
        let report = track_camera(req).unwrap();
        assert_eq!(report.status, MotionStatus::SolvedRelative);
        assert!(report.valid_frame_range.is_some());
    }
}
