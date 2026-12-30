//! Versioned PBR renderer contracts, receipts, and honest capability discovery.
//! Pure in-memory data structures and validation; no BVH, integrator, scheduler,
//! or external IO.

use super::{contains, dimensions, id, Window};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Current contract schema version.
pub const SCHEMA_VERSION: u32 = 1;

/// Only accepted color space for renderer contracts.
pub const COLOR_SPACE_SCENE_LINEAR: &str = "scene_linear";

/// Explicit scene length unit.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LengthUnit {
    Millimeters,
    Centimeters,
    Meters,
    Inches,
    Feet,
}

/// Mesh asset reference (geometry payload is intentionally out of scope for contracts).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshAsset {
    pub id: String,
    pub revision: String,
    pub vertex_count: u64,
    pub triangle_count: u64,
}

/// Supported surface material parameter models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum MaterialModel {
    Lambert {
        albedo: [f64; 3],
    },
    GgxMetallicRoughness {
        base_color: [f64; 3],
        metallic: f64,
        roughness: f64,
        ior: f64,
    },
}

/// Surface material descriptor with stable ID and revision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub id: String,
    pub revision: String,
    pub model: MaterialModel,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emission: Option<[f64; 3]>,
}

/// Supported light source kinds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum LightKind {
    Area {
        transform: [f64; 16],
        width: f64,
        height: f64,
    },
    Environment {
        resource_id: String,
        resource_revision: String,
        rotation_rad: f64,
    },
    Emissive {
        instance_id: String,
    },
}

/// Light descriptor with stable ID and revision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Light {
    pub id: String,
    pub revision: String,
    pub color: [f64; 3],
    pub intensity: f64,
    pub kind: LightKind,
}

/// Supported camera projection types.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraProjection {
    Perspective,
    Orthographic,
}

/// Camera descriptor with explicit display/data windows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    pub id: String,
    pub revision: String,
    pub projection: CameraProjection,
    pub transform: [f64; 16],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vertical_fov_deg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ortho_height: Option<f64>,
    pub near_clip: f64,
    pub far_clip: f64,
    pub exposure_ev: f64,
    pub display_window: Window,
    pub data_window: Window,
}

/// Scene instance referencing a mesh and material by stable ID.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Instance {
    pub id: String,
    pub revision: String,
    pub mesh_id: String,
    pub material_id: String,
    pub transform: [f64; 16],
}

/// Versioned scene description in `scene_linear` space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scene {
    pub schema_version: u32,
    pub id: String,
    pub revision: String,
    pub length_unit: LengthUnit,
    pub color_space: String,
    pub meshes: Vec<MeshAsset>,
    pub materials: Vec<Material>,
    pub instances: Vec<Instance>,
    pub lights: Vec<Light>,
    pub cameras: Vec<Camera>,
}

/// Inclusive frame range (`start_frame..=end_frame`).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameRange {
    pub start_frame: i32,
    pub end_frame: i32,
}

/// Resource and time budgets for a render job.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RenderBudget {
    pub max_pixels: u64,
    pub max_samples: u32,
    pub max_path_depth: u32,
    pub max_memory_bytes: u64,
    pub timeout_ms: u64,
}

/// Output pass semantic kind.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputPassKind {
    Beauty,
    Albedo,
    Normal,
    Depth,
    ObjectId,
    Emission,
    DirectDiffuse,
    DirectSpecular,
    IndirectDiffuse,
    IndirectSpecular,
}

/// Requested output pass in `scene_linear` space.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputPass {
    pub id: String,
    pub kind: OutputPassKind,
    pub color_space: String,
}

/// Versioned render job contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RenderJob {
    pub schema_version: u32,
    pub job_id: String,
    pub revision: String,
    pub scene: Scene,
    pub camera_id: String,
    pub frame_range: FrameRange,
    pub samples_per_pixel: u32,
    pub max_path_depth: u32,
    pub seed: u64,
    pub budget: RenderBudget,
    pub output_passes: Vec<OutputPass>,
}

/// Deterministic summary produced by [`validate_job`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValidatedJobSummary {
    pub schema_version: u32,
    pub job_id: String,
    pub revision: String,
    pub scene_id: String,
    pub scene_revision: String,
    pub camera_id: String,
    pub length_unit: LengthUnit,
    pub color_space: String,
    pub width: u64,
    pub height: u64,
    pub pixel_count: u64,
    pub frame_count: u64,
    pub samples_per_pixel: u32,
    pub max_path_depth: u32,
    pub seed: u64,
    pub output_pass_count: usize,
    pub mesh_count: usize,
    pub material_count: usize,
    pub instance_count: usize,
    pub light_count: usize,
    pub total_pixel_samples: u64,
}

/// Lifecycle state for a render receipt.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RenderStatus {
    Queued,
    Running,
    Cancelled,
    Completed,
    Failed,
}

/// Deterministic progress, cancellation, and checkpoint receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RenderReceipt {
    pub schema_version: u32,
    pub job_id: String,
    pub revision: String,
    pub status: RenderStatus,
    pub samples_completed: u64,
    pub samples_total: u64,
    pub elapsed_ms: u64,
    pub cancelled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Honest capability report for the current renderer crate revision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RenderCapabilities {
    pub schema_version: u32,
    pub contract_validation: bool,
    pub scene_linear_memory_model: bool,
    pub cpu_path_tracer: bool,
    pub gpu_backend: bool,
    pub bsdf_hair: bool,
    pub bsdf_volume: bool,
    pub spectral: bool,
    pub hardware_rt: bool,
    pub supported_color_spaces: Vec<String>,
    pub supported_material_models: Vec<String>,
    pub supported_light_kinds: Vec<String>,
}

/// Returns an honest capability matrix for this crate build.
pub fn capabilities() -> RenderCapabilities {
    RenderCapabilities {
        schema_version: SCHEMA_VERSION,
        contract_validation: true,
        scene_linear_memory_model: true,
        cpu_path_tracer: false,
        gpu_backend: false,
        bsdf_hair: false,
        bsdf_volume: false,
        spectral: false,
        hardware_rt: false,
        supported_color_spaces: vec![COLOR_SPACE_SCENE_LINEAR.into()],
        supported_material_models: vec!["lambert".into(), "ggx_metallic_roughness".into()],
        supported_light_kinds: vec!["area".into(), "environment".into(), "emissive".into()],
    }
}

fn check_id(value: &str, label: &str) -> Result<(), String> {
    if !id(value) {
        return Err(format!("invalid {label}"));
    }
    Ok(())
}

fn check_matrix(m: &[f64; 16], label: &str) -> Result<(), String> {
    if m.iter().any(|v| !v.is_finite()) {
        return Err(format!("non-finite transform in {label}"));
    }
    Ok(())
}

fn check_rgb_unit(rgb: [f64; 3], label: &str) -> Result<(), String> {
    if rgb
        .iter()
        .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
    {
        return Err(format!("{label} must be finite and within [0, 1]"));
    }
    Ok(())
}

fn check_rgb_nonneg(rgb: [f64; 3], label: &str) -> Result<(), String> {
    if rgb.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(format!("{label} must be finite and non-negative"));
    }
    Ok(())
}

fn insert_unique<'a>(
    set: &mut BTreeSet<&'a str>,
    value: &'a str,
    label: &str,
) -> Result<(), String> {
    check_id(value, label)?;
    if !set.insert(value) {
        return Err(format!("duplicate {label}: {value}"));
    }
    Ok(())
}

fn check_color_space(value: &str, label: &str) -> Result<(), String> {
    if value != COLOR_SPACE_SCENE_LINEAR {
        return Err(format!(
            "unsupported color space for {label}: expected {COLOR_SPACE_SCENE_LINEAR}"
        ));
    }
    Ok(())
}

fn validate_material(mat: &Material) -> Result<(), String> {
    check_id(&mat.revision, "material revision")?;
    match &mat.model {
        MaterialModel::Lambert { albedo } => {
            check_rgb_unit(*albedo, "lambert albedo")?;
        }
        MaterialModel::GgxMetallicRoughness {
            base_color,
            metallic,
            roughness,
            ior,
        } => {
            check_rgb_unit(*base_color, "ggx base_color")?;
            if !metallic.is_finite() || !(0.0..=1.0).contains(metallic) {
                return Err("ggx metallic must be finite and within [0, 1]".into());
            }
            if !roughness.is_finite() || !(0.0..=1.0).contains(roughness) {
                return Err("ggx roughness must be finite and within [0, 1]".into());
            }
            if !ior.is_finite() || *ior < 1.0 {
                return Err("ggx ior must be finite and >= 1.0".into());
            }
        }
    }
    if let Some(emission) = mat.emission {
        check_rgb_nonneg(emission, "material emission")?;
    }
    Ok(())
}

fn validate_light(light: &Light, instance_ids: &BTreeSet<&str>) -> Result<(), String> {
    check_id(&light.revision, "light revision")?;
    check_rgb_nonneg(light.color, "light color")?;
    if !light.intensity.is_finite() || light.intensity < 0.0 {
        return Err("light intensity must be finite and non-negative".into());
    }
    match &light.kind {
        LightKind::Area {
            transform,
            width,
            height,
        } => {
            check_matrix(transform, "area light")?;
            if !width.is_finite() || *width <= 0.0 || !height.is_finite() || *height <= 0.0 {
                return Err("area light dimensions must be finite and > 0".into());
            }
        }
        LightKind::Environment {
            resource_id,
            resource_revision,
            rotation_rad,
        } => {
            check_id(resource_id, "environment light resource_id")?;
            check_id(resource_revision, "environment light resource_revision")?;
            if !rotation_rad.is_finite() {
                return Err("environment light rotation_rad must be finite".into());
            }
        }
        LightKind::Emissive { instance_id } => {
            check_id(instance_id, "emissive light instance_id")?;
            if !instance_ids.contains(instance_id.as_str()) {
                return Err(format!(
                    "emissive light references unknown instance: {instance_id}"
                ));
            }
        }
    }
    Ok(())
}

fn validate_camera(cam: &Camera) -> Result<(u64, u64), String> {
    check_id(&cam.revision, "camera revision")?;
    check_matrix(&cam.transform, "camera")?;
    if !cam.near_clip.is_finite() || cam.near_clip <= 0.0 {
        return Err("camera near_clip must be finite and > 0".into());
    }
    if !cam.far_clip.is_finite() || cam.far_clip <= cam.near_clip {
        return Err("camera far_clip must be finite and > near_clip".into());
    }
    if !cam.exposure_ev.is_finite() {
        return Err("camera exposure_ev must be finite".into());
    }
    if let Some(fov) = cam.vertical_fov_deg {
        if !fov.is_finite() {
            return Err("camera vertical_fov_deg must be finite".into());
        }
    }
    if let Some(height) = cam.ortho_height {
        if !height.is_finite() {
            return Err("camera ortho_height must be finite".into());
        }
    }
    match cam.projection {
        CameraProjection::Perspective => {
            let fov = cam
                .vertical_fov_deg
                .ok_or("perspective camera requires vertical_fov_deg")?;
            if !(0.0 < fov && fov < 180.0) {
                return Err("camera vertical_fov_deg must be finite and in (0, 180)".into());
            }
        }
        CameraProjection::Orthographic => {
            let height = cam
                .ortho_height
                .ok_or("orthographic camera requires ortho_height")?;
            if height <= 0.0 {
                return Err("camera ortho_height must be finite and > 0".into());
            }
        }
    }
    dimensions(cam.display_window)?;
    let (w, h) = dimensions(cam.data_window)?;
    if !contains(cam.display_window, cam.data_window) {
        return Err("camera data_window must be contained in display_window".into());
    }
    Ok((w as u64, h as u64))
}

/// Validates a [`RenderJob`] strictly in memory and returns a deterministic summary.
pub fn validate_job(job: &RenderJob) -> Result<ValidatedJobSummary, String> {
    if job.schema_version != SCHEMA_VERSION {
        return Err(format!(
            "unsupported job schema_version: expected {SCHEMA_VERSION}"
        ));
    }
    check_id(&job.job_id, "job_id")?;
    check_id(&job.revision, "job revision")?;

    let scene = &job.scene;
    if scene.schema_version != SCHEMA_VERSION {
        return Err(format!(
            "unsupported scene schema_version: expected {SCHEMA_VERSION}"
        ));
    }
    check_id(&scene.id, "scene id")?;
    check_id(&scene.revision, "scene revision")?;
    check_color_space(&scene.color_space, "scene")?;

    if job.frame_range.start_frame > job.frame_range.end_frame {
        return Err("invalid frame_range: start_frame > end_frame".into());
    }
    let frame_count =
        (i64::from(job.frame_range.end_frame) - i64::from(job.frame_range.start_frame) + 1) as u64;

    let budget = &job.budget;
    if budget.max_pixels == 0
        || budget.max_samples == 0
        || budget.max_path_depth == 0
        || budget.max_memory_bytes == 0
        || budget.timeout_ms == 0
    {
        return Err("render budget fields must all be > 0".into());
    }
    if job.samples_per_pixel == 0 || job.samples_per_pixel > budget.max_samples {
        return Err("samples_per_pixel out of budget".into());
    }
    if job.max_path_depth == 0 || job.max_path_depth > budget.max_path_depth {
        return Err("max_path_depth out of budget".into());
    }

    let mut mesh_ids = BTreeSet::new();
    for mesh in &scene.meshes {
        insert_unique(&mut mesh_ids, &mesh.id, "mesh id")?;
        check_id(&mesh.revision, "mesh revision")?;
        if mesh.vertex_count == 0 || mesh.triangle_count == 0 {
            return Err(format!("mesh {} must have non-zero topology", mesh.id));
        }
    }

    let mut material_ids = BTreeSet::new();
    for mat in &scene.materials {
        insert_unique(&mut material_ids, &mat.id, "material id")?;
        validate_material(mat)?;
    }

    let mut instance_ids = BTreeSet::new();
    for inst in &scene.instances {
        insert_unique(&mut instance_ids, &inst.id, "instance id")?;
        check_id(&inst.revision, "instance revision")?;
        check_matrix(&inst.transform, "instance")?;
        if !mesh_ids.contains(inst.mesh_id.as_str()) {
            return Err(format!(
                "instance {} references unknown mesh: {}",
                inst.id, inst.mesh_id
            ));
        }
        if !material_ids.contains(inst.material_id.as_str()) {
            return Err(format!(
                "instance {} references unknown material: {}",
                inst.id, inst.material_id
            ));
        }
    }

    let mut light_ids = BTreeSet::new();
    for light in &scene.lights {
        insert_unique(&mut light_ids, &light.id, "light id")?;
        validate_light(light, &instance_ids)?;
    }

    let mut camera_ids = BTreeSet::new();
    let mut active_dims: Option<(u64, u64)> = None;
    for cam in &scene.cameras {
        insert_unique(&mut camera_ids, &cam.id, "camera id")?;
        let dims = validate_camera(cam)?;
        if cam.id == job.camera_id {
            active_dims = Some(dims);
        }
    }
    let (width, height) =
        active_dims.ok_or_else(|| format!("job references unknown camera: {}", job.camera_id))?;

    let pixel_count = width
        .checked_mul(height)
        .ok_or("camera pixel count overflow")?;
    if pixel_count > budget.max_pixels {
        return Err("camera pixel count exceeds budget max_pixels".into());
    }

    if job.output_passes.is_empty() {
        return Err("output_passes must not be empty".into());
    }
    let mut pass_ids = BTreeSet::new();
    for pass in &job.output_passes {
        insert_unique(&mut pass_ids, &pass.id, "output pass id")?;
        check_color_space(&pass.color_space, "output pass")?;
    }

    let total_pixel_samples = pixel_count
        .checked_mul(u64::from(job.samples_per_pixel))
        .and_then(|v| v.checked_mul(frame_count))
        .ok_or("total pixel sample count overflow")?;

    Ok(ValidatedJobSummary {
        schema_version: SCHEMA_VERSION,
        job_id: job.job_id.clone(),
        revision: job.revision.clone(),
        scene_id: scene.id.clone(),
        scene_revision: scene.revision.clone(),
        camera_id: job.camera_id.clone(),
        length_unit: scene.length_unit,
        color_space: scene.color_space.clone(),
        width,
        height,
        pixel_count,
        frame_count,
        samples_per_pixel: job.samples_per_pixel,
        max_path_depth: job.max_path_depth,
        seed: job.seed,
        output_pass_count: job.output_passes.len(),
        mesh_count: scene.meshes.len(),
        material_count: scene.materials.len(),
        instance_count: scene.instances.len(),
        light_count: scene.lights.len(),
        total_pixel_samples,
    })
}

/// Validates a [`RenderReceipt`] for internal consistency.
pub fn validate_receipt(receipt: &RenderReceipt) -> Result<(), String> {
    if receipt.schema_version != SCHEMA_VERSION {
        return Err(format!(
            "unsupported receipt schema_version: expected {SCHEMA_VERSION}"
        ));
    }
    check_id(&receipt.job_id, "receipt job_id")?;
    check_id(&receipt.revision, "receipt revision")?;
    if receipt.samples_completed > receipt.samples_total {
        return Err("receipt samples_completed exceeds samples_total".into());
    }
    if let Some(key) = &receipt.checkpoint_key {
        check_id(key, "receipt checkpoint_key")?;
    }
    match receipt.status {
        RenderStatus::Cancelled if !receipt.cancelled => {
            return Err("cancelled receipt must set cancelled=true".into());
        }
        RenderStatus::Completed => {
            if receipt.cancelled {
                return Err("completed receipt must set cancelled=false".into());
            }
            if receipt.samples_completed != receipt.samples_total {
                return Err("completed receipt must finish all samples".into());
            }
            if receipt.error.is_some() {
                return Err("completed receipt must not include an error".into());
            }
        }
        RenderStatus::Failed => {
            let msg = receipt
                .error
                .as_deref()
                .ok_or("failed receipt requires an error message")?;
            if msg.trim().is_empty() {
                return Err("failed receipt error message must not be empty".into());
            }
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_matrix() -> [f64; 16] {
        [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ]
    }

    fn sample_job() -> RenderJob {
        RenderJob {
            schema_version: SCHEMA_VERSION,
            job_id: "job-001".into(),
            revision: "rev-1".into(),
            scene: Scene {
                schema_version: SCHEMA_VERSION,
                id: "scene-001".into(),
                revision: "scene-r1".into(),
                length_unit: LengthUnit::Meters,
                color_space: COLOR_SPACE_SCENE_LINEAR.into(),
                meshes: vec![MeshAsset {
                    id: "mesh-box".into(),
                    revision: "m1".into(),
                    vertex_count: 8,
                    triangle_count: 12,
                }],
                materials: vec![
                    Material {
                        id: "mat-matte".into(),
                        revision: "mt1".into(),
                        model: MaterialModel::Lambert {
                            albedo: [0.5, 0.5, 0.5],
                        },
                        emission: None,
                    },
                    Material {
                        id: "mat-metal".into(),
                        revision: "mt2".into(),
                        model: MaterialModel::GgxMetallicRoughness {
                            base_color: [0.9, 0.7, 0.2],
                            metallic: 1.0,
                            roughness: 0.25,
                            ior: 1.5,
                        },
                        emission: Some([0.0, 0.0, 0.0]),
                    },
                ],
                instances: vec![Instance {
                    id: "inst-box".into(),
                    revision: "i1".into(),
                    mesh_id: "mesh-box".into(),
                    material_id: "mat-metal".into(),
                    transform: identity_matrix(),
                }],
                lights: vec![
                    Light {
                        id: "light-key".into(),
                        revision: "l1".into(),
                        color: [1.0, 0.98, 0.95],
                        intensity: 10.0,
                        kind: LightKind::Area {
                            transform: identity_matrix(),
                            width: 2.0,
                            height: 2.0,
                        },
                    },
                    Light {
                        id: "light-env".into(),
                        revision: "l2".into(),
                        color: [1.0, 1.0, 1.0],
                        intensity: 1.0,
                        kind: LightKind::Environment {
                            resource_id: "env-studio".into(),
                            resource_revision: "e1".into(),
                            rotation_rad: 0.0,
                        },
                    },
                    Light {
                        id: "light-emissive".into(),
                        revision: "l3".into(),
                        color: [1.0, 0.5, 0.2],
                        intensity: 3.0,
                        kind: LightKind::Emissive {
                            instance_id: "inst-box".into(),
                        },
                    },
                ],
                cameras: vec![Camera {
                    id: "cam-main".into(),
                    revision: "c1".into(),
                    projection: CameraProjection::Perspective,
                    transform: identity_matrix(),
                    vertical_fov_deg: Some(45.0),
                    ortho_height: None,
                    near_clip: 0.1,
                    far_clip: 100.0,
                    exposure_ev: 0.0,
                    display_window: [0, 0, 128, 64],
                    data_window: [0, 0, 128, 64],
                }],
            },
            camera_id: "cam-main".into(),
            frame_range: FrameRange {
                start_frame: 1,
                end_frame: 4,
            },
            samples_per_pixel: 16,
            max_path_depth: 4,
            seed: 42,
            budget: RenderBudget {
                max_pixels: 128 * 64,
                max_samples: 64,
                max_path_depth: 8,
                max_memory_bytes: 16 * 1024 * 1024,
                timeout_ms: 5_000,
            },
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
            ],
        }
    }

    #[test]
    fn valid_job_and_json_round_trip() {
        let job = sample_job();
        let json = serde_json::to_string(&job).unwrap();
        let decoded: RenderJob = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, job);

        let summary = validate_job(&decoded).unwrap();
        assert_eq!(summary.schema_version, SCHEMA_VERSION);
        assert_eq!(summary.width, 128);
        assert_eq!(summary.height, 64);
        assert_eq!(summary.pixel_count, 8_192);
        assert_eq!(summary.frame_count, 4);
        assert_eq!(summary.total_pixel_samples, 8_192 * 16 * 4);
        assert_eq!(summary.output_pass_count, 2);
        assert_eq!(summary.light_count, 3);
    }

    #[test]
    fn honest_capabilities_matrix() {
        let caps = capabilities();
        assert!(caps.contract_validation);
        assert!(caps.scene_linear_memory_model);
        assert!(!caps.cpu_path_tracer);
        assert!(!caps.gpu_backend);
        assert!(!caps.bsdf_hair);
        assert!(!caps.bsdf_volume);
        assert!(!caps.spectral);
        assert!(!caps.hardware_rt);
        assert_eq!(caps.supported_color_spaces, vec!["scene_linear"]);

        let json = serde_json::to_string(&caps).unwrap();
        let decoded: RenderCapabilities = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, caps);
    }

    #[test]
    fn rejects_unknown_fields() {
        let mut value = serde_json::to_value(sample_job()).unwrap();
        value["unexpected"] = serde_json::json!(true);
        assert!(serde_json::from_value::<RenderJob>(value).is_err());

        let mut value = serde_json::to_value(sample_job()).unwrap();
        value["scene"]["materials"][0]["model"]["extra"] = serde_json::json!(1);
        assert!(serde_json::from_value::<RenderJob>(value).is_err());
    }

    #[test]
    fn rejects_dangling_references_and_invalid_ranges() {
        let mut job = sample_job();
        job.scene.instances[0].mesh_id = "missing-mesh".into();
        assert!(validate_job(&job).is_err());

        let mut job = sample_job();
        job.scene.instances[0].material_id = "missing-mat".into();
        assert!(validate_job(&job).is_err());

        let mut job = sample_job();
        job.scene.lights[2].kind = LightKind::Emissive {
            instance_id: "missing-inst".into(),
        };
        assert!(validate_job(&job).is_err());

        let mut job = sample_job();
        job.camera_id = "missing-cam".into();
        assert!(validate_job(&job).is_err());

        let mut job = sample_job();
        job.frame_range = FrameRange {
            start_frame: 5,
            end_frame: 2,
        };
        assert!(validate_job(&job).is_err());
    }

    #[test]
    fn rejects_color_space_roughness_budget_and_nonfinite_values() {
        let mut job = sample_job();
        job.scene.color_space = "srgb".into();
        assert!(validate_job(&job).is_err());

        let mut job = sample_job();
        job.output_passes[0].color_space = "acescg".into();
        assert!(validate_job(&job).is_err());

        let mut job = sample_job();
        job.scene.materials[1].model = MaterialModel::GgxMetallicRoughness {
            base_color: [0.5, 0.5, 0.5],
            metallic: 0.5,
            roughness: 1.2,
            ior: 1.5,
        };
        assert!(validate_job(&job).is_err());

        let mut job = sample_job();
        job.scene.materials[0].model = MaterialModel::Lambert {
            albedo: [f64::NAN, 0.5, 0.5],
        };
        assert!(validate_job(&job).is_err());

        let mut job = sample_job();
        job.scene.cameras[0].data_window = [0, 0, 256, 64];
        assert!(validate_job(&job).is_err());

        let mut job = sample_job();
        job.budget.max_pixels = 100;
        assert!(validate_job(&job).is_err());

        let mut job = sample_job();
        job.samples_per_pixel = job.budget.max_samples + 1;
        assert!(validate_job(&job).is_err());

        let mut job = sample_job();
        job.scene.cameras[0].transform[0] = f64::INFINITY;
        assert!(validate_job(&job).is_err());

        let mut job = sample_job();
        job.scene.cameras[0].ortho_height = Some(f64::NAN);
        assert!(validate_job(&job).is_err());

        let mut job = sample_job();
        job.scene.cameras[0].ortho_height = Some(f64::INFINITY);
        assert!(validate_job(&job).is_err());

        let mut job = sample_job();
        job.scene.cameras[0].projection = CameraProjection::Orthographic;
        job.scene.cameras[0].ortho_height = Some(2.0);
        job.scene.cameras[0].vertical_fov_deg = None;
        assert!(validate_job(&job).is_ok());

        job.scene.cameras[0].vertical_fov_deg = Some(f64::INFINITY);
        assert!(validate_job(&job).is_err());

        job.scene.cameras[0].vertical_fov_deg = Some(f64::NAN);
        assert!(validate_job(&job).is_err());
    }

    #[test]
    fn validates_receipts_and_round_trips() {
        let receipt = RenderReceipt {
            schema_version: SCHEMA_VERSION,
            job_id: "job-001".into(),
            revision: "rev-1".into(),
            status: RenderStatus::Running,
            samples_completed: 16,
            samples_total: 64,
            elapsed_ms: 120,
            cancelled: false,
            checkpoint_key: Some("ckpt-001".into()),
            error: None,
        };
        let json = serde_json::to_string(&receipt).unwrap();
        let decoded: RenderReceipt = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, receipt);
        assert!(validate_receipt(&decoded).is_ok());

        let mut bad = receipt.clone();
        bad.samples_completed = 65;
        assert!(validate_receipt(&bad).is_err());

        let mut cancelled = receipt.clone();
        cancelled.status = RenderStatus::Cancelled;
        assert!(validate_receipt(&cancelled).is_err());
        cancelled.cancelled = true;
        assert!(validate_receipt(&cancelled).is_ok());

        let mut completed = receipt.clone();
        completed.status = RenderStatus::Completed;
        assert!(validate_receipt(&completed).is_err());
        completed.samples_completed = 64;
        assert!(validate_receipt(&completed).is_ok());

        let mut failed = receipt;
        failed.status = RenderStatus::Failed;
        assert!(validate_receipt(&failed).is_err());
        failed.error = Some("budget exceeded".into());
        assert!(validate_receipt(&failed).is_ok());
    }
}
