//! Pure planning boundary for an explicitly installed dcc-media-enhance
//! render provider. No filesystem, processes or codec dependencies.
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    pub threads: u32,
    pub memory_mb: u64,
    pub timeout_secs: u64,
    pub max_pixels: u64,
    pub max_input_mb: u64,
    pub max_output_mb: u64,
    pub min_free_disk_mb: u64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Passes {
    pub layer: String,
    pub beauty: String,
    pub albedo: String,
    pub normal: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Artifact {
    pub name: String,
    pub sha256: String,
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub colorspace: String,
    pub alpha: String,
    pub passes: Passes,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub source: Artifact,
    pub output: String,
    pub limits: Limits,
}

#[derive(Debug, Serialize)]
pub struct Job {
    pub schema_version: u32,
    pub operation: &'static str,
    pub media: &'static str,
    pub content: &'static str,
    pub backend: &'static str,
    pub input: String,
    pub output: String,
    pub colorspace: String,
    pub alpha: String,
    pub limits: Limits,
    pub passes: Passes,
}
#[derive(Debug, Serialize)]
pub struct Plan {
    pub schema_version: u32,
    pub revision: String,
    pub required_source_sha256: String,
    pub expected_size: [u32; 2],
    pub status: &'static str,
    pub result_format: &'static str,
    pub job: Job,
}
fn exr(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".exr") else {
        return false;
    };
    let device = stem
        .split('.')
        .next()
        .unwrap_or_default()
        .to_ascii_uppercase();
    let reserved = matches!(device.as_str(), "AUX" | "PRN" | "NUL" | "CON")
        || (device.len() == 4
            && (device.starts_with("COM") || device.starts_with("LPT"))
            && device.as_bytes()[3].is_ascii_digit());
    !reserved
        && name.len() <= 128
        && stem.starts_with(|c: char| c.is_ascii_alphanumeric())
        && stem
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

pub fn plan(r: Request) -> Result<Plan, String> {
    let s = r.source;
    let l = &r.limits;
    if r.schema_version != 1
        || r.revision.trim().is_empty()
        || r.revision.chars().count() > 256
        || !exr(&s.name)
        || !exr(&r.output)
        || s.name.eq_ignore_ascii_case(&r.output)
        || s.sha256.len() != 64
        || !s.sha256.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err("expected separate EXR basenames, revision and source digest".into());
    }
    if s.format != "flat_exr_f32_matching_zero_origin"
        || s.colorspace != "scene-linear"
        || s.alpha != "opaque"
        || s.width == 0
        || s.height == 0
        || u64::from(s.width) * u64::from(s.height) > l.max_pixels
    {
        return Err("expected opaque scene-linear float EXR within pixel budget".into());
    }
    if !(1..=64).contains(&l.threads)
        || !(64..=65536).contains(&l.memory_mb)
        || !(1..=86400).contains(&l.timeout_secs)
        || !(1..=268435456).contains(&l.max_pixels)
        || !(1..=1048576).contains(&l.max_input_mb)
        || !(1..=1048576).contains(&l.max_output_mb)
        || l.min_free_disk_mb > 1048576
    {
        return Err("invalid media resource budget".into());
    }
    let p = &s.passes;
    let names = [&p.beauty, &p.albedo, &p.normal];
    if names.iter().any(|n| n.trim().is_empty())
        || p.beauty == p.albedo
        || p.beauty == p.normal
        || p.albedo == p.normal
        || names
            .into_iter()
            .chain([&p.layer])
            .any(|n| n.len() > 128 || n.chars().any(char::is_control))
    {
        return Err("three distinct render passes and a valid layer are required".into());
    }
    Ok(Plan {
        schema_version: 1,
        revision: r.revision,
        required_source_sha256: s.sha256.to_ascii_lowercase(),
        expected_size: [s.width, s.height],
        status: "plan_only_verify_installed_backend",
        result_format: "opaque_scene_linear_float32_rgba_beauty",
        job: Job {
            schema_version: 1,
            operation: "denoise",
            media: "image",
            content: "render",
            backend: "blender-oidn",
            input: s.name,
            output: r.output,
            colorspace: s.colorspace,
            alpha: s.alpha,
            passes: s.passes,
            limits: r.limits,
        },
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Request {
        serde_json::from_str(include_str!("../../../examples/media/denoise-plan.json")).unwrap()
    }
    #[test]
    fn maps_to_schema_one_without_guessing_passes() {
        let r = fixture();
        let p = plan(r.clone()).unwrap();
        assert_eq!(p.job.passes.normal, r.source.passes.normal);
        assert_eq!(p.job.input, r.source.name);
        assert_eq!(p.job.backend, "blender-oidn");
        assert_eq!(p.job.limits.max_pixels, r.limits.max_pixels);
        assert_eq!(p.required_source_sha256, r.source.sha256)
    }
    #[test]
    fn rejects_unsafe_or_unrepresentable_operations() {
        for i in 0..10 {
            let mut r = fixture();
            match i {
                0 => r.source.format = "multipart".into(),
                1 => r.output = "CON.exr".into(),
                2 => r.output = "../image.exr".into(),
                3 => r.limits.threads = 0,
                4 => r.source.alpha = "straight".into(),
                5 => r.source.passes.albedo = r.source.passes.normal.clone(),
                6 => r.source.colorspace = "srgb".into(),
                7 => r.limits.max_pixels = 1,
                8 => r.source.sha256.clear(),
                _ => r.output = r.source.name.clone(),
            }
            assert!(plan(r).is_err())
        }
    }
}
