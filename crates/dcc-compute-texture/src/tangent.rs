//! Validate authored tangent frames without welding corners or synthesizing tangents.
use crate::{ColorSpace, NormalConvention};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

type V = [f64; 3];

#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Audit {
    pub schema_version: u32,
    pub revision: String,
    pub source_uv_set: String,
    pub texture_uv_set: String,
    pub color_space: ColorSpace,
    pub convention: NormalConvention,
    pub expected_convention: NormalConvention,
    pub basis_tolerance: f64,
    pub uv_area_epsilon: f64,
    pub max_error_degrees: f64,
    pub corners: Vec<Corner>,
}
#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Corner {
    pub face_id: String,
    pub corner_id: String,
    pub triangle_uv: [[f64; 2]; 3],
    pub normal: V,
    pub tangent: V,
    pub handedness: i8,
    pub encoded_rgb: V,
    pub reference_normal: V,
}
#[derive(Debug, Serialize)]
pub struct Finding {
    pub face_id: String,
    pub corner_id: String,
    pub bitangent: Option<V>,
    pub decoded_normal: Option<V>,
    pub angular_error_degrees: Option<f64>,
    pub issues: Vec<&'static str>,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub source_uv_set: String,
    pub texture_uv_set: String,
    pub convention: NormalConvention,
    pub expected_convention: NormalConvention,
    pub color_space: ColorSpace,
    pub max_error_degrees: f64,
    pub basis_tolerance: f64,
    pub uv_area_epsilon: f64,
    pub unscored: usize,
    pub failed: usize,
    pub corners: Vec<Finding>,
}
fn dot(a: V, b: V) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn length(v: V) -> f64 {
    v[0].hypot(v[1]).hypot(v[2])
}
fn evaluate(c: &Corner, r: &Audit) -> Finding {
    let mut f = Finding {
        face_id: c.face_id.clone(),
        corner_id: c.corner_id.clone(),
        bitangent: None,
        decoded_normal: None,
        angular_error_degrees: None,
        issues: vec![],
    };
    if r.source_uv_set != r.texture_uv_set {
        f.issues.push("uv_set_mismatch")
    }
    if r.color_space != ColorSpace::Linear {
        f.issues.push("nonlinear_normal_map")
    }
    if r.convention != r.expected_convention {
        f.issues.push("convention_mismatch")
    }
    if !matches!(c.handedness, -1 | 1) {
        f.issues.push("invalid_handedness")
    }
    let [a, b, d] = c.triangle_uv;
    let area = (b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0]);
    if !area.is_finite() || area.abs() <= r.uv_area_epsilon {
        f.issues.push("degenerate_uv")
    }
    if [c.normal, c.tangent, c.reference_normal].iter().any(|v| {
        let n = length(*v);
        !n.is_finite() || (n - 1.).abs() > r.basis_tolerance
    }) {
        f.issues.push("invalid_unit_vector")
    }
    if dot(c.normal, c.tangent).abs() > r.basis_tolerance {
        f.issues.push("non_orthogonal_basis")
    }
    if !c.encoded_rgb.iter().all(|v| (0.0..=1.).contains(v)) {
        f.issues.push("invalid_sample")
    }
    if !f.issues.is_empty() {
        return f;
    }
    // Validate the supplied basis first. Remove f32 length roundoff only
    // after that check so invalid input cannot turn into a passing sample.
    let n = c.normal.map(|x| x / length(c.normal));
    let t = c.tangent.map(|x| x / length(c.tangent));
    let raw = cross(n, t);
    let b = raw.map(|x| x * f64::from(c.handedness) / length(raw));
    f.bitangent = Some(b);
    let [x, y, z] = c.encoded_rgb.map(|v| 2. * v - 1.);
    // y_sign is the *height derivative* convention, opposite to RGB decode.
    let y = -r.convention.y_sign() * y;
    let v: V = std::array::from_fn(|i| x * t[i] + y * b[i] + z * n[i]);
    let norm = length(v);
    if norm < 1e-12 {
        f.issues.push("zero_decoded_normal");
        return f;
    }
    let decoded = v.map(|x| x / norm);
    let angle = length(cross(decoded, c.reference_normal))
        .atan2(dot(decoded, c.reference_normal))
        .to_degrees();
    f.decoded_normal = Some(decoded);
    f.angular_error_degrees = Some(angle);
    if angle > r.max_error_degrees {
        f.issues.push("angular_error")
    }
    f
}

pub fn audit(r: Audit) -> Result<Report, String> {
    let valid = |s: &str| !s.trim().is_empty() && s.len() <= 256;
    if r.schema_version != 1
        || !valid(&r.revision)
        || !valid(&r.source_uv_set)
        || !valid(&r.texture_uv_set)
        || !(1..=65536).contains(&r.corners.len())
        || !(0.0..=180.).contains(&r.max_error_degrees)
        || !(1e-15..=0.01).contains(&r.basis_tolerance)
        || !r.uv_area_epsilon.is_finite()
        || r.uv_area_epsilon < 0.
    {
        return Err(
            "invalid schema, revision, set identity, corner count or audit tolerance".into(),
        );
    }
    let mut seen = BTreeSet::new();
    let mut corners = Vec::with_capacity(r.corners.len());
    for c in &r.corners {
        if !valid(&c.face_id) || !valid(&c.corner_id) || !seen.insert((&c.face_id, &c.corner_id)) {
            return Err("missing or duplicate face/corner identity".into());
        }
        corners.push(evaluate(c, &r))
    }
    Ok(Report {
        schema_version: 1,
        revision: r.revision,
        source_uv_set: r.source_uv_set,
        texture_uv_set: r.texture_uv_set,
        color_space: r.color_space,
        convention: r.convention,
        expected_convention: r.expected_convention,
        max_error_degrees: r.max_error_degrees,
        basis_tolerance: r.basis_tolerance,
        uv_area_epsilon: r.uv_area_epsilon,
        unscored: corners
            .iter()
            .filter(|c| c.angular_error_degrees.is_none())
            .count(),
        failed: corners
            .iter()
            .filter(|c| c.issues.contains(&"angular_error"))
            .count(),
        corners,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Audit {
        serde_json::from_str(include_str!("../../../examples/texture/tangent-audit.json")).unwrap()
    }
    #[test]
    fn flat_rotation_and_mirrored_island() {
        let mut r = fixture();
        let result = audit(r.clone()).unwrap();
        assert_eq!((result.failed, result.unscored), (1, 0));
        let angles: Vec<_> = result
            .corners
            .iter()
            .map(|c| c.angular_error_degrees.unwrap())
            .collect();
        for (a, b) in angles.into_iter().zip([0., 0., 90.]) {
            assert!((a - b).abs() < 1e-10)
        }
        r.corners[2].handedness = -1;
        let fixed = audit(r.clone()).unwrap();
        assert_eq!(fixed.failed, 0);
        assert_eq!(fixed.corners[2].bitangent, Some([0., -1., 0.]));
        r.expected_convention = NormalConvention::DirectXMinusY;
        assert_eq!(audit(r.clone()).unwrap().unscored, 3);
        r.convention = r.expected_convention;
        r.corners[2].encoded_rgb[1] = 0.;
        assert!(audit(r).unwrap().corners[2].angular_error_degrees.unwrap() < 1e-9);
    }
    #[test]
    fn accepted_float32_length_roundoff_does_not_tilt_the_frame() {
        let mut request = fixture();
        request.corners[2].normal[2] = f64::from(f32::from_bits(1.0_f32.to_bits() - 1));
        request.corners[2].handedness = -1;
        assert!(
            audit(request).unwrap().corners[2]
                .angular_error_degrees
                .unwrap()
                < 1e-12
        );
    }

    #[test]
    fn invalid_evidence_never_scores_as_zero() {
        let mut r = fixture();
        r.color_space = ColorSpace::Srgb;
        r.texture_uv_set = "UV1".into();
        r.corners[0].triangle_uv = [[0.; 2]; 3];
        r.corners[1].handedness = 0;
        r.corners[2].normal = [0., 0., f64::NAN];
        let out = audit(r).unwrap();
        assert_eq!(out.unscored, 3);
        for (f, issue) in
            out.corners
                .iter()
                .zip(["degenerate_uv", "invalid_handedness", "invalid_unit_vector"])
        {
            assert!(
                f.issues.contains(&"uv_set_mismatch")
                    && f.issues.contains(&"nonlinear_normal_map")
                    && f.issues.contains(&issue)
            );
            assert!(f.decoded_normal.is_none())
        }
        let mut r = fixture();
        r.corners[0].encoded_rgb = [0.5; 3];
        r.corners[1].tangent = r.corners[1].normal;
        assert_eq!(audit(r.clone()).unwrap().unscored, 2);
        r.corners.push(r.corners[0].clone());
        assert!(audit(r).is_err())
    }
}
