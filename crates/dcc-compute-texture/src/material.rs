//! glTF-style channel semantics and lossless raw ORM byte interleave.
//! No URI reads, resampling, color conversion or material replacement.
use crate::{digest::sha256_hex, ColorSpace};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub material_id: String,
    pub operation: Operation,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum Operation {
    Audit {
        uv_sets: Vec<String>,
        samplers: Vec<String>,
        textures: Vec<Texture>,
        slots: Vec<Slot>,
        alpha_mode: AlphaMode,
        alpha_cutoff: Option<f64>,
    },
    Pack {
        occlusion: Plane,
        roughness: Plane,
        metallic: Plane,
    },
    Unpack {
        packed: Packed,
    },
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    BaseColor,
    Emissive,
    Normal,
    Occlusion,
    Roughness,
    Metallic,
    Coat,
    Transmission,
    Subsurface,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum AlphaMode {
    Opaque,
    Mask,
    Blend,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Texture {
    pub id: String,
    pub uri: String,
    pub digest: String,
    pub size: [usize; 2],
    pub color_space: ColorSpace,
    pub alpha: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Slot {
    pub id: String,
    pub role: Role,
    pub texture_id: String,
    pub expected_digest: String,
    pub uv_set: String,
    pub sampler: String,
    pub channel: String,
    pub factor: Vec<f64>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Plane {
    pub texture_id: String,
    pub size: [usize; 2],
    pub bytes: Vec<u8>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Packed {
    pub texture_ids: [String; 3],
    pub size: [usize; 2],
    pub rgb: Vec<u8>,
    pub plane_digests: [String; 3],
    pub digest: String,
}
#[derive(Debug, Serialize)]
pub struct Finding {
    pub slot_id: Option<String>,
    pub code: &'static str,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub material_id: String,
    pub result: Outcome,
}
#[derive(Debug, Serialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum Outcome {
    Audit {
        partial: bool,
        findings: Vec<Finding>,
        source: Operation,
    },
    Pack {
        packed: Packed,
    },
    Unpack {
        planes: [Plane; 3],
    },
}
fn valid_id(id: &str) -> bool {
    !id.trim().is_empty() && id.len() <= 256
}
fn size([w, h]: [usize; 2]) -> Result<usize, String> {
    w.checked_mul(h)
        .filter(|n| (1..=262144).contains(n))
        .ok_or_else(|| "invalid scalar plane dimensions".into())
}
fn valid_digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn pack(planes: [&Plane; 3]) -> Result<Packed, String> {
    let dims = planes[0].size;
    let n = size(dims)?;
    for p in planes {
        if p.size != dims || p.bytes.len() != n || !valid_id(&p.texture_id) {
            return Err("ORM requires aligned linear R8 planes with texture identities".into());
        }
    }
    let mut rgb = Vec::with_capacity(3 * n);
    for i in 0..n {
        rgb.extend(planes.map(|p| p.bytes[i]))
    }
    Ok(Packed {
        texture_ids: planes.map(|p| p.texture_id.clone()),
        size: dims,
        plane_digests: planes.map(|p| sha256_hex(&p.bytes)),
        digest: sha256_hex(&rgb),
        rgb,
    })
}
pub fn unpack(p: &Packed) -> Result<[Plane; 3], String> {
    if p.rgb.len() != size(p.size)? * 3
        || p.texture_ids.iter().any(|s| !valid_id(s))
        || p.digest != sha256_hex(&p.rgb)
    {
        return Err("invalid ORM payload or digest".into());
    }
    let planes: [Plane; 3] = std::array::from_fn(|i| Plane {
        texture_id: p.texture_ids[i].clone(),
        size: p.size,
        bytes: p.rgb.iter().skip(i).step_by(3).copied().collect(),
    });
    for (plane, expected) in planes.iter().zip(&p.plane_digests) {
        if sha256_hex(&plane.bytes) != *expected {
            return Err("scalar plane digest mismatch".into());
        }
    }
    Ok(planes)
}

fn check_slot(s: &Slot, t: &Texture, alpha: AlphaMode) -> Vec<&'static str> {
    let mut issues = Vec::new();
    let (channel, space, count) = match s.role {
        Role::BaseColor => (
            if alpha == AlphaMode::Opaque {
                "rgb"
            } else {
                "rgba"
            },
            ColorSpace::Srgb,
            4,
        ),
        Role::Emissive => ("rgb", ColorSpace::Srgb, 3),
        Role::Normal => ("rgb", ColorSpace::Linear, 1),
        Role::Occlusion => ("r", ColorSpace::Linear, 1),
        Role::Roughness => ("g", ColorSpace::Linear, 1),
        Role::Metallic => ("b", ColorSpace::Linear, 1),
        _ => return vec!["unsupported_role"],
    };
    if !valid_digest(&s.expected_digest) || !s.expected_digest.eq_ignore_ascii_case(&t.digest) {
        issues.push("content_mismatch")
    }
    if s.channel != channel
        && !(s.role == Role::BaseColor && alpha == AlphaMode::Opaque && s.channel == "rgba")
    {
        issues.push("wrong_channel")
    }
    if t.color_space != space {
        issues.push("wrong_color_space")
    }
    if s.factor.len() != count
        || s.factor
            .iter()
            .any(|v| !v.is_finite() || *v < 0. || (*v > 1. && s.role != Role::Normal))
    {
        issues.push("invalid_factor")
    }
    if s.role == Role::BaseColor && alpha != AlphaMode::Opaque && t.alpha != "straight" {
        issues.push("expected_straight_alpha")
    }
    issues
}
fn identifiers(ids: &[String]) -> Result<BTreeSet<&str>, String> {
    let unique: BTreeSet<_> = ids.iter().map(String::as_str).collect();
    if unique.len() != ids.len() || ids.iter().any(|s| !valid_id(s)) {
        return Err("missing or duplicate resource ID".into());
    }
    Ok(unique)
}

fn audit(source: Operation) -> Result<Outcome, String> {
    let Operation::Audit {
        uv_sets,
        samplers,
        slots,
        textures,
        alpha_mode,
        alpha_cutoff,
    } = &source
    else {
        return Err("expected material audit".into());
    };
    if [slots.len(), textures.len(), uv_sets.len(), samplers.len()]
        .into_iter()
        .any(|n| n > 4096)
    {
        return Err("material inventory exceeds budget".into());
    }
    let uvs = identifiers(uv_sets)?;
    let known = identifiers(samplers)?;
    let mut table = BTreeMap::new();
    for t in textures {
        if !valid_id(&t.id)
            || t.uri.trim().is_empty()
            || t.uri.len() > 2048
            || !valid_digest(&t.digest)
            || !matches!(t.alpha.as_str(), "none" | "straight" | "premultiplied")
            || t.size.contains(&0)
            || table.insert(&t.id, t).is_some()
        {
            return Err("invalid or duplicate texture metadata".into());
        }
    }
    let mut seen = BTreeSet::new();
    let mut findings = Vec::new();
    let mut partial = false;
    if match alpha_mode {
        AlphaMode::Mask => alpha_cutoff.is_none_or(|v| !(0.0..=1.).contains(&v)),
        _ => alpha_cutoff.is_some(),
    } {
        findings.push(Finding {
            slot_id: None,
            code: "alpha_cutoff_mismatch",
        })
    }
    let mut orm = None;
    for s in slots {
        if !valid_id(&s.id) || !seen.insert(&s.id) {
            return Err("duplicate or invalid slot ID".into());
        }
        let mut issue = |code| {
            findings.push(Finding {
                slot_id: Some(s.id.clone()),
                code,
            })
        };
        if !uvs.contains(s.uv_set.as_str()) {
            issue("missing_uv_set")
        }
        if !known.contains(s.sampler.as_str()) {
            issue("missing_sampler")
        }
        if matches!(s.role, Role::Coat | Role::Transmission | Role::Subsurface) {
            partial = true
        }
        let Some(t) = table.get(&s.texture_id) else {
            issue("missing_texture");
            continue;
        };
        for code in check_slot(s, t, *alpha_mode) {
            issue(code)
        }
        if matches!(s.role, Role::Occlusion | Role::Roughness | Role::Metallic) {
            let binding = (t.size, &s.uv_set, &s.sampler);
            if *orm.get_or_insert(binding) != binding {
                issue("unaligned_orm_binding")
            }
        }
    }
    Ok(Outcome::Audit {
        partial,
        findings,
        source,
    })
}

pub fn channels(request: Request) -> Result<Report, String> {
    if request.schema_version != 1
        || !valid_id(&request.material_id)
        || !valid_id(&request.revision)
    {
        return Err("invalid material identity or schema".into());
    }
    let result = match request.operation {
        op @ Operation::Audit { .. } => audit(op)?,
        Operation::Pack {
            occlusion,
            roughness,
            metallic,
        } => Outcome::Pack {
            packed: pack([&occlusion, &roughness, &metallic])?,
        },
        Operation::Unpack { packed } => Outcome::Unpack {
            planes: unpack(&packed)?,
        },
    };
    Ok(Report {
        schema_version: 1,
        revision: request.revision,
        material_id: request.material_id,
        result,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Request {
        serde_json::from_str(include_str!("../../../examples/material/channels.json")).unwrap()
    }
    #[test]
    fn byte_for_byte_roundtrip_rejects_corruption_or_resampling() {
        let Operation::Pack {
            occlusion,
            roughness,
            mut metallic,
        } = fixture().operation
        else {
            panic!()
        };
        let mut packed = pack([&occlusion, &roughness, &metallic]).unwrap();
        assert_eq!(
            packed.rgb,
            [255, 0, 8, 200, 64, 0, 100, 128, 255, 0, 255, 127]
        );
        assert_eq!(
            unpack(&packed).unwrap(),
            [occlusion.clone(), roughness.clone(), metallic.clone()]
        );
        packed.rgb[0] ^= 1;
        assert!(unpack(&packed).is_err());
        metallic.size = [1, 4];
        assert!(pack([&occlusion, &roughness, &metallic]).is_err())
    }
    #[test]
    fn binding_and_transfer_findings() {
        let hash = "a".repeat(64);
        let texture = Texture {
            id: "base".into(),
            uri: "asset.png".into(),
            digest: hash.clone(),
            size: [2, 2],
            color_space: ColorSpace::Srgb,
            alpha: "straight".into(),
        };
        let base = Slot {
            id: "albedo".into(),
            role: Role::BaseColor,
            texture_id: "base".into(),
            expected_digest: hash,
            uv_set: "uv0".into(),
            sampler: "wrap".into(),
            channel: "rgba".into(),
            factor: vec![1.; 4],
        };
        let check = |slots: Vec<Slot>, alpha_mode, alpha_cutoff| {
            let op = Operation::Audit {
                uv_sets: vec!["uv0".into()],
                samplers: vec!["wrap".into()],
                textures: vec![texture.clone()],
                slots,
                alpha_mode,
                alpha_cutoff,
            };
            let Outcome::Audit {
                findings, partial, ..
            } = audit(op).unwrap()
            else {
                panic!()
            };
            (
                findings.into_iter().map(|s| s.code).collect::<Vec<_>>(),
                partial,
            )
        };
        for mode in [AlphaMode::Blend, AlphaMode::Opaque, AlphaMode::Mask] {
            assert!(check(
                vec![base.clone()],
                mode,
                (mode == AlphaMode::Mask).then_some(0.5)
            )
            .0
            .is_empty())
        }
        let wrong = Slot {
            role: Role::Roughness,
            expected_digest: "b".repeat(64),
            channel: "b".into(),
            uv_set: "uv1".into(),
            ..base.clone()
        };
        let extra = Slot {
            id: "coat".into(),
            role: Role::Coat,
            ..base
        };
        let (issues, partial) = check(vec![wrong, extra], AlphaMode::Mask, None);
        assert!(partial);
        for issue in [
            "wrong_channel",
            "wrong_color_space",
            "content_mismatch",
            "invalid_factor",
            "unsupported_role",
            "missing_uv_set",
            "alpha_cutoff_mismatch",
        ] {
            assert!(issues.contains(&issue))
        }
    }
}
