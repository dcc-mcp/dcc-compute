//! Typed editable procedural PBR material recipe, channel semantics, presets, and validation.

use crate::digest::Sha256;
use crate::field::{validate_field_spec, FieldLayer, FieldSpec, FilterMode};
use serde::{Deserialize, Serialize};

pub const SCHEMA_VERSION: u32 = 1;
pub const ALGORITHM_VERSION: &str = "procedural-pbr-v1";

/// Tangent-space normal green-channel (`Y`) sign convention.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormalConvention {
    /// OpenGL / Blender / glTF 2.0 convention: `+Y` up (`(-dh/dx, -dh/dy, 1)` normalized).
    OpenGlPlusY,
    /// DirectX / Unreal convention: `-Y` down (`(-dh/dx, +dh/dy, 1)` normalized).
    DirectXMinusY,
}

impl NormalConvention {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OpenGlPlusY => "open_gl_plus_y",
            Self::DirectXMinusY => "direct_x_minus_y",
        }
    }

    #[must_use]
    pub fn y_sign(self) -> f64 {
        match self {
            Self::OpenGlPlusY => -1.0,
            Self::DirectXMinusY => 1.0,
        }
    }
}

/// Semantic PBR channel role.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelRole {
    BaseColor,
    Roughness,
    Height,
    Normal,
    Metallic,
    AmbientOcclusion,
}

/// Declared color space of a channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorSpace {
    Srgb,
    Linear,
}

/// Optional export target used to emit explicit channel-compatibility diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportTarget {
    /// Khronos glTF 2.0 core specification (no native height/displacement slot).
    GltfCore2_0,
}

/// Independently parameterized base-color (albedo) channel with optional authored mask.
///
/// Lighting is never baked into base color.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BaseColorSpec {
    /// Primary linear/sRGB-declared RGB triple in `[0, 1]`.
    pub primary_rgb: [f64; 3],
    /// Secondary RGB triple blended by `mask_layer` when supplied.
    pub secondary_rgb: [f64; 3],
    /// Optional authored procedural mask field (not claimed to be derived physically from height).
    #[serde(default)]
    pub mask_layer: Option<FieldSpec>,
}

/// Independently parameterized scalar channel (used for roughness, metallic, or AO).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScalarChannelSpec {
    pub base_value: f64,
    #[serde(default)]
    pub variation_value: f64,
    #[serde(default)]
    pub mask_layer: Option<FieldSpec>,
}

/// Editable, host-neutral procedural PBR material recipe.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialRecipe {
    pub schema_version: u32,
    pub algorithm_version: String,
    pub recipe_id: String,
    pub seed: u64,
    /// Physical domain extent `[width_m, height_m]` in explicit world meters.
    pub physical_size_m: [f64; 2],
    /// Declared peak height amplitude in meters used when computing tangent-space normals.
    pub height_amplitude_m: f64,
    pub normal_convention: NormalConvention,
    pub filter_mode: FilterMode,
    /// Composable height layers summed into the normalized height field.
    pub height_layers: Vec<FieldLayer>,
    /// Independently parameterized base color (never contains baked lighting).
    pub base_color: BaseColorSpec,
    /// Independently parameterized roughness in `[0, 1]`.
    pub roughness: ScalarChannelSpec,
    /// Emitted only when explicitly supplied.
    #[serde(default)]
    pub metallic: Option<ScalarChannelSpec>,
    /// Emitted only when explicitly supplied or independently computed.
    #[serde(default)]
    pub ambient_occlusion: Option<ScalarChannelSpec>,
    /// Optional export target for compatibility diagnostics (e.g. glTF 2.0 core).
    #[serde(default)]
    pub export_target: Option<ExportTarget>,
}

impl MaterialRecipe {
    /// Validate recipe invariants before evaluating or baking.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(format!(
                "unsupported schema_version {} (expected {SCHEMA_VERSION})",
                self.schema_version
            ));
        }
        if self.algorithm_version != ALGORITHM_VERSION {
            return Err(format!(
                "unsupported algorithm_version '{}' (expected '{ALGORITHM_VERSION}')",
                self.algorithm_version
            ));
        }
        if self.recipe_id.trim().is_empty() {
            return Err("recipe_id must be non-empty".into());
        }
        for (i, &extent) in self.physical_size_m.iter().enumerate() {
            if !extent.is_finite() || extent <= 0.0 {
                return Err(format!(
                    "physical_size_m[{i}] must be finite and > 0 (got {extent})"
                ));
            }
        }
        if !self.height_amplitude_m.is_finite() || self.height_amplitude_m < 0.0 {
            return Err(format!(
                "height_amplitude_m must be finite and >= 0 (got {})",
                self.height_amplitude_m
            ));
        }
        if self.height_layers.is_empty() {
            return Err("height_layers must contain at least one layer".into());
        }
        for (i, layer) in self.height_layers.iter().enumerate() {
            if layer.id.trim().is_empty() {
                return Err(format!("height_layers[{i}].id must be non-empty"));
            }
            if !layer.weight.is_finite() || !layer.bias.is_finite() {
                return Err(format!("height_layers[{i}] weight and bias must be finite"));
            }
            validate_field_spec(&layer.field, &format!("height_layers[{i}]"))?;
        }
        for (i, &c) in self
            .base_color
            .primary_rgb
            .iter()
            .chain(self.base_color.secondary_rgb.iter())
            .enumerate()
        {
            if !c.is_finite() || !(0.0..=1.0).contains(&c) {
                return Err(format!(
                    "base_color RGB component {i} must be finite in [0, 1] (got {c})"
                ));
            }
        }
        if let Some(mask) = &self.base_color.mask_layer {
            validate_field_spec(mask, "base_color.mask_layer")?;
        }
        validate_scalar_channel(&self.roughness, "roughness")?;
        if let Some(m) = &self.metallic {
            validate_scalar_channel(m, "metallic")?;
        }
        if let Some(ao) = &self.ambient_occlusion {
            validate_scalar_channel(ao, "ambient_occlusion")?;
        }
        Ok(())
    }

    /// Compute the stable SHA-256 hex digest of this recipe's canonical definition.
    ///
    /// Independent of bake resolution, tile partition, or tile evaluation order.
    #[must_use]
    pub fn canonical_digest(&self) -> String {
        let mut h = Sha256::new();
        h.update_str("dcc-compute-texture-recipe");
        h.update(&self.schema_version.to_le_bytes());
        h.update_str(&self.algorithm_version);
        h.update_str(&self.recipe_id);
        h.update(&self.seed.to_le_bytes());
        h.update_f64(self.physical_size_m[0]);
        h.update_f64(self.physical_size_m[1]);
        h.update_f64(self.height_amplitude_m);
        h.update_str(self.normal_convention.as_str());
        h.update_str(self.filter_mode.as_str());

        h.update(&(self.height_layers.len() as u64).to_le_bytes());
        for layer in &self.height_layers {
            h.update_str(&layer.id);
            h.update_f64(layer.weight);
            h.update_f64(layer.bias);
            hash_field_spec(&mut h, &layer.field);
        }
        for &c in &self.base_color.primary_rgb {
            h.update_f64(c);
        }
        for &c in &self.base_color.secondary_rgb {
            h.update_f64(c);
        }
        hash_opt_field(&mut h, &self.base_color.mask_layer);
        hash_scalar_channel(&mut h, &self.roughness);
        hash_opt_scalar_channel(&mut h, &self.metallic);
        hash_opt_scalar_channel(&mut h, &self.ambient_occlusion);
        match self.export_target {
            Some(ExportTarget::GltfCore2_0) => h.update_str("gltf_core_2_0"),
            None => h.update_str("none"),
        }
        h.finalize_hex()
    }

    /// Stable revision identifier derived from algorithm version and recipe digest prefix.
    #[must_use]
    pub fn recipe_revision(&self) -> String {
        let digest = self.canonical_digest();
        format!("{}:{}", self.algorithm_version, &digest[..12])
    }
}

fn validate_scalar_channel(spec: &ScalarChannelSpec, label: &str) -> Result<(), String> {
    if !spec.base_value.is_finite() || !(0.0..=1.0).contains(&spec.base_value) {
        return Err(format!(
            "{label}.base_value must be finite in [0, 1] (got {})",
            spec.base_value
        ));
    }
    if !spec.variation_value.is_finite() || !(0.0..=1.0).contains(&spec.variation_value) {
        return Err(format!(
            "{label}.variation_value must be finite in [0, 1] (got {})",
            spec.variation_value
        ));
    }
    if let Some(mask) = &spec.mask_layer {
        validate_field_spec(mask, &format!("{label}.mask_layer"))?;
    }
    Ok(())
}

fn hash_opt_field(h: &mut Sha256, opt: &Option<FieldSpec>) {
    match opt {
        Some(spec) => {
            h.update(&[1u8]);
            hash_field_spec(h, spec);
        }
        None => h.update(&[0u8]),
    }
}

fn hash_field_spec(h: &mut Sha256, spec: &FieldSpec) {
    match spec {
        FieldSpec::PeriodicSine {
            cycles_x,
            cycles_y,
            phase_rad,
        } => {
            h.update_str("periodic_sine");
            h.update_f64(*cycles_x);
            h.update_f64(*cycles_y);
            h.update_f64(*phase_rad);
        }
        FieldSpec::PeriodicFbm {
            base_period_x,
            base_period_y,
            octaves,
            lacunarity,
            persistence,
            seed_offset,
        } => {
            h.update_str("periodic_fbm");
            h.update(&base_period_x.to_le_bytes());
            h.update(&base_period_y.to_le_bytes());
            h.update(&octaves.to_le_bytes());
            h.update(&lacunarity.to_le_bytes());
            h.update_f64(*persistence);
            h.update(&seed_offset.to_le_bytes());
        }
        FieldSpec::Cellular {
            cells_x,
            cells_y,
            jitter,
            output,
            bevel_width,
            seed_offset,
        } => {
            h.update_str("cellular");
            h.update(&cells_x.to_le_bytes());
            h.update(&cells_y.to_le_bytes());
            h.update_f64(*jitter);
            let out_str = match output {
                crate::field::CellularOutput::F1 => "f1",
                crate::field::CellularOutput::F2 => "f2",
                crate::field::CellularOutput::Edge => "edge",
            };
            h.update_str(out_str);
            h.update_f64(*bevel_width);
            h.update(&seed_offset.to_le_bytes());
        }
    }
}

fn hash_scalar_channel(h: &mut Sha256, spec: &ScalarChannelSpec) {
    h.update_f64(spec.base_value);
    h.update_f64(spec.variation_value);
    hash_opt_field(h, &spec.mask_layer);
}

fn hash_opt_scalar_channel(h: &mut Sha256, opt: &Option<ScalarChannelSpec>) {
    match opt {
        Some(spec) => {
            h.update(&[1u8]);
            hash_scalar_channel(h, spec);
        }
        None => h.update(&[0u8]),
    }
}

/// Look up one of the two original, openly distributable Slice 1 presets.
pub fn preset_recipe(name: &str) -> Result<MaterialRecipe, String> {
    match name {
        "stone_joint_v1" => Ok(preset_stone_joint()),
        "brushed_finish_v1" => Ok(preset_brushed_finish()),
        other => Err(format!(
            "unknown preset '{other}' (expected 'stone_joint_v1' or 'brushed_finish_v1')"
        )),
    }
}

/// Original preset 1: periodic dressed stone blocks with cellular mortar joints.
#[must_use]
pub fn preset_stone_joint() -> MaterialRecipe {
    let joint_mask = FieldSpec::Cellular {
        cells_x: 6,
        cells_y: 4,
        jitter: 0.25,
        output: crate::field::CellularOutput::Edge,
        bevel_width: 0.14,
        seed_offset: 11,
    };
    MaterialRecipe {
        schema_version: SCHEMA_VERSION,
        algorithm_version: ALGORITHM_VERSION.to_string(),
        recipe_id: "stone_joint_v1".to_string(),
        seed: 42_044,
        physical_size_m: [2.0, 2.0],
        height_amplitude_m: 0.018,
        normal_convention: NormalConvention::OpenGlPlusY,
        filter_mode: FilterMode::ExactBox,
        height_layers: vec![
            FieldLayer {
                id: "mortar_joints".to_string(),
                weight: 0.78,
                bias: 0.0,
                field: joint_mask.clone(),
            },
            FieldLayer {
                id: "stone_micro_relief".to_string(),
                weight: 0.22,
                bias: 0.0,
                field: FieldSpec::PeriodicFbm {
                    base_period_x: 12,
                    base_period_y: 12,
                    octaves: 4,
                    lacunarity: 2,
                    persistence: 0.5,
                    seed_offset: 101,
                },
            },
        ],
        base_color: BaseColorSpec {
            // Mortar (dark warm gray) to limestone face (light warm gray). No baked lighting.
            primary_rgb: [0.34, 0.32, 0.29],
            secondary_rgb: [0.68, 0.65, 0.59],
            mask_layer: Some(joint_mask.clone()),
        },
        roughness: ScalarChannelSpec {
            // Mortar rougher (0.88), dressed stone smoother (0.58).
            base_value: 0.88,
            variation_value: 0.58,
            mask_layer: Some(joint_mask),
        },
        metallic: None,
        ambient_occlusion: None,
        export_target: Some(ExportTarget::GltfCore2_0),
    }
}

/// Original preset 2: directional brushed metal finish with explicit metallic channel.
#[must_use]
pub fn preset_brushed_finish() -> MaterialRecipe {
    let streak_mask = FieldSpec::PeriodicFbm {
        base_period_x: 8,
        base_period_y: 96,
        octaves: 3,
        lacunarity: 2,
        persistence: 0.45,
        seed_offset: 202,
    };
    MaterialRecipe {
        schema_version: SCHEMA_VERSION,
        algorithm_version: ALGORITHM_VERSION.to_string(),
        recipe_id: "brushed_finish_v1".to_string(),
        seed: 84_044,
        physical_size_m: [0.25, 0.25],
        height_amplitude_m: 0.0005,
        normal_convention: NormalConvention::OpenGlPlusY,
        filter_mode: FilterMode::ExactBox,
        height_layers: vec![
            FieldLayer {
                id: "primary_brush_grooves".to_string(),
                weight: 0.65,
                bias: 0.0,
                field: FieldSpec::PeriodicSine {
                    cycles_x: 0.0,
                    cycles_y: 64.0,
                    phase_rad: 0.0,
                },
            },
            FieldLayer {
                id: "anisotropic_streaks".to_string(),
                weight: 0.35,
                bias: 0.0,
                field: streak_mask.clone(),
            },
        ],
        base_color: BaseColorSpec {
            primary_rgb: [0.76, 0.77, 0.79],
            secondary_rgb: [0.84, 0.85, 0.87],
            mask_layer: Some(streak_mask.clone()),
        },
        roughness: ScalarChannelSpec {
            base_value: 0.24,
            variation_value: 0.38,
            mask_layer: Some(streak_mask),
        },
        metallic: Some(ScalarChannelSpec {
            base_value: 0.96,
            variation_value: 0.96,
            mask_layer: None,
        }),
        ambient_occlusion: None,
        export_target: Some(ExportTarget::GltfCore2_0),
    }
}
