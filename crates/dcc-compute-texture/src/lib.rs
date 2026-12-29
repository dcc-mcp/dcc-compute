//! Host-neutral, deterministic CPU procedural PBR material field evaluation and baking.

pub mod atlas;
pub mod bake;
pub mod digest;
pub mod field;
pub mod material;
pub mod recipe;
pub mod tangent;

pub use bake::{
    bake_material, bake_material_report, derive_wrapped_normals, evaluate_field, BakeReport,
    BakeRequest, BakedMaterial, ChannelSummary, ExportCompatibility, FieldEvalReport,
    FieldEvalRequest, PayloadSizeSummary, GLTF_2_0_SPEC_URL, MAX_BAKE_DIMENSION, MAX_SAMPLE_POINTS,
};
pub use field::{
    box_filter_gain, evaluate_field_uv, evaluate_field_world, evaluate_sine_derivatives_uv,
    has_aliasing_risk, sinc, CellularOutput, FieldLayer, FieldSpec, FilterMode,
};
pub use recipe::{
    preset_brushed_finish, preset_recipe, preset_stone_joint, BaseColorSpec, ChannelRole,
    ColorSpace, ExportTarget, MaterialRecipe, NormalConvention, ScalarChannelSpec,
    ALGORITHM_VERSION, SCHEMA_VERSION,
};
