//! One JSON dispatch table shared by CLI, stdio MCP and native consumers.
//! The typed Rust functions in domain crates remain the kernel implementations.
#[cfg(feature = "mesh")]
mod contact;
mod ffi;

use serde_json::{json, Value};

pub struct Operation {
    pub domain: &'static str,
    pub command: &'static str,
    pub tool: &'static str,
    pub description: &'static str,
    schema_json: &'static str,
    run: Option<fn(Value) -> Result<Value, String>>,
}
impl Operation {
    pub fn enabled(&self) -> bool {
        self.run.is_some()
    }
    pub fn schema(&self) -> Value {
        serde_json::from_str(self.schema_json).expect("embedded schema")
    }
    pub fn disabled_message(&self) -> String {
        format!("domain '{}' is not enabled in this build", self.domain)
    }
    pub fn invoke(&self, args: Value) -> Value {
        let Some(run) = self.run else {
            return refusal(self.disabled_message());
        };
        match run(args) {
            Ok(report) => json!({"ok":true,"report":report}),
            Err(msg) => refusal(msg),
        }
    }
}
pub fn refusal(message: impl Into<String>) -> Value {
    json!({"ok":false,"error_code":"invalid_or_unsupported_input","message":message.into()})
}

macro_rules! operation {
    ($feature:literal,$domain:literal,$command:literal,$tool:literal,$desc:literal,$schema:literal,$handler:path) => {
        Operation {
            domain: $domain,
            command: $command,
            tool: $tool,
            description: $desc,
            #[cfg(feature=$feature)]
            schema_json: include_str!(concat!("../schemas/", $schema, ".json")),
            #[cfg(not(feature=$feature))]
            schema_json: "null",
            #[cfg(feature=$feature)]
            run: Some(|args| {
                let typed = serde_json::from_value(args).map_err(|e| e.to_string())?;
                let report = $handler(typed)?;
                serde_json::to_value(report).map_err(|e| e.to_string())
            }),
            #[cfg(not(feature=$feature))]
            run: None,
        }
    };
}

#[cfg(feature = "texture")]
fn preset(args: Value) -> Result<dcc_compute_texture::MaterialRecipe, String> {
    let name = args["preset"]
        .as_str()
        .ok_or("missing string field 'preset'")?;
    dcc_compute_texture::preset_recipe(name)
}

pub static OPERATIONS: &[Operation] = &[
    operation!(
        "mesh", "mesh", "inspect", "compute_mesh_ops__inspect_quality",
        "Read-only host-neutral triangle surface quality reference. Inline schema-1 world snapshot; reports topology, normals, static surface contact, partial/uncertain results. No repair or solid penetration depth.",
        "mesh-inspect", dcc_compute_mesh::inspect
    ),
    operation!(
        "mesh", "mesh", "swept", "compute_mesh_ops__inspect_swept_primitives",
        "Read-only reference for explicitly supplied linear vertex-face and edge-edge intervals, thickness and revision IDs. Not full mesh CCD, certified exact predicates or physics.",
        "mesh-swept", dcc_compute_mesh::sweep
    ),
    operation!(
        "mesh", "mesh", "contact", "compute_mesh_ops__query_contacts",
        "Read-only conservative static and swept vertex-face (VF) and edge-edge (EE) contact queries. Explicitly rejects degenerate primitives and invalid tolerances. No solver step or repair.",
        "mesh-contact", contact::run
    ),
    operation!(
        "mesh", "mesh", "reference-projection", "compute_mesh_ops__project_reference",
        "Read-only calibrated reference projection and geometry discrepancy assessment. Reports silhouette IoU, extra/missing discrepancy bboxes with stable face attribution, landmark reprojection errors, and explicit uncertainty/calibration status. No mesh mutation or inferred pose/scale.",
        "mesh-reference-projection", dcc_compute_mesh::reference_projection::project_reference
    ),
    operation!(
        "mesh", "mesh", "scene-bounds", "compute_mesh_ops__query_scene_bounds",
        "Read-only instance-aware conservative f64 world bounds, batch region/frustum candidate queries, and incremental changed-ID BVH refit. No occlusion, pixel visibility, FPS claim, or scene mutation.",
        "mesh-scene-bounds", dcc_compute_mesh::scene::evaluate_scene_bounds
    ),
    operation!(
        "mesh", "mesh", "correspondence", "compute_mesh_ops__query_surface_correspondence",
        "Read-only deterministic point-to-triangle closest-point correspondence with f64 barycentric coordinates, stable face identity, physical distance, normal, component/material/chart restrictions, and explicit ambiguity. No attribute mutation or guessed transfer.",
        "mesh-correspondence", dcc_compute_mesh::correspondence::correspond
    ),
    operation!(
        "particles", "particles", "neighbors", "compute_particle_ops__inspect_neighbors",
        "Read-only exact-radius particle neighbors in world metres for explicit original IDs, bounded output. Fixed positions; not a fluid solver.",
        "particle-neighbors", dcc_compute_particles::inspect_neighbors
    ),
    operation!(
        "texture", "texture", "evaluate-field", "compute_texture_ops__evaluate_field",
        "Read-only deterministic evaluation of a 2D periodic scalar field (sine, multi-octave fBM, or cellular distance/edge) in world meters with explicit footprint filtering.",
        "texture-evaluate-field", dcc_compute_texture::evaluate_field
    ),
    operation!(
        "texture", "texture", "bake", "compute_texture_ops__bake_material_report",
        "Read-only CPU bake report for an editable procedural PBR material recipe: returns semantic channel metadata, separate recipe/payload digests, size comparison, normal convention diagnostics, and glTF 2.0 core compatibility notes.",
        "texture-bake", dcc_compute_texture::bake_material_report
    ),
    operation!(
        "texture", "texture", "preset", "",
        "Get an editable material recipe by name.",
        "texture-preset", preset
    ),
    operation!(
        "texture", "texture", "tangent-audit", "compute_texture_ops__audit_tangent_space",
        "Compare supplied corner tangent frames and decoded linear normal samples to a reference. Invalid evidence stays unscored.",
        "texture-tangent-audit", dcc_compute_texture::tangent::audit
    ),
    operation!(
        "texture", "texture", "atlas-pad", "compute_texture_ops__pad_atlas",
        "Rasterize one UV tile, return ownership and ambiguity, and extend raw RGBA8 into uncontested gutters by exact pixel distance.",
        "texture-atlas-pad", dcc_compute_texture::atlas::pad
    ),
    operation!(
        "texture", "material", "channels", "compute_material_ops__channels",
        "Audit explicit material bindings or losslessly pack and unpack aligned linear R8 planes as occlusion, roughness, metallic RGB.",
        "material-channels", dcc_compute_texture::material::channels
    ),
    operation!(
        "scene", "scene", "impact", "compute_scene_ops__dependency_impact",
        "Inspect a revisioned asset graph for upstream dependencies, affected consumers and cycles. No scene access or scheduling.",
        "scene-impact", dcc_compute_scene::impact
    ),
    operation!(
        "mesh", "mesh", "xpbd-step", "compute_mesh_ops__xpbd_step",
        "Step a bounded distance and plane XPBD snapshot. Return new states, energy and residuals without scene mutation.",
        "mesh-xpbd-step", dcc_compute_mesh::xpbd::evaluate_step
    ),
    operation!(
        "particles", "particles", "dynamics", "compute_particle_ops__dynamics",
        "Inspect or step bounded WCSPH particle snapshots with explicit SI units, boundary diagnostics and resumable checkpoints.",
        "particles-dynamics", dcc_compute_particles::dynamics::dynamics
    ),
    operation!(
        "mesh", "mesh", "curve-sweep", "compute_mesh_ops__sweep_curve",
        "Create editable indexed geometry from an open centerline and circular or polygon profile using rotation-minimizing frames. Local fold diagnostics only.",
        "mesh-curve-sweep", dcc_compute_mesh::curve_sweep::editable_sweep
    ),
    operation!(
        "mesh", "mesh", "distance", "compute_mesh_ops__intrinsic_distance",
        "Multi-source edge-path distances with explicit barriers. Optional finite-element heat comparison on uncut patches. No scene edits or exact geodesic claim.",
        "mesh-distance", dcc_compute_mesh::distance::distances
    ),
    operation!(
        "mesh", "mesh", "decimate", "compute_mesh_ops__decimate",
        "Build a separate geometry-only LOD using bounded quadric edge contraction, protected boundaries and measured two-sided surface samples.",
        "mesh-decimate", dcc_compute_mesh::decimate::decimate
    ),
    operation!(
        "mesh", "mesh", "remesh", "compute_mesh_ops__remesh_patch",
        "Propose bounded local splits, collapses, flips and projected tangential relaxation on an explicitly selected indexed manifold patch.",
        "mesh-remesh", dcc_compute_mesh::remesh::remesh
    ),
    operation!(
        "mesh", "rig", "bind", "compute_rig_ops__bind",
        "Check a supplied skeleton against a closed convex mesh, return distance and anchored diffusion weights only for strictly interior bones.",
        "rig-bind", dcc_compute_mesh::rig::bind
    ),
    operation!(
        "mesh", "hair", "strand", "compute_hair_ops__step_rooted_strand",
        "Sample a rooted planar strand with XPBD stretch and optional bend chords against a Y floor. No twist or arbitrary contact.",
        "hair-strand", dcc_compute_mesh::strand::simulate
    ),
    operation!(
        "motion", "motion", "reduce", "compute_motion_ops__reduce_keys",
        "Reduce editable rigid hierarchy tracks under scalar, local and world motion budgets. Protect events and STEP discontinuities.",
        "motion-reduce", dcc_compute_motion::reduce
    ),
    operation!(
        "mesh", "pcg", "scatter", "compute_pcg_ops__scatter",
        "Propose editable seeded placements on eligible coplanar triangles with area weights, minimum spacing, exclusions and a bounded attempt count.",
        "pcg-scatter", dcc_compute_mesh::scatter::scatter
    ),
    operation!(
        "render", "render", "compare", "compute_render_ops__compare",
        "Measure decoded scene-linear channels on common valid support, preserving HDR differences, masks and signed window coordinates.",
        "render-compare", dcc_compute_render::compare
    ),
    operation!(
        "render", "render", "reproject", "compute_render_ops__reproject",
        "Validate explicit integer current-to-previous correspondences and measure temporal residuals only on matched color samples.",
        "render-reproject", dcc_compute_render::temporal::reproject
    ),
    operation!(
        "media", "media", "denoise-plan", "compute_media_ops__plan_render_denoise",
        "Build a read-only schema-1 job for an installed CPU Blender denoise provider. No file access, process launch or capability assumption.",
        "media-denoise-plan", dcc_compute_media::plan
    ),
    operation!(
        "texture", "texture", "pixels", "compute_texture_ops__material_pixels",
        "Bake a bounded editable recipe into raw row-major material channels. Return the recipe and payload digests alongside the data. No file writes.",
        "texture-pixels", dcc_compute_texture::bake::pixels
    ),
    operation!(
        "mesh", "mesh", "reference-contour", "compute_mesh_ops__reference_contour",
        "Measure bidirectional visible silhouette distances and return calibrated depth, signed disagreement and stable face identities. No inferred pose or geometry edits.",
        "mesh-reference-projection", dcc_compute_mesh::reference_projection::project_contours
    ),
];

pub fn capabilities() -> Value {
    let operations: Vec<_> = OPERATIONS.iter().filter(|op| op.enabled()).map(|op| json!({
        "operation_version":1,"domain":op.domain,"command":op.command,"tool":(!op.tool.is_empty()).then_some(op.tool),
        "description":op.description,"input_schema":op.schema()
    })).collect();
    json!({"ok":true,"report":{"abi_version":1,"operations":operations}})
}

pub fn invoke(domain: &str, command: &str, args: Value) -> Value {
    match OPERATIONS
        .iter()
        .find(|op| op.domain == domain && op.command == command)
    {
        Some(op) => op.invoke(args),
        None => refusal("unsupported operation"),
    }
}
