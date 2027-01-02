//! One JSON dispatch table shared by CLI, stdio MCP and native consumers.
//! The typed Rust functions in domain crates remain the kernel implementations.
#[cfg(feature = "mesh")]
mod contact;
mod ffi;
mod ports;

#[cfg(feature = "mesh")]
pub use contact::{ContactQuery, ContactRequest};

pub const ABI_VERSION: u32 = 1;
pub const MAX_INPUT_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_ABI_OUTPUT_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_MCP_FRAME_BYTES: usize = 4 * 1024 * 1024;

use serde_json::{json, Value};

pub struct Operation {
    pub feature: &'static str,
    pub example: &'static str,
    ports: ports::Spec,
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
    ($feature:literal,$domain:literal,$command:literal,$tool:literal,$desc:literal,$schema:literal,$handler:path, $ports:expr, $example:literal) => {
        Operation {
            feature: $feature,
            example: $example,
            ports: $ports,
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
        "mesh-inspect", dcc_compute_mesh::inspect,
        ports::Spec::new("objects", "findings", ports::Array, "/unit", "world", None),
        "mesh/static-crossing.json"
    ),
    operation!(
        "mesh", "mesh", "swept", "compute_mesh_ops__inspect_swept_primitives",
        "Read-only reference for explicitly supplied linear vertex-face and edge-edge intervals, thickness and revision IDs. Not full mesh CCD, certified exact predicates or physics.",
        "mesh-swept", dcc_compute_mesh::sweep,
        ports::Spec::new("intervals", "intervals", ports::Array, "/unit", "world", Some("intervals_s")),
        "mesh/swept-reentry.json"
    ),
    operation!(
        "mesh", "mesh", "contact", "compute_mesh_ops__query_contacts",
        "Read-only conservative static and swept vertex-face (VF) and edge-edge (EE) contact queries. Explicitly rejects degenerate primitives and invalid tolerances. No solver step or repair.",
        "mesh-contact", contact::run,
        ports::Spec::new("query", "intervals", ports::Array, "meters", "shared", Some("normalized_interval")),
        "mesh/contact-static-vf.json"
    ),
    operation!(
        "mesh", "mesh", "reference-projection", "compute_mesh_ops__project_reference",
        "Read-only calibrated reference projection and geometry discrepancy assessment. Reports silhouette IoU, extra/missing discrepancy bboxes with stable face attribution, landmark reprojection errors, and explicit uncertainty/calibration status. No mesh mutation or inferred pose/scale.",
        "mesh-reference-projection", dcc_compute_mesh::reference_projection::project_reference,
        ports::Spec::new("candidate_faces", "uncertainty", ports::Array, "/unit", "calibrated_camera", None),
        "mesh/reference-contour.json"
    ),
    operation!(
        "mesh", "mesh", "scene-bounds", "compute_mesh_ops__query_scene_bounds",
        "Read-only instance-aware conservative f64 world bounds, batch region/frustum candidate queries, and incremental changed-ID BVH refit. No occlusion, pixel visibility, FPS claim, or scene mutation.",
        "mesh-scene-bounds", dcc_compute_mesh::scene::evaluate_scene_bounds,
        ports::Spec::new("occurrences", "region_results", ports::Array, "/unit", "world", None),
        "mesh/scene-bounds.json"
    ),
    operation!(
        "mesh", "mesh", "correspondence", "compute_mesh_ops__query_surface_correspondence",
        "Read-only deterministic point-to-triangle closest-point correspondence with f64 barycentric coordinates, stable face identity, physical distance, normal, component/material/chart restrictions, and explicit ambiguity. No attribute mutation or guessed transfer.",
        "mesh-correspondence", dcc_compute_mesh::correspondence::correspond,
        ports::Spec::new("faces", "results", ports::Array, "/unit", "shared", None),
        "mesh/correspondence.json"
    ),
    operation!(
        "mesh", "mesh", "transfer", "compute_mesh_ops__transfer_channels",
        "Propose named UV, linear base color and skin weights on unique surface matches. Locks, ties, absent channels and influence overflows yield no proposal.",
        "mesh-transfer", dcc_compute_mesh::transfer::transfer,
        ports::Spec::new("faces", "rows", ports::Array, "/unit", "shared", None),
        "mesh/transfer.json"
    ),
    operation!(
        "mesh", "mesh", "follow", "compute_mesh_ops__follow_surface",
        "Evaluate saved triangle anchors after deformation using stable face and corner IDs. No proximity fallback. Report missing, replaced or reversed faces.",
        "mesh-follow", dcc_compute_mesh::follow::follow,
        ports::Spec::new("object", "rows", ports::Array, "/unit", "world", Some("seconds")),
        "mesh/follow.json"
    ),
    operation!(
        "particles", "particles", "neighbors", "compute_particle_ops__inspect_neighbors",
        "Read-only exact-radius particle neighbors in world metres for explicit original IDs, bounded output. Fixed positions; not a fluid solver.",
        "particle-neighbors", dcc_compute_particles::inspect_neighbors,
        ports::Spec::new("particles", "rows", ports::Array, "/unit", "world", None),
        "particles/neighbor-query.json"
    ),
    operation!(
        "texture", "texture", "evaluate-field", "compute_texture_ops__evaluate_field",
        "Read-only deterministic evaluation of a 2D periodic scalar field (sine, multi-octave fBM, or cellular distance/edge) in world meters with explicit footprint filtering.",
        "texture-evaluate-field", dcc_compute_texture::evaluate_field,
        ports::Spec::new("field", "values", ports::Array, "meters", "field_2d", None),
        "texture/evaluate-field.json"
    ),
    operation!(
        "texture", "texture", "bake", "compute_texture_ops__bake_material_report",
        "Read-only CPU bake report for an editable procedural PBR material recipe: returns semantic channel metadata, separate recipe/payload digests, size comparison, normal convention diagnostics, and glTF 2.0 core compatibility notes.",
        "texture-bake", dcc_compute_texture::bake_material_report,
        ports::Spec::new("recipe", "channels", ports::Array, "meters", "texture_2d", None),
        "texture/bake.json"
    ),
    operation!(
        "texture", "texture", "preset", "",
        "Get an editable material recipe by name.",
        "texture-preset", preset,
        ports::Spec::new("preset", "height_layers", ports::Array, "meters", "texture_2d", None),
        "texture/preset.json"
    ),
    operation!(
        "texture", "texture", "tangent-audit", "compute_texture_ops__audit_tangent_space",
        "Compare supplied corner tangent frames and decoded linear normal samples to a reference. Invalid evidence stays unscored.",
        "texture-tangent-audit", dcc_compute_texture::tangent::audit,
        ports::Spec::new("corners", "corners", ports::Array, "unit_vectors", "tangent", None),
        "texture/tangent-audit.json"
    ),
    operation!(
        "texture", "texture", "atlas-pad", "compute_texture_ops__pad_atlas",
        "Rasterize one UV tile, return ownership and ambiguity, and extend raw RGBA8 into uncontested gutters by exact pixel distance.",
        "texture-atlas-pad", dcc_compute_texture::atlas::pad,
        ports::Spec::new("triangles", "rgba", ports::Array, "pixels", "uv_tile", None),
        "texture/atlas-pad.json"
    ),
    operation!(
        "texture", "material", "channels", "compute_material_ops__channels",
        "Audit explicit material bindings or losslessly pack and unpack aligned linear R8 planes as occlusion, roughness, metallic RGB.",
        "material-channels", dcc_compute_texture::material::channels,
        ports::Spec::new("operation", "result", ports::Object, "raw_samples", "texture_2d", None),
        "material/channels.json"
    ),
    operation!(
        "scene", "scene", "impact", "compute_scene_ops__dependency_impact",
        "Inspect a revisioned asset graph for upstream dependencies, affected consumers and cycles. No scene access or scheduling.",
        "scene-impact", dcc_compute_scene::impact,
        ports::Spec::new("assets", "refresh_order", ports::Array, "milliseconds", "dependency_graph", None),
        "scene/impact.json"
    ),
    operation!(
        "mesh", "mesh", "xpbd-step", "compute_mesh_ops__xpbd_step",
        "Step a bounded distance and plane XPBD snapshot. Return new states, energy and residuals without scene mutation.",
        "mesh-xpbd-step", dcc_compute_mesh::xpbd::evaluate_step,
        ports::Spec::new("particles", "state", ports::Object, "/config/unit", "shared", Some("seconds")),
        "mesh/xpbd-step.json"
    ),
    operation!(
        "particles", "particles", "dynamics", "compute_particle_ops__dynamics",
        "Inspect or advance WCSPH with SI volume, spacing, wall and momentum diagnostics. Signed pressure is experimental. Reuse the returned checkpoint to resume.",
        "particles-dynamics", dcc_compute_particles::dynamics::dynamics,
        ports::Spec::new("source", "particles", ports::Array, "meters", "world", Some("seconds")),
        "particles/dynamics.json"
    ),
    operation!(
        "mesh", "mesh", "curve-sweep", "compute_mesh_ops__sweep_curve",
        "Create editable indexed geometry from an open centerline and circular or polygon profile using rotation-minimizing frames. Local fold diagnostics only.",
        "mesh-curve-sweep", dcc_compute_mesh::curve_sweep::editable_sweep,
        ports::Spec::new("sections", "mesh", ports::Object, "/unit", "curve", None),
        "mesh/curve-sweep.json"
    ),
    operation!(
        "mesh", "mesh", "distance", "compute_mesh_ops__intrinsic_distance",
        "Multi-source edge-path distances with explicit barriers. Optional finite-element heat comparison on uncut patches. No scene edits or exact geodesic claim.",
        "mesh-distance", dcc_compute_mesh::distance::distances,
        ports::Spec::new("object", "vertices", ports::Array, "/unit", "world", None),
        "mesh/distance.json"
    ),
    operation!(
        "mesh", "mesh", "decimate", "compute_mesh_ops__decimate",
        "Build a separate LOD using bounded quadrics and measured two-sided samples. Optional UV, tangent and skin fields require an explicit rest error bound and checked pose inputs for skinning.",
        "mesh-decimate", dcc_compute_mesh::decimate::decimate,
        ports::Spec::new("object", "object", ports::Object, "/unit", "world", None),
        "mesh/decimate-attributes.json"
    ),
    operation!(
        "mesh", "mesh", "remesh", "compute_mesh_ops__remesh_patch",
        "Propose bounded local splits, collapses, flips and projected tangential relaxation on an explicitly selected indexed manifold patch.",
        "mesh-remesh", dcc_compute_mesh::remesh::remesh,
        ports::Spec::new("object", "object", ports::Object, "/unit", "world", None),
        "mesh/remesh.json"
    ),
    operation!(
        "mesh", "rig", "bind", "compute_rig_ops__bind",
        "Check a supplied skeleton against a closed convex mesh, return distance and anchored diffusion weights only for strictly interior bones.",
        "rig-bind", dcc_compute_mesh::rig::bind,
        ports::Spec::new("object", "weights", ports::Array, "/unit", "shared", None),
        "rig/bind.json"
    ),
    operation!(
        "mesh", "rig", "bind-shell", "compute_rig_ops__bind_shell",
        "Classify supplied joints using oriented solid angles and screen entire bones against a closed shell. Withhold weights on open, touching, ambiguous or unsupported geometry.",
        "rig-bind", dcc_compute_mesh::rig::shell::bind_shell,
        ports::Spec::new("object", "weights", ports::Array, "/unit", "shared", None),
        "rig/bind-shell.json"
    ),
    operation!(
        "mesh", "rig", "verify-skin", "compute_rig_ops__verify_skin",
        "Compare one linear skin pose with observed world vertices by ID. Return rest and posed errors in metres, including valid tolerance failures.",
        "rig-verify-skin", dcc_compute_mesh::rig::verify::verify_skin,
        ports::Spec::new("vertices", "residuals", ports::Array, "/unit", "world", Some("seconds")),
        "rig/verify-skin.json"
    ),
    operation!(
        "mesh", "rig", "fit-skin", "compute_rig_ops__fit_skin",
        "Fit nonnegative normalized weights on a supplied joint palette and training poses. Return locked rows and unmet optimality tolerance explicitly. Use separate observations for validation.",
        "rig-fit-skin", dcc_compute_mesh::rig::fit::fit_skin,
        ports::Spec::new("vertices", "rows", ports::Array, "/unit", "world", Some("seconds")),
        "rig/fit-skin.json"
    ),
    operation!(
        "mesh", "hair", "strand", "compute_hair_ops__step_rooted_strand",
        "Sample a rooted planar strand with XPBD stretch and optional bend chords against a Y floor. No twist or arbitrary contact.",
        "hair-strand", dcc_compute_mesh::strand::simulate,
        ports::Spec::new("particles", "samples", ports::Array, "meters", "xy", Some("seconds")),
        "hair/strand.json"
    ),
    operation!(
        "mesh", "hair", "ribbon", "compute_hair_ops__step_ribbon",
        "Advance a driven 3D hair card with stretch, shear, bend chords, optional signed twist and floor friction. No self or inter-card collision response.",
        "hair-ribbon", dcc_compute_mesh::ribbon::simulate,
        ports::Spec::new("rows", "samples", ports::Array, "meters", "world", Some("seconds")),
        "hair/ribbon.json"
    ),
    operation!(
        "motion", "motion", "retarget", "compute_motion_ops__retarget",
        "Transfer explicitly mapped rigid motion between rest frames, preserving unselected target tracks.",
        "motion-retarget", dcc_compute_motion::retarget::transfer,
        ports::Spec::new("source", "clip", ports::Object, "meters", "joint_local", Some("seconds")),
        "motion/retarget.json"
    ),
    operation!(
        "motion", "motion", "reduce", "compute_motion_ops__reduce_keys",
        "Reduce editable rigid hierarchy tracks under scalar, local and world motion budgets. Protect events and STEP discontinuities.",
        "motion-reduce", dcc_compute_motion::reduce,
        ports::Spec::new("clip", "clip", ports::Object, "meters", "joint_local", Some("seconds")),
        "motion/reduce.json"
    ),
    operation!(
        "motion", "motion", "quality", "compute_motion_ops__quality",
        "Measure signed stance gaps, support-relative drift, tracking and seam discontinuities in world-space motion samples.",
        "motion-quality", dcc_compute_motion::quality::inspect,
        ports::Spec::new("tracks", "findings", ports::Array, "meters", "world", Some("seconds")),
        "motion/quality.json"
    ),
    operation!(
        "mesh", "pcg", "scatter", "compute_pcg_ops__scatter",
        "Sample weighted coplanar placements with minimum spacing and a bounded attempt count. Optional disjoint tiles assign ownership after global acceptance.",
        "pcg-scatter", dcc_compute_mesh::scatter::scatter,
        ports::Spec::new("object", "placements", ports::Array, "/unit", "world", None),
        "pcg/tiles.json"
    ),
    operation!(
        "render", "render", "compare", "compute_render_ops__compare",
        "Measure decoded scene-linear channels on common valid support, preserving HDR differences, masks and signed window coordinates.",
        "render-compare", dcc_compute_render::compare,
        ports::Spec::new("reference", "residual", ports::Object, "scene_linear", "image", Some("frame_ids")),
        "render/compare.json"
    ),
    operation!(
        "render", "render", "reproject", "compute_render_ops__reproject",
        "Validate explicit integer current-to-previous correspondences and measure temporal residuals only on matched color samples.",
        "render-reproject", dcc_compute_render::temporal::reproject,
        ports::Spec::new("previous", "status", ports::Array, "pixels", "image", Some("seconds")),
        "render/reproject.json"
    ),
    operation!(
        "render", "render", "refine-temporal", "compute_render_ops__refine_temporal",
        "Refine motion-compensated alpha, depth and normal fields with subpixel sampling, forward-backward consistency, occlusion masks, robust relative-depth alignment, scene-cut reset and protected opaque region constraints.",
        "render-refine-temporal", dcc_compute_render::temporal::refine,
        ports::Spec::new("previous", "alpha", ports::Array, "pixels", "image", Some("seconds")),
        "render/refine-temporal.json"
    ),
    operation!(
        "render", "render", "track-camera", "compute_render_ops__track_camera",
        "Estimate a relative monocular camera track from 2D feature observations with explicit handedness, lens hypothesis, foreground masks, rejection diagnostics and independent holdout reprojection residuals.",
        "render-track-camera", dcc_compute_render::camera_track::track_camera,
        ports::Spec::new("frames", "frames", ports::Array, "relative_scene_units", "world", Some("seconds")),
        "render/track-camera.json"
    ),
    operation!(
        "media", "media", "denoise-plan", "compute_media_ops__plan_render_denoise",
        "Build a read-only schema-1 job for an installed CPU Blender denoise provider. No file access, process launch or capability assumption.",
        "media-denoise-plan", dcc_compute_media::plan,
        ports::Spec::new("source", "job", ports::Object, "pixels", "image", Some("frame_ids")),
        "media/denoise-plan.json"
    ),
    operation!(
        "texture", "texture", "pixels", "compute_texture_ops__material_pixels",
        "Bake a bounded editable recipe into raw row-major material channels. Return the recipe and payload digests alongside the data. No file writes.",
        "texture-pixels", dcc_compute_texture::bake::pixels,
        ports::Spec::new("bake", "data", ports::Object, "meters", "texture_2d", None),
        "texture/pixels.json"
    ),
    operation!(
        "mesh", "mesh", "reference-contour", "compute_mesh_ops__reference_contour",
        "Measure bidirectional visible silhouette distances and return calibrated depth, signed disagreement and stable face identities. No inferred pose or geometry edits.",
        "mesh-reference-projection", dcc_compute_mesh::reference_projection::project_contours,
        ports::Spec::new("candidate_faces", "contour", ports::Object, "/unit", "calibrated_camera", None),
        "mesh/reference-contour.json"
    ),
    operation!(
        "cloth", "cloth", "membrane", "compute_cloth_ops__membrane",
        "Measure SI orthotropic membrane and rest-flat hinge energies or advance an editable cloth state with explicit anchors, seams and a translating plane. No general mesh collision or tearing.",
        "cloth-membrane", dcc_compute_mesh::cloth::simulate,
        ports::Spec::new("state", "state", ports::Object, "meters", "world", Some("seconds")),
        "cloth/membrane.json"
    ),
    operation!(
        "soft-body", "soft-body", "deform", "compute_soft_body_ops__deform",
        "Evaluate SI corotated tetrahedral elasticity, mass and skin positions or integrate explicit loads and attachments. Refuse inverted, singular and unsupported elements.",
        "soft-body-deform", dcc_compute_mesh::soft_body::simulate,
        ports::Spec::new("state", "state", ports::Object, "meters", "world", Some("seconds")),
        "soft-body/deform.json"
    ),
    operation!(
        "rigid", "rigid", "step", "compute_rigid_ops__step",
        "Advance spherical rigid pieces with swept impact times, frictional impulses, distance joints and explicit tensile bond loss. No general fracture propagation.",
        "rigid-step", dcc_compute_mesh::rigid::simulate,
        ports::Spec::new("state", "state", ports::Object, "meters", "world", Some("seconds")),
        "rigid/step.json"
    ),
    operation!(
        "volume", "volume", "step", "compute_volume_ops__step",
        "Advect periodic SI density, excess temperature and face velocities in dense or sparse storage. Report full-domain pressure projection and conservation diagnostics.",
        "volume-step", dcc_compute_volume::simulate,
        ports::Spec::new("state", "state", ports::Object, "meters", "world", Some("seconds")),
        "volume/step.json"
    ),
];

pub fn capabilities() -> Value {
    let operations: Vec<_> = OPERATIONS.iter().filter(|op| op.enabled()).map(|op| json!({
        "operation_version":1,"domain":op.domain,"command":op.command,"tool":(!op.tool.is_empty()).then_some(op.tool),
        "feature":op.feature,"example":op.example,"node":op.node_descriptor(),
        "description":op.description,"input_schema":op.schema()
    })).collect();
    json!({"ok":true,"report":{"abi_version":ABI_VERSION,"operations":operations}})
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
