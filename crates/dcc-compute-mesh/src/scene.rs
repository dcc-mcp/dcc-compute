//! Instance-aware conservative world bounds, batch region/frustum candidate queries,
//! and incremental changed-ID BVH refit in f64.
//!
//! Host-neutral and read-only. Candidate sets are conservative broad-phase supersets:
//! they do not certify pixel visibility, occlusion, contact, or scene state.

use crate::spatial::Aabb;
use crate::{Unit, V};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

const LEAF_SIZE: usize = 8;
const MAX_FRUSTUM_PLANES: usize = 64;
const DEFAULT_SCOPE: &str = "conservative f64 broad-phase world-bounds candidates only; no occlusion, pixel visibility, FPS claim, or scene mutation";

/// Typed prototype identifier (non-empty string).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PrototypeId(pub String);

/// Typed occurrence identifier (non-empty string).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OccurrenceId(pub String);

/// Row-major 3x4 affine transform `[m00, m01, m02, tx], [m10, m11, m12, ty], [m20, m21, m22, tz]`.
/// Supports translation, rotation, non-uniform/negative scale (mirroring), and shear.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Affine3 {
    pub rows: [[f64; 4]; 3],
}

impl Affine3 {
    pub const IDENTITY: Self = Self {
        rows: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
    };

    pub fn from_translation(t: V) -> Self {
        Self {
            rows: [
                [1.0, 0.0, 0.0, t[0]],
                [0.0, 1.0, 0.0, t[1]],
                [0.0, 0.0, 1.0, t[2]],
            ],
        }
    }

    pub fn is_finite(&self) -> bool {
        self.rows.iter().all(|r| r.iter().all(|v| v.is_finite()))
    }

    /// Determinant of the 3x3 linear part.
    pub fn determinant(&self) -> f64 {
        let r = &self.rows;
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    }

    pub fn transform_point(&self, p: V) -> V {
        let r = &self.rows;
        [
            r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2] + r[0][3],
            r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2] + r[1][3],
            r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2] + r[2][3],
        ]
    }
}

/// Serializable AABB with explicit `min` and `max` corners.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoxBounds {
    pub min: V,
    pub max: V,
}

impl BoxBounds {
    pub fn to_aabb(self) -> Result<Aabb, String> {
        validate_aabb(Aabb {
            min: self.min,
            max: self.max,
        })
    }

    pub fn from_aabb(a: Aabb) -> Self {
        Self {
            min: a.min,
            max: a.max,
        }
    }
}

/// Inward-facing half-space plane: a point `p` is inside/on iff `dot(normal, p) + offset >= 0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plane {
    pub normal: V,
    pub offset: f64,
}

/// Frustum (or arbitrary convex half-space volume) defined by inward-facing planes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frustum {
    pub planes: Vec<Plane>,
}

/// Prototype definition with caller-provided local AABB.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrototypeSpec {
    pub id: PrototypeId,
    pub local_bounds: BoxBounds,
}

/// Scene occurrence referencing a prototype with an affine world transform.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OccurrenceSpec {
    pub id: OccurrenceId,
    pub prototype_id: PrototypeId,
    pub world_transform: Affine3,
}

/// Incremental update to an existing occurrence.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OccurrenceUpdate {
    pub id: OccurrenceId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prototype_id: Option<PrototypeId>,
    pub world_transform: Affine3,
}

/// Refit batch applied at a strictly newer revision.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RefitSpec {
    pub revision: u64,
    pub updates: Vec<OccurrenceUpdate>,
}

/// Named region query input.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedRegionQuery {
    pub id: String,
    pub bounds: BoxBounds,
}

/// Named frustum query input.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NamedFrustumQuery {
    pub id: String,
    pub frustum: Frustum,
}

/// Typed CLI/MCP request envelope for scene world-bounds indexing and queries.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneBoundsRequest {
    pub schema_version: u32,
    pub unit: Unit,
    pub revision: u64,
    pub prototypes: Vec<PrototypeSpec>,
    pub occurrences: Vec<OccurrenceSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refit: Option<RefitSpec>,
    #[serde(default)]
    pub region_queries: Vec<NamedRegionQuery>,
    #[serde(default)]
    pub frustum_queries: Vec<NamedFrustumQuery>,
    #[serde(default)]
    pub compare_refit_with_rebuild: bool,
    #[serde(default)]
    pub include_world_bounds: bool,
    #[serde(default)]
    pub include_changes: bool,
}

/// Result of a single named spatial query, sorted deterministically by occurrence ID.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryResult {
    pub id: String,
    pub candidate_count: usize,
    pub occurrence_ids: Vec<OccurrenceId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub changes: Option<MembershipChange>,
}

/// Computed world AABB for a single occurrence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OccurrenceBounds {
    pub id: OccurrenceId,
    pub prototype_id: PrototypeId,
    pub world_bounds: BoxBounds,
    pub mirrored: bool,
    pub singular: bool,
}

/// Summary statistics from an incremental refit pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RefitStats {
    pub updated_count: usize,
    pub dirty_nodes: usize,
}

/// Measured wall-clock durations in milliseconds for the SDK call.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SceneTimings {
    pub build_ms: f64,
    pub refit_ms: f64,
    pub query_ms: f64,
}

/// Structured report returned by `evaluate_scene_bounds`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneBoundsReport {
    pub schema_version: u32,
    pub unit: Unit,
    pub initial_revision: u64,
    pub final_revision: u64,
    pub scope: &'static str,
    pub prototype_count: usize,
    pub occurrence_count: usize,
    pub mirrored_occurrence_count: usize,
    pub singular_transform_count: usize,
    pub bvh_node_count: usize,
    pub refit_applied: bool,
    pub refit_updated_count: usize,
    pub refit_dirty_nodes: usize,
    pub region_results: Vec<QueryResult>,
    pub frustum_results: Vec<QueryResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refit_matches_rebuild: Option<bool>,
    pub timings_ms: SceneTimings,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub world_bounds: Vec<OccurrenceBounds>,
}

fn validate_aabb(b: Aabb) -> Result<Aabb, String> {
    if (0..3).any(|k| !b.min[k].is_finite() || !b.max[k].is_finite() || b.min[k] > b.max[k]) {
        return Err("invalid AABB: bounds must be finite with min <= max".into());
    }
    Ok(b)
}

fn validate_frustum(f: &Frustum) -> Result<(), String> {
    if f.planes.is_empty() {
        return Err("invalid frustum: at least one plane is required".into());
    }
    if f.planes.len() > MAX_FRUSTUM_PLANES {
        return Err(format!(
            "invalid frustum: plane count {} exceeds limit {MAX_FRUSTUM_PLANES}",
            f.planes.len()
        ));
    }
    for p in &f.planes {
        if !p.offset.is_finite() || p.normal.iter().any(|v| !v.is_finite()) {
            return Err("invalid frustum plane: normal and offset must be finite".into());
        }
        let n2 = p.normal[0] * p.normal[0] + p.normal[1] * p.normal[1] + p.normal[2] * p.normal[2];
        if !n2.is_finite() || n2 == 0.0 {
            return Err("invalid frustum plane: normal must be non-zero".into());
        }
    }
    Ok(())
}

/// Compute a conservative world-space AABB for a local AABB under an arbitrary 3x4 affine
/// transform (including negative scale, shear, and rotation) using f64 interval arithmetic
/// widened by a tight IEEE 754 rounding-error bound so transformed corners are never excluded.
pub fn transform_bounds_conservative(local: Aabb, xf: &Affine3) -> Result<Aabb, String> {
    validate_aabb(local)?;
    if !xf.is_finite() {
        return Err("invalid affine transform: entries must be finite".into());
    }
    let mut min = [0.0; 3];
    let mut max = [0.0; 3];
    for r in 0..3 {
        let t = xf.rows[r][3];
        let mut lo = t;
        let mut hi = t;
        let mut abs_sum = t.abs();
        for c in 0..3 {
            let m = xf.rows[r][c];
            let a = m * local.min[c];
            let b = m * local.max[c];
            lo += a.min(b);
            hi += a.max(b);
            abs_sum += a.abs().max(b.abs());
        }
        if !lo.is_finite() || !hi.is_finite() || !abs_sum.is_finite() {
            return Err("world bounds overflow: transformed coordinates must be finite".into());
        }
        // Up to 4 rounding operations (1 product + 3 sums) per axis in f64.
        let slack = 4.0 * f64::EPSILON * abs_sum;
        min[r] = lo - slack;
        max[r] = hi + slack;
    }
    Ok(Aabb { min, max })
}

#[inline]
fn union_aabb(a: Aabb, b: Aabb) -> Aabb {
    Aabb {
        min: [
            a.min[0].min(b.min[0]),
            a.min[1].min(b.min[1]),
            a.min[2].min(b.min[2]),
        ],
        max: [
            a.max[0].max(b.max[0]),
            a.max[1].max(b.max[1]),
            a.max[2].max(b.max[2]),
        ],
    }
}

#[inline]
fn aabb_overlaps(a: Aabb, b: Aabb) -> bool {
    a.max[0] >= b.min[0]
        && b.max[0] >= a.min[0]
        && a.max[1] >= b.min[1]
        && b.max[1] >= a.min[1]
        && a.max[2] >= b.min[2]
        && b.max[2] >= a.min[2]
}

/// Conservative p-vertex half-space test against all frustum planes in f64.
#[inline]
fn aabb_intersects_frustum(b: Aabb, frustum: &Frustum) -> bool {
    for p in &frustum.planes {
        let px = if p.normal[0] >= 0.0 {
            b.max[0]
        } else {
            b.min[0]
        };
        let py = if p.normal[1] >= 0.0 {
            b.max[1]
        } else {
            b.min[1]
        };
        let pz = if p.normal[2] >= 0.0 {
            b.max[2]
        } else {
            b.min[2]
        };
        let t0 = p.normal[0] * px;
        let t1 = p.normal[1] * py;
        let t2 = p.normal[2] * pz;
        let dist = t0 + t1 + t2 + p.offset;
        let tol = 4.0 * f64::EPSILON * (t0.abs() + t1.abs() + t2.abs() + p.offset.abs());
        if dist < -tol {
            return false;
        }
    }
    true
}

#[derive(Debug, Clone)]
struct BvhNode {
    bounds: Aabb,
    /// For internal nodes: index of left child (right child is `left_or_first + 1`).
    /// For leaves: starting offset into `SceneIndex::indices`.
    left_or_first: usize,
    /// `0` for internal nodes; number of occurrence slots in leaf otherwise.
    count: usize,
}

#[derive(Debug, Clone)]
struct OccurrenceEntry {
    id: OccurrenceId,
    prototype_id: PrototypeId,
    world_transform: Affine3,
    world_bounds: Aabb,
    mirrored: bool,
    singular: bool,
}

/// Flat binary BVH over occurrence conservative world AABBs with O(K log N) incremental refit.
#[derive(Debug, Clone)]
pub struct SceneIndex {
    unit: Unit,
    revision: u64,
    prototypes: BTreeMap<PrototypeId, Aabb>,
    occurrences: Vec<OccurrenceEntry>,
    id_to_slot: BTreeMap<OccurrenceId, usize>,
    indices: Vec<usize>,
    nodes: Vec<BvhNode>,
    parents: Vec<usize>,
    leaf_of_slot: Vec<usize>,
    dirty_stamp: Vec<u32>,
    stamp_gen: u32,
}

impl SceneIndex {
    /// Build a deterministic `SceneIndex` from typed prototypes and occurrences.
    pub fn build(
        unit: Unit,
        revision: u64,
        prototypes: &[PrototypeSpec],
        occurrences: &[OccurrenceSpec],
    ) -> Result<Self, String> {
        let mut proto_map = BTreeMap::new();
        for p in prototypes {
            if p.id.0.is_empty() {
                return Err("prototype id must be non-empty".into());
            }
            let local = p.local_bounds.to_aabb()?;
            if proto_map.insert(p.id.clone(), local).is_some() {
                return Err(format!("duplicate prototype id: {}", p.id.0));
            }
        }

        let mut entries = Vec::with_capacity(occurrences.len());
        let mut id_to_slot = BTreeMap::new();
        for o in occurrences {
            if o.id.0.is_empty() {
                return Err("occurrence id must be non-empty".into());
            }
            let Some(&local) = proto_map.get(&o.prototype_id) else {
                return Err(format!(
                    "occurrence '{}' references unknown prototype '{}'",
                    o.id.0, o.prototype_id.0
                ));
            };
            let world_bounds = transform_bounds_conservative(local, &o.world_transform)?;
            let det = o.world_transform.determinant();
            if !det.is_finite() {
                return Err(format!(
                    "occurrence '{}' has non-finite transform determinant",
                    o.id.0
                ));
            }
            let slot = entries.len();
            if id_to_slot.insert(o.id.clone(), slot).is_some() {
                return Err(format!("duplicate occurrence id: {}", o.id.0));
            }
            entries.push(OccurrenceEntry {
                id: o.id.clone(),
                prototype_id: o.prototype_id.clone(),
                world_transform: o.world_transform,
                world_bounds,
                mirrored: det < 0.0,
                singular: det == 0.0,
            });
        }

        let mut index = Self {
            unit,
            revision,
            prototypes: proto_map,
            occurrences: entries,
            id_to_slot,
            indices: Vec::new(),
            nodes: Vec::new(),
            parents: Vec::new(),
            leaf_of_slot: Vec::new(),
            dirty_stamp: Vec::new(),
            stamp_gen: 0,
        };
        index.build_bvh();
        Ok(index)
    }

    fn build_bvh(&mut self) {
        let n = self.occurrences.len();
        self.indices = (0..n).collect();
        self.nodes.clear();
        self.parents.clear();
        self.leaf_of_slot = vec![usize::MAX; n];
        if n == 0 {
            self.dirty_stamp.clear();
            return;
        }
        let est_nodes = 2 * n;
        self.nodes.reserve(est_nodes);
        self.parents.reserve(est_nodes);

        // Allocate root slot at index 0.
        self.nodes.push(BvhNode {
            bounds: self.occurrences[0].world_bounds,
            left_or_first: 0,
            count: 0,
        });
        self.parents.push(usize::MAX);
        self.subdivide(0, 0, n);
        self.dirty_stamp = vec![0; self.nodes.len()];
        self.stamp_gen = 0;
    }

    fn subdivide(&mut self, node_idx: usize, start: usize, end: usize) {
        let mut bounds = self.occurrences[self.indices[start]].world_bounds;
        let mut cmin = [
            bounds.min[0] * 0.5 + bounds.max[0] * 0.5,
            bounds.min[1] * 0.5 + bounds.max[1] * 0.5,
            bounds.min[2] * 0.5 + bounds.max[2] * 0.5,
        ];
        let mut cmax = cmin;
        for &slot in &self.indices[start + 1..end] {
            let b = self.occurrences[slot].world_bounds;
            bounds = union_aabb(bounds, b);
            for k in 0..3 {
                let c = b.min[k] * 0.5 + b.max[k] * 0.5;
                cmin[k] = cmin[k].min(c);
                cmax[k] = cmax[k].max(c);
            }
        }
        self.nodes[node_idx].bounds = bounds;

        let count = end - start;
        if count <= LEAF_SIZE {
            self.nodes[node_idx].left_or_first = start;
            self.nodes[node_idx].count = count;
            for &slot in &self.indices[start..end] {
                self.leaf_of_slot[slot] = node_idx;
            }
            return;
        }

        let mut axis = 0;
        let mut best_extent = cmax[0] - cmin[0];
        for k in 1..3 {
            let ext = cmax[k] - cmin[k];
            if ext > best_extent {
                best_extent = ext;
                axis = k;
            }
        }

        let mid = start + count / 2;
        let occurrences = &self.occurrences;
        let slice = &mut self.indices[start..end];
        let rel_mid = mid - start;
        slice.select_nth_unstable_by(rel_mid, |&a, &b| {
            let ba = occurrences[a].world_bounds;
            let bb = occurrences[b].world_bounds;
            let ca = ba.min[axis] * 0.5 + ba.max[axis] * 0.5;
            let cb = bb.min[axis] * 0.5 + bb.max[axis] * 0.5;
            ca.total_cmp(&cb)
                .then_with(|| occurrences[a].id.cmp(&occurrences[b].id))
        });

        // Pre-order allocation guarantees parent_idx < child_idx for all nodes.
        let left_idx = self.nodes.len();
        self.nodes.push(BvhNode {
            bounds,
            left_or_first: 0,
            count: 0,
        });
        self.nodes.push(BvhNode {
            bounds,
            left_or_first: 0,
            count: 0,
        });
        self.parents.push(node_idx);
        self.parents.push(node_idx);
        self.nodes[node_idx].left_or_first = left_idx;
        self.nodes[node_idx].count = 0;

        self.subdivide(left_idx, start, mid);
        self.subdivide(left_idx + 1, mid, end);
    }

    pub fn unit(&self) -> Unit {
        self.unit
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn prototype_count(&self) -> usize {
        self.prototypes.len()
    }

    pub fn occurrence_count(&self) -> usize {
        self.occurrences.len()
    }

    pub fn bvh_node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn mirrored_occurrence_count(&self) -> usize {
        self.occurrences.iter().filter(|o| o.mirrored).count()
    }

    pub fn singular_transform_count(&self) -> usize {
        self.occurrences.iter().filter(|o| o.singular).count()
    }

    /// Approximate heap memory held by the index containers in bytes (excludes allocator overhead).
    pub fn estimated_bytes(&self) -> usize {
        self.prototypes.len() * (std::mem::size_of::<PrototypeId>() + std::mem::size_of::<Aabb>())
            + self.occurrences.capacity() * std::mem::size_of::<OccurrenceEntry>()
            + self.id_to_slot.len()
                * (std::mem::size_of::<OccurrenceId>() + std::mem::size_of::<usize>())
            + self.indices.capacity() * std::mem::size_of::<usize>()
            + self.nodes.capacity() * std::mem::size_of::<BvhNode>()
            + self.parents.capacity() * std::mem::size_of::<usize>()
            + self.leaf_of_slot.capacity() * std::mem::size_of::<usize>()
            + self.dirty_stamp.capacity() * std::mem::size_of::<u32>()
            + self
                .occurrences
                .iter()
                .map(|o| o.id.0.capacity() + o.prototype_id.0.capacity())
                .sum::<usize>()
    }

    /// Incrementally update changed occurrences and refit only affected BVH ancestors.
    /// Rejects revision regressions, duplicate IDs in the batch, unknown IDs, and invalid transforms.
    pub fn refit(
        &mut self,
        new_revision: u64,
        updates: &[OccurrenceUpdate],
    ) -> Result<RefitStats, String> {
        if new_revision <= self.revision {
            return Err(format!(
                "refit revision {new_revision} must be strictly greater than current revision {}",
                self.revision
            ));
        }

        // Validate all updates atomically before mutating index state.
        let mut seen = BTreeSet::new();
        let mut staged = Vec::with_capacity(updates.len());
        for u in updates {
            if u.id.0.is_empty() {
                return Err("occurrence id must be non-empty".into());
            }
            if !seen.insert(&u.id) {
                return Err(format!(
                    "duplicate occurrence id in refit batch: {}",
                    u.id.0
                ));
            }
            let Some(&slot) = self.id_to_slot.get(&u.id) else {
                return Err(format!("unknown occurrence id for refit: {}", u.id.0));
            };
            let proto_id = u
                .prototype_id
                .as_ref()
                .unwrap_or(&self.occurrences[slot].prototype_id);
            let Some(&local) = self.prototypes.get(proto_id) else {
                return Err(format!(
                    "occurrence '{}' references unknown prototype '{}'",
                    u.id.0, proto_id.0
                ));
            };
            let world_bounds = transform_bounds_conservative(local, &u.world_transform)?;
            let det = u.world_transform.determinant();
            if !det.is_finite() {
                return Err(format!(
                    "occurrence '{}' has non-finite transform determinant",
                    u.id.0
                ));
            }
            staged.push((slot, proto_id.clone(), u.world_transform, world_bounds, det));
        }

        self.revision = new_revision;
        if staged.is_empty() {
            return Ok(RefitStats {
                updated_count: 0,
                dirty_nodes: 0,
            });
        }

        // Bump generation stamp to mark dirty nodes without clearing the whole array.
        if self.stamp_gen == u32::MAX {
            self.dirty_stamp.fill(0);
            self.stamp_gen = 1;
        } else {
            self.stamp_gen += 1;
        }
        let stamp = self.stamp_gen;
        let mut dirty = Vec::new();

        for (slot, proto_id, xf, wb, det) in staged {
            let entry = &mut self.occurrences[slot];
            entry.prototype_id = proto_id;
            entry.world_transform = xf;
            entry.world_bounds = wb;
            entry.mirrored = det < 0.0;
            entry.singular = det == 0.0;

            let mut cur = self.leaf_of_slot[slot];
            while cur != usize::MAX && self.dirty_stamp[cur] != stamp {
                self.dirty_stamp[cur] = stamp;
                dirty.push(cur);
                cur = self.parents[cur];
            }
        }

        // Because BVH nodes are allocated pre-order (parent < child), processing dirty
        // nodes in descending index order guarantees every child is updated before its parent.
        dirty.sort_unstable_by(|a, b| b.cmp(a));
        let dirty_count = dirty.len();
        for node_idx in dirty {
            let count = self.nodes[node_idx].count;
            let first = self.nodes[node_idx].left_or_first;
            if count > 0 {
                let mut bounds = self.occurrences[self.indices[first]].world_bounds;
                for &slot in &self.indices[first + 1..first + count] {
                    bounds = union_aabb(bounds, self.occurrences[slot].world_bounds);
                }
                self.nodes[node_idx].bounds = bounds;
            } else {
                let left = self.nodes[first].bounds;
                let right = self.nodes[first + 1].bounds;
                self.nodes[node_idx].bounds = union_aabb(left, right);
            }
        }

        Ok(RefitStats {
            updated_count: updates.len(),
            dirty_nodes: dirty_count,
        })
    }

    /// Rebuild a fresh `SceneIndex` with the same unit, revision, prototypes, and current occurrences.
    pub fn rebuild(&self) -> Self {
        let mut cloned = self.clone();
        cloned.build_bvh();
        cloned
    }

    /// Query all occurrence IDs whose conservative world AABB overlaps `region` (inclusive).
    /// Results are sorted deterministically by `OccurrenceId`.
    pub fn query_region(&self, region: Aabb) -> Result<Vec<OccurrenceId>, String> {
        validate_aabb(region)?;
        let mut out = Vec::new();
        if self.nodes.is_empty() {
            return Ok(out);
        }
        let mut stack = vec![0usize];
        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx];
            if !aabb_overlaps(node.bounds, region) {
                continue;
            }
            if node.count > 0 {
                for &slot in &self.indices[node.left_or_first..node.left_or_first + node.count] {
                    if aabb_overlaps(self.occurrences[slot].world_bounds, region) {
                        out.push(self.occurrences[slot].id.clone());
                    }
                }
            } else {
                stack.push(node.left_or_first);
                stack.push(node.left_or_first + 1);
            }
        }
        out.sort_unstable();
        Ok(out)
    }

    /// Query all occurrence IDs whose conservative world AABB intersects `frustum`.
    /// Results are sorted deterministically by `OccurrenceId`.
    pub fn query_frustum(&self, frustum: &Frustum) -> Result<Vec<OccurrenceId>, String> {
        validate_frustum(frustum)?;
        let mut out = Vec::new();
        if self.nodes.is_empty() {
            return Ok(out);
        }
        let mut stack = vec![0usize];
        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx];
            if !aabb_intersects_frustum(node.bounds, frustum) {
                continue;
            }
            if node.count > 0 {
                for &slot in &self.indices[node.left_or_first..node.left_or_first + node.count] {
                    if aabb_intersects_frustum(self.occurrences[slot].world_bounds, frustum) {
                        out.push(self.occurrences[slot].id.clone());
                    }
                }
            } else {
                stack.push(node.left_or_first);
                stack.push(node.left_or_first + 1);
            }
        }
        out.sort_unstable();
        Ok(out)
    }

    pub fn query_regions_batch(&self, regions: &[Aabb]) -> Result<Vec<Vec<OccurrenceId>>, String> {
        regions.iter().map(|&r| self.query_region(r)).collect()
    }

    pub fn query_frusta_batch(&self, frusta: &[Frustum]) -> Result<Vec<Vec<OccurrenceId>>, String> {
        frusta.iter().map(|f| self.query_frustum(f)).collect()
    }

    /// Look up the conservative world bounds of a single occurrence by ID.
    pub fn world_bounds_of(&self, id: &OccurrenceId) -> Option<Aabb> {
        self.id_to_slot
            .get(id)
            .map(|&slot| self.occurrences[slot].world_bounds)
    }

    /// Return all occurrences' world bounds sorted deterministically by `OccurrenceId`.
    pub fn all_world_bounds(&self) -> Vec<OccurrenceBounds> {
        let mut out: Vec<_> = self
            .occurrences
            .iter()
            .map(|o| OccurrenceBounds {
                id: o.id.clone(),
                prototype_id: o.prototype_id.clone(),
                world_bounds: BoxBounds::from_aabb(o.world_bounds),
                mirrored: o.mirrored,
                singular: o.singular,
            })
            .collect();
        out.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MembershipChange {
    pub entered: Vec<OccurrenceId>,
    pub exited: Vec<OccurrenceId>,
}
fn run_queries(
    index: &SceneIndex,
    req: &SceneBoundsRequest,
) -> Result<(Vec<QueryResult>, Vec<QueryResult>), String> {
    let mut region_results = Vec::with_capacity(req.region_queries.len());
    for q in &req.region_queries {
        let ids = index.query_region(q.bounds.to_aabb()?)?;
        region_results.push(QueryResult {
            id: q.id.clone(),
            candidate_count: ids.len(),
            occurrence_ids: ids,
            changes: None,
        });
    }
    let mut frustum_results = Vec::with_capacity(req.frustum_queries.len());
    for q in &req.frustum_queries {
        let ids = index.query_frustum(&q.frustum)?;
        frustum_results.push(QueryResult {
            id: q.id.clone(),
            candidate_count: ids.len(),
            occurrence_ids: ids,
            changes: None,
        });
    }

    Ok((region_results, frustum_results))
}

// JSON strings can expand up to sixfold when control bytes are escaped.
// Account for the quotes and a separator without allocating a second ID.
fn candidate_bytes(id: &str) -> usize {
    id.bytes().fold(3usize, |size, b| {
        size.saturating_add(match b {
            b'"' | b'\\' | 8 | 9 | 10 | 12 | 13 => 2,
            0..=31 => 6,
            _ => 1,
        })
    })
}

fn validate_batch(req: &SceneBoundsRequest) -> Result<(), String> {
    let query_count = req
        .region_queries
        .len()
        .saturating_add(req.frustum_queries.len());
    if (req.include_changes || req.compare_refit_with_rebuild)
        && (req.refit.as_ref().is_none_or(|r| r.updates.is_empty()) || query_count == 0)
    {
        return Err("membership or rebuild comparison requires updates and queries".into());
    }
    let bytes = req.occurrences.iter().fold(0usize, |size, o| {
        size.saturating_add(candidate_bytes(&o.id.0))
    });
    if query_count > 4096
        || req.occurrences.len() > 100000
        || req.prototypes.len() > 100000
        || req
            .refit
            .as_ref()
            .is_some_and(|s| s.updates.len() > req.occurrences.len())
        || bytes
            .saturating_mul(query_count)
            .saturating_mul(if req.include_changes { 2 } else { 1 })
            > 16 * 1024 * 1024
    {
        return Err("scene request or potential candidate output exceeds batch budget".into());
    }
    // Validate unique non-empty query IDs upfront.
    let mut region_ids = BTreeSet::new();
    for q in &req.region_queries {
        if q.id.is_empty() || !region_ids.insert(&q.id) {
            return Err("region query ids must be non-empty and unique".into());
        }
    }
    let mut frustum_ids = BTreeSet::new();
    for q in &req.frustum_queries {
        if q.id.is_empty() || !frustum_ids.insert(&q.id) {
            return Err("frustum query ids must be non-empty and unique".into());
        }
    }

    Ok(())
}

/// Evaluate a full typed `SceneBoundsRequest` (build, optional refit, batch queries,
/// optional refit-vs-rebuild verification).
pub fn evaluate_scene_bounds(req: SceneBoundsRequest) -> Result<SceneBoundsReport, String> {
    if req.schema_version != 1 {
        return Err("unsupported scene bounds schema_version (expected 1)".into());
    }
    validate_batch(&req)?;
    let t_build = Instant::now();
    let mut index = SceneIndex::build(req.unit, req.revision, &req.prototypes, &req.occurrences)?;
    let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

    let previous = if req.include_changes {
        Some(run_queries(&index, &req)?)
    } else {
        None
    };
    let mut refit_applied = false;
    let mut refit_updated_count = 0;
    let mut refit_dirty_nodes = 0;
    let mut refit_ms = 0.0;
    if let Some(refit) = &req.refit {
        let t_refit = Instant::now();
        let stats = index.refit(refit.revision, &refit.updates)?;
        refit_ms = t_refit.elapsed().as_secs_f64() * 1000.0;
        refit_applied = true;
        refit_updated_count = stats.updated_count;
        refit_dirty_nodes = stats.dirty_nodes;
    }

    let t_query = Instant::now();
    let (mut region_results, mut frustum_results) = run_queries(&index, &req)?;
    if let Some((old_regions, old_frusta)) = previous {
        for (now, before) in region_results
            .iter_mut()
            .chain(&mut frustum_results)
            .zip(old_regions.into_iter().chain(old_frusta))
        {
            let membership = |a: &[OccurrenceId], b: &[OccurrenceId]| {
                a.iter()
                    .filter(|id| b.binary_search(id).is_err())
                    .cloned()
                    .collect()
            };
            now.changes = Some(MembershipChange {
                entered: membership(&now.occurrence_ids, &before.occurrence_ids),
                exited: membership(&before.occurrence_ids, &now.occurrence_ids),
            })
        }
    }
    let query_ms = t_query.elapsed().as_secs_f64() * 1000.0;

    let refit_matches_rebuild = if req.compare_refit_with_rebuild {
        let rebuilt = index.rebuild();
        let mut matched = true;
        for (q, res) in req.region_queries.iter().zip(&region_results) {
            if rebuilt.query_region(q.bounds.to_aabb()?)? != res.occurrence_ids {
                matched = false;
                break;
            }
        }
        if matched {
            for (q, res) in req.frustum_queries.iter().zip(&frustum_results) {
                if rebuilt.query_frustum(&q.frustum)? != res.occurrence_ids {
                    matched = false;
                    break;
                }
            }
        }
        Some(matched)
    } else {
        None
    };

    let world_bounds = if req.include_world_bounds {
        index.all_world_bounds()
    } else {
        Vec::new()
    };

    Ok(SceneBoundsReport {
        schema_version: 1,
        unit: req.unit,
        initial_revision: req.revision,
        final_revision: index.revision(),
        scope: DEFAULT_SCOPE,
        prototype_count: index.prototype_count(),
        occurrence_count: index.occurrence_count(),
        mirrored_occurrence_count: index.mirrored_occurrence_count(),
        singular_transform_count: index.singular_transform_count(),
        bvh_node_count: index.bvh_node_count(),
        refit_applied,
        refit_updated_count,
        refit_dirty_nodes,
        region_results,
        frustum_results,
        refit_matches_rebuild,
        timings_ms: SceneTimings {
            build_ms,
            refit_ms,
            query_ms,
        },
        world_bounds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact 8-corner exhaustive oracle for world AABB in f64.
    fn eight_corner_oracle(local: Aabb, xf: &Affine3) -> Aabb {
        let xs = [local.min[0], local.max[0]];
        let ys = [local.min[1], local.max[1]];
        let zs = [local.min[2], local.max[2]];
        let mut min = [f64::INFINITY; 3];
        let mut max = [f64::NEG_INFINITY; 3];
        for &x in &xs {
            for &y in &ys {
                for &z in &zs {
                    let p = xf.transform_point([x, y, z]);
                    for k in 0..3 {
                        min[k] = min[k].min(p[k]);
                        max[k] = max[k].max(p[k]);
                    }
                }
            }
        }
        Aabb { min, max }
    }

    fn oracle_region_query(
        protos: &BTreeMap<PrototypeId, Aabb>,
        occs: &[OccurrenceSpec],
        region: Aabb,
    ) -> Vec<OccurrenceId> {
        let mut ids: Vec<_> = occs
            .iter()
            .filter(|o| {
                let b = eight_corner_oracle(protos[&o.prototype_id], &o.world_transform);
                aabb_overlaps(b, region)
            })
            .map(|o| o.id.clone())
            .collect();
        ids.sort_unstable();
        ids
    }

    fn oracle_frustum_query(
        protos: &BTreeMap<PrototypeId, Aabb>,
        occs: &[OccurrenceSpec],
        frustum: &Frustum,
    ) -> Vec<OccurrenceId> {
        let mut ids: Vec<_> = occs
            .iter()
            .filter(|o| {
                let b = eight_corner_oracle(protos[&o.prototype_id], &o.world_transform);
                aabb_intersects_frustum(b, frustum)
            })
            .map(|o| o.id.clone())
            .collect();
        ids.sort_unstable();
        ids
    }

    fn make_rotation_z_shear_scale(
        angle_rad: f64,
        sx: f64,
        sy: f64,
        sz: f64,
        shear_xy: f64,
        t: V,
    ) -> Affine3 {
        let (s, c) = angle_rad.sin_cos();
        Affine3 {
            rows: [
                [c * sx, c * shear_xy - s * sy, 0.0, t[0]],
                [s * sx, s * shear_xy + c * sy, 0.0, t[1]],
                [0.0, 0.0, sz, t[2]],
            ],
        }
    }

    fn box_frustum(min: V, max: V) -> Frustum {
        Frustum {
            planes: vec![
                Plane {
                    normal: [1.0, 0.0, 0.0],
                    offset: -min[0],
                },
                Plane {
                    normal: [-1.0, 0.0, 0.0],
                    offset: max[0],
                },
                Plane {
                    normal: [0.0, 1.0, 0.0],
                    offset: -min[1],
                },
                Plane {
                    normal: [0.0, -1.0, 0.0],
                    offset: max[1],
                },
                Plane {
                    normal: [0.0, 0.0, 1.0],
                    offset: -min[2],
                },
                Plane {
                    normal: [0.0, 0.0, -1.0],
                    offset: max[2],
                },
            ],
        }
    }

    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.next_f64()
        }
    }

    #[test]
    fn large_origin_precision_regression_fixture() {
        // Fixture from issue #34: cm units, local box X=[0, 3/128], Y/Z centered,
        // translation X=O+3/128, probe X=O+5/128; next revision shifts +1/16 cm so
        // old probe misses and O+13/128 hits.
        for origin in [0.0_f64, 1_000_000.0_f64] {
            if origin == 1_000_000.0 {
                // Confirm that premature f32 rounding produces a false negative.
                let o32 = origin as f32;
                let tx32 = o32 + (3.0_f64 / 128.0) as f32;
                let lo32 = tx32 + 0.0_f32;
                let hi32 = tx32 + (3.0_f64 / 128.0) as f32;
                let probe32 = o32 + (5.0_f64 / 128.0) as f32;
                assert_eq!(lo32, 1_000_000.0_f32);
                assert_eq!(hi32, 1_000_000.0_f32);
                assert_eq!(probe32, 1_000_000.0_f32 + 0.0625_f32);
                assert!(
                    probe32 > hi32,
                    "premature f32 rounding must miss the probe at large origin"
                );
            }

            let proto_id = PrototypeId("unit_cm_sliver".into());
            let occ_id = OccurrenceId("occ_precision".into());
            let local = Aabb {
                min: [0.0, -0.5, -0.5],
                max: [3.0 / 128.0, 0.5, 0.5],
            };
            let protos = vec![PrototypeSpec {
                id: proto_id.clone(),
                local_bounds: BoxBounds::from_aabb(local),
            }];
            let xf1 = Affine3::from_translation([origin + 3.0 / 128.0, 0.0, 0.0]);
            let occs = vec![OccurrenceSpec {
                id: occ_id.clone(),
                prototype_id: proto_id.clone(),
                world_transform: xf1,
            }];

            let probe_old = Aabb {
                min: [origin + 5.0 / 128.0, 0.0, 0.0],
                max: [origin + 5.0 / 128.0, 0.0, 0.0],
            };
            let probe_new = Aabb {
                min: [origin + 13.0 / 128.0, 0.0, 0.0],
                max: [origin + 13.0 / 128.0, 0.0, 0.0],
            };

            // Oracle check at rev 1.
            let oracle1 = eight_corner_oracle(local, &xf1);
            assert!(aabb_overlaps(oracle1, probe_old));
            assert!(!aabb_overlaps(oracle1, probe_new));

            let mut idx = SceneIndex::build(Unit::Centimeters, 1, &protos, &occs).unwrap();
            assert_eq!(idx.query_region(probe_old).unwrap(), vec![occ_id.clone()]);
            assert!(idx.query_region(probe_new).unwrap().is_empty());

            // Revision 2: translate by +1/16 cm.
            let xf2 = Affine3::from_translation([origin + 3.0 / 128.0 + 1.0 / 16.0, 0.0, 0.0]);
            let oracle2 = eight_corner_oracle(local, &xf2);
            assert!(!aabb_overlaps(oracle2, probe_old));
            assert!(aabb_overlaps(oracle2, probe_new));

            idx.refit(
                2,
                &[OccurrenceUpdate {
                    id: occ_id.clone(),
                    prototype_id: None,
                    world_transform: xf2,
                }],
            )
            .unwrap();
            let rebuilt = idx.rebuild();

            assert!(idx.query_region(probe_old).unwrap().is_empty());
            assert_eq!(idx.query_region(probe_new).unwrap(), vec![occ_id.clone()]);
            assert_eq!(
                idx.query_region(probe_old).unwrap(),
                rebuilt.query_region(probe_old).unwrap()
            );
            assert_eq!(
                idx.query_region(probe_new).unwrap(),
                rebuilt.query_region(probe_new).unwrap()
            );
        }
    }

    #[test]
    fn eight_corner_oracle_covers_thin_rotated_mirrored_sheared_and_boundary_touch() {
        let mut proto_map = BTreeMap::new();
        let protos = vec![
            PrototypeSpec {
                id: PrototypeId("thin".into()),
                local_bounds: BoxBounds {
                    min: [-5.0, -0.001, -0.001],
                    max: [5.0, 0.001, 0.001],
                },
            },
            PrototypeSpec {
                id: PrototypeId("unit".into()),
                local_bounds: BoxBounds {
                    min: [0.0, 0.0, 0.0],
                    max: [1.0, 1.0, 1.0],
                },
            },
        ];
        for p in &protos {
            proto_map.insert(p.id.clone(), p.local_bounds.to_aabb().unwrap());
        }

        let occs = vec![
            // Rotated + sheared + negatively scaled (mirrored) thin box.
            OccurrenceSpec {
                id: OccurrenceId("mirrored_sheared".into()),
                prototype_id: PrototypeId("thin".into()),
                world_transform: make_rotation_z_shear_scale(
                    0.7,
                    -1.5,
                    2.0,
                    0.5,
                    0.8,
                    [10.0, -3.0, 2.0],
                ),
            },
            // Exact axis-aligned unit cube for boundary-touch tests.
            OccurrenceSpec {
                id: OccurrenceId("unit_origin".into()),
                prototype_id: PrototypeId("unit".into()),
                world_transform: Affine3::IDENTITY,
            },
            // Singular (collapsed Z) transform.
            OccurrenceSpec {
                id: OccurrenceId("flat_z".into()),
                prototype_id: PrototypeId("unit".into()),
                world_transform: make_rotation_z_shear_scale(
                    0.3,
                    2.0,
                    1.0,
                    0.0,
                    0.25,
                    [-4.0, 5.0, 1.0],
                ),
            },
        ];

        let idx = SceneIndex::build(Unit::Meters, 1, &protos, &occs).unwrap();
        assert_eq!(idx.mirrored_occurrence_count(), 1);
        assert_eq!(idx.singular_transform_count(), 1);

        // Conservative containment: computed world bounds must contain all 8 oracle corners.
        for o in &occs {
            let oracle = eight_corner_oracle(proto_map[&o.prototype_id], &o.world_transform);
            let wb = idx.world_bounds_of(&o.id).unwrap();
            for k in 0..3 {
                assert!(
                    wb.min[k] <= oracle.min[k],
                    "axis {k} min not conservative for {}",
                    o.id.0
                );
                assert!(
                    wb.max[k] >= oracle.max[k],
                    "axis {k} max not conservative for {}",
                    o.id.0
                );
            }
        }

        // Exact boundary touch is inclusive.
        let touch = Aabb {
            min: [1.0, 0.0, 0.0],
            max: [2.0, 1.0, 1.0],
        };
        assert_eq!(
            idx.query_region(touch).unwrap(),
            vec![OccurrenceId("unit_origin".into())]
        );

        // Strictly separated negative (outside by 1e-6).
        let miss = Aabb {
            min: [1.0 + 1e-6, 0.0, 0.0],
            max: [2.0, 1.0, 1.0],
        };
        assert!(idx.query_region(miss).unwrap().is_empty());

        // Oracle superset guarantee for region and frustum queries.
        let region = Aabb {
            min: [-5.0, -5.0, -2.0],
            max: [12.0, 8.0, 4.0],
        };
        let got_r: BTreeSet<_> = idx.query_region(region).unwrap().into_iter().collect();
        for id in oracle_region_query(&proto_map, &occs, region) {
            assert!(
                got_r.contains(&id),
                "false negative in region query: {}",
                id.0
            );
        }

        let frustum = box_frustum([0.0, -4.0, -1.0], [15.0, 6.0, 3.0]);
        let got_f: BTreeSet<_> = idx.query_frustum(&frustum).unwrap().into_iter().collect();
        for id in oracle_frustum_query(&proto_map, &occs, &frustum) {
            assert!(
                got_f.contains(&id),
                "false negative in frustum query: {}",
                id.0
            );
        }
    }

    #[test]
    fn refit_one_percent_matches_rebuild_and_oracle() {
        let mut rng = Lcg(0xDEAD_BEEF_CAFE_0034);
        let proto_count = 100;
        let occ_count = 5_000;
        let protos: Vec<_> = (0..proto_count)
            .map(|i| {
                let hx = rng.range(0.05, 1.5);
                let hy = rng.range(0.05, 1.5);
                let hz = rng.range(0.05, 1.5);
                PrototypeSpec {
                    id: PrototypeId(format!("p_{i:04}")),
                    local_bounds: BoxBounds {
                        min: [-hx, -hy, -hz],
                        max: [hx, hy, hz],
                    },
                }
            })
            .collect();
        let proto_map: BTreeMap<_, _> = protos
            .iter()
            .map(|p| (p.id.clone(), p.local_bounds.to_aabb().unwrap()))
            .collect();

        let mut occs: Vec<_> = (0..occ_count)
            .map(|i| {
                let p = (rng.next_u64() as usize) % proto_count;
                let mirror = if rng.next_u64().is_multiple_of(5) {
                    -1.0
                } else {
                    1.0
                };
                let xf = make_rotation_z_shear_scale(
                    rng.range(0.0, std::f64::consts::TAU),
                    mirror * rng.range(0.5, 2.0),
                    rng.range(0.5, 2.0),
                    rng.range(0.5, 2.0),
                    rng.range(-0.3, 0.3),
                    [
                        rng.range(-50.0, 50.0),
                        rng.range(-50.0, 50.0),
                        rng.range(-50.0, 50.0),
                    ],
                );
                OccurrenceSpec {
                    id: OccurrenceId(format!("o_{i:06}")),
                    prototype_id: PrototypeId(format!("p_{p:04}")),
                    world_transform: xf,
                }
            })
            .collect();

        let mut idx = SceneIndex::build(Unit::Meters, 1, &protos, &occs).unwrap();

        // Update 1% of occurrences.
        let change_count = occ_count / 100;
        let mut updates = Vec::with_capacity(change_count);
        for i in (0..occ_count).step_by(100) {
            let new_xf = make_rotation_z_shear_scale(
                rng.range(0.0, std::f64::consts::TAU),
                rng.range(-2.0, 2.0),
                rng.range(0.5, 2.0),
                rng.range(0.5, 2.0),
                rng.range(-0.4, 0.4),
                [
                    rng.range(-60.0, 60.0),
                    rng.range(-60.0, 60.0),
                    rng.range(-60.0, 60.0),
                ],
            );
            occs[i].world_transform = new_xf;
            updates.push(OccurrenceUpdate {
                id: occs[i].id.clone(),
                prototype_id: None,
                world_transform: new_xf,
            });
        }

        let stats = idx.refit(2, &updates).unwrap();
        assert_eq!(stats.updated_count, change_count);
        assert!(stats.dirty_nodes > 0);

        let rebuilt = idx.rebuild();

        let regions = vec![
            Aabb {
                min: [-10.0, -10.0, -10.0],
                max: [10.0, 10.0, 10.0],
            },
            Aabb {
                min: [20.0, -30.0, -5.0],
                max: [45.0, 15.0, 25.0],
            },
            Aabb {
                min: [-200.0, -200.0, -200.0],
                max: [-190.0, -190.0, -190.0],
            },
        ];
        for &r in &regions {
            let refit_res = idx.query_region(r).unwrap();
            let rebuild_res = rebuilt.query_region(r).unwrap();
            assert_eq!(
                refit_res, rebuild_res,
                "refit and rebuild region query diverged"
            );
            let refit_set: BTreeSet<_> = refit_res.into_iter().collect();
            for id in oracle_region_query(&proto_map, &occs, r) {
                assert!(
                    refit_set.contains(&id),
                    "false negative vs oracle: {}",
                    id.0
                );
            }
        }

        let frusta = vec![
            box_frustum([-15.0, -15.0, -15.0], [15.0, 15.0, 15.0]),
            box_frustum([-50.0, 10.0, -20.0], [5.0, 55.0, 20.0]),
        ];
        for f in &frusta {
            let refit_res = idx.query_frustum(f).unwrap();
            let rebuild_res = rebuilt.query_frustum(f).unwrap();
            assert_eq!(
                refit_res, rebuild_res,
                "refit and rebuild frustum query diverged"
            );
            let refit_set: BTreeSet<_> = refit_res.into_iter().collect();
            for id in oracle_frustum_query(&proto_map, &occs, f) {
                assert!(
                    refit_set.contains(&id),
                    "false negative vs oracle: {}",
                    id.0
                );
            }
        }
    }

    #[test]
    fn explicit_refusals_for_invalid_inputs_and_revisions() {
        let proto = PrototypeSpec {
            id: PrototypeId("p0".into()),
            local_bounds: BoxBounds {
                min: [0.0, 0.0, 0.0],
                max: [1.0, 1.0, 1.0],
            },
        };
        let occ = OccurrenceSpec {
            id: OccurrenceId("o0".into()),
            prototype_id: PrototypeId("p0".into()),
            world_transform: Affine3::IDENTITY,
        };

        // Empty prototype ID.
        assert!(SceneIndex::build(
            Unit::Meters,
            1,
            &[PrototypeSpec {
                id: PrototypeId("".into()),
                local_bounds: proto.local_bounds,
            }],
            &[]
        )
        .is_err());

        // Inverted local bounds.
        assert!(SceneIndex::build(
            Unit::Meters,
            1,
            &[PrototypeSpec {
                id: PrototypeId("bad".into()),
                local_bounds: BoxBounds {
                    min: [2.0, 0.0, 0.0],
                    max: [1.0, 1.0, 1.0]
                },
            }],
            &[]
        )
        .is_err());

        // Unknown prototype reference.
        assert!(SceneIndex::build(
            Unit::Meters,
            1,
            std::slice::from_ref(&proto),
            &[OccurrenceSpec {
                id: OccurrenceId("o_bad".into()),
                prototype_id: PrototypeId("missing".into()),
                world_transform: Affine3::IDENTITY,
            }]
        )
        .is_err());

        // Non-finite transform.
        let mut nan_xf = Affine3::IDENTITY;
        nan_xf.rows[0][3] = f64::NAN;
        assert!(SceneIndex::build(
            Unit::Meters,
            1,
            std::slice::from_ref(&proto),
            &[OccurrenceSpec {
                id: OccurrenceId("o_nan".into()),
                prototype_id: PrototypeId("p0".into()),
                world_transform: nan_xf,
            }]
        )
        .is_err());

        let mut idx = SceneIndex::build(
            Unit::Meters,
            5,
            std::slice::from_ref(&proto),
            std::slice::from_ref(&occ),
        )
        .unwrap();

        // Revision regression / equality refused.
        assert!(idx.refit(5, &[]).is_err());
        assert!(idx.refit(4, &[]).is_err());

        // Unknown occurrence ID in refit refused.
        assert!(idx
            .refit(
                6,
                &[OccurrenceUpdate {
                    id: OccurrenceId("unknown".into()),
                    prototype_id: None,
                    world_transform: Affine3::IDENTITY,
                }]
            )
            .is_err());

        // Duplicate occurrence ID in refit batch refused.
        assert!(idx
            .refit(
                6,
                &[
                    OccurrenceUpdate {
                        id: OccurrenceId("o0".into()),
                        prototype_id: None,
                        world_transform: Affine3::IDENTITY,
                    },
                    OccurrenceUpdate {
                        id: OccurrenceId("o0".into()),
                        prototype_id: None,
                        world_transform: Affine3::IDENTITY,
                    },
                ]
            )
            .is_err());

        // Invalid region & frustum queries refused.
        assert!(idx
            .query_region(Aabb {
                min: [1.0, 0.0, 0.0],
                max: [0.0, 1.0, 1.0],
            })
            .is_err());
        assert!(idx.query_frustum(&Frustum { planes: vec![] }).is_err());
        assert!(idx
            .query_frustum(&Frustum {
                planes: vec![Plane {
                    normal: [0.0, 0.0, 0.0],
                    offset: 1.0,
                }],
            })
            .is_err());
    }

    #[test]
    #[ignore = "100k occurrences / 1k prototypes benchmark; run release explicitly"]
    fn scene_100k_1k_benchmark() {
        let mut rng = Lcg(0x51A7_E034_2026_1228);
        let proto_count = 1_000;
        let occ_count = 100_000;

        let protos: Vec<_> = (0..proto_count)
            .map(|i| {
                let hx = rng.range(0.1, 2.0);
                let hy = rng.range(0.1, 2.0);
                let hz = rng.range(0.1, 2.0);
                PrototypeSpec {
                    id: PrototypeId(format!("p_{i:04}")),
                    local_bounds: BoxBounds {
                        min: [-hx, -hy, -hz],
                        max: [hx, hy, hz],
                    },
                }
            })
            .collect();

        let mut occs: Vec<_> = (0..occ_count)
            .map(|i| {
                let p = (rng.next_u64() as usize) % proto_count;
                let mirror = if rng.next_u64().is_multiple_of(10) {
                    -1.0
                } else {
                    1.0
                };
                let xf = make_rotation_z_shear_scale(
                    rng.range(0.0, std::f64::consts::TAU),
                    mirror * rng.range(0.5, 2.0),
                    rng.range(0.5, 2.0),
                    rng.range(0.5, 2.0),
                    rng.range(-0.2, 0.2),
                    [
                        rng.range(-500.0, 500.0),
                        rng.range(-500.0, 500.0),
                        rng.range(-500.0, 500.0),
                    ],
                );
                OccurrenceSpec {
                    id: OccurrenceId(format!("o_{i:06}")),
                    prototype_id: PrototypeId(format!("p_{p:04}")),
                    world_transform: xf,
                }
            })
            .collect();

        let t_build = Instant::now();
        let mut idx = SceneIndex::build(Unit::Meters, 1, &protos, &occs).unwrap();
        let build_ms = t_build.elapsed().as_secs_f64() * 1000.0;

        let region = Aabb {
            min: [-50.0, -50.0, -50.0],
            max: [50.0, 50.0, 50.0],
        };
        let frustum = box_frustum([-100.0, -100.0, -100.0], [100.0, 100.0, 100.0]);

        let t_query = Instant::now();
        let r_before = idx.query_region(region).unwrap();
        let f_before = idx.query_frustum(&frustum).unwrap();
        let query_ms = t_query.elapsed().as_secs_f64() * 1000.0;

        let map = protos
            .iter()
            .map(|p| (p.id.clone(), p.local_bounds.to_aabb().unwrap()))
            .collect();
        assert_eq!(r_before, oracle_region_query(&map, &occs, region));
        assert_eq!(f_before, oracle_frustum_query(&map, &occs, &frustum));
        let updates: Vec<_> = (0..occ_count)
            .step_by(100)
            .map(|i| OccurrenceUpdate {
                id: occs[i].id.clone(),
                prototype_id: None,
                world_transform: make_rotation_z_shear_scale(
                    rng.range(0.0, std::f64::consts::TAU),
                    rng.range(-2.0, 2.0),
                    rng.range(0.5, 2.0),
                    rng.range(0.5, 2.0),
                    rng.range(-0.2, 0.2),
                    [
                        rng.range(-500.0, 500.0),
                        rng.range(-500.0, 500.0),
                        rng.range(-500.0, 500.0),
                    ],
                ),
            })
            .collect();

        let t_refit = Instant::now();
        let stats = idx.refit(2, &updates).unwrap();
        let refit_ms = t_refit.elapsed().as_secs_f64() * 1000.0;

        let r_refit = idx.query_region(region).unwrap();
        let f_refit = idx.query_frustum(&frustum).unwrap();
        for (i, change) in (0..occ_count).step_by(100).zip(&updates) {
            occs[i].world_transform = change.world_transform;
        }
        assert_eq!(r_refit, oracle_region_query(&map, &occs, region));
        assert_eq!(f_refit, oracle_frustum_query(&map, &occs, &frustum));
        let before_rebuild = Instant::now();
        let rebuilt = idx.rebuild();
        println!(
            "rebuild_ms={:.3}",
            before_rebuild.elapsed().as_secs_f64() * 1000.
        );
        assert_eq!(r_refit, rebuilt.query_region(region).unwrap());
        assert_eq!(f_refit, rebuilt.query_frustum(&frustum).unwrap());

        println!(
            "scene_100k_1k: occurrences={} prototypes={} bvh_nodes={} build_ms={:.3} query_ms={:.3} refit_1pct_ms={:.3} dirty_nodes={} region_hits_before={} region_hits_after={} frustum_hits_before={} frustum_hits_after={} est_index_bytes={}",
            idx.occurrence_count(),
            idx.prototype_count(),
            idx.bvh_node_count(),
            build_ms,
            query_ms,
            refit_ms,
            stats.dirty_nodes,
            r_before.len(),
            r_refit.len(),
            f_before.len(),
            f_refit.len(),
            idx.estimated_bytes()
        );
    }
}
