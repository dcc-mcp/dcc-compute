//! Weighted area sampling with a deterministic spatial rejection test.
//! The spatial grid changes only which neighbours are examined.
pub mod tiles;
use crate::{
    add, dot, edit, finite, len, mul, sub,
    topology::{id, Topology},
    Object, Unit, V,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
pub const VERSION: &str = "surface_darts_grid_v1";
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Exclusion {
    pub center: V,
    pub radius_m: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub algorithm: String,
    pub revision: String,
    pub unit: Unit,
    pub object: Object,
    pub prototype_id: String,
    pub seed: u32,
    pub count: usize,
    pub max_attempts: usize,
    pub spacing_m: f64,
    pub up: V,
    pub max_slope_deg: f64,
    pub plane_tolerance_m: f64,
    #[serde(default)]
    pub face_weights: BTreeMap<String, f64>,
    #[serde(default)]
    pub exclusions: Vec<Exclusion>,
    #[serde(default)]
    pub halo: Vec<V>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tiles: Vec<tiles::Tile>,
}
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Placement {
    pub id: String,
    pub face_id: String,
    pub barycentric: V,
    pub position: V,
    pub normal: V,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub algorithm: String,
    pub revision: String,
    pub object_id: String,
    pub prototype_id: String,
    pub unit: Unit,
    pub seed: u32,
    pub spacing_m: f64,
    pub requested: usize,
    pub attempts: usize,
    pub eligible_faces: usize,
    pub rejected_mask: usize,
    pub rejected_spacing: usize,
    pub shortfall: usize,
    pub stop_reason: &'static str,
    pub placements: Vec<Placement>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ownership: Option<tiles::Ownership>,
}

struct Random(u64);
impl Random {
    // SplitMix64, taking the upper 53 bits for a uniform value in [0,1).
    fn draw(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}
type Cell = [i64; 3];
struct Grid {
    spacing: f64,
    cells: BTreeMap<Cell, Vec<V>>,
    budget: usize,
}
impl Grid {
    fn cell(&self, p: V) -> Result<Cell, String> {
        let v = p.map(|x| x / (self.spacing * 1.00000001));
        if !finite(v) || v.iter().any(|x| x.abs() > 1e7) {
            return Err("translate the scatter source to a local origin".into());
        }
        Ok(v.map(|x| x.floor() as i64))
    }
    fn insert(&mut self, p: V) -> Result<bool, String> {
        let c = self.cell(p)?;
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    if let Some(row) = self.cells.get(&[c[0] + x, c[1] + y, c[2] + z]) {
                        for &q in row {
                            self.budget = self
                                .budget
                                .checked_sub(1)
                                .ok_or("spacing comparison budget exceeded")?;
                            if len(sub(p, q)) < self.spacing {
                                return Ok(false);
                            }
                        }
                    }
                }
            }
        }
        self.cells.entry(c).or_default().push(p);
        Ok(true)
    }
}
struct Region {
    face: usize,
    cumulative: f64,
    normal: V,
}
fn eligible(q: &Request, mesh: &Topology) -> Result<Vec<Region>, String> {
    let mut regions = vec![];
    let mut total = 0.;
    let up = mul(q.up, 1. / len(q.up));
    let mut plane: Option<(V, V)> = None;
    for (i, f) in q.object.faces.iter().enumerate() {
        let weight = if q.face_weights.is_empty() {
            1.
        } else {
            *q.face_weights
                .get(&f.id)
                .ok_or("face mask must cover every face")?
        };
        if !weight.is_finite() || weight < 0. {
            return Err("invalid face weight".into());
        }
        let p = f.vertices.map(|v| mesh.points[v]);
        let raw = edit::normal(p);
        let n = mul(raw, 1. / len(raw));
        if weight == 0. || dot(n, up).clamp(-1., 1.).acos().to_degrees() > q.max_slope_deg {
            continue;
        }
        let (origin, axis) = *plane.get_or_insert((p[0], n));
        if dot(n, axis) < 1. - 1e-9
            || p.iter()
                .any(|v| dot(sub(*v, origin), axis).abs() > q.plane_tolerance_m)
        {
            return Err("eligible triangles must share one oriented plane".into());
        }
        let next = total + len(raw) * 0.5 * weight;
        if !next.is_finite() || next <= total {
            return Err("unrepresentable area weight".into());
        }
        total = next;
        regions.push(Region {
            face: i,
            cumulative: total,
            normal: n,
        });
    }
    Ok(regions)
}
pub fn scatter(q: Request) -> Result<Report, String> {
    if q.schema_version != 1
        || q.algorithm != VERSION
        || !id(&q.revision)
        || !id(&q.prototype_id)
        || !(1..=10_000).contains(&q.count)
        || !(1..=200_000).contains(&q.max_attempts)
        || !q.spacing_m.is_finite()
        || q.spacing_m < 1e-12
        || !finite(q.up)
        || (len(q.up) - 1.).abs() > 1e-6
        || !(0.0..=90.).contains(&q.max_slope_deg)
        || !q.plane_tolerance_m.is_finite()
        || q.plane_tolerance_m < 0.
        || q.plane_tolerance_m >= q.spacing_m
        || q.halo.len() > 10_000
        || q.exclusions.len() > 64
        || (!q.face_weights.is_empty() && q.face_weights.len() != q.object.faces.len())
    {
        return Err("invalid placement contract or budget".into());
    }
    tiles::validate(&q.tiles)?;
    let mesh = Topology::new(&q.object, q.unit)?;
    let regions = eligible(&q, &mesh)?;
    let scale = q.unit.scale();
    let mut grid = Grid {
        spacing: q.spacing_m,
        cells: BTreeMap::new(),
        budget: 16_000_000,
    };
    for &p in &q.halo {
        let m = mul(p, scale);
        let cell = grid.cell(m)?;
        grid.cells.entry(cell).or_default().push(m)
    }
    if q.exclusions.iter().any(|e| {
        !finite(e.center)
            || e.center.iter().any(|v| v.abs() > 1e20)
            || !e.radius_m.is_finite()
            || e.radius_m < 0.
    }) {
        return Err("invalid exclusion".into());
    }
    draw(q, &mesh, &regions, |p| grid.insert(p))
}

fn draw(
    q: Request,
    mesh: &Topology,
    regions: &[Region],
    mut accept: impl FnMut(V) -> Result<bool, String>,
) -> Result<Report, String> {
    let scale = q.unit.scale();
    let mut placements = Vec::with_capacity(q.count);
    let (mut attempts, mut rejected_mask, mut rejected_spacing) = (0, 0, 0);
    let mut rng = Random(u64::from(q.seed));
    if let Some(last) = regions.last() {
        while attempts < q.max_attempts && placements.len() < q.count {
            attempts += 1;
            let target = rng.draw() * last.cumulative;
            let region = &regions[regions
                .partition_point(|f| f.cumulative <= target)
                .min(regions.len() - 1)];
            let f = &q.object.faces[region.face];
            let [a, b, c] = f.vertices.map(|v| mesh.points[v]);
            let u = rng.draw().sqrt();
            let v = rng.draw();
            let barycentric = [1. - u, u * (1. - v), u * v];
            let p = add(
                add(mul(a, barycentric[0]), mul(b, barycentric[1])),
                mul(c, barycentric[2]),
            );
            if q.exclusions
                .iter()
                .any(|e| len(sub(p, mul(e.center, scale))) <= e.radius_m)
            {
                rejected_mask += 1;
                continue;
            }
            if !accept(p)? {
                rejected_spacing += 1;
                continue;
            }
            placements.push(Placement {
                id: format!("{}-{}", q.seed, placements.len()),
                face_id: f.id.clone(),
                barycentric,
                position: mul(p, 1. / scale),
                normal: region.normal,
            })
        }
    }
    let shortfall = q.count - placements.len();
    Ok(Report {
        schema_version: 1,
        algorithm: q.algorithm,
        revision: q.revision,
        unit: q.unit,
        seed: q.seed,
        object_id: q.object.id,
        prototype_id: q.prototype_id,
        spacing_m: q.spacing_m,
        requested: q.count,
        attempts,
        eligible_faces: regions.len(),
        rejected_mask,
        rejected_spacing,
        shortfall,
        stop_reason: if shortfall == 0 {
            "target_reached"
        } else if regions.is_empty() {
            "no_eligible_area"
        } else {
            "attempt_budget"
        },
        ownership: tiles::assign(&placements, &q.tiles),
        placements,
    })
}

#[cfg(test)]
mod profiles;
