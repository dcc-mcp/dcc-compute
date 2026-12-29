//! Orthotropic Green-strain membranes on explicit two-dimensional material charts.
use crate::{
    add,
    continuum::{self, Evaluation, Motion, Report, State, Vertex},
    cross, dot, len, mul, sub,
    topology::{id, is_degenerate_triangle, Topology},
    Face as MeshFace, Object, Unit, V,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fabric {
    pub id: String,
    pub density_kg_m2: f64,
    pub warp_n_m: f64,
    pub weft_n_m: f64,
    pub shear_n_m: f64,
    pub grain_rad: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Face {
    pub id: String,
    pub material_id: String,
    pub vertices: [String; 3],
    pub uv_ids: [String; 3],
    /// Material coordinates in metres, independent of texture resolution.
    pub chart_m: [[f64; 2]; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bend {
    pub id: String,
    pub faces: [String; 2],
    /// Rest-flat hinge energy coefficient in joules.
    pub stiffness_j: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub state: State,
    pub materials: Vec<Fabric>,
    pub faces: Vec<Face>,
    #[serde(default)]
    pub bends: Vec<Bend>,
    pub motion: Motion,
}

#[derive(Debug, Serialize)]
pub struct Strain {
    pub id: String,
    pub material_id: String,
    pub vertices: [String; 3],
    pub uv_ids: [String; 3],
    pub area_m2: f64,
    pub warp: f64,
    pub weft: f64,
    pub shear: f64,
    pub energy_j: f64,
}

#[derive(Debug, Serialize)]
pub struct Hinge {
    pub id: String,
    pub faces: [String; 2],
    pub angle_rad: f64,
    pub energy_j: f64,
}

#[derive(Debug, Serialize)]
pub struct Elements {
    pub faces: Vec<Strain>,
    pub bends: Vec<Hinge>,
}

struct Triangle<'a> {
    source: &'a Face,
    material: &'a Fabric,
    indices: [usize; 3],
    warp: V,
    weft: V,
    area: f64,
}

fn material_axes(uv: [[f64; 2]; 3], angle: f64) -> Result<(V, V, f64), String> {
    if uv.iter().flatten().any(|v| !v.is_finite() || v.abs() > 1e6) {
        return Err("invalid material coordinates".into());
    }
    let a = uv[1][0] - uv[0][0];
    let b = uv[2][0] - uv[0][0];
    let c = uv[1][1] - uv[0][1];
    let d = uv[2][1] - uv[0][1];
    let det = a * d - b * c;
    if det.abs() <= 1e-12 * (a * a + b * b + c * c + d * d).max(1e-6) {
        return Err("degenerate material triangle".into());
    }
    // Dm^-1 maps a material-space direction to edge coefficients.
    let weights = |x: f64, y: f64| {
        let u = (d * x - b * y) / det;
        let v = (a * y - c * x) / det;
        [-u - v, u, v]
    };
    let (s, cos) = (libm::sin(angle), libm::cos(angle));
    Ok((weights(cos, s), weights(-s, cos), 0.5 * det.abs()))
}

impl Triangle<'_> {
    fn edges(&self, points: &[Vertex]) -> (V, V) {
        let [a, b, c] = self.indices.map(|i| points[i].position_m);
        (sub(b, a), sub(c, a))
    }

    fn measure(&self, points: &[Vertex], grad: &mut [V]) -> Result<Strain, String> {
        let [p0, p1, p2] = self.indices.map(|i| points[i].position_m);
        if is_degenerate_triangle(p0, p1, p2) {
            return Err("collapsed cloth triangle".into());
        }
        let (a, b) = (sub(p1, p0), sub(p2, p0));
        let column = |w: V| add(mul(a, w[1]), mul(b, w[2]));
        let u = column(self.warp);
        let v = column(self.weft);
        let warp = 0.5 * (dot(u, u) - 1.);
        let weft = 0.5 * (dot(v, v) - 1.);
        let shear = dot(u, v);
        let m = self.material;
        let energy_j = 0.5
            * self.area
            * (m.warp_n_m * warp * warp + m.weft_n_m * weft * weft + m.shear_n_m * shear * shear);
        let gu = add(mul(u, m.warp_n_m * warp), mul(v, m.shear_n_m * shear));
        let gv = add(mul(v, m.weft_n_m * weft), mul(u, m.shear_n_m * shear));
        for (j, &i) in self.indices.iter().enumerate() {
            grad[i] = add(
                grad[i],
                mul(add(mul(gu, self.warp[j]), mul(gv, self.weft[j])), self.area),
            )
        }
        Ok(Strain {
            id: self.source.id.clone(),
            material_id: m.id.clone(),
            vertices: self.source.vertices.clone(),
            uv_ids: self.source.uv_ids.clone(),
            area_m2: self.area,
            warp,
            weft,
            shear,
            energy_j,
        })
    }

    fn normal(&self, points: &[Vertex]) -> V {
        let (a, b) = self.edges(points);
        let n = cross(a, b);
        mul(n, 1. / len(n))
    }

    fn add_bend_gradient(&self, points: &[Vertex], other: V, stiffness: f64, grad: &mut [V]) {
        let (u, v) = self.edges(points);
        let normal = self.normal(points);
        let delta = mul(
            sub(other, mul(normal, dot(normal, other))),
            -stiffness / len(cross(u, v)),
        );
        let [a, b, c] = self.indices;
        let gb = cross(v, delta);
        let gc = cross(delta, u);
        grad[b] = add(grad[b], gb);
        grad[c] = add(grad[c], gc);
        grad[a] = sub(grad[a], add(gb, gc));
    }
}
struct Patch<'a> {
    triangles: Vec<Triangle<'a>>,
    hinges: Vec<(&'a Bend, usize, usize)>,
    mass: Vec<f64>,
}

impl<'a> Patch<'a> {
    fn new(
        fabrics: &'a [Fabric],
        faces: &'a [Face],
        bends: &'a [Bend],
        state: &State,
        index: BTreeMap<&str, usize>,
    ) -> Result<Self, String> {
        if !(1..=64).contains(&fabrics.len())
            || !(1..=16384).contains(&faces.len())
            || bends.len() > 2 * faces.len()
        {
            return Err("invalid fabric or triangle count".into());
        }
        let mut materials = BTreeMap::new();
        for m in fabrics {
            if !id(&m.id)
                || materials.insert(m.id.as_str(), m).is_some()
                || ![m.density_kg_m2, m.warp_n_m, m.weft_n_m, m.shear_n_m]
                    .into_iter()
                    .all(continuum::positive)
                || !m.grain_rad.is_finite()
                || m.grain_rad.abs() > 1e6
            {
                return Err("invalid fabric identity, grain or SI material".into());
            }
        }
        let mut lookup = BTreeMap::new();
        let mut triangles = Vec::new();
        let mut mass = vec![0.; state.vertices.len()];
        let mut uv_ids = BTreeMap::new();
        let mut mesh = Object {
            id: "cloth".into(),
            transform_determinant: 1.,
            vertices: state
                .vertices
                .iter()
                .map(|v| crate::Vertex {
                    id: v.id.clone(),
                    position: v.position_m,
                })
                .collect(),
            faces: vec![],
        };
        for (i, f) in faces.iter().enumerate() {
            if !id(&f.id) || lookup.insert(&f.id, i).is_some() {
                return Err("invalid cloth face identity".into());
            }
            let material = *materials
                .get(f.material_id.as_str())
                .ok_or("unknown fabric")?;
            let mut indices = [0; 3];
            for (j, v) in f.vertices.iter().enumerate() {
                indices[j] = *index.get(v.as_str()).ok_or("unknown cloth vertex")?;
                if !id(&f.uv_ids[j])
                    || uv_ids
                        .insert(&f.uv_ids[j], f.chart_m[j])
                        .is_some_and(|p| p != f.chart_m[j])
                {
                    return Err("invalid or inconsistent material coordinate ID".into());
                }
            }
            let (warp, weft, area) = material_axes(f.chart_m, material.grain_rad)?;
            for j in indices {
                mass[j] += area * material.density_kg_m2 / 3.
            }
            mesh.faces.push(MeshFace {
                id: f.id.clone(),
                vertices: indices,
                component_id: None,
                corner_normals: None,
            });
            triangles.push(Triangle {
                source: f,
                indices,
                material,
                warp,
                weft,
                area,
            })
        }
        Topology::new(&mesh, Unit::Meters)?;
        let mut labels = BTreeSet::new();
        let mut pairs = BTreeSet::new();
        let mut hinges = Vec::new();
        for hinge in bends {
            let [i, j] = hinge.faces.each_ref().map(|f| lookup.get(f).copied());
            let (i, j) = (
                i.ok_or("unknown hinge face")?,
                j.ok_or("unknown hinge face")?,
            );
            if !id(&hinge.id)
                || !labels.insert(&hinge.id)
                || !pairs.insert((i.min(j), i.max(j)))
                || !continuum::positive(hinge.stiffness_j)
                || triangles[i]
                    .indices
                    .iter()
                    .filter(|k| triangles[j].indices.contains(k))
                    .count()
                    != 2
            {
                return Err("expected a unique rest-flat hinge across an interior edge".into());
            }
            hinges.push((hinge, i, j));
        }
        Ok(Self {
            triangles,
            hinges,
            mass,
        })
    }

    fn evaluate(&self, points: &[Vertex]) -> Result<Evaluation<Elements>, String> {
        let mut gradient_n = vec![[0.; 3]; points.len()];
        let mut energy_j = 0.;
        let mut faces = Vec::with_capacity(self.triangles.len());
        for tri in &self.triangles {
            let strain = tri.measure(points, &mut gradient_n)?;
            energy_j += strain.energy_j;
            faces.push(strain);
        }
        let mut bends = vec![];
        for &(hinge, i, j) in &self.hinges {
            let a = &self.triangles[i];
            let b = &self.triangles[j];
            let u = a.normal(points);
            let v = b.normal(points);
            let angle_rad = libm::atan2(len(cross(u, v)), dot(u, v));
            let diff = sub(u, v);
            let energy = 0.5 * hinge.stiffness_j * dot(diff, diff);
            energy_j += energy;
            a.add_bend_gradient(points, v, hinge.stiffness_j, &mut gradient_n);
            b.add_bend_gradient(points, u, hinge.stiffness_j, &mut gradient_n);
            bends.push(Hinge {
                id: hinge.id.clone(),
                faces: hinge.faces.clone(),
                energy_j: energy,
                angle_rad,
            });
        }
        Ok(Evaluation {
            energy_j,
            gradient_n,
            elements: Elements { faces, bends },
        })
    }
}

/// Evaluate once with zero steps, or integrate and return an editable state.
pub fn simulate(r: Request) -> Result<Report<Elements>, String> {
    let index = r.state.index(r.schema_version, &r.revision)?;
    let mut patch = Patch::new(&r.materials, &r.faces, &r.bends, &r.state, index)?;
    let mass = std::mem::take(&mut patch.mass);
    continuum::run(
        r.state,
        r.motion,
        mass,
        r.faces.len() + r.bends.len(),
        |p| patch.evaluate(p),
    )
}
