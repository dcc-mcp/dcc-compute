//! A bounded corotated tetrahedral solid. No topology changes or implicit repairs.
mod matrix;
use crate::{
    add,
    continuum::{self, Evaluation, Motion, Report, State, Vertex},
    cross, dot, len, mul, sub,
    topology::id,
    V,
};
pub use matrix::Matrix;
use matrix::{determinant, edges, gradient, inverse_transpose, response, transform};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub id: String,
    pub young_pa: f64,
    pub poisson: f64,
    pub density_kg_m3: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tet {
    pub id: String,
    pub vertices: [String; 4],
    pub material_id: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkinPoint {
    pub id: String,
    pub tet_id: String,
    pub barycentric: [f64; 4],
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShellFace {
    pub id: String,
    pub vertices: [String; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub state: State,
    pub rest_m: BTreeMap<String, V>,
    pub materials: Vec<Material>,
    pub tetrahedra: Vec<Tet>,
    #[serde(default)]
    pub skin: Vec<SkinPoint>,
    #[serde(default)]
    pub shell: Vec<ShellFace>,
    pub motion: Motion,
}

#[derive(Debug, Serialize)]
pub struct Element {
    pub id: String,
    pub vertices: [String; 4],
    pub material_id: String,
    pub signed_rest_m3: f64,
    pub signed_volume_m3: f64,
    pub jacobian: f64,
    pub deformation_columns: Matrix,
    pub energy_j: f64,
}

#[derive(Debug, Serialize)]
pub struct Mapped {
    pub binding: SkinPoint,
    pub position_m: V,
}

#[derive(Debug, Serialize)]
pub struct Fields {
    pub tetrahedra: Vec<Element>,
    pub rest_volume_m3: f64,
    pub volume_m3: f64,
    pub relative_volume_change: f64,
    pub min_jacobian: f64,
    pub skin: Vec<Mapped>,
    pub shell: Vec<ShellFace>,
}

struct Reference<'a> {
    tet: &'a Tet,
    ids: [usize; 4],
    volume: f64,
    inverse_t: Matrix,
    mu: f64,
    lambda: f64,
}

impl Reference<'_> {
    fn measure(&self, points: &[Vertex], g: &mut [V]) -> Result<Element, String> {
        let deformed = edges(self.ids.map(|i| points[i].position_m));
        let f = gradient(deformed, self.inverse_t);
        let j = determinant(f);
        if !j.is_finite() || j <= 1e-10 || j > 1e9 {
            return Err(format!(
                "tet {} is inverted, collapsed or unsupported: J={j}",
                self.tet.id
            ));
        }
        let (density, stress) = response(f, self.mu, self.lambda)?;
        let volume = self.volume.abs();
        for k in 0..3 {
            let v = mul(transform(stress, self.inverse_t[k]), volume);
            g[self.ids[k + 1]] = add(g[self.ids[k + 1]], v);
            g[self.ids[0]] = sub(g[self.ids[0]], v);
        }
        Ok(Element {
            id: self.tet.id.clone(),
            vertices: self.tet.vertices.clone(),
            material_id: self.tet.material_id.clone(),
            signed_rest_m3: self.volume,
            signed_volume_m3: self.volume * j,
            jacobian: j,
            deformation_columns: f,
            energy_j: volume * density,
        })
    }
}

struct Solid<'a> {
    elements: Vec<Reference<'a>>,
    skin: Vec<(&'a SkinPoint, [usize; 4])>,
    shell: &'a [ShellFace],
}

fn check_faces(
    ids: [usize; 4],
    rest: &[V],
    seen: &mut BTreeMap<[usize; 3], i8>,
) -> Result<(), String> {
    for i in 0..4 {
        let mut face = [ids[(i + 1) % 4], ids[(i + 2) % 4], ids[(i + 3) % 4]];
        face.sort_unstable();
        let [a, b, c] = face.map(|k| rest[k]);
        let sign = if dot(cross(sub(b, a), sub(c, a)), sub(rest[ids[i]], a)) > 0. {
            1
        } else {
            -1
        };
        if let Some(prior) = seen.get_mut(&face) {
            if *prior == 0 || *prior == sign {
                return Err("nonmanifold or overlapping tetrahedral face".into());
            }
            *prior = 0;
        } else {
            seen.insert(face, sign);
        }
    }
    Ok(())
}
fn bindings<'a>(
    skin: &'a [SkinPoint],
    shell: &[ShellFace],
    lookup: &BTreeMap<&str, [usize; 4]>,
) -> Result<Vec<(&'a SkinPoint, [usize; 4])>, String> {
    let mut names = BTreeSet::new();
    let mut points = Vec::with_capacity(skin.len());
    for point in skin {
        let &indices = lookup
            .get(point.tet_id.as_str())
            .ok_or("unknown skin tetrahedron")?;
        if !id(&point.id)
            || !names.insert(point.id.as_str())
            || point.barycentric.iter().any(|v| !(0.0..=1.).contains(v))
            || (point.barycentric.iter().sum::<f64>() - 1.).abs() > 1e-10
        {
            return Err("invalid barycentric skin point".into());
        }
        points.push((point, indices));
    }
    let mut ids = BTreeSet::new();
    let mut triangles = BTreeSet::new();
    for f in shell {
        let mut keys = f.vertices.each_ref().map(String::as_str);
        keys.sort_unstable();
        if !id(&f.id)
            || !ids.insert(&f.id)
            || keys[0] == keys[1]
            || keys[1] == keys[2]
            || keys.iter().any(|v| !names.contains(v))
            || !triangles.insert(keys)
        {
            return Err("invalid shell face".into());
        }
    }
    Ok(points)
}

impl<'a> Solid<'a> {
    fn prepare(r: &'a Request) -> Result<(Self, Vec<f64>), String> {
        let ids = r.state.index(r.schema_version, &r.revision)?;
        if !(1..=16384).contains(&r.tetrahedra.len())
            || !(1..=64).contains(&r.materials.len())
            || r.skin.len() > 16384
            || r.shell.len() > 32768
            || r.rest_m.len() != ids.len()
        {
            return Err("invalid rest point, material or element count".into());
        }
        let mut rest = vec![[0.; 3]; ids.len()];
        for (key, &p) in &r.rest_m {
            if !continuum::bounded(p) {
                return Err("invalid rest position".into());
            }
            rest[*ids.get(key.as_str()).ok_or("unknown rest vertex")?] = p;
        }
        let mut materials = BTreeMap::new();
        for m in &r.materials {
            if !id(&m.id)
                || materials.insert(m.id.as_str(), m).is_some()
                || !continuum::positive(m.young_pa)
                || !(0.0..=0.49).contains(&m.poisson)
                || !continuum::positive(m.density_kg_m3)
            {
                return Err("invalid elastic material or unsupported Poisson ratio".into());
            }
        }
        let mut elements = Vec::with_capacity(r.tetrahedra.len());
        let mut lookup = BTreeMap::new();
        let mut faces = BTreeMap::new();
        let mut mass = vec![0.; rest.len()];
        for tet in &r.tetrahedra {
            let mut indices = [0; 4];
            for (i, key) in tet.vertices.iter().enumerate() {
                indices[i] = *ids.get(key.as_str()).ok_or("unknown volume vertex")?;
            }
            if !id(&tet.id) || lookup.insert(tet.id.as_str(), indices).is_some() {
                return Err("invalid tetrahedron identity".into());
            }
            let m = materials
                .get(tet.material_id.as_str())
                .ok_or("unknown elastic material")?;
            let reference = edges(indices.map(|i| rest[i]));
            let det = determinant(reference);
            let span = reference.map(len).into_iter().fold(0., f64::max);
            if span < 1e-10 || det.abs() <= 1e-10 * span.powi(3) {
                return Err(format!("degenerate rest tet {}", tet.id));
            }
            check_faces(indices, &rest, &mut faces)?;
            let volume = det / 6.;
            for i in indices {
                mass[i] += m.density_kg_m3 * volume.abs() / 4.
            }
            let mu = m.young_pa / (2. * (1. + m.poisson));
            let lambda = 2. * mu * m.poisson / (1. - 2. * m.poisson);
            elements.push(Reference {
                tet,
                ids: indices,
                volume,
                inverse_t: inverse_transpose(reference, det),
                mu,
                lambda,
            })
        }
        Ok((
            Self {
                elements,
                skin: bindings(&r.skin, &r.shell, &lookup)?,
                shell: &r.shell,
            },
            mass,
        ))
    }

    fn evaluate(&self, points: &[Vertex]) -> Result<Evaluation<Fields>, String> {
        let mut gradient_n = vec![[0.; 3]; points.len()];
        let mut tetrahedra = Vec::with_capacity(self.elements.len());
        let mut rest_volume_m3 = 0.;
        let mut volume_m3 = 0.;
        let mut min_jacobian = f64::INFINITY;
        let mut energy_j = 0.;
        for tet in &self.elements {
            let e = tet.measure(points, &mut gradient_n)?;
            energy_j += e.energy_j;
            min_jacobian = min_jacobian.min(e.jacobian);
            rest_volume_m3 += e.signed_rest_m3.abs();
            volume_m3 += e.signed_volume_m3.abs();
            tetrahedra.push(e)
        }
        let skin = self
            .skin
            .iter()
            .map(|(binding, indices)| {
                let position_m = indices
                    .iter()
                    .zip(binding.barycentric)
                    .fold([0.; 3], |p, (&i, w)| add(p, mul(points[i].position_m, w)));
                Mapped {
                    binding: (*binding).clone(),
                    position_m,
                }
            })
            .collect();
        let relative_volume_change = volume_m3 / rest_volume_m3 - 1.;
        Ok(Evaluation {
            energy_j,
            gradient_n,
            elements: Fields {
                tetrahedra,
                rest_volume_m3,
                volume_m3,
                relative_volume_change,
                min_jacobian,
                skin,
                shell: self.shell.to_vec(),
            },
        })
    }
}

/// Corotated tetrahedra with lumped masses and the shared SI step.
pub fn simulate(r: Request) -> Result<Report<Fields>, String> {
    let (solid, mass) = Solid::prepare(&r)?;
    let cost = r.tetrahedra.len() + r.skin.len() + r.shell.len();
    continuum::run(r.state.clone(), r.motion.clone(), mass, cost, |p| {
        solid.evaluate(p)
    })
}
