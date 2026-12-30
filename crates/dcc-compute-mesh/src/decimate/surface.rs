//! Per-corner fields are keyed by surviving source face IDs and winding.
use super::attributes::{digest, Step};
use crate::{
    cross, dot,
    edit::{self, Materials},
    finite, len, lerp, mul, sub,
    topology::{id, Topology},
    Object, Tri, V,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Set {
    pub name: String,
    pub size_px: [u32; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Texture {
    pub id: String,
    pub uv_set: String,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Corner {
    pub uv: Vec<[f64; 2]>,
    pub normal: V,
    pub tangent: [f64; 4],
}

impl Corner {
    fn direction(&self) -> V {
        let [x, y, z, _] = self.tangent;
        [x, y, z]
    }

    fn valid(&self, sets: usize) -> bool {
        self.uv.len() == sets
            && self
                .uv
                .iter()
                .flatten()
                .all(|v| v.is_finite() && v.abs() <= 1e6)
            && finite(self.normal)
            && finite(self.direction())
            && (len(self.normal) - 1.).abs() <= 1e-6
            && (len(self.direction()) - 1.).abs() <= 1e-6
            && dot(self.normal, self.direction()).abs() <= 1e-6
            && self.tangent[3].abs() == 1.
    }

    pub(super) fn interpolate(&self, b: &Self, t: f64) -> Result<Self, &'static str> {
        fn normalized(v: V) -> Result<V, &'static str> {
            let l = len(v);
            if l < 1e-8 {
                return Err("tangent_frame_limit");
            }
            Ok(mul(v, 1. / l))
        }
        if self.tangent[3] != b.tangent[3] {
            return Err("tangent_frame_limit");
        }
        let normal = normalized(lerp(self.normal, b.normal, t))?;
        let axis = lerp(self.direction(), b.direction(), t);
        let [x, y, z] = normalized(sub(axis, mul(normal, dot(normal, axis))))?;
        let uv = self
            .uv
            .iter()
            .zip(&b.uv)
            .map(|(a, b)| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t])
            .collect();
        Ok(Self {
            uv,
            normal,
            tangent: [x, y, z, self.tangent[3]],
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Face {
    pub charts: Vec<String>,
    pub corners: [Corner; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Surface {
    pub sets: Vec<Set>,
    pub textures: BTreeMap<String, Vec<Texture>>,
    pub faces: BTreeMap<String, Face>,
    pub max_density_change: f64,
    pub max_normal_deg: f64,
    pub texel_weight_m: f64,
}

struct Baseline {
    normal: V,
    corners: [Corner; 3],
    density: Vec<Density>,
}
pub(super) struct Reference(BTreeMap<String, Baseline>);

// Cholesky factor of J J^T, where J maps an orthonormal triangle
// frame into texels. Keep the determinant sign to reject UV flips.
// Using edge-length ratios would confuse a change in triangulation
// with a change in sampling density on an anisotropic UV map.
struct Density {
    u: f64,
    parallel: f64,
    perpendicular: f64,
}

impl Density {
    fn change(&self, next: &Self) -> Option<f64> {
        // Singular values of L_old^-1 L_new give the extreme ratios
        // across all texture-space directions, including shear.
        let a = next.u / self.u;
        let b = (next.parallel - self.parallel * a) / self.perpendicular;
        let d = next.perpendicular / self.perpendicular;
        if d <= 0. || a <= 0. {
            return None;
        }
        let hi = 0.5 * ((a + d).hypot(b) + (a - d).hypot(b));
        let lo = (a / hi) * d;
        if !hi.is_finite() || !lo.is_finite() || lo <= 0. {
            return None;
        }
        Some((hi - 1.).abs().max((lo - 1.).abs()))
    }
}

fn densities(face: &Face, tri: Tri, sets: &[Set]) -> Option<Vec<Density>> {
    let x = sub(tri[1], tri[0]);
    let y = sub(tri[2], tri[0]);
    let width = len(x);
    let along = dot(x, y) / width;
    let altitude = len(cross(x, y)) / width;
    sets.iter()
        .enumerate()
        .map(|(set, layer)| {
            let delta = |corner: usize, axis: usize| {
                (face.corners[corner].uv[set][axis] - face.corners[0].uv[set][axis])
                    * f64::from(layer.size_px[axis])
            };
            let uv_det = delta(1, 0) * delta(2, 1) - delta(1, 1) * delta(2, 0);
            if uv_det.abs() < 1e-12 {
                return None;
            }
            let gradient = |axis| {
                let gx = delta(1, axis) / width;
                let gy = (delta(2, axis) - gx * along) / altitude;
                [gx, gy, 0.]
            };
            let gu = gradient(0);
            let gv = gradient(1);
            let u = len(gu);
            let parallel = dot(gu, gv) / u;
            let perpendicular = uv_det / (width * altitude * u);
            if !finite([u, parallel, perpendicular]) || u == 0. || perpendicular == 0. {
                return None;
            }
            Some(Density {
                u,
                parallel,
                perpendicular,
            })
        })
        .collect()
}

fn angle(a: V, b: V) -> f64 {
    len(cross(a, b)).atan2(dot(a, b)).to_degrees()
}

impl Surface {
    pub(super) fn prepare(
        &self,
        object: &Object,
        topology: &Topology,
        materials: &Materials,
        locked: &mut BTreeSet<String>,
    ) -> Result<Reference, String> {
        let names: BTreeSet<_> = self.sets.iter().map(|s| s.name.as_str()).collect();
        let bindings: BTreeSet<_> = materials.values().collect();
        if !(1..=4).contains(&self.sets.len())
            || names.len() != self.sets.len()
            || self
                .sets
                .iter()
                .any(|s| !id(&s.name) || s.size_px.iter().any(|&size| !(1..=65536).contains(&size)))
            || !(0.0..=10.).contains(&self.max_density_change)
            || !(0.0..=180.).contains(&self.max_normal_deg)
            || !(0.0..=1e3).contains(&self.texel_weight_m)
            || self.faces.len() != object.faces.len()
            || bindings.len() != self.textures.len()
            || self.textures.iter().any(|(material, textures)| {
                !bindings.contains(material)
                    || textures.len() > 16
                    || textures.iter().any(|t| {
                        !id(&t.id) || !names.contains(t.uv_set.as_str()) || !digest(&t.sha256)
                    })
            })
        {
            return Err(
                "invalid UV sets, texture provenance, corner coverage or surface limits".into(),
            );
        }
        let mut reference = BTreeMap::new();
        let mut observed: BTreeMap<usize, (&[String], &Corner)> = BTreeMap::new();
        for f in &object.faces {
            let face = self.faces.get(&f.id).ok_or("missing corner record")?;
            if face.charts.len() != self.sets.len()
                || face.charts.iter().any(|s| !id(s))
                || face.corners.iter().any(|c| !c.valid(self.sets.len()))
            {
                return Err("invalid corner, tangent, chart or UV".into());
            }
            for (&i, corner) in f.vertices.iter().zip(&face.corners) {
                let pair = (face.charts.as_slice(), corner);
                if observed.insert(i, pair).is_some_and(|prev| prev != pair) {
                    locked.insert(object.vertices[i].id.clone());
                }
            }
            let tri = f.vertices.map(|i| topology.points[i]);
            let density = densities(face, tri, &self.sets).ok_or("degenerate UV triangle")?;
            reference.insert(
                f.id.clone(),
                Baseline {
                    normal: edit::normal(tri),
                    corners: face.corners.clone(),
                    density,
                },
            );
        }
        Ok(Reference(reference))
    }

    // Eligible endpoints have exactly one authored corner frame per point.
    pub(super) fn vertex_corners(&self, o: &Object) -> BTreeMap<String, Corner> {
        let mut points = BTreeMap::new();
        for f in &o.faces {
            for (i, c) in f.vertices.iter().zip(&self.faces[&f.id].corners) {
                points
                    .entry(o.vertices[*i].id.clone())
                    .or_insert_with(|| c.clone());
            }
        }
        points
    }

    pub(super) fn edge_penalty(&self, a: &Corner, b: &Corner, t: f64) -> f64 {
        let mut sum = 0.;
        for ((u, v), set) in a.uv.iter().zip(&b.uv).zip(&self.sets) {
            for k in 0..2 {
                let delta = (u[k] - v[k]) * f64::from(set.size_px[k]);
                sum += delta * delta;
            }
        }
        self.texel_weight_m.powi(2) * (t * t + (1. - t).powi(2)) * sum
    }
}

// The two faces incident to a seam establish the correspondence between
// the two sides. Reject junctions and prevent a side from disappearing.
struct Side<'a> {
    charts: &'a [String],
    endpoints: [&'a Corner; 2],
    merged: Corner,
}

impl<'a> Side<'a> {
    fn pair(
        surface: &'a Surface,
        step: &Step,
        slots: [(usize, usize, usize); 2],
    ) -> Result<[Self; 2], &'static str> {
        let side = |(i, a, b): (usize, usize, usize)| -> Result<Self, &'static str> {
            let face = &surface.faces[&step.object.faces[i].id];
            let endpoints = [&face.corners[a], &face.corners[b]];
            Ok(Self {
                charts: &face.charts,
                endpoints,
                merged: endpoints[0].interpolate(endpoints[1], step.t)?,
            })
        };
        let result = [side(slots[0])?, side(slots[1])?];
        let [x, y] = &result;
        if x.charts == y.charts
            && (x.endpoints[0] == y.endpoints[0]
                || x.endpoints[1] == y.endpoints[1]
                || x.merged == y.merged)
        {
            return Err("seam_limit");
        }
        Ok(result)
    }
}

impl Reference {
    pub(super) fn check(
        &self,
        surface: &Surface,
        object: &Object,
        mesh: &Topology,
    ) -> Result<(f64, f64), &'static str> {
        let mut density = 0_f64;
        let mut normal = 0_f64;
        for f in &object.faces {
            let (d, n) = self.check_face(
                surface,
                &f.id,
                &surface.faces[&f.id],
                f.vertices.map(|i| mesh.points[i]),
            )?;
            density = density.max(d);
            normal = normal.max(n);
        }
        Ok((density, normal))
    }
    pub(super) fn trial(
        &self,
        surface: &Surface,
        step: &Step,
        merged: &Corner,
    ) -> Result<Vec<(String, Face)>, &'static str> {
        let paired = step
            .patch
            .seam
            .map(|slots| Side::pair(surface, step, slots))
            .transpose()?;
        let mut used = [false; 2];
        let mut changes = Vec::with_capacity(step.patch.next.len());
        for face in &step.patch.next {
            let id = &step.object.faces[face.index].id;
            let mut current = surface.faces[id].clone();
            for (j, &v) in face.ids.iter().enumerate() {
                if step.object.vertices[v].id == step.keep {
                    current.corners[j] = if let Some(sides) = &paired {
                        let index = usize::from(face.from_removed);
                        let side = sides
                            .iter()
                            .position(|s| {
                                s.charts == current.charts
                                    && s.endpoints[index] == &current.corners[j]
                            })
                            .ok_or("seam_limit")?;
                        used[side] = true;
                        sides[side].merged.clone()
                    } else {
                        merged.clone()
                    };
                }
            }
            self.check_face(surface, id, &current, face.points)?;
            changes.push((id.clone(), current));
        }
        if paired.is_some() && !used.into_iter().all(|x| x) {
            return Err("seam_limit");
        }
        Ok(changes)
    }
    fn check_face(
        &self,
        surface: &Surface,
        id: &str,
        current: &Face,
        tri: Tri,
    ) -> Result<(f64, f64), &'static str> {
        let mut max_density = 0_f64;
        let mut max_angle = 0_f64;
        let original = &self.0[id];
        let face_normal = edit::normal(tri);
        if dot(original.normal, face_normal) <= 0. {
            return Err("normal_error_limit");
        }
        max_angle = max_angle.max(angle(original.normal, face_normal));
        for (a, b) in original.corners.iter().zip(&current.corners) {
            max_angle = max_angle
                .max(angle(a.normal, b.normal))
                .max(angle(a.direction(), b.direction()));
        }
        let next = densities(current, tri, &surface.sets).ok_or("uv_error_limit")?;
        for (before, after) in original.density.iter().zip(next) {
            max_density = max_density.max(before.change(&after).ok_or("uv_error_limit")?);
        }
        if max_density > surface.max_density_change {
            return Err("uv_error_limit");
        }
        if max_angle > surface.max_normal_deg {
            return Err("normal_error_limit");
        }
        Ok((max_density, max_angle))
    }
}

#[cfg(test)]
mod tests {
    use super::Density;

    #[test]
    fn texel_deformation_bounds_all_directions() {
        let original = Density {
            u: 2.,
            parallel: 0.,
            perpendicular: 1.,
        };
        let shear = Density {
            u: 2.,
            parallel: 1.,
            perpendicular: 1.,
        };
        // A unit shear has maximum singular value (1 + sqrt(5))/2.
        assert!((original.change(&shear).unwrap() - (5_f64.sqrt() - 1.) / 2.).abs() < 1e-12);
        let flip = Density {
            u: 2.,
            parallel: 0.,
            perpendicular: -1.,
        };
        assert!(original.change(&flip).is_none());
    }
}
