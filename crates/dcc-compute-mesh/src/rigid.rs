//! Deterministic finite-mass spheres with an optional floor, joints and precut bonds.
mod contact;
mod step;
pub use step::simulate;

use crate::{add, cross, dot, finite, len, mul, sub, topology::id, V};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Piece {
    pub id: String,
    pub material_id: String,
    pub face_ids: Vec<String>,
    pub mass_kg: f64,
    /// Isotropic inertial moment about the center.
    pub inertia_kg_m2: f64,
    pub radius_m: f64,
    pub center_m: V,
    pub velocity_m_s: V,
    pub angular_velocity_rad_s: V,
    pub rotation_xyzw: [f64; 4],
    pub pinned: bool,
}

fn vector(v: V) -> bool {
    finite(v) && v.iter().all(|x| x.abs() <= 1e5)
}

impl Piece {
    fn inv_mass(&self) -> f64 {
        if self.pinned {
            0.
        } else {
            self.mass_kg.recip()
        }
    }
    fn inv_inertia(&self) -> f64 {
        if self.pinned {
            0.
        } else {
            self.inertia_kg_m2.recip()
        }
    }
    fn speed_at(&self, arm: V) -> V {
        add(self.velocity_m_s, cross(self.angular_velocity_rad_s, arm))
    }
    fn impulse(&mut self, arm: V, j: V) {
        self.velocity_m_s = add(self.velocity_m_s, mul(j, self.inv_mass()));
        self.angular_velocity_rad_s = add(
            self.angular_velocity_rad_s,
            mul(cross(arm, j), self.inv_inertia()),
        );
    }
    fn advance(&mut self, dt: f64) {
        if self.pinned {
            return;
        }
        self.center_m = add(self.center_m, mul(self.velocity_m_s, dt));
        let speed = len(self.angular_velocity_rad_s);
        if speed == 0. {
            return;
        }
        let half_angle = 0.5 * dt * speed;
        let (sn, cs) = (libm::sin(half_angle), libm::cos(half_angle));
        let u = mul(self.angular_velocity_rad_s, sn / speed);
        let [x, y, z, w] = self.rotation_xyzw;
        let v = [x, y, z];
        let [i, j, k] = add(add(mul(u, w), mul(v, cs)), cross(u, v));
        let q = [i, j, k, cs * w - dot(u, v)];
        let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        self.rotation_xyzw = q.map(|x| x / n);
    }
    fn validate_motion(&self) -> Result<(), String> {
        let q = self.rotation_xyzw;
        if !vector(self.center_m)
            || !vector(self.velocity_m_s)
            || !vector(self.angular_velocity_rad_s)
            || !q.iter().all(|v| v.is_finite())
            || (q.iter().map(|x| x * x).sum::<f64>() - 1.).abs() > 1e-8
            || (self.pinned
                && (self.velocity_m_s != [0.; 3] || self.angular_velocity_rad_s != [0.; 3]))
        {
            return Err(format!("invalid rigid state for {}", self.id));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Bond {
    pub id: String,
    pub a: String,
    pub b: String,
    pub rest_m: f64,
    pub stiffness_n_m: f64,
    pub fracture_j: f64,
    pub broken_at_step: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Joint {
    pub id: String,
    pub a: String,
    pub b: String,
    pub distance_m: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct State {
    pub revision: String,
    pub step_index: u64,
    pub time_s: f64,
    pub pieces: Vec<Piece>,
    #[serde(default)]
    pub bonds: Vec<Bond>,
    #[serde(default)]
    pub joints: Vec<Joint>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub state: State,
    pub gravity_m_s2: V,
    pub floor_y_m: Option<f64>,
    pub dt_s: f64,
    pub steps: usize,
    pub iterations: usize,
    pub restitution: f64,
    pub restitution_threshold_m_s: f64,
    pub friction: f64,
    pub max_kinetic_j: f64,
    pub max_penetration_m: f64,
    pub max_joint_error_m: f64,
    #[serde(default)]
    pub forces_n: BTreeMap<String, V>,
    #[serde(default)]
    pub torques_nm: BTreeMap<String, V>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Break {
    pub id: String,
    pub bond_id: String,
    pub a: String,
    pub b: String,
    pub step_index: u64,
    pub time_s: f64,
    pub extension_m: f64,
    pub tension_n: f64,
    pub threshold_j: f64,
    pub dissipated_j: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Impulse {
    pub a: String,
    pub b: Option<String>,
    pub time_s: f64,
    pub normal: V,
    pub normal_kg_m_s: f64,
    pub friction_kg_m_s: V,
}

#[derive(Debug, Serialize)]
pub struct Sample {
    pub step_index: u64,
    pub time_s: f64,
    pub momentum_kg_m_s: V,
    pub angular_momentum_kg_m2_s: V,
    pub kinetic_j: f64,
    pub stored_j: f64,
    pub fracture_loss_j: f64,
    pub gravity_impulse_kg_m_s: V,
    pub max_penetration_m: f64,
    pub max_joint_error_m: f64,
    pub impulses: Vec<Impulse>,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub total_mass_kg: f64,
    pub initial: Sample,
    pub samples: Vec<Sample>,
    pub events: Vec<Break>,
    pub state: State,
}

#[derive(Clone, Copy)]
struct Pair(usize, usize);
struct Layout {
    bonds: Vec<Pair>,
    joints: Vec<Pair>,
    forces: Vec<V>,
    torques: Vec<V>,
}
impl Request {
    fn prepare(&self) -> Result<Layout, String> {
        let s = &self.state;
        if self.schema_version != 1
            || !id(&self.revision)
            || s.revision != self.revision
            || !(0.0..=1e8).contains(&s.time_s)
            || self.steps > 256
            || s.step_index.checked_add(self.steps as u64).is_none()
            || !(1..=128).contains(&s.pieces.len())
            || s.bonds.len() > 512
            || s.joints.len() > 128
            || !(1..=128).contains(&self.iterations)
            || !(1e-9..=0.1).contains(&self.dt_s)
            || !vector(self.gravity_m_s2)
            || self
                .floor_y_m
                .is_some_and(|v| !v.is_finite() || v.abs() > 1e5)
            || !(0.0..=1.).contains(&self.restitution)
            || !(0.0..=1e5).contains(&self.restitution_threshold_m_s)
            || !(0.0..=10.).contains(&self.friction)
            || !(1e-12..=1e12).contains(&self.max_kinetic_j)
            || ![self.max_penetration_m, self.max_joint_error_m]
                .iter()
                .all(|x| (0.0..=1.).contains(x))
        {
            return Err("invalid revision, rigid step, contact parameters or work limit".into());
        }
        let mut ids = BTreeMap::new();
        let mut faces = BTreeSet::new();
        for (i, p) in s.pieces.iter().enumerate() {
            p.validate_motion()?;
            if !id(&p.id)
                || ids.insert(p.id.as_str(), i).is_some()
                || !id(&p.material_id)
                || p.face_ids.is_empty()
                || p.face_ids.len() > 65536 - faces.len()
                || p.face_ids.iter().any(|v| !id(v) || !faces.insert(v))
                || !(1e-8..=1e8).contains(&p.mass_kg)
                || !(1e-12..=1e12).contains(&p.inertia_kg_m2)
                || !(1e-5..=1e4).contains(&p.radius_m)
            {
                return Err(
                    "invalid mass, isotropic inertia, radius or duplicate piece/face provenance"
                        .into(),
                );
            }
        }
        let mut links = BTreeSet::new();
        let mut labels = BTreeSet::new();
        let mut pair = |name: &str, a: &str, b: &str, rest: f64| -> Result<Pair, String> {
            let &i = ids.get(a).ok_or("unknown first piece")?;
            let &j = ids.get(b).ok_or("unknown second piece")?;
            let (u, v) = (&s.pieces[i], &s.pieces[j]);
            if !id(name)
                || !labels.insert(name.to_string())
                || i == j
                || !links.insert((i.min(j), i.max(j)))
                || (u.pinned && v.pinned)
                || !rest.is_finite()
                || rest < u.radius_m + v.radius_m
                || rest > 1e5
            {
                return Err("invalid, overlapping or duplicate link".into());
            }
            Ok(Pair(i, j))
        };
        let mut bonds = vec![];
        for b in &s.bonds {
            if !(1e-10..=1e9).contains(&b.stiffness_n_m)
                || !(1e-12..=1e12).contains(&b.fracture_j)
                || b.broken_at_step.is_some_and(|n| n == 0 || n > s.step_index)
            {
                return Err("invalid bond stiffness, fracture energy or history".into());
            }
            bonds.push(pair(&b.id, &b.a, &b.b, b.rest_m)?)
        }
        let joints = s
            .joints
            .iter()
            .map(|j| pair(&j.id, &j.a, &j.b, j.distance_m))
            .collect::<Result<_, _>>()?;
        let field = |values: &BTreeMap<String, V>| -> Result<Vec<V>, String> {
            let mut result = vec![[0.; 3]; s.pieces.len()];
            for (key, &force) in values {
                let &index = ids.get(key.as_str()).ok_or("unknown force target")?;
                if !vector(force) || s.pieces[index].pinned {
                    return Err("invalid or pinned force target".into());
                }
                result[index] = force;
            }
            Ok(result)
        };
        Ok(Layout {
            bonds,
            joints,
            forces: field(&self.forces_n)?,
            torques: field(&self.torques_nm)?,
        })
    }
}
