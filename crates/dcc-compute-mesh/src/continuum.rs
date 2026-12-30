//! SI state and explicit elastic force integration shared by deformable domains.
//! The existing XPBD step handles distance constraints and plane response.
use crate::{
    add, dot, finite, len, mul, sub,
    topology::id,
    xpbd::{step_xpbd, XpbdConfig, XpbdConstraint, XpbdParticle},
    Unit, V,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Vertex {
    pub id: String,
    pub position_m: V,
    pub velocity_m_s: V,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct State {
    pub revision: String,
    pub step_index: u64,
    pub time_s: f64,
    pub vertices: Vec<Vertex>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Attachment {
    pub id: String,
    pub vertex_id: String,
    /// At time zero. Targets move linearly in world coordinates.
    pub target_m: V,
    #[serde(default)]
    pub velocity_m_s: V,
    /// None denotes a kinematic pin. Positive stiffness applies a Hooke force.
    pub spring_n_m: Option<f64>,
}

impl Attachment {
    fn at(&self, t: f64) -> V {
        add(self.target_m, mul(self.velocity_m_s, t))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plane {
    pub id: String,
    pub point_m: V,
    pub normal: V,
    #[serde(default)]
    pub velocity_m_s: V,
    pub thickness_m: f64,
}

impl Plane {
    fn at(&self, t: f64) -> V {
        add(self.point_m, mul(self.velocity_m_s, t))
    }
    fn unit_normal(&self) -> V {
        mul(self.normal, 1.0 / len(self.normal))
    }
    fn gap(&self, p: V, t: f64) -> f64 {
        dot(sub(p, self.at(t)), self.unit_normal()) - self.thickness_m
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Link {
    pub id: String,
    pub a: String,
    pub b: String,
    pub rest_length_m: f64,
    pub compliance_m_n: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Motion {
    pub dt_s: f64,
    pub steps: usize,
    pub iterations: usize,
    pub gravity_m_s2: V,
    pub damping_per_s: f64,
    pub max_kinetic_j: f64,
    pub max_penetration_m: f64,
    #[serde(default)]
    pub attachments: Vec<Attachment>,
    #[serde(default)]
    pub loads_n: BTreeMap<String, V>,
    #[serde(default)]
    pub links: Vec<Link>,
    pub plane: Option<Plane>,
}

#[derive(Debug, Serialize)]
pub struct Evaluation<D> {
    pub energy_j: f64,
    /// Derivative with respect to world positions. The force is its negative.
    pub gradient_n: Vec<V>,
    pub elements: D,
}

#[derive(Debug, Serialize)]
pub struct Sample {
    pub step_index: u64,
    pub time_s: f64,
    pub kinetic_j: f64,
    pub elastic_j: f64,
    pub spring_j: f64,
    pub max_pin_drift_m: f64,
    pub max_link_residual_m: f64,
    pub max_penetration_m: f64,
    pub predicted_penetration_m: f64,
    pub contact_count: usize,
    pub contact_starts: usize,
    pub contact_ends: usize,
    pub first_crossing_s: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct Report<D> {
    pub schema_version: u32,
    pub revision: String,
    pub units: &'static str,
    pub total_mass_kg: f64,
    pub vertex_mass_kg: Vec<f64>,
    pub motion: Motion,
    pub state: State,
    pub evaluation: Evaluation<D>,
    pub samples: Vec<Sample>,
}

pub(crate) fn bounded(x: V) -> bool {
    finite(x) && x.iter().all(|n| n.abs() <= 1e6)
}
pub(crate) fn positive(x: f64) -> bool {
    x.is_finite() && x > 0. && x <= 1e12
}

impl State {
    pub(crate) fn index(
        &self,
        version: u32,
        revision: &str,
    ) -> Result<BTreeMap<&str, usize>, String> {
        if version != 1
            || !id(revision)
            || self.revision != revision
            || !(0.0..=1e9).contains(&self.time_s)
            || !(1..=8192).contains(&self.vertices.len())
        {
            return Err("invalid version, state revision, time or vertex count".into());
        }
        let mut ids = BTreeMap::new();
        for (i, p) in self.vertices.iter().enumerate() {
            if !id(&p.id)
                || ids.insert(p.id.as_str(), i).is_some()
                || !bounded(p.position_m)
                || !bounded(p.velocity_m_s)
            {
                return Err("invalid elastic vertex ID, position or velocity".into());
            }
        }
        Ok(ids)
    }
}

struct Setup<'a> {
    targets: Vec<Option<&'a Attachment>>,
    loads: Vec<V>,
    constraints: Vec<XpbdConstraint>,
    config: XpbdConfig,
}

impl Motion {
    fn setup(&self, state: &State, cost: usize) -> Result<Setup<'_>, String> {
        let n = state.vertices.len();
        if self.steps > 256
            || !(1..=64).contains(&self.iterations)
            || !(1e-9..=0.1).contains(&self.dt_s)
            || !(0.0..=1e6).contains(&self.damping_per_s)
            || !bounded(self.gravity_m_s2)
            || !positive(self.max_kinetic_j)
            || !(0.0..=1e3).contains(&self.max_penetration_m)
            || self.attachments.len() > n
            || self.links.len() > 2 * n
            || self.loads_n.len() > n
            || state.step_index.checked_add(self.steps as u64).is_none()
        {
            return Err("elastic motion or step budget exceeded".into());
        }
        let constraints = self.links.len() + if self.plane.is_some() { n } else { 0 };
        if (cost + n + constraints * self.iterations) * self.steps.max(1) > 2_000_000 {
            return Err("elastic evaluation budget exceeded".into());
        }
        let ids: BTreeMap<_, _> = state
            .vertices
            .iter()
            .enumerate()
            .map(|(i, v)| (v.id.as_str(), i))
            .collect();
        let mut targets = vec![None; n];
        let mut names = BTreeSet::new();
        for a in &self.attachments {
            let &i = ids
                .get(a.vertex_id.as_str())
                .ok_or("unknown attachment vertex")?;
            if !id(&a.id)
                || !names.insert(&a.id)
                || targets[i].replace(a).is_some()
                || !bounded(a.target_m)
                || !bounded(a.velocity_m_s)
                || a.spring_n_m.is_some_and(|k| !positive(k))
                || (a.spring_n_m.is_none()
                    && (len(sub(state.vertices[i].position_m, a.at(state.time_s))) > 1e-8
                        || len(sub(state.vertices[i].velocity_m_s, a.velocity_m_s)) > 1e-8))
            {
                return Err("invalid, duplicate or inconsistent attachment".into());
            }
        }
        let mut loads = vec![[0.; 3]; n];
        for (v, &force) in &self.loads_n {
            let &i = ids.get(v.as_str()).ok_or("unknown load vertex")?;
            if !bounded(force) || targets[i].is_some_and(|a| a.spring_n_m.is_none()) {
                return Err("invalid load or force applied to a pin".into());
            }
            loads[i] = force
        }
        let mut list = Vec::with_capacity(constraints);
        let mut pairs = BTreeSet::new();
        for link in &self.links {
            let &a = ids.get(link.a.as_str()).ok_or("unknown link endpoint")?;
            let &b = ids.get(link.b.as_str()).ok_or("unknown link endpoint")?;
            if !id(&link.id)
                || !names.insert(&link.id)
                || a == b
                || !pairs.insert((a.min(b), a.max(b)))
                || !(0.0..=1e6).contains(&link.rest_length_m)
                || !(0.0..=1e6).contains(&link.compliance_m_n)
            {
                return Err("invalid or duplicate link".into());
            }
            list.push(XpbdConstraint::Distance {
                a: link.a.clone(),
                b: link.b.clone(),
                rest_length_m: link.rest_length_m,
                compliance: link.compliance_m_n,
            });
        }
        if let Some(p) = &self.plane {
            if !id(&p.id)
                || !names.insert(&p.id)
                || !bounded(p.normal)
                || (len(p.normal) - 1.).abs() > 1e-9
                || !bounded(p.point_m)
                || !bounded(p.velocity_m_s)
                || !(0.0..=1e3).contains(&p.thickness_m)
            {
                return Err("invalid moving plane".into());
            }
            if state
                .vertices
                .iter()
                .any(|v| p.gap(v.position_m, state.time_s) < -self.max_penetration_m)
            {
                return Err("initial overlap exceeds penetration budget".into());
            }
        }
        let config = XpbdConfig {
            unit: Unit::Meters,
            dt_s: self.dt_s,
            max_substeps: 1,
            max_iterations: self.iterations,
            max_constraint_evals: (constraints * self.iterations).max(1),
            max_penetration_m: self.max_penetration_m,
            max_kinetic_energy_j: self.max_kinetic_j,
        };
        Ok(Setup {
            targets,
            loads,
            constraints: list,
            config,
        })
    }
}

// The crossing time is exact for the unconstrained piecewise-linear predictor
// relative to a translating plane. General triangle CCD is a separate contract.
fn predict_contact(p: &Plane, positions: [V; 2], start: f64, end: f64, s: &mut Sample) {
    let before = p.gap(positions[0], start);
    let predicted = p.gap(positions[1], end);
    // Keep the initial +0.0 on ties. Floating-point max can select either
    // sign of zero, which changes serialized reports across architectures.
    let depth = -predicted;
    if depth > s.predicted_penetration_m {
        s.predicted_penetration_m = depth;
    }
    if before > 0. && predicted <= 0. {
        let hit = start + (end - start) * before / (before - predicted);
        s.first_crossing_s = Some(s.first_crossing_s.map_or(hit, |t| t.min(hit)));
    }
}

fn update(
    state: &mut State,
    mass: &[f64],
    motion: &Motion,
    setup: &Setup,
    gradient: &[V],
) -> Result<Sample, String> {
    let start = state.time_s;
    let dt = motion.dt_s;
    let end = start + dt;
    if end <= start || end > 1e9 {
        return Err("time outside representable range".into());
    }
    let mut sample = Sample {
        step_index: state.step_index + 1,
        time_s: end,
        kinetic_j: 0.,
        elastic_j: 0.,
        spring_j: 0.,
        max_pin_drift_m: 0.,
        max_link_residual_m: 0.,
        max_penetration_m: 0.,
        predicted_penetration_m: 0.,
        contact_count: 0,
        contact_starts: 0,
        contact_ends: 0,
        first_crossing_s: None,
    };
    let mut input = Vec::with_capacity(mass.len());
    let mut constraints = setup.constraints.clone();
    let decay = libm::exp(-dt * motion.damping_per_s);
    for (i, v) in state.vertices.iter().enumerate() {
        let mut p = XpbdParticle {
            id: v.id.clone(),
            position: v.position_m,
            velocity: mul(v.velocity_m_s, decay),
            inverse_mass: 1. / mass[i],
        };
        let mut force = sub(setup.loads[i], gradient[i]);
        if let Some(target) = setup.targets[i] {
            match target.spring_n_m {
                None => {
                    p.inverse_mass = 0.;
                    p.position = target.at(end);
                    p.velocity = target.velocity_m_s;
                }
                Some(k) => force = add(force, mul(sub(target.at(start), p.position), k)),
            }
        }
        p.velocity = add(p.velocity, mul(force, dt * p.inverse_mass));
        if let Some(plane) = &motion.plane {
            let predicted = if p.inverse_mass == 0. {
                p.position
            } else {
                add(
                    p.position,
                    mul(add(p.velocity, mul(motion.gravity_m_s2, dt)), dt),
                )
            };
            if !bounded(predicted) || !bounded(plane.at(end)) {
                return Err("unrepresentable plane predictor".into());
            }
            predict_contact(plane, [v.position_m, predicted], start, end, &mut sample);
            constraints.push(XpbdConstraint::PlaneNonPenetration {
                particle: v.id.clone(),
                plane_point: plane.at(end),
                plane_normal: plane.normal,
                margin_m: plane.thickness_m,
                compliance: 0.,
            });
        }
        input.push(p)
    }
    let result = step_xpbd(&input, &constraints, &setup.config, motion.gravity_m_s2)?;
    sample.max_link_residual_m = result.max_distance_error_m;
    sample.max_penetration_m = result.max_penetration_m;
    for (i, (v, p)) in state.vertices.iter_mut().zip(result.particles).enumerate() {
        if !bounded(p.position) || !bounded(p.velocity) {
            return Err("elastic step exceeded coordinate or speed range".into());
        }
        if let Some(plane) = &motion.plane {
            let before = plane.gap(v.position_m, start) <= 1e-9;
            let after = plane.gap(p.position, end) <= 1e-9;
            sample.contact_count += usize::from(after);
            sample.contact_starts += usize::from(after && !before);
            sample.contact_ends += usize::from(!after && before);
        }
        v.position_m = p.position;
        v.velocity_m_s = p.velocity;
        if let Some(a) = setup.targets[i] {
            let offset = len(sub(p.position, a.at(end)));
            if let Some(k) = a.spring_n_m {
                sample.spring_j += 0.5 * k * offset * offset
            } else {
                v.velocity_m_s = a.velocity_m_s;
                sample.max_pin_drift_m = sample.max_pin_drift_m.max(offset)
            }
        }
        sample.kinetic_j += 0.5 * mass[i] * dot(v.velocity_m_s, v.velocity_m_s);
    }
    if !sample.spring_j.is_finite()
        || !sample.kinetic_j.is_finite()
        || sample.kinetic_j > motion.max_kinetic_j
    {
        return Err("elastic energy budget exceeded".into());
    }
    state.step_index = sample.step_index;
    state.time_s = end;
    Ok(sample)
}

pub(crate) fn run<D>(
    mut state: State,
    motion: Motion,
    mass: Vec<f64>,
    cost: usize,
    evaluate: impl Fn(&[Vertex]) -> Result<Evaluation<D>, String>,
) -> Result<Report<D>, String> {
    if mass.len() != state.vertices.len() || mass.iter().any(|&v| !positive(v) || v < 1e-15) {
        return Err("every vertex must have positive, representable incident mass".into());
    }
    let setup = motion.setup(&state, cost)?;
    let validate = |vertices: &[Vertex]| {
        let e = evaluate(vertices)?;
        if !e.energy_j.is_finite()
            || e.energy_j < 0.
            || e.gradient_n.len() != mass.len()
            || e.gradient_n.iter().any(|&g| !finite(g))
        {
            return Err("nonfinite elastic response".to_string());
        }
        Ok(e)
    };
    let mut evaluation = validate(&state.vertices)?;
    let mut samples = Vec::with_capacity(motion.steps);
    for _ in 0..motion.steps {
        let mut step = update(&mut state, &mass, &motion, &setup, &evaluation.gradient_n)?;
        evaluation = validate(&state.vertices)?;
        step.elastic_j = evaluation.energy_j;
        samples.push(step)
    }
    Ok(Report {
        schema_version: 1,
        revision: state.revision.clone(),
        units: "m, kg, s, N, J",
        total_mass_kg: mass.iter().sum(),
        vertex_mass_kg: mass,
        motion,
        state,
        evaluation,
        samples,
    })
}
