use super::contact::{self, Budget};
use super::{
    add, cross, dot, len, mul, sub, Break, Layout, Pair, Piece, Report, Request, Sample, State,
};

fn kinetic(p: &Piece) -> f64 {
    0.5 * (p.mass_kg * dot(p.velocity_m_s, p.velocity_m_s)
        + p.inertia_kg_m2 * dot(p.angular_velocity_rad_s, p.angular_velocity_rad_s))
}

fn sample(s: &State, q: &Request, layout: &Layout, budget: &mut Budget) -> Result<Sample, String> {
    let mut linear = [0.; 3];
    let mut angular = [0.; 3];
    let mut kinetic_j = 0.;
    for p in &s.pieces {
        p.validate_motion()?;
        let momentum = mul(p.velocity_m_s, p.mass_kg);
        linear = add(linear, momentum);
        angular = add(
            angular,
            add(
                cross(p.center_m, momentum),
                mul(p.angular_velocity_rad_s, p.inertia_kg_m2),
            ),
        );
        kinetic_j += kinetic(p)
    }
    if !kinetic_j.is_finite() || kinetic_j > q.max_kinetic_j {
        return Err("rigid kinetic energy limit exceeded".into());
    }
    let max_penetration_m = contact::penetration(&s.pieces, q.floor_y_m, budget)?;
    let mut max_joint_error_m = 0_f64;
    for (link, &Pair(i, j)) in s.joints.iter().zip(&layout.joints) {
        let d = len(sub(s.pieces[i].center_m, s.pieces[j].center_m));
        max_joint_error_m = max_joint_error_m.max((d - link.distance_m).abs());
    }
    if max_penetration_m > q.max_penetration_m || max_joint_error_m > q.max_joint_error_m {
        return Err("contact or distance joint tolerance exceeded".into());
    }
    let mut stored_j = 0.;
    for (link, &Pair(i, j)) in s.bonds.iter().zip(&layout.bonds) {
        if link.broken_at_step.is_none() {
            let stretch = len(sub(s.pieces[i].center_m, s.pieces[j].center_m)) - link.rest_m;
            stored_j += 0.5 * link.stiffness_n_m * stretch * stretch
        }
    }
    Ok(Sample {
        step_index: s.step_index,
        time_s: s.time_s,
        momentum_kg_m_s: linear,
        angular_momentum_kg_m2_s: angular,
        kinetic_j,
        stored_j,
        max_penetration_m,
        max_joint_error_m,
        fracture_loss_j: 0.,
        gravity_impulse_kg_m_s: [0.; 3],
        impulses: vec![],
    })
}

/// Precut links fail in tension only. The stored spring energy is assigned
/// to the dissipative event, including any overshoot at the sample boundary.
fn fractures(state: &mut State, layout: &Layout, step: u64, events: &mut Vec<Break>) {
    for (b, &Pair(i, j)) in state.bonds.iter_mut().zip(&layout.bonds) {
        if b.broken_at_step.is_some() {
            continue;
        }
        let extension_m = len(sub(state.pieces[i].center_m, state.pieces[j].center_m)) - b.rest_m;
        let tension_n = b.stiffness_n_m * extension_m;
        let energy = 0.5 * tension_n * extension_m;
        if extension_m > 0. && energy >= b.fracture_j {
            b.broken_at_step = Some(step);
            events.push(Break {
                id: format!("{}@{}", b.id, step),
                bond_id: b.id.clone(),
                a: b.a.clone(),
                b: b.b.clone(),
                step_index: step,
                time_s: state.time_s,
                extension_m,
                tension_n,
                threshold_j: b.fracture_j,
                dissipated_j: energy,
            })
        }
    }
}

fn kick(state: &mut State, q: &Request, layout: &Layout) -> Result<(), String> {
    let mut loads = layout.forces.clone();
    for (b, &Pair(i, j)) in state.bonds.iter().zip(&layout.bonds) {
        if b.broken_at_step.is_some() {
            continue;
        }
        let (n, d) = contact::direction(&state.pieces[i], &state.pieces[j])?;
        let f = mul(n, b.stiffness_n_m * (d - b.rest_m));
        loads[i] = add(loads[i], f);
        loads[j] = sub(loads[j], f);
    }
    let mut energy = 0.;
    for (i, p) in state.pieces.iter_mut().enumerate() {
        if p.pinned {
            continue;
        }
        let acc = add(q.gravity_m_s2, mul(loads[i], p.inv_mass()));
        p.velocity_m_s = add(p.velocity_m_s, mul(acc, q.dt_s));
        p.angular_velocity_rad_s = add(
            p.angular_velocity_rad_s,
            mul(layout.torques[i], q.dt_s * p.inv_inertia()),
        );
        p.validate_motion()?;
        energy += kinetic(p)
    }
    if energy > q.max_kinetic_j {
        return Err("energy limit after rigid force integration".into());
    }
    Ok(())
}

pub fn simulate(q: Request) -> Result<Report, String> {
    let layout = q.prepare()?;
    let mut state = q.state.clone();
    let mut budget = Budget::new();
    let initial = sample(&state, &q, &layout, &mut budget)?;
    let total_mass_kg = state.pieces.iter().map(|p| p.mass_kg).sum();
    let free_mass: f64 = state
        .pieces
        .iter()
        .filter(|p| !p.pinned)
        .map(|p| p.mass_kg)
        .sum();
    let mut events = vec![];
    let mut samples = Vec::with_capacity(q.steps);
    for _ in 0..q.steps {
        let end = state.time_s + q.dt_s;
        if end <= state.time_s || end > 1e8 {
            return Err("unrepresentable rigid time".into());
        }
        let step = state.step_index + 1;
        let start = events.len();
        fractures(&mut state, &layout, step, &mut events);
        kick(&mut state, &q, &layout)?;
        let impulses = contact::drift(&mut state, &q, &layout, &mut budget)?;
        contact::resolve_positions(&mut state, &q, &layout, &mut budget)?;
        state.time_s = end;
        state.step_index = step;
        fractures(&mut state, &layout, step, &mut events);
        let mut record = sample(&state, &q, &layout, &mut budget)?;
        record.fracture_loss_j = events[start..].iter().map(|e| e.dissipated_j).sum();
        record.gravity_impulse_kg_m_s = mul(q.gravity_m_s2, free_mass * q.dt_s);
        record.impulses = impulses;
        samples.push(record);
    }
    Ok(Report {
        schema_version: 1,
        revision: q.revision,
        total_mass_kg,
        initial,
        samples,
        events,
        state,
    })
}
