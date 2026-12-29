//! Analytic time of impact for translating spheres between velocity impulses.
use super::{add, cross, dot, len, mul, sub, Impulse, Layout, Pair, Piece, Request, State, V};
use crate::spatial::{sweep_pairs, Aabb};

const DISTANCE_EPS: f64 = 1e-9;

pub(super) struct Budget {
    remaining: usize,
    receipts: usize,
}

impl Budget {
    pub(super) fn new() -> Self {
        Self {
            remaining: 8_000_000,
            receipts: 16_384,
        }
    }
    fn spend(&mut self, work: usize) -> Result<(), String> {
        self.remaining = self
            .remaining
            .checked_sub(work)
            .ok_or("rigid contact work budget exceeded")?;
        Ok(())
    }
}

fn pairs(pieces: &[Piece], dt: f64, budget: &mut Budget) -> Result<Vec<(usize, usize)>, String> {
    let boxes: Vec<_> = pieces
        .iter()
        .map(|p| {
            let end = add(p.center_m, mul(p.velocity_m_s, dt));
            Aabb {
                min: std::array::from_fn(|k| p.center_m[k].min(end[k]) - p.radius_m),
                max: std::array::from_fn(|k| p.center_m[k].max(end[k]) + p.radius_m),
            }
        })
        .collect();
    let result = sweep_pairs(&boxes, DISTANCE_EPS)?;
    budget.spend(result.active_pair_tests + pieces.len())?;
    Ok(result.pairs)
}

pub(super) fn direction(a: &Piece, b: &Piece) -> Result<(V, f64), String> {
    let d = sub(b.center_m, a.center_m);
    let distance = len(d);
    if distance <= 1e-12 || !distance.is_finite() {
        return Err("undefined sphere center direction".into());
    }
    Ok((mul(d, 1. / distance), distance))
}

fn next_impact(
    pieces: &[Piece],
    floor: Option<f64>,
    dt: f64,
    budget: &mut Budget,
) -> Result<Option<f64>, String> {
    let mut best = f64::INFINITY;
    if let Some(h) = floor {
        for p in pieces {
            let gap = p.center_m[1] - p.radius_m - h;
            if gap > DISTANCE_EPS && p.velocity_m_s[1] < 0. {
                best = best.min(-gap / p.velocity_m_s[1]);
            }
        }
    }
    for (i, j) in pairs(pieces, dt, budget)? {
        let a = &pieces[i];
        let b = &pieces[j];
        let d = sub(b.center_m, a.center_m);
        let v = sub(b.velocity_m_s, a.velocity_m_s);
        let radius = a.radius_m + b.radius_m;
        let distance = len(d);
        let toward = -dot(d, v);
        if distance <= radius + DISTANCE_EPS || toward <= 0. {
            continue;
        }
        // Factor the constant term and use the conjugate root near contact.
        let v2 = dot(v, v);
        let lateral = cross(d, v);
        let disc = v2 * radius * radius - dot(lateral, lateral);
        if disc < 0. {
            continue;
        }
        let hit = (distance - radius) * (distance + radius) / (toward + disc.sqrt());
        best = best.min(hit);
    }
    Ok((best <= dt).then_some(best))
}

struct Contact {
    a: usize,
    b: Option<usize>,
    normal: V,
    ra: V,
    rb: V,
    inverse_mass: f64,
    tangent_inverse_mass: f64,
    target: f64,
    normal_impulse: f64,
    tangent: V,
}

impl Contact {
    fn new(pieces: &[Piece], a: usize, b: Option<usize>, normal: V, q: &Request) -> Option<Self> {
        let p = &pieces[a];
        let other = b.map(|i| &pieces[i]);
        let inverse_mass = p.inv_mass() + other.map_or(0., Piece::inv_mass);
        if inverse_mass == 0. {
            return None;
        }
        let ra = mul(normal, p.radius_m);
        let rb = mul(normal, -other.map_or(0., |b| b.radius_m));
        let tangent_inverse_mass = inverse_mass
            + dot(ra, ra) * p.inv_inertia()
            + dot(rb, rb) * other.map_or(0., Piece::inv_inertia);
        let closing = dot(
            sub(other.map_or([0.; 3], |b| b.speed_at(rb)), p.speed_at(ra)),
            normal,
        );
        let target = if closing < -q.restitution_threshold_m_s {
            -q.restitution * closing
        } else {
            0.
        };
        Some(Self {
            a,
            b,
            normal,
            ra,
            rb,
            inverse_mass,
            tangent_inverse_mass,
            target,
            normal_impulse: 0.,
            tangent: [0.; 3],
        })
    }
    fn relative(&self, p: &[Piece]) -> V {
        let a = p[self.a].speed_at(self.ra);
        let b = self.b.map_or([0.; 3], |i| p[i].speed_at(self.rb));
        sub(b, a)
    }
    fn apply(&self, p: &mut [Piece], j: V) {
        p[self.a].impulse(self.ra, mul(j, -1.));
        if let Some(b) = self.b {
            p[b].impulse(self.rb, j)
        }
    }
    fn solve(&mut self, p: &mut [Piece], friction: f64) {
        let vn = dot(self.relative(p), self.normal);
        let next = (self.normal_impulse + (self.target - vn) / self.inverse_mass).max(0.);
        self.apply(p, mul(self.normal, next - self.normal_impulse));
        self.normal_impulse = next;
        let rel = self.relative(p);
        let vt = sub(rel, mul(self.normal, dot(rel, self.normal)));
        let mut jt = sub(self.tangent, mul(vt, 1. / self.tangent_inverse_mass));
        let limit = next * friction;
        let length = len(jt);
        if length > limit {
            jt = mul(jt, limit / length)
        }
        self.apply(p, sub(jt, self.tangent));
        self.tangent = jt;
    }
}

fn contacts(p: &[Piece], q: &Request, budget: &mut Budget) -> Result<Vec<Contact>, String> {
    let mut active = vec![];
    if let Some(h) = q.floor_y_m {
        for (i, a) in p.iter().enumerate() {
            if a.center_m[1] - a.radius_m <= h + DISTANCE_EPS {
                active.extend(Contact::new(p, i, None, [0., -1., 0.], q));
            }
        }
    }
    for (i, j) in pairs(p, 0., budget)? {
        let (n, d) = direction(&p[i], &p[j])?;
        if d <= p[i].radius_m + p[j].radius_m + DISTANCE_EPS {
            active.extend(Contact::new(p, i, Some(j), n, q))
        }
    }
    Ok(active)
}

fn enforce_joints(p: &mut [Piece], pairs: &[Pair]) -> Result<(), String> {
    for &Pair(i, j) in pairs {
        let (n, _) = direction(&p[i], &p[j])?;
        let w = p[i].inv_mass() + p[j].inv_mass();
        let rel = dot(sub(p[j].velocity_m_s, p[i].velocity_m_s), n);
        let jv = mul(n, -rel / w);
        p[i].impulse([0.; 3], mul(jv, -1.));
        p[j].impulse([0.; 3], jv);
    }
    Ok(())
}

/// Resolve the contacts present at the start of a drift or at a subsequent impact.
/// Reject unresolved closing motion instead of allowing a fast body to pass through.
fn solve_active(
    p: &mut [Piece],
    q: &Request,
    layout: &Layout,
    remaining: f64,
    time: f64,
    budget: &mut Budget,
    log: &mut Vec<Impulse>,
) -> Result<(), String> {
    let mut active = contacts(p, q, budget)?;
    if active.is_empty() && layout.joints.is_empty() {
        return Ok(());
    }
    budget.spend(q.iterations * (active.len() + layout.joints.len()))?;
    for _ in 0..q.iterations {
        enforce_joints(p, &layout.joints)?;
        for c in &mut active {
            c.solve(p, q.friction)
        }
    }
    for c in active {
        let allowed = q.max_penetration_m.min(0.05 * len(c.ra));
        if dot(c.relative(p), c.normal) * remaining < -allowed - DISTANCE_EPS {
            return Err(
                "unresolved closing speed, increase contact iterations or shorten dt".into(),
            );
        }
        if c.normal_impulse > 0. {
            budget.receipts = budget
                .receipts
                .checked_sub(1)
                .ok_or("rigid impulse receipt budget exceeded")?;
            log.push(Impulse {
                a: p[c.a].id.clone(),
                b: c.b.map(|i| p[i].id.clone()),
                time_s: time,
                normal: c.normal,
                normal_kg_m_s: c.normal_impulse,
                friction_kg_m_s: c.tangent,
            })
        }
    }
    Ok(())
}

pub(super) fn drift(
    state: &mut State,
    q: &Request,
    layout: &Layout,
    budget: &mut Budget,
) -> Result<Vec<Impulse>, String> {
    let p = &mut state.pieces;
    let mut remaining = q.dt_s;
    let mut impulses = Vec::new();
    for _ in 0..=128 {
        solve_active(
            p,
            q,
            layout,
            remaining,
            state.time_s + (q.dt_s - remaining),
            budget,
            &mut impulses,
        )?;
        if remaining <= 0. {
            return Ok(impulses);
        }
        let impact = next_impact(p, q.floor_y_m, remaining, budget)?;
        let dt = impact.unwrap_or(remaining);
        if dt <= 0. || remaining - dt == remaining {
            return Err("unresolvable sphere impact time".into());
        }
        for piece in p.iter_mut() {
            piece.advance(dt);
            piece.validate_motion()?;
        }
        if impact.is_none() {
            return Ok(impulses);
        }
        remaining -= dt;
    }
    Err("rigid impact count exceeded".into())
}

// Constraint projections are limited to small corrections. Large jumps
// could skip contacts that the swept drift certified.
fn shift(a: &mut Piece, correction: V) -> Result<(), String> {
    if len(correction) > 0.1 * a.radius_m {
        return Err("large rigid correction, use a shorter step".into());
    }
    a.center_m = add(a.center_m, correction);
    Ok(())
}

pub(super) fn resolve_positions(
    s: &mut State,
    q: &Request,
    layout: &Layout,
    budget: &mut Budget,
) -> Result<(), String> {
    let p = &mut s.pieces;
    for _ in 0..q.iterations {
        let mut worst = 0_f64;
        budget.spend(layout.joints.len())?;
        for (link, &Pair(i, j)) in s.joints.iter().zip(&layout.joints) {
            let (n, d) = direction(&p[i], &p[j])?;
            let w1 = p[i].inv_mass();
            let w2 = p[j].inv_mass();
            let err = d - link.distance_m;
            worst = worst.max(err.abs());
            shift(&mut p[i], mul(n, err * w1 / (w1 + w2)))?;
            shift(&mut p[j], mul(n, -err * w2 / (w1 + w2)))?;
        }
        if let Some(h) = q.floor_y_m {
            for a in p.iter_mut().filter(|x| !x.pinned) {
                let depth = (h + a.radius_m - a.center_m[1]).max(0.);
                worst = worst.max(depth);
                shift(a, [0., depth, 0.])?;
            }
        }
        for (i, j) in pairs(p, 0., budget)? {
            let (n, d) = direction(&p[i], &p[j])?;
            let overlap = p[i].radius_m + p[j].radius_m - d;
            if overlap <= 0. {
                continue;
            }
            let (a, b) = (p[i].inv_mass(), p[j].inv_mass());
            if a + b == 0. {
                continue;
            }
            worst = worst.max(overlap);
            shift(&mut p[i], mul(n, -overlap * a / (a + b)))?;
            shift(&mut p[j], mul(n, overlap * b / (a + b)))?;
        }
        if worst <= 1e-12 {
            break;
        }
    }
    Ok(())
}

pub(super) fn penetration(
    p: &[Piece],
    floor: Option<f64>,
    budget: &mut Budget,
) -> Result<f64, String> {
    let mut depth = 0_f64;
    if let Some(h) = floor {
        for a in p {
            depth = depth.max(h + a.radius_m - a.center_m[1])
        }
    }
    for (i, j) in pairs(p, 0., budget)? {
        depth = depth.max(p[i].radius_m + p[j].radius_m - direction(&p[i], &p[j])?.1);
    }
    Ok(depth)
}
