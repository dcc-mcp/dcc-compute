//! Editable rigid-joint clips, in seconds, metres and XYZW unit quaternions.
//! Rigid channels only. Scale, time warps and cubic interpolation are unsupported.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub mod quality;
pub mod retarget;

type V = [f64; 3];
type Q = [f64; 4];
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Joint {
    pub id: String,
    /// Parent precedes its children. Bind data are retained verbatim.
    pub parent: Option<String>,
    pub translation_m: V,
    pub rotation_xyzw: Q,
    pub inverse_bind: Option<[[f64; 4]; 4]>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Key {
    pub id: String,
    pub time_s: f64,
    pub value: Vec<f64>,
    #[serde(default)]
    pub protected: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Channel {
    TranslationM,
    RotationXyzw,
    Scalar,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Interpolation {
    Linear,
    Step,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Track {
    pub id: String,
    pub joint_id: String,
    pub channel: Channel,
    pub interpolation: Interpolation,
    pub keys: Vec<Key>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Clip {
    pub joints: Vec<Joint>,
    pub tracks: Vec<Track>,
    pub duration_s: f64,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    pub scalar: f64,
    pub local_m: f64,
    pub local_deg: f64,
    pub world_m: f64,
    pub world_deg: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub clip: Clip,
    pub limits: Limits,
    pub subdivisions: usize,
}
/// The local witness is sampled on the changed interval. The conservative
/// bounds describe the entire trial, including inherited joint error.
#[derive(Debug, Serialize)]
pub struct RejectedRemoval {
    pub track_id: String,
    pub key_id: String,
    pub witness_time_s: f64,
    pub sampled_local_error: f64,
    pub unit: &'static str,
    pub trial_bounds: Limits,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub clip: Clip,
    pub limits: Limits,
    pub upper_bounds: Limits,
    pub removed_keys: BTreeMap<String, Vec<String>>,
    pub rejected_removals: Vec<RejectedRemoval>,
    pub input_keys: usize,
    pub output_keys: usize,
    pub input_bytes: usize,
    pub output_bytes: usize,
    pub sample_count: usize,
    pub world_m_p95_max: [f64; 2],
    pub world_deg_p95_max: [f64; 2],
    pub stop_reason: &'static str,
}
fn norm<const N: usize>(x: [f64; N]) -> f64 {
    x.into_iter().map(|v| v * v).sum::<f64>().sqrt()
}
fn distance(a: V, b: V) -> f64 {
    norm::<3>(std::array::from_fn(|i| a[i] - b[i]))
}
fn unit(q: Q) -> Q {
    let n = norm(q);
    q.map(|x| x / n)
}
fn conjugate([x, y, z, w]: Q) -> Q {
    [-x, -y, -z, w]
}
fn mul([x, y, z, w]: Q, [i, j, k, r]: Q) -> Q {
    [
        w * i + x * r + y * k - z * j,
        w * j + y * r + z * i - x * k,
        w * k + z * r + x * j - y * i,
        w * r - x * i - y * j - z * k,
    ]
}
fn rotation(v: &[f64]) -> Q {
    unit(v.try_into().expect("validated quaternion"))
}
fn vector(v: &[f64]) -> V {
    v.try_into().expect("validated vector")
}
fn delta(a: Q, b: Q) -> Q {
    if a == b || a == b.map(|v| -v) {
        return [0., 0., 0., 1.];
    }
    let q = unit(mul(conjugate(a), b));
    if q[3] < 0. {
        q.map(|v| -v)
    } else {
        q
    }
}
fn log_rotation(q: Q) -> V {
    let [x, y, z, w] = q;
    let s = norm([x, y, z]);
    let scale = if s < 1e-14 { 2. } else { 2. * s.atan2(w) / s };
    [x * scale, y * scale, z * scale]
}
fn angle(a: Q, b: Q) -> f64 {
    norm(log_rotation(delta(a, b)))
}
fn slerp(a: Q, b: Q, t: f64) -> Q {
    let [x, y, z, w] = delta(a, b);
    let s = norm([x, y, z]);
    let theta = s.atan2(w) * t;
    let k = if s < 1e-14 { t } else { theta.sin() / s };
    unit(mul(a, [x * k, y * k, z * k, theta.cos()]))
}
fn sample(track: &Track, t: f64) -> Vec<f64> {
    let keys = &track.keys;
    let j = keys.partition_point(|k| k.time_s <= t);
    let a = &keys[j.saturating_sub(1)];
    if j == 0 || j == keys.len() || track.interpolation == Interpolation::Step || t == a.time_s {
        return a.value.clone();
    }
    let b = &keys[j];
    let f = (t - a.time_s) / (b.time_s - a.time_s);
    if track.channel == Channel::RotationXyzw {
        return slerp(rotation(&a.value), rotation(&b.value), f).to_vec();
    }
    a.value
        .iter()
        .zip(&b.value)
        .map(|(a, b)| a + (b - a) * f)
        .collect()
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Pose {
    pub translation_m: V,
    pub rotation_xyzw: Q,
}
struct Layout {
    parents: Vec<Option<usize>>,
    targets: Vec<usize>,
}
fn id(s: &str) -> bool {
    !s.trim().is_empty() && s.len() <= 256
}
fn valid(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite() && x.abs() <= 1e12)
}
fn validate(c: &Clip) -> Result<Layout, String> {
    validate_layout(c, false)
}
fn validate_layout(c: &Clip, allow_empty: bool) -> Result<Layout, String> {
    if c.joints.is_empty()
        || c.joints.len() > 256
        || (!allow_empty && c.tracks.is_empty())
        || c.tracks.len() > 256
        || c.tracks.iter().map(|t| t.keys.len()).sum::<usize>() > 1024
        || !c.duration_s.is_finite()
        || c.duration_s <= 0.
        || c.duration_s > 1e8
    {
        return Err("invalid clip size, time or work limit".into());
    }
    let mut names = BTreeMap::new();
    let mut parents = vec![];
    for (i, j) in c.joints.iter().enumerate() {
        let parent = j
            .parent
            .as_ref()
            .map(|p| {
                names
                    .get(p.as_str())
                    .copied()
                    .ok_or("missing or unordered parent")
            })
            .transpose()?;
        if !id(&j.id)
            || names.insert(j.id.as_str(), i).is_some()
            || !valid(&j.translation_m)
            || !valid(&j.rotation_xyzw)
            || (norm(j.rotation_xyzw) - 1.).abs() > 1e-6
            || j.inverse_bind.is_some_and(|m| m.iter().any(|v| !valid(v)))
        {
            return Err("invalid joint or rest transform".into());
        }
        parents.push(parent);
    }
    let mut used = BTreeSet::new();
    let mut ids = BTreeSet::new();
    let mut targets = vec![];
    for track in &c.tracks {
        if !id(&track.id)
            || !ids.insert(&track.id)
            || !used.insert((&track.joint_id, track.channel))
            || track.keys.is_empty()
        {
            return Err("missing or conflicting track".into());
        }
        targets.push(*names.get(track.joint_id.as_str()).ok_or("unknown joint")?);
        let mut seen = BTreeSet::new();
        let mut last = -1.;
        for k in &track.keys {
            let width = match track.channel {
                Channel::Scalar => 1,
                Channel::TranslationM => 3,
                Channel::RotationXyzw => 4,
            };
            if !id(&k.id)
                || !seen.insert(&k.id)
                || !k.time_s.is_finite()
                || k.time_s <= last
                || k.time_s < 0.
                || k.time_s > c.duration_s
                || k.value.len() != width
                || !valid(&k.value)
                || (width == 4 && (norm::<4>(k.value[..].try_into().unwrap()) - 1.).abs() > 1e-6)
            {
                return Err("invalid key, rotation, value width or time order".into());
            }
            last = k.time_s;
        }
    }
    Ok(Layout { parents, targets })
}
fn poses(c: &Clip, layout: &Layout, time: f64) -> Vec<Pose> {
    let mut output: Vec<_> = c
        .joints
        .iter()
        .map(|j| Pose {
            translation_m: j.translation_m,
            rotation_xyzw: unit(j.rotation_xyzw),
        })
        .collect();
    for (t, &i) in c.tracks.iter().zip(&layout.targets) {
        match t.channel {
            Channel::Scalar => {}
            Channel::TranslationM => output[i].translation_m = vector(&sample(t, time)),
            Channel::RotationXyzw => output[i].rotation_xyzw = rotation(&sample(t, time)),
        }
    }
    for (i, &parent) in layout.parents.iter().enumerate() {
        if let Some(p) = parent {
            let a = output[p];
            let [x, y, z] = output[i].translation_m;
            let rotated = mul(
                mul(a.rotation_xyzw, [x, y, z, 0.]),
                conjugate(a.rotation_xyzw),
            );
            output[i].translation_m = std::array::from_fn(|k| a.translation_m[k] + rotated[k]);
            output[i].rotation_xyzw = unit(mul(a.rotation_xyzw, output[i].rotation_xyzw));
        }
    }
    output
}
pub fn evaluate(c: &Clip, time_s: f64) -> Result<Vec<Pose>, String> {
    let layout = validate(c)?;
    if !(0.0..=c.duration_s).contains(&time_s) {
        return Err("time outside clip".into());
    }
    Ok(poses(c, &layout, time_s))
}

fn track_bound(source: &Track, trial: &Track) -> f64 {
    let mut error = 0_f64;
    let mut previous = None;
    for k in &source.keys {
        let result = sample(trial, k.time_s);
        match source.channel {
            Channel::Scalar => error = error.max((k.value[0] - result[0]).abs()),
            Channel::TranslationM => error = error.max(distance(vector(&k.value), vector(&result))),
            Channel::RotationXyzw => {
                let a = rotation(&k.value);
                let b = rotation(&result);
                error = error.max(angle(a, b));
                if let Some((u, v)) = previous {
                    // Two constant body angular velocities on this interval.
                    // Relative rotation travels at most the norm of their
                    // difference. Every interior time is within half an
                    // interval of an endpoint.
                    let travel = distance(log_rotation(delta(u, a)), log_rotation(delta(v, b)));
                    error = error.max(angle(u, v).max(angle(a, b)) + 0.5 * travel);
                }
                previous = Some((a, b));
            }
        }
    }
    error
}

fn propagate(c: &Clip, layout: &Layout, errors: &[f64]) -> Limits {
    let mut bound = Limits {
        scalar: 0.,
        local_m: 0.,
        local_deg: 0.,
        world_m: 0.,
        world_deg: 0.,
    };
    let mut radii: Vec<_> = c.joints.iter().map(|j| norm(j.translation_m)).collect();
    let mut local = vec![(0_f64, 0_f64); radii.len()];
    for ((track, &joint), &error) in c.tracks.iter().zip(&layout.targets).zip(errors) {
        match track.channel {
            Channel::Scalar => bound.scalar = bound.scalar.max(error),
            Channel::TranslationM => {
                local[joint].0 = error;
                radii[joint] = track
                    .keys
                    .iter()
                    .map(|k| norm(vector(&k.value)))
                    .fold(0., f64::max)
            }
            Channel::RotationXyzw => local[joint].1 = error,
        }
    }
    for (i, &parent) in layout.parents.iter().enumerate() {
        bound.local_m = bound.local_m.max(local[i].0);
        bound.local_deg = bound.local_deg.max(local[i].1.to_degrees());
        if let Some(p) = parent {
            let (d, a) = local[p];
            local[i].0 += d + 2. * (0.5 * a.min(std::f64::consts::PI)).sin() * radii[i];
            local[i].1 += a;
        }
        bound.world_m = bound.world_m.max(local[i].0);
        bound.world_deg = bound.world_deg.max(local[i].1.to_degrees());
    }
    bound
}
impl Limits {
    fn entries(self) -> [f64; 5] {
        [
            self.scalar,
            self.local_m,
            self.local_deg,
            self.world_m,
            self.world_deg,
        ]
    }
    fn within(self, limits: Self) -> bool {
        self.entries()
            .into_iter()
            .zip(limits.entries())
            .all(|(x, y)| x <= y)
    }
}

fn stats(mut values: Vec<f64>) -> [f64; 2] {
    values.sort_by(f64::total_cmp);
    [
        values[(values.len() * 95).div_ceil(100) - 1],
        *values.last().unwrap(),
    ]
}
fn bytes(c: &Clip) -> Result<usize, String> {
    serde_json::to_vec(c)
        .map(|v| v.len())
        .map_err(|e| e.to_string())
}

fn dense_time(knots: &[f64], subdivisions: usize, count: usize, i: usize, duration_s: f64) -> f64 {
    if i + 1 == count {
        duration_s
    } else {
        let index = i / subdivisions;
        let f = (i % subdivisions) as f64 / subdivisions as f64;
        knots[index] + f * (knots[index + 1] - knots[index])
    }
}

fn dense_interval_within(r: &Request, trial: &Clip, layout: &Layout, times: &[f64]) -> bool {
    for &time in times {
        for (a, b) in poses(&r.clip, layout, time)
            .into_iter()
            .zip(poses(trial, layout, time))
        {
            if distance(a.translation_m, b.translation_m) > r.limits.world_m
                || angle(a.rotation_xyzw, b.rotation_xyzw).to_degrees() > r.limits.world_deg
            {
                return false;
            }
        }
    }
    true
}

fn sample_times(c: &Clip, subdivisions: usize) -> Result<Vec<f64>, String> {
    let mut knots = vec![0., c.duration_s];
    knots.extend(
        c.tracks
            .iter()
            .flat_map(|t| t.keys.iter().map(|key| key.time_s)),
    );
    knots.sort_by(f64::total_cmp);
    knots.dedup();
    let count = (knots.len() - 1) * subdivisions + 1;
    if count * c.joints.len() > 1_000_000 {
        return Err("dense pose budget exceeded".into());
    }
    Ok((0..count)
        .map(|i| dense_time(&knots, subdivisions, count, i, c.duration_s))
        .collect())
}

fn local_difference(track: &Track, trial: &Track, time: f64) -> f64 {
    let a = sample(track, time);
    let b = sample(trial, time);
    match track.channel {
        Channel::TranslationM => distance(vector(&a), vector(&b)),
        Channel::RotationXyzw => angle(rotation(&a), rotation(&b)),
        Channel::Scalar => (a[0] - b[0]).abs(),
    }
}

fn pose_errors(c: &Clip, trial: &Clip, layout: &Layout, times: &[f64]) -> ([f64; 2], [f64; 2]) {
    let capacity = times.len() * c.joints.len();
    let mut pos = Vec::with_capacity(capacity);
    let mut ang = Vec::with_capacity(capacity);
    for &t in times {
        for (a, b) in poses(c, layout, t).into_iter().zip(poses(trial, layout, t)) {
            pos.push(distance(a.translation_m, b.translation_m));
            ang.push(angle(a.rotation_xyzw, b.rotation_xyzw).to_degrees());
        }
    }
    (stats(pos), stats(ang))
}

pub fn reduce(r: Request) -> Result<Report, String> {
    let c = &r.clip;
    let layout = validate(c)?;
    if r.schema_version != 1
        || !id(&r.revision)
        || !(2..=64).contains(&r.subdivisions)
        || r.limits.entries().iter().any(|x| !x.is_finite() || *x < 0.)
    {
        return Err("invalid schema, revision or limits".into());
    }
    let times = sample_times(c, r.subdivisions)?;
    let mut work = 4_000_000usize;
    let mut reason = "completed_greedy_pass";
    let mut out = c.clone();
    let mut removed_keys = BTreeMap::new();
    let mut rejected_removals = Vec::new();
    let mut errors = vec![0.; c.tracks.len()];
    let mut input_keys = 0;
    let mut output_keys = 0;
    for (k, source) in c.tracks.iter().enumerate() {
        input_keys += source.keys.len();
        let mut removed = vec![];
        let mut j = 1;
        while j + 1 < out.tracks[k].keys.len() {
            let t = &mut out.tracks[k];
            if t.keys[j].protected
                || (t.interpolation == Interpolation::Step
                    && t.keys[j - 1].value != t.keys[j].value)
            {
                j += 1;
                continue;
            }
            // Only the interval between the two surviving neighbors changes.
            // Retain the previous bound everywhere else, including across tracks.
            let begin = times.partition_point(|&time| time <= t.keys[j - 1].time_s);
            let end = times.partition_point(|&time| time < t.keys[j + 1].time_s);
            let Some(remaining) =
                work.checked_sub((end - begin) * (1 + c.joints.len() + c.tracks.len()))
            else {
                reason = "dense_trial_budget";
                break;
            };
            work = remaining;
            let dropped = t.keys.remove(j);
            let previous = errors[k];
            let mut witness_time_s = dropped.time_s;
            let mut observed = local_difference(source, t, witness_time_s);
            for &time in &times[begin..end] {
                let value = local_difference(source, t, time);
                if value > observed {
                    observed = value;
                    witness_time_s = time;
                }
            }
            errors[k] = track_bound(source, t).max(observed).max(previous);
            let trial_bounds = propagate(c, &layout, &errors);
            if trial_bounds.within(r.limits)
                && dense_interval_within(&r, &out, &layout, &times[begin..end])
            {
                removed.push(dropped.id)
            } else {
                let (unit, sampled_local_error) = match source.channel {
                    Channel::TranslationM => ("meters", observed),
                    Channel::RotationXyzw => ("degrees", observed.to_degrees()),
                    Channel::Scalar => ("unitless", observed),
                };
                rejected_removals.push(RejectedRemoval {
                    track_id: source.id.clone(),
                    key_id: dropped.id.clone(),
                    witness_time_s,
                    sampled_local_error,
                    unit,
                    trial_bounds,
                });
                errors[k] = previous;
                out.tracks[k].keys.insert(j, dropped);
                j += 1
            }
        }
        output_keys += out.tracks[k].keys.len();
        removed_keys.insert(source.id.clone(), removed);
    }
    let (mut p, mut a) = pose_errors(c, &out, &layout, &times);
    if p[1] > r.limits.world_m || a[1] > r.limits.world_deg {
        // Floating-point hierarchy evaluation can round differently from the
        // analytic propagation. Never weaken the limit or discard valid input.
        out = c.clone();
        removed_keys.values_mut().for_each(Vec::clear);
        output_keys = input_keys;
        errors.fill(0.);
        p = [0., 0.];
        a = [0., 0.];
        reason = "restored_for_world_precision";
    }
    let mut upper_bounds = propagate(c, &layout, &errors);
    upper_bounds.world_m = upper_bounds.world_m.max(p[1]);
    upper_bounds.world_deg = upper_bounds.world_deg.max(a[1]);
    Ok(Report {
        schema_version: 1,
        revision: r.revision,
        input_keys,
        output_keys,
        input_bytes: bytes(c)?,
        output_bytes: bytes(&out)?,
        removed_keys,
        rejected_removals,
        world_m_p95_max: p,
        world_deg_p95_max: a,
        limits: r.limits,
        upper_bounds,
        sample_count: times.len(),
        stop_reason: reason,
        clip: out,
    })
}
