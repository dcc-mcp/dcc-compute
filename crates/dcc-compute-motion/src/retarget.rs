//! Rest-relative transfer for explicitly mapped rigid skeletons.
//! Arbitrary drivers, scale tracks and constraints must be baked by the host.

use super::{
    conjugate, delta, distance, id, mul, norm, poses, rotation, slerp, unit, valid, validate,
    validate_layout, vector, Channel, Clip, Layout, Pose, Track, Q, V,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Link {
    pub source: String,
    pub target: String,
    /// Zero establishes parent correspondence without editing that joint.
    pub weight: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub source_revision: String,
    pub target_revision: String,
    pub unit: String,
    pub timebase: String,
    pub handedness: String,
    pub source_up: String,
    pub target_up: String,
    pub source_to_target_xyzw: Q,
    pub root_translation_scale: f64,
    pub links: Vec<Link>,
    pub source: Clip,
    /// The target may have an empty track list or an existing editable layer.
    pub target: Clip,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub unit: String,
    pub timebase: String,
    pub handedness: String,
    pub schema_version: u32,
    pub revision: String,
    pub source_revision: String,
    pub target_revision: String,
    pub source_up: String,
    pub target_up: String,
    pub source_to_target_xyzw: Q,
    pub root_translation_scale: f64,
    pub links: Vec<Link>,
    pub clip: Clip,
    pub unmapped_source: Vec<String>,
    pub unmapped_target: Vec<String>,
    pub applied_tracks: Vec<String>,
}

fn rotate(q: Q, [x, y, z]: V) -> V {
    let [a, b, c, _] = mul(mul(q, [x, y, z, 0.]), conjugate(q));
    [a, b, c]
}

fn axis(name: &str) -> Result<V, String> {
    match name {
        "y" => Ok([0., 1., 0.]),
        "z" => Ok([0., 0., 1.]),
        _ => Err("expected an explicit y or z up axis".into()),
    }
}

fn rest(clip: &Clip, layout: &Layout) -> Result<Vec<Pose>, String> {
    let bind = Clip {
        joints: clip.joints.clone(),
        tracks: Vec::new(),
        duration_s: clip.duration_s,
    };
    let world = poses(&bind, layout, 0.);
    for (joint, pose) in bind.joints.iter().zip(&world) {
        if let Some(inv) = joint.inverse_bind {
            // Row-major inverse of the rigid joint world matrix. Check each
            // column of world * inverse_bind against the identity matrix.
            for (col, &w) in inv[3].iter().enumerate() {
                let v = rotate(pose.rotation_xyzw, [inv[0][col], inv[1][col], inv[2][col]]);
                let column = v
                    .iter()
                    .zip(pose.translation_m)
                    .map(|(axis, offset)| axis + offset * w)
                    .chain([w]);
                for (row, value) in column.enumerate() {
                    let expected = if row == col { 1. } else { 0. };
                    if (value - expected).abs() > 1e-6 {
                        return Err("inverse bind disagrees with rest hierarchy".into());
                    }
                }
            }
        }
    }
    Ok(world)
}

fn mapping(
    r: &Request,
    source: &Layout,
    target: &Layout,
) -> Result<BTreeMap<usize, (usize, f64)>, String> {
    let mut links = BTreeMap::new();
    let mut used = BTreeSet::new();
    for link in &r.links {
        let a = r
            .source
            .joints
            .iter()
            .position(|j| j.id == link.source)
            .ok_or("unknown source joint")?;
        let b = r
            .target
            .joints
            .iter()
            .position(|j| j.id == link.target)
            .ok_or("unknown target joint")?;
        if !(0.0..=1.0).contains(&link.weight)
            || links.insert(a, (b, link.weight)).is_some()
            || !used.insert(b)
        {
            return Err("ambiguous joint mapping or invalid weight".into());
        }
    }
    for (&src, &(dst, _)) in &links {
        let parent = source.parents[src]
            .map(|p| {
                links
                    .get(&p)
                    .map(|pair| pair.0)
                    .ok_or("missing ancestor mapping")
            })
            .transpose()?;
        if parent != target.parents[dst] {
            return Err("incompatible mapped hierarchy".into());
        }
    }
    Ok(links)
}

fn basis(a: &Pose, b: &Pose, conversion: Q) -> Q {
    unit(mul(
        conjugate(b.rotation_xyzw),
        mul(conversion, a.rotation_xyzw),
    ))
}

struct Frames<'a> {
    request: &'a Request,
    src: &'a [Pose],
    dst: &'a [Pose],
    source_layout: &'a Layout,
    target_layout: &'a Layout,
}

impl Frames<'_> {
    fn convert(
        &self,
        source: &Track,
        src: usize,
        dst: usize,
        weight: f64,
        prior: Option<&Track>,
    ) -> Result<Track, String> {
        let r = self.request;
        let a = &r.source.joints[src];
        let b = &r.target.joints[dst];
        let world = unit(r.source_to_target_xyzw);
        let local = basis(&self.src[src], &self.dst[dst], world);
        let (parent, scale) = match (
            self.source_layout.parents[src],
            self.target_layout.parents[dst],
        ) {
            (Some(i), Some(j)) => {
                let from = norm(a.translation_m);
                let to = norm(b.translation_m);
                if source.channel == Channel::TranslationM && (from <= 1e-12 || to <= 1e-12) {
                    return Err("cannot scale translations on zero-length bones".into());
                }
                (
                    basis(&self.src[i], &self.dst[j], world),
                    if from > 0. { to / from } else { 1. },
                )
            }
            (None, None) => (world, r.root_translation_scale),
            _ => return Err("incompatible parents".into()),
        };
        if let Some(base) = prior {
            if source.interpolation != base.interpolation
                || source.keys.len() != base.keys.len()
                || source
                    .keys
                    .iter()
                    .zip(&base.keys)
                    .any(|(x, y)| x.time_s != y.time_s || y.protected)
            {
                return Err("incompatible key grid or protected target channel".into());
            }
        }
        let mut out = prior.unwrap_or(source).clone();
        out.joint_id = b.id.clone();
        for (index, key) in out.keys.iter_mut().enumerate() {
            let old = prior.map(|base| &base.keys[index].value);
            let k = &source.keys[index];
            key.protected |= k.protected;
            key.value = match source.channel {
                Channel::RotationXyzw => {
                    let change = delta(unit(a.rotation_xyzw), rotation(&k.value));
                    let rotated = unit(mul(
                        unit(b.rotation_xyzw),
                        mul(mul(local, change), conjugate(local)),
                    ));
                    let base = old.map_or_else(|| unit(b.rotation_xyzw), |v| rotation(v));
                    slerp(base, rotated, weight).to_vec()
                }
                Channel::TranslationM => {
                    let offset = rotate(
                        parent,
                        std::array::from_fn(|i| k.value[i] - a.translation_m[i]),
                    );
                    let base = old.map_or(b.translation_m, |v| vector(v));
                    let translated: V = std::array::from_fn(|i| {
                        base[i] + weight * (b.translation_m[i] + scale * offset[i] - base[i])
                    });
                    translated.to_vec()
                }
                Channel::Scalar => {
                    return Err("scalar channels require explicit semantic mapping".into())
                }
            };
        }
        Ok(out)
    }
}

/// Produce an editable target clip. The existing target tracks and bind frame
/// remain intact outside the explicit mask.
pub fn transfer(r: Request) -> Result<Report, String> {
    if r.schema_version != 1
        || !id(&r.revision)
        || !id(&r.source_revision)
        || !id(&r.target_revision)
        || r.handedness != "right"
        || r.unit != "meters"
        || r.timebase != "seconds"
        || r.source.duration_s != r.target.duration_s
        || r.links.is_empty()
        || r.links.len() > 256
        || !(0.0..=1e6).contains(&r.root_translation_scale)
        || !valid(&r.source_to_target_xyzw)
        || (norm(r.source_to_target_xyzw) - 1.).abs() > 1e-6
    {
        return Err("invalid retargeting convention, duration or revision".into());
    }
    if distance(
        rotate(unit(r.source_to_target_xyzw), axis(&r.source_up)?),
        axis(&r.target_up)?,
    ) > 1e-6
    {
        return Err("coordinate rotation disagrees with up axes".into());
    }
    let sl = validate(&r.source)?;
    let tl = validate_layout(&r.target, true)?;
    let links = mapping(&r, &sl, &tl)?;
    let src = rest(&r.source, &sl)?;
    let dst = rest(&r.target, &tl)?;
    let frames = Frames {
        request: &r,
        src: &src,
        dst: &dst,
        source_layout: &sl,
        target_layout: &tl,
    };
    let mut clip = r.target.clone();
    let mut applied = Vec::new();
    for (track, &i) in r.source.tracks.iter().zip(&sl.targets) {
        let Some(&(j, weight)) = links.get(&i) else {
            continue;
        };
        if weight == 0. {
            continue;
        }
        let old = clip
            .tracks
            .iter()
            .position(|t| t.joint_id == clip.joints[j].id && t.channel == track.channel);
        let converted = frames.convert(track, i, j, weight, old.map(|k| &clip.tracks[k]))?;
        applied.push(converted.id.clone());
        match old {
            Some(k) => clip.tracks[k] = converted,
            None => clip.tracks.push(converted),
        }
    }
    if applied.is_empty() {
        return Err("no animated channel in mask".into());
    }
    validate(&clip)?;
    let unmapped_source = r
        .source
        .joints
        .iter()
        .enumerate()
        .filter(|(i, _)| !links.contains_key(i))
        .map(|(_, j)| j.id.clone())
        .collect();
    let unmapped_target = clip
        .joints
        .iter()
        .enumerate()
        .filter(|(i, _)| !links.values().any(|(j, _)| i == j))
        .map(|(_, j)| j.id.clone())
        .collect();
    Ok(Report {
        unit: r.unit,
        timebase: r.timebase,
        handedness: r.handedness,
        schema_version: 1,
        revision: r.revision,
        source_revision: r.source_revision,
        target_revision: r.target_revision,
        source_up: r.source_up,
        target_up: r.target_up,
        source_to_target_xyzw: r.source_to_target_xyzw,
        root_translation_scale: r.root_translation_scale,
        links: r.links,
        clip,
        unmapped_source,
        unmapped_target,
        applied_tracks: applied,
    })
}
