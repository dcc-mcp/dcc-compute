//! Shared rigid bind, single-pose and weight representation for skin operations.
use crate::{
    finite, mul,
    skinning::{rigid, round_trip, Joint, Transform},
    topology::id,
    V,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const ROTATION_EPSILON: f64 = 1e-5;
const INVERSE_EPSILON_M: f64 = 1e-6;
use crate::skinning::Influence;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WeightedPoint {
    pub id: String,
    pub position: V,
    pub influences: Vec<Influence>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct JointPose {
    pub joint_id: String,
    pub world: Transform,
}

fn world_m(t: &mut Transform, scale: f64) -> Result<(), String> {
    for row in t.iter_mut() {
        row[3] *= scale;
    }
    if !rigid(t, ROTATION_EPSILON) {
        return Err("expected a finite proper rigid world transform".into());
    }
    Ok(())
}

pub(super) struct Skeleton {
    pub indices: BTreeMap<String, usize>,
    pub bind: Vec<Transform>,
    pub world: Vec<Transform>,
    pub inverse_error: f64,
}

pub(super) fn skeleton(
    joints: &mut [Joint],
    poses: Vec<JointPose>,
    scale: f64,
) -> Result<Skeleton, String> {
    let mut by_id = BTreeMap::new();
    for mut pose in poses {
        world_m(&mut pose.world, scale)?;
        if by_id.insert(pose.joint_id, pose.world).is_some() {
            return Err("duplicate posed joint".into());
        }
    }
    let mut indices = BTreeMap::new();
    let mut bind = Vec::with_capacity(joints.len());
    let mut world = Vec::with_capacity(joints.len());
    let mut inverse_error = 0_f64;
    for (i, j) in joints.iter_mut().enumerate() {
        if !id(&j.id)
            || (i == 0) != j.parent.is_none()
            || j.parent
                .as_ref()
                .is_some_and(|p| !indices.contains_key(p.as_str()))
            || indices.insert(j.id.clone(), i).is_some()
        {
            return Err("expected one root and unique parent-before-child joint IDs".into());
        }
        world_m(&mut j.bind, scale)?;
        world_m(&mut j.inverse_bind, scale)?;
        inverse_error = inverse_error
            .max(round_trip(&j.bind, &j.inverse_bind))
            .max(round_trip(&j.inverse_bind, &j.bind));
        if inverse_error > INVERSE_EPSILON_M {
            return Err("inconsistent inverse bind".into());
        }
        bind.push(j.bind);
        world.push(by_id.remove(&j.id).ok_or("missing posed joint")?);
    }
    Ok(Skeleton {
        indices,
        bind,
        world,
        inverse_error,
    })
}

pub(super) fn point_m(p: V, scale: f64) -> Result<V, String> {
    let q = mul(p, scale);
    if !finite(q) || q.iter().any(|v| v.abs() > 1e6) {
        return Err("expected a bounded finite vertex position".into());
    }
    Ok(q)
}
