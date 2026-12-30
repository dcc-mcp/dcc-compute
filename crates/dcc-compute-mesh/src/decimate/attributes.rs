//! Opt-in preservation policies for the shared contraction loop.
use super::{morph, skin, surface};
use crate::{
    edit::{self, Materials},
    topology::Topology,
    Object, V,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Attributes {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub surface: Option<surface::Surface>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skin: Option<skin::Skin>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub morphs: Vec<morph::Morph>,
}

#[derive(Debug, Serialize)]
pub struct Quality {
    pub rest: edit::SampleStats,
    pub poses: Vec<skin::PoseError>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub morphs: Vec<morph::Error>,
    pub max_density_change: Option<f64>,
    pub max_normal_deg: Option<f64>,
}
#[derive(Debug, Serialize)]
pub struct AttributeReport {
    pub fields: Attributes,
    pub quality: Quality,
}

pub(super) fn digest(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(super) struct State {
    surface: Option<surface::Reference>,
    skin: Option<skin::Reference>,
    morphs: Vec<morph::Reference>,
    corners: BTreeMap<String, surface::Corner>,
    fields: Attributes,
    pub seams: Vec<bool>,
}

pub(super) struct Step<'a> {
    pub object: &'a Object,
    pub patch: &'a super::progressive::Patch,
    pub keep: &'a str,
    pub remove: &'a str,
    pub t: f64,
    pub ends: [usize; 2],
    pub point: V,
}

impl State {
    pub(super) fn guard_frames(
        &mut self,
        seq: &super::adaptive::Sequence,
        r: &super::Request,
    ) -> Result<(), String> {
        if let (Some(reference), Some(skin)) = (&mut self.skin, &self.fields.skin) {
            reference.guards = seq.guards(r, &skin.poses)?;
        }
        Ok(())
    }
    pub(super) fn surface(&self) -> Option<&surface::Surface> {
        self.fields.surface.as_ref()
    }
    pub(super) fn prepare(
        fields: Attributes,
        object: &Object,
        mesh: &Topology,
        materials: &Materials,
        locked: &mut BTreeSet<String>,
        request: &super::Request,
    ) -> Result<Self, String> {
        let limit = request.max_deviation_m;

        if (fields.surface.is_none() && fields.skin.is_none() && fields.morphs.is_empty())
            || limit.is_none()
        {
            return Err("attribute edits need fields and an explicit rest limit".into());
        }
        let mut discontinuities = BTreeSet::new();
        let surface = fields
            .surface
            .as_ref()
            .map(|s| s.prepare(object, mesh, materials, &mut discontinuities))
            .transpose()?;
        let skin = fields
            .skin
            .as_ref()
            .map(|s| s.prepare(object, mesh, locked, request))
            .transpose()?;
        let morphs = morph::prepare(
            &fields.morphs,
            object,
            mesh,
            locked,
            request.silhouette_weight > 0.,
        )?;
        let mut seams = vec![false; object.vertices.len()];
        if request.character.as_ref().is_some_and(|c| c.simplify_seams) {
            let mut boundary = vec![false; object.vertices.len()];
            for (&(a, b), adj) in &mesh.edges {
                if adj.len() == 1 {
                    boundary[a] = true;
                    boundary[b] = true;
                }
            }
            for id in discontinuities {
                let i = mesh.indices[&id];
                if boundary[i] || locked.contains(&id) {
                    locked.insert(id);
                } else {
                    seams[i] = true;
                }
            }
        } else {
            locked.extend(discontinuities);
        }
        let corners = fields
            .surface
            .as_ref()
            .map(|s| s.vertex_corners(object))
            .unwrap_or_default();
        Ok(Self {
            surface,
            skin,
            corners,
            fields,
            morphs,
            seams,
        })
    }
    pub(super) fn objective_points(&self) -> impl Iterator<Item = &[V]> {
        self.skin.iter().flat_map(skin::Reference::objective_points)
    }
    pub(super) fn peak_strain(&self, t: &Topology, a: usize, b: usize) -> f64 {
        self.skin.as_ref().map_or(0., |s| s.peak_strain(t, a, b))
    }
    pub(super) fn penalty(
        &self,
        o: &Object,
        ends: [usize; 2],
        point: V,
        t: f64,
        slot: Option<(usize, usize, usize)>,
    ) -> f64 {
        let [a, b] = ends.map(|i| o.vertices[i].id.as_str());
        let uv = self.fields.surface.as_ref().map_or(0., |s| {
            if let Some((i, x, y)) = slot {
                let c = &s.faces[&o.faces[i].id].corners;
                s.edge_penalty(&c[x], &c[y], t)
            } else {
                s.edge_penalty(&self.corners[a], &self.corners[b], t)
            }
        });
        let pose = self
            .skin
            .as_ref()
            .zip(self.fields.skin.as_ref())
            .map_or(0., |(ref_data, skin)| {
                ref_data.penalty(skin, ends, point, t)
            });
        let expression = self
            .fields
            .morphs
            .iter()
            .map(|m| m.penalty(a, b, t))
            .fold(0., f64::max);
        uv + pose + expression
    }
    /// Nothing is published until both independent field checks have passed.
    pub(super) fn apply(&mut self, step: &Step, work: &mut usize) -> Result<(), &'static str> {
        let surface = if let (Some(s), Some(r)) = (&self.fields.surface, &self.surface) {
            let merged = if step.patch.seam.is_some() {
                self.corners[step.keep].clone()
            } else if let Some(slots) = step.patch.anchor {
                let [first, second] =
                    slots.map(|(i, k)| &s.faces[&step.object.faces[i].id].corners[k]);
                if first != second {
                    return Err("tangent_frame_limit");
                }
                first.clone()
            } else {
                self.corners[step.keep].interpolate(&self.corners[step.remove], step.t)?
            };
            Some((merged.clone(), r.trial(s, step, &merged)?))
        } else {
            None
        };
        let mut staged = Vec::new();
        for (i, (r, s)) in self.morphs.iter().zip(&self.fields.morphs).enumerate() {
            if let Some(change) = r.trial(s, step, work)? {
                staged.push((i, change));
            }
        }
        if let (Some(s), Some(r)) = (&mut self.fields.skin, &mut self.skin) {
            r.apply(s, step, work)?;
        }
        for (i, trial) in staged {
            self.fields.morphs[i].commit(step, &mut self.morphs[i], trial);
        }
        if let (Some(s), Some((merged, updates))) = (&mut self.fields.surface, surface) {
            self.corners.remove(step.remove);
            if step.patch.anchor.is_none() && step.patch.seam.is_none() {
                self.corners.insert(step.keep.into(), merged);
            }
            for &i in &step.patch.old {
                s.faces.remove(&step.object.faces[i].id);
            }
            s.faces.extend(updates);
        }
        Ok(())
    }
    pub(super) fn finish(
        self,
        o: &Object,
        mesh: &Topology,
        rest: edit::SampleStats,
    ) -> Result<AttributeReport, String> {
        let mut quality = Quality {
            rest,
            poses: vec![],
            morphs: self
                .morphs
                .into_iter()
                .zip(&self.fields.morphs)
                .map(|(r, s)| r.finish(s, o, mesh))
                .collect::<Result<_, _>>()?,
            max_density_change: None,
            max_normal_deg: None,
        };
        if let (Some(s), Some(r)) = (&self.fields.surface, self.surface) {
            let (density, normal) = r.check(s, o, mesh)?;
            quality.max_density_change = Some(density);
            quality.max_normal_deg = Some(normal);
        }
        if let (Some(s), Some(r)) = (&self.fields.skin, self.skin) {
            quality.poses = r.finish(s, o, mesh)?;
        }
        Ok(AttributeReport {
            fields: self.fields,
            quality,
        })
    }
}
