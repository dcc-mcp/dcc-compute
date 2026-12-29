//! Opt-in preservation policies for the shared contraction loop.
use super::{skin, surface};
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
}

#[derive(Debug, Serialize)]
pub struct Quality {
    pub rest: edit::SampleStats,
    pub poses: Vec<skin::PoseError>,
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
    corners: BTreeMap<String, surface::Corner>,
    pub report: AttributeReport,
}

pub(super) struct Step<'a> {
    pub keep: &'a str,
    pub remove: &'a str,
    pub t: f64,
    pub object: &'a Object,
    pub topology: &'a Topology,
}

fn corners(fields: &Attributes, object: &Object) -> BTreeMap<String, surface::Corner> {
    fields
        .surface
        .as_ref()
        .map(|s| s.vertex_corners(object))
        .unwrap_or_default()
}

impl State {
    pub(super) fn prepare(
        fields: Attributes,
        object: &Object,
        mesh: &Topology,
        materials: &Materials,
        locked: &mut BTreeSet<String>,
        limit: Option<f64>,
    ) -> Result<Self, String> {
        if (fields.surface.is_none() && fields.skin.is_none())
            || limit.is_none()
            || object.vertices.len() > 512
            || object.faces.len() > 512
        {
            return Err("attribute edits need fields, an explicit rest limit and up to 512 vertices and faces".into());
        }
        let surface = fields
            .surface
            .as_ref()
            .map(|s| s.prepare(object, mesh, materials, locked))
            .transpose()?;
        let skin = fields
            .skin
            .as_ref()
            .map(|s| s.prepare(object, mesh, locked))
            .transpose()?;
        let quality = Quality {
            rest: edit::SampleStats::unchanged(object.faces.len()),
            max_density_change: surface.as_ref().map(|_| 0.),
            max_normal_deg: surface.as_ref().map(|_| 0.),
            poses: skin
                .as_ref()
                .zip(fields.skin.as_ref())
                .map(|(r, s)| r.initial(s))
                .unwrap_or_default(),
        };
        Ok(Self {
            surface,
            skin,
            corners: corners(&fields, object),
            report: AttributeReport { fields, quality },
        })
    }

    pub(super) fn penalty(&self, a: &str, b: &str, point: V, t: f64) -> f64 {
        let attrs = &self.report.fields;
        let uv = attrs.surface.as_ref().map_or(0., |s| {
            s.edge_penalty(&self.corners[a], &self.corners[b], t)
        });
        let pose = attrs
            .skin
            .as_ref()
            .map_or(0., |s| s.edge_penalty(a, b, point, t));
        uv + pose
    }

    /// Stage changed attributes and validate before committing any geometry.
    pub(super) fn trial(
        &self,
        step: &Step,
        rest: edit::SampleStats,
        work: &mut usize,
    ) -> Result<AttributeReport, &'static str> {
        let mut fields = self.report.fields.clone();
        let mut quality = Quality {
            rest,
            max_density_change: None,
            max_normal_deg: None,
            poses: Vec::new(),
        };
        if let Some((s, original)) = fields.surface.as_mut().zip(self.surface.as_ref()) {
            s.transfer(step, &self.corners[step.keep], &self.corners[step.remove])?;
            let (density, normal) = original.check(s, step.object, step.topology)?;
            quality.max_density_change = Some(density);
            quality.max_normal_deg = Some(normal);
        }
        if let Some((s, original)) = fields.skin.as_mut().zip(self.skin.as_ref()) {
            s.transfer(step)?;
            quality.poses = original.check(s, step.object, step.topology, work)?;
        }
        Ok(AttributeReport { fields, quality })
    }

    pub(super) fn commit(&mut self, next: AttributeReport, object: &Object) {
        self.corners = corners(&next.fields, object);
        self.report = next
    }
}
