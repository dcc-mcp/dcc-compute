//! Read-only channel transfer on top of the existing surface index.
//! A proposal is atomic. Locks, missing attributes and ties produce no values.
use crate::{
    correspondence::{
        correspond, interpolate, CorrespondenceFace, CorrespondenceQuery, CorrespondenceRequest,
        CorrespondenceResult,
    },
    skinning::{weights, Influence},
    topology::id,
    Unit, V,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SkinLayer {
    pub skeleton_id: String,
    pub joint_ids: Vec<String>,
    pub max_influences: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Channels {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uv_set_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_color_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skin: Option<SkinLayer>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Face {
    pub source: CorrespondenceFace,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub linear_base_color: Option<[V; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub influences: Option<[Vec<Influence>; 3]>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub tolerance_m: f64,
    pub channels: Channels,
    pub faces: Vec<Face>,
    pub queries: Vec<CorrespondenceQuery>,
    pub protected_query_ids: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Proposal {
    pub uv: Option<[f64; 2]>,
    pub linear_base_color: Option<V>,
    pub influences: Option<Vec<Influence>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Row {
    pub hit: CorrespondenceResult,
    pub status: &'static str,
    pub proposal: Option<Proposal>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub tolerance_m: f64,
    pub channels: Channels,
    pub indexed_faces: usize,
    pub skipped_degenerate_faces: usize,
    pub max_input_weight_sum_error: f64,
    pub proposed: usize,
    pub rows: Vec<Row>,
}

type CornerWeights = BTreeMap<usize, [f64; 3]>;

struct Fields {
    color: Option<[V; 3]>,
    skin: Option<CornerWeights>,
}

impl Channels {
    fn validate(&self) -> Result<BTreeMap<String, usize>, String> {
        if self.uv_set_id.is_none() && self.base_color_id.is_none() && self.skin.is_none()
            || self.uv_set_id.as_ref().is_some_and(|s| !id(s))
            || self.base_color_id.as_ref().is_some_and(|s| !id(s))
        {
            return Err("expected explicit named channels".into());
        }
        let mut joints = BTreeMap::new();
        if let Some(spec) = &self.skin {
            if !id(&spec.skeleton_id)
                || !(1..=256).contains(&spec.joint_ids.len())
                || !(1..=8).contains(&spec.max_influences)
            {
                return Err("invalid skeleton or influence budget".into());
            }
            for (i, name) in spec.joint_ids.iter().enumerate() {
                if !id(name) || joints.insert(name.clone(), i).is_some() {
                    return Err("missing or repeated joint identity".into());
                }
            }
        }
        Ok(joints)
    }

    fn prepare(
        &self,
        face: &Face,
        joints: &BTreeMap<String, usize>,
        max_error: &mut f64,
    ) -> Result<Fields, String> {
        if let Some(rgb) = face.linear_base_color {
            if self.base_color_id.is_none()
                || face.source.material_id.as_deref().is_none_or(|s| !id(s))
                || rgb.iter().flatten().any(|c| !(0.0..=1.).contains(c))
            {
                return Err("expected named material and linear base color in [0,1]".into());
            }
        }
        let mut skin = None;
        if let Some(corners) = &face.influences {
            if self.skin.is_none() {
                return Err("weights require a named skeleton".into());
            }
            let mut table = CornerWeights::new();
            for (i, row) in corners.iter().enumerate() {
                for (joint, value) in weights(row, joints, max_error)? {
                    table.entry(joint).or_default()[i] = value;
                }
            }
            skin = Some(table);
        }
        Ok(Fields {
            color: face.linear_base_color,
            skin,
        })
    }
}

fn skin_at(
    hit: &CorrespondenceResult,
    spec: &SkinLayer,
    corners: &CornerWeights,
) -> Result<Vec<Influence>, String> {
    let mut out = Vec::new();
    for (&index, row) in corners {
        let [v] = interpolate(hit, row.map(|w| [w]))?;
        if v > 0. {
            out.push(Influence {
                joint_id: spec.joint_ids[index].clone(),
                weight: v,
            });
        }
    }
    let sum: f64 = out.iter().map(|i| i.weight).sum();
    if (sum - 1.).abs() > 1e-9 {
        return Err("invalid interpolated weight sum".into());
    }
    for i in &mut out {
        i.weight /= sum;
    }
    Ok(out)
}

fn propose(
    mut hit: CorrespondenceResult,
    fields: &BTreeMap<(String, String), Fields>,
    channels: &Channels,
    locked: bool,
) -> Result<Row, String> {
    let uv = hit.interpolated_uv.take();
    let skip = |hit, status| {
        Ok(Row {
            hit,
            status,
            proposal: None,
        })
    };
    if locked {
        return skip(hit, "protected");
    }
    if hit.status != "matched" {
        let status = hit.status;
        return skip(hit, status);
    }
    let identity = hit
        .object_id
        .clone()
        .zip(hit.face_id.clone())
        .ok_or("missing surface identity")?;
    let fields = fields.get(&identity).ok_or("missing source face")?;
    if (channels.uv_set_id.is_some() && uv.is_none())
        || (channels.base_color_id.is_some() && fields.color.is_none())
        || (channels.skin.is_some() && fields.skin.is_none())
    {
        return skip(hit, "missing_channel");
    }
    let linear_base_color = fields
        .color
        .map(|c| interpolate(&hit, c))
        .transpose()?
        .map(|v| v.map(|x| x.clamp(0., 1.)));
    let influences = if let (Some(spec), Some(table)) = (&channels.skin, &fields.skin) {
        let row = skin_at(&hit, spec, table)?;
        if row.len() > spec.max_influences {
            return skip(hit, "influence_limit");
        }
        Some(row)
    } else {
        None
    };
    let uv = channels.uv_set_id.as_ref().and(uv);
    Ok(Row {
        hit,
        status: "proposed",
        proposal: Some(Proposal {
            uv,
            linear_base_color,
            influences,
        }),
    })
}

/// Preserve the input query order. Adapters decide which proposals to commit.
pub fn transfer(request: Request) -> Result<Report, String> {
    if !id(&request.revision)
        || request.faces.len() > 65_536
        || !(1..=16_384).contains(&request.queries.len())
        || request.protected_query_ids.len() > request.queries.len()
    {
        return Err("invalid transfer revision or work budget".into());
    }
    let joints = request.channels.validate()?;
    let mut fields = BTreeMap::new();
    let mut faces = Vec::with_capacity(request.faces.len());
    let mut max_input_weight_sum_error = 0.;
    for face in request.faces {
        let values = request
            .channels
            .prepare(&face, &joints, &mut max_input_weight_sum_error)?;
        let key = (face.source.object_id.clone(), face.source.face_id.clone());
        if !id(&key.0) || !id(&key.1) || fields.insert(key, values).is_some() {
            return Err("invalid or duplicate source face identity".into());
        }
        faces.push(face.source);
    }
    let ids: BTreeSet<_> = request.queries.iter().map(|q| q.id.as_str()).collect();
    let protected: BTreeSet<_> = request
        .protected_query_ids
        .iter()
        .map(String::as_str)
        .collect();
    if ids.iter().any(|s| !id(s))
        || ids.len() != request.queries.len()
        || protected.len() != request.protected_query_ids.len()
        || !protected.is_subset(&ids)
    {
        return Err("expected distinct destination IDs and known unique locks".into());
    }
    let result = correspond(CorrespondenceRequest {
        schema_version: request.schema_version,
        revision: request.revision,
        unit: request.unit,
        tolerance_m: request.tolerance_m,
        faces,
        queries: request.queries,
    })?;
    let mut rows = Vec::with_capacity(result.results.len());
    for hit in result.results {
        let locked = protected.contains(hit.id.as_str());
        rows.push(propose(hit, &fields, &request.channels, locked)?);
    }
    Ok(Report {
        schema_version: result.schema_version,
        revision: result.revision,
        unit: result.unit,
        tolerance_m: result.tolerance_m,
        channels: request.channels,
        indexed_faces: result.indexed_face_count,
        skipped_degenerate_faces: result.skipped_degenerate_faces,
        max_input_weight_sum_error,
        proposed: rows.iter().filter(|row| row.proposal.is_some()).count(),
        rows,
    })
}
