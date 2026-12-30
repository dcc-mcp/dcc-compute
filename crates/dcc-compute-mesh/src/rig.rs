//! Skeleton containment, binding and read-only analysis of existing skins.
pub mod clearance;
pub mod fit;
pub mod shell;
mod snapshot;
pub mod verify;
use crate::{
    dot, edit, finite, len, mul, point_seg, sub,
    topology::{id, Topology},
    Object, Unit, V,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Joint {
    pub id: String,
    pub parent: Option<String>,
    pub position: V,
}
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub object: Object,
    pub joints: Vec<Joint>,
    pub tolerance_m: f64,
    pub iterations: usize,
    #[serde(default)]
    pub anchors: BTreeMap<String, String>,
}
#[derive(Debug, Serialize)]
pub struct Bone {
    pub joint_id: String,
    pub parent_id: String,
    pub minimum_plane_clearance_m: f64,
    pub strictly_inside: bool,
}
#[derive(Debug, Serialize)]
pub struct Row {
    pub vertex_id: String,
    pub distance: Vec<f64>,
    pub diffused: Vec<f64>,
    pub anchored: bool,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub unit: Unit,
    pub object_id: String,
    pub tolerance_m: f64,
    pub iterations: usize,
    pub joints: Vec<Joint>,
    pub status: &'static str,
    pub bones: Vec<Bone>,
    pub weights: Vec<Row>,
    pub max_last_delta: Option<f64>,
}
fn normalize(row: &mut [f64]) -> Result<(), String> {
    let sum = row.iter().sum::<f64>();
    if !(sum > 0. && sum.is_finite()) {
        return Err("invalid weight normalization".into());
    }
    for v in row {
        *v /= sum
    }
    Ok(())
}
fn hierarchy(joints: &[Joint]) -> Result<Vec<Option<usize>>, String> {
    let mut ids = BTreeMap::new();
    for (i, j) in joints.iter().enumerate() {
        if !id(&j.id)
            || ids.insert(j.id.as_str(), i).is_some()
            || !finite(j.position)
            || j.position.iter().any(|x| x.abs() > 1e20)
        {
            return Err("invalid joint identity or position".into());
        }
    }
    let parents = joints
        .iter()
        .map(|j| {
            j.parent
                .as_ref()
                .map(|s| ids.get(s.as_str()).copied().ok_or("unknown parent"))
                .transpose()
        })
        .collect::<Result<Vec<_>, _>>()?;
    if parents.iter().filter(|p| p.is_none()).count() != 1 {
        return Err("exactly one root required".into());
    }
    for i in 0..parents.len() {
        let mut seen = BTreeSet::new();
        let mut p = Some(i);
        while let Some(v) = p {
            if !seen.insert(v) {
                return Err("cyclic ancestry".into());
            }
            p = parents[v]
        }
    }
    Ok(parents)
}

struct Prepared {
    mesh: Topology,
    joints: Vec<V>,
    parents: Vec<Option<usize>>,
    links: Vec<Vec<usize>>,
    pinned: BTreeMap<usize, usize>,
}

fn prepare(r: &Request) -> Result<Prepared, String> {
    let n = r.object.vertices.len();
    let k = r.joints.len();
    if r.schema_version != 1
        || !id(&r.revision)
        || r.tolerance_m < 1e-12
        || !r.tolerance_m.is_finite()
        || !(2..=128).contains(&k)
        || !(1..=64).contains(&r.iterations)
        || n > 2048
        || r.object.faces.len() > 4096
        || n * k * r.iterations > 2_000_000
    {
        return Err("invalid rig schema, tolerance or work budget".into());
    }
    let parents = hierarchy(&r.joints)?;
    let mesh = Topology::new(&r.object, r.unit)?;
    let mut pinned = BTreeMap::new();
    for (vertex, joint) in &r.anchors {
        let index = r
            .joints
            .iter()
            .position(|j| &j.id == joint)
            .ok_or("unknown anchor joint")?;
        pinned.insert(mesh.index(vertex)?, index);
    }
    let mut links = vec![vec![]; n];
    for &(a, b) in mesh.edges.keys() {
        links[a].push(b);
        links[b].push(a)
    }
    let joints = r
        .joints
        .iter()
        .map(|j| mul(j.position, r.unit.scale()))
        .collect::<Vec<_>>();

    Ok(Prepared {
        mesh,
        joints,
        parents,
        links,
        pinned,
    })
}

impl Prepared {
    fn unsupported(&self, faces: usize) -> Option<&'static str> {
        let n = self.mesh.points.len();
        if self.mesh.edges.values().any(|f| f.len() != 2) {
            return Some("unsupported_open_shell");
        }
        let mut stack = vec![0usize];
        let mut seen = BTreeSet::new();
        while let Some(i) = stack.pop() {
            if seen.insert(i) {
                stack.extend(self.links[i].iter().copied())
            }
        }
        // Require one consistently wound topological sphere for either containment method.
        if seen.len() != n || n + faces != self.mesh.edges.len() + 2 {
            return Some("unsupported_topology");
        }

        None
    }

    fn weights(&self, r: &Request) -> Result<(Vec<Row>, f64), String> {
        let Self {
            mesh,
            joints,
            parents,
            links,
            pinned,
        } = self;
        let n = mesh.points.len();
        let k = joints.len();
        // Each non-root joint owns its incoming bone. The root is a point.
        let mut rows = Vec::with_capacity(n);
        for (i, &v) in mesh.points.iter().enumerate() {
            let mut weights = vec![0.; k];
            if let Some(&j) = pinned.get(&i) {
                weights[j] = 1.
            } else {
                for (j, w) in weights.iter_mut().enumerate() {
                    let d = point_seg(v, joints[j], joints[parents[j].unwrap_or(j)]);
                    *w = 1. / d.max(r.tolerance_m).powi(2);
                }
                normalize(&mut weights)?
            }
            rows.push(Row {
                vertex_id: r.object.vertices[i].id.clone(),
                anchored: pinned.contains_key(&i),
                distance: weights.clone(),
                diffused: weights,
            })
        }
        let mut next = vec![vec![0.; k]; n];
        let mut delta = 0.;
        for _ in 0..r.iterations {
            delta = 0_f64;
            for (i, row) in rows.iter().enumerate() {
                if row.anchored {
                    continue;
                }
                for (j, w) in next[i].iter_mut().enumerate() {
                    let avg = links[i].iter().map(|&v| rows[v].diffused[j]).sum::<f64>()
                        / links[i].len() as f64;
                    *w = 0.25 * row.distance[j] + 0.75 * avg;
                }
                normalize(&mut next[i])?;
                for (a, b) in next[i].iter().zip(&row.diffused) {
                    delta = delta.max((a - b).abs())
                }
            }
            for (row, new) in rows.iter_mut().zip(&mut next) {
                if !row.anchored {
                    std::mem::swap(&mut row.diffused, new)
                }
            }
        }

        Ok((rows, delta))
    }
}

pub fn bind(r: Request) -> Result<Report, String> {
    let setup = prepare(&r)?;
    let mesh = &setup.mesh;
    let joints = &setup.joints;
    let parents = &setup.parents;
    let k = joints.len();
    let mut report = Report {
        schema_version: 1,
        revision: r.revision.clone(),
        unit: r.unit,
        object_id: r.object.id.clone(),
        joints: r.joints.clone(),
        tolerance_m: r.tolerance_m,
        iterations: r.iterations,
        status: "unsupported_open_shell",
        bones: vec![],
        weights: vec![],
        max_last_delta: None,
    };

    if let Some(reason) = setup.unsupported(r.object.faces.len()) {
        report.status = reason;
        return Ok(report);
    }
    let mut clearance = vec![f64::INFINITY; k];
    let mut orientation = None;
    for f in &r.object.faces {
        let tri = f.vertices.map(|v| mesh.points[v]);
        let raw = edit::normal(tri);
        let normal = mul(raw, 1. / len(raw));
        let plane = |p| dot(normal, sub(p, tri[0]));
        let (mut lo, mut hi) = (0_f64, 0_f64);
        for &p in &mesh.points {
            let d = plane(p);
            lo = lo.min(d);
            hi = hi.max(d)
        }
        let sign = if hi <= r.tolerance_m && lo < -r.tolerance_m {
            1.
        } else if lo >= -r.tolerance_m && hi > r.tolerance_m {
            -1.
        } else {
            report.status = "unsupported_nonconvex_or_flat";
            return Ok(report);
        };
        if *orientation.get_or_insert(sign) != sign {
            report.status = "unsupported_winding";
            return Ok(report);
        }
        for (d, p) in clearance.iter_mut().zip(joints) {
            *d = d.min(-sign * plane(*p))
        }
    }
    for (i, parent) in parents.iter().enumerate() {
        if let Some(j) = *parent {
            if len(sub(joints[j], joints[i])) <= r.tolerance_m {
                return Err("collapsed bone".into());
            }
            let c = clearance[i].min(clearance[j]);
            report.bones.push(Bone {
                joint_id: report.joints[i].id.clone(),
                parent_id: report.joints[j].id.clone(),
                minimum_plane_clearance_m: c,
                strictly_inside: c > r.tolerance_m,
            });
        }
    }
    if report.bones.iter().any(|b| !b.strictly_inside) {
        report.status = "outside_or_boundary";
        return Ok(report);
    }

    let (rows, delta) = setup.weights(&r)?;
    report.status = "inside_convex_reference";
    report.max_last_delta = Some(delta);
    report.weights = rows;
    Ok(report)
}
