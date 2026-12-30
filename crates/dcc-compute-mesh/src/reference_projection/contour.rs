//! Bidirectional sampled silhouette distances in image coordinates.
use super::*;
use std::collections::BTreeMap;
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContourReport {
    pub candidate_to_reference: Direction,
    pub reference_to_candidate: Direction,
    pub visible: Vec<FaceIdentity>,
    pub visible_face_index: Vec<Option<usize>>,
    pub depth: Vec<Option<f64>>,
    pub discrepancy: Vec<Option<i8>>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceIdentity {
    pub object_id: String,
    pub face_id: String,
    pub component_id: Option<String>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Direction {
    pub source_count: usize,
    pub target_count: usize,
    pub mean_px: Option<f64>,
    pub p95_px: Option<f64>,
    pub max_px: Option<f64>,
    /// Row-major image values on the measured source contour only.
    pub pixels: Vec<Option<f64>>,
}
pub(crate) fn boundary(mask: &[bool], hidden: &[bool], width: usize) -> Vec<usize> {
    let h = mask.len() / width;
    (0..mask.len())
        .filter(|&i| {
            if !mask[i] || hidden[i] {
                return false;
            }
            let x = i % width;
            let y = i / width;
            // The frame boundary and boundaries made by masks are not object contours.
            let mut exposed = false;
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let Some(u) = x.checked_add_signed(dx).filter(|&n| n < width) else {
                    continue;
                };
                let Some(v) = y.checked_add_signed(dy).filter(|&n| n < h) else {
                    continue;
                };
                let j = v * width + u;
                if hidden[j] {
                    return false;
                }
                exposed |= !mask[j];
            }
            exposed
        })
        .collect()
}
fn measure(src: &[usize], dst: &[usize], width: usize, n: usize) -> Direction {
    let mut pixels = vec![None; n];
    let mut distances = vec![];
    if !dst.is_empty() {
        for &a in src {
            let minimum = dst
                .iter()
                .map(|&b| {
                    let dx = (a % width).abs_diff(b % width) as u64;
                    let dy = (a / width).abs_diff(b / width) as u64;
                    dx * dx + dy * dy
                })
                .min()
                .unwrap();
            let d = (minimum as f64).sqrt();
            distances.push(d);
            pixels[a] = Some(d);
        }
    }
    distances.sort_by(f64::total_cmp);
    let count = distances.len();
    let mean_px = (count != 0).then(|| distances.iter().sum::<f64>() / count as f64);
    let p95_px = (count != 0).then(|| distances[(count * 95).div_ceil(100) - 1]);
    Direction {
        source_count: src.len(),
        target_count: dst.len(),
        mean_px,
        p95_px,
        max_px: distances.last().copied(),
        pixels,
    }
}

pub(super) fn evaluate(
    input: &ReferenceProjectionInput,
    mask: &[bool],
    hidden: &[bool],
    face: &[Option<&str>],
    depth: &[f64],
) -> Result<ContourReport, String> {
    let width = input.image_width as usize;
    let candidate: Vec<_> = face.iter().map(Option::is_some).collect();
    let a = boundary(&candidate, hidden, width);
    let b = boundary(mask, hidden, width);
    if a.len().saturating_mul(b.len()) > 8_000_000 {
        return Err("contour comparison work limit".into());
    }
    let owners: BTreeSet<_> = face
        .iter()
        .enumerate()
        .filter_map(|(i, id)| if hidden[i] { None } else { *id })
        .collect();
    let mut lookup = BTreeMap::new();
    let mut visible = vec![];
    for f in &input.candidate_faces {
        if owners.contains(f.face_id.as_str()) {
            lookup.insert(f.face_id.as_str(), visible.len());
            visible.push(FaceIdentity {
                object_id: f.object_id.clone(),
                face_id: f.face_id.clone(),
                component_id: f.component_id.clone(),
            })
        }
    }
    let visible_face_index = face
        .iter()
        .enumerate()
        .map(|(i, id)| {
            if hidden[i] {
                None
            } else {
                id.map(|s| lookup[s])
            }
        })
        .collect();
    let depths = depth
        .iter()
        .enumerate()
        .map(|(i, d)| (!hidden[i] && d.is_finite()).then_some(*d))
        .collect();
    let discrepancy = (0..mask.len())
        .map(|i| (!hidden[i]).then_some(i8::from(candidate[i]) - i8::from(mask[i])))
        .collect();
    Ok(ContourReport {
        visible,
        visible_face_index,
        depth: depths,
        discrepancy,
        candidate_to_reference: measure(&a, &b, width, mask.len()),
        reference_to_candidate: measure(&b, &a, width, mask.len()),
    })
}
