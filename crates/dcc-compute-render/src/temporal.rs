//! Current-to-previous integer reprojection. Visibility and camera-space
//! correspondence are supplied by the frame producer, never inferred.
use super::{contains, dimensions, id, measure, Frame, Residual, Window};
use serde::{Deserialize, Serialize};
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub revision: String,
    pub color: Frame,
    pub depth_m: Vec<Option<f64>>,
    pub object_ids: Vec<Option<u32>>,
}
#[derive(Debug, Copy, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Visibility {
    Visible,
    Occluded,
    Unknown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mapping {
    /// Absolute previous pixel in display coordinates (X right, Y down).
    pub previous_xy: [i32; 2],
    pub expected_previous_depth_m: Option<f64>,
    pub visibility: Visibility,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub previous: Layer,
    pub current: Layer,
    pub mapping: Vec<Mapping>,
    pub convention: String,
    pub depth_tolerance_m: f64,
    pub threshold: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tile: Option<Window>,
}
#[derive(Debug, Copy, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Matched,
    Disoccluded,
    Unknown,
    Invalid,
    OutOfBounds,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub previous_id: String,
    pub current_id: String,
    pub previous_s: f64,
    pub current_s: f64,
    pub camera_id: String,
    pub projection: String,
    pub convention: String,
    pub depth_tolerance_m: f64,
    pub threshold: f64,
    pub tile: Window,
    pub status: Vec<Status>,
    pub object_ids: Vec<Option<u32>>,
    pub previous_xy: Vec<[i32; 2]>,
    pub matched: usize,
    pub disoccluded: usize,
    pub unknown: usize,
    pub invalid: usize,
    pub out_of_bounds: usize,
    pub residual: Residual,
}
impl Layer {
    fn valid_shape(&self) -> Result<usize, String> {
        let n = self.color.validate()?;
        if self.depth_m.len() != n || self.object_ids.len() != n {
            return Err("incomplete structured frame".into());
        }
        Ok(n)
    }
    fn valid(&self, i: usize) -> bool {
        self.color.valid[i] && self.object_ids[i].is_some_and(|id| id > 0) && depth(self.depth_m[i])
    }
}
fn depth(d: Option<f64>) -> bool {
    d.is_some_and(|x| x.is_finite() && x > 0.)
}
fn pixel(w: Window, [x, y]: [i32; 2]) -> Option<usize> {
    if x < w[0] || x >= w[2] || y < w[1] || y >= w[3] {
        return None;
    }
    Some((y - w[1]) as usize * (w[2] - w[0]) as usize + (x - w[0]) as usize)
}
fn match_pixel(r: &Request, i: usize) -> (Status, Option<(usize, usize)>) {
    use Status::*;
    let m = &r.mapping[i];
    if !r.current.valid(i) {
        return (Invalid, None);
    }
    let Some(j) = pixel(r.previous.color.metadata.data_window, m.previous_xy) else {
        return (OutOfBounds, None);
    };
    match m.visibility {
        Visibility::Unknown => return (Unknown, None),
        Visibility::Occluded => return (Disoccluded, None),
        Visibility::Visible => {}
    }
    if !r.previous.valid(j) || !depth(m.expected_previous_depth_m) {
        return (Invalid, None);
    }
    if r.current.object_ids[i] != r.previous.object_ids[j]
        || (m.expected_previous_depth_m.unwrap() - r.previous.depth_m[j].unwrap()).abs()
            > r.depth_tolerance_m
    {
        return (Disoccluded, None);
    }
    (Matched, Some((j, i)))
}
pub fn reproject(r: Request) -> Result<Report, String> {
    let n = r.current.valid_shape()?;
    r.previous.valid_shape()?;
    let a = &r.previous.color;
    let b = &r.current.color;
    let mut meta = a.metadata.clone();
    meta.time_s = b.metadata.time_s;
    if r.schema_version != 1
        || !id(&r.revision)
        || r.previous.revision != r.revision
        || r.current.revision != r.revision
        || a.frame_id == b.frame_id
        || b.metadata.time_s <= a.metadata.time_s
        || meta != b.metadata
        || a.channels.keys().ne(b.channels.keys())
        || r.convention != "current_to_previous_xy_down"
        || !r.threshold.is_finite()
        || r.threshold < 0.
        || !r.depth_tolerance_m.is_finite()
        || r.depth_tolerance_m < 0.
        || r.mapping.len() != n
    {
        return Err("incompatible temporal frames, time, revision, mapping or tolerance".into());
    }
    let tile = r.tile.unwrap_or(meta.data_window);
    let (w, h) = dimensions(tile)?;
    if !contains(meta.data_window, tile) {
        return Err("tile outside current data window".into());
    }
    let mut pairs = Vec::with_capacity(w * h);
    let mut status = Vec::with_capacity(w * h);
    let mut object_ids = Vec::with_capacity(w * h);
    let mut previous_xy = Vec::with_capacity(w * h);
    for y in tile[1]..tile[3] {
        for x in tile[0]..tile[2] {
            let i = pixel(meta.data_window, [x, y]).expect("validated subwindow");
            let (s, p) = match_pixel(&r, i);
            status.push(s);
            pairs.push(p);
            object_ids.push(r.current.object_ids[i]);
            previous_xy.push(r.mapping[i].previous_xy)
        }
    }
    let count = |s| status.iter().filter(|&&v| v == s).count();
    let residual = measure(a, b, tile, &pairs, r.threshold);
    Ok(Report {
        schema_version: 1,
        revision: r.revision,
        previous_id: a.frame_id.clone(),
        current_id: b.frame_id.clone(),
        previous_s: a.metadata.time_s,
        current_s: b.metadata.time_s,
        camera_id: meta.camera_id,
        projection: meta.projection,
        convention: r.convention,
        depth_tolerance_m: r.depth_tolerance_m,
        threshold: r.threshold,
        tile,
        matched: count(Status::Matched),
        disoccluded: count(Status::Disoccluded),
        unknown: count(Status::Unknown),
        invalid: count(Status::Invalid),
        out_of_bounds: count(Status::OutOfBounds),
        status,
        object_ids,
        previous_xy,
        residual,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Request {
        serde_json::from_str(include_str!("../../../examples/render/reproject.json")).unwrap()
    }
    #[test]
    fn full_frame_omits_the_tile_but_an_explicit_window_round_trips() {
        let mut q = fixture();
        q.tile = None;
        let full = serde_json::to_value(&q).unwrap();
        assert!(full.get("tile").is_none());
        let mut decoded: Request = serde_json::from_value(full).unwrap();
        assert!(decoded.tile.is_none());
        let window = [-1, 11, 2, 12];
        decoded.tile = Some(window);
        let tile = serde_json::to_value(decoded).unwrap();
        assert_eq!(tile["tile"], serde_json::json!(window));
        let decoded: Request = serde_json::from_value(tile).unwrap();
        assert_eq!(decoded.tile, Some(window));
    }

    #[test]
    fn translating_foreground_and_brightness() {
        let mut q = fixture();
        let report = reproject(q.clone()).unwrap();
        assert_eq!(
            (
                report.matched,
                report.disoccluded,
                report.residual.changed_pixels
            ),
            (15, 1, 0)
        );
        assert_eq!(report.status[4], Status::Disoccluded);
        assert_eq!(report.residual.max_abs[4], None);
        q.current.color.channels.get_mut("Y").unwrap()[5] += 1.;
        q.current.color.channels.get_mut("Y").unwrap()[4] += 200.;
        let report = reproject(q).unwrap();
        assert_eq!(report.residual.changed_pixels, 1);
        assert_eq!(
            report.residual.channels["Y"].as_ref().unwrap().mae,
            1. / 15.
        );
    }
    #[test]
    fn exact_2d_masks_and_nonzero_origin_tile() {
        let mut q = fixture();
        let w = [-2, 10, 2, 14];
        for l in [&mut q.previous, &mut q.current] {
            l.color.metadata.data_window = w;
            l.color.metadata.display_window = w;
            l.object_ids.fill(Some(1));
            l.depth_m.fill(Some(10.));
            l.color.channels.get_mut("Y").unwrap().fill(2.);
        }
        // Camera shift by one column. Only valid comparisons can contribute.
        for (i, m) in q.mapping.iter_mut().enumerate() {
            m.previous_xy = [(i % 4) as i32 - 3, 10 + (i / 4) as i32];
            m.expected_previous_depth_m = Some(10.);
        }
        q.current.depth_m[1] = None;
        q.previous.object_ids[1] = None;
        q.mapping[3].visibility = Visibility::Occluded;
        q.mapping[6].visibility = Visibility::Unknown;
        q.mapping[7].expected_previous_depth_m = Some(5.);
        q.previous.depth_m[8] = Some(-1.);
        q.current.object_ids[11] = Some(0);
        let a = reproject(q.clone()).unwrap();
        use Status::*;
        assert_eq!(
            a.status,
            [
                OutOfBounds,
                Invalid,
                Invalid,
                Disoccluded,
                OutOfBounds,
                Matched,
                Unknown,
                Disoccluded,
                OutOfBounds,
                Invalid,
                Matched,
                Invalid,
                OutOfBounds,
                Matched,
                Matched,
                Matched
            ]
        );
        q.tile = Some([-1, 11, 2, 12]);
        let b = reproject(q).unwrap();
        assert_eq!(b.status, a.status[5..8]);
        assert_eq!(b.residual.max_abs, a.residual.max_abs[5..8]);
    }
    #[test]
    fn refuses_incompatible_calibration_time_and_visibility() {
        for k in 0..7 {
            let mut q = fixture();
            match k {
                0 => q.current.color.metadata.time_s = -1.,
                1 => q.current.color.metadata.time_s = q.previous.color.metadata.time_s,
                2 => q.previous.revision = "stale".into(),
                3 => q.current.color.metadata.camera_id = "other".into(),
                4 => q.convention = "forward".into(),
                5 => {
                    q.mapping.pop();
                }
                _ => q.current.color.frame_id = q.previous.color.frame_id.clone(),
            }
            assert!(reproject(q).is_err())
        }
        let mut v = serde_json::to_value(fixture()).unwrap();
        v["mapping"][0]
            .as_object_mut()
            .unwrap()
            .remove("visibility");
        assert!(serde_json::from_value::<Request>(v).is_err())
    }
}
