//! Diagnostics over decoded scene-linear data. No image IO or display transforms.
pub mod camera_track;
pub mod path_tracer;
pub mod renderer;
pub mod temporal;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
pub type Window = [i32; 4];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metadata {
    pub view: String,
    pub camera_id: String,
    pub projection: String,
    pub config_digest: String,
    pub display_window: Window,
    pub data_window: Window,
    pub exposure_ev: f64,
    pub color_space: String,
    pub alpha: String,
    pub time_s: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    pub frame_id: String,
    pub metadata: Metadata,
    pub valid: Vec<bool>,
    pub channels: BTreeMap<String, Vec<f64>>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Difference {
    pub schema_version: u32,
    pub revision: String,
    pub threshold: f64,
    pub reference: Frame,
    pub candidate: Frame,
    /// Optional linear sums. Both frames supply every named channel.
    #[serde(default)]
    pub sums: BTreeMap<String, Vec<String>>,
}
#[derive(Debug, Serialize)]
pub struct Stats {
    pub mae: f64,
    pub rmse: f64,
    pub p95: f64,
    pub max: f64,
}
#[derive(Debug, Serialize)]
pub struct Residual {
    pub scored: usize,
    pub unknown: usize,
    pub channels: BTreeMap<String, Option<Stats>>,
    pub max_abs: Vec<Option<f64>>,
    pub changed: Vec<Option<bool>>,
    pub changed_pixels: usize,
    pub changed_bounds: Option<Window>,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub reference_id: String,
    pub candidate_id: String,
    pub metadata: Metadata,
    pub threshold: f64,
    pub sums: BTreeMap<String, Vec<String>>,
    pub residual: Residual,
}
pub(crate) fn id(s: &str) -> bool {
    !s.trim().is_empty() && s.chars().take(257).count() <= 256
}
fn dimensions(w: Window) -> Result<(usize, usize), String> {
    let width = i64::from(w[2]) - i64::from(w[0]);
    let height = i64::from(w[3]) - i64::from(w[1]);
    if !(1..=65536).contains(&width) || !(1..=65536).contains(&height) {
        return Err("invalid half-open window".into());
    }
    Ok((width as usize, height as usize))
}
fn contains(a: Window, b: Window) -> bool {
    a[0] <= b[0] && a[1] <= b[1] && a[2] >= b[2] && a[3] >= b[3]
}
impl Frame {
    pub(crate) fn validate(&self) -> Result<usize, String> {
        let m = &self.metadata;
        dimensions(m.display_window)?;
        let (w, h) = dimensions(m.data_window)?;
        let count = w.checked_mul(h).ok_or("image size overflow")?;
        if !contains(m.display_window, m.data_window)
            || count > 262144
            || [
                &self.frame_id,
                &m.view,
                &m.camera_id,
                &m.config_digest,
                &m.projection,
            ]
            .iter()
            .any(|s| !id(s))
            || m.color_space != "scene_linear"
            || m.alpha != "opaque"
            || !m.time_s.is_finite()
            || !m.exposure_ev.is_finite()
            || self.valid.len() != count
            || !(1..=32).contains(&self.channels.len())
            || count * self.channels.len() > 1048576
        {
            return Err("invalid frame metadata, alpha, window or budget".into());
        }
        for (name, channel) in &self.channels {
            if !id(name)
                || channel.len() != count
                || channel.iter().any(|v| !v.is_finite() || v.abs() > 1e100)
            {
                return Err("invalid or nonfinite channel".into());
            }
        }
        Ok(count)
    }
    fn combine(&mut self, sums: &BTreeMap<String, Vec<String>>) -> Result<(), String> {
        let n = self.valid.len();
        if sums.len() + self.channels.len() > 32 || n * (sums.len() + self.channels.len()) > 1048576
        {
            return Err("channel budget exceeded".into());
        }
        let mut extra = BTreeMap::new();
        for (name, keys) in sums {
            if !id(name)
                || self.channels.contains_key(name)
                || keys.is_empty()
                || keys.len() > 32
                || keys.iter().collect::<BTreeSet<_>>().len() != keys.len()
            {
                return Err("invalid additive AOV group".into());
            }
            let mut combined = vec![0.; n];
            for key in keys {
                let c = self.channels.get(key).ok_or("missing additive AOV")?;
                for (x, v) in combined.iter_mut().zip(c) {
                    *x += v
                }
            }
            extra.insert(name.clone(), combined);
        }
        self.channels.extend(extra);
        Ok(())
    }
}
fn stats(mut errors: Vec<f64>) -> Option<Stats> {
    if errors.is_empty() {
        return None;
    }
    let n = errors.len();
    let mae = errors.iter().sum::<f64>() / n as f64;
    let rmse = (errors.iter().map(|e| e * e).sum::<f64>() / n as f64).sqrt();
    let max = errors.iter().copied().fold(0., f64::max);
    let p95 = *errors
        .select_nth_unstable_by((95 * n).div_ceil(100) - 1, f64::total_cmp)
        .1;
    Some(Stats {
        mae,
        rmse,
        p95,
        max,
    })
}
fn measure(
    reference: &Frame,
    candidate: &Frame,
    window: Window,
    pairs: &[Option<(usize, usize)>],
    threshold: f64,
) -> Residual {
    let mut channels = BTreeMap::new();
    let mut max_abs = vec![None::<f64>; pairs.len()];
    for (name, left) in &reference.channels {
        let right = &candidate.channels[name];
        let mut errors = vec![];
        for (index, pair) in pairs.iter().enumerate() {
            if let Some((a, b)) = *pair {
                let d = (left[a] - right[b]).abs();
                errors.push(d);
                max_abs[index] = Some(max_abs[index].unwrap_or_default().max(d))
            }
        }
        channels.insert(name.clone(), stats(errors));
    }
    let scored = max_abs.iter().flatten().count();
    let width = (window[2] - window[0]) as usize;
    let mut bounds = None::<Window>;
    let mut changed_pixels = 0;
    let changed = max_abs
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let change = v.map(|d| d > threshold);
            if change == Some(true) {
                changed_pixels += 1;
                let x = window[0] + (i % width) as i32;
                let y = window[1] + (i / width) as i32;
                let b = bounds.get_or_insert([x, y, x + 1, y + 1]);
                *b = [b[0].min(x), b[1].min(y), b[2].max(x + 1), b[3].max(y + 1)];
            }
            change
        })
        .collect();
    Residual {
        scored,
        unknown: pairs.len() - scored,
        channels,
        max_abs,
        changed,
        changed_pixels,
        changed_bounds: bounds,
    }
}
pub fn compare(mut r: Difference) -> Result<Report, String> {
    let n = r.reference.validate()?;
    r.candidate.validate()?;
    if r.schema_version != 1
        || !id(&r.revision)
        || r.threshold < 0.
        || !r.threshold.is_finite()
        || r.reference.metadata != r.candidate.metadata
        || r.reference.channels.keys().ne(r.candidate.channels.keys())
    {
        return Err("incompatible frame metadata, channels, revision or threshold".into());
    }
    r.reference.combine(&r.sums)?;
    r.candidate.combine(&r.sums)?;
    let pairs: Vec<_> = (0..n)
        .map(|i| (r.reference.valid[i] && r.candidate.valid[i]).then_some((i, i)))
        .collect();
    let residual = measure(
        &r.reference,
        &r.candidate,
        r.reference.metadata.data_window,
        &pairs,
        r.threshold,
    );
    Ok(Report {
        schema_version: 1,
        revision: r.revision,
        reference_id: r.reference.frame_id,
        candidate_id: r.candidate.frame_id,
        metadata: r.reference.metadata,
        threshold: r.threshold,
        sums: r.sums,
        residual,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Difference {
        serde_json::from_str(include_str!("../../../examples/render/compare.json")).unwrap()
    }
    #[test]
    fn hdr_one_pixel_and_occluded_excess() {
        let r = compare(fixture()).unwrap().residual;
        assert_eq!(r.changed_pixels, 1);
        assert_eq!(r.scored, 3);
        assert_eq!(r.changed_bounds, Some([0, 4, 1, 5]));
        assert_eq!(r.max_abs, vec![Some(0.), Some(2.), None, Some(0.)]);
        let s = r.channels["beauty.R"].as_ref().unwrap();
        assert_eq!(s.mae, 2. / 3.);
        assert!((s.rmse - (4_f64 / 3.).sqrt()).abs() < 1e-12);
        assert_eq!((s.max, s.p95), (2., 2.))
    }
    #[test]
    fn declared_sum_bias_and_unknown_support() {
        let mut r = fixture();
        r.sums
            .insert("sum".into(), vec!["beauty.R".into(), "beauty.G".into()]);
        for x in r.candidate.channels.get_mut("beauty.G").unwrap() {
            *x += 1.
        }
        let out = compare(r.clone()).unwrap().residual;
        assert_eq!(out.channels["beauty.G"].as_ref().unwrap().mae, 1.);
        // Red loses two units while green gains one in the same pixel.
        assert!((out.channels["sum"].as_ref().unwrap().max - 1.).abs() < 1e-12);
        assert_eq!(out.max_abs[1], Some(2.));
        r.candidate.valid.fill(false);
        let out = compare(r).unwrap().residual;
        assert!(
            out.changed.iter().all(Option::is_none) && out.channels.values().all(Option::is_none)
        )
    }
    #[test]
    fn refuses_mismatches_and_nan() {
        for i in 0..8 {
            let mut r = fixture();
            let b = &mut r.candidate;
            match i {
                0 => b.metadata.exposure_ev += 1.,
                1 => b.metadata.camera_id.push('a'),
                2 => b.metadata.time_s += 1.,
                3 => b.metadata.data_window[1] += 1,
                4 => b.metadata.alpha = "associated".into(),
                5 => {
                    b.channels.remove("beauty.G");
                }
                6 => b.channels.get_mut("beauty.R").unwrap()[0] = f64::NAN,
                _ => {
                    r.sums.insert("extra".into(), vec!["missing".into()]);
                }
            }
            assert!(compare(r).is_err())
        }
    }
}
