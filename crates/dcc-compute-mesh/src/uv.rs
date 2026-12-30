//! Deterministic UV chart validation and planar packing primitives.
//!
//! The planar mapper is a conservative building block for simple charts. It
//! reports unsupported or degenerate input instead of claiming to replace an
//! artist-directed production unwrap.

use crate::{cross, dot, finite, len, sub, V};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub resolution: [u32; 2],
    pub padding_texels: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct Chart {
    pub id: usize,
    pub faces: Vec<usize>,
    /// Same order as the sorted unique input vertex indices for this chart.
    pub uv: Vec<[f64; 2]>,
    pub bounds: [f64; 4],
}

#[derive(Debug, Clone, Serialize)]
pub struct Atlas {
    pub charts: Vec<Chart>,
    pub overlap_free: bool,
    pub max_stretch: f64,
}

fn unit(v: V) -> Option<V> {
    let n = len(v);
    (n > 0. && n.is_finite()).then(|| v.map(|x| x / n))
}
fn bounds(uv: &[[f64; 2]]) -> [f64; 4] {
    let mut out = [
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
    ];
    for p in uv {
        out[0] = out[0].min(p[0]);
        out[1] = out[1].min(p[1]);
        out[2] = out[2].max(p[0]);
        out[3] = out[3].max(p[1]);
    }
    out
}
fn basis(points: &[V], faces: &[[usize; 3]], ids: &[usize]) -> Result<(V, V, V), String> {
    // Vertex IDs are arbitrary. Sum oriented face normals, never the
    // triangles of a fan formed by the sorted point indices.
    let normal = ids.iter().fold([0.; 3], |sum, &i| {
        crate::add(sum, crate::edit::normal(faces[i].map(|v| points[v])))
    });
    let n = unit(normal).ok_or("degenerate UV chart")?;
    let [origin, b, c] = faces[ids[0]].map(|v| points[v]);
    let v = [b, c]
        .into_iter()
        .find_map(|p| unit(cross(n, sub(p, origin))))
        .ok_or("degenerate UV basis")?;
    Ok((origin, cross(v, n), v))
}

fn check_geometry(points: &[V], faces: &[[usize; 3]]) -> Result<(), String> {
    if !(3..=100_000).contains(&points.len())
        || !(1..=200_000).contains(&faces.len())
        || points
            .iter()
            .any(|&p| !finite(p) || p.into_iter().any(|v| v.abs() > 1e20))
        || faces.iter().any(|ids| {
            if ids.iter().any(|&v| v >= points.len()) {
                return true;
            }
            let [a, b, c] = ids.map(|i| points[i]);
            crate::topology::is_degenerate_triangle(a, b, c)
        })
    {
        return Err("invalid UV mesh geometry".into());
    }
    Ok(())
}

// Test the final per-corner coordinates, including triangles in the same
// chart. Shared borders have zero area and are allowed.
fn disjoint(uvs: &[[[f64; 2]; 3]]) -> Result<bool, String> {
    let tris: Vec<_> = uvs.iter().map(|uv| uv.map(|[u, v]| [u, v, 0.])).collect();
    let index = crate::correspondence::EditableIndex::new(&tris);
    let areas: Vec<_> = uvs
        .iter()
        .map(|&[a, b, c]| crate::orient(a, b, c).abs() * 0.5)
        .collect();
    let mut work = 64_000_000;
    for (i, &tri) in tris.iter().enumerate() {
        if index.overlap(tri, 0., &mut work, |j| {
            i < j
                && crate::near(tri, tris[j], 0.)
                && crate::clip_coplanar(tri, tris[j], [0., 0., 1.]).2
                    > 1e-12 * areas[i].min(areas[j])
        })? {
            return Ok(false);
        }
    }
    Ok(true)
}

pub fn planar_atlas(
    points: &[V],
    faces: &[[usize; 3]],
    chart_ids: &[usize],
    options: Options,
) -> Result<Atlas, String> {
    check_geometry(points, faces)?;
    if faces.len() != chart_ids.len()
        || options.resolution[0] == 0
        || options.resolution[1] == 0
        || options.padding_texels.saturating_mul(2)
            >= options.resolution[0].min(options.resolution[1])
    {
        return Err("invalid UV atlas inputs".into());
    }
    let mut groups = std::collections::BTreeMap::<usize, Vec<usize>>::new();
    for (i, &chart) in chart_ids.iter().enumerate() {
        groups.entry(chart).or_default().push(i);
    }
    let mut charts = Vec::new();
    let mut corners = vec![[[0.; 2]; 3]; faces.len()];
    let mut local = vec![0; points.len()];
    let mut row_height = 0_f64;
    let mut cursor = [options.padding_texels as f64, options.padding_texels as f64];
    let pad = options.padding_texels as f64;
    for (id, face_ids) in groups {
        let unique: std::collections::BTreeSet<_> =
            face_ids.iter().flat_map(|&i| faces[i]).collect();
        let chart_points: Vec<_> = unique.iter().map(|&i| points[i]).collect();
        let (origin, u, v) = basis(points, faces, &face_ids)?;
        for (slot, &index) in unique.iter().enumerate() {
            local[index] = slot;
        }
        let raw: Vec<_> = chart_points
            .iter()
            .map(|&p| [dot(sub(p, origin), u), dot(sub(p, origin), v)])
            .collect();
        let b = bounds(&raw);
        let width = (b[2] - b[0]).max(1e-9);
        let height = (b[3] - b[1]).max(1e-9);
        let scale = ((options.resolution[0] as f64 - 2. * pad) / width)
            .min((options.resolution[1] as f64 - 2. * pad) / height)
            .min(1.0);
        if cursor[0] + width * scale + pad > options.resolution[0] as f64 {
            cursor[0] = pad;
            cursor[1] += row_height + pad;
            row_height = 0.;
        }
        if cursor[1] + height * scale + pad > options.resolution[1] as f64 {
            return Err("UV atlas resolution is insufficient".into());
        }
        row_height = row_height.max(height * scale);
        let uv: Vec<_> = raw
            .into_iter()
            .map(|p| {
                [
                    ((p[0] - b[0]) * scale + cursor[0]) / options.resolution[0] as f64,
                    ((p[1] - b[1]) * scale + cursor[1]) / options.resolution[1] as f64,
                ]
            })
            .collect();
        for &i in &face_ids {
            corners[i] = faces[i].map(|v| uv[local[v]]);
            let [a, b, c] = corners[i];
            if crate::orient(a, b, c) <= 0. {
                return Err("folded UV projection".into());
            }
        }
        charts.push(Chart {
            id,
            faces: face_ids,
            bounds: bounds(&uv),
            uv,
        });
        cursor[0] += width * scale + pad;
    }
    Ok(Atlas {
        charts,
        max_stretch: validate(points, faces, &corners)?,
        overlap_free: disjoint(&corners)?,
    })
}

pub fn validate(points: &[V], faces: &[[usize; 3]], uvs: &[[[f64; 2]; 3]]) -> Result<f64, String> {
    check_geometry(points, faces)?;
    if faces.len() != uvs.len() {
        return Err("UV face count mismatch".into());
    }
    let mut max_stretch: f64 = 0.0;
    for (face, uv) in faces.iter().zip(uvs) {
        let p = face.map(|i| points[i]);
        let [a, b, c] = uv.map(|[u, v]| [u, v, 0.]);
        if uv.iter().flatten().any(|x| !x.is_finite())
            || crate::topology::is_degenerate_triangle(a, b, c)
        {
            return Err("degenerate or collapsed UV face".into());
        }
        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            let spatial = len(sub(p[a], p[b]));
            let texel = (uv[a][0] - uv[b][0]).hypot(uv[a][1] - uv[b][1]);
            let ratio = texel / spatial;
            let stretch = ratio.max(ratio.recip());
            if !stretch.is_finite() {
                return Err("unrepresentable UV stretch".into());
            }
            max_stretch = max_stretch.max(stretch);
        }
    }
    Ok(max_stretch)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn planar_charts_are_deterministic_and_separated() {
        let points = vec![
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [2., 0., 0.],
            [3., 0., 0.],
            [2., 1., 0.],
        ];
        let faces = vec![[0, 1, 2], [3, 4, 5]];
        let options = Options {
            resolution: [64, 64],
            padding_texels: 2,
        };
        let a = planar_atlas(&points, &faces, &[0, 1], options).unwrap();
        let b = planar_atlas(&points, &faces, &[0, 1], options).unwrap();
        assert!(a.overlap_free && a.charts.len() == 2);
        assert_eq!(
            serde_json::to_string(&a).unwrap(),
            serde_json::to_string(&b).unwrap()
        );
    }
    #[test]
    fn small_charts_keep_their_shape_across_resolutions() {
        let points = [[0., 0., 0.], [0.001, 0., 0.], [0., 0.001, 0.]];
        for side in [64, 2048, 16384] {
            let options = Options {
                resolution: [side; 2],
                padding_texels: 2,
            };
            let atlas = planar_atlas(&points, &[[0, 1, 2]], &[0], options).unwrap();
            assert!(atlas.overlap_free);
            assert!(atlas.max_stretch.is_finite());
            let overlaid = planar_atlas(&points, &[[0, 1, 2]; 2], &[0, 0], options).unwrap();
            assert!(!overlaid.overlap_free);
        }
        let sliver = [[[0., 0.], [1., 0.], [0.5, 1e-14]]];
        assert!(validate(&points, &[[0, 1, 2]], &sliver).is_err());
    }
    #[test]
    fn collapsed_uv_is_rejected() {
        let points = vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        assert!(validate(&points, &[[0, 1, 2]], &[[[0., 0.], [0., 0.], [1., 1.]]]).is_err());
    }
    #[test]
    fn planar_grid_accepts_arbitrary_index_order_and_measures_stretch() {
        let points = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]];
        let faces = [[0, 1, 3], [0, 3, 2]];
        let opts = Options {
            resolution: [64, 32],
            padding_texels: 1,
        };
        let a = planar_atlas(&points, &faces, &[7, 7], opts).unwrap();
        assert!(a.overlap_free);
        let mapped = faces.map(|f| f.map(|i| a.charts[0].uv[i]));
        assert_eq!(a.max_stretch, validate(&points, &faces, &mapped).unwrap());
        assert_eq!(a.max_stretch, 64.);
        let doubled = planar_atlas(&points, &[faces[0], faces[0]], &[0, 0], opts).unwrap();
        assert!(!doubled.overlap_free);
        assert!(planar_atlas(&points, &[[0, 1, 4]], &[0], opts).is_err());
        assert!(validate(&points, &[[0, 1, 4]], &[mapped[0]]).is_err());
        assert!(validate(
            &points,
            &[faces[0]],
            &[[[f64::NAN, 0.], [1., 0.], [0., 1.]]]
        )
        .is_err());
    }

    #[test]
    fn shelf_uses_the_previous_rows_tallest_chart() {
        let points = [[0., 0., 0.], [6., 0., 0.], [0., 7., 0.], [0., 1., 0.]];
        let faces = [[0, 1, 2], [0, 1, 3]];
        let atlas = planar_atlas(
            &points,
            &faces,
            &[0, 1],
            Options {
                resolution: [10, 12],
                padding_texels: 1,
            },
        )
        .unwrap();
        assert!(atlas.overlap_free);
        assert!(atlas.charts[1].bounds[1] >= atlas.charts[0].bounds[3] + 1. / 12.);
        assert!(planar_atlas(
            &points,
            &faces,
            &[0, 1],
            Options {
                resolution: [10, 10],
                padding_texels: 1
            }
        )
        .is_err());
    }
}
