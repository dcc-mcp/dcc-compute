//! One decoded UV tile. Integer coverage on a subtexel grid, followed by a
//! separable lower envelope of squared Euclidean distance functions.
use crate::digest::sha256_hex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Triangle {
    pub face_id: String,
    pub chart_id: String,
    pub material_id: String,
    pub tile_id: u32,
    pub uv: [[f64; 2]; 3],
}
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Atlas {
    pub schema_version: u32,
    pub revision: String,
    pub tile_id: u32,
    pub width: usize,
    pub height: usize,
    pub radius_px: u32,
    pub triangles: Vec<Triangle>,
    pub rgba: Vec<u8>,
}
#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub tile_id: u32,
    pub width: usize,
    pub height: usize,
    pub radius_px: u32,
    pub source_digest: String,
    pub result_digest: String,
    pub faces: Vec<Triangle>,
    /// Index into faces for unambiguous covered and newly padded pixels.
    pub owner: Vec<Option<usize>>,
    pub covered: Vec<bool>,
    pub ambiguous: Vec<bool>,
    pub filled: Vec<usize>,
    pub rgba: Vec<u8>,
}

const GRID: i64 = 65536;
type Point = [i64; 2];
fn edge(a: Point, b: Point, p: Point) -> i64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}
fn inside(a: Point, b: Point, p: Point) -> bool {
    let e = edge(a, b, p);
    e > 0 || (e == 0 && (a[1] > b[1] || (a[1] == b[1] && a[0] > b[0])))
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seed {
    index: usize,
    face: usize,
    conflict: bool,
    d2: i64,
}
fn raster(a: &Atlas) -> Result<Vec<Option<Seed>>, String> {
    let mut pixels = vec![None::<Seed>; a.width * a.height];
    let mut ids = BTreeSet::new();
    let mut budget = 32_000_000usize;
    for (face, t) in a.triangles.iter().enumerate() {
        if [&t.face_id, &t.chart_id, &t.material_id]
            .iter()
            .any(|s| s.trim().is_empty() || s.len() > 256)
            || !ids.insert(&t.face_id)
        {
            return Err("invalid atlas identity".into());
        }
        if t.tile_id != a.tile_id || t.uv.iter().flatten().any(|x| !(0.0..=1.).contains(x)) {
            return Err("cross-tile or invalid UV coordinates".into());
        }
        let mut points = t.uv.map(|[u, v]| {
            [
                (u * (a.width as f64) * GRID as f64).round() as i64,
                (v * (a.height as f64) * GRID as f64).round() as i64,
            ]
        });
        let area = edge(points[0], points[1], points[2]);
        if area == 0 {
            return Err("degenerate UV triangle on subtexel grid".into());
        }
        if area < 0 {
            points.swap(1, 2)
        }
        let range = |axis: usize| {
            let coords = points.map(|p| p[axis]);
            let start = *coords.iter().min().unwrap() / GRID;
            let stop = (*coords.iter().max().unwrap() + GRID - 1) / GRID;
            start as usize..stop as usize
        };
        let xs = range(0);
        let ys = range(1);
        budget = budget
            .checked_sub(xs.len() * ys.len())
            .ok_or("atlas raster work budget exceeded")?;
        for y in ys {
            for x in xs.clone() {
                let p = [x as i64 * GRID + GRID / 2, y as i64 * GRID + GRID / 2];
                if (0..3).all(|i| inside(points[i], points[(i + 1) % 3], p)) {
                    let index = y * a.width + x;
                    match &mut pixels[index] {
                        Some(s) => s.conflict = true,
                        slot @ None => {
                            *slot = Some(Seed {
                                index,
                                face,
                                conflict: false,
                                d2: 0,
                            })
                        }
                    }
                }
            }
        }
    }
    Ok(pixels)
}
fn merge(a: Seed, b: Seed, faces: &[Triangle]) -> Seed {
    let x = &faces[a.face];
    let y = &faces[b.face];
    Seed {
        conflict: a.conflict
            || b.conflict
            || x.chart_id != y.chart_id
            || x.material_id != y.material_id,
        ..if a.index < b.index { a } else { b }
    }
}

/// Each active parabola stores its axis offset and the orthogonal pass cost.
/// Keep coincident intersections so a one-pixel tie never loses a chart.
fn transform(input: &[Option<Seed>], faces: &[Triangle]) -> Vec<Option<Seed>> {
    let base = |i: usize| input[i].unwrap().d2 + (i as i64).pow(2);
    let mut hull: Vec<usize> = Vec::with_capacity(input.len());
    for (q, seed) in input.iter().enumerate() {
        if seed.is_none() {
            continue;
        }
        while hull.len() >= 2 {
            let a = hull[hull.len() - 2];
            let b = hull[hull.len() - 1];
            if (base(b) - base(a)) * (q - b) as i64 <= (base(q) - base(b)) * (b - a) as i64 {
                break;
            }
            hull.pop();
        }
        hull.push(q);
    }
    if hull.is_empty() {
        return vec![None; input.len()];
    }
    let mut active = 0;
    (0..input.len())
        .map(|x| {
            let eval = |i: usize| {
                let q = hull[i];
                let mut s = input[q].unwrap();
                s.d2 += (x as i64 - q as i64).pow(2);
                s
            };
            let mut best = eval(active);
            while active + 1 < hull.len() {
                let s = eval(active + 1);
                if s.d2 > best.d2 {
                    break;
                }
                best = if s.d2 == best.d2 {
                    merge(best, s, faces)
                } else {
                    s
                };
                active += 1;
            }
            Some(best)
        })
        .collect()
}

fn nearest(seeds: &[Option<Seed>], width: usize, faces: &[Triangle]) -> Vec<Option<Seed>> {
    let mut grid = Vec::with_capacity(seeds.len());
    for row in seeds.chunks_exact(width) {
        grid.extend(transform(row, faces))
    }
    for x in 0..width {
        let column: Vec<_> = grid[x..].iter().step_by(width).copied().collect();
        for (slot, value) in grid[x..]
            .iter_mut()
            .step_by(width)
            .zip(transform(&column, faces))
        {
            *slot = value
        }
    }
    grid
}

pub fn pad(a: Atlas) -> Result<Report, String> {
    if a.schema_version != 1
        || a.revision.trim().is_empty()
        || a.revision.len() > 256
        || !(1..=4096).contains(&a.width)
        || !(1..=4096).contains(&a.height)
        || a.width * a.height > 262144
        || a.rgba.len() != 4 * a.width * a.height
        || a.triangles.len() > 16384
        || a.radius_px > 4096
        || a.tile_id < 1001
    {
        return Err("invalid schema, tile, resolution, channel count or budget".into());
    }
    let seeds = raster(&a)?;
    let grid = nearest(&seeds, a.width, &a.triangles);
    let mut rgba = a.rgba.clone();
    let mut owner = vec![None; seeds.len()];
    let mut ambiguous = vec![false; seeds.len()];
    let mut filled = vec![];
    for (i, item) in grid.into_iter().enumerate() {
        let Some(seed) = item else { continue };
        if seed.d2 > i64::from(a.radius_px).pow(2) {
            continue;
        }
        if seed.conflict {
            ambiguous[i] = true;
            continue;
        }
        owner[i] = Some(seed.face);
        if seeds[i].is_none() {
            let src = seed.index * 4;
            rgba[i * 4..i * 4 + 4].copy_from_slice(&a.rgba[src..src + 4]);
            filled.push(i)
        }
    }
    Ok(Report {
        schema_version: 1,
        revision: a.revision,
        tile_id: a.tile_id,
        width: a.width,
        height: a.height,
        radius_px: a.radius_px,
        source_digest: sha256_hex(&a.rgba),
        result_digest: sha256_hex(&rgba),
        faces: a.triangles,
        owner,
        covered: seeds.iter().map(Option::is_some).collect(),
        ambiguous,
        filled,
        rgba,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Atlas {
        serde_json::from_str(include_str!("../../../examples/texture/atlas-pad.json")).unwrap()
    }
    #[test]
    fn shared_diagonal_radius_and_untouched_texels() {
        let a = fixture();
        let r = pad(a.clone()).unwrap();
        assert_eq!(r.filled.len(), 128);
        assert!(r.ambiguous.iter().all(|a| !*a));
        assert_eq!(r.covered.iter().filter(|v| **v).count(), 128);
        for i in 0..256 {
            let x = i % 16;
            let expected = if x < 8 {
                [255, 0, 0, 255]
            } else {
                [0, 0, 255, 255]
            };
            assert_eq!(&r.rgba[i * 4..i * 4 + 4], expected);
            if r.covered[i] {
                assert_eq!(r.rgba[i * 4..i * 4 + 4], a.rgba[i * 4..i * 4 + 4])
            }
        }
        assert_eq!(pad(a).unwrap().result_digest, r.result_digest);
    }
    #[test]
    fn mirrors_overlaps_and_tile_refusals() {
        let mut a = fixture();
        for f in &mut a.triangles {
            f.uv.swap(1, 2)
        }
        assert_eq!(
            pad(a.clone()).unwrap().covered,
            pad(fixture()).unwrap().covered
        );
        let mut copy = a.triangles[0].clone();
        copy.face_id = "copy".into();
        a.triangles.push(copy);
        let r = pad(a.clone()).unwrap();
        assert!(r.ambiguous.iter().any(|v| *v));
        for i in 0..256 {
            if r.ambiguous[i] {
                assert_eq!(&r.rgba[i * 4..i * 4 + 4], &a.rgba[i * 4..i * 4 + 4]);
                assert!(r.owner[i].is_none())
            }
        }
        a.triangles[0].tile_id += 1;
        assert!(pad(a).is_err());
        let mut a = fixture();
        a.triangles[0].uv[0][0] = 1.001;
        assert!(pad(a).is_err())
    }
    #[test]
    fn exact_distances_and_owner_ties_against_full_search() {
        let faces = fixture().triangles;
        for w in [7usize, 16, 64] {
            let mut seeds = vec![None; w * w];
            let mut all = vec![];
            for (i, v) in seeds.iter_mut().enumerate() {
                if (i * 7919 + 1) % 31 == 0 || i == 0 || i == 2 {
                    let s = Seed {
                        index: i,
                        face: if i == 0 || i % 3 == 0 { 0 } else { 2 },
                        conflict: i == 32,
                        d2: 0,
                    };
                    all.push(s);
                    *v = Some(s)
                }
            }
            let actual = nearest(&seeds, w, &faces);
            assert!(actual[1].unwrap().conflict);
            for (i, hit) in actual.into_iter().enumerate() {
                let mut found = vec![];
                for s in &all {
                    let d2 =
                        (i % w).abs_diff(s.index % w).pow(2) + (i / w).abs_diff(s.index / w).pow(2);
                    found.push((d2, s.index, s.face, s.conflict))
                }
                found.sort_unstable();
                let (d, index, f, _) = found[0];
                let conflict = found
                    .iter()
                    .any(|&(q, _, g, c)| q == d && (c || faces[g].chart_id != faces[f].chart_id));
                let hit = hit.unwrap();
                assert_eq!(
                    (hit.d2 as usize, hit.index, hit.conflict),
                    (d, index, conflict)
                )
            }
        }
    }
}
