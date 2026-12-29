//! Partition a single accepted placement set. No resampling per tile.
use super::{Placement, V};
use crate::{finite, topology::id};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tile {
    pub id: String,
    /// Half-open bounds in the placement's declared coordinate unit.
    pub min: V,
    pub max: V,
}

impl Tile {
    fn contains(&self, p: V) -> bool {
        (0..3).all(|i| self.min[i] <= p[i] && p[i] < self.max[i])
    }
    fn overlaps(&self, other: &Tile) -> bool {
        (0..3).all(|i| self.min[i] < other.max[i] && other.min[i] < self.max[i])
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Ownership {
    pub by_tile: BTreeMap<String, Vec<String>>,
    pub unassigned: Vec<String>,
}

pub(super) fn validate(tiles: &[Tile]) -> Result<(), String> {
    if tiles.len() > 256 {
        return Err("at most 256 ownership tiles".into());
    }
    let mut seen = BTreeSet::new();
    for (index, tile) in tiles.iter().enumerate() {
        if !id(&tile.id)
            || !seen.insert(&tile.id)
            || !finite(tile.min)
            || !finite(tile.max)
            || (0..3).any(|i| tile.min[i] >= tile.max[i])
        {
            return Err("expected unique tile identities and positive finite extents".into());
        }
        if tiles[..index].iter().any(|other| tile.overlaps(other)) {
            return Err("ownership tiles overlap".into());
        }
    }
    Ok(())
}

pub(super) fn assign(placements: &[Placement], tiles: &[Tile]) -> Option<Ownership> {
    if tiles.is_empty() {
        return None;
    }
    let mut by_tile: BTreeMap<_, Vec<String>> =
        tiles.iter().map(|t| (t.id.clone(), vec![])).collect();
    let mut unassigned = vec![];
    for p in placements {
        if let Some(tile) = tiles.iter().find(|t| t.contains(p.position)) {
            by_tile
                .get_mut(&tile.id)
                .expect("validated tile")
                .push(p.id.clone());
        } else {
            unassigned.push(p.id.clone());
        }
    }
    Some(Ownership {
        by_tile,
        unassigned,
    })
}

/// Repartition already accepted placements without rerunning the sampler.
/// All positions and bounds must use the same source unit.
pub fn partition(placements: &[Placement], tiles: &[Tile]) -> Result<Ownership, String> {
    validate(tiles)?;
    let mut ids = BTreeSet::new();
    if placements.len() > 10_000
        || placements
            .iter()
            .any(|p| !id(&p.id) || !finite(p.position) || !ids.insert(&p.id))
    {
        return Err("invalid placement identities, positions or count".into());
    }
    assign(placements, tiles).ok_or_else(|| "no ownership tiles".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tile(id: &str, left: f64, right: f64) -> Tile {
        Tile {
            id: id.into(),
            min: [left, -1., -1.],
            max: [right, 1., 1.],
        }
    }
    fn point(name: &str, x: f64) -> Placement {
        Placement {
            id: name.into(),
            face_id: "f".into(),
            position: [x, 0., 0.],
            normal: [0., 0., 1.],
            barycentric: [1., 0., 0.],
        }
    }

    #[test]
    fn half_open_boundaries_have_exactly_one_owner() {
        let p = [point("a", -1.), point("b", 0.), point("c", 1.)];
        let tiles = [tile("left", -1., 0.), tile("right", 0., 1.)];
        let result = partition(&p, &tiles).unwrap();
        assert_eq!(result.by_tile["left"], ["a"]);
        assert_eq!(result.by_tile["right"], ["b"]);
        assert_eq!(result.unassigned, ["c"]);
        assert_eq!(
            result,
            partition(&p, &[tiles[1].clone(), tiles[0].clone()]).unwrap()
        );
        assert!(partition(&[point("a", 1.), point("a", -1.)], &tiles).is_err());
        assert!(partition(&p, &[tile("a", 0., 1.), tile("b", 0.9, 2.)]).is_err());
        assert!(partition(&p, &[tile("x", 1., 1.)]).is_err());
        assert!(partition(&p, &[tile("x", 0., 1.), tile("x", 1., 2.)]).is_err());
    }
}
