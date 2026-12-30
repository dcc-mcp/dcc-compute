//! Detect new proper intersections between disconnected indexed sheets.
//! Existing crossing pairs are distinguished by their two stable face slots.
use crate::{contact, correspondence::EditableIndex, Contact, Object, Tri};
use serde::Serialize;
use std::collections::BTreeSet;
#[derive(Clone, Copy, Debug, Default, serde::Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    #[default]
    Faces,
    Islands,
    Measure,
}

impl Scope {
    pub(crate) fn strict(&self) -> bool {
        *self == Self::Faces
    }
    pub(super) fn fails(self, stats: &Comparison) -> bool {
        match self {
            Self::Faces => stats.new_pairs != 0,
            Self::Islands => stats.new_island_pairs != 0,
            Self::Measure => false,
        }
    }
}

fn pair(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

fn islands(o: &Object) -> Vec<usize> {
    let mut parent = crate::island_parents(o.vertices.len(), o.faces.iter().map(|f| f.vertices));
    o.faces
        .iter()
        .map(|f| crate::root(&mut parent, f.vertices[0]))
        .collect()
}

pub(super) struct Sheets {
    tree: EditableIndex,
    live: Vec<Option<Tri>>,
    group: Vec<usize>,
    eps: f64,
    existing: BTreeSet<(usize, usize)>,
}

impl Sheets {
    pub fn new(o: &Object, triangles: &[Tri], eps: f64, scope: Scope) -> Result<Self, String> {
        let group = islands(o);
        let mut existing = BTreeSet::new();
        if scope == Scope::Islands {
            scan(triangles, &group, eps, |i, j| {
                existing.insert(pair(group[i], group[j]));
            })?;
        }
        Ok(Self {
            tree: EditableIndex::new(triangles),
            live: triangles.iter().copied().map(Some).collect(),
            group,
            eps,
            existing,
        })
    }
    pub fn check(&self, patch: &[(usize, Tri)], work: &mut usize) -> Result<(), &'static str> {
        // An edge collapse cannot merge disconnected sheets. Thus there
        // are no other changed triangles on the other side of a pair.
        for &(i, next) in patch {
            let old = self.live[i].ok_or("inactive_surface")?;
            if next == old {
                continue;
            }
            if self.tree.overlap(next, self.eps, work, |j| {
                if self.group[i] == self.group[j]
                    || self.existing.contains(&pair(self.group[i], self.group[j]))
                {
                    return false;
                }
                let Some(other) = self.live[j] else {
                    return false;
                };
                let crosses = |t| {
                    if i < j {
                        contact(t, other, &[], self.eps) == Contact::Crossing
                    } else {
                        contact(other, t, &[], self.eps) == Contact::Crossing
                    }
                };
                crosses(next) && !crosses(old)
            })? {
                return Err("layer_crossing");
            }
        }
        Ok(())
    }
    pub fn commit(&mut self, old: &[usize], assigned: impl IntoIterator<Item = (usize, Tri)>) {
        for &i in old {
            self.live[i] = None;
        }
        for (i, t) in assigned {
            self.live[i] = Some(t);
            self.tree.grow(i, t);
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Counts {
    pub proper: usize,
    pub coplanar: usize,
    pub uncertain: usize,
}

fn scan(
    tris: &[Tri],
    group: &[usize],
    eps: f64,
    mut visit: impl FnMut(usize, usize),
) -> Result<Counts, String> {
    let tree = EditableIndex::new(tris);
    let mut work = 300_000_000usize;
    let mut counts = Counts {
        proper: 0,
        coplanar: 0,
        uncertain: 0,
    };
    for (i, &t) in tris.iter().enumerate() {
        tree.overlap(t, eps, &mut work, |j| {
            if i < j && group[i] != group[j] {
                match contact(t, tris[j], &[], eps) {
                    Contact::Crossing => {
                        visit(i, j);
                        counts.proper += 1;
                    }
                    Contact::CoplanarOverlap => counts.coplanar += 1,
                    Contact::Uncertain => counts.uncertain += 1,
                    _ => {}
                }
            }
            false
        })?;
    }
    Ok(counts)
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Comparison {
    pub before: Counts,
    pub after: Counts,
    pub new_pairs: usize,
    pub new_island_pairs: usize,
}
pub(super) fn compare(
    src: &Object,
    a: &[Tri],
    b: &[Tri],
    slots: &[usize],
    eps: f64,
) -> Result<Comparison, String> {
    let source_groups = islands(src);
    let groups: Vec<_> = slots.iter().map(|&i| source_groups[i]).collect();
    let mut existing = BTreeSet::new();
    let before = scan(a, &source_groups, eps, |i, j| {
        existing.insert(pair(source_groups[i], source_groups[j]));
    })?;
    let mut added = BTreeSet::new();
    let mut new_pairs = 0;
    let after = scan(b, &groups, eps, |i, j| {
        let key = pair(groups[i], groups[j]);
        if !existing.contains(&key) {
            added.insert(key);
        }
        if contact(a[slots[i]], a[slots[j]], &[], eps) != Contact::Crossing {
            new_pairs += 1;
        }
    })?;
    Ok(Comparison {
        before,
        after,
        new_pairs,
        new_island_pairs: added.len(),
    })
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Audit {
    pub tolerance_m: f64,
    pub rejected_steps: usize,
    pub scope: Scope,
    pub rest: Comparison,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Face, Vertex};

    #[test]
    fn sheets_block_new_crossings_and_allow_separation() {
        let a = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
        let b = [[0.2, 0.2, 0.2], [0.5, 0.2, 0.5], [0.2, 0.5, 0.5]];
        let mut c = b;
        c[0][2] = -0.2;
        let object = Object {
            id: "layers".into(),
            transform_determinant: 1.,
            vertices: a
                .into_iter()
                .chain(b)
                .enumerate()
                .map(|(i, position)| Vertex {
                    id: i.to_string(),
                    position,
                })
                .collect(),
            faces: [[0, 1, 2], [3, 4, 5]]
                .into_iter()
                .enumerate()
                .map(|(i, vertices)| Face {
                    id: i.to_string(),
                    vertices,
                    component_id: None,
                    corner_normals: None,
                })
                .collect(),
        };
        let mut s = Sheets::new(&object, &[a, b], 1e-8, Scope::Islands).unwrap();
        assert_eq!(s.check(&[(1, c)], &mut 100).unwrap_err(), "layer_crossing");
        assert!(s.check(&[(1, b)], &mut 100).is_ok());
        s.commit(&[1], [(1, c)]);
        assert!(s.check(&[(1, b)], &mut 100).is_ok());
        let audit = compare(&object, &[a, b], &[a, c], &[0, 1], 1e-8).unwrap();
        assert_eq!(audit.new_island_pairs, 1);
        assert_eq!(
            (audit.before.proper, audit.after.proper, audit.new_pairs),
            (0, 1, 1)
        );
        assert_eq!(s.check(&[(1, b)], &mut 0).unwrap_err(), "work_budget");
    }
}
