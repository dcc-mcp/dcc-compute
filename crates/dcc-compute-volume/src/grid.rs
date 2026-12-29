//! Four-cell cubic storage blocks on a periodic, axis-aligned lattice.
use crate::{Cell, GridState, Storage, Tile, Voxel, V};

pub(super) const MAX_DENSITY: f64 = 1e8;
pub(super) const MAX_TEMPERATURE_DELTA: f64 = 1e6;

pub(crate) type Index = [usize; 3];
pub(crate) const SIDE: usize = 4;
pub(crate) const CAP: usize = SIDE * SIDE * SIDE;

fn linear(d: Index, p: Index) -> usize {
    p[0] + d[0] * (p[1] + d[1] * p[2])
}
fn xyz(d: Index, index: usize) -> Index {
    [index % d[0], index / d[0] % d[1], index / (d[0] * d[1])]
}

#[derive(Clone, Copy)]
pub(crate) struct Shape(pub Index);
impl Shape {
    pub fn count(self) -> usize {
        self.0.iter().product()
    }
    pub fn neighbor(self, mut p: Index, axis: usize, step: isize) -> Index {
        p[axis] = (p[axis] as isize + step).rem_euclid(self.0[axis] as isize) as usize;
        p
    }
    pub fn index(self, p: Index) -> usize {
        linear(self.0, p)
    }
    pub fn point(self, i: usize) -> Index {
        xyz(self.0, i)
    }
    fn tiles(self) -> Self {
        Self(self.0.map(|s| s / SIDE))
    }
    fn slot(self, p: Index) -> (usize, usize) {
        (
            self.tiles().index(p.map(|n| n / SIDE)),
            linear([SIDE; 3], p.map(|n| n % SIDE)),
        )
    }
    fn origin(self, t: usize) -> Index {
        self.tiles().point(t).map(|x| x * SIDE)
    }
    pub fn points(self, t: usize) -> impl Iterator<Item = Index> {
        let origin = self.origin(t);
        (0..CAP).map(move |c| {
            let local = xyz([SIDE; 3], c);
            std::array::from_fn(|k| origin[k] + local[k])
        })
    }
}

enum Data {
    Dense(Vec<Cell>),
    Sparse(Vec<Option<Box<[Cell; CAP]>>>),
}
pub(crate) struct Field {
    pub shape: Shape,
    pub background: V,
    data: Data,
}

impl Field {
    fn new(shape: Shape, background: V, storage: Storage) -> Self {
        let data = match storage {
            Storage::Dense => Data::Dense(vec![Cell::default(); shape.count()]),
            Storage::Sparse => Data::Sparse(vec![None; shape.tiles().count()]),
        };
        Self {
            shape,
            background,
            data,
        }
    }
    pub fn empty_like(&self) -> Self {
        Self::new(
            self.shape,
            self.background,
            match self.data {
                Data::Dense(_) => Storage::Dense,
                Data::Sparse(_) => Storage::Sparse,
            },
        )
    }
    pub fn load(state: &GridState, storage: Storage) -> Result<Self, String> {
        let shape = Shape(state.resolution);
        if state.tiles.len() > shape.tiles().count() {
            return Err("tile count exceeds grid".into());
        }
        let mut field = Self::new(shape, state.background_m_s, storage);
        let mut seen = vec![false; shape.tiles().count()];
        for tile in &state.tiles {
            if tile.cells.len() > CAP
                || (0..3).any(|k| tile.origin[k] >= shape.0[k] || tile.origin[k] % SIDE != 0)
            {
                return Err("invalid tile origin or occupancy".into());
            }
            let t = shape.slot(tile.origin).0;
            if std::mem::replace(&mut seen[t], true) {
                return Err("duplicate volume tile".into());
            }
            let mut occupied = 0u64;
            for row in &tile.cells {
                let i = row.index as usize;
                if i >= CAP || occupied & (1u64 << i) != 0 {
                    return Err("duplicate or invalid local voxel".into());
                }
                occupied |= 1u64 << i;
                let local = xyz([SIDE; 3], i);
                let p = std::array::from_fn(|k| tile.origin[k] + local[k]);
                field.set(
                    p,
                    Cell {
                        density: row.density_kg_m3,
                        temperature: row.temperature_delta_k,
                        velocity: row.velocity_delta_m_s,
                    },
                )?;
            }
        }
        Ok(field)
    }
    pub fn get(&self, p: Index) -> Cell {
        match &self.data {
            Data::Dense(values) => values[self.shape.index(p)],
            Data::Sparse(tiles) => {
                let (t, i) = self.shape.slot(p);
                tiles[t]
                    .as_ref()
                    .map_or_else(Cell::default, |values| values[i])
            }
        }
    }
    pub fn velocity(&self, p: Index, axis: usize) -> f64 {
        self.background[axis] + self.get(p).velocity[axis]
    }
    pub fn set(&mut self, p: Index, value: Cell) -> Result<(), String> {
        if !(0.0..=MAX_DENSITY).contains(&value.density)
            || !value.temperature.is_finite()
            || value.temperature.abs() > MAX_TEMPERATURE_DELTA
            || !crate::valid_vector(value.velocity)
        {
            return Err("invalid or out-of-range voxel value".into());
        }
        match &mut self.data {
            Data::Dense(values) => values[self.shape.index(p)] = value,
            Data::Sparse(tiles) => {
                let (t, i) = self.shape.slot(p);
                if value != Cell::default() || tiles[t].is_some() {
                    tiles[t].get_or_insert_with(|| Box::new([Cell::default(); CAP]))[i] = value
                }
            }
        }
        Ok(())
    }
    pub fn allocated(&self) -> usize {
        match &self.data {
            Data::Dense(values) => values.len(),
            Data::Sparse(tiles) => CAP * tiles.iter().flatten().count(),
        }
    }

    /// A full one-tile halo covers all one-cell MAC interpolation stencils.
    pub fn work(&self, halo: bool) -> Vec<usize> {
        let dims = self.shape.tiles();
        let Data::Sparse(tiles) = &self.data else {
            return (0..dims.count()).collect();
        };
        let mut touched = vec![false; dims.count()];
        for (t, values) in tiles.iter().enumerate() {
            if values.is_none() {
                continue;
            }
            touched[t] = true;
            if halo {
                let p = dims.point(t);
                for x in -1..=1 {
                    let i = dims.neighbor(p, 0, x);
                    for y in -1..=1 {
                        let j = dims.neighbor(i, 1, y);
                        for z in -1..=1 {
                            touched[dims.index(dims.neighbor(j, 2, z))] = true
                        }
                    }
                }
            }
        }
        touched
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.then_some(i))
            .collect()
    }

    pub fn export(&self) -> Vec<Tile> {
        let mut result = vec![];
        for t in self.work(false) {
            let mut cells = vec![];
            for (index, p) in self.shape.points(t).enumerate() {
                let v = self.get(p);
                if v != Cell::default() {
                    cells.push(Voxel {
                        index: index as u8,
                        density_kg_m3: v.density,
                        temperature_delta_k: v.temperature,
                        velocity_delta_m_s: v.velocity,
                    })
                }
            }
            if !cells.is_empty() {
                result.push(Tile {
                    origin: self.shape.origin(t),
                    cells,
                })
            }
        }
        result
    }
}
