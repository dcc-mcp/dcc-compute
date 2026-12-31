struct Params {
    radius_m: f32,
    cell_count: u32,
    query_count: u32,
    _pad: u32,
}

struct GpuParticle {
    x: f32,
    y: f32,
    z: f32,
    id: u32,
}

struct GpuCell {
    cx: i32,
    cy: i32,
    cz: i32,
    start: u32,
    end: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct GpuQuery {
    particle_idx: u32,
    cx: i32,
    cy: i32,
    cz: i32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> particles: array<GpuParticle>;
@group(0) @binding(2) var<storage, read> cells: array<GpuCell>;
@group(0) @binding(3) var<storage, read> order: array<u32>;
@group(0) @binding(4) var<storage, read> queries: array<GpuQuery>;
@group(0) @binding(5) var<storage, read_write> counts: array<u32>;
@group(0) @binding(6) var<storage, read_write> offsets: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_ids: array<u32>;

fn compare_coord(a: GpuCell, bx: i32, by: i32, bz: i32) -> i32 {
    if (a.cx != bx) {
        return select(-1, 1, a.cx > bx);
    }
    if (a.cy != by) {
        return select(-1, 1, a.cy > by);
    }
    if (a.cz != bz) {
        return select(-1, 1, a.cz > bz);
    }
    return 0;
}

fn find_cell(cx: i32, cy: i32, cz: i32) -> i32 {
    var lo: i32 = 0;
    var hi: i32 = i32(params.cell_count) - 1;
    loop {
        if (lo > hi) {
            break;
        }
        let mid: i32 = lo + ((hi - lo) / 2);
        let cmp: i32 = compare_coord(cells[u32(mid)], cx, cy, cz);
        if (cmp == 0) {
            return mid;
        }
        if (cmp < 0) {
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return -1;
}

fn is_neighbor(p: GpuParticle, q: GpuParticle, radius_m: f32) -> bool {
    let dx = (p.x - q.x) / radius_m;
    let dy = (p.y - q.y) / radius_m;
    let dz = (p.z - q.z) / radius_m;
    return (dx * dx + dy * dy + dz * dz) <= 1.0;
}

@compute @workgroup_size(64)
fn count_neighbors(@builtin(global_invocation_id) gid: vec3<u32>) {
    let qi = gid.x;
    if (qi >= params.query_count) {
        return;
    }
    let query = queries[qi];
    let p = particles[query.particle_idx];
    var total: u32 = 0u;
    for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
        for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
            for (var oz: i32 = -1; oz <= 1; oz = oz + 1) {
                let ci = find_cell(query.cx + ox, query.cy + oy, query.cz + oz);
                if (ci < 0) {
                    continue;
                }
                let cell = cells[u32(ci)];
                for (var k: u32 = cell.start; k < cell.end; k = k + 1u) {
                    let j = order[k];
                    if (j == query.particle_idx) {
                        continue;
                    }
                    if (is_neighbor(p, particles[j], params.radius_m)) {
                        total = total + 1u;
                    }
                }
            }
        }
    }
    counts[qi] = total;
}

@compute @workgroup_size(64)
fn write_neighbors(@builtin(global_invocation_id) gid: vec3<u32>) {
    let qi = gid.x;
    if (qi >= params.query_count) {
        return;
    }
    let query = queries[qi];
    let p = particles[query.particle_idx];
    var write_pos: u32 = offsets[qi];
    let limit: u32 = offsets[qi + 1u];
    for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
        for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
            for (var oz: i32 = -1; oz <= 1; oz = oz + 1) {
                let ci = find_cell(query.cx + ox, query.cy + oy, query.cz + oz);
                if (ci < 0) {
                    continue;
                }
                let cell = cells[u32(ci)];
                for (var k: u32 = cell.start; k < cell.end; k = k + 1u) {
                    let j = order[k];
                    if (j == query.particle_idx) {
                        continue;
                    }
                    let q = particles[j];
                    if (is_neighbor(p, q, params.radius_m)) {
                        if (write_pos < limit) {
                            out_ids[write_pos] = q.id;
                            write_pos = write_pos + 1u;
                        }
                    }
                }
            }
        }
    }
}
