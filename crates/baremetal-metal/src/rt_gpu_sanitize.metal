#include <metal_stdlib>
using namespace metal;

// `BAREMETAL_RT_GPU_SANITIZE` (rt_gpu_sanitize.rs / bvh_metal.rs): the Float3 vertices
// of a bottom-level build or refit, checked on the GPU right before the
// build reads them. Shared with rt_gpu_sanitize.rs / bvh_metal.rs (`Params`, `RECORD_*`).
struct Params {
    uint vertex_skip;     // words from the vertex binding to vertex 0
    uint vertex_stride;   // words between two vertices
    uint vertex_count;
    uint triangle_count;
    uint index_skip;      // halfwords from the index binding to index 0
    uint index_kind;      // 0 none, 1 u16, 2 u32
    uint out_vertex_skip; // words from the output vertex binding
    uint out_index_skip;  // halfwords from the output index binding
    uint limit_bits;      // a vertex whose largest |coordinate| has more bits is bad
    uint record_skip;     // words from the record binding to this geometry's record
    uint flags;           // FLAG_STABLE_INDICES | FLAG_SKIP_VERTICES
    uint unused1;
};

constant uint FLAG_STABLE_INDICES = 1u;
constant uint FLAG_SKIP_VERTICES = 2u;

constant uint BAD_TRIS = 0;
constant uint BAD_VERTS = 1;
constant uint NONFINITE_VERTS = 2;
constant uint MAX_ABS = 3;
constant uint FIRST_GOOD = 4;
constant uint OOB_TRIS = 5;
constant uint NO_VERTEX = 0xffffffffu;
constant uint INF_BITS = 0x7f800000u;

static uint thread_index(uint2 at, uint2 grid) {
    return at.y * grid.x + at.x;
}

// The bits of a vertex's largest |coordinate|. Non-negative floats order as
// their bits, and an infinity or NaN has more bits than any finite value.
static uint abs_bits(device const uint *vertices, constant Params &p, uint v) {
    uint at = p.vertex_skip + v * p.vertex_stride;
    uint x = vertices[at] & 0x7fffffffu;
    uint y = vertices[at + 1] & 0x7fffffffu;
    uint z = vertices[at + 2] & 0x7fffffffu;
    return max(max(x, y), z);
}

// A vertex past the count (the title's index names memory the build is not
// given) or with a coordinate past the limit, infinite or NaN.
static bool bad_vertex(device const uint *vertices, constant Params &p, uint v) {
    return v >= p.vertex_count || abs_bits(vertices, p, v) > p.limit_bits;
}

// The vertex of corner `corner` (3 per triangle).
static uint corner_vertex(device const ushort *indices, constant Params &p, uint corner) {
    if (p.index_kind == 0) {
        return corner;
    }
    if (p.index_kind == 1) {
        return uint(indices[p.index_skip + corner]);
    }
    uint at = p.index_skip + 2 * corner;
    return uint(indices[at]) | (uint(indices[at + 1]) << 16);
}

// Counts into the geometry's record: bad triangles (and of them those naming
// a vertex past the count), bad and non-finite vertices, the largest
// |coordinate| (bits) and the first good vertex. Writes nothing else.
kernel void vf6_scan(device const uint *vertices [[buffer(0)]],
                     device const ushort *indices [[buffer(1)]],
                     device atomic_uint *records [[buffer(4)]],
                     constant Params &p [[buffer(5)]],
                     uint2 at [[thread_position_in_grid]],
                     uint2 grid [[threads_per_grid]]) {
    uint t = thread_index(at, grid);
    device atomic_uint *record = records + p.record_skip;
    if (t < p.vertex_count) {
        uint bits = abs_bits(vertices, p, t);
        // A load first: most threads find the maximum and the first good
        // vertex already past theirs and leave the word alone.
        if (bits > atomic_load_explicit(&record[MAX_ABS], memory_order_relaxed)) {
            atomic_fetch_max_explicit(&record[MAX_ABS], bits, memory_order_relaxed);
        }
        if (bits > p.limit_bits) {
            atomic_fetch_add_explicit(&record[BAD_VERTS], 1u, memory_order_relaxed);
            if (bits >= INF_BITS) {
                atomic_fetch_add_explicit(&record[NONFINITE_VERTS], 1u, memory_order_relaxed);
            }
        } else if (t < atomic_load_explicit(&record[FIRST_GOOD], memory_order_relaxed)) {
            atomic_fetch_min_explicit(&record[FIRST_GOOD], t, memory_order_relaxed);
        }
    }
    if (t < p.triangle_count) {
        bool bad = false;
        bool oob = false;
        for (uint k = 0; k < 3; ++k) {
            uint v = corner_vertex(indices, p, 3 * t + k);
            if (v >= p.vertex_count) {
                oob = true;
            } else if (abs_bits(vertices, p, v) > p.limit_bits) {
                bad = true;
            }
        }
        if (oob) {
            atomic_fetch_add_explicit(&record[OOB_TRIS], 1u, memory_order_relaxed);
        }
        if (bad || oob) {
            atomic_fetch_add_explicit(&record[BAD_TRIS], 1u, memory_order_relaxed);
        }
    }
}

// After `vf6_scan` of the same geometry (a barrier between): the sanitized
// copy the build reads. Vertices go out packed at 12 bytes; a bad one becomes
// the first good vertex of the geometry (the origin when it has none). A bad
// triangle collapses to one point: its first good corner, otherwise its first
// corner's copy (a good vertex or that anchor). Never NaN: Metal drops a NaN
// triangle from the structure for good, and a refit to clean vertices does
// not bring it back.
kernel void vf6_write(device const uint *vertices [[buffer(0)]],
                      device const ushort *indices [[buffer(1)]],
                      device uint *out_vertices [[buffer(2)]],
                      device ushort *out_indices [[buffer(3)]],
                      device const uint *records [[buffer(4)]],
                      constant Params &p [[buffer(5)]],
                      uint2 at [[thread_position_in_grid]],
                      uint2 grid [[threads_per_grid]]) {
    uint t = thread_index(at, grid);
    uint anchor = records[p.record_skip + FIRST_GOOD];
    // Re-validate anchor against concurrent writes between scan and write.
    if (anchor != NO_VERTEX && bad_vertex(vertices, p, anchor)) {
        anchor = NO_VERTEX;
    }
    if ((p.flags & FLAG_SKIP_VERTICES) == 0u && t < p.vertex_count) {
        uint from = t;
        uint triangle = t / 3;
        if (p.index_kind == 0 && triangle < p.triangle_count) {
            // Unindexed: the triangle's own three vertices collapse.
            uint first = NO_VERTEX;
            bool bad = false;
            for (uint k = 0; k < 3; ++k) {
                uint v = 3 * triangle + k;
                if (bad_vertex(vertices, p, v)) {
                    bad = true;
                } else if (first == NO_VERTEX) {
                    first = v;
                }
            }
            if (bad) {
                from = first == NO_VERTEX ? anchor : first;
            }
        } else if (bad_vertex(vertices, p, t)) {
            from = anchor;
        }
        uint out = p.out_vertex_skip + 3 * t;
        if (from == NO_VERTEX) {
            out_vertices[out] = 0u;
            out_vertices[out + 1] = 0u;
            out_vertices[out + 2] = 0u;
        } else {
            uint src = p.vertex_skip + from * p.vertex_stride;
            out_vertices[out] = vertices[src];
            out_vertices[out + 1] = vertices[src + 1];
            out_vertices[out + 2] = vertices[src + 2];
        }
    }
    if (p.index_kind != 0 && t < p.triangle_count) {
        uint v[3];
        if ((p.flags & FLAG_STABLE_INDICES) != 0u) {
            // Refittable geometry: keep index topology stable across build and
            // refit, only clamping out-of-bounds indices deterministically to 0.
            for (uint k = 0; k < 3; ++k) {
                uint idx = corner_vertex(indices, p, 3 * t + k);
                v[k] = idx < p.vertex_count ? idx : 0u;
            }
        } else {
            uint first = NO_VERTEX;
            bool bad = false;
            for (uint k = 0; k < 3; ++k) {
                v[k] = corner_vertex(indices, p, 3 * t + k);
                if (bad_vertex(vertices, p, v[k])) {
                    bad = true;
                } else if (first == NO_VERTEX) {
                    first = v[k];
                }
            }
            if (bad) {
                uint point = first != NO_VERTEX ? first : (v[0] < p.vertex_count ? v[0] : 0u);
                v[0] = point;
                v[1] = point;
                v[2] = point;
            }
        }
        for (uint k = 0; k < 3; ++k) {
            if (p.index_kind == 1) {
                out_indices[p.out_index_skip + 3 * t + k] = ushort(v[k]);
            } else {
                uint out = p.out_index_skip + 2 * (3 * t + k);
                out_indices[out] = ushort(v[k] & 0xffffu);
                out_indices[out + 1] = ushort(v[k] >> 16);
            }
        }
    }
}
