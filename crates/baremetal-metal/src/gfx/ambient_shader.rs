// Ambient kernels used by the native Metal backend.

pub(super) const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

#if AMBIENT_DEPTH
using Depth = depth2d<float, access::read>;
float read_depth(Depth depth, uint2 p) { return depth.read(p); }
#else
using Depth = texture2d<float, access::read>;
float read_depth(Depth depth, uint2 p) { return depth.read(p).r; }
#endif

// Packed unsigned floats in R11G11B10. The uint view keeps the volume
// readable and writable even when Metal forbids read_write on the float view.
float air_channel(uint bits, uint mantissa) {
    uint unit = 1u << mantissa;
    uint exponent = bits >> mantissa;
    return ldexp(float((bits & (unit - 1)) + (exponent ? unit : 0)),
                 int(max(exponent, 1u)) - 15 - int(mantissa));
}
uint air_bits(float value, uint mantissa) {
    uint unit = 1u << mantissa;
    value = clamp(value, 0.0f, ldexp(float(2 * unit - 1), 15 - int(mantissa)));
    int exponent = max(int(floor(log2(max(value, 1e-15f)))) + 15, 0);
    uint significand = uint(rint(ldexp(value, 15 + int(mantissa) - max(exponent, 1))));
    return significand + (exponent ? (uint(exponent) - 1) * unit : 0);
}
float3 unpack_air(uint packed) {
    return float3(air_channel(packed & 2047, 6), air_channel((packed >> 11) & 2047, 6),
                  air_channel(packed >> 22, 5));
}
uint pack_air(float3 value) {
    return air_bits(value.r, 6) | (air_bits(value.g, 6) << 11) | (air_bits(value.b, 5) << 22);
}

kernel void scale_alpha_light(constant float &scale [[buffer(0)]],
    texture3d<uint, access::read_write> volume [[texture(0)]],
    uint3 at [[thread_position_in_grid]]) {
    uint value = 0;
    if (scale != 0.0f) value = pack_air(unpack_air(volume.read(at).x) * scale);
    volume.write(uint4(value), at);
}

#define CX 64
#define CY 36
#define CELLS 2304
#define PX 160
#define PY 90
#define FLOOR_AT (2 * CELLS + 1)
#define POINTS_VALID (FLOOR_AT + 1)
struct Estimate {
    float level; float strength; float radius; float near_z;
    float tan_y; float follow; float most; uint width;
    uint height; uint flat; float air_bound; uint slices;
    float jump; float fresh; float dt; float held;
    float mean_part; float turn; float least_part; float most_part;
    float sky_gain; float sky_least; float sky_power; float floor_r;
    float floor_g; float floor_b; uint sky_width; uint sky_height;
    float reflect_least;
};
// Cells: the light they send out (then, at CELLS, the slow mean), from
// CELLS + 1 on where they are, and at FLOOR_AT the least light any texel
// gets. POINTS_VALID records whether the gather has run.
// Three a point: red, green and blue, each a direction and a mean.
float luma(float3 c) { return dot(c, float3(0.2126f, 0.7152f, 0.0722f)); }

// Hold down the sun's own texels. The title lights the sun separately.
float3 sky_light(texture2d<float, access::read> sky, uint2 dimensions, float gain, float least, float power) {
    float3 total(0.0f);
    const uint n = 8;
    for (uint y = 0; y < n; y++) {
        for (uint x = 0; x < n; x++) {
            uint2 pixel = (uint2(x, y) * 2 + 1) * dimensions / (2 * n);
            total += clamp(sky.read(pixel).rgb, float3(0.0f), float3(8.0f));
        }
    }
    float3 mean = total / (n * n);
    float luminance = luma(mean);
    const float3 night(0.6f, 0.75f, 1.0f);
    float3 hue = mix(night, mix(float3(1.0f), mean / max(luminance, 1e-6f), 0.5f),
                     saturate(luminance / 0.05f));
    return hue * (gain * pow(max(luminance, 0.0f), power) + least);
}

// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen(Depth depth, constant Estimate &s, int2 p, float2 size) {
    float d = read_depth(depth, uint2(clamp(p, int2(0), int2(size) - 1)));
    float z = min(s.near_z / max(d, 1e-7f), 1000.0f);
    float2 ndc = ((float2)p + 0.5f) / size * 2.0f - 1.0f;
    return float3(ndc.x * s.tan_y * size.x / size.y * z, -ndc.y * s.tan_y * z, z);
}

float3 unpack(uint v) {
    return float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * exp2((float)(v >> 27) - 24.0f);
}
uint pack(float3 c) {
    c = clamp(c, float3(0.0f), float3(65408.0f));
    float top = max(c.r, max(c.g, c.b));
    int e = clamp((int)floor(log2(max(top, 1e-9f))) + 16, 0, 31);
    float scale = exp2((float)(24 - e));
    if (top * scale >= 511.5f) { e = min(e + 1, 31); scale = exp2((float)(24 - e)); }
    uint3 m = min(uint3(c * scale + 0.5f), uint3(511));
    return m.r | (m.g << 9) | (m.b << 18) | ((uint)e << 27);
}

kernel void keep_radiance(constant Estimate &s [[buffer(0)]],
    device float4 *cells [[buffer(1)]], texture2d<float, access::read> radiance [[texture(0)]],
    uint3 at [[thread_position_in_grid]]) {
    float3 sum = float3(0.0f);
    for (uint y = 0; y < 5; y++)
        for (uint x = 0; x < 5; x++) {
            uint2 p = (uint2)(((float2)at.xy + (float2(x, y) + 0.5f) / 5.0f) * float2(s.width, s.height) / float2(CX, CY));
            float3 c = radiance.read(p).rgb;
            // Neither negative, infinite nor a NaN (a comparison with one
            // is false).
            bool sane = c.r >= 0.0f && c.g >= 0.0f && c.b >= 0.0f && c.r < 65100.0f && c.g < 65100.0f && c.b < 65100.0f;
            if (!sane) c = float3(0.0f, 0.0f, 0.0f);
            // Lamps and glints count, but not for everything.
            sum += c / max(1.0f, luma(c) / 20.0f);
        }
    cells[(at.y * CX + at.x)] = float4(sum / 25.0f, 1.0f);
}

kernel void update_mean(constant Estimate &s [[buffer(0)]],
    device float4 *cells [[buffer(1)]], texture2d<float, access::read> sky [[texture(2)]],
    uint3 at [[thread_position_in_grid]]) {
    float3 sum = float3(0.0f);
    for (uint i = 0; i < CELLS; i++) sum += cells[i].rgb;
    float4 was = cells[CELLS];
    float3 mean = sum / CELLS;
    // (`jump` > 0: a change of more than that factor either way is
    // followed at once, as a new room is.)
    float a = max(luma(mean), 1e-5f), b = max(luma(was.rgb), 1e-5f);
    bool jumped = s.jump > 0.0f && max(a / b, b / a) > s.jump;
    // Its fourth part: seconds since the light around last jumped (from
    // 0.001; 0: nothing kept yet).
    float age = 0.001f;
    if (was.a > 0.0f && !jumped) {
        age = was.a + s.dt;
        mean = mix(was.rgb, mean, s.follow);
    }
    cells[CELLS] = float4(mean, age);
    // The floor: the least any texel gets, the light from what is not on
    // screen. A share of the constant stand-in's light: of its level and
    // colour, or (gain above 0) of the light that follows the sky dome, as
    // `crate::ambient_set::SOURCE` works it out.
    float3 least_light = float3(s.floor_r, s.floor_g, s.floor_b);
    if (s.sky_gain > 0.0f && s.sky_width > 0 && s.sky_height > 0) {
        least_light = sky_light(sky, uint2(s.sky_width, s.sky_height), s.sky_gain, s.sky_least, s.sky_power);
    }
    cells[FLOOR_AT] = float4(least_light, 1.0f);
}

kernel void place_cells(constant Estimate &s [[buffer(0)]],
    device float4 *cells [[buffer(1)]], Depth depth [[texture(1)]],
    uint3 at [[thread_position_in_grid]]) {
    if (cells[CELLS].w == 0.0f) return;
    float2 size = float2(s.width, s.height);
    float3 p = seen(depth, s, (int2)(((float2)at.xy + 0.5f) * size / float2(CX, CY)), size);
    cells[(CELLS + 1 + at.y * CX + at.x)] = float4(p, p.z * p.z);
}

kernel void gather_light(constant Estimate &s [[buffer(0)]],
    device float4 *cells [[buffer(1)]], Depth depth [[texture(1)]], device float4 *points [[buffer(2)]],
    uint3 at [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (cells[CELLS].w == 0.0f) return;
    const bool valid = at.x < PX && at.y < PY;
    float2 size = float2(s.width, s.height);
    float3 p = valid
        ? seen(depth, s, (int2)(((float2)at.xy + 0.5f) * size / float2(PX, PY)), size)
        : float3(0.0f);
    float r2 = 0.25f + 0.0025f * p.z * p.z;
    float whole = 0.0f;
    float3 toward(0.0f), light(0.0f), red(0.0f), green(0.0f), blue(0.0f);
    threadgroup float4 tile_pos[64];
    threadgroup float4 tile_rad[64];
    for (uint base = 0; base < CELLS; base += 64) {
        tile_rad[tid] = cells[base + tid];
        tile_pos[tid] = cells[CELLS + 1 + base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            for (uint j = 0; j < 64; j++) {
                float4 c = tile_pos[j];
                float3 L = tile_rad[j].rgb;
                float3 d = c.xyz - p;
                float dd = dot(d, d);
                float w = c.w / (dd + r2);
                float3 dir = d * rsqrt(dd + 0.25f * r2);
                whole += w;
                toward += w * dir;
                light += w * L;
                red += w * L.r * dir;
                green += w * L.g * dir;
                blue += w * L.b * dir;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!valid) return;
    if (all(at.xy == 0)) cells[POINTS_VALID] = float4(1.0f);
    whole = max(whole, 1e-6f);
    float inv_whole = 1.0f / whole;
    light *= inv_whole;
    toward *= inv_whole;
    uint at0 = (at.y * PX + at.x) * 3;
    points[at0] = float4(red * inv_whole - light.r * toward, light.r);
    points[at0 + 1] = float4(green * inv_whole - light.g * toward, light.g);
    points[at0 + 2] = float4(blue * inv_whole - light.b * toward, light.b);
}

kernel void raise_light(constant Estimate &s [[buffer(0)]],
    device const float4 *cells [[buffer(1)]], texture2d<uint, access::read_write> light [[texture(0)]], Depth depth [[texture(1)]], device const float4 *points [[buffer(2)]],
    uint3 at [[thread_position_in_grid]]) {
    if (at.x >= s.width || at.y >= s.height || cells[CELLS].w == 0.0f) return;
    float2 size = float2(s.width, s.height);
    int2 p = (int2)at.xy;
    float4 around = cells[CELLS];
    // Without the scene's depth: the slow mean alone.
    float3 found = around.rgb * s.level;
    // How open the texel is (1 without depth).
    float open = 1.0f;
    if (s.flat == 0 && cells[POINTS_VALID].x != 0.0f) {
        float3 c = seen(depth, s, p, size);
        float3 l = seen(depth, s, p + int2(-1, 0), size), r = seen(depth, s, p + int2(1, 0), size);
        float3 u = seen(depth, s, p + int2(0, -1), size), d = seen(depth, s, p + int2(0, 1), size);
        float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
        float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
        float3 n = normalize(cross(dy, dx) + float3(0.0f, 0.0f, -1e-9f));
        if (dot(n, c) > 0.0f) n = -n;
        // How open it is (as in beloooo's cd9f78ce).
        float px = min(s.radius * size.y / (2.0f * s.tan_y * c.z), 128.0f);
        float noise = fract(52.9829189f * fract(dot((float2)p, float2(0.06711056f, 0.00583715f))));
        if (s.strength > 0.0f && px >= 1.5f && c.z < 400.0f) {
            float shut = 0.0f;
            const int N = 12;
            for (int i = 0; i < N; i++) {
                float a = i * 2.399963f + noise * 6.2831853f;
                float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5f) / N) * px);
                float3 v = seen(depth, s, p + (int2)round(o), size) - c;
                float vv = dot(v, v);
                float over = dot(v, n) - 0.004f * c.z - 0.005f;
                shut += max(over, 0.0f) / sqrt(vv + 1e-6f) * saturate(1.0f - vv / (s.radius * s.radius));
            }
            open = saturate(1.0f - s.strength * 2.0f * shut / N);
        }
        // Between the four points around, those at its own depth first;
        // which four is dithered a little.
        float2 g = ((float2)p + 0.5f) / size * float2(PX, PY) - 0.5f + (noise - 0.5f) * 0.5f;
        int2 g0 = (int2)floor(g);
        float2 f = g - (float2)g0;
        float4 sr(0.0f), sg(0.0f), sb(0.0f);
        float sum = 0.0f;
        for (int k = 0; k < 4; k++) {
            int2 q = clamp(g0 + int2(k & 1, k >> 1), int2(0, 0), int2(PX - 1, PY - 1));
            float z = seen(depth, s, (int2)(((float2)q + 0.5f) * size / float2(PX, PY)), size).z;
            float bx = (k & 1) != 0 ? f.x : 1.0f - f.x;
            float by = (k >> 1) != 0 ? f.y : 1.0f - f.y;
            float w = (bx * by + 1e-3f) / (0.02f + abs(z - c.z) / c.z);
            uint at0 = (uint)(q.y * PX + q.x) * 3;
            sr += w * points[at0];
            sg += w * points[at0 + 1];
            sb += w * points[at0 + 2];
            sum += w;
        }
        float3 all = float3(sr.w, sg.w, sb.w) / sum;
        float3 lit = all + s.turn * float3(dot(sr.xyz, n), dot(sg.xyz, n), dot(sb.xyz, n)) / sum;
        lit = clamp(lit, s.least_part * all, s.most_part * all);
        found = mix(lit, around.rgb, s.mean_part) * s.level * open;
    }
    // No less than the floor, shaded as the estimate is.
    found = max(found, cells[FLOOR_AT].rgb * open);
    // What the program left counts as far as it can be true (`most` times
    // the estimate; 0: not at all): the sky's light outdoors, not the
    // blocks of other memory. For `fresh` seconds after the light around
    // jumped (a new room) it counts for no more than the estimate, then up
    // to `most` times it again: its history holds the place before.
    float3 written = found;
    if (s.most > 0.0f) {
        float3 was = unpack(light.read(at.xy).x);
        float bound = s.most;
        if (s.fresh > 0.0f) bound = mix(1.0f, s.most, saturate(around.a / s.fresh));
        float top = max(luma(found) * bound, 1e-6f);
        was *= min(1.0f, top / max(luma(was), 1e-6f));
        written = max(was, found);
    }
    light.write(uint4(pack(written)), at.xy);
}

// No more than a multiple of the light around: of the room as the last
// seconds showed it, and of the surface seen in this direction (towards a
// window the air outside may be as bright as the sky is).
kernel void bound_air(constant Estimate &s [[buffer(0)]],
    device const float4 *cells [[buffer(1)]], texture3d<uint, access::read_write> scattered [[texture(0)]], device const float4 *points [[buffer(2)]],
    uint3 at [[thread_position_in_grid]]) {
    if (at.x >= s.width || at.y >= s.height || at.z >= s.slices || cells[CELLS].w == 0.0f) return;
    uint2 q = min((uint2)(((float2)at.xy + 0.5f) / float2(s.width, s.height) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    float away = (float)at.z / (float)s.slices;
    float cap = s.air_bound * max(mix(luma(cells[CELLS].rgb), luma(seen_there), away), luma(cells[FLOOR_AT].rgb));
    float3 c = unpack_air(scattered.read(at).x);
    float has = luma(c);
    if (has > cap) scattered.write(uint4(pack_air(c * (cap / has))), at);
}

// Reflections: no brighter than a part of the light around the point seen
// there (the slow mean's part of it as for the light itself), and, with
// reflect_least, no darker than another part of it.
kernel void hold_reflections(constant Estimate &s [[buffer(0)]],
    device const float4 *cells [[buffer(1)]], texture2d<uint, access::read_write> light [[texture(0)]], device const float4 *points [[buffer(2)]],
    uint3 at [[thread_position_in_grid]]) {
    if (at.x >= s.width || at.y >= s.height || cells[POINTS_VALID].x == 0.0f) return;
    uint2 q = min((uint2)(((float2)at.xy + 0.5f) / float2(s.width, s.height) * float2(PX, PY)), uint2(PX - 1, PY - 1));
    uint at0 = (q.y * PX + q.x) * 3;
    float3 seen_there = float3(points[at0].w, points[at0 + 1].w, points[at0 + 2].w);
    float cap = max(luma(mix(seen_there, cells[CELLS].rgb, s.mean_part)) * s.level, luma(cells[FLOOR_AT].rgb)) * s.held;
    float3 there = unpack(light.read(at.xy).x);
    float has = luma(there);
    if (has > cap) {
        light.write(uint4(pack(there * (cap / has))), at.xy);
    } else if (s.reflect_least > 0.0f) {
        float3 around = mix(seen_there, cells[CELLS].rgb, s.mean_part) * s.level;
        if (luma(around) < luma(cells[FLOOR_AT].rgb)) around = cells[FLOOR_AT].rgb;
        float3 least = around * s.reflect_least;
        if (has < luma(least)) light.write(uint4(pack(least)), at.xy);
    }
}
struct Floor {
    float level; float tint_r; float tint_g; float tint_b;
    float strength; float radius; float near_z; float tan_y;
    float gain; float least; float held; float floor_part;
    float power; uint width; uint height; uint sky_width;
    uint sky_height;
};
// The light, from the sky's mean when it follows the sky (gain above 0).
float3 from_around(texture2d<float, access::read> sky, constant Floor &s) {
    if (s.gain <= 0.0f || s.sky_width == 0 || s.sky_height == 0) {
        return float3(s.tint_r, s.tint_g, s.tint_b) * s.level;
    }
    return sky_light(sky, uint2(s.sky_width, s.sky_height), s.gain, s.least, s.power);
}
// The point seen at a texel, in metres from the eye (x right, y up, z away).
float3 seen(Depth depth, constant Floor &s, int2 p, float2 size) {
    float d = read_depth(depth, uint2(clamp(p, int2(0), int2(size) - 1)));
    float z = s.near_z / max(d, 1e-7f);
    float2 ndc = ((float2)p + 0.5f) / size * 2.0f - 1.0f;
    return float3(ndc.x * s.tan_y * size.x / size.y * z, -ndc.y * s.tan_y * z, z);
}
// How much of the light from around reaches the texel: 1 in the open.
float open_to_light(Depth depth, constant Floor &s, int2 p, float2 size) {
    float3 c = seen(depth, s, p, size);
    if (c.z > 400.0f) return 1.0f;
    float3 l = seen(depth, s, p + int2(-1, 0), size), r = seen(depth, s, p + int2(1, 0), size);
    float3 u = seen(depth, s, p + int2(0, -1), size), d = seen(depth, s, p + int2(0, 1), size);
    float3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
    float3 dy = abs(u.z - c.z) < abs(d.z - c.z) ? c - u : d - c;
    float3 n = normalize(cross(dy, dx));
    if (dot(n, c) > 0.0f) n = -n;
    float px = s.radius * size.y / (2.0f * s.tan_y * c.z);
    if (px < 1.5f) return 1.0f;
    px = min(px, 128.0f);
    float jitter = fract(52.9829189f * fract(dot((float2)p, float2(0.06711056f, 0.00583715f))));
    float sum = 0.0f;
    const int N = 16;
    for (int i = 0; i < N; i++) {
        float a = i * 2.399963f + jitter * 6.2831853f;
        float2 o = float2(cos(a), sin(a)) * (sqrt((i + 0.5f) / N) * px);
        float3 v = seen(depth, s, p + (int2)round(o), size) - c;
        float vv = dot(v, v);
        float over = dot(v, n) - 0.004f * c.z - 0.005f;
        sum += max(over, 0.0f) / sqrt(vv + 1e-6f) * saturate(1.0f - vv / (s.radius * s.radius));
    }
    return saturate(1.0f - s.strength * 2.0f * sum / N);
}

kernel void constant_light(constant Floor &s [[buffer(0)]],
    texture2d<uint, access::read_write> light [[texture(0)]], Depth depth [[texture(1)]],
    texture2d<float, access::read> sky [[texture(2)]], uint3 at [[thread_position_in_grid]]) {
    if (at.x >= s.width || at.y >= s.height) return;
    float3 around = from_around(sky, s);
    // What the resolve left is not kept: without rays its inputs are never
    // written and it holds whatever their memory did (bright magenta on
    // translucent surfaces, blocks of colours indoors: the fork's run v6,
    // 2026-11-25).
    if (s.held > 0.0f) {
        // Reflections: no brighter than a part of the light around.
        const float3 LUMA = float3(0.2126f, 0.7152f, 0.0722f);
        float3 seen_there = unpack(light.read(at.xy).x);
        float most = dot(around, LUMA) * s.held;
        float has = dot(seen_there, LUMA);
        float3 floor_light = around * s.floor_part;
        if (has > most) light.write(uint4(pack(seen_there * (most / has))), at.xy);
        else if (has < dot(floor_light, LUMA)) light.write(uint4(pack(floor_light)), at.xy);
        return;
    }
    float open = 1.0f;
    if (s.strength > 0.0f) open = open_to_light(depth, s, (int2)at.xy, float2(s.width, s.height));
    float3 found = around * open;
    // Kept (held below 0, `BAREMETAL_AMBIENT_KEEP=1`): the resolve's own light where it is the
    // brighter, so the stand-in is only a floor under the title's indirect light.
    if (s.held < 0.0f) {
        const float3 LUMA = float3(0.2126f, 0.7152f, 0.0722f);
        float3 was = unpack(light.read(at.xy).x);
        // held = -(1 + cap): the kept light is no brighter than cap times the stand-in.
        float cap = -s.held - 1.0f;
        float lw = dot(was, LUMA);
        if (cap > 0.0f && lw > 0.0f) was *= min(1.0f, cap * dot(around, LUMA) / lw);
        if (all(isfinite(was)) && dot(was, LUMA) > dot(found, LUMA)) found = was;
    }
    light.write(uint4(pack(found)), at.xy);
}
"#;
