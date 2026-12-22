#version 450
// World-locked scene: a static grid sphere around the head plus a band of
// high-contrast stripes that slide along it. Head rotation and the stripe
// motion both show how well the compositor reprojects and extrapolates.
layout(push_constant) uniform PC {
    vec4 q;      // view orientation, xyzw
    vec4 tanLRUD; // tan of left, right, up, down half-angles
    vec4 misc;   // x time (s), y burn iterations
} pc;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 o;

vec3 rotate(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

void main() {
    vec3 v = normalize(vec3(mix(pc.tanLRUD.x, pc.tanLRUD.y, uv.x),
                            mix(pc.tanLRUD.z, pc.tanLRUD.w, uv.y), -1.0));
    vec3 d = rotate(pc.q, v);
    float lon = degrees(atan(d.x, -d.z));
    float lat = degrees(asin(clamp(d.y, -1.0, 1.0)));

    // static background: dim checker with bright grid lines every 15 deg
    vec2 cell = floor(vec2(lon, lat) / 15.0);
    float chk = mod(cell.x + cell.y, 2.0);
    vec3 col = mix(vec3(0.04, 0.05, 0.09), vec3(0.09, 0.10, 0.16), chk);
    vec2 g = abs(fract(vec2(lon, lat) / 15.0 + 0.5) - 0.5) * 15.0;
    col = mix(col, vec3(0.5, 0.55, 0.7), 1.0 - smoothstep(0.1, 0.35, min(g.x, g.y)));

    // moving band: black/white stripes sliding at 90 deg/s
    if (abs(lat) < 12.0) {
        float s = step(0.5, fract((lon - pc.misc.x * 90.0) / 10.0));
        col = vec3(s);
    }
    // a bright disc orbiting at 45 deg/s above the band
    float dl = mod(lon - pc.misc.x * -45.0 + 180.0, 360.0) - 180.0;
    if (length(vec2(dl, lat - 25.0)) < 5.0) col = vec3(1.0, 0.2, 0.1);

    // GPU load: a dependent chain the compiler cannot drop
    float acc = uv.x + uv.y;
    int n = int(pc.misc.y);
    for (int i = 0; i < n; i++) acc = fract(sin(acc * 12.9898 + float(i)) * 43758.5453);
    col += acc * 1e-4;
    o = vec4(col, 1.0);
}
