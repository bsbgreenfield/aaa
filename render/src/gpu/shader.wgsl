struct Globals {
    view_proj: mat4x4<f32>,
    // xyz: direction towards the light, in world space
    light_dir: vec4<f32>,
};

// must match MAX_INSTANCES in gpu/mod.rs
const MAX_INSTANCES: u32 = 128u;

struct Instance {
    // model -> world; any scale must be uniform so the same matrix can carry normals
    model: mat4x4<f32>,
    color: vec3<f32>,
    // 0 = lit, 1 = flat colored (used so satellite markers are always visible)
    emissive: f32,
};

@group(0) @binding(0) var<uniform> globals: Globals;
// a uniform array rather than instance vertex attributes, which can't be matrices,
// or a storage buffer, which WebGL2 doesn't have
@group(0) @binding(1) var<uniform> instances: array<Instance, MAX_INSTANCES>;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) emissive: f32,
};

@vertex
fn vs_main(v: VertexIn, @builtin(instance_index) index: u32) -> VertexOut {
    let inst = instances[index];
    let world = inst.model * vec4<f32>(v.position, 1.0);
    var out: VertexOut;
    out.clip = globals.view_proj * world;
    // w = 0 drops the translation; the fragment shader renormalizes away the scale
    out.normal = (inst.model * vec4<f32>(v.normal, 0.0)).xyz;
    out.color = inst.color;
    out.emissive = inst.emissive;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let diffuse = max(dot(normalize(in.normal), globals.light_dir.xyz), 0.0);
    let lit = in.color * (0.08 + 0.92 * diffuse);
    return vec4<f32>(mix(lit, in.color, in.emissive), 1.0);
}
