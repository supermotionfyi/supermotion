struct OutlineIn {
    @location(0) position: vec3f,
    @location(1) welded: vec4f,
}

struct OutlineOut {
    @builtin(position) clip: vec4f,
    @location(0) @interpolate(perspective, centroid) world: vec3f,
}

fn outline_vertex(model: mat4x4f, normal_matrix: mat3x3f, vertex: OutlineIn) -> OutlineOut {
    var out: OutlineOut;
    var world = model * vec4f(vertex.position, 1.0);
    let away = normalize_or(normal_matrix * vertex.welded.xyz, vec3f(0.0)) * length(vertex.welded.xyz);
    let clip_w = (frame.view_projection * world).w;
    let settings = draw.extra_params;
    let offset = min(settings.x * max(clip_w, 0.0), settings.y) * (1.0 + settings.z * vertex.welded.w);
    world = vec4f(world.xyz + away * offset, world.w);
    out.clip = frame.view_projection * world;
    out.world = world.xyz;
    return out;
}

@vertex
fn vs_outline(vertex: OutlineIn) -> OutlineOut {
    let normal_matrix = mat3x3f(draw.normal[0].xyz, draw.normal[1].xyz, draw.normal[2].xyz);
    return outline_vertex(draw.model, normal_matrix, vertex);
}

@vertex
fn vs_outline_instanced(vertex: OutlineIn, inst: InstanceIn) -> OutlineOut {
    let model = mat4x4f(inst.m0, inst.m1, inst.m2, inst.m3);
    return outline_vertex(model, mat3x3f(inst.n0, inst.n1, inst.n2), vertex);
}

fn shade_outline(world: vec3f) -> vec4f {
    var shaded = draw.color.xyz;
    if frame.fog.w > 0.0 {
        shaded = mix(shaded, frame.fog.xyz, fog_amount(world));
    }
    return vec4f(shaded, 1.0);
}

@fragment
fn fs_outline(input: OutlineOut) -> @location(0) vec4f {
    if clipped_by_scene(input.world) {
        discard;
    }
    return shade_outline(input.world);
}

@fragment
fn fs_outline_unclipped(input: OutlineOut) -> @location(0) vec4f {
    return shade_outline(input.world);
}
