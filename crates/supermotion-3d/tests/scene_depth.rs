#![cfg(feature = "gpu")]

#[path = "support/graphics_card.rs"]
mod graphics_card;

use std::sync::Arc;

use glam::{Mat4, Vec2, Vec3, Vec4};
use graphics_card::device;
use supermotion_3d::gpu::GpuRenderer;
use supermotion_3d::{
    Assets, Blending, Dof, Environment, Error, Image, Material, ModelPart, Object, Result, Scene, ShaderMaterial,
    ShaderUniformKind, StencilState, Texture, ToneMapping, parse_scene, primitive,
};

const PROBE: &str = r#"
fn shade_custom(input: CustomInput) -> vec4f {
    let d = nsh_scene_depth();
    let behind = nsh_scene_behind(input.world);
    if d > 50.0 {
        return vec4f(0.0, 0.0, 1.0, 1.0);
    }
    let scale = select(1.25, 1.0, params.u.ortho > 0.5);
    let want = vec3f(input.world.xy * scale, -1.0);
    let depth_ok = abs(d - 5.0) < 0.01;
    let point_ok = distance(behind.xyz, want) < 0.02 && abs(behind.w - distance(want, input.world)) < 0.02;
    let raw = nsh_sample_depth(vec2f(0.25, 0.5)) < 1.0 && nsh_sample_depth(vec2f(0.9, 0.5)) == 1.0;
    if depth_ok && point_ok && raw && nsh_screen_size().x >= 64.0 {
        return vec4f(0.0, 1.0, 0.0, 1.0);
    }
    return vec4f(1.0, select(0.0, 0.5, depth_ok), 0.0, 1.0);
}
"#;

const THICKNESS: &str = r#"
fn shade_custom(input: CustomInput) -> vec4f {
    let thickness = nsh_scene_depth() - (input.eye.z - input.world.z);
    return vec4f(0.0, clamp(thickness / 2.0, 0.0, 1.0), 1.0, 1.0);
}
"#;

fn base_scene(antialias: u32) -> Scene {
    let mut scene = Scene::default();
    scene.environment = Environment::None;
    scene.tone_mapping = ToneMapping::Linear;
    scene.antialias = antialias;
    scene.background = Some(Vec4::new(0.0, 0.0, 0.0, 1.0));
    scene.camera.position = Vec3::new(0.0, 0.0, 4.0);
    scene.camera.target = Vec3::ZERO;
    scene.camera.fov_y_degrees = 45.0;
    scene
}

fn unlit(color: Vec4) -> Material {
    let mut material = Material::default();
    material.color = color;
    material.unlit = true;
    material
}

fn reading(wgsl: &str, ortho: bool) -> ShaderMaterial {
    let mut shader = ShaderMaterial::new(wgsl);
    shader.transparent = true;
    shader.scene_depth = true;
    shader.uniform_layout = vec![("ortho".to_owned(), ShaderUniformKind::Float)];
    shader.uniforms[0] = Vec4::new(f32::from(u8::from(ortho)), 0.0, 0.0, 0.0);
    shader
}

fn shaded(shader: ShaderMaterial) -> Material {
    let mut material = Material::default();
    material.shader = Some(Box::new(shader));
    material
}

fn mesh(kind: &str, args: &[f32], matrix: Mat4, material: Material) -> Result<Object> {
    Ok(Object::Mesh { mesh: Arc::new(primitive(kind, args)?), matrix, material })
}

fn at(x: f32, z: f32) -> Mat4 {
    Mat4::from_translation(Vec3::new(x, 0.0, z))
}

fn probe_scene(antialias: u32, ortho: bool) -> Result<Scene> {
    let mut scene = base_scene(antialias);
    if ortho {
        scene.camera.ortho_height = Some(4.0);
        scene.camera.ortho_width = Some(4.0);
    }
    scene.objects = vec![
        mesh("plane", &[2.0, 4.0], at(-1.0, -1.0), unlit(Vec4::new(1.0, 0.0, 0.0, 1.0)))?,
        mesh("plane", &[4.0, 4.0], Mat4::IDENTITY, shaded(reading(PROBE, ortho)))?,
    ];
    Ok(scene)
}

fn draw(renderer: &GpuRenderer, device: &wgpu::Device, queue: &wgpu::Queue, scene: &Scene) -> Result<Image> {
    renderer.encode_and_submit(scene, 64, 64)?.read(device, queue)
}

fn pixel(image: &Image, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * image.width + x) * 4) as usize;
    [image.rgba[i], image.rgba[i + 1], image.rgba[i + 2], image.rgba[i + 3]]
}

const FLOOR: [u8; 4] = [0, 255, 0, 255];
const OPEN: [u8; 4] = [0, 0, 255, 255];

#[test]
fn depth_and_point_behind_match_the_known_floor() -> Result<()> {
    let Some((device, queue)) = device() else {
        return Ok(());
    };
    let renderer = GpuRenderer::new(&device, &queue)?;
    for ortho in [false, true] {
        for antialias in [1, 2, 4] {
            let image = draw(&renderer, &device, &queue, &probe_scene(antialias, ortho)?)?;
            assert_eq!(pixel(&image, 24, 32), FLOOR, "ortho {ortho} antialias {antialias}");
            assert_eq!(pixel(&image, 44, 32), OPEN, "ortho {ortho} antialias {antialias}");
        }
    }
    Ok(())
}

#[test]
fn thickness_grows_from_the_shoreline_without_a_halo() -> Result<()> {
    let Some((device, queue)) = device() else {
        return Ok(());
    };
    let renderer = GpuRenderer::new(&device, &queue)?;
    for antialias in [1, 2, 4] {
        let mut scene = base_scene(antialias);
        scene.objects = vec![
            mesh("plane", &[8.0, 8.0], Mat4::from_rotation_y(0.5), unlit(Vec4::new(1.0, 0.0, 0.0, 1.0)))?,
            mesh("plane", &[8.0, 8.0], Mat4::IDENTITY, shaded(reading(THICKNESS, false)))?,
        ];
        let image = draw(&renderer, &device, &queue, &scene)?;
        let water: Vec<[u8; 4]> = (0..64).map(|x| pixel(&image, x, 32)).filter(|p| p[2] > 0).collect();
        assert!(water.len() > 20 && water.len() < 44, "antialias {antialias}: {}", water.len());
        let pure: Vec<u8> = water.iter().filter(|p| p[0] == 0).map(|p| p[1]).collect();
        assert!(pure[0] < 80 && pure[pure.len() - 1] > 180, "antialias {antialias}: {pure:?}");
        assert!(water.windows(2).all(|w| w[0][1] <= w[1][1].saturating_add(2)), "antialias {antialias}: {water:?}");
    }
    Ok(())
}

#[test]
fn copied_depth_keeps_transparent_surfaces_out() -> Result<()> {
    let Some((device, queue)) = device() else {
        return Ok(());
    };
    let renderer = GpuRenderer::new(&device, &queue)?;
    for antialias in [1, 2] {
        for stencil in [false, true] {
            let mut scene = probe_scene(antialias, false)?;
            let mut veil = unlit(Vec4::new(1.0, 1.0, 1.0, 0.5));
            veil.set_depth_write(Some(true));
            scene.objects.push(mesh("sphere", &[0.4], at(-0.75, -0.5), veil)?);
            if stencil {
                let mut marked = unlit(Vec4::new(1.0, 1.0, 1.0, 1.0));
                marked.set_stencil(Some(StencilState { ref_value: 1, ..StencilState::default() }));
                scene.objects.push(mesh("box", &[0.1, 0.1, 0.1], at(1.5, -3.0), marked)?);
            }
            let image = draw(&renderer, &device, &queue, &scene)?;
            assert_eq!(pixel(&image, 24, 32), FLOOR, "stencil {stencil} antialias {antialias}");
        }
    }
    Ok(())
}

#[test]
fn same_bytes_from_any_number_of_threads() -> Result<()> {
    let Some((device, queue)) = device() else {
        return Ok(());
    };
    let renderer = GpuRenderer::new(&device, &queue)?;
    let scene = probe_scene(2, false)?;
    let one = draw(&renderer, &device, &queue, &scene)?;
    for threads in [1, 2, 5, 8] {
        std::thread::scope(|scope| {
            let lanes: Vec<_> =
                (0..threads).map(|_| scope.spawn(|| draw(&renderer, &device, &queue, &scene))).collect();
            for lane in lanes {
                let image = lane.join().expect("thread").expect("the frame draws");
                assert!(image.rgba == one.rgba, "{threads} threads");
            }
        });
    }
    Ok(())
}

#[test]
fn draws_beside_soft_refraction_reflector_and_depth_of_field() -> Result<()> {
    let Some((device, queue)) = device() else {
        return Ok(());
    };
    let renderer = GpuRenderer::new(&device, &queue)?;
    for antialias in [1, 2] {
        let mut scene = probe_scene(antialias, false)?;
        let mut glass = Material::default();
        glass.transmission = 1.0;
        scene.objects.push(mesh("sphere", &[0.2], at(1.0, 0.5), glass)?);
        scene.objects.push(Object::Sprite {
            position: Vec3::new(0.8, -0.8, 0.5),
            size: Vec2::splat(0.5),
            center: Vec2::splat(0.5),
            rotation: 0.0,
            color: Vec4::ONE,
            size_attenuation: true,
            blending: Blending::Normal,
            depth_test: true,
            texture: None,
            matrix: Mat4::IDENTITY,
            axis_lock_y: false,
            soft: 0.5,
        });
        let mut additive = reading(THICKNESS, false);
        additive.transparent = false;
        let mut glow = shaded(additive);
        glow.blending = Blending::Additive;
        scene.objects.push(mesh("plane", &[0.3, 0.3], at(0.0, 0.2), glow)?);
        let plain = draw(&renderer, &device, &queue, &scene)?;
        assert_eq!(pixel(&plain, 24, 32), FLOOR, "antialias {antialias}");
        scene.objects.push(Object::Reflector {
            width: 4.0,
            depth: 4.0,
            matrix: Mat4::from_translation(Vec3::new(0.0, -1.5, 0.0)),
            color: Vec3::ONE,
            reflectivity: 0.5,
            fresnel: 0.5,
            roughness: 0.0,
        });
        let mut dof = Dof::default();
        dof.focus_distance = 4.0;
        dof.aperture = 0.1;
        scene.dof = Some(dof);
        draw(&renderer, &device, &queue, &scene)?;
    }
    Ok(())
}

#[test]
fn scene_depth_needs_a_see_through_shade_custom() -> Result<()> {
    let Some((device, queue)) = device() else {
        return Ok(());
    };
    let renderer = GpuRenderer::new(&device, &queue)?;
    let mut opaque = reading(PROBE, false);
    opaque.transparent = false;
    let mut surface = reading("fn surface(input: CustomInput, s: Surface) -> Surface { return s; }", false);
    surface.surface = true;
    for shader in [opaque, surface] {
        let mut scene = base_scene(1);
        scene.objects = vec![mesh("plane", &[1.0, 1.0], Mat4::IDENTITY, shaded(shader))?];
        let error = renderer.encode_and_submit(&scene, 16, 16).map(|_| ()).expect_err("rejected");
        assert!(error.message().contains("sceneDepth"), "{error}");
    }
    Ok(())
}

struct NoAssets;

impl Assets for NoAssets {
    fn model(&mut self, src: &str) -> Result<Arc<Vec<ModelPart>>> {
        Err(Error::new(format!("no model {src}")))
    }

    fn texture(&mut self, src: &str) -> Result<Arc<Texture>> {
        Err(Error::new(format!("no texture {src}")))
    }
}

#[test]
fn json_reads_scene_depth() -> Result<()> {
    let json = r#"{"camera":{"position":[0,0,4],"target":[0,0,0],"up":[0,1,0],"fov":45,"near":0.1,"far":100},"objects":[{"kind":"mesh","geometry":"plane","args":[1,1],"material":{"shader":{
        "wgsl":"fn shade_custom(input: CustomInput) -> vec4f { return vec4f(nsh_scene_depth()); }",
        "transparent":true,"sceneDepth":true}}}]}"#;
    let scene = parse_scene(json, &mut NoAssets)?;
    let Some(Object::Mesh { material, .. }) = scene.objects.first() else { panic!("no mesh") };
    assert!(material.shader.as_ref().is_some_and(|shader| shader.scene_depth));
    Ok(())
}
