use std::sync::Arc;

use glam::{Mat4, Vec3};
use supermotion_3d::{
    Assets, Error, Image, Mesh, ModelPart, Object, Result, Scene, Texture, parse_scene, primitive, render,
    render_outputs,
};

const SIZE: u32 = 200;
const INK: [u8; 4] = [255, 0, 0, 255];
const FILL: [u8; 4] = [0, 255, 0, 255];
const BACK: [u8; 4] = [0, 0, 255, 255];
const OUTLINE: &str = r##""meshOutline":{"width":4,"color":[1,0,0]}"##;
const PAINT: &str = r##""material":{"unlit":true,"color":[0,1,0]}"##;

struct Files;

impl Assets for Files {
    fn model(&mut self, src: &str) -> Result<Arc<Vec<ModelPart>>> {
        let faces = faces()?;
        let mut paint = supermotion_3d::Material::default();
        paint.unlit = true;
        paint.color = glam::Vec4::new(0.0, 1.0, 0.0, 1.0);
        let part = |mesh: &Arc<Mesh>| ModelPart {
            mesh: mesh.clone(),
            matrix: Mat4::IDENTITY,
            material: paint.clone(),
            ..ModelPart::default()
        };
        let mut parts: Vec<ModelPart> = faces.iter().map(part).collect();
        if src == "glass" {
            parts.truncate(1);
            parts[0].material.transmission = 1.0;
            parts[0].material.unlit = false;
        }
        Ok(Arc::new(parts))
    }

    fn texture(&mut self, src: &str) -> Result<Arc<Texture>> {
        Err(Error::new(format!("no texture {src}")))
    }
}

fn faces() -> Result<Vec<Arc<Mesh>>> {
    let cube = primitive("box", &[1.0, 1.0, 1.0])?;
    Ok(cube
        .indices
        .chunks(6)
        .map(|face| {
            let mut mesh = Mesh::default();
            for (next, &index) in face.iter().enumerate() {
                mesh.positions.push(cube.positions[index as usize]);
                mesh.normals.push(cube.normals[index as usize]);
                mesh.indices.push(next as u32);
            }
            Arc::new(mesh)
        })
        .collect())
}

fn matrix(matrix: Mat4) -> String {
    format!("{:?}", matrix.to_cols_array())
}

fn scene_at(distance: f32, antialias: u32, objects: &str, extra: &str) -> Result<Scene> {
    parse_scene(
        &format!(
            r##"{{"camera":{{"position":[0,0,{distance}],"target":[0,0,0],"up":[0,1,0],"fov":45,"near":0.1,"far":100}},"environment":"none","background":[0,0,1],"toneMapping":"linear","antialias":{antialias}{extra},"objects":[{objects}]}}"##
        ),
        &mut Files,
    )
}

fn scene(objects: &str) -> Result<Scene> {
    scene_at(4.0, 1, objects, "")
}

fn cube(at: Mat4, more: &str) -> String {
    format!(r#"{{"kind":"mesh","component":"Mesh","geometry":"box","args":[1,1,1],"matrix":{},{more}}}"#, matrix(at))
}

fn model(src: &str, at: Mat4, more: &str) -> String {
    format!(r#"{{"kind":"model","component":"Mesh","src":"{src}","matrix":{},{more}}}"#, matrix(at))
}

fn pixel(image: &Image, x: u32, y: u32) -> [u8; 4] {
    let at = ((y * image.width + x) * 4) as usize;
    [image.rgba[at], image.rgba[at + 1], image.rgba[at + 2], image.rgba[at + 3]]
}

fn reddish(pixel: [u8; 4]) -> bool {
    pixel[0] > 127 && pixel[1] < 128 && pixel[2] < 128
}

fn count(image: &Image, colour: [u8; 4]) -> usize {
    image.rgba.chunks(4).filter(|pixel| *pixel == colour).count()
}

fn ring_widths(image: &Image) -> [usize; 4] {
    let middle = SIZE / 2;
    let run = |step: &dyn Fn(u32) -> [u8; 4]| (0..middle).map(step).filter(|&pixel| reddish(pixel)).count();
    [
        run(&|i| pixel(image, i, middle)),
        run(&|i| pixel(image, SIZE - 1 - i, middle)),
        run(&|i| pixel(image, middle, i)),
        run(&|i| pixel(image, middle, SIZE - 1 - i)),
    ]
}

fn turned() -> Mat4 {
    Mat4::from_rotation_x(0.6) * Mat4::from_rotation_y(0.7)
}

#[test]
fn a_box_gets_a_closed_ring_of_the_asked_width_at_any_distance_and_antialias() -> Result<()> {
    for (distance, antialias) in [(4.0, 1), (7.0, 1), (4.0, 2), (4.0, 4)] {
        let scene = scene_at(distance, antialias, &cube(Mat4::IDENTITY, &format!("{PAINT},{OUTLINE}")), "")?;
        let image = render(&scene, SIZE, SIZE, 0)?;
        for width in ring_widths(&image) {
            assert!((3..=5).contains(&width), "{width} px of ink at distance {distance}, antialias {antialias}");
        }
        assert_eq!(pixel(&image, SIZE / 2, SIZE / 2), FILL);
        let first = (0..SIZE).find(|&i| pixel(&image, i, i) != BACK).expect("the diagonal meets the box");
        assert!(reddish(pixel(&image, first + 1, first + 1)), "the corner is open at antialias {antialias}");
    }
    Ok(())
}

#[test]
fn parts_of_one_model_share_normals_across_hard_edges() -> Result<()> {
    let more = format!("{PAINT},{OUTLINE}");
    let whole = render(&scene(&cube(turned(), &more))?, SIZE, SIZE, 0)?;
    let parts = render(&scene(&model("faces", turned(), OUTLINE))?, SIZE, SIZE, 0)?;
    assert!(count(&whole, INK) > 500);
    let differing = whole.rgba.chunks(4).zip(parts.rgba.chunks(4)).filter(|(a, b)| a != b).count();
    assert!(differing <= 4, "{differing} pixels differ between one mesh and six parts");
    Ok(())
}

#[test]
fn a_bent_model_is_welded_after_the_bend() -> Result<()> {
    let bend = format!(
        r#""deform":[{{"matrix":{},"steps":[{{"kind":"bend","at":[-0.5,0,0],"along":[1,0,0],"toward":[0,0,1],"angle":40,"length":1}}]}}],{PAINT},{OUTLINE}"#,
        matrix(Mat4::IDENTITY)
    );
    let whole = render(&scene(&cube(turned(), &bend))?, SIZE, SIZE, 0)?;
    let parts = render(&scene(&model("faces", turned(), &bend))?, SIZE, SIZE, 0)?;
    assert!(count(&whole, INK) > 300);
    let differing = whole.rgba.chunks(4).zip(parts.rgba.chunks(4)).filter(|(a, b)| a != b).count();
    assert!(differing <= 4, "{differing} pixels differ between one mesh and six parts");
    Ok(())
}

#[test]
fn shadows_are_the_same_outside_the_ink() -> Result<()> {
    let light = r#","shadows":true,"lights":[{"kind":"directional","position":[2,5,3],"target":[0,0,0],"intensity":2,"castShadow":true}]"#;
    let floor = cube(
        Mat4::from_translation(Vec3::new(0.0, -1.2, 0.0)) * Mat4::from_scale(Vec3::new(6.0, 0.2, 4.0)),
        r#""material":{"color":[0.6,0.6,0.6]}"#,
    );
    let draw = |more: &str| -> Result<Image> {
        let boxed = cube(turned(), &format!("{PAINT}{more}"));
        render(&scene_at(4.0, 1, &format!("{boxed},{floor}"), light)?, SIZE, SIZE, 0)
    };
    let (off, on) = (draw("")?, draw(&format!(",{OUTLINE}"))?);
    let moved = off.rgba.chunks(4).zip(on.rgba.chunks(4)).filter(|(off, on)| off != on && **on != INK).count();
    assert!(count(&on, INK) > 200);
    assert_eq!(moved, 0);
    Ok(())
}

#[test]
fn a_mesh_outline_skips_glass_and_an_explicit_one_is_refused() -> Result<()> {
    let glass = render(&scene(&model("glass", turned(), OUTLINE))?, SIZE, SIZE, 0)?;
    assert_eq!(count(&glass, INK), 0);
    let blend = cube(Mat4::IDENTITY, &format!(r#""material":{{"opacity":0.5}},{OUTLINE}"#));
    assert_eq!(count(&render(&scene(&blend)?, SIZE, SIZE, 0)?, INK), 0);
    for material in [
        r#""transmission":1"#,
        r#""alphaMode":"mask""#,
        r#""alphaMode":"blend""#,
        r#""wireframe":true"#,
        r#""blending":"additive""#,
    ] {
        let object = cube(Mat4::IDENTITY, &format!(r#""material":{{{material},"outline":{{"width":4}}}}"#));
        let error = scene(&object).and_then(|scene| render(&scene, SIZE, SIZE, 0)).map(|_| ()).unwrap_err();
        assert!(error.message().contains("outline"), "{material}: {error}");
    }
    Ok(())
}

#[test]
fn outline_false_and_a_material_outline_win_over_the_mesh() -> Result<()> {
    let off = cube(Mat4::IDENTITY, &format!(r#""material":{{"unlit":true,"outline":false}},{OUTLINE}"#));
    assert_eq!(count(&render(&scene(&off)?, SIZE, SIZE, 0)?, INK), 0);
    let own =
        format!(r##""material":{{"unlit":true,"color":[0,1,0],"outline":{{"width":10,"color":[1,0,0]}}}},{OUTLINE}"##);
    let image = render(&scene(&cube(Mat4::IDENTITY, &own))?, SIZE, SIZE, 0)?;
    assert!(ring_widths(&image).iter().all(|&width| width >= 9), "{:?}", ring_widths(&image));
    let overridden = format!(
        r#""materialOverrides":{{"0":{{"outline":false}},"1":{{"outline":false}},"2":{{"outline":false}},"3":{{"outline":false}},"4":{{"outline":false}},"5":{{"outline":false}}}},{OUTLINE}"#
    );
    let image = render(&scene(&model("faces", turned(), &overridden))?, SIZE, SIZE, 0)?;
    assert_eq!(count(&image, INK), 0);
    Ok(())
}

#[test]
fn the_ink_obeys_color_write_and_the_stencil_test() -> Result<()> {
    for material in [r#""colorWrite":false"#, r#""stencil":{"func":"never"}"#] {
        let object = cube(turned(), &format!(r#""material":{{"unlit":true,{material}}},{OUTLINE}"#));
        assert_eq!(count(&render(&scene(&object)?, SIZE, SIZE, 0)?, INK), 0, "{material}");
    }
    let passing = cube(turned(), &format!(r#""material":{{"unlit":true,"stencil":{{"func":"always"}}}},{OUTLINE}"#));
    assert!(count(&render(&scene(&passing)?, SIZE, SIZE, 0)?, INK) > 300);
    Ok(())
}

#[test]
fn fur_keeps_the_base_material_outline_choice() -> Result<()> {
    let fur = r#""fur":{"length":0.1,"shells":4}"#;
    let off = cube(Mat4::IDENTITY, &format!(r#""material":{{"outline":false}},{fur},{OUTLINE}"#));
    assert!(
        scene(&off)?
            .objects
            .iter()
            .all(|object| !matches!(object, Object::Mesh { material, .. } if material.outline().is_some()))
    );
    let own = cube(Mat4::IDENTITY, &format!(r#""material":{{"outline":{{"width":4}}}},{fur}"#));
    let inked = scene(&own)?
        .objects
        .iter()
        .filter(|object| matches!(object, Object::Mesh { material, .. } if material.outline().is_some()))
        .count();
    assert_eq!(inked, 1);
    Ok(())
}

#[derive(Default)]
struct Keyed(usize, Option<Arc<Vec<ModelPart>>>);

impl Assets for Keyed {
    fn model(&mut self, src: &str) -> Result<Arc<Vec<ModelPart>>> {
        if self.1.is_none() {
            self.1 = Some(Files.model(src)?);
        }
        Ok(self.1.clone().expect("a loaded model"))
    }

    fn texture(&mut self, src: &str) -> Result<Arc<Texture>> {
        Files.texture(src)
    }

    fn mesh(&mut self, _: supermotion_3d::MeshKey, build: &mut dyn FnMut() -> Result<Mesh>) -> Result<Arc<Mesh>> {
        self.0 += 1;
        build().map(Arc::new)
    }
}

#[test]
fn a_coloured_primitive_is_only_cached_when_an_outline_is_on() -> Result<()> {
    let colors = format!(r#""colors":[{}]"#, vec!["[1,0,0,1]"; 24].join(","));
    let lookups = |more: &str| -> Result<usize> {
        let mut assets = Keyed::default();
        let object = cube(Mat4::IDENTITY, &format!("{colors},{more}"));
        parse_scene(
            &format!(
                r#"{{"camera":{{"position":[0,0,4],"target":[0,0,0],"up":[0,1,0],"fov":45,"near":0.1,"far":100}},"environment":"none","objects":[{object}]}}"#
            ),
            &mut assets,
        )?;
        Ok(assets.0)
    };
    assert_eq!(lookups(OUTLINE)?, 2);
    assert_eq!(lookups(r#""meshOutline":false"#)?, 1);
    assert_eq!(lookups(r#""material":{"outline":false}"#)?, 1);
    Ok(())
}

#[test]
fn a_subdivided_model_is_hashed_once_unless_the_cut_or_the_pose_needs_a_rest() -> Result<()> {
    let lookups = |more: &str| -> Result<usize> {
        let mut assets = Keyed::default();
        let object = model("faces", Mat4::IDENTITY, &format!(r#""subdivide":1{more}"#));
        parse_scene(
            &format!(
                r#"{{"camera":{{"position":[0,0,4],"target":[0,0,0],"up":[0,1,0],"fov":45,"near":0.1,"far":100}},"environment":"none","objects":[{object}]}}"#
            ),
            &mut assets,
        )?;
        Ok(assets.0)
    };
    let plain = lookups("")?;
    assert_eq!(plain, 6);
    assert_eq!(lookups(r#","meshOutline":false"#)?, plain, "an outline that is off read the rest pose");
    assert_eq!(lookups(&format!(",{OUTLINE}"))?, plain, "the rest pose of a still model was hashed again");
    let moved = r#","nodeOverrides":{"1":{"position":[1,0,0]}}"#;
    assert_eq!(lookups(&format!("{moved},{OUTLINE}"))?, plain, "the rest pose of a moved part was hashed again");
    Ok(())
}

#[test]
fn max_width_caps_the_ink_in_world_units() -> Result<()> {
    let capped = format!(r##"{PAINT},"meshOutline":{{"width":20,"color":[1,0,0],"maxWidth":0.02}}"##);
    let image = render(&scene(&cube(Mat4::IDENTITY, &capped))?, SIZE, SIZE, 0)?;
    assert!(ring_widths(&image).iter().all(|&width| (1..=3).contains(&width)), "{:?}", ring_widths(&image));
    let varied = format!(r##"{PAINT},"meshOutline":{{"width":6,"color":[1,0,0],"variation":0.9}}"##);
    let plain = render(
        &scene(&cube(turned(), &format!(r##"{PAINT},"meshOutline":{{"width":6,"color":[1,0,0]}}"##)))?,
        SIZE,
        SIZE,
        0,
    )?;
    assert_ne!(render(&scene(&cube(turned(), &varied))?, SIZE, SIZE, 0)?.rgba, plain.rgba);
    Ok(())
}

#[test]
fn mirrored_and_instanced_meshes_ink_outside_the_fill() -> Result<()> {
    let mirrored = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    let image = render(&scene(&cube(mirrored, &format!("{PAINT},{OUTLINE}")))?, SIZE, SIZE, 0)?;
    assert!(ring_widths(&image).iter().all(|&width| (3..=5).contains(&width)), "{:?}", ring_widths(&image));
    assert_eq!(pixel(&image, SIZE / 2, SIZE / 2), FILL);
    let instances = format!(
        r#""instances":{{"matrices":[{},{}]}},{PAINT},{OUTLINE}"#,
        matrix(Mat4::from_translation(Vec3::new(-0.8, 0.0, 0.0))),
        matrix(Mat4::from_translation(Vec3::new(0.8, 0.0, 0.0)) * mirrored),
    );
    let pair = scene(&cube(Mat4::IDENTITY, &instances))?;
    assert!(matches!(pair.objects[..], [Object::InstancedMesh { .. }]));
    let image = render(&pair, SIZE, SIZE, 0)?;
    let runs = (0..SIZE).fold((0, false), |(runs, on), x| {
        let ink = reddish(pixel(&image, x, SIZE / 2));
        (runs + usize::from(ink && !on), ink)
    });
    assert!(runs.0 >= 4, "{} runs of ink across two boxes", runs.0);
    Ok(())
}

#[test]
fn data_outputs_and_shadows_do_not_see_the_ink() -> Result<()> {
    let outputs = r#","outputs":{"depth":{"kind":"depth","near":1,"far":8},"normal":"normal","id":"objectId","matte":{"kind":"matte","ids":[3]}}"#;
    let draw = |more: &str| -> Result<Vec<Image>> {
        let mut scene = scene_at(4.0, 2, &cube(turned(), &format!(r#""objectId":3,{PAINT}{more}"#)), outputs)?;
        scene.antialias = 2;
        render_outputs(&[&scene], SIZE, SIZE, 0)
    };
    let (off, on) = (draw("")?, draw(&format!(",{OUTLINE}"))?);
    assert_eq!(off.len(), 5);
    assert_ne!(off[0].rgba, on[0].rgba);
    for (index, (off, on)) in off.iter().zip(&on).enumerate().skip(1) {
        assert_eq!(off.rgba, on.rgba, "output {index} changed");
    }
    Ok(())
}

#[test]
fn the_same_bytes_come_out_for_any_thread_count() -> Result<()> {
    let scene = scene_at(4.0, 4, &model("faces", turned(), OUTLINE), "")?;
    let one = render(&scene, SIZE, SIZE, 1)?;
    assert!(count(&one, INK) > 100);
    for threads in [2, 7] {
        assert_eq!(render(&scene, SIZE, SIZE, threads)?.rgba, one.rgba);
    }
    Ok(())
}

#[test]
fn path_tracing_refuses_an_outline() -> Result<()> {
    let object = cube(Mat4::IDENTITY, &format!("{PAINT},{OUTLINE}"));
    let error = scene_at(4.0, 1, &object, r#","quality":{"mode":"path","samples":4}"#)
        .and_then(|scene| render(&scene, SIZE, SIZE, 0))
        .map(|_| ())
        .unwrap_err();
    assert!(error.message().contains("outline"), "{error}");
    Ok(())
}

#[cfg(feature = "gpu")]
#[path = "support/graphics_card.rs"]
mod graphics_card;

#[cfg(feature = "gpu")]
mod gpu {
    use super::*;
    use supermotion_3d::gpu::GpuRenderer;

    fn renderer() -> Result<Option<GpuRenderer>> {
        super::graphics_card::device().map(|(device, queue)| GpuRenderer::new(&device, &queue)).transpose()
    }

    fn shot(gpu: &GpuRenderer, scene: &Scene) -> Result<Image> {
        gpu.read_image(&gpu.encode_and_submit(scene, SIZE, SIZE)?)
    }

    fn differing(a: &Image, b: &Image, by: u8) -> usize {
        a.rgba
            .chunks(4)
            .zip(b.rgba.chunks(4))
            .filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| a.abs_diff(*b) > by))
            .count()
    }

    #[test]
    fn the_gpu_draws_the_same_ink_as_the_cpu() -> Result<()> {
        let Some(gpu) = renderer()? else { return Ok(()) };
        let mirrored = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        let instances = format!(
            r#""instances":{{"matrices":[{},{}]}},{PAINT},{OUTLINE}"#,
            matrix(Mat4::from_translation(Vec3::new(-0.8, 0.0, 0.0))),
            matrix(Mat4::from_translation(Vec3::new(0.8, 0.0, 0.0)) * mirrored),
        );
        let flat = format!(r##""material":{{"unlit":true,"color":[0,1,0],"flatShading":true}},{OUTLINE}"##);
        let scenes = [
            scene(&cube(turned(), &format!("{PAINT},{OUTLINE}")))?,
            scene(&cube(mirrored * turned(), &format!("{PAINT},{OUTLINE}")))?,
            scene(&cube(turned(), &flat))?,
            scene(&cube(Mat4::IDENTITY, &instances))?,
            scene(&model("faces", turned(), OUTLINE))?,
            scene_at(4.0, 4, &cube(turned(), &format!("{PAINT},{OUTLINE}")), "")?,
        ];
        for (index, scene) in scenes.iter().enumerate() {
            let (cpu, drawn) = (render(scene, SIZE, SIZE, 0)?, shot(&gpu, scene)?);
            let (ink, theirs) = (count(&drawn, INK), count(&cpu, INK));
            assert!(ink > 200, "scene {index}: {ink} pixels of ink");
            let (by, most) = if scene.antialias == 1 { (8, 60) } else { (80, 0) };
            let off = differing(&cpu, &drawn, by);
            assert!(off <= most, "scene {index}: {off} pixels differ, ink {ink} against {theirs}");
            assert_eq!(shot(&gpu, scene)?.rgba, drawn.rgba, "scene {index}");
        }
        Ok(())
    }

    #[test]
    fn the_gpu_ink_obeys_color_write_and_the_stencil_test() -> Result<()> {
        let Some(gpu) = renderer()? else { return Ok(()) };
        for material in [r#""colorWrite":false"#, r#""stencil":{"func":"never"}"#] {
            let object = cube(turned(), &format!(r#""material":{{"unlit":true,{material}}},{OUTLINE}"#));
            assert_eq!(count(&shot(&gpu, &scene(&object)?)?, INK), 0, "{material}");
        }
        Ok(())
    }

    #[test]
    fn hulls_between_other_instanced_draws_keep_their_own_streams() -> Result<()> {
        let Some(gpu) = renderer()? else { return Ok(()) };
        let pair = |y: f32| {
            format!(
                r#""instances":{{"matrices":[{},{}]}}"#,
                matrix(Mat4::from_translation(Vec3::new(-0.8, y, 0.0)) * turned()),
                matrix(Mat4::from_translation(Vec3::new(0.8, y, 0.0))),
            )
        };
        let small = Mat4::from_scale(Vec3::splat(0.5));
        let objects = [
            cube(Mat4::IDENTITY, &format!("{},{PAINT},{OUTLINE}", pair(1.2))),
            cube(Mat4::IDENTITY, &format!("{},{PAINT}", pair(-1.2))),
            cube(Mat4::from_translation(Vec3::new(-0.6, 0.0, 0.0)) * small, &format!("{PAINT},{OUTLINE}")),
            cube(Mat4::from_translation(Vec3::new(0.6, 0.0, 0.0)) * small, &format!("{PAINT},{OUTLINE}")),
        ]
        .join(",");
        let scene = scene_at(6.0, 1, &objects, "")?;
        let (cpu, drawn) = (render(&scene, SIZE, SIZE, 0)?, shot(&gpu, &scene)?);
        assert!(count(&drawn, INK) > 200);
        let off = differing(&cpu, &drawn, 8);
        assert!(off <= 120, "{off} pixels differ");
        Ok(())
    }

    #[test]
    fn a_scene_without_an_outline_builds_nothing_for_it() -> Result<()> {
        let Some(gpu) = renderer()? else { return Ok(()) };
        shot(&gpu, &scene(&cube(turned(), PAINT))?)?;
        assert_eq!(gpu.outline_pipeline_stats(), (false, 0));
        shot(&gpu, &scene(&cube(turned(), &format!("{PAINT},{OUTLINE}")))?)?;
        shot(&gpu, &scene(&cube(Mat4::IDENTITY, &format!("{PAINT},{OUTLINE}")))?)?;
        assert_eq!(gpu.outline_pipeline_stats(), (true, 1));
        Ok(())
    }

    #[test]
    fn gpu_data_outputs_reflections_and_depth_of_field_take_the_outline() -> Result<()> {
        let Some(gpu) = renderer()? else { return Ok(()) };
        let outputs = r#","outputs":{"depth":{"kind":"depth","near":1,"far":8},"normal":"normal","id":"objectId","matte":{"kind":"matte","ids":[3]}}"#;
        let draw = |more: &str| -> Result<Vec<Image>> {
            let scene = scene_at(4.0, 4, &cube(turned(), &format!(r#""objectId":3,{PAINT}{more}"#)), outputs)?;
            let images = gpu.encode_and_submit_outputs(&[&scene], SIZE, SIZE)?;
            images.iter().map(|image| gpu.read_image(image)).collect()
        };
        let (off, on) = (draw("")?, draw(&format!(",{OUTLINE}"))?);
        assert_eq!(off.len(), 5);
        assert_ne!(off[0].rgba, on[0].rgba);
        for (index, (off, on)) in off.iter().zip(&on).enumerate().skip(1) {
            assert_eq!(off.rgba, on.rgba, "output {index} changed");
        }
        let mirror = format!(
            r#"{{"kind":"reflector","width":6,"depth":6,"matrix":{},"color":[0.2,0.2,0.2],"reflectivity":1,"fresnel":1,"roughness":0}}"#,
            matrix(Mat4::from_translation(Vec3::new(0.0, -0.9, 0.0)) * Mat4::from_rotation_x(0.5))
        );
        let lifted = Mat4::from_translation(Vec3::new(0.0, 0.2, 0.0));
        let dof = r#","dof":{"focusDistance":4,"aperture":0.05}"#;
        for extra in ["", dof] {
            let both = format!("{},{mirror}", cube(lifted, &format!("{PAINT},{OUTLINE}")));
            let scene = scene_at(4.0, 4, &both, extra)?;
            let image = shot(&gpu, &scene)?;
            assert!(count(&image, INK) > 100, "{extra}");
        }
        Ok(())
    }
}
