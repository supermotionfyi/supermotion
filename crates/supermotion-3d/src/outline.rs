use std::collections::hash_map::Entry;
use std::sync::{Arc, LazyLock, PoisonError, RwLock, Weak};

use glam::{Mat3, Mat4, Vec3, Vec4};
use rustc_hash::FxHashMap;

use crate::error::{Error, Result};
use crate::scene::{AlphaMode, Blending, Material, Mesh, StencilOp, StencilState};

const MITER_FLOOR: f32 = 0.5;
const FIRST_PRUNE: usize = 8;
const BUDGET: usize = 1 << 22;

#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Outline {
    pub width: f32,
    pub color: Vec3,
    pub max_width: Option<f32>,
    pub variation: f32,
    pub(crate) normals: Option<(usize, Arc<[Vec4]>)>,
}

impl Outline {
    pub fn new(width: f32, color: Vec3) -> Self {
        Self { width, color, max_width: None, variation: 0.0, normals: None }
    }

    pub(crate) fn check(&self) -> Result<()> {
        if !(self.width.is_finite() && self.width > 0.0) {
            return Err(Error::new(format!("material outline width must be above 0, not {}", self.width)));
        }
        if !self.color.is_finite() || self.color.min_element() < 0.0 {
            return Err(Error::new("material outline color must be finite and non-negative"));
        }
        if let Some(max) = self.max_width
            && !(max.is_finite() && max > 0.0)
        {
            return Err(Error::new(format!("material outline maxWidth must be above 0, not {max}")));
        }
        if !(0.0..=1.0).contains(&self.variation) {
            return Err(Error::new(format!("material outline variation must be from 0 to 1, not {}", self.variation)));
        }
        Ok(())
    }

    pub(crate) fn normals_of(&self, mesh: &Arc<Mesh>) -> Arc<[Vec4]> {
        match &self.normals {
            Some((welded_for, normals)) if *welded_for == Arc::as_ptr(mesh) as usize => normals.clone(),
            _ => welded_one(mesh),
        }
    }

    pub(crate) fn pixel_scale(&self, projection: &Mat4, layout_height: f32) -> f32 {
        2.0 * self.width / (projection.y_axis.y * layout_height)
    }

    pub(crate) fn offset(&self, scale: f32, clip_w: f32, hash: f32) -> f32 {
        (scale * clip_w.max(0.0)).min(self.max_width.unwrap_or(f32::MAX)) * (1.0 + self.variation * hash)
    }
}

pub(crate) fn conflict(material: &Material) -> Option<&'static str> {
    let shader = material.shader.as_deref();
    [
        ("wireframe", material.wireframe),
        ("transmission", material.transmission > 0.0),
        ("additive blending", material.blending == Blending::Additive),
        ("multiply blending", material.blending == Blending::Multiply),
        ("alphaMode mask", matches!(material.alpha_mode, AlphaMode::Mask { .. })),
        ("alphaMode blend", material.alpha_mode == AlphaMode::Blend),
        ("shadowCatcher", material.shadow_catcher.is_some()),
        ("soft", material.soft() > 0.0),
        ("vertexWgsl", shader.is_some_and(|shader| shader.vertex_wgsl.is_some())),
        ("a transparent shader", shader.is_some_and(|shader| shader.transparent)),
    ]
    .into_iter()
    .find_map(|(name, present)| present.then_some(name))
}

pub(crate) fn drawn<'a>(
    material: &'a Material,
    mesh: &Mesh,
    vertex_alpha: impl FnOnce() -> bool,
) -> Option<&'a Outline> {
    let outline = material.outline()?;
    let hidden = material.is_transparent() || !material.color_write() || mesh.indices.is_empty();
    (!hidden && !(material.alpha_mode == AlphaMode::Auto && vertex_alpha())).then_some(outline)
}

pub(crate) fn tested(stencil: StencilState) -> StencilState {
    StencilState {
        write_mask: 0,
        fail_op: StencilOp::Keep,
        z_fail_op: StencilOp::Keep,
        pass_op: StencilOp::Keep,
        ..stencil
    }
}

fn bits(point: Vec3) -> [u32; 3] {
    (point + Vec3::ZERO).to_array().map(f32::to_bits)
}

fn jitter(point: [u32; 3]) -> f32 {
    let mixed = point.into_iter().fold(0x811c_9dc5u32, |hash, word| {
        let hash = (hash ^ word).wrapping_mul(0x0100_0193);
        hash ^ (hash >> 15)
    });
    let spread = mixed.wrapping_mul(0x2c1b_3c6d);
    ((spread ^ (spread >> 16)) >> 8) as f32 / 8_388_607.5 - 1.0
}

pub(crate) fn weld(parts: &[(&Mesh, Mat4)]) -> Vec<Arc<[Vec4]>> {
    let vertices = parts.iter().map(|(mesh, _)| mesh.positions.len()).sum();
    let mut groups: FxHashMap<[u32; 3], usize> = FxHashMap::with_capacity_and_hasher(vertices, Default::default());
    let mut sums: Vec<Vec3> = Vec::with_capacity(vertices);
    let mut faces: Vec<([usize; 3], Vec3)> =
        Vec::with_capacity(parts.iter().map(|(mesh, _)| mesh.indices.len() / 3).sum());
    let mut seeds: Vec<f32> = Vec::with_capacity(vertices);
    let members: Vec<Vec<usize>> = parts
        .iter()
        .enumerate()
        .map(|(part, (mesh, matrix))| {
            let points: Vec<Vec3> = mesh.positions.iter().map(|&point| matrix.transform_point3(point)).collect();
            let member: Vec<usize> = points
                .iter()
                .enumerate()
                .map(|(vertex, &point)| {
                    *groups.entry(bits(point)).or_insert_with(|| {
                        seeds.push(jitter([part as u32, vertex as u32, 0]));
                        sums.push(Vec3::ZERO);
                        sums.len() - 1
                    })
                })
                .collect();
            let facing = if matrix.determinant() < 0.0 { -1.0 } else { 1.0 };
            for face in mesh.indices.as_chunks::<3>().0 {
                let corners = face.map(|index| points[index as usize]);
                let Some(normal) = (corners[1] - corners[0]).cross(corners[2] - corners[0]).try_normalize() else {
                    continue;
                };
                let normal = normal * facing;
                for (turn, &index) in face.iter().enumerate() {
                    let along = corners[(turn + 1) % 3] - corners[turn];
                    let back = corners[(turn + 2) % 3] - corners[turn];
                    let angle = along.cross(back).length().atan2(along.dot(back));
                    sums[member[index as usize]] += normal * angle;
                }
                faces.push((face.map(|index| member[index as usize]), normal));
            }
            member
        })
        .collect();
    let directions: Vec<Vec3> = sums.iter().map(|sum| sum.normalize_or_zero()).collect();
    let mut closest = vec![1.0f32; directions.len()];
    for (corners, normal) in faces {
        for group in corners {
            closest[group] = closest[group].min(directions[group].dot(normal));
        }
    }
    parts
        .iter()
        .zip(members)
        .map(|((_, matrix), member)| {
            let back = Mat3::from_mat4(*matrix).transpose();
            member
                .into_iter()
                .map(|group| {
                    let miter = 1.0 / closest[group].max(MITER_FLOOR);
                    let own = (back * directions[group]).normalize_or_zero() * miter;
                    own.extend(seeds[group])
                })
                .collect()
        })
        .collect()
}

type Key = Vec<(usize, [u32; 16])>;
type Held = (Vec<Weak<Mesh>>, Vec<Arc<[Vec4]>>);

struct Welds {
    held: FxHashMap<Key, Held>,
    prune_at: usize,
    normals: usize,
}

impl Welds {
    fn new() -> Self {
        Self { held: FxHashMap::default(), prune_at: FIRST_PRUNE, normals: 0 }
    }

    fn keep(&mut self, key: Key, meshes: Vec<Weak<Mesh>>, normals: &[Arc<[Vec4]>]) {
        let added: usize = normals.iter().map(|normals| normals.len()).sum();
        if self.held.len() >= self.prune_at || self.normals + added > BUDGET {
            self.held.retain(|_, (meshes, _)| meshes.iter().all(|mesh| mesh.strong_count() > 0));
            self.prune_at = (self.held.len() * 2).max(FIRST_PRUNE);
            self.normals = self.held.values().flat_map(|(_, parts)| parts).map(|normals| normals.len()).sum();
        }
        if self.normals + added > BUDGET {
            self.held.clear();
            self.normals = 0;
        }
        if let Entry::Vacant(slot) = self.held.entry(key) {
            slot.insert((meshes, normals.to_vec()));
            self.normals += added;
        }
    }
}

static WELDS: LazyLock<RwLock<Welds>> = LazyLock::new(|| RwLock::new(Welds::new()));

fn held_welds() -> std::sync::RwLockReadGuard<'static, Welds> {
    WELDS.read().unwrap_or_else(PoisonError::into_inner)
}

fn keep_welds() -> std::sync::RwLockWriteGuard<'static, Welds> {
    WELDS.write().unwrap_or_else(PoisonError::into_inner)
}

fn entry(mesh: &Arc<Mesh>, matrix: &Mat4) -> (usize, [u32; 16]) {
    (Arc::as_ptr(mesh) as usize, matrix.to_cols_array().map(f32::to_bits))
}

pub(crate) fn welded(parts: &[(Arc<Mesh>, Mat4)]) -> Vec<Arc<[Vec4]>> {
    let key: Key = parts.iter().map(|(mesh, matrix)| entry(mesh, matrix)).collect();
    if let Some((_, normals)) = held_welds().held.get(&key) {
        return normals.clone();
    }
    let borrowed: Vec<(&Mesh, Mat4)> = parts.iter().map(|(mesh, matrix)| (mesh.as_ref(), *matrix)).collect();
    let normals = weld(&borrowed);
    keep_welds().keep(key, parts.iter().map(|(mesh, _)| Arc::downgrade(mesh)).collect(), &normals);
    normals
}

fn welded_one(mesh: &Arc<Mesh>) -> Arc<[Vec4]> {
    let key = [entry(mesh, &Mat4::IDENTITY)];
    if let Some((_, normals)) = held_welds().held.get(key.as_slice()) {
        return normals[0].clone();
    }
    let normals = weld(&[(mesh.as_ref(), Mat4::IDENTITY)]);
    keep_welds().keep(key.to_vec(), vec![Arc::downgrade(mesh)], &normals);
    normals[0].clone()
}

pub(crate) fn hull(mesh: &Arc<Mesh>, matrix: &Mat4, outline: &Outline, view_projection: &Mat4, scale: f32) -> Mesh {
    let normals = outline.normals_of(mesh);
    let normal_matrix = Mat3::from_mat4(*matrix).inverse().transpose();
    let positions: Vec<Vec3> = mesh
        .positions
        .iter()
        .zip(normals.iter())
        .map(|(&position, welded)| {
            let world = matrix.transform_point3(position);
            let away = (normal_matrix * welded.truncate()).normalize_or_zero() * welded.truncate().length();
            let clip_w = (*view_projection * world.extend(1.0)).w;
            world + away * outline.offset(scale, clip_w, welded.w)
        })
        .collect();
    let mirrored = matrix.determinant() < 0.0;
    let mut indices = mesh.indices.clone();
    if !mirrored {
        for face in indices.as_chunks_mut::<3>().0 {
            face.swap(1, 2);
        }
    }
    Mesh { positions, indices, ..Mesh::default() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry;

    struct Posed(Arc<Mesh>);

    impl crate::Assets for Posed {
        fn model(&mut self, _: &str) -> Result<Arc<Vec<crate::ModelPart>>> {
            let part = crate::ModelPart { mesh: self.0.clone(), ..crate::ModelPart::default() };
            Ok(Arc::new(vec![part.clone(), part]))
        }

        fn texture(&mut self, src: &str) -> Result<Arc<crate::Texture>> {
            Err(Error::new(format!("no texture {src}")))
        }
    }

    fn outlined(assets: &mut Posed, object: &str) -> Arc<[Vec4]> {
        let json = format!(
            r#"{{"camera":{{"position":[0,0,5],"target":[0,0,0],"up":[0,1,0],"fov":45,"near":0.1,"far":100}},"environment":"none","objects":[{{{object},"matrix":[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],"meshOutline":{{"width":4}}}}]}}"#
        );
        let scene = crate::parse_scene(&json, assets).unwrap();
        let crate::Object::Mesh { mesh, material, .. } = &scene.objects[0] else { panic!("a mesh") };
        material.outline().unwrap().normals_of(mesh)
    }

    #[test]
    fn a_rigidly_moved_model_part_keeps_its_welded_normals() {
        let cube = Arc::new(geometry::primitive("box", &[1.0, 1.0, 1.0]).unwrap());
        let mut assets = Posed(cube);
        let frame = |assets: &mut Posed, angle: f32| {
            let moved = format!(
                r#""kind":"model","component":"Mesh","src":"a","nodeOverrides":{{"1":{{"rotation":[0,{angle},0],"position":[{angle},0,0]}}}}"#
            );
            outlined(assets, &moved)
        };
        let (first, second) = (frame(&mut assets, 0.3), frame(&mut assets, 0.7));
        assert!(Arc::ptr_eq(&first, &second), "a rigid move welded again");
    }

    #[test]
    fn variation_does_not_change_when_the_mesh_moves() {
        let cube = geometry::primitive("box", &[1.0, 1.0, 1.0]).unwrap();
        let turned = Mat4::from_rotation_y(0.4) * Mat4::from_translation(Vec3::X);
        let (still, moved) = (weld(&[(&cube, Mat4::IDENTITY)]).remove(0), weld(&[(&cube, turned)]).remove(0));
        for (a, b) in still.iter().zip(moved.iter()) {
            assert_eq!(a.w, b.w);
        }
        for (a, &at) in still.iter().zip(&cube.positions) {
            let twin = cube.positions.iter().position(|&other| other == at).unwrap();
            assert_eq!(a.w, still[twin].w, "duplicates split");
        }
    }

    #[test]
    fn a_lone_primitive_is_not_welded_while_parsing() {
        let mut assets = Posed(Arc::new(Mesh::default()));
        let json = r#"{"camera":{"position":[0,0,5],"target":[0,0,0],"up":[0,1,0],"fov":45,"near":0.1,"far":100},"environment":"none","objects":[{"kind":"mesh","component":"Mesh","geometry":"box","matrix":[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],"meshOutline":{"width":4}}]}"#;
        let scene = crate::parse_scene(json, &mut assets).unwrap();
        let crate::Object::Mesh { material, .. } = &scene.objects[0] else { panic!("a mesh") };
        assert!(material.outline().unwrap().normals.is_none());
    }

    #[test]
    fn welds_of_a_live_mesh_stay_within_the_budget() {
        let cube = Arc::new(geometry::primitive("box", &[1.0, 1.0, 1.0]).unwrap());
        let mut welds = Welds::new();
        let count = 4 * BUDGET / cube.positions.len();
        for step in 0..count {
            let at = Mat4::from_translation(Vec3::X * step as f32);
            let normals: Arc<[Vec4]> = vec![Vec4::Y; cube.positions.len()].into();
            welds.keep(vec![entry(&cube, &at)], vec![Arc::downgrade(&cube)], &[normals]);
        }
        let held: usize = welds.held.values().flat_map(|(_, parts)| parts).map(|normals| normals.len()).sum();
        assert!(held <= BUDGET, "{held} normals held");
    }

    #[test]
    fn dead_welds_leave_before_a_live_one_when_the_budget_runs_out() {
        let cube = Arc::new(geometry::primitive("box", &[1.0, 1.0, 1.0]).unwrap());
        let mut welds = Welds::new();
        let live = [entry(&cube, &Mat4::IDENTITY)];
        let normals = |len: usize| -> Arc<[Vec4]> { vec![Vec4::Y; len].into() };
        welds.keep(live.to_vec(), vec![Arc::downgrade(&cube)], &[normals(24)]);
        for step in 1..5 {
            let dead = vec![(step, [0; 16])];
            welds.keep(dead, vec![Weak::new()], &[normals(BUDGET / 4)]);
        }
        assert!(welds.held.contains_key(live.as_slice()), "the live weld was thrown out with the dead ones");
    }

    #[test]
    fn a_cube_welds_to_eight_directions_with_a_full_width_miter() {
        let cube = geometry::primitive("box", &[1.0, 1.0, 1.0]).unwrap();
        let normals = weld(&[(&cube, Mat4::IDENTITY)]).remove(0);
        assert_eq!(cube.positions.len(), 24);
        let mut directions: Vec<[u32; 3]> = normals.iter().map(|normal| bits(normal.truncate())).collect();
        directions.sort_unstable();
        directions.dedup();
        assert_eq!(directions.len(), 8);
        for (normal, &position) in normals.iter().zip(&cube.positions) {
            assert!((normal.truncate().length() - 3.0f32.sqrt()).abs() < 1e-5);
            assert!(normal.truncate().dot(position) > 0.0);
        }
    }

    #[test]
    fn parts_sharing_an_edge_agree_and_a_mirrored_part_points_outward() {
        let cube = geometry::primitive("box", &[1.0, 1.0, 1.0]).unwrap();
        let mirrored = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        let normals = weld(&[(&cube, Mat4::IDENTITY), (&cube, mirrored)]);
        for (normal, &position) in normals[1].iter().zip(&cube.positions) {
            let world = mirrored.transform_vector3(normal.truncate());
            assert!(world.dot(mirrored.transform_point3(position)) > 0.0);
        }
    }
}
