//! A heap-served texture whose image matches more than one heap image must not adopt either of them.
//!
//! `reconcile_texture_shapes` can only associate a descriptor-less texture with the heap by comparing image
//! shapes, and SPIR-V represents a sampled cube as a 2D array, so a cube-shaped resource can match both a
//! `Cube` heap element and a `2D` arrayed one. The guard must leave the AIR-derived shape alone when the
//! match is ambiguous instead of picking the first or the last match; with a single matching heap image the
//! same resource must still adopt it (that adoption is what the control proves is observable).

use metal2vulkan::meta::TextureDimension;
use metal2vulkan::passes::{Stage, TransformOptions};
use metal2vulkan::reflect::{ResourceKind, ShaderReflection};
use std::collections::HashMap;

/// Two heap image types, the 2D array first: a first-match guard would adopt it.
const AMBIGUOUS_2D_FIRST: &str = r#"target triple = "spirv-unknown-vulkan1.2"

define void @k(ptr addrspace(1) %arr, ptr addrspace(1) %cube, ptr addrspace(1) %target) {
entry:
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d_array<float, read>", !"air.arg_name", !"arr"}
!4 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"texturecube<float, read>", !"air.arg_name", !"cube"}
!5 = !{i32 2, !"air.texture", !"air.location_index", i32 2, i32 1, !"air.read", !"air.arg_type_name", !"texturecube<float, read>", !"air.arg_name", !"target"}
"#;

/// The same two heap image types, the cube first: a last-match guard would adopt the 2D array.
const AMBIGUOUS_CUBE_FIRST: &str = r#"target triple = "spirv-unknown-vulkan1.2"

define void @k(ptr addrspace(1) %cube, ptr addrspace(1) %arr, ptr addrspace(1) %target) {
entry:
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texturecube<float, read>", !"air.arg_name", !"cube"}
!4 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.read", !"air.arg_type_name", !"texture2d_array<float, read>", !"air.arg_name", !"arr"}
!5 = !{i32 2, !"air.texture", !"air.location_index", i32 2, i32 1, !"air.read", !"air.arg_type_name", !"texturecube<float, read>", !"air.arg_name", !"target"}
"#;

/// One heap image only, and it is the 2D array a cube texel read emits: the AIR type name says Cube,
/// so a reflected shape of 2D arrayed proves the adoption happened.
const SINGLE_2D_HEAP: &str = r#"target triple = "spirv-unknown-vulkan1.2"

define void @copy_cube_face(ptr addrspace(1) %src, ptr addrspace(1) %dst, <2 x i32> %coord, i32 %face) {
entry:
  %sampler = tail call ptr addrspace(2) @air.get_read_sampler()
  %read = tail call { <4 x float>, i8 } @air.read_texture_cube.v4f32(ptr addrspace(1) %src, ptr addrspace(2) %sampler, <2 x i32> %coord, i32 %face, i32 0, i32 1)
  %texel = extractvalue { <4 x float>, i8 } %read, 0
  tail call void @air.write_texture_cube.v4f32(ptr addrspace(1) %dst, <2 x i32> %coord, i32 %face, <4 x float> %texel, i32 0, i32 2)
  ret void
}

declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_cube.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, i32, i32, i32)
declare void @air.write_texture_cube.v4f32(ptr addrspace(1), <2 x i32>, i32, <4 x float>, i32, i32)

!air.kernel = !{!0}
!0 = !{ptr @copy_cube_face, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texturecube<float, read>", !"air.arg_name", !"src"}
!4 = !{i32 1, !"air.texture", !"air.location_index", i32 1, i32 1, !"air.write", !"air.arg_type_name", !"texturecube<float, write>", !"air.arg_name", !"dst"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"coord"}
!6 = !{i32 3, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"face"}
"#;

fn scratch(label: &str) -> std::path::PathBuf {
    let directory = std::env::temp_dir().join(format!(
        "m2v_reflection_heap_ambiguity_{}_{}",
        std::process::id(),
        label
    ));
    std::fs::create_dir_all(&directory).expect("scratch directory");
    directory
}

/// The image element of every runtime-array variable, in module order.
fn heap_images(asm: &str) -> Vec<(String, bool)> {
    let mut images = HashMap::<String, (String, bool)>::new();
    let mut arrays = HashMap::<String, String>::new();
    let mut pointers = HashMap::<String, String>::new();
    let mut variables = Vec::<String>::new();
    for line in asm.lines() {
        let tokens = line.split_whitespace().collect::<Vec<_>>();
        match tokens.as_slice() {
            [result, "=", "OpTypeImage", _, dimension, _, arrayed, ..] => {
                images.insert((*result).to_string(), ((*dimension).to_string(), *arrayed != "0"));
            }
            [result, "=", "OpTypeRuntimeArray", element] => {
                arrays.insert((*result).to_string(), (*element).to_string());
            }
            [result, "=", "OpTypePointer", _, pointee] => {
                pointers.insert((*result).to_string(), (*pointee).to_string());
            }
            [_, "=", "OpVariable", pointer, "UniformConstant"] => variables.push((*pointer).to_string()),
            _ => {}
        }
    }
    variables
        .iter()
        .filter_map(|pointer| {
            let array = pointers.get(pointer)?;
            let element = arrays.get(array)?;
            images.get(element).cloned()
        })
        .collect()
}

fn translate(source: &str, label: &str) -> (String, ShaderReflection) {
    let tmp = scratch(label);
    let (spirv, reflection) = metal2vulkan::translate_sanitized_native_reflected(
        source,
        Stage::Kernel,
        &tmp,
        TransformOptions::default(),
    )
    .unwrap_or_else(|error| panic!("{label} translates: {error}"));
    let asm = metal2vulkan::disassemble(&spirv).expect("disassemble");
    let _ = std::fs::remove_dir_all(&tmp);
    (asm, reflection)
}

fn texture_shape(reflection: &ShaderReflection, metal_index: u32) -> metal2vulkan::meta::TextureShape {
    reflection
        .binding_at(ResourceKind::Texture, metal_index)
        .and_then(|resource| resource.texture_shape)
        .unwrap_or_else(|| panic!("texture {metal_index} has a shape"))
}

#[test]
fn a_texture_matching_two_heap_images_keeps_its_air_shape() {
    for (label, source, heaps, cube_indices) in [
        ("2d first", AMBIGUOUS_2D_FIRST, [("2D", true), ("Cube", false)], [1u32, 2u32]),
        ("cube first", AMBIGUOUS_CUBE_FIRST, [("Cube", false), ("2D", true)], [0u32, 2u32]),
    ] {
        let (asm, reflection) = translate(source, &format!("ambiguous_{}", label.replace(' ', "_")));

        // Precondition: two distinct heap image types in a known order, so one of the two
        // single-match bugs would pick the 2D array for the cube-shaped resources below.
        let expected = heaps
            .iter()
            .map(|(dimension, arrayed)| ((*dimension).to_string(), *arrayed))
            .collect::<Vec<_>>();
        assert_eq!(heap_images(&asm), expected, "{label}: heap image order:\n{asm}");

        let shapes = cube_indices.map(|metal_index| texture_shape(&reflection, metal_index));
        assert!(
            shapes
                .iter()
                .all(|shape| shape.dimension == TextureDimension::Cube && !shape.arrayed),
            "{label}: a texture matching both heap images must adopt neither:\n{asm}"
        );
        // Explicit adoption count: only the 2D-array image changes a shape here, so a
        // first-match or last-match bug shows up as two adopted cube resources.
        let adopted = shapes
            .iter()
            .filter(|shape| shape.dimension == TextureDimension::D2)
            .count();
        assert_eq!(adopted, 0, "{label}: no cube resource may adopt a heap image:\n{asm}");
    }
}

#[test]
fn a_single_matching_heap_image_is_adopted() {
    let (asm, reflection) = translate(SINGLE_2D_HEAP, "single_2d_heap");

    assert_eq!(
        heap_images(&asm),
        vec![("2D".to_string(), true)],
        "one heap image, the 2D array a cube texel read emits:\n{asm}"
    );
    // The AIR type name is texturecube, so Cube is the shape before reconciliation; 2D arrayed
    // proves the adoption happened and that the assertions above could see one.
    let shape = texture_shape(&reflection, 0);
    assert_eq!(
        (shape.dimension, shape.arrayed),
        (TextureDimension::D2, true),
        "the single matching heap image is adopted for the cube read:\n{asm}"
    );
}
