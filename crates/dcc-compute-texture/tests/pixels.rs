use dcc_compute_texture::{
    bake::{pixels, PixelRequest},
    bake_material, preset_brushed_finish,
};
fn fixture() -> PixelRequest {
    serde_json::from_str(include_str!("../../../examples/texture/pixels.json")).unwrap()
}
#[test]
fn both_recipes_match_raw_sdk_and_edited_amplitude() {
    for preset in [fixture().bake.recipe, preset_brushed_finish()] {
        let mut req = fixture();
        req.bake.recipe = preset.clone();
        let expected = bake_material(req.bake.clone()).unwrap();
        req.bake.reverse_tile_order = true;
        let out = pixels(req.clone()).unwrap();
        assert_eq!(out.recipe, preset);
        assert_eq!(
            out.data.report.payload_digest,
            expected.report.payload_digest
        );
        assert_eq!(out.data.normals, expected.normals);
        assert_eq!(out.data.base_color, expected.base_color);
        assert_eq!(out.data.roughness, expected.roughness);
        assert_eq!(out.data.metallic, expected.metallic);
        assert_eq!(out.data.ambient_occlusion, expected.ambient_occlusion);
        req.bake.recipe.height_amplitude_m *= 0.5;
        let changed = pixels(req).unwrap();
        assert_ne!(changed.data.height, out.data.height);
        assert_eq!(changed.data.base_color, out.data.base_color);
    }
}
#[test]
fn bounded_json_output() {
    let mut r = fixture();
    r.bake.width = 1024;
    r.bake.height = 1024;
    assert!(pixels(r).is_err());
}

#[test]
fn full_frame_and_explicit_tile_size_have_distinct_wire_forms() {
    let mut q = fixture();
    for size in [None, Some(0), Some(8)] {
        q.bake.tile_size = size;
        let direct = serde_json::to_value(&q.bake).unwrap();
        let nested = serde_json::to_value(&q).unwrap();
        assert_eq!(direct, nested["bake"]);
        assert_eq!(
            direct.get("tile_size"),
            size.map(serde_json::Value::from).as_ref()
        );
        let decoded: PixelRequest = serde_json::from_value(nested).unwrap();
        assert_eq!(decoded.bake.tile_size, size);
    }
}
