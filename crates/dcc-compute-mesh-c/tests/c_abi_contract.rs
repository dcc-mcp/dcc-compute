use std::slice;

use dcc_compute_mesh::{inspect, Snapshot};
use dcc_compute_mesh_c::{
    dcc_compute_mesh_c_abi_version, dcc_compute_mesh_c_buffer_free,
    dcc_compute_mesh_c_inspect_json, dcc_compute_mesh_c_max_input_bytes, DccComputeMeshCBuffer,
    DCC_COMPUTE_MESH_C_ABI_VERSION, DCC_COMPUTE_MESH_C_ERR_ABI_VERSION_MISMATCH,
    DCC_COMPUTE_MESH_C_ERR_INPUT_TOO_LARGE, DCC_COMPUTE_MESH_C_ERR_INVALID_INPUT,
    DCC_COMPUTE_MESH_C_ERR_INVALID_JSON, DCC_COMPUTE_MESH_C_ERR_INVALID_UTF8,
    DCC_COMPUTE_MESH_C_ERR_NULL_POINTER, DCC_COMPUTE_MESH_C_MAX_INPUT_BYTES, DCC_COMPUTE_MESH_C_OK,
};
use serde_json::{json, Value};

fn read_buffer(buf: &DccComputeMeshCBuffer) -> Vec<u8> {
    if buf.data.is_null() || buf.len == 0 {
        return Vec::new();
    }
    unsafe { slice::from_raw_parts(buf.data, buf.len) }.to_vec()
}

fn fixture_bytes(name: &str) -> Vec<u8> {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/mesh")
        .join(name);
    std::fs::read(path).expect("fixture should exist")
}

#[test]
fn version_and_limits_match_constants() {
    assert_eq!(
        dcc_compute_mesh_c_abi_version(),
        DCC_COMPUTE_MESH_C_ABI_VERSION
    );
    assert_eq!(
        dcc_compute_mesh_c_max_input_bytes(),
        DCC_COMPUTE_MESH_C_MAX_INPUT_BYTES
    );
}

#[test]
fn parity_with_direct_rust_inspect_and_repeated_calls() {
    for name in ["static-crossing.json", "topology-broadphase.json"] {
        let raw = fixture_bytes(name);
        let snapshot: Snapshot = serde_json::from_slice(&raw).unwrap();
        let expected = json!({
            "ok": true,
            "report": inspect(snapshot).unwrap(),
        });

        let mut prev: Option<Vec<u8>> = None;
        for _ in 0..3 {
            let mut out = DccComputeMeshCBuffer::empty();
            let rc = unsafe {
                dcc_compute_mesh_c_inspect_json(
                    DCC_COMPUTE_MESH_C_ABI_VERSION,
                    raw.as_ptr(),
                    raw.len(),
                    &mut out,
                )
            };
            assert_eq!(rc, DCC_COMPUTE_MESH_C_OK);
            let bytes = read_buffer(&out);
            let parsed: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(parsed, expected);
            if let Some(ref p) = prev {
                assert_eq!(&bytes, p);
            }
            prev = Some(bytes);

            unsafe {
                dcc_compute_mesh_c_buffer_free(&mut out);
                assert!(out.data.is_null());
                assert_eq!(out.len, 0);
                assert_eq!(out.cap, 0);
                // Safe no-op on already-freed struct and null pointer.
                dcc_compute_mesh_c_buffer_free(&mut out);
                dcc_compute_mesh_c_buffer_free(std::ptr::null_mut());
            }
        }
    }
}

#[test]
fn rejects_abi_mismatch_null_empty_oversized_malformed_utf8_and_schema() {
    let raw = fixture_bytes("static-crossing.json");

    // ABI mismatch
    let mut out = DccComputeMeshCBuffer::empty();
    let rc = unsafe {
        dcc_compute_mesh_c_inspect_json(
            DCC_COMPUTE_MESH_C_ABI_VERSION + 1,
            raw.as_ptr(),
            raw.len(),
            &mut out,
        )
    };
    assert_eq!(rc, DCC_COMPUTE_MESH_C_ERR_ABI_VERSION_MISMATCH);
    let err: Value = serde_json::from_slice(&read_buffer(&out)).unwrap();
    assert_eq!(err["ok"], false);
    assert_eq!(err["error_code"], "abi_version_mismatch");
    unsafe { dcc_compute_mesh_c_buffer_free(&mut out) };

    // Null output pointer
    let rc = unsafe {
        dcc_compute_mesh_c_inspect_json(
            DCC_COMPUTE_MESH_C_ABI_VERSION,
            raw.as_ptr(),
            raw.len(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(rc, DCC_COMPUTE_MESH_C_ERR_NULL_POINTER);

    // Null input pointer
    let rc = unsafe {
        dcc_compute_mesh_c_inspect_json(
            DCC_COMPUTE_MESH_C_ABI_VERSION,
            std::ptr::null(),
            8,
            &mut out,
        )
    };
    assert_eq!(rc, DCC_COMPUTE_MESH_C_ERR_NULL_POINTER);
    unsafe { dcc_compute_mesh_c_buffer_free(&mut out) };

    // Empty input
    let rc = unsafe {
        dcc_compute_mesh_c_inspect_json(DCC_COMPUTE_MESH_C_ABI_VERSION, raw.as_ptr(), 0, &mut out)
    };
    assert_eq!(rc, DCC_COMPUTE_MESH_C_ERR_INVALID_INPUT);
    unsafe { dcc_compute_mesh_c_buffer_free(&mut out) };

    // Oversized input
    let rc = unsafe {
        dcc_compute_mesh_c_inspect_json(
            DCC_COMPUTE_MESH_C_ABI_VERSION,
            raw.as_ptr(),
            DCC_COMPUTE_MESH_C_MAX_INPUT_BYTES + 1,
            &mut out,
        )
    };
    assert_eq!(rc, DCC_COMPUTE_MESH_C_ERR_INPUT_TOO_LARGE);
    let err: Value = serde_json::from_slice(&read_buffer(&out)).unwrap();
    assert_eq!(err["error_code"], "input_too_large");
    unsafe { dcc_compute_mesh_c_buffer_free(&mut out) };

    // Malformed JSON
    let bad_json = b"{not valid json";
    let rc = unsafe {
        dcc_compute_mesh_c_inspect_json(
            DCC_COMPUTE_MESH_C_ABI_VERSION,
            bad_json.as_ptr(),
            bad_json.len(),
            &mut out,
        )
    };
    assert_eq!(rc, DCC_COMPUTE_MESH_C_ERR_INVALID_JSON);
    unsafe { dcc_compute_mesh_c_buffer_free(&mut out) };

    // Invalid UTF-8
    let bad_utf8: [u8; 3] = [0xff, 0xfe, 0xfd];
    let rc = unsafe {
        dcc_compute_mesh_c_inspect_json(
            DCC_COMPUTE_MESH_C_ABI_VERSION,
            bad_utf8.as_ptr(),
            bad_utf8.len(),
            &mut out,
        )
    };
    assert_eq!(rc, DCC_COMPUTE_MESH_C_ERR_INVALID_UTF8);
    unsafe { dcc_compute_mesh_c_buffer_free(&mut out) };

    // Unsupported schema_version (valid JSON, rejected by dcc_compute_mesh::inspect)
    let bad_schema = std::fs::read(
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/malformed-schema.json"),
    )
    .unwrap();
    let rc = unsafe {
        dcc_compute_mesh_c_inspect_json(
            DCC_COMPUTE_MESH_C_ABI_VERSION,
            bad_schema.as_ptr(),
            bad_schema.len(),
            &mut out,
        )
    };
    assert_eq!(rc, DCC_COMPUTE_MESH_C_ERR_INVALID_INPUT);
    let err: Value = serde_json::from_slice(&read_buffer(&out)).unwrap();
    assert_eq!(err["ok"], false);
    assert_eq!(err["error_code"], "invalid_or_unsupported_input");
    unsafe { dcc_compute_mesh_c_buffer_free(&mut out) };
}
