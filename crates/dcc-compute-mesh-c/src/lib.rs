//! Versioned C ABI slice for `dcc_compute_mesh::inspect`.
//!
//! Exposes a single read-only, stateless operation over bounded UTF-8 JSON byte spans
//! with an explicit ABI version query, matched output-free function, and stable error codes.
//! No native Rust layout or panic is allowed to cross the FFI boundary.

use std::mem::ManuallyDrop;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::slice;

use dcc_compute_mesh::{inspect, Snapshot};
use serde_json::json;

/// Current C ABI version for this library slice.
pub const DCC_COMPUTE_MESH_C_ABI_VERSION: u32 = 1;

/// Hard upper bound on input byte span length accepted by `dcc_compute_mesh_c_inspect_json`.
pub const DCC_COMPUTE_MESH_C_MAX_INPUT_BYTES: usize = 16 * 1024 * 1024;
/// Hard upper bound on any single identifier string (`revision`, object/vertex/face/component ID)
/// in UTF-8 bytes to prevent output amplification when `inspect` clones IDs into reports.
pub const DCC_COMPUTE_MESH_C_MAX_ID_BYTES: usize = 256;
/// Hard upper bound on object count accepted by the C ABI wrapper.
pub const DCC_COMPUTE_MESH_C_MAX_OBJECTS: usize = 4_096;
/// Hard upper bound on total vertex count across all objects.
pub const DCC_COMPUTE_MESH_C_MAX_VERTICES: usize = 100_000;
/// Hard upper bound on total face count across all objects.
pub const DCC_COMPUTE_MESH_C_MAX_FACES: usize = 100_000;

/// Success status code.
pub const DCC_COMPUTE_MESH_C_OK: i32 = 0;
/// Required pointer argument was null.
pub const DCC_COMPUTE_MESH_C_ERR_NULL_POINTER: i32 = 1;
/// Caller-requested ABI version does not match `dcc_compute_mesh_c_abi_version()`.
pub const DCC_COMPUTE_MESH_C_ERR_ABI_VERSION_MISMATCH: i32 = 2;
/// Input bytes are not valid UTF-8.
pub const DCC_COMPUTE_MESH_C_ERR_INVALID_UTF8: i32 = 3;
/// Input byte length exceeds `dcc_compute_mesh_c_max_input_bytes()`.
pub const DCC_COMPUTE_MESH_C_ERR_INPUT_TOO_LARGE: i32 = 4;
/// Input UTF-8 does not parse as the expected `dcc_compute_mesh::Snapshot` schema.
pub const DCC_COMPUTE_MESH_C_ERR_INVALID_JSON: i32 = 5;
/// Input is empty or rejected by `dcc_compute_mesh::inspect` validation.
pub const DCC_COMPUTE_MESH_C_ERR_INVALID_INPUT: i32 = 6;
/// Output serialization failed unexpectedly.
pub const DCC_COMPUTE_MESH_C_ERR_SERIALIZE: i32 = 7;
/// A Rust panic was caught at the FFI boundary.
pub const DCC_COMPUTE_MESH_C_ERR_PANIC: i32 = 8;

/// Owned byte buffer allocated by this library.
///
/// The buffer is not guaranteed to be NUL-terminated; callers must read `len` bytes from `data`.
/// Every buffer populated by `dcc_compute_mesh_c_inspect_json` must be released with
/// `dcc_compute_mesh_c_buffer_free`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct DccComputeMeshCBuffer {
    pub data: *mut u8,
    pub len: usize,
    pub cap: usize,
}

impl DccComputeMeshCBuffer {
    pub const fn empty() -> Self {
        Self {
            data: std::ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }
}

fn into_c_buffer(mut bytes: Vec<u8>) -> DccComputeMeshCBuffer {
    if bytes.capacity() == 0 {
        return DccComputeMeshCBuffer::empty();
    }
    let len = bytes.len();
    let cap = bytes.capacity();
    let data = bytes.as_mut_ptr();
    let _ = ManuallyDrop::new(bytes);
    DccComputeMeshCBuffer { data, len, cap }
}

fn error_buffer(error_code: &str, message: &str) -> DccComputeMeshCBuffer {
    let payload = json!({
        "ok": false,
        "error_code": error_code,
        "message": message,
    });
    match serde_json::to_vec(&payload) {
        Ok(bytes) => into_c_buffer(bytes),
        Err(_) => DccComputeMeshCBuffer::empty(),
    }
}

fn status_error_code(status: i32) -> &'static str {
    match status {
        DCC_COMPUTE_MESH_C_ERR_NULL_POINTER => "null_pointer",
        DCC_COMPUTE_MESH_C_ERR_ABI_VERSION_MISMATCH => "abi_version_mismatch",
        DCC_COMPUTE_MESH_C_ERR_INVALID_UTF8 => "invalid_utf8",
        DCC_COMPUTE_MESH_C_ERR_INPUT_TOO_LARGE => "input_too_large",
        DCC_COMPUTE_MESH_C_ERR_INVALID_JSON => "invalid_or_unsupported_input",
        DCC_COMPUTE_MESH_C_ERR_INVALID_INPUT => "invalid_or_unsupported_input",
        DCC_COMPUTE_MESH_C_ERR_SERIALIZE => "serialize_error",
        DCC_COMPUTE_MESH_C_ERR_PANIC => "internal_panic",
        _ => "unknown_error",
    }
}

fn validate_snapshot_bounds(snapshot: &Snapshot) -> Result<(), (i32, String)> {
    let check_id = |label: &str, value: &str| -> Result<(), (i32, String)> {
        if value.len() > DCC_COMPUTE_MESH_C_MAX_ID_BYTES {
            return Err((
                DCC_COMPUTE_MESH_C_ERR_INPUT_TOO_LARGE,
                format!(
                    "{label} length {} exceeds maximum {DCC_COMPUTE_MESH_C_MAX_ID_BYTES} bytes",
                    value.len()
                ),
            ));
        }
        Ok(())
    };

    check_id("revision", &snapshot.revision)?;
    if snapshot.objects.len() > DCC_COMPUTE_MESH_C_MAX_OBJECTS {
        return Err((
            DCC_COMPUTE_MESH_C_ERR_INPUT_TOO_LARGE,
            format!(
                "object count {} exceeds maximum {DCC_COMPUTE_MESH_C_MAX_OBJECTS}",
                snapshot.objects.len()
            ),
        ));
    }

    let mut total_vertices = 0usize;
    let mut total_faces = 0usize;
    for object in &snapshot.objects {
        check_id("object id", &object.id)?;
        total_vertices = total_vertices
            .checked_add(object.vertices.len())
            .filter(|&n| n <= DCC_COMPUTE_MESH_C_MAX_VERTICES)
            .ok_or_else(|| {
                (
                    DCC_COMPUTE_MESH_C_ERR_INPUT_TOO_LARGE,
                    format!("total vertex count exceeds maximum {DCC_COMPUTE_MESH_C_MAX_VERTICES}"),
                )
            })?;
        total_faces = total_faces
            .checked_add(object.faces.len())
            .filter(|&n| n <= DCC_COMPUTE_MESH_C_MAX_FACES)
            .ok_or_else(|| {
                (
                    DCC_COMPUTE_MESH_C_ERR_INPUT_TOO_LARGE,
                    format!("total face count exceeds maximum {DCC_COMPUTE_MESH_C_MAX_FACES}"),
                )
            })?;
        for vertex in &object.vertices {
            check_id("vertex id", &vertex.id)?;
        }
        for face in &object.faces {
            check_id("face id", &face.id)?;
            if let Some(ref component_id) = face.component_id {
                check_id("component_id", component_id)?;
            }
        }
    }
    Ok(())
}

fn run_inspect(
    expected_abi_version: u32,
    input_ptr: *const u8,
    input_len: usize,
) -> Result<Vec<u8>, (i32, String)> {
    if expected_abi_version != DCC_COMPUTE_MESH_C_ABI_VERSION {
        return Err((
            DCC_COMPUTE_MESH_C_ERR_ABI_VERSION_MISMATCH,
            format!(
                "ABI version mismatch: expected {expected_abi_version}, library provides {DCC_COMPUTE_MESH_C_ABI_VERSION}"
            ),
        ));
    }
    if input_len > DCC_COMPUTE_MESH_C_MAX_INPUT_BYTES {
        return Err((
            DCC_COMPUTE_MESH_C_ERR_INPUT_TOO_LARGE,
            format!(
                "input length {input_len} exceeds maximum {DCC_COMPUTE_MESH_C_MAX_INPUT_BYTES} bytes"
            ),
        ));
    }
    if input_ptr.is_null() {
        return Err((
            DCC_COMPUTE_MESH_C_ERR_NULL_POINTER,
            "input_ptr must not be null".into(),
        ));
    }
    if input_len == 0 {
        return Err((
            DCC_COMPUTE_MESH_C_ERR_INVALID_INPUT,
            "input_len must be greater than zero".into(),
        ));
    }

    // SAFETY: `input_ptr` was checked non-null and `input_len` is bounded by `MAX_INPUT_BYTES`.
    // The caller guarantees the span is readable for the duration of this call.
    let raw = unsafe { slice::from_raw_parts(input_ptr, input_len) };
    let text = std::str::from_utf8(raw)
        .map_err(|e| (DCC_COMPUTE_MESH_C_ERR_INVALID_UTF8, e.to_string()))?;
    let snapshot: Snapshot = serde_json::from_str(text)
        .map_err(|e| (DCC_COMPUTE_MESH_C_ERR_INVALID_JSON, e.to_string()))?;
    validate_snapshot_bounds(&snapshot)?;
    let report = inspect(snapshot).map_err(|e| (DCC_COMPUTE_MESH_C_ERR_INVALID_INPUT, e))?;
    serde_json::to_vec(&json!({ "ok": true, "report": report }))
        .map_err(|e| (DCC_COMPUTE_MESH_C_ERR_SERIALIZE, e.to_string()))
}

/// Returns the C ABI version implemented by this library.
#[no_mangle]
pub extern "C" fn dcc_compute_mesh_c_abi_version() -> u32 {
    DCC_COMPUTE_MESH_C_ABI_VERSION
}

/// Returns the maximum accepted input byte length in bytes.
#[no_mangle]
pub extern "C" fn dcc_compute_mesh_c_max_input_bytes() -> usize {
    DCC_COMPUTE_MESH_C_MAX_INPUT_BYTES
}

/// Runs `dcc_compute_mesh::inspect` on a bounded UTF-8 JSON byte span.
///
/// Always initializes `*out_buffer` when `out_buffer` is non-null.
/// On `DCC_COMPUTE_MESH_C_OK`, `*out_buffer` contains `{"ok":true,"report":...}`.
/// On error, `*out_buffer` contains `{"ok":false,"error_code":"...","message":"..."}`
/// (best effort). Callers must release `*out_buffer` using `dcc_compute_mesh_c_buffer_free`.
///
/// # Safety
/// - `out_buffer` must be either null or a valid, writable pointer to a `DccComputeMeshCBuffer`.
/// - When `input_ptr` is non-null and `input_len <= dcc_compute_mesh_c_max_input_bytes()`,
///   `input_ptr` must point to at least `input_len` readable bytes for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn dcc_compute_mesh_c_inspect_json(
    expected_abi_version: u32,
    input_ptr: *const u8,
    input_len: usize,
    out_buffer: *mut DccComputeMeshCBuffer,
) -> i32 {
    if out_buffer.is_null() {
        return DCC_COMPUTE_MESH_C_ERR_NULL_POINTER;
    }

    // SAFETY: `out_buffer` is checked non-null and caller guarantees it is writable.
    unsafe {
        *out_buffer = DccComputeMeshCBuffer::empty();
    }

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        run_inspect(expected_abi_version, input_ptr, input_len)
    }));

    match outcome {
        Ok(Ok(bytes)) => {
            unsafe {
                *out_buffer = into_c_buffer(bytes);
            }
            DCC_COMPUTE_MESH_C_OK
        }
        Ok(Err((code, message))) => {
            unsafe {
                *out_buffer = error_buffer(status_error_code(code), &message);
            }
            code
        }
        Err(_) => {
            unsafe {
                *out_buffer = error_buffer(
                    status_error_code(DCC_COMPUTE_MESH_C_ERR_PANIC),
                    "internal panic caught at C ABI boundary",
                );
            }
            DCC_COMPUTE_MESH_C_ERR_PANIC
        }
    }
}

/// Releases a buffer previously returned by `dcc_compute_mesh_c_inspect_json`.
///
/// Passing `NULL`, a zeroed buffer, or an already-freed buffer struct is a safe no-op.
///
/// # Safety
/// - `buffer` must be either null or a valid, writable pointer to a `DccComputeMeshCBuffer`
///   whose contents were either zero-initialized or returned by this library and not yet freed.
#[no_mangle]
pub unsafe extern "C" fn dcc_compute_mesh_c_buffer_free(buffer: *mut DccComputeMeshCBuffer) {
    if buffer.is_null() {
        return;
    }
    // SAFETY: `buffer` is non-null and caller guarantees validity and single ownership.
    let (data, len, cap) = unsafe {
        let b = &mut *buffer;
        let parts = (b.data, b.len, b.cap);
        *b = DccComputeMeshCBuffer::empty();
        parts
    };
    if data.is_null() || cap == 0 {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        drop(Vec::from_raw_parts(data, len, cap));
    }));
}
