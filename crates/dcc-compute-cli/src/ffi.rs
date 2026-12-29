//! Synchronous UTF-8 transport for the compiled operation table.
use serde_json::Value;
use std::{panic::catch_unwind, ptr, slice};

use crate::{MAX_ABI_OUTPUT_BYTES as MAX_OUTPUT, MAX_INPUT_BYTES as MAX_INPUT};

#[repr(C)]
pub struct Buffer {
    data: *mut u8,
    len: usize,
}

impl Buffer {
    const EMPTY: Self = Self {
        data: ptr::null_mut(),
        len: 0,
    };
}

#[no_mangle]
pub extern "C" fn dcc_compute_abi_version() -> u32 {
    crate::ABI_VERSION
}

fn dispatch(input: &[u8]) -> Value {
    let request: Value = match serde_json::from_slice(input) {
        Ok(v) => v,
        Err(e) => return super::refusal(e.to_string()),
    };
    let Some(obj) = request.as_object() else {
        return super::refusal("expected a request object");
    };
    if obj.len() == 1 && request["command"] == "capabilities" {
        return super::capabilities();
    }
    match (request["domain"].as_str(), request["command"].as_str()) {
        (Some(d), Some(c)) if obj.len() == 3 && request["arguments"].is_object() => {
            super::invoke(d, c, request["arguments"].clone())
        }
        _ => super::refusal("expected domain, command and arguments"),
    }
}

/// # Safety
/// Supply an exclusive writable output slot and a readable, immutable input
/// span for the call. Release any previous output before reusing the slot.
#[no_mangle]
pub unsafe extern "C" fn dcc_compute_call(
    abi: u32,
    input: *const u8,
    len: usize,
    out: *mut Buffer,
) -> i32 {
    if out.is_null() {
        return 1;
    }
    // SAFETY: the caller supplies an exclusive output slot.
    unsafe { out.write(Buffer::EMPTY) };
    if abi != dcc_compute_abi_version() {
        return 2;
    }
    if input.is_null() {
        return 1;
    }
    if len == 0 || len > MAX_INPUT {
        return 3;
    }
    let run = catch_unwind(|| {
        // SAFETY: span is bounded and borrowed only until this call returns.
        let response = dispatch(unsafe { slice::from_raw_parts(input, len) });
        let status = if response["ok"] == true { 0 } else { 4 };
        serde_json::to_vec(&response).map(|bytes| (status, bytes.into_boxed_slice()))
    });
    let Ok(Ok((status, bytes))) = run else {
        return 5;
    };
    if bytes.len() > MAX_OUTPUT {
        return 3;
    }
    let len = bytes.len();
    let data = Box::into_raw(bytes).cast();
    // SAFETY: output owns this allocation until the matching release.
    unsafe { out.write(Buffer { data, len }) };
    status
}

/// # Safety
/// The slot is null, zeroed, or owns the unmodified result of one call to
/// this same loaded library. Copies must never be independently released.
#[no_mangle]
pub unsafe extern "C" fn dcc_compute_free(out: *mut Buffer) {
    if out.is_null() {
        return;
    }
    // SAFETY: the slot is exclusively owned and has not been copied.
    let old = unsafe { ptr::replace(out, Buffer::EMPTY) };
    if !old.data.is_null() {
        // SAFETY: call transferred an equally sized boxed byte slice.
        unsafe {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(
                old.data, old.len,
            )))
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn version_lengths_ownership_and_errors() {
        let mut out = Buffer::EMPTY;
        let cmd = br#"{"command":"capabilities"}"#;
        // SAFETY: local slots outlive each call. The oversized length is
        // rejected before any read.
        unsafe {
            assert_eq!(
                dcc_compute_call(1, cmd.as_ptr(), cmd.len(), ptr::null_mut()),
                1
            );
            assert_eq!(dcc_compute_call(2, cmd.as_ptr(), cmd.len(), &mut out), 2);
            assert_eq!(dcc_compute_call(1, ptr::null(), 0, &mut out), 1);
            assert_eq!(
                dcc_compute_call(1, cmd.as_ptr(), MAX_INPUT + 1, &mut out),
                3
            );
            for _ in 0..3 {
                assert_eq!(dcc_compute_call(1, cmd.as_ptr(), cmd.len(), &mut out), 0);
                let data = slice::from_raw_parts(out.data, out.len);
                assert_eq!(
                    serde_json::from_slice::<Value>(data).unwrap(),
                    crate::capabilities()
                );
                dcc_compute_free(&mut out);
                dcc_compute_free(&mut out);
                assert!(out.data.is_null() && out.len == 0);
            }
            for input in [
                b"{".as_slice(),
                br#"{"command":"capabilities","x":0}"#,
                br#"{"domain":"x","command":"y","arguments":{}}"#,
            ] {
                assert_eq!(
                    dcc_compute_call(1, input.as_ptr(), input.len(), &mut out),
                    4
                );
                let body: Value =
                    serde_json::from_slice(slice::from_raw_parts(out.data, out.len)).unwrap();
                assert_eq!(body["ok"], false);
                dcc_compute_free(&mut out);
            }
        }
    }
}
