//! Use a domain crate directly when the application already owns typed data.
use dcc_compute_mesh::distance::{distances, Request};

fn main() -> Result<(), String> {
    let bytes = include_bytes!("../../../examples/mesh/distance.json");
    let request: Request = serde_json::from_slice(bytes).map_err(|err| err.to_string())?;
    let report = distances(request)?;
    println!(
        "{}",
        serde_json::to_string(&report).map_err(|err| err.to_string())?
    );
    Ok(())
}
