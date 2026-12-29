#[cfg(feature = "mesh")]
mod contact;
mod mcp;
fn main() {
    let args: Vec<_> = std::env::args().collect();
    if args.len() == 2 && args[1] == "mcp-serve" {
        if let Err(e) = mcp::serve(std::io::stdin().lock(), std::io::stdout().lock()) {
            eprintln!("{e}");
            std::process::exit(2);
        }
        return;
    }
    let r = (|| -> Result<serde_json::Value, String> {
        if args.len() != 4 || !matches!(args[1].as_str(), "mesh" | "particles" | "texture") {
            return Err(
                "usage: dcc-compute mesh inspect|swept|contact|reference-projection|scene-bounds|correspondence input.json OR dcc-compute particles neighbors input.json OR dcc-compute texture evaluate-field|bake|preset input.json OR dcc-compute mcp-serve".into(),
            );
        }
        #[allow(unused_variables)]
        let raw = std::fs::read_to_string(&args[3]).map_err(|e| e.to_string())?;
        match (args[1].as_str(), args[2].as_str()) {
            #[cfg(feature = "mesh")]
            ("mesh", "inspect") => serde_json::to_value(dcc_compute_mesh::inspect(
                serde_json::from_str(&raw).map_err(|e| e.to_string())?,
            )?)
            .map_err(|e| e.to_string()),
            #[cfg(feature = "mesh")]
            ("mesh", "swept") => serde_json::to_value(dcc_compute_mesh::sweep(
                serde_json::from_str(&raw).map_err(|e| e.to_string())?,
            )?)
            .map_err(|e| e.to_string()),
            #[cfg(feature = "mesh")]
            ("mesh", "contact") => serde_json::to_value(contact::run(
                serde_json::from_str(&raw).map_err(|e| e.to_string())?,
            )?)
            .map_err(|e| e.to_string()),
            #[cfg(feature = "mesh")]
            ("mesh", "reference-projection") => {
                serde_json::to_value(dcc_compute_mesh::reference_projection::project_reference(
                    serde_json::from_str(&raw).map_err(|e| e.to_string())?,
                )?)
                .map_err(|e| e.to_string())
            }
            #[cfg(feature = "mesh")]
            ("mesh", "scene-bounds") => {
                serde_json::to_value(dcc_compute_mesh::scene::evaluate_scene_bounds(
                    serde_json::from_str(&raw).map_err(|e| e.to_string())?,
                )?)
                .map_err(|e| e.to_string())
            }
            #[cfg(feature = "mesh")]
            ("mesh", "correspondence") => {
                serde_json::to_value(dcc_compute_mesh::correspondence::correspond(
                    serde_json::from_str(&raw).map_err(|e| e.to_string())?,
                )?)
                .map_err(|e| e.to_string())
            }
            #[cfg(not(feature = "mesh"))]
            (
                "mesh",
                "inspect"
                | "swept"
                | "contact"
                | "reference-projection"
                | "scene-bounds"
                | "correspondence",
            ) => Err("domain 'mesh' is not enabled in this build".into()),
            #[cfg(feature = "particles")]
            ("particles", "neighbors") => {
                serde_json::to_value(dcc_compute_particles::inspect_neighbors(
                    serde_json::from_str(&raw).map_err(|e| e.to_string())?,
                )?)
                .map_err(|e| e.to_string())
            }
            #[cfg(not(feature = "particles"))]
            ("particles", "neighbors") => {
                Err("domain 'particles' is not enabled in this build".into())
            }
            #[cfg(feature = "texture")]
            ("texture", "evaluate-field") => {
                serde_json::to_value(dcc_compute_texture::evaluate_field(
                    serde_json::from_str(&raw).map_err(|e| e.to_string())?,
                )?)
                .map_err(|e| e.to_string())
            }
            #[cfg(feature = "texture")]
            ("texture", "bake") => serde_json::to_value(dcc_compute_texture::bake_material_report(
                serde_json::from_str(&raw).map_err(|e| e.to_string())?,
            )?)
            .map_err(|e| e.to_string()),
            #[cfg(feature = "texture")]
            ("texture", "preset") => {
                let v: serde_json::Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
                let name = v
                    .get("preset")
                    .and_then(|p| p.as_str())
                    .ok_or_else(|| "missing string field 'preset'".to_string())?;
                serde_json::to_value(dcc_compute_texture::preset_recipe(name)?)
                    .map_err(|e| e.to_string())
            }
            #[cfg(not(feature = "texture"))]
            ("texture", "evaluate-field" | "bake" | "preset") => {
                Err("domain 'texture' is not enabled in this build".into())
            }
            _ => Err("unsupported operation".into()),
        }
    })();
    match r {
        Ok(x) => println!("{}", serde_json::json!({"ok":true,"report":x})),
        Err(e) => {
            eprintln!(
                "{}",
                serde_json::json!({"ok":false,"error_code":"invalid_or_unsupported_input","message":e})
            );
            std::process::exit(2);
        }
    }
}
