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
        if args.len() != 4 || args[1] != "mesh" {
            return Err(
                "usage: dcc-compute mesh inspect|swept input.json OR dcc-compute mcp-serve".into(),
            );
        }
        let raw = std::fs::read_to_string(&args[3]).map_err(|e| e.to_string())?;
        match args[2].as_str() {
            "inspect" => serde_json::to_value(dcc_compute_mesh::inspect(
                serde_json::from_str(&raw).map_err(|e| e.to_string())?,
            )?)
            .map_err(|e| e.to_string()),
            "swept" => serde_json::to_value(dcc_compute_mesh::sweep(
                serde_json::from_str(&raw).map_err(|e| e.to_string())?,
            )?)
            .map_err(|e| e.to_string()),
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
