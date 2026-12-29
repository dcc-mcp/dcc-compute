mod mcp;

use dcc_compute_cli::{capabilities, invoke, refusal};
use serde_json::Value;
use std::{
    env,
    io::{self, Read},
};

fn execute(args: &[String]) -> Result<Value, String> {
    let [domain, command, path] = args else {
        return Err(
            "usage: dcc-compute capabilities | <domain> <operation> <input.json|-> | mcp-serve"
                .into(),
        );
    };
    let mut raw = Vec::new();
    const LIMIT: u64 = dcc_compute_cli::MAX_INPUT_BYTES as u64;
    let input: Box<dyn Read> = if path == "-" {
        Box::new(io::stdin())
    } else {
        Box::new(std::fs::File::open(path).map_err(|e| e.to_string())?)
    };
    input
        .take(LIMIT + 1)
        .read_to_end(&mut raw)
        .map_err(|e| e.to_string())?;
    if raw.len() as u64 > LIMIT {
        return Err("JSON input exceeds 16 MiB".into());
    }
    let value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
    Ok(invoke(domain, command, value))
}

fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    if args == ["mcp-serve"] {
        if let Err(e) = mcp::serve(io::stdin().lock(), io::stdout().lock()) {
            eprintln!("{e}");
            std::process::exit(2)
        }
        return;
    }
    let response = if args == ["capabilities"] {
        capabilities()
    } else {
        execute(&args).unwrap_or_else(refusal)
    };
    if response["ok"] == true {
        println!("{response}")
    } else {
        eprintln!("{response}");
        std::process::exit(2)
    }
}
