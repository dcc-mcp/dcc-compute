//! Independent stdio policy guest. It has no dependency on a compute crate.
use serde_json::{json, Value};
use std::io::{self, Read};

fn evaluate(msg: &Value) -> Option<Value> {
    if msg["protocol"] != "dcc-compute/stdio-2"
        || msg["version"] != 2
        || msg["operation"] != "review_twist"
    {
        return None;
    }
    let args = &msg["arguments"];
    let revision = args["revision"].as_str()?;
    let times = args["times_s"].as_array()?;
    let errors = args["errors_deg"].as_array()?;
    let limit = args["limit_deg"].as_f64()?;
    if limit < 0. || times.is_empty() || times.len() != errors.len() {
        return None;
    }
    let mut flagged = 0usize;
    let mut previous = None;
    let mut peak = -1.;
    let mut peak_time = 0.;
    for (t, d) in times.iter().zip(errors) {
        let t = t.as_f64()?;
        let d = d.as_f64()?;
        if previous.is_some_and(|p| t <= p) || !(0.0..=180.).contains(&d) {
            return None;
        }
        if d > limit {
            flagged += 1;
        }
        if d > peak {
            peak = d;
            peak_time = t;
        }
        previous = Some(t);
    }
    Some(json!({"revision":revision,"flagged":flagged,"peak_deg":peak,"peak_time_s":peak_time}))
}

fn main() {
    let mut input = Vec::new();
    let limit = 1024 * 1024;
    if io::stdin().take(limit + 1).read_to_end(&mut input).is_err() || input.len() as u64 > limit {
        std::process::exit(2);
    }
    match serde_json::from_slice(&input)
        .ok()
        .as_ref()
        .and_then(evaluate)
    {
        Some(output) => println!("{output}"),
        None => std::process::exit(2),
    }
}
