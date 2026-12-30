//! Local, file-backed adapter for reviewed jobs larger than a transport frame.
use dcc_compute_mesh::decimate::{decimate, Request};
use std::{
    env,
    fs::File,
    io::{BufWriter, Read, Write},
    path::PathBuf,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let files: Vec<_> = env::args_os().skip(1).map(PathBuf::from).collect();
    let [input, output] = files.as_slice() else {
        return Err("expected request and new report paths".into());
    };
    const MAX: u64 = 192 * 1024 * 1024;
    let mut raw = Vec::new();
    File::open(input)?.take(MAX + 1).read_to_end(&mut raw)?;
    if raw.len() as u64 > MAX {
        return Err("job exceeds the local file budget".into());
    }
    let job: Request = serde_json::from_slice(&raw)?;
    drop(raw);
    if job.review.is_none() {
        return Err("host jobs require review settings".into());
    }
    let result = decimate(job)?;
    let mut file = BufWriter::new(File::create_new(output)?);
    serde_json::to_writer(&mut file, &result)?;
    file.flush()?;
    if !result.review.as_ref().is_some_and(|v| v.accepted) {
        return Err("LOD failed review; output is diagnostic only".into());
    }
    Ok(())
}
