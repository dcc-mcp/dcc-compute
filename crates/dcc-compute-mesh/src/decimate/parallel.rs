//! Independent work in bounded batches. Keep the caller as a worker and
//! reduce in source order, regardless of actual completion order.
pub(super) const MAX_WORKERS: usize = 8;

pub(super) fn workers() -> usize {
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(MAX_WORKERS)
}

pub(super) fn ordered<T: Sync, R: Send>(
    items: &[T],
    count: usize,
    job: impl Fn(&T) -> Result<R, String> + Sync,
) -> Result<Vec<R>, String> {
    if count <= 1 || items.len() < 2 {
        return items.iter().map(job).collect();
    }
    let mut result = Vec::with_capacity(items.len());
    let job = &job;
    for batch in items.chunks(count) {
        std::thread::scope(|scope| -> Result<(), String> {
            let mut tasks = Vec::with_capacity(batch.len() - 1);
            for item in &batch[1..] {
                tasks.push(
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || job(item))
                        .map_err(|e| e.to_string())?,
                );
            }
            result.push(job(&batch[0])?);
            for task in tasks {
                result.push(task.join().map_err(|_| "mesh worker failed")??);
            }
            Ok(())
        })?;
    }
    Ok(result)
}
