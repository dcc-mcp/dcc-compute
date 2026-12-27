check:
    cargo fmt --all -- --check
    cargo test --workspace --locked

test:
    cargo test --workspace --locked
