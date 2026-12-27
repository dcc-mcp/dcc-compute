# AGENTS.md

- Keep compute kernels host-neutral and read-only for inspections; adapters own scene selection and modification.
- Use one implementation behind the SDK and CLI; do not duplicate algorithms in transport layers.
- Add deterministic synthetic positive/negative fixtures before broadening numerical claims.
- Be explicit about partial/unsupported results, tolerances, units and input revision.
- Never include user assets, private capture data, machine-specific paths or logs in commits.
- Run `cargo fmt --all -- --check` and `cargo test --workspace --locked`.
- Follow the organisation repository and CI resource contracts. Ordinary PRs use Linux/Windows; macOS is opt-in by `ci:macos`.
