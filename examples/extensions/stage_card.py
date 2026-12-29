"""Compatibility entry point for the Rust card-review example."""
from pathlib import Path
import sys

if __package__:
    from .stage_native import install as stage_native
else:
    from stage_native import install as stage_native


def install(executable, target):
    return stage_native(executable, target, Path(__file__).with_name("card-review") / "manifest.json")


if __name__ == "__main__":
    print(install(*sys.argv[1:]))
