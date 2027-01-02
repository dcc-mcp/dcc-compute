# Rest-aware rigid motion transfer

The optional `motion` feature exposes `motion retarget` and
`compute_motion_ops__retarget` through one Rust implementation. Start with
the [two-skeleton example](../examples/motion/retarget.json).

## Coordinate and animation contract

Inputs use meters, seconds, right-handed coordinates and XYZW unit
quaternions. Specify Y or Z up and the rotation mapping the source frame
into the target frame. Joint transforms are local to a parent that appears
earlier in the list. An optional inverse bind is a row-major inverse of
the rigid world rest matrix. The solver checks it against that hierarchy.
Bake any scale, constraint or driver outside the solver. Unsupported or
ambiguous mappings fail explicitly.

A link names one source and one target joint. Supply the ancestor chain
even for a partial layer. Zero weight establishes correspondence while
leaving the target channel untouched. Weights through one blend from an
existing aligned target track or its rest transform. For a finger-only
layer, mask the wrist and its parents to zero. A wrist contribution needs
its own explicit nonzero weight. Unmapped joints are listed in the report.
Branches must preserve their parent mapping. Twist rotations use the same
rest-frame conversion and are never distributed to inferred helper joints.

For world rest rotations S and T and coordinate rotation C, the local basis
is B = inverse(T) C S. The source local rest-relative rotation is conjugated
by B before applying the target local rest. Child translation offsets use
the parent basis and the target/source rest-length ratio. Root offsets use
the coordinate rotation and `root_translation_scale`. Choose zero to hold
the target root in place or one to preserve travel in meters. Zero-length
bones cannot supply a translation ratio.

Existing target keys require matching times and interpolation. A protected
target channel cannot be overwritten. Newly mapped keys retain their
protection and timing. Scalar channels need a separate semantic contract.
A successful transfer does not certify collision, balance or contact.

## Verification

The analytic test samples 201 poses, including endpoints, across differently
named rigs with a quarter-turn rest-axis change and doubled limb lengths.
It checks the independent trigonometric end-effector trajectory. Tests also
cover quaternion signs, root policy, parent-space offsets, invalid binds,
duplicate mappings and byte-exact retention of unselected body tracks.

A separate native evaluation saved and reopened both rigs in Blender and
Maya. The maximum positional error over 25 sampled frames in each host
was below 0.000001 m with explicit linear interpolation. Endpoint checks
alone missed a discrepancy when Blender defaulted to Bezier interpolation.
These checks cover editable numeric readback. Rendered playback, animation
exchange and general multi-axis interpolation require independent evidence.
