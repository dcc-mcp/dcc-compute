# Motion quality observations

The optional `motion` feature exposes `motion quality` and
`compute_motion_ops__quality` over the same read-only Rust implementation.
Use [the example](../examples/motion/quality.json) with an explicit source
revision, world positions in meters and strictly increasing sample times
in seconds. Keep unobserved positions as JSON null. Normalize host axes
and units before the call. The input is an evaluated trajectory, separate
from the editable animation.

## Measurements

- A contact window includes both sample indices. Supply a world-space
  support point at each sample. For a plane, give its unit normal too.
  Positive gap is lifted along the normal and negative gap is penetration.
  Drift is tangent displacement relative to the first support offset,
  so an actor riding a moving platform can remain planted.
- Without a plane normal, the target represents an explicit point to
  track, such as a handle on a cup. No contact test runs outside a window.
  A track without contact evidence cannot earn a contact pass.
- Velocity change uses adjacent segment velocities. Acceleration uses the
  elapsed time between segment midpoints. Compare adjacent accelerations
  to detect abrupt changes. These are sampled differences, not bounds on
  unsampled motion.
- For loops the final sample is the repeated boundary. Supply its
  expected root displacement as `loop_delta_m`. The position error
  subtracts that displacement. The derivative check compares the first
  and last interval velocities. Omit the displacement for non-loop clips.

Positive confidence is carried through to each finding. Zero confidence
or missing support creates unknown evidence. Confirmed failures take
precedence over unknowns. The first 128 findings are returned in input
order, along with uncapped counts and maxima for the entire evaluation.
A pass only applies to the declared measurements and thresholds. Collision,
cloth, projected appearance and native authoring need separate checks.

## Synthetic native readback

A local check authored five samples at 24 fps, saved and reopened editable
Blender and Maya files and measured the same foot track after coordinate
conversion. Both reads detected 20 mm of drift, a signed gap of -15 mm and
one velocity seam. Correcting the second key removed those violations while
retaining the lift and root travel. This was numeric readback, without a
viewport playback or visual-quality verdict.
