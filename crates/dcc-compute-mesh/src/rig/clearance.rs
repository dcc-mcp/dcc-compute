//! Fit a smooth one-axis clearance offset to sampled, skinned cloth.
//! The host supplies a local metric frame with +Z pointing away from
//! the obstacle. Its transforms and skin coefficients are held fixed.
use crate::{finite, Tri};

#[derive(Debug, Clone, Copy)]
pub struct Patch {
    pub points_m: Tri,
    /// Sum of the translated drivers' linear skin weights at each corner.
    pub response: [f64; 3],
}

pub struct Pose<'a> {
    pub fixed: &'a [Tri],
    pub movable: &'a [Patch],
    /// Value of a caller-supplied easing curve, from 0 to 1.
    pub gain: f64,
}

#[derive(Debug)]
pub struct Fit {
    pub peak_m: f64,
    pub offsets_m: Vec<f64>,
    pub projected_pairs: usize,
}

fn valid(tri: &Tri) -> bool {
    tri.iter()
        .all(|&p| finite(p) && p.iter().all(|v| v.abs() <= 1e6))
        && !crate::topology::is_degenerate_triangle(tri[0], tri[1], tri[2])
}

fn projected_bounds(t: &Tri) -> [[f64; 2]; 2] {
    std::array::from_fn(|i| {
        let [a, b, c] = t.map(|v| v[i]);
        [a.min(b).min(c), a.max(b).max(c)]
    })
}

/// Conservative order along Z for all selected triangle pairs whose XY
/// bounds overlap. A weighted vertex moves by response * gain * peak.
/// The bound covers the entire triangle by convexity, but it may push
/// farther than necessary. It has no guarantee between input poses or
/// against unselected geometry. Reject an infeasible fit without clamping.
pub fn fit(poses: &[Pose<'_>], gap_m: f64, limit_m: f64, quantum_m: f64) -> Result<Fit, String> {
    if poses.is_empty()
        || poses.len() > 4096
        || ![gap_m, limit_m, quantum_m]
            .iter()
            .all(|v| (0.0..=1e6).contains(v))
    {
        return Err("invalid clearance settings".into());
    }
    let mut work = 64_000_000usize;
    let mut projected_pairs = 0;
    let mut peak = 0_f64;
    for pose in poses {
        let count = pose
            .fixed
            .len()
            .checked_mul(pose.movable.len())
            .ok_or("clearance budget")?;
        work = work.checked_sub(count).ok_or("clearance budget")?;
        if count == 0
            || pose.fixed.len() > 100_000
            || pose.movable.len() > 100_000
            || !(0.0..=1.).contains(&pose.gain)
            || !pose.fixed.iter().all(valid)
        {
            return Err("invalid clearance pose".into());
        }
        let fixed: Vec<_> = pose
            .fixed
            .iter()
            .map(|tri| {
                let [a, b, c] = tri.map(|p| p[2]);
                (projected_bounds(tri), a.max(b).max(c) + gap_m)
            })
            .collect();
        for patch in pose.movable {
            if !valid(&patch.points_m) || !patch.response.iter().all(|v| (0.0..=1.).contains(v)) {
                return Err("invalid movable triangle".into());
            }
            let bounds = projected_bounds(&patch.points_m);
            let mut support = f64::NEG_INFINITY;
            for &(b, z) in &fixed {
                if (0..2).all(|i| bounds[i][0] <= b[i][1] && b[i][0] <= bounds[i][1]) {
                    projected_pairs += 1;
                    support = support.max(z);
                }
            }
            for (p, w) in patch.points_m.into_iter().zip(patch.response) {
                let deficit = support - p[2];
                if deficit > 0. {
                    let response = w * pose.gain;
                    if response <= 0. {
                        return Err("pinned clearance conflict".into());
                    }
                    peak = peak.max(deficit / response);
                }
            }
        }
    }
    if quantum_m > 0. {
        // Division can overshoot an integer even when the corresponding
        // representable multiple exactly meets the required displacement.
        let units = (peak / quantum_m).floor();
        let lower = units * quantum_m;
        let rounded = if lower >= peak {
            lower
        } else {
            (units + 1.) * quantum_m
        };
        if rounded < peak {
            return Err("unrepresentable clearance increment".into());
        }
        peak = rounded;
    }
    if !peak.is_finite() || peak > limit_m {
        return Err("clearance exceeds displacement limit".into());
    }
    Ok(Fit {
        peak_m: peak,
        projected_pairs,
        offsets_m: poses.iter().map(|p| p.gain * peak).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tri(x: f64, z: f64) -> Tri {
        [[x, 0., z], [x + 1., 0., z], [x, 1., z]]
    }
    #[test]
    fn clearance_respects_response_easing_and_caps() {
        let fixed = [tri(0., 0.), tri(4., 10.)];
        let movable = [Patch {
            points_m: tri(0., -0.01),
            response: [1., 0.5, 1.],
        }];
        let pose = Pose {
            fixed: &fixed,
            movable: &movable,
            gain: 0.5,
        };
        let data = [pose];
        let result = fit(&data, 0.001, 0.05, 0.005).unwrap();
        assert_eq!(result.projected_pairs, 1);
        assert!((result.peak_m - 0.045).abs() < 1e-12);
        assert!(result.offsets_m[0] * 0.5 >= 0.011);
        assert!(fit(&data, 0.001, 0.04, 0.).is_err());
    }
    #[test]
    fn quantization_respects_an_exact_limit_without_rounding_down() {
        let fixed = [tri(0., 0.)];
        let check = |depth: f64| {
            let movable = [Patch {
                points_m: tri(0., -depth),
                response: [1.; 3],
            }];
            fit(
                &[Pose {
                    fixed: &fixed,
                    movable: &movable,
                    gain: 1.,
                }],
                0.,
                0.07,
                0.01,
            )
        };
        assert_eq!(check(0.07).unwrap().peak_m, 0.07);
        assert!(check(0.07_f64.next_up()).is_err());
    }
    #[test]
    fn a_pinned_contact_is_a_failure_but_a_separate_patch_stays_fixed() {
        let fixed = [tri(0., 0.)];
        let mut movable = [Patch {
            points_m: tri(0., 0.),
            response: [0.; 3],
        }];
        let check = |p: &[Patch]| {
            fit(
                &[Pose {
                    fixed: &fixed,
                    movable: p,
                    gain: 1.,
                }],
                0.01,
                1.,
                0.,
            )
        };
        assert!(check(&movable).is_err());
        movable[0].points_m = tri(3., 0.);
        assert_eq!(check(&movable).unwrap().peak_m, 0.);
        movable[0].response[1] = f64::NAN;
        assert!(check(&movable).is_err());
    }
}
