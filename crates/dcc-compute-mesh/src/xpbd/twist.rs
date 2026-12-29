//! Signed ribbon twist about the line between two edge midpoints.
use crate::{add, cross, dot, len, mul, sub, V};

#[derive(Clone, Copy)]
pub(crate) struct Twist {
    pub indices: [usize; 4],
    pub rest_rad: f64,
    pub compliance: f64,
}

pub(crate) fn angle_gradient(
    [left, right, next_left, next_right]: [V; 4],
) -> Result<(f64, [V; 4]), String> {
    let delta = mul(add(sub(next_left, left), sub(next_right, right)), 0.5);
    let length = len(delta);
    if length <= 1e-10 || !length.is_finite() {
        return Err("collapsed ribbon segment axis".into());
    }
    let n = mul(delta, 1. / length);
    let first = sub(right, left);
    let next = sub(next_right, next_left);
    let a = sub(first, mul(n, dot(n, first)));
    let b = sub(next, mul(n, dot(n, next)));
    if [a, b]
        .iter()
        .any(|&p| !len(p).is_finite() || len(p) <= 1e-10)
    {
        return Err("undefined projected ribbon width".into());
    }
    let angle = libm::atan2(dot(n, cross(a, b)), dot(a, b));
    // Derivatives wrt both widths, then the moving axis. Omitting the
    // latter would introduce a spurious torque for oblique cross sections.
    let ga = mul(cross(n, a), -1. / dot(a, a));
    let gb = mul(cross(n, b), 1. / dot(b, b));
    let gn = add(mul(ga, -dot(n, first)), mul(gb, -dot(n, next)));
    let half = mul(sub(gn, mul(n, dot(n, gn))), 0.5 / length);
    let gradients = [
        mul(add(ga, half), -1.),
        sub(ga, half),
        sub(half, gb),
        add(gb, half),
    ];
    if !angle.is_finite() || !gradients.iter().all(|&p| crate::finite(p)) {
        return Err("unrepresentable twist gradient".into());
    }
    Ok((angle, gradients))
}

pub(crate) fn residual(angle: f64, rest: f64) -> Result<f64, String> {
    let d = angle - rest;
    let wrapped = libm::atan2(libm::sin(d), libm::cos(d));
    if !wrapped.is_finite() || wrapped.abs() >= std::f64::consts::PI - 1e-7 {
        return Err("ambiguous half-turn twist".into());
    }
    Ok(wrapped)
}

impl Twist {
    pub(super) fn project(
        self,
        positions: &mut [V],
        mass: &[f64],
        h2: f64,
        lambda: &mut f64,
    ) -> Result<(), String> {
        let (angle, grad) = angle_gradient(self.indices.map(|i| positions[i]))?;
        let c = residual(angle, self.rest_rad)?;
        let alpha = self.compliance / h2;
        let denom = self
            .indices
            .iter()
            .zip(grad)
            .map(|(&i, g)| mass[i] * dot(g, g))
            .sum::<f64>()
            + alpha;
        if !denom.is_finite() || denom <= 0. {
            return Err("invalid twist inertia or compliance".into());
        }
        let change = (-c - alpha * *lambda) / denom;
        *lambda += change;
        for (index, g) in self.indices.into_iter().zip(grad) {
            positions[index] = add(positions[index], mul(g, mass[index] * change));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_angle_and_oblique_gradient() {
        let x = [[-1., 0., 0.], [1., 0., 0.], [0., -1., 1.], [0., 1., 1.]];
        assert!((angle_gradient(x).unwrap().0 - std::f64::consts::FRAC_PI_2).abs() < 1e-14);
        let y = [
            [-0.4, 0.3, 0.],
            [1.2, 0., -0.1],
            [0.1, -0.2, 2.],
            [0.2, 1.1, 1.7],
        ];
        for points in [x, y] {
            let (_, g) = angle_gradient(points).unwrap();
            for i in 0..4 {
                for j in 0..3 {
                    let mut hi = points;
                    let mut lo = points;
                    hi[i][j] += 1e-6;
                    lo[i][j] -= 1e-6;
                    let reference =
                        (angle_gradient(hi).unwrap().0 - angle_gradient(lo).unwrap().0) / 2e-6;
                    assert!((reference - g[i][j]).abs() < 1e-8, "{i} {j}");
                }
            }
            let force = g.into_iter().fold([0.; 3], add);
            let torque = points
                .into_iter()
                .zip(g)
                .fold([0.; 3], |s, (p, f)| add(s, cross(p, f)));
            assert!(len(force) < 1e-12 && len(torque) < 1e-12);
        }
    }
    #[test]
    fn rejects_degenerate_axes_and_ambiguous_turns() {
        assert!(angle_gradient([[0.; 3]; 4]).is_err());
        assert!(angle_gradient([[0., 0., 0.], [0., 0., 1.], [0., 0., 2.], [0., 0., 3.]]).is_err());
        assert!(residual(std::f64::consts::PI, 0.).is_err());
        assert!(residual(-3., 3.).unwrap().abs() < 0.3);
    }
}
