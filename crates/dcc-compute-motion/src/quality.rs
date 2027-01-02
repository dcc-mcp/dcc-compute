//! Read-only measurements of evaluated world trajectories. Contacts are
//! observations supplied by a host, never inferred from proximity.

use super::{id, norm, valid, V};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

const MAX_FINDINGS: usize = 128;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub schema_version: u32,
    pub revision: String,
    pub coordinate_space: String,
    pub unit: String,
    pub times_s: Vec<f64>,
    pub limits: Limits,
    pub tracks: Vec<Trajectory>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    pub drift_m: f64,
    pub gap_m: f64,
    pub tracking_m: f64,
    pub velocity_change_m_s: f64,
    pub acceleration_change_m_s2: f64,
    pub seam_m: f64,
    pub seam_velocity_m_s: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Trajectory {
    pub object_id: String,
    pub joint_id: String,
    pub confidence: f64,
    pub positions_m: Vec<Option<V>>,
    /// The final sample is the duplicate boundary plus this root displacement.
    pub loop_delta_m: Option<V>,
    pub contacts: Vec<Contact>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Contact {
    pub first: usize,
    pub last: usize,
    pub support_id: String,
    /// Unit plane normal for a stance. Omit it for point-to-point tracking.
    pub normal: Option<V>,
    /// One point on the support per inclusive sample, in world meters.
    pub targets_m: Vec<Option<V>>,
}

#[derive(Debug, Serialize)]
pub struct Finding {
    pub object_id: String,
    pub joint_id: String,
    pub support_id: Option<String>,
    pub confidence: f64,
    pub time_s: f64,
    pub metric: &'static str,
    pub value: f64,
    pub limit: f64,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub schema_version: u32,
    pub revision: String,
    pub read_only: bool,
    pub status: &'static str,
    pub limits: Limits,
    pub measurements: usize,
    pub unknown: usize,
    pub counts: BTreeMap<&'static str, usize>,
    pub worst_abs: BTreeMap<&'static str, f64>,
    pub findings: Vec<Finding>,
    pub truncated: bool,
}

fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}

fn slope(a: V, b: V, dt: f64) -> V {
    sub(b, a).map(|v| v / dt)
}

fn check(r: &Request) -> Result<(), String> {
    let l = r.limits;
    let limits = [
        l.drift_m,
        l.gap_m,
        l.tracking_m,
        l.velocity_change_m_s,
        l.acceleration_change_m_s2,
        l.seam_m,
        l.seam_velocity_m_s,
    ];
    if r.schema_version != 1
        || !id(&r.revision)
        || r.coordinate_space != "world"
        || r.unit != "meters"
        || !(3..=4096).contains(&r.times_s.len())
        || !valid(&r.times_s)
        || r.times_s.windows(2).any(|w| w[1] - w[0] < 1e-9)
        || !valid(&limits)
        || limits.iter().any(|v| *v < 0.)
        || !(1..=256).contains(&r.tracks.len())
    {
        return Err("expected bounded world-meter trajectories and increasing seconds".into());
    }
    let mut identities = BTreeSet::new();
    for t in &r.tracks {
        if !id(&t.object_id)
            || !id(&t.joint_id)
            || !identities.insert((&t.object_id, &t.joint_id))
            || !(0.0..=1.0).contains(&t.confidence)
            || t.positions_m.len() != r.times_s.len()
            || t.positions_m.iter().flatten().any(|v| !valid(v))
            || t.loop_delta_m.is_some_and(|v| !valid(&v))
            || t.contacts.len() > r.times_s.len()
        {
            return Err("invalid trajectory or duplicate joint".into());
        }
        let mut previous = None;
        for w in &t.contacts {
            if w.first > w.last
                || w.last >= r.times_s.len()
                || previous.is_some_and(|last| w.first <= last)
                || !id(&w.support_id)
                || w.targets_m.len() != w.last - w.first + 1
                || w.targets_m.iter().flatten().any(|v| !valid(v))
                || w.normal
                    .is_some_and(|v| !valid(&v) || (norm(v) - 1.).abs() > 1e-8)
            {
                return Err("invalid or overlapping contact window".into());
            }
            previous = Some(w.last);
        }
    }
    Ok(())
}

struct Review<'a> {
    track: &'a Trajectory,
    times: &'a [f64],
    report: &'a mut Report,
}

impl Review<'_> {
    fn measure(
        &mut self,
        i: usize,
        support: Option<&str>,
        metric: &'static str,
        value: f64,
        limit: f64,
    ) {
        let report = &mut self.report;
        report.measurements += 1;
        let worst = report.worst_abs.entry(metric).or_default();
        *worst = worst.max(value.abs());
        if value.abs() <= limit {
            return;
        }
        *report.counts.entry(metric).or_default() += 1;
        if report.findings.len() == MAX_FINDINGS {
            report.truncated = true;
            return;
        }
        report.findings.push(Finding {
            object_id: self.track.object_id.clone(),
            joint_id: self.track.joint_id.clone(),
            confidence: self.track.confidence,
            support_id: support.map(str::to_owned),
            time_s: self.times[i],
            metric,
            value,
            limit,
        });
    }

    fn contacts(&mut self) {
        let limits = self.report.limits;
        let track = self.track;
        if track.contacts.is_empty() {
            self.report.unknown += 1;
        }
        for w in &track.contacts {
            let mut initial = None;
            let support = Some(w.support_id.as_str());
            for (j, target) in w.targets_m.iter().enumerate() {
                let i = w.first + j;
                let (Some(point), Some(origin)) = (track.positions_m[i], *target) else {
                    self.report.unknown += 1;
                    continue;
                };
                let offset = sub(point, origin);
                if let Some(normal) = w.normal {
                    let gap = offset.iter().zip(normal).map(|(v, n)| v * n).sum::<f64>();
                    let tangent = sub(offset, normal.map(|n| gap * n));
                    self.measure(i, support, "gap_m", gap, limits.gap_m);
                    if j == 0 {
                        initial = Some(tangent);
                    }
                    if let Some(first) = initial {
                        self.measure(
                            i,
                            support,
                            "drift_m",
                            norm(sub(tangent, first)),
                            limits.drift_m,
                        );
                    } else {
                        self.report.unknown += 1;
                    }
                } else {
                    self.measure(i, support, "tracking_m", norm(offset), limits.tracking_m);
                }
            }
        }
    }

    fn motion(&mut self) {
        let track = self.track;
        let points = &track.positions_m;
        let limits = self.report.limits;
        let times = self.times;
        let velocity = |i: usize| Some(slope(points[i]?, points[i + 1]?, times[i + 1] - times[i]));
        let mut previous = None;
        for i in 1..points.len() - 1 {
            let (Some(a), Some(b)) = (velocity(i - 1), velocity(i)) else {
                self.report.unknown += 1;
                previous = None;
                continue;
            };
            self.measure(
                i,
                None,
                "velocity_change_m_s",
                norm(sub(b, a)),
                limits.velocity_change_m_s,
            );
            let acceleration = slope(a, b, (times[i + 1] - times[i - 1]) * 0.5);
            if let Some(last) = previous {
                self.measure(
                    i,
                    None,
                    "acceleration_change_m_s2",
                    norm(sub(acceleration, last)),
                    limits.acceleration_change_m_s2,
                );
            }
            previous = Some(acceleration);
        }
        if let Some(delta) = track.loop_delta_m {
            let end = points.len() - 1;
            if let (Some(first), Some(last)) = (points[0], points[end]) {
                self.measure(
                    end,
                    None,
                    "seam_m",
                    norm(sub(sub(last, first), delta)),
                    limits.seam_m,
                );
            } else {
                self.report.unknown += 1;
            }
            if let (Some(first), Some(last)) = (velocity(0), velocity(end - 1)) {
                self.measure(
                    end,
                    None,
                    "seam_velocity_m_s",
                    norm(sub(last, first)),
                    limits.seam_velocity_m_s,
                );
            } else {
                self.report.unknown += 1;
            }
        }
    }
}

/// Check host-evaluated samples without editing their underlying clip.
pub fn inspect(input: Request) -> Result<Report, String> {
    check(&input)?;
    let mut report = Report {
        schema_version: 1,
        revision: input.revision.clone(),
        read_only: true,
        status: "passed",
        limits: input.limits,
        measurements: 0,
        unknown: 0,
        counts: BTreeMap::new(),
        worst_abs: BTreeMap::new(),
        findings: Vec::new(),
        truncated: false,
    };
    for track in &input.tracks {
        if track.confidence == 0. {
            report.unknown += 1;
            continue;
        }
        let mut review = Review {
            track,
            times: &input.times_s,
            report: &mut report,
        };
        review.contacts();
        review.motion();
    }
    if !report.counts.is_empty() {
        report.status = "failed";
    } else if report.unknown > 0 {
        report.status = "unknown";
    }
    Ok(report)
}
