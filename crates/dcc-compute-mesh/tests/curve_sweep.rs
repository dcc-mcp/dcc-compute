use dcc_compute_mesh::curve_sweep::{
    sweep_curve, CurveSection, FrameMethod, ProfileSpec, SweepErrorCode, SweepQualityStatus,
    SweepRequest, SWEEP_SCHEMA_VERSION,
};
use dcc_compute_mesh::{Check, CoordinateSpace, Face, Object, Snapshot, Unit, Vertex, V};

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn len(a: V) -> f64 {
    dot(a, a).sqrt()
}

fn normalize(a: V) -> V {
    let l = len(a);
    [a[0] / l, a[1] / l, a[2] / l]
}

fn quarter_circle_request(radius: f64, sections_count: usize, samples: usize) -> SweepRequest {
    let sections = (0..sections_count)
        .map(|i| {
            let theta = (std::f64::consts::FRAC_PI_2) * (i as f64) / ((sections_count - 1) as f64);
            CurveSection {
                section_id: format!("qc_{i:03}"),
                position: [theta.cos(), theta.sin(), 0.0],
                radius,
                tangent: Some([-theta.sin(), theta.cos(), 0.0]),
            }
        })
        .collect();
    SweepRequest {
        schema_version: SWEEP_SCHEMA_VERSION,
        revision: format!("qc-r-{radius:.2}"),
        unit: Unit::Meters,
        is_closed_curve: false,
        initial_normal: Some([1.0, 0.0, 0.0]),
        frame_method: FrameMethod::RotationMinimizing,
        cap_start: false,
        cap_end: false,
        local_collapse_tolerance: None,
        profile: ProfileSpec::Circle { samples },
        sections,
    }
}

fn taper_request(cap_start: bool, cap_end: bool, mid_radius_override: Option<f64>) -> SweepRequest {
    let n = 11usize;
    let sections = (0..n)
        .map(|i| {
            let z = (i as f64) / ((n - 1) as f64);
            let r = if i == 5 {
                mid_radius_override.unwrap_or(0.20 + 0.50 * z)
            } else {
                0.20 + 0.50 * z
            };
            CurveSection {
                section_id: format!("taper_{i:02}"),
                position: [0.0, 0.0, z],
                radius: r,
                tangent: None,
            }
        })
        .collect();
    SweepRequest {
        schema_version: SWEEP_SCHEMA_VERSION,
        revision: "z-taper-1".to_string(),
        unit: Unit::Meters,
        is_closed_curve: false,
        initial_normal: Some([1.0, 0.0, 0.0]),
        frame_method: FrameMethod::RotationMinimizing,
        cap_start,
        cap_end,
        local_collapse_tolerance: None,
        profile: ProfileSpec::Circle { samples: 16 },
        sections,
    }
}

#[test]
fn quarter_circle_analytic_local_collapse_and_fold_controls() {
    // r = 0.50: forward derivative at inside strand (180 deg) is 1 - 0.50 = +0.50 (clean).
    let r_clean = sweep_curve(&quarter_circle_request(0.50, 33, 16)).unwrap();
    assert!(r_clean.is_clean);
    assert_eq!(r_clean.quality_status, SweepQualityStatus::Clean);
    assert!((r_clean.metrics.min_forward_rate - 0.50).abs() < 1e-12);
    assert_eq!(r_clean.metrics.local_collapse_count, 0);
    assert_eq!(r_clean.metrics.local_fold_count, 0);
    assert!(!r_clean.metrics.global_self_intersection_checked);
    assert!(r_clean.metrics.max_orthogonality_residual < 1e-14);
    assert!(r_clean.metrics.max_ring_radius_residual < 1e-14);

    // r = 1.00: forward derivative at inside strand (180 deg) is 1 - 1.00 = 0.00 (collapse).
    let r_collapse = sweep_curve(&quarter_circle_request(1.00, 33, 16)).unwrap();
    assert!(!r_collapse.is_clean);
    assert_eq!(
        r_collapse.quality_status,
        SweepQualityStatus::LocalCollapseDetected
    );
    assert!(r_collapse.metrics.min_forward_rate.abs() < 1e-12);
    assert!(r_collapse.metrics.local_collapse_count > 0);
    assert_eq!(r_collapse.metrics.local_fold_count, 0);
    assert!(r_collapse
        .local_fold_findings
        .iter()
        .all(|f| f.kind == "local_collapse"));
    // Verify authored radius was not silently shrunk.
    assert!(r_collapse
        .frames
        .iter()
        .all(|f| (f.radius - 1.00).abs() < 1e-15));
    assert!(r_collapse.metrics.max_ring_radius_residual < 1e-14);

    // r = 1.25: forward derivative at inside strand (180 deg) is 1 - 1.25 = -0.25 (fold).
    let r_fold = sweep_curve(&quarter_circle_request(1.25, 33, 16)).unwrap();
    assert!(!r_fold.is_clean);
    assert_eq!(r_fold.quality_status, SweepQualityStatus::LocalFoldDetected);
    assert!((r_fold.metrics.min_forward_rate - (-0.25)).abs() < 1e-12);
    assert!(r_fold.metrics.local_fold_count > 0);
    // Authored radius preserved.
    assert!(r_fold
        .frames
        .iter()
        .all(|f| (f.radius - 1.25).abs() < 1e-15));
    assert!(r_fold.metrics.max_ring_radius_residual < 1e-14);

    // On a regular 16-point circle (22.5 deg steps), reversed vertices lie strictly inside
    // (143.130 deg, 216.870 deg): i.e. 157.5, 180.0, 202.5 degrees.
    let lo_singular = (-1.0_f64 / 1.25).acos().to_degrees();
    let hi_singular = 360.0 - lo_singular;
    assert!((lo_singular - 143.130_102_354).abs() < 1e-6);
    assert!((hi_singular - 216.869_897_646).abs() < 1e-6);
    let mut folded_angles: Vec<f64> = r_fold
        .local_fold_findings
        .iter()
        .filter(|f| f.kind == "local_fold")
        .map(|f| f.profile_angle_deg)
        .collect();
    folded_angles.sort_by(|a, b| a.total_cmp(b));
    folded_angles.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    assert_eq!(folded_angles.len(), 3);
    assert!((folded_angles[0] - 157.5).abs() < 1e-9);
    assert!((folded_angles[1] - 180.0).abs() < 1e-9);
    assert!((folded_angles[2] - 202.5).abs() < 1e-9);
    assert!(folded_angles
        .iter()
        .all(|&a| a > lo_singular && a < hi_singular));
}

#[test]
fn z_taper_smooth_side_normals_and_stable_section_ids() {
    let expected_n0 = normalize([1.0, 0.0, -0.5]);
    let radial_n0 = [1.0, 0.0, 0.0];
    let expected_diff_deg = dot(expected_n0, radial_n0).acos().to_degrees();
    assert!((expected_diff_deg - 26.565_051_177).abs() < 1e-6);

    // Check both uncapped and capped; caps must not pollute side smooth normals.
    let uncapped = sweep_curve(&taper_request(false, false, None)).unwrap();
    let capped = sweep_curve(&taper_request(true, true, None)).unwrap();
    assert!(uncapped.is_clean);
    assert!(capped.is_clean);

    let n_prof = 16usize;
    for i in 0..11 {
        let idx = i * n_prof; // profile angle 0 along +X
        let nu = uncapped.mesh.normals[idx];
        let nc = capped.mesh.normals[idx];
        assert!(
            len(sub(nu, expected_n0)) < 1e-12,
            "section {i} uncapped normal {nu:?} != {expected_n0:?}"
        );
        assert!(
            len(sub(nc, expected_n0)) < 1e-12,
            "section {i} capped normal {nc:?} != {expected_n0:?}"
        );
    }

    // Verify face provenance separates side and cap faces.
    assert!(uncapped.mesh.face_provenance.iter().all(|p| !p.is_cap));
    let cap_count = capped
        .mesh
        .face_provenance
        .iter()
        .filter(|p| p.is_cap)
        .count();
    assert_eq!(cap_count, n_prof * 2);

    // Deterministic digest repeatability.
    let repeat = sweep_curve(&taper_request(false, false, None)).unwrap();
    assert_eq!(uncapped.geometry_digest, repeat.geometry_digest);
    assert_eq!(
        uncapped.source_record.recipe_digest,
        repeat.source_record.recipe_digest
    );

    // Editing one section's radius must preserve all section IDs without renumbering.
    let edited = sweep_curve(&taper_request(false, false, Some(0.95))).unwrap();
    assert_eq!(
        uncapped.source_record.section_ids,
        edited.source_record.section_ids
    );
    assert_ne!(
        uncapped.source_record.recipe_digest,
        edited.source_record.recipe_digest
    );
    assert_ne!(uncapped.geometry_digest, edited.geometry_digest);
    assert!((edited.frames[5].radius - 0.95).abs() < 1e-15);
    assert!((edited.frames[4].radius - uncapped.frames[4].radius).abs() < 1e-15);
    assert!((edited.frames[6].radius - uncapped.frames[6].radius).abs() < 1e-15);
}

#[test]
fn inflected_3d_curve_513_sections_rmf_vs_frenet() {
    let n = 513usize;
    let sections = (0..n)
        .map(|i| {
            let t = (i as f64) / ((n - 1) as f64);
            let x = t * 4.0;
            let y = (t * std::f64::consts::TAU).sin();
            let z = 0.25 * (t * std::f64::consts::TAU).sin();
            CurveSection {
                section_id: format!("inf_{i:04}"),
                position: [x, y, z],
                radius: 0.08,
                tangent: None,
            }
        })
        .collect();
    let req = SweepRequest {
        schema_version: SWEEP_SCHEMA_VERSION,
        revision: "inflected-513x16".to_string(),
        unit: Unit::Meters,
        is_closed_curve: false,
        initial_normal: None,
        frame_method: FrameMethod::RotationMinimizing,
        cap_start: false,
        cap_end: false,
        local_collapse_tolerance: None,
        profile: ProfileSpec::Circle { samples: 16 },
        sections,
    };
    let report = sweep_curve(&req).unwrap();
    assert!(report.is_clean);
    assert_eq!(report.frames.len(), 513);
    assert_eq!(report.mesh.vertices.len(), 513 * 16);
    assert!(report.metrics.max_orthogonality_residual < 1e-14);
    assert!(report.metrics.max_handedness_error < 1e-14);
    assert!(report.metrics.max_ring_radius_residual < 1e-14);

    // At the inflection point, Frenet flips while RMF remains smooth.
    assert!(report.baseline_comparison.frenet_flip_count >= 1);
    assert!(
        report.baseline_comparison.rmf_max_frame_step_deg
            < report.baseline_comparison.frenet_max_frame_step_deg
    );
    assert!(report.baseline_comparison.max_vertex_distance > 0.0);
    assert!(report.baseline_comparison.p95_vertex_distance > 0.0);
}

#[test]
fn swept_cylinder_passes_mesh_quality_oracle_and_outward_winding() {
    let report = sweep_curve(&taper_request(true, true, None)).unwrap();
    let vertices: Vec<Vertex> = report
        .mesh
        .vertices
        .iter()
        .enumerate()
        .map(|(i, &p)| Vertex {
            id: format!("v_{i}"),
            position: p,
        })
        .collect();
    let faces: Vec<Face> = report
        .mesh
        .triangles
        .iter()
        .enumerate()
        .map(|(i, &tri)| {
            // Verify side triangle geometric winding points outward radially, and pass
            // returned corner normals unchanged to the oracle for both side and cap faces.
            let a = report.mesh.vertices[tri[0]];
            let b = report.mesh.vertices[tri[1]];
            let c = report.mesh.vertices[tri[2]];
            let fn_dir = cross(sub(b, a), sub(c, a));
            let corner_normals = report.mesh.corner_normals[i];
            if !report.mesh.face_provenance[i].is_cap {
                let radial = [a[0], a[1], 0.0];
                assert!(dot(fn_dir, radial) > 0.0, "side face {i} wound inward");
            } else {
                let geo_n = normalize(fn_dir);
                for cn in corner_normals {
                    assert!(
                        dot(cn, geo_n) > 1.0 - 1e-12,
                        "cap face {i} corner normal {cn:?} opposes geometric normal {geo_n:?}"
                    );
                }
            }
            Face {
                id: format!("f_{i}"),
                component_id: Some("taper_body".to_string()),
                vertices: tri,
                corner_normals: Some(corner_normals),
            }
        })
        .collect();
    let snap = Snapshot {
        schema_version: 1,
        coordinate_space: CoordinateSpace::World,
        checks: vec![Check::Topology, Check::Normals],
        revision: "sweep-oracle-check".to_string(),
        unit: Unit::Meters,
        tolerance_m: 1e-6,
        objects: vec![Object {
            id: "swept_taper".to_string(),
            transform_determinant: 1.0,
            vertices,
            faces,
        }],
    };
    let qa = dcc_compute_mesh::inspect(snap).unwrap();
    assert!(
        qa.findings.is_empty(),
        "unexpected mesh oracle findings: {:?}",
        qa.findings
    );
}

#[test]
fn explicit_refusals_for_unsupported_or_invalid_inputs() {
    let base = taper_request(false, false, None);

    // Closed-loop curve closure rejected.
    let mut closed = base.clone();
    closed.is_closed_curve = true;
    assert_eq!(
        sweep_curve(&closed).unwrap_err().code,
        SweepErrorCode::ClosedLoopUnsupported
    );

    // Unsupported schema version.
    let mut bad_ver = base.clone();
    bad_ver.schema_version = 99;
    assert_eq!(
        sweep_curve(&bad_ver).unwrap_err().code,
        SweepErrorCode::UnsupportedSchemaVersion
    );

    // Duplicate section ID.
    let mut dup = base.clone();
    dup.sections[1].section_id = dup.sections[0].section_id.clone();
    assert_eq!(
        sweep_curve(&dup).unwrap_err().code,
        SweepErrorCode::InvalidInput
    );

    // Near-zero tangent (coincident points).
    let mut zero_seg = base.clone();
    zero_seg.sections[2].position = zero_seg.sections[1].position;
    assert_eq!(
        sweep_curve(&zero_seg).unwrap_err().code,
        SweepErrorCode::NearZeroTangent
    );

    // Hairpin reversal.
    let mut rev = base.clone();
    rev.sections = vec![
        CurveSection {
            section_id: "a".into(),
            position: [0.0, 0.0, 0.0],
            radius: 0.1,
            tangent: None,
        },
        CurveSection {
            section_id: "b".into(),
            position: [1.0, 0.0, 0.0],
            radius: 0.1,
            tangent: None,
        },
        CurveSection {
            section_id: "c".into(),
            position: [0.0, 0.0, 0.0],
            radius: 0.1,
            tangent: None,
        },
    ];
    assert_eq!(
        sweep_curve(&rev).unwrap_err().code,
        SweepErrorCode::TangentReversal
    );

    // Collapsed radius.
    let mut zero_r = base.clone();
    zero_r.sections[3].radius = 0.0;
    assert_eq!(
        sweep_curve(&zero_r).unwrap_err().code,
        SweepErrorCode::CollapsedProfile
    );

    // Degenerate polygon profile (zero area).
    let mut bad_poly = base.clone();
    bad_poly.profile = ProfileSpec::Polygon {
        points: vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
    };
    assert_eq!(
        sweep_curve(&bad_poly).unwrap_err().code,
        SweepErrorCode::CollapsedProfile
    );

    // Too few circle samples.
    let mut bad_circ = base.clone();
    bad_circ.profile = ProfileSpec::Circle { samples: 2 };
    assert_eq!(
        sweep_curve(&bad_circ).unwrap_err().code,
        SweepErrorCode::CollapsedProfile
    );

    // Non-finite position.
    let mut nan_pos = base.clone();
    nan_pos.sections[0].position[0] = f64::NAN;
    assert_eq!(
        sweep_curve(&nan_pos).unwrap_err().code,
        SweepErrorCode::NonFiniteValue
    );

    // Initial normal parallel to tangent.
    let mut par_n = base;
    par_n.initial_normal = Some([0.0, 0.0, 1.0]);
    assert_eq!(
        sweep_curve(&par_n).unwrap_err().code,
        SweepErrorCode::InvalidInitialNormal
    );
}

#[test]
fn source_record_and_recipe_digest_preserve_initial_normal_and_tolerance() {
    let mut req = taper_request(false, false, None);
    req.initial_normal = Some([0.0, 1.0, 0.0]);
    req.local_collapse_tolerance = None;
    let default_tol = sweep_curve(&req).unwrap();
    assert_eq!(
        default_tol.source_record.initial_normal,
        Some([0.0, 1.0, 0.0])
    );
    assert_eq!(default_tol.source_record.local_collapse_tolerance, None);

    req.local_collapse_tolerance = Some(1e-6);
    let explicit_default = sweep_curve(&req).unwrap();
    assert_eq!(
        explicit_default.source_record.local_collapse_tolerance,
        Some(1e-6)
    );
    assert_eq!(
        default_tol.source_record.recipe_digest,
        explicit_default.source_record.recipe_digest
    );

    req.local_collapse_tolerance = Some(2.0);
    let strict_tol = sweep_curve(&req).unwrap();
    assert_eq!(
        strict_tol.quality_status,
        SweepQualityStatus::LocalCollapseDetected
    );
    assert_ne!(
        default_tol.source_record.recipe_digest,
        strict_tol.source_record.recipe_digest
    );
}

#[test]
fn tangent_override_progression_validation() {
    let mut fwd = taper_request(false, false, None);
    for s in &mut fwd.sections {
        s.tangent = Some([0.0, 0.0, 1.0]);
    }
    assert!(sweep_curve(&fwd).unwrap().is_clean);

    // All-backward overrides must be rejected even though adjacent overrides agree.
    let mut all_back = taper_request(false, false, None);
    for s in &mut all_back.sections {
        s.tangent = Some([0.0, 0.0, -1.0]);
    }
    assert_eq!(
        sweep_curve(&all_back).unwrap_err().code,
        SweepErrorCode::TangentReversal
    );

    // Single backward override must be rejected.
    let mut one_back = taper_request(false, false, None);
    one_back.sections[5].tangent = Some([0.0, 0.0, -1.0]);
    assert_eq!(
        sweep_curve(&one_back).unwrap_err().code,
        SweepErrorCode::TangentReversal
    );

    // Valid forward override at a sharp 90-degree corner.
    let corner = SweepRequest {
        schema_version: SWEEP_SCHEMA_VERSION,
        revision: "sharp-corner-ok".to_string(),
        unit: Unit::Meters,
        is_closed_curve: false,
        initial_normal: Some([0.0, 0.0, 1.0]),
        frame_method: FrameMethod::RotationMinimizing,
        cap_start: false,
        cap_end: false,
        local_collapse_tolerance: None,
        profile: ProfileSpec::Circle { samples: 8 },
        sections: vec![
            CurveSection {
                section_id: "s0".into(),
                position: [0.0, 0.0, 0.0],
                radius: 0.1,
                tangent: Some([1.0, 0.0, 0.0]),
            },
            CurveSection {
                section_id: "s1".into(),
                position: [1.0, 0.0, 0.0],
                radius: 0.1,
                tangent: Some([1.0, 1.0, 0.0]),
            },
            CurveSection {
                section_id: "s2".into(),
                position: [1.0, 1.0, 0.0],
                radius: 0.1,
                tangent: Some([0.0, 1.0, 0.0]),
            },
        ],
    };
    assert!(sweep_curve(&corner).is_ok());
}

#[test]
fn rejects_non_finite_generated_geometry_from_overflow() {
    let req = SweepRequest {
        schema_version: SWEEP_SCHEMA_VERSION,
        revision: "overflow-test".to_string(),
        unit: Unit::Meters,
        is_closed_curve: false,
        initial_normal: Some([1.0, 0.0, 0.0]),
        frame_method: FrameMethod::RotationMinimizing,
        cap_start: false,
        cap_end: false,
        local_collapse_tolerance: None,
        profile: ProfileSpec::Polygon {
            points: vec![[2.0, 0.0], [0.0, 2.0], [-2.0, 0.0], [0.0, -2.0]],
        },
        sections: vec![
            CurveSection {
                section_id: "a".into(),
                position: [0.0, 0.0, 0.0],
                radius: 1e308,
                tangent: None,
            },
            CurveSection {
                section_id: "b".into(),
                position: [0.0, 0.0, 1.0],
                radius: 1e308,
                tangent: None,
            },
        ],
    };
    assert_eq!(
        sweep_curve(&req).unwrap_err().code,
        SweepErrorCode::NonFiniteValue
    );
}

#[test]
fn uv_seam_uses_u_one_without_duplicating_vertices() {
    let req = SweepRequest {
        schema_version: SWEEP_SCHEMA_VERSION,
        revision: "uv-seam-8".to_string(),
        unit: Unit::Meters,
        is_closed_curve: false,
        initial_normal: Some([1.0, 0.0, 0.0]),
        frame_method: FrameMethod::RotationMinimizing,
        cap_start: false,
        cap_end: false,
        local_collapse_tolerance: None,
        profile: ProfileSpec::Circle { samples: 8 },
        sections: vec![
            CurveSection {
                section_id: "a".into(),
                position: [0.0, 0.0, 0.0],
                radius: 1.0,
                tangent: None,
            },
            CurveSection {
                section_id: "b".into(),
                position: [0.0, 0.0, 1.0],
                radius: 1.0,
                tangent: None,
            },
        ],
    };
    let report = sweep_curve(&req).unwrap();
    assert_eq!(report.mesh.vertices.len(), 16);
    assert_eq!(report.mesh.vertex_provenance.len(), 16);

    let seam_idx = report
        .mesh
        .face_provenance
        .iter()
        .position(|p| !p.is_cap && p.profile_segment_index == Some(7))
        .unwrap();
    let uvs = report.mesh.corner_uvs[seam_idx];
    assert!((uvs[0][0] - 0.875).abs() < 1e-12);
    assert!((uvs[1][0] - 1.0).abs() < 1e-12);
    assert!((uvs[2][0] - 1.0).abs() < 1e-12);
}

#[test]
fn offset_polygon_caps_triangulate_without_inverted_triangles() {
    let req = SweepRequest {
        schema_version: SWEEP_SCHEMA_VERSION,
        revision: "offset-rect".to_string(),
        unit: Unit::Meters,
        is_closed_curve: false,
        initial_normal: Some([1.0, 0.0, 0.0]),
        frame_method: FrameMethod::RotationMinimizing,
        cap_start: true,
        cap_end: true,
        local_collapse_tolerance: None,
        profile: ProfileSpec::Polygon {
            points: vec![[1.0, -0.5], [2.0, -0.5], [2.0, 0.5], [1.0, 0.5]],
        },
        sections: vec![
            CurveSection {
                section_id: "a".into(),
                position: [0.0, 0.0, 0.0],
                radius: 1.0,
                tangent: None,
            },
            CurveSection {
                section_id: "b".into(),
                position: [0.0, 0.0, 1.0],
                radius: 1.0,
                tangent: None,
            },
        ],
    };
    let report = sweep_curve(&req).unwrap();
    assert!(report.is_clean);
    let cap_faces: Vec<usize> = report
        .mesh
        .face_provenance
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.is_cap.then_some(i))
        .collect();
    assert_eq!(cap_faces.len(), 4);
    for i in cap_faces {
        let tri = report.mesh.triangles[i];
        let a = report.mesh.vertices[tri[0]];
        let b = report.mesh.vertices[tri[1]];
        let c = report.mesh.vertices[tri[2]];
        let fn_dir = cross(sub(b, a), sub(c, a));
        let cn = report.mesh.corner_normals[i][0];
        assert!(dot(fn_dir, cn) > 0.0, "cap face {i} inverted");
    }
}

#[test]
fn polygon_closing_duplicate_normalized_and_cw_oriented_outward() {
    let make_req = |points: Vec<[f64; 2]>| SweepRequest {
        schema_version: SWEEP_SCHEMA_VERSION,
        revision: "poly-orient".to_string(),
        unit: Unit::Meters,
        is_closed_curve: false,
        initial_normal: Some([1.0, 0.0, 0.0]),
        frame_method: FrameMethod::RotationMinimizing,
        cap_start: true,
        cap_end: true,
        local_collapse_tolerance: None,
        profile: ProfileSpec::Polygon { points },
        sections: vec![
            CurveSection {
                section_id: "a".into(),
                position: [0.0, 0.0, 0.0],
                radius: 1.0,
                tangent: None,
            },
            CurveSection {
                section_id: "b".into(),
                position: [0.0, 0.0, 1.0],
                radius: 1.0,
                tangent: None,
            },
        ],
    };

    // Repeated closing point normalized cleanly.
    let closed_dup = sweep_curve(&make_req(vec![
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
        [0.0, -1.0],
        [1.0, 0.0],
    ]))
    .unwrap();
    assert_eq!(closed_dup.source_record.profile_sample_count, 4);

    // Adjacent duplicate rejected.
    assert_eq!(
        sweep_curve(&make_req(vec![
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
        ]))
        .unwrap_err()
        .code,
        SweepErrorCode::CollapsedProfile
    );

    // CW polygon produces outward side and cap winding.
    let cw = sweep_curve(&make_req(vec![
        [1.0, 0.0],
        [0.0, -1.0],
        [-1.0, 0.0],
        [0.0, 1.0],
    ]))
    .unwrap();
    for (i, tri) in cw.mesh.triangles.iter().enumerate() {
        let a = cw.mesh.vertices[tri[0]];
        let b = cw.mesh.vertices[tri[1]];
        let c = cw.mesh.vertices[tri[2]];
        let fn_dir = cross(sub(b, a), sub(c, a));
        let cn = cw.mesh.corner_normals[i][0];
        if cw.mesh.face_provenance[i].is_cap {
            assert!(dot(fn_dir, cn) > 0.0, "CW cap face {i} inverted");
        } else {
            let radial = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, 0.0];
            assert!(dot(fn_dir, radial) > 0.0, "CW side face {i} wound inward");
            assert!(dot(cn, radial) > 0.0, "CW side normal {i} points inward");
        }
    }
}

#[test]
fn planar_quarter_circle_fixed_normal_reports_zero_rmf_twist() {
    let mut req = quarter_circle_request(0.50, 17, 8);
    req.initial_normal = Some([0.0, 0.0, 1.0]);
    let report = sweep_curve(&req).unwrap();
    assert!(
        report.baseline_comparison.rmf_total_twist_deg < 1e-9,
        "expected ~0 twist, got {}",
        report.baseline_comparison.rmf_total_twist_deg
    );
}
