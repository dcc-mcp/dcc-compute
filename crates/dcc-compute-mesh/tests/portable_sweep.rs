//! Keep the fixture's byte-level geometry identity consistent across hosts.
//! Only the fixture is frozen. This is not a bound on arbitrary sweep error.
use dcc_compute_mesh::curve_sweep::{editable_sweep, SweepRequest};

#[test]
fn circle_profile_matches_the_cross_platform_control() {
    let request: SweepRequest =
        serde_json::from_str(include_str!("../../../examples/mesh/curve-sweep.json")).unwrap();
    let result = editable_sweep(request).unwrap();
    assert_eq!(result.geometry_digest, "b31234c29b32f70c");
}

#[test]
fn profile_selection_does_not_change_the_decimal_input() {
    // Exact decimal inputs from the ribbon and strand fixtures.
    for token in [
        "0.008333333333333333",
        "0.41000000000000003",
        "0.31000000000000005",
        "0.012",
        "0.057",
        "0.1100000000000000",
        "0.0000001",
    ] {
        let value: f64 = serde_json::from_str(token).unwrap();
        assert_eq!(
            value.to_bits(),
            token.parse::<f64>().unwrap().to_bits(),
            "{token}"
        );
    }
}
