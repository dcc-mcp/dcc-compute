"""Cross-check two pressure responses at equal time and integration parameters."""
import copy
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
from dcc_compute import Compute


def drop(mode, calibrated=True):
    q = json.loads(Path(__file__).with_name("dynamics.json").read_bytes())
    q["revision"] = "drop-v1"
    q["steps"] = 24
    s = q["source"]
    s["density_mode"] = mode
    s["particles"] = [
        dict(id=700 + i*7, position_m=[0.10 + (i % 6)*0.05, 0.20 + (i//6 % 5)*0.05,
                                       0.12 + (i//30)*0.05]) for i in range(60)
    ]
    s["velocities_m_s"] = [[0.23, 0, 0] for _ in range(60)]
    s["bounds"]["max_m"] = [0.52, 0.52, 0.4]
    params = s["params"]
    params.update(dt_s=0.0005, eos_stiffness_pa=6500, wall_restitution=0.15,
                  viscosity_alpha=0.16)
    if calibrated:
        sound = 40.0
        params.update(dt_s=0.000125, speed_of_sound_m_s=sound,
                      eos_stiffness_pa=params["rest_density_kg_m3"] * sound**2 / params["eos_gamma"])
    return q


def simulate(lib, source):
    q = copy.deepcopy(source)
    p = q["source"]["params"]
    count = round(0.36 / p["dt_s"])
    history = []
    both = []
    while len(history) < count:
        calls = []
        for mode in ("stream", "csr"):
            report = lib.invoke("particles", "dynamics", dict(q, storage=mode))
            assert report["ok"], report
            calls.append(report["report"])
        a, b = calls
        assert a["checkpoint"] == b["checkpoint"]
        assert a["start_s"] == b["start_s"] and a["end_s"] == b["end_s"]
        assert a["gate_passed"] == b["gate_passed"]
        for x, y in zip(a["samples"], b["samples"]):
            assert x["directed_neighbors"] == y["directed_neighbors"]
            assert x["all_finite"] and x["total_mass_kg"] == 7.5
            assert max(map(abs, x["momentum_residual_kg_m_s"])) < 1e-10
            assert x["wall_energy_loss_j"] >= 0
        volume = sum(p["particle_mass_kg"]/rho for rho in a["densities_kg_m3"])
        assert abs(a["samples"][-1]["volume_m3"] - volume) < 1e-12
        history.extend(a["samples"])
        both.append(a["gate_passed"])
        q["source"] = dict(kind="resume", revision=q["revision"], checkpoint=a["checkpoint"])
    assert len(history) == count and abs(a["end_s"] - 0.36) < 1e-12
    peak = max(row["boundary_density_rel_error_max"] for row in history)
    assert all(both) == (peak <= q["boundary_error_gate"])
    stats = dict(steps=count, checkpoint_pairs=len(both), peak_density_error=peak,
                 final_volume_change=history[-1]["relative_volume_change"],
                 minimum_gap_m=min(row["closest_neighbor_m"] for row in history),
                 peak_wall_m=max(row["max_boundary_penetration_m"] for row in history))
    assert all(math.isfinite(v) for v in stats.values())
    return stats


def check(library):
    lib = Compute(library)
    for mode, calibrated in [("continuity", False), ("continuity", True),
                             ("continuity_signed_tait", True)]:
        stats = simulate(lib, drop(mode, calibrated))
        print(mode, "matched" if calibrated else "original", json.dumps(stats))
        if mode == "continuity":
            assert stats["peak_density_error"] > 0.40
        else:
            assert 0.01 < stats["peak_density_error"] <= 0.05
            assert abs(stats["final_volume_change"]) < 0.01


if __name__ == "__main__":
    check(sys.argv[1])
