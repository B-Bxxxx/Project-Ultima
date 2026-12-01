"""The same toolpath solved by a trunnion table and by a swivel head."""
import json

import pytest
import trimesh

from src.common.schemas import MachineConfig, MinimalPrintProfile
from src.stage1_slicer.registry import PluginRegistry
from src.stage2_toolpath.contour_generator import StandardToolpathGenerator
from src.stage3_kinematics.refine import solve_refined
from src.stage3_kinematics.registry import KinematicsRegistry
import src.stage3_kinematics.head_solver      # noqa: F401  (registers the solver)
import src.stage3_kinematics.trunnion_solver  # noqa: F401


@pytest.fixture(scope="module")
def toolpath():
    # one layer tilted by 45 degrees
    params = {"strategy": "progressive_tilt", "layer_height": 5.0, "start_z": 0.0, "end_z": 5.0,
              "start_tilt_deg": 45.0, "end_tilt_deg": 45.0}
    model = PluginRegistry.get_plugin("universal_field_slicer")().slice(trimesh.creation.cylinder(radius=10, height=10), params)
    with open("config/print_profile.json") as f:
        profile = MinimalPrintProfile(**json.load(f))
    return StandardToolpathGenerator().generate_toolpath(model, profile)


def _solve(toolpath, topology, pivot_z):
    cfg = {"kinematic_topology": topology, "kinematic_chain": "Generic", "pivot_offset_x": 0.0, "pivot_offset_y": 0.0,
           "pivot_offset_z": pivot_z, "eccentricity_x": 0.0, "eccentricity_y": 0.0,
           "b_axis_min": -90.0, "b_axis_max": 90.0, "c_axis_min": -36000.0, "c_axis_max": 36000.0}
    solver = KinematicsRegistry.get_solver(topology)()
    return solve_refined(solver, toolpath, MachineConfig(**cfg))


def test_multi_kinematics_trunnion(toolpath):
    traj = _solve(toolpath, "trunnion_table_xyzbc", 100.0)
    assert len(traj.states) > 0
    assert traj.states[-1].b == pytest.approx(45.0, abs=0.1)     # the table tilts by 45 degrees


def test_multi_kinematics_head(toolpath):
    traj = _solve(toolpath, "swivel_head_xyzbc", 50.0)
    assert len(traj.states) > 0
    assert traj.states[-1].b > 0.0                               # the head is tilted, not upright
