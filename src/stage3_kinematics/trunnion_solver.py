import numpy as np
from typing import List
from src.common.schemas import CLDataTrajectory, MachineConfig, MachineStateVector, MachineTrajectory
from src.stage3_kinematics.base import BaseKinematicSolver, resolve_branches, tool_alignment
from src.stage3_kinematics.registry import KinematicsRegistry

@KinematicsRegistry.register("trunnion_table_xyzbc")
class TrunnionXYZBCSolver(BaseKinematicSolver):
    """Solver for a 5-axis trunnion table (XYZBC): B tilts around Y, C rotates the table around Z."""

    def solve(self, trajectory: CLDataTrajectory, config: MachineConfig) -> MachineTrajectory:
        states = []

        # unpack the machine configuration
        px, py, pz = config.pivot_offset_x, config.pivot_offset_y, config.pivot_offset_z
        ex, ey = config.eccentricity_x, config.eccentricity_y
        c_axis = np.array([config.c_axis_x, config.c_axis_y, config.c_axis_z])  # machine position of the C axis (B = 0)
        b_off = config.b_axis_offset_deg  # machine B of the level table
        b_min, b_max = config.b_axis_min - b_off, config.b_axis_max - b_off
        b_sign = -1.0 if config.b_axis_dir < 0 else 1.0  # direction of the machine's B / C relative to the program's
        c_sign = -1.0 if config.c_axis_dir < 0 else 1.0
        c_min, c_max = config.c_axis_min, config.c_axis_max
        if b_sign < 0:
            b_min, b_max = -b_max, -b_min
        if c_sign < 0:
            c_min, c_max = -c_max, -c_min

        # C angles are unwrapped to avoid 360 degree flips
        raw_c_angles = []
        b_angles = []
        valid_waypoints = []

        # First pass: ideal B and C so that the surface normal N = [I, J, K] points up in machine space.
        # With the table rotating, N = R_C(-C) * R_B(-B) * [0, 0, 1], so:
        # I = -sin(B) * cos(C)
        # J = sin(B) * sin(C)
        # K = cos(B)



        for wp in trajectory.waypoints:
            norm = np.sqrt(wp.i**2 + wp.j**2 + wp.k**2)
            if norm < 1e-6:
                i, j, k = 0.0, 0.0, 1.0
            else:
                i, j, k = wp.i / norm, wp.j / norm, wp.k / norm

            # B is the tilt: B = acos(K)
            b_rad = np.arccos(np.clip(k, -1.0, 1.0))
            b_deg = np.degrees(b_rad)

            # C is the rotation: C = atan2(J, -I)

            # B near 0: C is arbitrary, keep the previous C
            if abs(b_rad) < 1e-4:
                c_rad = 0.0 if not raw_c_angles else raw_c_angles[-1]
            else:
                c_rad = np.arctan2(j, -i)

            raw_c_angles.append(c_rad)
            b_angles.append(b_deg)
            valid_waypoints.append(wp)

        # C is continuous inside a move chain and starts closest to zero
        b_angles, c_angles = resolve_branches(raw_c_angles, b_angles, valid_waypoints, b_min, b_max, c_min, c_max,
                                              config.vertical_dead_zone_deg, tolerance_deg=config.orientation_tolerance_deg)

        # Second pass: machine XYZ with pivot offsets and eccentricity
        for idx, wp in enumerate(valid_waypoints):
            b_deg = b_angles[idx]
            c_deg = c_angles[idx]

            # clamp to the limits
            b_deg = max(b_min, min(b_max, b_deg))
            c_deg = max(c_min, min(c_max, c_deg))

            b_rad = np.radians(b_deg)
            c_rad = np.radians(c_deg)

            # point on the part
            P = np.array([wp.x, wp.y, wp.z])

            # eccentricity
            P_e = P + np.array([ex, ey, 0.0])

            # pivot offset
            P_pivot = np.array([px, py, pz])

            # vector from the pivot to the point
            V = P_e - P_pivot

            # rotate by C (around Z), then B (around Y)
            cos_c, sin_c = np.cos(c_rad), np.sin(c_rad)
            R_C = np.array([
                [cos_c, -sin_c, 0],
                [sin_c,  cos_c, 0],
                [0,      0,     1]
            ])

            cos_b, sin_b = np.cos(b_rad), np.sin(b_rad)
            R_B = np.array([
                [ cos_b, 0, sin_b],
                [ 0,     1, 0    ],
                [-sin_b, 0, cos_b]
            ])

            # chain order Bed -> C -> B: the C axis moves with the B tilt, so its offset comes before B
            P_c = c_axis + R_C @ P_e

            # tilt by B around the pivot
            V_pivot = P_c - P_pivot
            V_rot = R_B @ V_pivot

            # machine coordinates
            P_mach = P_pivot + V_rot

            state = MachineStateVector(
                x=float(P_mach[0]),
                y=float(P_mach[1]),
                z=float(P_mach[2]),
                b=float(b_deg * b_sign + b_off) + 0.0,
                c=float(c_deg * c_sign) + 0.0,
                tool_alignment=tool_alignment(wp, (-np.sin(b_rad) * np.cos(c_rad), np.sin(b_rad) * np.sin(c_rad), np.cos(b_rad))),
                extrusion_volume=wp.extrusion_volume,
                feedrate=wp.feedrate,
                is_travel_move=wp.is_travel_move,
                feature_type=wp.feature_type,
                layer_index=wp.layer_index
            )
            states.append(state)

        return MachineTrajectory(states=states)

    def to_part_batch(self, config: MachineConfig, poses):
        """Inverse of solve(): P = R_C^T (R_B^T (M - pivot) + pivot - c_axis) - eccentricity."""
        S = np.asarray(poses, float).reshape(-1, 5)
        b = np.radians((S[:, 3] - config.b_axis_offset_deg) * (-1.0 if config.b_axis_dir < 0 else 1.0))
        c = np.radians(S[:, 4] * (-1.0 if config.c_axis_dir < 0 else 1.0))
        pv = np.array([config.pivot_offset_x, config.pivot_offset_y, config.pivot_offset_z])
        ca = np.array([config.c_axis_x, config.c_axis_y, config.c_axis_z])
        v = S[:, :3] - pv
        cb, sb, cc, sc = np.cos(b), np.sin(b), np.cos(c), np.sin(c)
        u = np.column_stack([cb * v[:, 0] - sb * v[:, 2], v[:, 1], sb * v[:, 0] + cb * v[:, 2]]) + pv - ca
        return np.column_stack([cc * u[:, 0] + sc * u[:, 1] - config.eccentricity_x,
                                -sc * u[:, 0] + cc * u[:, 1] - config.eccentricity_y,
                                u[:, 2]])
