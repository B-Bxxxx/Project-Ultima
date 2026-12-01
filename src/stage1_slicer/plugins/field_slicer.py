import math

import numpy as np
import trimesh
from typing import List, Any, Dict, Optional
from src.common.schemas import SlicerPluginParameterSchema, UniversalLayer, SpatialContour, UniversalSlicedModel
from src.stage1_slicer.base import BaseSlicerPlugin
from src.stage1_slicer.registry import PluginRegistry
from src.stage1_slicer.math_strategies import build_strategy
from src.common.simplify import simplify_ring

JOIN_TOLERANCE = 0.01          # mm: open ends this close are the same point (sliver triangles)
MIN_CLIP_AREA = 0.01             # mm2: smaller clipped pieces are not printable
MIN_CONTOUR_LENGTH = 0.05      # mm: shorter traced contours are debris
COPLANAR_TOL = 1e-6      # a mesh vertex this close to the slice plane = a face lies IN the plane
COPLANAR_NUDGE = 1e-4    # the plane is then moved this far (along its normal) to one side


@PluginRegistry.register("universal_field_slicer")
class UniversalFieldSlicerPlugin(BaseSlicerPlugin):
    """Slicing engine plugin; the maths lives in the strategies of math_strategies.py."""

    @classmethod
    def get_parameter_schema(cls) -> List[SlicerPluginParameterSchema]:
        return [
            SlicerPluginParameterSchema(
                name="strategy", type="str", description="Strategy: 'planar', 'progressive_tilt', 'conical', 'custom_expr', 'external_field'", default="planar"
            ),
            SlicerPluginParameterSchema(
                name="layer_height", type="float", description="Nominal Z layer height", default=0.2
            ),
            SlicerPluginParameterSchema(
                name="start_z", type="float", description="Starting Z coordinate for slicing", default=0.0
            ),
            SlicerPluginParameterSchema(
                name="end_z", type="float", description="Ending Z coordinate for slicing", default=10.0
            ),
            # progressive tilt parameters
            SlicerPluginParameterSchema(
                name="start_tilt_deg", type="float", description="Starting tilt angle", default=0.0
            ),
            SlicerPluginParameterSchema(
                name="end_tilt_deg", type="float", description="Ending tilt angle", default=0.0
            ),
            # conical parameters
            SlicerPluginParameterSchema(
                name="cone_angle_deg", type="float", description="Angle of the conical field", default=15.0
            ),
            # custom expression
            SlicerPluginParameterSchema(
                name="expression", type="str", description="Expression f(x, y) for custom strategy", default="0.0"
            ),
        ]

    def slice(self, geometry: Any, parameters: Dict[str, Any]) -> UniversalSlicedModel:
        """
        geometry is expected to be a trimesh.Trimesh object.
        """
        if not isinstance(geometry, trimesh.Trimesh):
            raise ValueError("geometry must be a trimesh.Trimesh object")

        strategy_name = parameters.get("strategy", parameters.get("mode", "planar"))

        # selected strategy
        strategy = build_strategy(strategy_name, geometry, parameters)

        # Metadata = input parameters + resolved values, so Stage 2 rebuilds the same strategy. Large numpy fields are not stored.
        metadata = {k: v for k, v in parameters.items() if k != "vertex_deformations"}
        metadata["strategy"] = strategy_name
        metadata.update(strategy.get_resolved_params())

        # drop contour points that move the outline less than tol (mm); external_field stays dense (Stage 2 rebuilds f from the points)
        tol = float(parameters.get("contour_tolerance", 0.0 if strategy_name == "external_field" else 0.005))
        layers = []


        # slice the mesh
        num_layers = strategy.get_layer_count()
        for layer_idx in range(num_layers):
            plane_origin, plane_normal = strategy.get_slice_plane(layer_idx)

            # slice the deformed mesh
            path_2d = self._section(strategy.slice_source(layer_idx), plane_normal, plane_origin)

            if path_2d is None or len(path_2d) == 0:
                continue

            # contours from the intersection segments
            contours = self._process_trimesh_segments_to_contours(path_2d)
            # a plane grazing a vertex leaves micro loops without material
            contours = [c for c in contours if self._path_length(c.points) >= MIN_CONTOUR_LENGTH]
            region = strategy.layer_region(layer_idx)
            if region is not None:  # e.g. the partial base layers of the ramp mode
                contours = self._clip_contours(contours, region, plane_origin[2], layer_idx)
                if not contours:
                    continue

            if contours:
                # default normals on the raw contours (Stage 2 computes the true ones)
                for contour in contours:
                    pts_d = np.asarray(contour.points, float)
                    undeformed = strategy.undeform_points(pts_d, layer_idx)
                    if tol > 0.0:  # simplify the real 3D outline
                        undeformed = simplify_ring(undeformed, tol)
                    xy = strategy.chart_points(undeformed, layer_idx)
                    contour.points = [tuple(map(float, p)) for p in undeformed]
                    contour.normals = [tuple(map(float, n)) for n in strategy.normals_at(undeformed, layer_idx)]
                    contour.thicknesses = [float(t) for t in strategy.thicknesses_at(undeformed, layer_idx)]
                    vg, ng = strategy.layer_gaps_batch(xy, layer_idx)
                    contour.vertical_gaps = [float(v) for v in vg]
                    contour.normal_gaps = [float(v) for v in ng]
                    contour.feature_type = "boundary"

                z_nominal = plane_origin[2]
                layers.append(UniversalLayer(layer_index=layer_idx, z_height=z_nominal, contours=contours))

        return UniversalSlicedModel(layers=layers, metadata=metadata)

    @staticmethod
    def _clip_contours(contours: List[SpatialContour], region, z: float, layer_idx: int) -> List[SpatialContour]:
        """Intersects the closed rings of a layer with a shapely region; returns the outline rings (holes included)."""
        from src.stage2_toolpath.contour_generator import rings_to_polygons  # pure function, shared nesting logic
        out: List[SpatialContour] = []
        for poly in rings_to_polygons(contours, layer_idx):
            part = poly.intersection(region)
            geoms = getattr(part, "geoms", [part])
            for g in geoms:
                if g.geom_type != "Polygon" or g.area < MIN_CLIP_AREA:
                    continue
                for ring in [g.exterior, *g.interiors]:
                    pts = [(float(x), float(y), float(z)) for x, y in ring.coords]
                    out.append(SpatialContour(points=pts, normals=[(0.0, 0.0, 1.0)] * len(pts)))
        return out

    @staticmethod
    def _section(mesh, normal, origin):
        """Plane section of the mesh. If a flat face lies in the plane, the plane is nudged to the side with material."""
        n = np.asarray(normal, float)
        o = np.asarray(origin, float)
        V = mesh.vertices
        if len(V) and np.any(np.abs((V - o) @ n) < COPLANAR_TOL):
            best, best_len = None, -1.0
            for sign in (-1.0, 1.0):
                path = trimesh.intersections.mesh_plane(mesh, normal, o + sign * COPLANAR_NUDGE * n)
                if path is None or len(path) == 0:
                    continue
                length = float(np.linalg.norm(np.asarray(path)[:, 1] - np.asarray(path)[:, 0], axis=1).sum())
                if length > best_len:
                    best, best_len = path, length
            if best is not None:
                return best
        return trimesh.intersections.mesh_plane(mesh, normal, origin)

    @staticmethod
    def _path_length(points) -> float:
        P = np.asarray(points, float)
        return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0

    def _process_trimesh_segments_to_contours(self, segments: np.ndarray, default_normal: List[float] = [0, 0, 1]) -> List[SpatialContour]:
        """
        Converts unordered line segments (N, 2, 3) into ordered SpatialContours.
        """
        # Segments to polylines by tracing; every segment is used once. (find_cycle fails on degree > 2 nodes and zero-length edges.)
        precision = 4
        exact = {}
        adj = {}
        for p1, p2 in segments:
            k1 = (round(float(p1[0]), precision), round(float(p1[1]), precision), round(float(p1[2]), precision))
            k2 = (round(float(p2[0]), precision), round(float(p2[1]), precision), round(float(p2[2]), precision))
            if k1 == k2:
                continue  # zero-length segment
            exact.setdefault(k1, p1)
            exact.setdefault(k2, p2)
            adj.setdefault(k1, []).append(k2)
            adj.setdefault(k2, []).append(k1)

        used = set()

        def take(u):
            for v in adj[u]:
                e = (u, v) if u <= v else (v, u)
                if e not in used:
                    used.add(e)
                    return v
            return None

        def trace(start):
            path = [start]
            cur = start
            while True:
                nxt = take(cur)
                if nxt is None:
                    return path
                path.append(nxt)
                cur = nxt

        # open paths first (odd degree nodes), then closed loops
        order = [k for k in adj if len(adj[k]) % 2 == 1] + list(adj)
        contours = []
        for start in order:
            while True:
                path = trace(start)
                if len(path) < 2:
                    break
                points = [tuple(float(x) for x in exact[k]) for k in path]
                normals = [tuple(float(x) for x in default_normal)] * len(points)
                contours.append(SpatialContour(points=points, normals=normals))

        return self._join_open_ends(contours, JOIN_TOLERANCE)

    @staticmethod
    def _join_open_ends(contours: List[SpatialContour], tol: float) -> List[SpatialContour]:
        """Chains open pieces whose end points are closer than tol (sliver triangles) and closes a piece whose own ends meet."""
        def is_open(c):
            return len(c.points) >= 2 and math.dist(c.points[0], c.points[-1]) > 1e-9

        pieces = [c for c in contours if is_open(c)]
        done = [c for c in contours if not is_open(c)]
        while pieces:
            cur = pieces.pop()
            P = list(cur.points)
            while True:
                if math.dist(P[0], P[-1]) <= tol and len(P) > 2:
                    P.append(P[0])  # own ends meet: close the ring
                    break
                best = None
                for j, o in enumerate(pieces):
                    for rev in (False, True):
                        Q = o.points[::-1] if rev else o.points
                        d = math.dist(P[-1], Q[0])
                        if d <= tol and (best is None or d < best[0]):
                            best = (d, j, Q)
                if best is None:
                    break
                _, j, Q = best
                pieces.pop(j)
                P.extend(Q[1:] if best[0] < 1e-9 else Q)
            normals = [tuple(cur.normals[0])] * len(P)
            done.append(SpatialContour(points=P, normals=normals))
        return done
