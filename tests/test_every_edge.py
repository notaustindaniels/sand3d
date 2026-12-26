"""A fillet or a soften rounds every edge it is given, whatever angle each one bends by. For one radius,
edges that bend by different angles are set back by different widths, and of those that met only the
widest were rounded: on a hexagonal nut its rims, while its six upright edges stayed sharp."""
import math
import unittest
import warnings

import bpy  # noqa: F401 — before bmesh, which bpy provides
import bmesh
from mathutils import Matrix, Vector

import sand3d as s3d
from sand3d import _core
from sand3d.edit import SLIVER, ClampedBevel
from test_solids import closed_volume, edges, faces

#: Each solid by what `make(k)` builds of it, `k` times its size, and how many sides it has.
SOLIDS = {
    "nut": (lambda k=1: s3d.extrude("nut", s3d.polygon(6, 20 * k), 12 * k), 6),
    "ramp": (lambda k=1: s3d.wedge("ramp", 30 * k, 20 * k, 12 * k), 3),
    "frustum": (lambda k=1: s3d.extrude("frustum", s3d.rect(30 * k, 24 * k), 20 * k, taper=15), 4),
}
VERBS = s3d.fillet, s3d.soften


def rolled(ob, r):
    """What a ball of radius `r` rolled along every edge of `ob` leaves flat: [(normal, area)] of each face. The
    ball's centre keeps to the solid whose planes all lie `r` further in, and each flat is as large as its face:
    its corners, where three faces meet, are where their planes do."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.normal_update()
    normals = [f.normal.copy() for f in bm.faces]
    inner = {v: v.co - Matrix([f.normal for f in v.link_faces]).inverted() @ Vector((r, r, r)) for v in bm.verts}
    for v, co in inner.items():
        v.co = co
    areas = [f.calc_area() for f in bm.faces]
    bm.free()
    return list(zip(normals, areas))


def flat(ob, normal):
    """The area of `ob` that looks along `normal` and is no part of a fillet."""
    rounded = ob.data.attributes["s3d_face:fillet"].data
    return sum(p.area for p in ob.data.polygons if not rounded[p.index].value and p.normal.dot(normal) > 1 - 1e-6)


def shortest(ob):
    """The length of the shortest edge of `ob`, in millimetres."""
    vs = ob.data.vertices
    return min(_core.in_mm((vs[a].co - vs[b].co).length) for a, b in (e.vertices for e in ob.data.edges))


def pinned(plate):
    """`plate`, 10 high, with a pin on it that is too thin for a radius of 2."""
    return s3d.join(plate, s3d.at(s3d.extrude("pin", s3d.polygon(6, 3), 8), z=10))


def drawn(step, across=40, reach=60):
    """A plate one side of which is an arc of `reach` degrees, drawn as a line that bends by `step` at each point."""
    n, r = round(reach / step), across / 2 / math.sin(math.radians(reach / 2))
    turns = [math.radians(reach * (k / n - .5)) for k in range(n, -1, -1)]
    foot = r * math.cos(math.radians(reach / 2))
    return s3d.extrude("plate", s3d.poly([(-across / 2, -10), (across / 2, -10)]
                                         + [(r * math.sin(t), r * math.cos(t) - foot) for t in turns]), 10)


def pointed(ob, tag, at):
    """`ob` with a point on one of its edges named `tag`, `at` of the way along: at 0, on the corner."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    named = bm.edges.layers.bool[f"s3d_edge:{tag}"]
    edge = next(e for e in bm.edges if e[named])
    bmesh.utils.edge_split(edge, edge.verts[0], at)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


class EveryEdge(unittest.TestCase):
    """As wide as asked, closed, and without a warning."""

    def setUp(self):
        s3d.empty_scene()
        self.enterContext(warnings.catch_warnings())
        warnings.simplefilter("error", ClampedBevel)

    def assertClean(self, ob):
        self.assertTrue(closed_volume(ob)[0], "open")
        self.assertGreater(shortest(ob), SLIVER, "a sliver")

    def assertFlat(self, ob, want, normals=None):
        """Each (normal, area) of `want` is flat still, and all that looks another way than `normals` a fillet."""
        for normal, area in want:
            self.assertAlmostEqual(flat(ob, normal) / area, 1, places=4, msg=f"the face along {tuple(normal)}")
        rounded = ob.data.attributes["s3d_face:fillet"].data
        for p in ob.data.polygons:
            if not rounded[p.index].value:
                self.assertGreater(max(p.normal.dot(n) for n in normals or [n for n, _ in want]), 1 - 1e-6)

    def test_a_prism_a_wedge_and_a_frustum(self):
        """Every edge borders two faces, and takes r·tan(φ/2) off each: one left sharp leaves both too large."""
        for name, (make, _) in SOLIDS.items():
            for verb in VERBS:
                for r in (.5, 2):
                    with self.subTest(solid=name, verb=verb.__name__, r=r):
                        ob = make()
                        want = rolled(ob, r)
                        self.assertClean(verb(ob, r))
                        self.assertFlat(ob, want)
                        self.assertEqual([a.name for a in ob.data.attributes if a.name.startswith("s3d_edge:")
                                          and any(d.value for d in a.data)], [], "a rounded edge is no edge")

    def test_the_faces_keep_their_names(self):
        for name, (make, sides) in SOLIDS.items():
            for verb in VERBS:
                with self.subTest(solid=name, verb=verb.__name__):
                    plain, ob = make(), verb(make(), 1)
                    for tag, count in ("side", sides), ("top", 1), ("bottom", 1):
                        for given in tag, f"{name}.{tag}":
                            self.assertEqual(faces(ob, given), count, given)
                            named = plain.data.attributes[f"s3d_face:{given}"].data
                            self.assertAlmostEqual(max(p.normal.dot(ob.face(given).normal)
                                                       for p in plain.data.polygons if named[p.index].value), 1, places=6)

    def test_some_of_the_edges(self):
        """The upright edges and the rim they run up to: the other rim stays, round at its corners."""
        nut = SOLIDS["nut"][0]()
        normals = [p.normal.copy() for p in nut.data.polygons]
        self.assertClean(s3d.fillet(nut, 1, edges="top side"))
        across, up = 10 - 2 * math.tan(math.radians(30)), Vector((0, 0, 1))
        self.assertFlat(nut, [(n, 1.5 * math.sqrt(3) * across ** 2 if n.dot(up) > .5 else across * 11)
                              for n in normals if n.dot(up) > -.5], normals)
        self.assertEqual(edges(nut, "side"), 0)
        self.assertEqual(edges(nut, "bottom"), 6 + 6 * _core.segments(1, 90))

    def test_in_metres(self):
        self.addCleanup(s3d.empty_scene)
        s3d.units("m")
        for name, (make, _) in SOLIDS.items():
            with self.subTest(solid=name):
                ob = make(.001)
                want = rolled(ob, .001)
                self.assertClean(s3d.fillet(ob, .001))
                self.assertFlat(ob, want)

    def test_a_small_part_holds_only_itself_back(self):
        """The plate has room for the radius, whether its own edges bend alike or not."""
        for name, make in (("box", lambda: s3d.box("plate", 60, 50, 10)),
                           ("hexagon", lambda: s3d.extrude("plate", s3d.polygon(6, 60), 10))):
            with self.subTest(plate=name):
                want = [(normal, area) for normal, area in rolled(make(), 2) if normal.z < .5]
                plate = pinned(make())
                normals = [p.normal.copy() for p in plate.data.polygons]
                self.assertClean(s3d.fillet(plate, 2))
                self.assertFlat(plate, want, normals)
                self.assertEqual(edges(plate, "side"), 0, "the pin's edges are round too")

    def test_a_point_on_a_straight_edge(self):
        """One that a mesh has next to a corner, or on it, leaves the edge as much room as it had without."""
        for tag in "top", "side":
            for at in 0, 1e-4, .5:
                with self.subTest(edge=tag, at=at):
                    nut = SOLIDS["nut"][0]()
                    want = rolled(nut, 1)
                    self.assertClean(s3d.fillet(pointed(nut, tag, at), 1))
                    self.assertFlat(nut, want)

    def test_a_curve_drawn_as_a_line(self):
        """Its bends are rounded like any other, but for those so slight that the strip would be slivers."""
        for step, r, sharp in ((1.2, .1, True), (1.2, 1, False), (6, .1, False), (6, 2, False)):
            with self.subTest(step=step, r=r):
                plate = s3d.fillet(drawn(step), r)
                self.assertClean(plate)
                self.assertEqual(edges(plate, "side") > 0, sharp)


if __name__ == "__main__":
    unittest.main()
