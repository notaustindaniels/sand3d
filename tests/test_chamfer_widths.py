"""Both widths of an unequal chamfer: `d` on the face the edge is named after, `d2` or `angle` on the
other, each measured from the faces the part had before the cut."""
import math
import unittest

import bpy  # noqa: F401 — before bmesh, which bpy provides
import bmesh
from mathutils import Vector, geometry
from mathutils.bvhtree import BVHTree

import sand3d as s3d
from test_solids import closed_volume

ELL = [(0, 0), (30, 0), (30, 10), (10, 10), (10, 30), (0, 30)]     # its corner at (10, 10) turns inwards


def prism(pts, h=10):
    return s3d.extrude("part", s3d.poly(pts), h)


def wedge(degrees, reach=60):
    a = math.radians(degrees)
    return prism([(0, 0), (reach, 0), (reach * math.cos(a), reach * math.sin(a))])


def leaning(foot, top, h):
    """A block whose four sides lean, two of them more than the others."""
    return s3d.loft("part", s3d.at(s3d.rect(*foot)), s3d.at(s3d.rect(*top), z=h))


def plate(x, y, h, *holes):
    """A plate drilled at each (diameter, x, y): the cut leaves its top in pieces, split along lines to its corners."""
    ob = s3d.box("part", x, y, h)
    for size, *on in holes:
        s3d.hole(ob, size, on=on)
    return ob


def joined(ob, size, **placed):
    return s3d.join(ob, s3d.at(s3d.box("other", *size), **placed))


def less(ob, size, **placed):
    return s3d.cut(ob, s3d.at(s3d.box("tool", *size), **placed))


def one_named(ob, a, b):
    """`ob` with its edge from `a` to `b` named `one`."""
    ends = {min(ob.data.vertices, key=lambda v: math.dist(v.co, p)).index for p in (a, b)}
    edge = next(e.index for e in ob.data.edges if set(e.vertices) == ends)
    ob.data.attributes.new("s3d_edge:one", "BOOLEAN", "EDGE").data[edge].value = True
    return ob


def volume(ob):
    return closed_volume(ob)[1]


def tags(layers, kind):
    """{name: layer} of the names of that kind, "face" or "edge", in the boolean `layers`."""
    return {lay.name[len(f"s3d_{kind}:"):]: lay for lay in layers.values() if lay.name.startswith(f"s3d_{kind}:")}


def surface(ob):
    """The faces of `ob` as they are now, for `assertSound`: the points round each, its normal and its names."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.normal_update()
    names = tags(bm.faces.layers.bool, "face")
    out = [([v.co.copy() for v in f.verts], f.normal.copy(), {name for name, lay in names.items() if f[lay]})
           for f in bm.faces]
    bm.free()
    return out


def on(p, face):
    """Whether the point `p` is on that face of a `surface`, or on its rim."""
    rim, n, _ = face
    if abs((p - rim[0]).dot(n)) > 1e-3:
        return False
    turns = 0
    for a, b in zip(rim, rim[1:] + rim[:1]):
        near, share = geometry.intersect_point_line(p, a, b)
        if ((near if 0 < share < 1 else a if share <= 0 else b) - p).length < 1e-3:
            return True
        turns += math.atan2(n.dot((a - p).cross(b - p)), (a - p).dot(b - p))
    return abs(turns) > 3


def inside(p, tree):
    """Whether the point `p` is inside the closed surface `tree`: of three ways out, two cross it an odd number of
    times."""
    votes = 0
    for way in map(Vector, ((0.23, 0.54, 0.81), (-0.61, 0.33, 0.72), (0.41, -0.75, -0.52))):
        at, odd = p, False
        while (at := tree.ray_cast(at, way)[0]) is not None:
            at, odd = at + way * 1e-4, not odd
        votes += odd
    return votes > 1


def sides_of(ob, name):
    """Each edge of `ob` named `name`, as what a chamfer of it is measured from: a point of it, and for its cap
    then its other face the normal and the way off the edge."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.normal_update()
    named = bm.edges.layers.bool["s3d_edge:" + name]
    out = []
    for e in bm.edges:
        if e[named]:
            two = [(loop.face.normal.copy(),
                    loop.face.normal.cross(loop.link_loop_next.vert.co - loop.vert.co).normalized())
                   for loop in e.link_loops]
            out.append((e.verts[0].co.copy(), sorted(two, key=lambda side: -abs(side[0].z))))
    bm.free()
    return out


def widths(ob, sides):
    """[(cap, side)]: for each edge of `sides_of`, how far off it the points of its chamfer face stand on either
    face — two points on both, or the edge is given no widths."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    cut = bm.faces.layers.bool["s3d_face:chamfer"]
    out = []
    for a, two in sides:
        for f in (f for f in bm.faces if f[cut]):
            rails = [[(v.co - a).dot(way) for v in f.verts if abs((v.co - a).dot(n)) < 2e-4] for n, way in two]
            if all(len(rail) == 2 and min(rail) > 0 for rail in rails):
                out.append(tuple(rails))
                break
        else:
            out.append(None)
    bm.free()
    return out


def crossings(ob):
    """How many pairs of the mesh's triangles that share no point cut through each other."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.faces.ensure_lookup_table()
    points = [{tuple(v.co) for v in f.verts} for f in bm.faces]
    tree = BVHTree.FromBMesh(bm)
    count = sum(1 for i, j in tree.overlap(tree) if i < j and not points[i] & points[j])
    bm.free()
    return count


def turns_in(ob, edges):
    """Those of the edges named `edges` that turn inwards, as the foot of a wall does: the ends of each."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.normal_update()
    named = [lay for name, lay in tags(bm.edges.layers.bool, "edge").items() if edges == "all" or name in edges.split()]
    found = [[v.co.copy() for v in e.verts] for e in bm.edges
             if any(e[lay] for lay in named) and e.calc_face_angle_signed() < -0.01]
    bm.free()
    return found


def outer(a, up, out):
    """The edges round a plate, not those of its holes."""
    return max(abs(c) for c in out) > 0.9999


class ChamferWidths(unittest.TestCase):

    def setUp(self):
        s3d.empty_scene()

    def chamfer(self, ob, d, edges, of=None, **other):
        """Chamfer `ob`, hold what is left against what it was, and give the `widths` at the edges of the first name
        in `edges` (of `all`, at the top): at all of them, or at those `of` (a point of the edge, the normals of its
        cap and its other face) is true of."""
        was, sides, fills = surface(ob), sides_of(ob, edges.split()[0].replace("all", "end")), turns_in(ob, edges)
        sides = [(a, two) for a, two in sides if of is None or of(a, two[0][0], two[1][0])]
        self.assertTrue(sides, "no edge to measure")
        s3d.chamfer(ob, d, edges, **other)
        d2 = other.get("d2", d * math.tan(math.radians(other.get("angle", 45))))
        self.assertSound(ob, was, fills, 2 * math.hypot(d, d2))     # twice: at a sharp corner it reaches further
        self.assertNamed(ob)
        return widths(ob, sides)

    def assertSound(self, ob, was, fills=(), reach=0.0):
        """Closed, with no faces that cut through each other or cross themselves, and no slivers; no point off the
        `surface` the part `was`, and what is left of its old faces neither bent nor turned over, and under their
        names; and the cut out of what was the part, but within `reach` of the edges that turn in, which it `fills`."""
        self.assertTrue(closed_volume(ob)[0], "not closed")
        self.assertEqual(crossings(ob), 0, "faces that cut through each other")
        points = [v.co for v in ob.data.vertices]
        self.assertGreater(min((points[a] - points[b]).length for a, b in ob.data.edge_keys), 1e-3, "a sliver")
        self.assertEqual([p[:] for p in points if not any(on(p, face) for face in was)], [], "points off the part")
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bm.normal_update()
        crossed = [f.calc_center_median()[:] for f in bm.faces if len(f.verts) == 4 and sum(
            f.normal.dot((b.co - a.co).cross(c.co - b.co)) < -1e-4
            for a, b, c in ((loop.link_loop_prev.vert, loop.vert, loop.link_loop_next.vert) for loop in f.loops)) > 1]
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.normal_update()
        names = tags(bm.faces.layers.bool, "face")

        def filled(p):
            """Whether the point `p` is as near an edge that turns in as a cut there fills it."""
            along = ((a, b, min(max(geometry.intersect_point_line(p, a, b)[1], 0), 1)) for a, b in fills)
            return any((p - a.lerp(b, share)).length < reach for a, b, share in along)
        astray = [f.calc_center_median()[:] for f in bm.faces if not f[names["chamfer"]] and f.calc_area() > 1e-3
                  and not any(n.dot(f.normal) > 0.999 and all(abs((v.co - rim[0]).dot(n)) < 1e-3 for v in f.verts)
                              and here == {name for name, lay in names.items() if f[lay]}
                              and any(on(p, (rim, n, here)) for p in (f.calc_center_median(), *(v.co for v in f.verts)))
                              for rim, n, here in was)]
        ends = [p for rim, *_ in was for p in rim]
        count = iter(range(len(ends)))
        tree = BVHTree.FromPolygons(ends, [[next(count) for _ in rim] for rim, *_ in was])
        over = [p[:] for f in bm.faces if f[names["chamfer"]] and f.calc_area() > 1e-3
                for p in (f.calc_center_median(), *((a.co + b.co) / 2 for a, b in (e.verts for e in f.edges)))
                if not inside(p, tree) and not any(on(p, face) for face in was) and not filled(p)]
        bm.free()
        self.assertEqual(crossed, [], "a face that crosses itself")
        self.assertEqual(astray, [], "an old face bent, turned over or under another name")
        self.assertEqual(over, [], "material where the part had none")

    def assertNamed(self, ob):
        """The edges round the chamfer's faces are named after it, and after the caps they bound; no others are."""
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        bm.normal_update()
        faces, edges = tags(bm.faces.layers.bool, "face"), tags(bm.edges.layers.bool, "edge")
        caps = [name for name in faces if name.split(".")[-1] in ("top", "bottom", "start", "end")]
        for e in bm.edges:
            ours, at = [f[faces["chamfer"]] for f in e.link_faces], [v.co[:] for v in e.verts]
            if not any(ours):
                self.assertFalse(e[edges["chamfer"]], f"named after a chamfer it is not at: {at}")
            elif not all(ours) and (e[edges["chamfer"]] or e.calc_face_angle() > math.radians(10.5)):
                self.assertTrue(e[edges["chamfer"]], f"a rail without its name: {at}")
                self.assertEqual({name for name in caps if name in edges and e[edges[name]]},
                                 {name for name in caps if any(f[faces[name]] for f in e.link_faces)}, at)
        bm.free()

    def assertWidths(self, found, cap, side, delta=1e-4):
        """Every chamfer face is `cap` wide at both its ends, and `side` deep at both."""
        for both in found:
            self.assertIsNotNone(both, "an edge without a chamfer face of its own")
            for rail, asked in zip(both, (cap, side)):
                for w in rail:
                    self.assertAlmostEqual(w, asked, delta=delta)

    # ---- the widths asked

    #: d, what is asked of the other face, and how far down it that is. The first four are wider on the cap.
    ASKED = [(1, {"angle": 30}, math.tan(math.radians(30))), (1, {"d2": 0.5}, 0.5), (2, {"d2": 0.25}, 0.25),
             (1.5, {"angle": 44}, 1.5 * math.tan(math.radians(44))), (1, {"d2": 3}, 3),
             (1, {"angle": 60}, math.tan(math.radians(60)))]

    def test_both_widths_on_a_box(self):
        """`chamfer(box, 1, "top", angle=30)` cut the cap 0.789 wide, at 36.2°."""
        for d, other, side in self.ASKED:
            with self.subTest(d=d, **other):
                s3d.empty_scene()
                ob = s3d.box("part", 20, 20, 10)
                self.assertWidths(self.chamfer(ob, d, "top", **other), d, side)
                cut = ob.data.attributes["s3d_face:chamfer"].data
                for face in (p for p in ob.data.polygons if cut[p.index].value):
                    self.assertAlmostEqual(math.degrees(math.acos(face.normal.z)), math.degrees(math.atan2(side, d)),
                                           delta=0.01)

    def test_both_widths_round_an_inward_corner(self):
        for d, other, side in self.ASKED:
            with self.subTest(d=d, **other):
                s3d.empty_scene()
                self.assertWidths(self.chamfer(prism(ELL), d, "top", **other), d, side)

    def test_both_widths_at_any_corner(self):
        """The sharper a corner, the further its point goes for both its rails to be as wide as asked."""
        star = [(12 * math.cos(k * math.pi / 5) * (1 - k % 2 / 2), 12 * math.sin(k * math.pi / 5) * (1 - k % 2 / 2))
                for k in range(10)]
        bent = [(0, 0), (20, 0), (38.8, 6.84), (20, 30), (0, 30)]
        for name, make in (("20°", lambda: wedge(20)), ("8°", lambda: wedge(8)), ("140°", lambda: wedge(140)),
                           ("a star", lambda: prism(star)),
                           ("a bend of 30° all round", lambda: s3d.extrude("part", s3d.polygon(12, 30), 10)),
                           ("one bend of 20°, no curve", lambda: prism(bent))):
            with self.subTest(corner=name):
                s3d.empty_scene()
                self.assertWidths(self.chamfer(make(), 1, "top", d2=0.25), 1, 0.25)

    def test_the_mouth_of_a_square_pocket(self):
        ob = s3d.box("part", 40, 40, 10)
        s3d.pocket(ob, s3d.rect(16, 12), depth=6)
        found = self.chamfer(ob, 2, "pocket", d2=0.5, of=lambda a, up, out: up.z > 0.99 and a.z > 9.99)
        self.assertEqual(len(found), 4)
        self.assertWidths(found, 2, 0.5)

    def test_a_cap_in_pieces(self):
        """The cut that drills a plate leaves lines across its top to its corners, and the equal cut slides the
        corners' points along them, off by more than a half: on both faces each is put where it belongs all the same."""
        for name, make, d, d2 in (
                ("wider on the cap", lambda: plate(40, 20, 10, (8, 0, 4)), 1.5, 0.5),
                ("wider on the side", lambda: plate(40, 20, 10, (8, 0, 0)), 0.5, 1.5),
                ("three holes", lambda: plate(40, 20, 10, (2, -8, 3), (3, -10, 0), (4, 3, 0)), 3, 1),
                ("lines from the middles of the edges", lambda: plate(30, 30, 10, (8, 4, 0)), 5, 0.5)):
            with self.subTest(part=name):
                s3d.empty_scene()
                found = self.chamfer(make(), d, "part.top", d2=d2, of=outer)
                self.assertEqual(len(found), 4)
                self.assertWidths(found, d, d2)

    def test_boxes_joined_flush(self):
        """Their top is in pieces, as they were: it is cut as the outline drawn in one piece is."""
        for name, make, h, outline, d, d2 in (
                ("a tab", lambda: joined(s3d.box("part", 40, 20, 6), (8, 10, 6), y=7), 6,
                 [(-20, -10), (20, -10), (20, 10), (4, 10), (4, 12), (-4, 12), (-4, 10), (-20, 10)], 4, 1),
                ("a tab let in", lambda: joined(s3d.box("part", 40, 30, 10), (11, 12, 10), x=24.5), 10,
                 [(-20, -15), (20, -15), (20, -6), (30, -6), (30, 6), (20, 6), (20, 15), (-20, 15)], 3, 0.5),
                ("an L", lambda: joined(s3d.box("part", 30, 10, 10), (10, 30, 10), x=-10, y=10), 10,
                 [(-15, -5), (15, -5), (15, 5), (-5, 5), (-5, 25), (-15, 25)], 4, 1),
                ("a T, its stem used up", lambda: joined(s3d.box("part", 40, 10, 10), (4, 30, 10), y=15), 10,
                 [(-20, -5), (20, -5), (20, 5), (2, 5), (2, 30), (-2, 30), (-2, 5), (-20, 5)], 3, 1),
                ("three, the lines between them meeting inside", lambda: s3d.join(
                    s3d.box("part", 17.5, 24, 10), s3d.at(s3d.box("b0", 34.5, 5, 10), x=2.5, y=3.5),
                    s3d.at(s3d.box("b1", 4, 31.5, 10), x=6.5, y=9.5)), 10,
                 [(-8.75, -12), (8.75, -12), (8.75, 1), (19.75, 1), (19.75, 6), (8.75, 6), (8.75, 12), (8.5, 12),
                  (8.5, 25.25), (4.5, 25.25), (4.5, 12), (-8.75, 12), (-8.75, 6), (-14.75, 6), (-14.75, 1),
                  (-8.75, 1)], 1, 0.3)):
            with self.subTest(part=name):
                s3d.empty_scene()
                drawn = prism(outline, h)
                self.chamfer(drawn, d, "top", d2=d2)
                whole = volume(drawn)
                s3d.empty_scene()
                ob = make()
                self.chamfer(ob, d, "top", d2=d2)
                self.assertAlmostEqual(volume(ob), whole, delta=whole * 1e-5)

    def test_a_line_to_a_hole_that_turns_on_its_way(self):
        """What is left of the lines across the top, where a hole holds them: drawn straight, one crossed the hole."""
        ob = s3d.join(s3d.box("part", 16.5, 23, 6), s3d.at(s3d.box("b0", 4, 23, 6), x=-6, y=10.5, rz=17),
                      s3d.at(s3d.box("b1", 19.5, 8.5, 6), x=-5, y=6.5, rz=45),
                      s3d.at(s3d.box("b2", 9, 19.5, 6), x=-2, y=1.5))
        self.chamfer(s3d.hole(ob, 3, on=(0, 0)), 0.7, "top", d2=0.6)

    def test_a_part_turned_less_than_a_full_turn(self):
        """Its first and last facets end at a flat face, at a corner; between the others it is a curve."""
        found = [w for w in self.chamfer(s3d.revolve("part", [(0, 0), (30, 0), (30, 10), (0, 10)], 180), 4, "top", d2=1)
                 if w is not None]
        self.assertGreaterEqual(len(found), 28)
        self.assertWidths(found, 4, 1, delta=0.01)

    def test_a_part_turned_part_of_the_way_cut_at_its_start_too(self):
        """The rim is cut as deep as asked beside the start's own cut. That stays as it was where the rim's first facet,
        2.6 mm wide, is narrower than 4 mm. Past half a turn, the start and the end turn in at the axis; at half a turn
        they lie in one plane, and the edge between them has no sides to tell apart."""
        for angle, d2 in ((90, 4), (180, 2), (200, 2), (200, 4), (270, 2)):
            with self.subTest(angle=angle, d2=d2):
                s3d.empty_scene()
                ob = s3d.revolve("part", [(0, 0), (18, 0), (18, 20), (0, 20)], angle)
                found = self.chamfer(ob, 1, "top start", d2=d2, of=lambda a, up, out: a.xy.dot(out.xy) > 17)
                self.assertGreaterEqual(len(found), angle // 9)
                self.assertWidths(found, 1, d2, delta=1e-3)

    def test_a_cut_that_stays_as_it_was_stays_straight(self):
        """The start's, on the narrow first facet of a cone: the rim's rail ends on it, and does not bend it."""
        ob = s3d.revolve("part", [(0, 0), (18, 0), (14, 20), (0, 20)], 90)
        self.assertWidths(self.chamfer(ob, 1, "start top", d2=4, of=lambda a, up, out: a.x > 10 and abs(up.z) < 0.5),
                          1, 1, delta=2e-3)

    def test_a_part_turned_past_half_a_turn(self):
        """Its start and its end turn in at the axis. A cut there that leans already cannot go wider: it reached 0.3 to
        0.8 mm out of the part."""
        for profile, angle, edges, d, d2 in (
                ([(0, 0), (20, 0), (20, 5), (12, 5), (12, 14), (0, 14)], 270, "start", 0.5, 1),
                ([(0, 0), (30, 0), (30, 4), (0, 4)], 200, "end", 0.5, 1),
                ([(0, 0), (10, 0), (18, 12), (0, 12)], 270, "end", 1, 0.5),
                # the bottom's corner at the axis goes back along the rail of the start
                ([(0, 0), (16, 0), (16, 8), (8, 11), (0, 11)], 350, "bottom start", 3, 0.5)):
            with self.subTest(angle=angle, d=d, d2=d2):
                s3d.empty_scene()
                self.chamfer(s3d.revolve("part", profile, angle), d, edges, d2=d2)

    def test_the_start_and_the_bottom_past_half_a_turn(self):
        """On the top, the cut of the start ends at the axis a little behind its own edge, in the equal chamfer already.
        It went back from 0.13 to 0.34 mm there, and leaned out of the part."""
        ob = s3d.chamfer(s3d.revolve("part", [(0, 0), (30, 0), (30, 4), (0, 4)], 200), 0.5, "bottom start", d2=1)
        self.assertTrue(closed_volume(ob)[0])
        self.assertGreater(min(v.co.y for v in ob.data.vertices if v.co.z > 3.99 and abs(v.co.x) < 5), -0.14)

    def test_the_start_of_a_dome(self):
        """The equal cut leaves a corner a little past the pole. It slid back along its edge, out of the top."""
        ob = s3d.revolve("part", s3d.poly([(0, 0), (15, 0), s3d.arc((0, 0), 15, 0, 90)]), 180)
        s3d.chamfer(ob, 1, "start", d2=0.5)
        self.assertTrue(closed_volume(ob)[0])
        self.assertLess(max(v.co.z for v in ob.data.vertices), 15.05)

    def test_the_start_cut_with_the_rim(self):
        """On the top the start is cut `d2` wide and the rim `d`. Where they meet, the start's cut ran past the end of
        the rim's first facet, and folded its chamfer over."""
        for profile, angle, d, d2 in (([(10, 0), (20, 0), (20, 8), (10, 8)], 180, 0.5, 2),
                                      ([(6, 0), (20, 0), (20, 5), (12, 5), (12, 14), (6, 14)], 170, 1, 2)):
            with self.subTest(angle=angle):
                s3d.empty_scene()
                self.chamfer(s3d.revolve("part", profile, angle), d, "start rim", d2=d2)

    def test_a_round_beside_a_flat_is_no_facet(self):
        """All four edges are cut as wide as fits beside a rounded hole, and round a pocket beside a rounded edge. One
        stayed about 0.5 mm wide while the others went all the way."""
        plate = s3d.fillet(s3d.hole(s3d.box("part", 40, 40, 10), 8, on=(12.5, 0)), 1, "hole")
        found = self.chamfer(plate, 4, "part.top", d2=1, of=outer)
        self.assertEqual(len(found), 4)
        self.assertWidths(found, 2.49, 1, delta=0.01)
        s3d.empty_scene()
        plate = s3d.pocket(s3d.fillet(s3d.box("part", 60, 40, 10), 2, "top"), s3d.at(s3d.rect(20, 20), x=14), depth=5)
        found = self.chamfer(plate, 6, "pocket", d2=1, of=lambda a, up, out: up.z > 0.99 and a.z > 9.99)
        self.assertEqual(len(found), 4)
        self.assertWidths(found, 4, 1, delta=0.01)

    def test_a_ring_just_too_narrow_for_two_cuts(self):
        """By a hundredth: both are cut that much narrower. The chamfer of its slanting rim, 27° off the top, is no
        next facet of a round there."""
        ob = s3d.revolve("part", [(10, 0), (20, 0), (17, 4), (11, 4)], 180)
        found = [w for w in self.chamfer(ob, 3, "top bottom start end", d2=1) if w is not None]
        self.assertGreaterEqual(len(found), 46)
        self.assertWidths(found, 3, 1, delta=0.02)

    # ---- where a rail ends, or runs into something

    def test_a_corner_beside_a_facet_shorter_than_the_cut(self):
        """A flat on a shaft: the first facets of the round are used up on the way, and the flat's rail meets the
        facet after them. Placed off the first facet, the rail ran past it and folded the cap over."""
        ob = less(s3d.cylinder("part", 12, 10), (20, 20, 30), x=14, z=-5)
        found = self.chamfer(ob, 2, "top", d2=0.5, of=lambda a, up, out: out.x > 0.999)
        self.assertEqual(len(found), 1)
        self.assertWidths(found, 2, 0.5)

    def test_a_rounded_corner_smaller_than_the_cut(self):
        """Its facets are used up, and the straight rails either side meet square."""
        for name, holes, d in (("whole", (), 6), ("drilled", ((8, 0, 0),), 5)):
            with self.subTest(top=name):
                s3d.empty_scene()
                ob = s3d.extrude("part", s3d.rect(40, 30, r=4), 20)
                for size, *on in holes:
                    s3d.hole(ob, size, on=on)
                found = self.chamfer(ob, d, "part.top", d2=1, of=outer)
                self.assertEqual(len(found), 4)
                self.assertWidths(found, d, 1)

    def test_a_point_on_an_edge_stays_on_it(self):
        """On leaning sides the two rails ask a corner's point to go two ways, neither down the edge it is on."""
        for name, foot, top, h in (("in", (40, 24), (16, 18), 10), ("out", (40, 24), (60, 26), 5),
                                   ("out, to a point", (3, 2), (30, 20), 12)):
            for d, d2 in ((0.5, 2), (2, 0.5), (1, 20)):
                for edges in ("end", "all"):
                    with self.subTest(leaning=name, d=d, d2=d2, edges=edges):
                        s3d.empty_scene()
                        found = self.chamfer(leaning(foot, top, h), d, edges, d2=d2)
                        if edges == "end":
                            for cap, side in found:
                                self.assertAlmostEqual(cap[0], d, delta=1e-4)
                                self.assertAlmostEqual(cap[1], d, delta=1e-4)
                                self.assertAlmostEqual(side[0], side[1], delta=1e-4)

    def test_a_chamfer_that_ends_stays_on_the_face_it_ends_at(self):
        """One edge of all, its neighbours not square to it: both its ends run along theirs."""
        for d, d2 in ((3, 0.5), (0.5, 3)):
            with self.subTest(d=d, d2=d2):
                s3d.empty_scene()
                ob = one_named(prism([(0, 0), (40, 0), (27.5, 21.65), (10, 25)]), (0, 0, 10), (40, 0, 10))
                self.assertWidths(self.chamfer(ob, d, "one", d2=d2), d, d2)

    def test_a_chamfer_that_ends_where_the_edge_nearly_goes_on(self):
        """The next edge bends by less than a degree: run along that, the cut would go on to the far end of it."""
        ob = one_named(prism([(0, 0), (20, 0), (80, 0.84), (80, 30), (0, 30)]), (0, 0, 10), (20, 0, 10))
        s3d.chamfer(ob, 4, "one", d2=0.5)
        self.assertTrue(closed_volume(ob)[0])
        cut = ob.data.attributes["s3d_face:chamfer"].data
        self.assertLess(max(ob.data.vertices[i].co.x for p in ob.data.polygons if cut[p.index].value
                            for i in p.vertices), 20.1)

    def test_a_chamfer_stops_short_of_what_is_in_its_way(self):
        """By a sliver, however wide it was asked: a hole 2 mm from the edge; a notch, whose tip moves down as the
        rail below comes up; a waist, where two inward corners move towards each other."""
        notch = [(0, 0), (40, 0), (40, 20), (22, 20), (20, 6), (18, 20), (0, 20)]
        waist = [(-20, -10), (0, -3), (20, -10), (20, 10), (0, 3), (-20, 10)]
        for name, make, edges, asked, room in (
                ("a hole", lambda: plate(40, 40, 10, (8, 14, 0)), "part.top", 3, 2),
                ("a hole in a large plate", lambda: plate(400, 400, 10, (8, 194, 0)), "part.top", 150, 2),
                ("a notch", lambda: prism(notch), "top", 2, 6 / (1 + math.hypot(14, 2) / 2)),
                ("a waist", lambda: prism(waist), "top", 20, 3 * 20 / math.hypot(20, 7)),
                ("an arm on a drilled plate", lambda: s3d.hole(prism(
                    [(-20, -15), (20, -15), (20, 5), (2.5, 5), (2.5, 22), (-2.5, 22), (-2.5, 5), (-20, 5)]),
                    8, on=(-4, -4)), "part.top", 3, 2.5)):
            with self.subTest(way=name):
                s3d.empty_scene()
                found = self.chamfer(make(), asked, edges, d2=0.5, of=None if edges == "top" else outer)
                for cap, side in filter(None, found):
                    for w in cap:
                        self.assertAlmostEqual(w, room, delta=3e-3)
                    self.assertAlmostEqual(min(side), 0.5, delta=1e-4)

    def test_a_hole_that_breaks_through_the_edge(self):
        """Three facets at each end of its round are used up, and the rails either side of them meet."""
        found = [w for w in self.chamfer(plate(56, 24, 4, (8, -12, -8.5)), 1.5, "top", d2=1) if w is not None]
        self.assertEqual(len(found), 21)
        self.assertWidths(found, 1.5, 1)

    def test_a_flat_laid_anew_keeps_its_uvs(self):
        """The rim of the hole loses facets, so the top is laid anew: each corner with the UVs of the one it was."""
        def area(ob):
            uv = [x.vector.copy() for x in ob.data.uv_layers.active.uv]
            return sum(abs(sum(a.cross(b) for a, b in zip(q, q[1:] + q[:1]))) / 2
                       for p, top in zip(ob.data.polygons, ob.data.attributes["s3d_face:top"].data) if top.value
                       for q in [[uv[i] for i in p.loop_indices]])
        ob = s3d.unwrap(plate(56, 24, 4, (8, -12, -8.5)))
        before = area(ob)
        s3d.chamfer(ob, 1.5, "top", d2=1)
        self.assertGreater(area(ob), 0.9 * before)

    def test_a_cut_that_would_lean_over_a_hole(self):
        """As wide as asked, the point where the rails beside those facets meet would be across the hole from them."""
        found = self.chamfer(plate(40, 19, 15, (6, 10.8, -7.1)), 8, "top", d2=0.9)
        self.assertGreater(min(w for cap, _ in filter(None, found) for w in cap), 3)

    def test_rails_that_face_each_other_all_but_square(self):
        """The rail of a hole's facet and that of the outline across from it, once those between are used up: they meet
        far from where they were."""
        for part, d, d2 in (((51, 32, 10, (4, 5.3, -2.6)), 6.4, 0.3), ((27, 35, 10, (4, -6.4, -0.6)), 5.8, 0.5),
                            ((37, 25, 10, (2, -4.2, -6.7), (2, 9.3, 6.7)), 4.6, 0.3)):
            with self.subTest(plate=part):
                s3d.empty_scene()
                self.chamfer(plate(*part), d, "top", d2=d2)

    def test_a_hole_narrows_the_flat_it_is_in_alone(self):
        ob = s3d.join(s3d.box("part", 60, 40, 10), s3d.at(s3d.cylinder("boss", 20, 16), x=-8))
        s3d.hole(ob, 5, on=(25.3, 12))      # its rim is 2.2 from the edge
        found = self.chamfer(ob, 3, "boss.top part.top", d2=1)
        self.assertWidths(found, 3, 1, delta=0.02)
        self.assertAlmostEqual(30 - max(v.co.x for v in ob.data.vertices if abs(v.co.z - 10) < 1e-4), 2.2, delta=3e-3)

    def test_no_width_is_narrower_than_the_equal_cut_made_it(self):
        """A hole 1.4 mm from the edge: the width of 1 has no room on both sides, all round, and what the equal cut
        made of it stays — of the cap here, while the side goes down as asked."""
        def make():
            return plate(40, 20, 6, (6, 0, -5.6))

        sides = sides_of(make(), "top")
        s3d.empty_scene()
        equal = widths(s3d.chamfer(make(), 1, "top"), sides)
        s3d.empty_scene()
        for was, now in zip(equal, self.chamfer(make(), 1, "top", d2=1.2)):
            for a, b in zip(was[0], now[0]):
                self.assertAlmostEqual(a, b, delta=1e-4)
            self.assertAlmostEqual(min(now[1]), 1.2, delta=1e-4)

    def test_an_equal_cut_that_crosses_itself_is_narrowed(self):
        """Round the letter it is 0.83 to 0.95 wide, with room for 0.88."""
        found = self.chamfer(s3d.extrude("part", s3d.text("D", 20), 10), 7, "top", d2=1)
        self.assertGreater(min(w for cap, _ in filter(None, found) for w in cap), 0.85)

    def test_where_the_equal_cut_crosses_itself_it_is_not_widened(self):
        waist = [(-20, -10), (0, -3), (20, -10), (20, 10), (0, 3), (-20, 10)]
        equal = volume(s3d.chamfer(prism(waist), 4, "top"))
        for d in (20, 53):
            with self.subTest(d=d):
                s3d.empty_scene()
                self.assertAlmostEqual(volume(s3d.chamfer(prism(waist), d, "top", d2=4)), equal, delta=0.01)

    def test_a_plate_with_a_blade_on_it(self):
        """The equal cut is 0.07 mm wide and leaves points of the blade on its own edges: they hold back the blade, not
        the plate."""
        ob = joined(prism([(-3, 1), (-5, -3), (-5, -2.7)], 3), (30, 29, 2), x=4, y=2)
        found = self.chamfer(ob, 2, "top", of=lambda p, *_: abs(p.x - 4) > 14, d2=3)
        self.assertWidths(found, 1.81, 2, delta=0.01)

    def test_a_rib_as_wide_as_two_cuts(self):
        """The equal cut uses its top up: that stays as it is, and only the sides are cut deeper."""
        ob = joined(s3d.box("part", 52, 26, 10), (2, 26, 10), x=1, y=-2)
        sides = sides_of(ob, "top")
        s3d.chamfer(ob, 2, "top", d2=3)
        self.assertTrue(closed_volume(ob)[0])
        self.assertEqual(crossings(ob), 0)
        self.assertWidths(filter(None, widths(ob, sides)), 1, 3)

    def test_a_cut_that_would_leave_the_solid_open(self):
        """Two of its edges would meet in one: the equal cut stays."""
        ob = joined(s3d.chamfer(s3d.box("part", 18, 32, 4), 1, "bottom"), (17, 15, 6), x=-3, y=4, rz=30)
        s3d.chamfer(ob, 3, "all", d2=0.5)
        self.assertTrue(closed_volume(ob)[0])
        self.assertEqual(crossings(ob), 0)

    def test_a_slot_across_the_top(self):
        """What is left of the top beside it is narrower than the cut, and the slot's edge is not one that is cut."""
        ob = less(s3d.box("part", 40, 24, 14), (4, 60, 10), x=-8, z=9)
        self.chamfer(ob, 12, "part.top", d2=1)

    def test_a_flat_used_up_between_two_others(self):
        """Boxes joined at an angle leave a small one of its own name between them."""
        ob = s3d.join(s3d.box("part", 36, 23.5, 10), s3d.at(s3d.box("b0", 4, 21.5, 10), x=17, y=3, rz=30),
                      s3d.at(s3d.box("b1", 31, 4, 10), x=16.5, y=-7.5), s3d.at(s3d.box("b2", 39, 5.5, 10), x=5, y=10))
        self.chamfer(ob, 2.27, "top", d2=5)

    def test_a_corner_whose_own_edge_is_used_up(self):
        """The wall that cuts the corner off ends in a point: whichever way that went, the wall would bend. The cap
        stays as the equal cut left it."""
        def make():
            return less(s3d.box("part", 30, 20, 6), (20, 20, 20), x=-16.29, y=18.62, rz=20)

        sides = sides_of(make(), "part.top")
        s3d.empty_scene()
        equal = widths(s3d.chamfer(make(), 2.4, "part.top"), sides)
        s3d.empty_scene()
        for was, now in zip(equal, self.chamfer(make(), 4, "part.top", d2=2.4)):
            self.assertAlmostEqual(was[0][0], now[0][0], delta=1e-4)
            self.assertAlmostEqual(min(now[1]), 2.4, delta=1e-4)

    # ---- down the other face

    def test_the_top_of_a_lower_box_beside_a_wall(self):
        """Its rails end at the foot of the wall, in points that are off neither face."""
        for d, d2 in ((2, 0.5), (0.5, 2)):
            with self.subTest(d=d, d2=d2):
                s3d.empty_scene()
                ob = joined(s3d.box("part", 40, 20, 10), (14, 10, 6), y=11)
                found = [w for w in self.chamfer(ob, d, "top", d2=d2) if w is not None]
                self.assertGreaterEqual(len(found), 5)
                self.assertWidths(found, d, d2)

    def test_a_step_no_higher_than_two_cuts(self):
        """The cut at the foot of the step ends on the edge of the one above it, and may take its number."""
        ob = joined(s3d.box("part", 58, 23, 6), (36, 17, 6.8), x=0.4, y=-11.1)
        found = self.chamfer(ob, 0.8, "top", d2=0.4)
        self.assertWidths(filter(None, found), 0.8, 0.4)
        self.assertGreaterEqual(sum(1 for w in found if w), 8)

    def test_a_side_cut_down_to_a_lower_step(self):
        """2 mm down is the step's own height, and the foot of the wall behind it."""
        whole = []
        for d2 in (1.9, 2, 2.5):
            with self.subTest(d2=d2):
                s3d.empty_scene()
                ob = joined(s3d.box("part", 40, 20, 6), (8, 10, 2), y=15)
                found = self.chamfer(ob, 0.5, "top", d2=d2)
                self.assertWidths(filter(None, found), 0.5, min(d2, 2), delta=2e-3)
                whole.append(volume(ob))
        self.assertAlmostEqual(whole[1], whole[2], delta=0.1)

    def test_a_side_cut_down_to_a_lower_box(self):
        """Its top stands just where the cut ends."""
        ob = joined(s3d.box("part", 40, 20, 6), (8, 10, 4), y=15)
        self.assertWidths(filter(None, self.chamfer(ob, 0.5, "part.top", d2=2)), 0.5, 2, delta=3e-3)

    def test_a_hole_far_below_the_edge(self):
        """Three holes through a pin meet all but at the borders of its facets, 0.0006 mm from one: 19 mm below the cut,
        that is not in its way."""
        ob = s3d.cylinder("part", 12, 40)
        for turn in (0, 120, 240):
            s3d.cut(ob, s3d.at(s3d.cylinder("drill", 2, 12), z=20, ry=90, rz=turn))
        self.assertWidths(self.chamfer(ob, 0.5, "top", d2=1), 0.5, 1)

    def test_a_pocket_cut_into_by_a_deeper_one(self):
        """The shallow one's walls are used up: not a hair more, for the deeper one's meet its floor in between."""
        ob = less(less(s3d.box("part", 30, 28, 6), (6, 3, 6), x=3, y=-1, z=4.8), (7, 7, 6), x=3, y=-3, z=3)
        self.chamfer(ob, 0.3, "top", d2=3)

    def test_the_end_of_a_loft_between_unlike_outlines(self):
        """Its sides are twisted: their normals are not square to the edges of its end, and one may lie in one plane
        with the next, and that with a third, though the first and the third do not."""
        ob = s3d.loft("part", s3d.at(s3d.rect(30, 20, r=3)), s3d.at(s3d.circle(14), z=20))
        other = s3d.loft("other", s3d.at(s3d.rect(60, 40, r=6)), s3d.at(s3d.superellipse(50, 30, 4), z=40))
        s3d.chamfer(ob, 2, "end", d2=0.5)
        s3d.chamfer(other, 1, "end", d2=2)
        for each in (ob, other):
            self.assertTrue(closed_volume(each)[0])
            self.assertEqual(crossings(each), 0)
        for v in ob.data.vertices:
            if v.co.z > 19.99:
                self.assertAlmostEqual(math.hypot(*v.co.xy), 7 - 2, delta=0.05)     # a facet's middle, and its ends
        cut = other.data.attributes["s3d_face:chamfer"].data
        for p in other.data.polygons:
            for z in (other.data.vertices[i].co.z for i in p.vertices if cut[p.index].value):
                self.assertAlmostEqual(z, 40 if z > 39.99 else 38, delta=0.05)      # 2 mm down a side that leans by 7°

    def test_the_end_of_a_twisted_part(self):
        """Its sides are triangles, and one more than the two along an upright edge ends at each corner: it follows."""
        for ob in (s3d.extrude("part", s3d.polygon(6, 60), 120, twist=60),
                   s3d.twist(s3d.box("part", 30, 30, 80), 45, axis="+Z")):
            with self.subTest(ob=ob.name):
                top = max(v.co.z for v in ob.data.vertices)
                skin = BVHTree.FromPolygons([v.co for v in ob.data.vertices], [p.vertices for p in ob.data.polygons])
                s3d.chamfer(ob, 1, "top", d2=2)
                self.assertTrue(closed_volume(ob)[0])
                self.assertEqual(crossings(ob), 0)
                cut = ob.data.attributes["s3d_face:chamfer"].data
                ends = {i: ob.data.vertices[i].co for p in ob.data.polygons if cut[p.index].value for i in p.vertices}
                self.assertAlmostEqual(top - min(p.z for p in ends.values()), 2, delta=0.03)
                self.assertLess(max(skin.find_nearest(p)[3] for p in ends.values()), 0.01)

    def test_a_corner_almost_reached_stays_where_it_is(self):
        """2 mm up, where the corner of the lower box's top is, and half a thousandth: the cut ends there."""
        ob = joined(s3d.box("part", 40, 20, 6), (10, 20, 2), x=25)
        s3d.chamfer(ob, 0.5, "part.top", d2=3.9995)
        top = ob.data.attributes["s3d_face:other.top"].data
        for p in ob.data.polygons:
            for i in p.vertices if top[p.index].value else ():
                self.assertAlmostEqual(ob.data.vertices[i].co.z, 2, places=5)

    def test_a_slot_under_the_rim_of_a_disc(self):
        """Its walls are used up, down to points that slide along two edges."""
        ob = less(s3d.chamfer(s3d.cylinder("part", 24, 3), 1, "bottom"), (90, 4, 2), y=-10)
        was, sides = surface(ob), sides_of(ob, "top")
        s3d.chamfer(ob, 8, "top bottom", d2=0.5)
        self.assertSound(ob, was)
        self.assertWidths(widths(ob, sides), 8, 0.5, delta=0.01)

    def test_a_second_cut_on_the_first(self):
        """An equal cut follows the lines a boolean left across the flat, those too that the first cut left there."""
        for name, make in (("boxes joined flush", lambda: joined(s3d.box("part", 40, 20, 10), (10, 10, 10), y=13)),
                           ("four holes", lambda: plate(60, 40, 8, *((5, x, y) for x in (-22, 22)
                                                                     for y in (-12, 12))))):
            with self.subTest(part=name):
                s3d.empty_scene()
                ob = s3d.chamfer(make(), 1.5, "top", d2=0.5)
                sides = sides_of(ob, "top")
                s3d.chamfer(ob, 0.4, "top")
                found = [both for both in widths(ob, sides) if both]    # none where the first cut is not quite flat
                self.assertEqual(crossings(ob), 0)
                self.assertGreater(len(found), 0.9 * len(sides))
                self.assertWidths(found, 0.4, 0.4, delta=0.02)

    def test_the_edges_of_a_chamfer_cut_again(self):
        """They are closer together than the cut is wide."""
        ob = s3d.chamfer(s3d.box("part", 20, 14, 20), 1, "bottom", d2=0.4)
        self.chamfer(ob, 0.6, "chamfer", d2=4)

    def test_a_side_whose_foot_is_cut_already(self):
        for name, make in (("a disc", lambda: s3d.cylinder("part", 40, 3)),
                           ("a box", lambda: s3d.box("part", 40, 30, 3))):
            with self.subTest(part=name):
                s3d.empty_scene()
                ob = s3d.chamfer(make(), 1, "bottom")
                found = self.chamfer(ob, 3, "top", d2=2)
                self.assertWidths(found, 3, 2, delta=0.01)

    def test_a_side_that_ends_on_a_slant(self):
        """The cut reaches the foot at the low end first, and stops there all round."""
        ob = less(s3d.box("part", 30, 20, 12), (90, 90, 40), z=-36, ry=12)
        low = 12 - max(v.co.z for v in ob.data.vertices if v.co.z < 11)
        self.assertWidths(self.chamfer(ob, 0.5, "top", d2=9), 0.5, low, delta=3e-3)

    def test_a_point_part_way_down_an_upright_edge(self):
        """A keyway's walls came out of the cut in two pieces: the side is cut past the point between them."""
        ob = less(s3d.cylinder("part", 20, 10), (4, 6, 30), y=10, z=-5)
        self.assertWidths(self.chamfer(ob, 0.5, "top", d2=2), 0.5, 2, delta=0.01)

    def test_a_strip_down_a_side_has_no_rail_on_a_cap(self):
        """The end it has there was taken for one, and moved by the noise in where the other end is."""
        outline = [(0, 0), (28.6, 0), (28.6, 9.3), (9.5, 9.3), (9.5, 27.9), (0, 27.9)]
        whole = []
        for asked in ((1,), (3, 1)):
            s3d.empty_scene()
            ob = s3d.chamfer(prism(outline), 1.3, "top", d2=0.7)
            self.chamfer(ob, asked[0], "side", **({"d2": asked[1]} if asked[1:] else {}))
            whole.append(volume(ob))
        self.assertAlmostEqual(*whole, delta=0.01)

    # ---- widths that do not fit

    def test_widths_that_do_not_fit_are_the_widest_that_do(self):
        """As an equal chamfer's: what is asked past that gives the same solid, never one turned inside out."""
        def block(a, b, d, d2, h=10):       # a x b x h, its top cut d wide and d2 deep
            return a * b * (h - d2) + d2 / 6 * (a * b + 4 * (a - d) * (b - d) + (a - 2 * d) * (b - 2 * d))

        def box(a, b):
            return lambda: s3d.box("part", a, b, 10)

        fits = volume(s3d.chamfer(prism(ELL), 4.999, "top", d2=1))
        for name, make, edges, asked, whole in (
                ("a square top, just used up", box(20, 20), "top", (10, 3), block(20, 20, 10, 3)),
                ("a square top", box(20, 20), "top", (12, 3), block(20, 20, 10, 3)),
                ("a ridge", box(30, 20), "top", (14, 3), block(30, 20, 10, 3)),
                ("a pin's top", lambda: s3d.cylinder("part", 4, 10), "top", (3, 0.5),
                 volume(s3d.cylinder("pin", 4, 10)) * (9.5 + 0.5 / 3) / 10),
                ("a side", box(20, 20), "top", (1, 12), block(20, 20, 1, 10)),
                ("a side, from both its ends", box(30, 20), "top bottom", (5, 8), 2 * block(30, 20, 5, 5, 5)),
                ("the arms of an L", lambda: prism(ELL), "top", (6, 1), fits)):
            with self.subTest(used_up=name):
                s3d.empty_scene()
                ob = make()
                self.chamfer(ob, asked[0], edges, d2=asked[1])
                self.assertAlmostEqual(volume(ob), whole, delta=whole * 1e-4)

    def test_a_top_used_up_ends_as_far_from_all_its_edges(self):
        """The volume does not show it: a tip gives the same one wherever it stands."""
        pts = [(0, 0), (30, 0), (8, 20)]
        ob = prism(pts)
        sides = sides_of(ob, "top")
        self.chamfer(ob, 12, "top", d2=1)
        tip, = (v.co for v in ob.data.vertices if v.co.z > 10 - 1e-4)
        inscribed = 600 / sum(math.dist(a, b) for a, b in zip(pts, pts[1:] + pts[:1]))
        for at, two in sides:
            self.assertAlmostEqual((tip - at).dot(two[0][1]), inscribed, delta=1e-3)

    def test_a_round_top_asked_too_wide(self):
        """Its facets are not used up all at once, nor in one place."""
        for a, b, d in ((40, 24, 20), (20, 14, 14)):
            with self.subTest(ellipse=(a, b)):
                s3d.empty_scene()
                ob = s3d.extrude("part", s3d.ellipse(a, b), 10)
                sides = sides_of(ob, "top")
                self.chamfer(ob, d, "top", d2=2)
                tips = [v.co for v in ob.data.vertices if v.co.z > 10 - 1e-4]
                self.assertAlmostEqual(min((tip - at).dot(two[0][1]) for tip in tips for at, two in sides), b / 2,
                                       delta=0.1)

    def test_an_arm_used_up_as_it_ends(self):
        """The end of the cut and the end of the arm are one: what is left there is thinner than a sliver."""
        self.chamfer(prism([(-15, -10), (15, -10), (15, 4.7375), (10.662, 4.7375), (10.662, 10), (-15, 10)]),
                     10, "top", d2=0.3)

    def test_what_is_used_up_beside_what_is_not(self):
        """A cut wider than an arm, than what a slot leaves of a disc, or than the wall of a pocket; and one that just
        touches the rim of a hole."""
        for name, make, d, edges, d2 in (
                ("the narrow arm of an L",
                 lambda: prism([(0, 0), (55, 0), (55, 7), (27, 7), (27, 15), (0, 15)]), 20, "top", 9),
                ("a disc slotted in two",
                 lambda: less(s3d.cylinder("part", 30, 10), (14, 80, 60), x=-1, z=-5), 15.1, "part.top", 9.4),
                ("a pocket's walls",
                 lambda: s3d.pocket(s3d.box("part", 24, 40, 10), s3d.rect(7.9, 32), depth=3.9), 7.36, "top", 14.61),
                ("a hole's rim", lambda: plate(44, 33, 6, (6, 1.2, 12)), 1.5, "part.top", 0.5)):
            with self.subTest(part=name):
                s3d.empty_scene()
                self.chamfer(make(), d, edges, d2=d2)

    def test_both_halves_of_a_disc_used_up(self):
        """Each ends in a ridge: all its rails go as far as they were asked down the side."""
        ob = less(s3d.cylinder("part", 20, 15), (14, 80, 60), x=2, z=-5)
        before = sides_of(ob, "top")
        self.chamfer(ob, 20, "top", d2=3)
        feet = [v.co for v in ob.data.vertices if abs(v.co.z - 12) < 1e-4]
        for at, two in before:
            self.assertGreaterEqual(sum(1 for p in feet if abs((p - at).dot(two[1][0])) < 1e-4), 2, at[:])

    def test_two_cuts_laid_back_to_back(self):
        """What is left between the slot and the bore is used up, down to a line: neither of the two faces stays."""
        ob = less(s3d.revolve("part", [(0, 0), (24, 0), (24, 3), (0, 3)], 90), (2.8, 160, 40), x=19.343, rz=30)
        s3d.cut(ob, s3d.at(s3d.cylinder("bore", 4.6945, 160), x=15.387, y=80, z=0.47, rx=90))
        wide = max(max(cap) for cap, _ in filter(None, self.chamfer(ob, 5, "top bottom", d2=0.5)))
        self.assertGreater(wide, 4.9, "left as the equal cut made it")

    # ---- after the cut

    def test_names_where_a_cut_is_thinner_than_a_sliver(self):
        """The 0.002 mm edge is cut a thousandth wide, and at the sharp corner nothing is left of that: the edge there
        is the one it was."""
        ob = s3d.chamfer(prism([(0, 0), (40, 0), (40, 0.002), (30, 25)]), 2, "top side", d2=0.5)
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        edge, face = bm.edges.layers.bool["s3d_edge:chamfer"], bm.faces.layers.bool["s3d_face:chamfer"]
        stray = [e.verts[0].co[:] for e in bm.edges if e[edge] and not any(f[face] for f in e.link_faces)]
        bm.free()
        self.assertEqual(stray, [])

    def test_names_where_a_face_is_used_up(self):
        """An edge is named after the caps it bounds: a ridge after none, the foot of a chamfer down to the bottom
        after the bottom, and after the chamfer still."""
        ridge = s3d.chamfer(s3d.box("part", 30, 20, 10), 14, "top", d2=3)
        with self.assertRaises(ValueError):
            s3d.fillet(ridge, 1, "top")
        s3d.empty_scene()
        foot = s3d.chamfer(s3d.box("part", 20, 20, 10), 1, "top", d2=12)
        self.assertEqual(len(sides_of(foot, "bottom")), 4)
        self.assertEqual(len(sides_of(foot, "top")), 4)
        self.assertEqual(len(sides_of(foot, "chamfer")), 12)

    def test_names_at_a_blunt_edge(self):
        """The rails of the sides that are nearly level with the top bend by less than 10°: they have no name after an
        equal chamfer, nor after this."""
        for d, d2 in ((2, None), (3, 2), (2, 3)):
            with self.subTest(d=d, d2=d2):
                s3d.empty_scene()
                ob = s3d.chamfer(leaning((100, 40), (40, 38), 6), d, "end", d2=d2)
                named = [a[:] for a, two in sides_of(ob, "chamfer") if any(abs(up.x) > 0.01 for up, _ in two)]
                self.assertEqual(named, [])

    def test_names_of_a_rail_in_pieces(self):
        """The box let in cuts the top in pieces, and the rail with it: joined again, it keeps its name."""
        self.chamfer(joined(s3d.box("part", 36, 36, 4), (17, 14, 4), x=-8.5, y=-8.7), 0.6, "part.top", d2=0.37)

    def test_names_beside_a_corner_used_up(self):
        """The edge of a slot is not one of the outline's, though the chamfer now reaches it."""
        ob = less(s3d.extrude("part", s3d.rect(40, 30, chamfer=1), 12), (6, 60, 10), z=8)
        self.chamfer(ob, 1.8, "part.top", d2=1)
        slot = [a for a, two in sides_of(ob, "part.top") if abs(two[1][0].x) > 0.999 and abs(a.x) < 3.001]
        self.assertEqual(slot, [])

    def test_soften_after_a_chamfer_at_its_own_angle(self):
        """`soften` rounds what bends `angle` or more: all four edges between the chamfer and the top. Rounding errors
        chose two of them at 60°."""
        for size, d, angle in (((40, 30, 20), 3, 30), ((20, 20, 10), 1, 30), ((37, 23, 9), 0.7, 60)):
            with self.subTest(size=size, angle=angle):
                s3d.empty_scene()
                ob = s3d.soften(s3d.chamfer(s3d.box("part", *size), d, "top", angle=angle), 0.3, angle=angle)
                bm = bmesh.new()
                bm.from_mesh(ob.data)
                cut, top = (bm.faces.layers.bool["s3d_face:" + name] for name in ("chamfer", "top"))
                sharp = sum(1 for e in bm.edges
                            if any(f[cut] for f in e.link_faces) and any(f[top] for f in e.link_faces))
                bm.free()
                self.assertEqual(sharp, 0, "edges between the chamfer and the top, not rounded")

    def test_names_that_can_be_read_only_once(self):
        ob = s3d.chamfer(s3d.box("part", 20, 20, 10), 1, (name for name in ("top", "bottom")), d2=0.5)
        self.assertAlmostEqual(volume(ob), volume(s3d.chamfer(s3d.box("same", 20, 20, 10), 1, "top bottom", d2=0.5)))

    def test_the_same_in_any_unit(self):
        """A hole 2 mm from the edge stops the cut a sliver short of it, a part drawn in metres too."""
        def cut(unit, size):
            s3d.empty_scene()
            s3d.units(unit)
            ob = s3d.hole(s3d.box("part", 40 * size, 40 * size, 10 * size), 8 * size, on=(14 * size, 0))
            return volume(s3d.chamfer(ob, 3 * size, "part.top", d2=size / 2)) / size ** 3

        self.addCleanup(s3d.units, "mm")
        self.addCleanup(s3d.empty_scene)        # before the unit is set back: it is set with nothing built
        self.assertAlmostEqual(cut("m", 0.001), cut("mm", 1), delta=0.1)


if __name__ == "__main__":
    unittest.main()
