"""A part standing flush with the side of another is bevelled like any other, though the flat seam
between the two sides runs on in line with the rim: Blender's clamp held the whole bevel to nothing
there. A fillet, a chamfer or a soften that comes out next to nothing all the same says so: a
ClampedBevel warning, or an error in strict mode."""
import math
import os
import sys
import unittest
import warnings
from pathlib import Path
from unittest import mock

import bpy  # noqa: F401
import bmesh
import sand3d as s3d
from mathutils import Vector
from sand3d import edit
from sand3d.edit import ClampedBevel, strict
from test_solids import closed_volume, faces

BASE, BLOCK = (43.7, 38.3, 21.9), (12.4, 9.7, 17.3)
SIDES = [(1, 0), (-1, 0), (0, 1), (0, -1)]
CORNERS = [(1, 1), (-1, 1), (1, -1), (-1, -1)]


def box(name, size, x=0.0, y=0.0, z=0.0, turn=0.0):
    """A box standing at (x, y, z), all of it turned about Z by `turn`: in its mesh, not by its frame, so two
    sides in one plane are flush but for the rounding of their corners."""
    if not turn:
        return s3d.at(s3d.box(name, *size), x=x, y=y, z=z)
    cos, sin = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    corners = [(x + i * size[0] / 2, y + j * size[1] / 2) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    outline = s3d.poly([(cos * x - sin * y, sin * x + cos * y) for x, y in corners])
    return s3d.at(s3d.extrude(name, outline, size[2]), z=z)


def part(side, base=BASE, block=BLOCK, sink=0.0, gap=0.0, turn=0.0):
    """A block on a base, sunk into it by `sink`: `gap` short of the side of the base, or of the two at a
    corner, that `side` points to, so flush with it at 0. Both are turned by `turn`."""
    x, y = (way * ((big - small) / 2 - gap) for way, big, small in zip(side, base, block))
    return s3d.join(box("base", base, turn=turn), box("block", block, x, y, base[2] - sink, turn))


def edge_length(base=BASE, block=BLOCK, sink=0.0):
    """The length of the edges that stand out on a flush part less that of the block's foot, which a bevel
    fills: what the block hides of the rim, its foot has less of too, so the side does not matter."""
    return 4 * (sum(base) + block[2] - sink)


def chamfered(side, width, base=BASE, block=BLOCK, sink=0.0):
    """The volume a chamfer of every edge takes: width²/2 along an edge, and 2/3 width³ less at each
    of 12 corners — 10 where the block stands at a corner of the base."""
    return width ** 2 / 2 * edge_length(base, block, sink) - 2 / 3 * width ** 3 * (10 if all(side) else 12)


class Bevelled(unittest.TestCase):
    def cut(self, ob, verb, width, **how):
        """The volume `verb` takes off `ob`, which stays closed."""
        before = closed_volume(ob)[1]
        verb(ob, width, **how)
        closed, after = closed_volume(ob)
        self.assertTrue(closed)
        return before - after


class Flush(Bevelled):
    """As wide as asked, to the closed form, and without a warning."""

    def setUp(self):
        s3d.empty_scene()
        self.enterContext(warnings.catch_warnings())
        warnings.simplefilter("error", ClampedBevel)

    def test_a_chamfer_on_every_side_and_corner(self):
        for base, block, width in ((BASE, BLOCK, 1.3), ((40, 40, 30), (12, 12, 25), 1)):
            for side in SIDES + CORNERS:
                with self.subTest(base=base, side=side):
                    self.assertAlmostEqual(self.cut(part(side, base, block), s3d.chamfer, width),
                                           chamfered(side, width, base, block), places=2)

    def test_a_fillet_and_a_soften(self):
        for verb in (s3d.fillet, s3d.soften):
            for side in SIDES + CORNERS[:1]:
                with self.subTest(verb=verb.__name__, side=side):
                    want = (1 - math.pi / 4) * 1.7 ** 2 * edge_length()
                    self.assertAlmostEqual(self.cut(part(side), verb, 1.7), want, delta=0.05 * want)

    def test_the_rim_alone(self):
        """Beside a block lower than the chamfer is wide, too: a strip ends at its upright edges, shorter than that."""
        for side, hidden, corners in (((1, 0), BLOCK[1], 4), ((0, -1), BLOCK[0], 4), ((1, 1), BLOCK[0] + BLOCK[1], 3)):
            for high in (BLOCK[2], 0.5):
                with self.subTest(side=side, high=high):
                    rim = 2 * (BASE[0] + BASE[1]) - hidden
                    ob = part(side, block=(*BLOCK[:2], high))
                    self.assertAlmostEqual(self.cut(ob, s3d.chamfer, 1.3, edges="base.top"),
                                           1.3 ** 2 / 2 * rim - 1.3 ** 3 / 3 * corners, places=2)

    def test_a_block_sunk_in_a_little(self):
        """The overlap of the two sides is a strip of its own, no deeper than the block is sunk, and the
        clamp held the bevel to that."""
        for side in ((1, 0), (0, 1), (1, 1)):
            for sink in (0.2, 3):
                with self.subTest(side=side, sink=sink):
                    self.assertAlmostEqual(self.cut(part(side, sink=sink), s3d.chamfer, 1.3),
                                           chamfered(side, 1.3, sink=sink), places=2)

    def test_joined_the_other_way_round(self):
        for side in ((1, 0), (0, -1), (1, 1)):
            for sink in (0, 0.2):
                with self.subTest(side=side, sink=sink):
                    x, y = (way * (big - small) / 2 for way, big, small in zip(side, BASE, BLOCK))
                    ob = s3d.join(box("block", BLOCK, x, y, BASE[2] - sink), box("base", BASE))
                    self.assertAlmostEqual(self.cut(ob, s3d.chamfer, 1.3), chamfered(side, 1.3, sink=sink), places=2)

    def test_a_point_on_the_straight_seam(self):
        """A boolean may leave one where two sides cross by a rounding. Nearer the corner than the chamfer is wide,
        it is no end of the edge that the chamfer beside it slides along."""
        ob = part((0, 1))
        bm, at = self.on_the_side(ob)
        bmesh.utils.edge_split(bm.edges.get((at(-1, 0), at(1, 0))), at(-1, 0), 0.07)
        bm.to_mesh(ob.data)
        bm.free()
        self.assertAlmostEqual(self.cut(ob, s3d.chamfer, 1.3), chamfered((0, 1), 1.3), places=2)

    def test_an_overlap_divided_between_the_two_sides(self):
        """At an odd angle, rounding makes all or some of the overlap of a block sunk in the foot of its side."""
        for sink in (0.2, 3):
            for share in (0.01, 0.5, 0.99, 1):
                with self.subTest(sink=sink, share=share):
                    ob = part((0, 1), sink=sink)
                    bm, at = self.on_the_side(ob)
                    seam = bm.edges.get((at(-1, -sink), at(1, -sink)))
                    foot, base = sorted(seam.link_faces, key=lambda f: len(f.verts))
                    top, corner = at(-1, BLOCK[2] - sink), at(-1, 0)
                    side = next(f for f in corner.link_faces if top in f.verts and f.normal.y > 0.9)
                    if share < 1:
                        ends = [bmesh.utils.edge_split(bm.edges.get((at(-1, z), at(1, z))), at(-1, z), share)[1]
                                for z in (0, -sink)]
                        halves = foot, bmesh.utils.face_split(foot, *ends)[0]
                        foot, rest = sorted(halves, key=lambda f: corner not in f.verts)
                        bmesh.utils.face_join((base, rest))
                    bmesh.utils.face_join((side, foot))
                    bm.to_mesh(ob.data)
                    bm.free()
                    self.assertAlmostEqual(self.cut(ob, s3d.chamfer, 1.3), chamfered((0, 1), 1.3, sink=sink), places=2)

    def test_a_crumb_at_a_corner_of_the_overlap(self):
        """Far from the origin, rounding cuts one off as a face of its own."""
        for sink in (0.2, 3):
            for way in (-1, 1):
                for high, far in ((-sink, 0), (0, -sink)):
                    with self.subTest(sink=sink, way=way, high=high):
                        ob = part((0, 1), sink=sink)
                        bm, at = self.on_the_side(ob)
                        corner, down, along = at(way, high), at(way, far), at(-way, high)
                        overlap = next(f for f in bm.edges.get((corner, down)).link_faces if len(f.verts) == 4)
                        ends = [bmesh.utils.edge_split(bm.edges.get((corner, end)), corner, share)[1]
                                for end, share in ((down, 0.6), (along, 0.01))]
                        bmesh.utils.face_split(overlap, *ends)
                        bm.to_mesh(ob.data)
                        bm.free()
                        cut = self.cut(ob, s3d.chamfer, 1.3)
                        self.assertAlmostEqual(cut, chamfered((0, 1), 1.3, sink=sink), places=2)

    def test_many_blocks_on_one_rim(self):
        """All their strips lie beside one face."""
        n, (w, d, h), (x, y, z) = 60, (20.3, 600.0, 12.1), (6.4, 4.7, 8.3)
        ob = s3d.join(box("base", (w, d, h)), [box("block", (x, y, z), (w - x) / 2, 10 * i + 5 - d / 2, h - 0.2)
                                               for i in range(n)])
        self.assertAlmostEqual(self.cut(ob, s3d.chamfer, 0.7) / (
            0.7 ** 2 / 2 * 4 * (w + d + h + n * (z - 0.2)) - 2 / 3 * 0.7 ** 3 * (8 + 4 * n)), 1, places=4)

    def on_the_side(self, ob):
        """The bmesh of a part whose block stands at the side +Y, and a function to its points there: at the left
        or the right edge of the block (-1, 1), so high above the rim."""
        bm = bmesh.new()
        bm.from_mesh(ob.data)

        def at(way, high):
            spot = Vector((way * BLOCK[0] / 2, BASE[1] / 2, BASE[2] + high))
            return next(v for v in bm.verts if (v.co - spot).length < 1e-3)
        return bm, at

    def test_a_part_turned_by_an_odd_angle(self):
        """It loses what it loses straight. The rounding is the machine's, and may leave a hair of a strip that
        holds one of these parts: not two."""
        warnings.simplefilter("ignore", ClampedBevel)
        missed = []
        for side in ((1, 0), (0, 1), (1, 1)):
            for sink in (0, 0.2, 3):
                straight = self.cut(part(side, sink=sink), s3d.soften, 1.3)
                self.assertGreater(straight, 0.95 * (1 - math.pi / 4) * 1.3 ** 2 * edge_length(sink=sink))
                for turn in (17, 47):
                    got = self.cut(part(side, sink=sink, turn=turn), s3d.soften, 1.3)
                    if abs(got - straight) > 0.1:
                        missed.append((side, sink, turn, got, straight))
        self.assertLess(len(missed), 2, missed)

    def test_a_block_sunk_in_at_a_corner(self):
        """The edge of that corner runs on past the strips of both sides, whichever of its edges are chosen."""
        for edges in ("base.side base.top", "base.top block.side"):
            with self.subTest(edges=edges):
                stands, sunk = (self.cut(part((1, 1), block=(*BLOCK[:2], BLOCK[2] + sink), sink=sink), s3d.chamfer, 1.3,
                                         edges=edges) for sink in (0, 0.2))
                self.assertAlmostEqual(sunk, stands, places=2)

    def test_the_block_alone_at_a_corner(self):
        """Its edge at the corner of the base runs on in the base's own, which stays sharp."""
        for sink in (0, 0.2):
            with self.subTest(sink=sink):
                ob = part((1, 1), sink=sink)
                got = self.cut(ob, s3d.chamfer, 1.3, edges="block.side")
                self.assertAlmostEqual(got, 1.3 ** 2 / 2 * 4 * (BLOCK[2] - sink), delta=1)
                self.assertEqual(self.twisted(ob, 1.3), 0)

    def test_a_radius_that_fits_is_not_refused_in_metres(self):
        """There the same fault left the solid open, and the verb said that the radius does not fit."""
        self.addCleanup(s3d.empty_scene)      # back to millimetres
        s3d.units("m")
        base, block = (4.37, 3.83, 2.19), (1.24, 0.97, 1.73)
        want = (1 - math.pi / 4) * 0.13 ** 2 * edge_length(base, block)
        self.assertAlmostEqual(self.cut(part((1, 0), base, block), s3d.fillet, 0.13), want, delta=0.05 * want)

    def test_both_parts_keep_the_names_of_their_faces(self):
        """The flush side stays two faces, the block's above the base's: their seam comes down with the rim."""
        for side in SIDES:
            for sink in (0, 0.2):
                with self.subTest(side=side, sink=sink):
                    ob = part(side, sink=sink)
                    s3d.chamfer(ob, 1.3)
                    for name in ("base.top", "base.bottom", "base.side", "block.top", "block.side", "chamfer"):
                        self.assertGreater(faces(ob, name), 0, name)
                    self.assertAlmostEqual(ob.face("block.top").origin.z, BASE[2] + BLOCK[2] - sink, places=3)
                    base, block = self.heights(ob, "base.side", side), self.heights(ob, "block.side", side)
                    for z, want in ((min(base), 1.3), (max(base), BASE[2] - 1.3), (min(block), BASE[2] - 1.3),
                                    (max(block), BASE[2] + BLOCK[2] - sink - 1.3)):
                        self.assertAlmostEqual(z, want, places=3)

    def heights(self, ob, name, side):
        """The heights of the corners of the faces named `name` that look the way of `side`."""
        me = ob.data
        return [me.vertices[i].co.z for p, named in zip(me.polygons, me.attributes["s3d_face:" + name].data)
                if named.value and p.normal.dot(Vector((*side, 0))) > 0.999 for i in p.vertices]

    def test_a_strip_with_a_name_of_its_own_stays(self):
        """A key let into the base below the block, flush with both: the chamfer is no wider than it is deep."""
        x, z = (BASE[0] - BLOCK[0]) / 2, BASE[2] - 0.6
        base = s3d.cut(box("base", BASE), box("notch", (*BLOCK[:2], 5), x, z=z))
        ob = s3d.join(base, box("key", (*BLOCK[:2], 0.6), x, z=z), box("block", BLOCK, x, z=BASE[2]))
        self.assertGreater(self.cut(ob, s3d.chamfer, 1.3, edges="base.top"), 25)
        self.assertEqual(faces(ob, "key.side"), 1)

    def test_no_face_is_twisted_for_a_wider_bevel(self):
        """The rim and the foot of the block, but not its upright edges: where the seam is in line with the rim
        but for its rounding, Blender takes the way of a strip from that rounding."""
        warnings.simplefilter("ignore", ClampedBevel)
        for turn in (17, 31, 63):
            for side in ((1, 0), (0, -1), (1, 1)):
                with self.subTest(turn=turn, side=side):
                    ob = part(side, turn=turn)
                    clamped = edit._bevel_once(ob, "base.top block.bottom", 1.3, 1, "chamfer", False)[0]
                    self.cut(ob, s3d.chamfer, 1.3, edges="base.top block.bottom")
                    self.assertLessEqual(self.twisted(ob, 1.3), edit._bent(*clamped, 1.3))

    def twisted(self, ob, width):
        """How many faces that the chamfer did not make are no longer flat."""
        me, made = ob.data, ob.data.attributes.get("s3d_face:chamfer")
        return sum(1 for p in me.polygons if (made is None or not made.data[p.index].value) and
                   max(abs((me.vertices[i].co - p.center).dot(p.normal)) for i in p.vertices) > 0.1 * width)


class NextToNothing(Bevelled):
    """A ledge 0.05 wide is left beside the block, and both of its edges are bevelled: 0.025 each."""

    SAYS = " comes out next to nothing, about 0.025 wide: there is no room for more at (21.8, "

    def setUp(self):
        s3d.empty_scene()
        environ = mock.patch.dict(os.environ)     # put back as it was, SAND3D_STRICT included
        environ.start()
        self.addCleanup(environ.stop)
        os.environ.pop("SAND3D_STRICT", None)

    def test_it_warns(self):
        for verb, edges in ((s3d.chamfer, "all"), (s3d.fillet, "all"), (s3d.soften, "sharp")):
            with self.subTest(verb=verb.__name__):
                with self.assertWarns(ClampedBevel) as caught:
                    got = self.cut(part((1, 0), gap=0.05), verb, 1.3)
                self.assertLess(abs(got), 1)
                self.assertIn(f"{verb.__name__}: 1.3 on the edges '{edges}' of 'base'{self.SAYS}", str(caught.warning))

    def test_it_says_where_in_the_scene(self):
        ob = s3d.at(part((1, 0), gap=0.05), x=100, z=7)
        with self.assertWarnsRegex(ClampedBevel, r"at \(121\.8, \S+, 28\.9\)$"):
            s3d.chamfer(ob, 1.3)

    def test_the_warning_points_at_the_program_line(self):
        lines, ob = [], part((1, 0), gap=0.05)
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            lines.append(sys._getframe().f_lineno + 1)
            s3d.chamfer(ob, 1.3)
        self.assertEqual([(w.category, w.filename, w.lineno) for w in seen],
                         [(ClampedBevel, __file__, n) for n in lines])

    def test_strict_raises_and_leaves_the_part_as_it_was(self):
        def state(ob):
            return [tuple(v.co) for v in ob.data.vertices], [tuple(p.vertices) for p in ob.data.polygons]
        ob = part((1, 0), gap=0.05)
        before = state(ob)
        for verb in (s3d.chamfer, s3d.fillet, s3d.soften):
            with self.subTest(verb=verb.__name__):
                with strict(), self.assertRaisesRegex(ValueError, f"^{verb.__name__}: 1.3 .* next to nothing"):
                    verb(ob, 1.3)
                with mock.patch.dict(os.environ, {"SAND3D_STRICT": "1"}), self.assertRaisesRegex(ValueError, "nothing"):
                    verb(ob, 1.3)
                self.assertEqual(state(ob), before)

    def test_a_part_that_a_wider_bevel_would_open_raises_no_error(self):
        """21.9 + 1.3 is rounded, the block stands a hair off the plate, and the join leaves the part open there: a
        wider chamfer would open it further."""
        x, z = (BASE[0] - BLOCK[0]) / 2, BASE[2]
        ob = s3d.join(box("base", BASE), box("plate", (*BLOCK[:2], 1.3), x, z=z), box("block", BLOCK, x, z=z + 1.3))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ClampedBevel)
            s3d.chamfer(ob, 1.3)

    def test_a_bevel_clamped_to_half_does_not_warn(self):
        """A plate 5 thick has room for 2.5 on each side: narrower than asked, but a chamfer."""
        with warnings.catch_warnings(), strict():
            warnings.simplefilter("error", ClampedBevel)
            got = self.cut(s3d.box("plate", 40, 30, 5), s3d.chamfer, 4, edges="top bottom")
        self.assertAlmostEqual(got, 2.5 ** 2 / 2 * 280 - 2.5 ** 3 / 3 * 8, places=2)


class Contract(unittest.TestCase):
    def test_the_warning_is_documented(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("docs/api.md", "site/api.md", "site/api.html"):
            with self.subTest(name=name):
                self.assertIn("sand3d.edit.ClampedBevel", (root / name).read_text(encoding="utf-8"))
        for verb in (s3d.fillet, s3d.chamfer, s3d.soften):
            self.assertIn("sand3d.edit.ClampedBevel", verb.__doc__)


if __name__ == "__main__":
    unittest.main()
