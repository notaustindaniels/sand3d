"""Parts joined, or taken out, in one call where they touch across a gap of float noise.

A plate's top is at one sum of sizes and the foot of the block it carries at another: the two
round a step or two of single precision apart. The parts are one solid all the same.
"""
import math
import os
import random
import subprocess
import sys
import unittest
from pathlib import Path

import bpy  # noqa: F401 — before bmesh, which bpy provides

import sand3d as s3d
from test_regressions import shells
from test_solids import closed_volume, edges, faces

#: (base, plate, height of the block): the block as wide as the plate, the join was open.
STACKS = [((87.1, 61.7, 14.4), (17.2, 8.5, 5.2), 29.5),
          ((81.5, 43.9, 4.4), (21.8, 12.7, 10.9), 33.6),
          ((93.0, 44.0, 12.4), (36.2, 28.8, 2.7), 38.7),
          ((72.0, 50.9, 18.3), (26.5, 16.4, 9.4), 13.4)]
#: The arguments of `leaning`: these were open too.
MASTS = [((78.3, 63.3, 18.1), (20.3, 16.5), (33.6, 15.6), (-2.3, -1.7, 3.8), (-0.14, 0.16, 0.9)),
         ((114.7, 79.2, 23.7), (10.7, 21.5), (35.2, 12.2), (0.3, -2.3, 4.1), (0.18, 0.11, 0.9))]


def stack(base, plate, block, order=(0, 1, 2), x=0, z=0, gap=0):
    """A plate on a base and a block on the plate, `gap` above it, joined in the order given."""
    parts = [s3d.at(s3d.box("base", *base), x=x, z=z),
             s3d.at(s3d.box("plate", *plate), x=x, z=z + base[2]),
             s3d.at(s3d.box("block", *block), x=x, z=z + base[2] + plate[2] + gap)]
    return s3d.join(*(parts[k] for k in order))


def leaning(base, section, lengths, foot, axis):
    """A mast leaning in a base, in pieces of these lengths: they meet on a slanted plane."""
    foot, z, pieces = s3d.Frame(foot, axis), 0, []
    for k, length in enumerate(lengths):
        pieces.append(s3d.at(s3d.box(f"piece{k}", *section, length), z=z, on=foot))
        z += length
    return s3d.join(s3d.box("base", *base), *pieces)


class Touching(unittest.TestCase):

    def setUp(self):
        s3d.empty_scene()

    def one_solid(self, ob, *sizes, delta=1e-6):
        """`ob` is closed and in one piece, as big as the boxes of these sizes together."""
        closed, volume = closed_volume(ob)
        self.assertTrue(closed)
        self.assertEqual(shells(ob), 1)
        if sizes:
            self.assertAlmostEqual(volume / sum(map(math.prod, sizes)), 1, delta=delta)

    def test_a_block_on_a_plate(self):
        """As wide as the plate the join was open, with a wall across it; narrower or wider, in two pieces."""
        for base, plate, height in STACKS:
            for width in (1, 0.6, 1.3):
                block = (round(plate[0] * width, 1), round(plate[1] * width, 1), height)
                with self.subTest(base=base, plate=plate, block=block):
                    self.one_solid(stack(base, plate, block), base, plate, block)

    def test_random_stacks(self):
        """Whatever the sizes, and whichever part is the target."""
        r = random.Random("stacks")

        def size(low, high):
            return round(r.uniform(low, high), 1)

        for _ in range(24):
            base, plate = (size(60, 120), size(40, 80), size(3, 20)), (size(8, 40), size(8, 30), size(2, 12))
            block, order = (*plate[:2], size(5, 40)), r.sample(range(3), 3)
            with self.subTest(base=base, plate=plate, block=block, order=order):
                self.one_solid(stack(base, plate, block, order), base, plate, block)

    def test_the_names_are_those_of_sizes_that_add_up(self):
        """The faces and edges of all three parts are found as on a stack whose heights are whole."""
        names = [f"{part}.{cap}" for part in ("base", "plate", "block") for cap in ("bottom", "side", "top")]
        for block in ((17.2, 8.5), (10.3, 5.1)):
            found = []
            for a, b, c in ((14, 5, 29), (14.4, 5.2, 29.5)):
                ob = stack((87.1, 61.7, a), (17.2, 8.5, b), (*block, c))
                found.append({name: (faces(ob, name), edges(ob, name)) for name in [*names, "plate", "block", "cut"]})
            with self.subTest(block=block):
                self.assertEqual(*found)
                self.assertAlmostEqual(ob.face("base.top").origin.z, 14.4, places=4)
                self.assertAlmostEqual(ob.face("block.top").origin.z, 49.1, places=4)
                self.assertAlmostEqual(abs(ob.face("plate.side").origin.y), 4.25, places=4)
                self.assertAlmostEqual(abs(ob.face("block.side").origin.y), block[1] / 2, places=4)

    def test_a_bevel_after_the_join(self):
        base, plate, height = STACKS[0]
        ob = stack(base, plate, (*plate[:2], height))
        before = closed_volume(ob)[1]
        s3d.fillet(ob, 1.5, edges="block.top")
        self.one_solid(ob)
        self.assertLess(closed_volume(ob)[1], before)
        s3d.chamfer(ob, 0.8, edges="plate")
        self.one_solid(ob)

    def test_side_by_side(self):
        for base, x, depth, height, widths in (((142.7, 59.0, 5.8), -43.3, 29.9, 21.5, (5.8, 9.1, 9.8)),
                                               ((151.5, 74.4, 17.1), -28.4, 16.4, 6.9, (6.8, 9.6, 24.1))):
            parts = []
            for k, width in enumerate(widths):
                parts.append(s3d.at(s3d.box(f"part{k}", width, depth, height), x=x + width / 2, z=base[2]))
                x += width
            with self.subTest(base=base):
                self.one_solid(s3d.join(s3d.box("base", *base), *parts), base,
                               *((width, depth, height) for width in widths))

    def test_a_beam_on_two_posts(self):
        """One post is in two pieces: the beam meets two tops, each a sum of its own."""
        for base, side, low, high, beam in (((115.0, 59.6, 5.9), 4.7, 5.5, 27.8, 6.1),
                                            ((147.3, 70.2, 17.1), 7.0, 3.3, 5.7, 7.8)):
            post, pad, pier = (side, side, round(low + high, 1)), (side, side, low), (side, side, high)
            beam, z = (60 + side, side, beam), base[2]
            ob = s3d.join(s3d.box("base", *base), s3d.at(s3d.box("post", *post), x=-30, z=z),
                          s3d.at(s3d.box("pad", *pad), x=30, z=z), s3d.at(s3d.box("pier", *pier), x=30, z=z + low),
                          s3d.at(s3d.box("beam", *beam), z=z + low + high))
            with self.subTest(base=base):
                self.one_solid(ob, base, post, pad, pier, beam)

    def test_far_from_the_origin(self):
        """Two metres up, a step of single precision is twelve times `WELD`."""
        for base, plate, height, x, z in (((97.0, 40.1, 7.3), (37.3, 23.3, 2.4), 37.5, 303.7, 2000.7),
                                          ((74.7, 73.2, 8.5), (16.5, 10.1, 3.4), 34.4, 302.9, 2008.0)):
            block = (*plate[:2], height)
            with self.subTest(base=base):
                self.one_solid(stack(base, plate, block, x=x, z=z), base, plate, block, delta=1e-4)

    def test_a_mast_in_two_lengths(self):
        """On a slanted plane no coordinate is shared: the weld closes the gap, and leaves no wall."""
        for base, section, lengths, foot, axis in MASTS:
            ob, whole = (leaning(base, section, each, foot, axis) for each in (lengths, [sum(lengths)]))
            with self.subTest(base=base):
                self.one_solid(ob)
                self.assertAlmostEqual(closed_volume(ob)[1] / closed_volume(whole)[1], 1, delta=1e-6)

    def test_parts_merged_before_the_join(self):
        """The gap is inside one operand."""
        base, plate, block = (94.2, 49.7, 11.4), (31.0, 12.6, 8.7), (31.0, 12.6, 21.9)
        pair = s3d.merge(s3d.at(s3d.box("plate", *plate), z=base[2]),
                         s3d.at(s3d.box("block", *block), z=base[2] + plate[2]))
        self.one_solid(s3d.join(s3d.box("base", *base), pair), base, plate, block)

    def test_two_tools_one_on_the_other(self):
        """No film is left between them: the cut makes one hollow."""
        for body, z, low, high in (((64.1, 79.6, 53.3), 3.9, (25.7, 25.2, 11.9), (25.7, 25.2, 20.7)),
                                   ((77.3, 69.8, 55.3), 4.7, (14.3, 15.4, 8.9), (14.3, 15.4, 8.4))):
            ob = s3d.cut(s3d.box("body", *body), s3d.at(s3d.box("low", *low), z=z),
                         s3d.at(s3d.box("high", *high), z=z + low[2]))
            closed, volume = closed_volume(ob)
            with self.subTest(body=body):
                self.assertTrue(closed)
                self.assertEqual(shells(ob), 2)
                self.assertAlmostEqual(volume / (math.prod(body) - math.prod(low) - math.prod(high)), 1, delta=1e-6)

    def test_a_clearance_is_kept(self):
        """A micrometre is no noise, whatever the unit: the block stays off the plate."""
        self.addCleanup(s3d.units, "mm")
        self.addCleanup(s3d.empty_scene)
        for unit, mm in (("mm", 1), ("cm", 0.1), ("m", 0.001)):
            s3d.empty_scene()
            s3d.units(unit)
            base, plate, height = STACKS[0]
            base, plate, block = ([size * mm for size in part] for part in (base, plate, (*plate[:2], height)))
            with self.subTest(unit=unit):
                ob = stack(base, plate, block, gap=0.001 * mm)
                self.assertTrue(closed_volume(ob)[0])
                self.assertEqual(shells(ob), 2)

    def test_two_fresh_processes_agree(self):
        root = Path(s3d.__file__).resolve().parents[2]
        code = ("import os, sys\n"
                "sys.path.insert(0, 'tests')\n"
                "import sand3d as s3d\n"
                "from harness import digest\n"
                "from test_touching import MASTS, STACKS, leaning, stack\n"
                "base, plate, height = STACKS[0]\n"
                "for build, args in ((stack, (base, plate, (*plate[:2], height))), (leaning, MASTS[0])):\n"
                "    s3d.empty_scene()\n"
                "    build(*args)\n"
                "    print(digest(), flush=True)\n"
                "os._exit(0)\n")
        runs = [subprocess.run([sys.executable, "-c", code], cwd=root,
                               env={**os.environ, "PYTHONPATH": str(root / "src"), "PYTHONHASHSEED": seed},
                               capture_output=True, text=True, check=True, timeout=120).stdout.split()
                for seed in ("11", "37")]
        self.assertEqual(len(runs[0]), 2)
        self.assertEqual(*runs)


if __name__ == "__main__":
    unittest.main()
