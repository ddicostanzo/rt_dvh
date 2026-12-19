"""Criteria 1-3 as written after round 3, final rules (ref4), literal inputs; plus questions 3 and 6."""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref4  # noqa: E402
import ref3 as R  # noqa: E402
from rt_dvh.compute import _count_duplicates  # noqa: E402

MIS = []


def P(xy, z=0.0):
    xy = np.asarray(xy, float)
    return np.column_stack([xy, np.full(len(xy), z)])


def sq(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def rot(p, ang):
    Rm = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return np.asarray(p, float) @ Rm.T


def run(label, polys, tol, expect=None, idx=None):
    c, info = ref4.check_plane([P(p) for p in polys], tol)
    got = c if idx is None else c[idx]
    bad = expect is not None and got != expect
    if bad:
        MIS.append(label)
    flag = "   <-- MISMATCH (spec %s)" % (expect,) if bad else ""
    print(f"{label:62s} {c} self={info.get('self')} near={info.get('near')} ov={info.get('overlap')}{flag}")
    return c


DEF = 0.05
S = sq(0, 0, 20, 20)
t16 = 0.0625
print("== criterion 1 (near)")
run("shift (1/32,1/32) tol 1/16", [S, S + 1 / 32], t16, 1, 0)
run("extra vertex (10,0) on an edge, tol 1/16", [S, np.array([[0, 0], [10, 0], [20, 0], [20, 20], [0, 20]], float)],
    t16, 1, 0)
rng = np.random.default_rng(0)
NOISY = np.roll((S + rng.uniform(-0.01, 0.01, S.shape))[::-1], 2, axis=0)
run("reversed rotated noisy copy (seed 0), tol .05", [S, NOISY], 0.05, 1, 0)
pt = np.array([[1.0, 1.0]] * 3)
run("two point contours 0.03 apart along x, tol .05", [pt, pt + [0.03, 0]], 0.05, 1, 0)
run("shift along x exactly 1/16, tol 1/16", [S, S + [0.0625, 0]], t16, 1, 0)
run("plane_tol 0, shift (1e-9, 1e-9)", [S, S + 1e-9], 0.0, 1, 0)
rng1 = np.random.default_rng(1)
N1, N2 = S + rng1.uniform(-0.01, 0.01, S.shape), S + rng1.uniform(-0.01, 0.01, S.shape)
run("original + two noisy copies (seed 1), tol .05", [S, N1, N2], 0.05, 2, 0)
A, B, C = S, S + 0.03, S + 0.06
for perm in itertools.permutations(range(3)):
    run("chain A,B,C (0.03,0.03) perm %s" % (perm,), [[A, B, C][k] for k in perm], 0.05, (2, 0, 0))
run("shift along x 0.125, tol 1/16", [S, S + [0.125, 0]], t16, 0, 0)
run("shift (0.04, 0), tol 0.03", [S, S + [0.04, 0]], 0.03, 0, 0)
print("   different planes:", ref4.check_planes([[P(S, 0.0)], [P(S + 1 / 32, 3.0)]], t16))
run("square vs bowtie on its 4 vertices, tol 1/16", [S, S[[0, 2, 1, 3]]], t16, 0, 0)
run("exact duplicates", [S, S], t16, 0, 0)
print("   _count_duplicates exact:", _count_duplicates([[P(S), P(S)]]))
run("shift (0.04, 0.04) default -> near 0 (overlap 1)", [S, S + 0.04], DEF, (0, 0, 1))

print("== criterion 2 (self), default tol")
s4 = sq(0, 0, 4, 4)
s4c = np.vstack([s4, s4[:1]])
PENT = np.array([(0, 5), (3, -4), (-5, 2), (5, 2), (-3, -4)], float)
CONVEX = np.array([(0, 0), (4, 0), (6, 3), (4, 6), (0, 6), (-2, 3)], float)
STAR10 = np.column_stack([np.where(np.arange(10) % 2 == 0, 4.0, 2.0) * np.cos(np.pi * np.arange(10) / 5),
                          np.where(np.arange(10) % 2 == 0, 4.0, 2.0) * np.sin(np.pi * np.arange(10) / 5)])
KEY = np.array([(0, 5), (0, 0), (10, 0), (10, 10), (0, 10), (0, 5), (3, 5), (3, 7), (7, 7), (7, 3), (3, 3), (3, 5)], float)
KEY2 = np.array([(0, 5), (0, 0), (10, 0), (10, 10), (0, 10), (0, 5), (1, 5), (3, 5), (3, 7), (7, 7), (7, 3), (3, 3),
                 (3, 5), (2, 5)], float)
TT = np.array([(0, 0), (10, 0), (10, 1), (1, 1), (1, 9), (8, 9), (8, 1), (9, 9), (10, 10), (0, 10)], float)
F8 = np.array([(0, 0), (2, 0), (1, 1), (2, 2), (0, 2), (1, 1)], float)
CURL = np.array([(0, 0), (10, 0), (10, 10), (4, 10), (4, 7), (6, 7), (6, 9), (2, 9), (0, 10)], float)
CURL903 = CURL.copy()
CURL903[3] = (4, 9.03)
th = 2 * np.pi * np.arange(2000) / 2000
LIM = np.column_stack([(5 + 10 * np.cos(th)) * np.cos(th), (5 + 10 * np.cos(th)) * np.sin(th)])
ones = {
    "vstack([sq, sq])": np.vstack([s4, s4]),
    "vstack closed copies": np.vstack([s4c, s4c]),
    "triple pass": np.vstack([s4, s4, s4]),
    "vstack([sqc, sqc[::-1]])": np.vstack([s4c, s4c[::-1]]),
    "bowtie": np.array([(0, 0), (2, 2), (2, 0), (0, 2)], float),
    "bowtie through centre vertex": np.array([(0, 0), (1, 1), (2, 2), (2, 0), (1, 1), (0, 2)], float),
    "pentagram (0,5),(3,-4),(-5,2),(5,2),(-3,-4)": PENT,
    "curl": CURL,
    "curl (4,9.03)": CURL903,
    "limacon 2000": LIM,
}
for nm, x in ones.items():
    run(nm, [x], DEF, 1, 1)
zeros = {
    "square": s4, "convex hexagon": CONVEX,
    "L": np.array([(0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4)], float),
    "concave 10-star r 4/2": STAR10, "figure-8 pinched": F8,
    "triangle": np.array([(0, 0), (3, 0), (0, 3)], float),
    "[A,B,A,B]": np.array([(0, 0), (4, 0), (0, 0), (4, 0)], float),
    "spike": np.array([(0, 0), (4, 0), (4, 4), (4, 0)], float),
    "open vstack([sq, sq[::-1]])": np.vstack([s4, s4[::-1]]),
    "spike star": np.array([(0, 0), (4, 0), (0, 0), (0, 4), (0, 0), (4, 0)], float),
    "golden sliver": np.array([(-5, 0), (5, 0), (5, 0), (-5, 0)], float),
}
for nm, x in zeros.items():
    run(nm, [x], DEF, 0, 1)
for nm, x in (("keyhole", KEY), ("keyhole subdivided", KEY2), ("T touch", TT)):
    for an in (0.0, 0.37, 1.0, 2.2):
        run(f"{nm} rot {an}", [rot(x, an)], DEF, 0, 1)
for nm, x in (("keyhole", KEY), ("keyhole subdivided", KEY2), ("T touch", TT), ("figure-8", F8)):
    for an in (0.37, 1.0, 2.2):
        run(f"{nm} rot {an} + (12.3,-45.6) rounded 0.01", [np.round(rot(x, an) + [12.3, -45.6], 2)], DEF, 0, 1)
bw = ones["bowtie"]
run("two exact bowties", [bw, bw], DEF, (0, 2, 0))

print("== criterion 3 (overlap), default tol")
q = lambda x, y: sq(x, y, x + 10, y + 10)  # noqa: E731
run("10x10 offset (5,3)", [q(0, 0), q(5, 3)], DEF, 1, 2)
run("[0,10]^2 vs [5,15]x[0,10]", [q(0, 0), q(5, 0)], DEF, 1, 2)
run("20x20 vs shift x 0.5", [S, S + [0.5, 0]], DEF, 1, 2)
run("hole crossing outer: [0,10]^2, [8,12]x[3,6]", [q(0, 0), sq(8, 3, 12, 6)], DEF, 1, 2)
run("triangle (5,0),(10,5),(15,-5)", [q(0, 0), np.array([(5, 0), (10, 5), (15, -5)], float)], DEF, 1, 2)
run("L-shapes", [np.array([(0, 0), (3, 0), (3, 1), (1, 1), (1, 2), (0, 2)], float),
                 np.array([(1, 2), (2, 2), (2, 1), (3, 1), (3, 0), (1, 0)], float)], DEF, 1, 2)
run("three: [0,10]^2, [5,15]x[3,13], [2,12]x[6,16]", [q(0, 0), q(5, 3), q(2, 6)], DEF, 3, 2)
run("hole inside: [0,10]^2, [3,6]^2", [q(0, 0), sq(3, 3, 6, 6)], DEF, 0, 2)
run("island in hole: [0,10]^2, [2,8]^2, [4,6]^2", [q(0, 0), sq(2, 2, 8, 8), sq(4, 4, 6, 6)], DEF, 0, 2)
run("disjoint: [0,10]^2, [20,30]x[0,10]", [q(0, 0), q(20, 0)], DEF, 0, 2)
run("sharing an edge [10,20]x[0,10]", [q(0, 0), q(10, 0)], DEF, 0, 2)
run("touching at a corner [10,20]^2", [q(0, 0), q(10, 10)], DEF, 0, 2)
run("near-dup pair (0.03,0.03)", [S, S + 0.03], DEF, 0, 2)
run("exact duplicate", [S, S], DEF, 0, 2)
for an in (0.0, 0.37, 1.0, 2.2):
    run(f"hole touching along edge [0,4]x[3,6] rot {an}", [rot(q(0, 0), an), rot(sq(0, 3, 4, 6), an)], DEF, 0, 2)
    run(f"outer/hole/island corner [0,6]^2,[0,3]^2 rot {an}",
        [rot(q(0, 0), an), rot(sq(0, 0, 6, 6), an), rot(sq(0, 0, 3, 3), an)], DEF, 0, 2)
    run(f"sharing part of edge [10,20]x[4,14] rot {an}", [rot(q(0, 0), an), rot(q(10, 4), an)], DEF, 0, 2)
run("exact A,A + B (5,3)", [q(0, 0), q(0, 0), q(5, 3)], DEF, (0, 0, 2))
run("20x20 vs (0.04,0.04)", [S, S + 0.04], DEF, 1, 2)
print("MISMATCHES:", MIS)

print("== Q6: which rules fire on each criterion-2 count-1 case")
for nm, x in ones.items():
    print(f"  {nm:46s} {sorted(ref4.rules(R.norm(P(x))))}")

print("== Q3a: second pass shifted by noise")
for sh in ([0.01, 0], [0.03, 0], [0.06, 0], [0.2, 0], [0, 0.01], [0, 0.03], [0, 0.06], [0, 0.2]):
    x = np.vstack([s4, s4 + sh])
    print(f"  vstack([sq, sq + {sh}]) rules={sorted(ref4.rules(R.norm(P(x))))}")
print("== Q3b: curl variants")
for yv in (10.0, 9.03, 9.025, 9.02, 9.015, 9.01):
    c = CURL.copy()
    c[3] = (4, yv)
    print(f"  curl with (4,{yv}) rules={sorted(ref4.rules(R.norm(P(c))))}")
print("== Q3c: keyhole direction")
KEY_SAME = np.array([(0, 5), (0, 0), (10, 0), (10, 10), (0, 10), (0, 5), (3, 5), (3, 3), (7, 3), (7, 7), (3, 7), (3, 5)],
                    float)
for nm, x in (("KEY (outer CCW, hole CW: opposite)", KEY), ("KEY2 (opposite, subdivided)", KEY2),
              ("KEY reversed (outer CW, hole CCW)", KEY[::-1]),
              ("KEY_SAME (outer CCW, hole CCW: same)", KEY_SAME)):
    print(f"  {nm:40s} rules={sorted(ref4.rules(R.norm(P(x))))}")
