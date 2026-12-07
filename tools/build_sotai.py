#!/usr/bin/env python3
"""Procedural generator for the 5-heads-tall "sotai" (base body) model.

All shape tables below are written in *reference pixels*: the coordinates
measured on the orthographic reference sheet (front / side / back views).

    x   : distance from the body centre line, + = character's left
    ypx : image row (grows downward), floor = FLOOR_YPX, top of head = 165
    z   : depth, + = character's front

Internally the mesh is built in "px space, Y up" and converted to metres on
export (glTF convention: +Y up, +Z front, 1 unit = 1 m).

Outputs (see main()):
    models/sotai5.glb          rigged + textured model, every shape parameter as a shape key
    models/sotai5.obj/.mtl     static mesh
    models/sotai5_base.png     base colour texture (lit colours)
    models/sotai5_shade.png    shade colour texture (for 2-tone toon shading)
    models/<name>.glb          a reshaped character: --preset FILE / --set KEY=VALUE
                               (parameters and fields live in shape_params.py)
"""
import argparse
import base64
import hashlib
import io
import json
import math
import os
import struct
import sys
from math import cos, pi, sin

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import shape_params as SP

# --------------------------------------------------------------------------
# reference space
# --------------------------------------------------------------------------
FLOOR_YPX = 903.0
HEAD_TOP_YPX = 165.0
HEIGHT_M = 1.50
SCALE = HEIGHT_M / (FLOOR_YPX - HEAD_TOP_YPX)      # metres per reference pixel


def P(x, ypx, z):
    """reference coords -> px-space, Y up"""
    return np.array([float(x), FLOOR_YPX - float(ypx), float(z)])


def sgnpow(t, e):
    return math.copysign(abs(t) ** e, t)


def smoothstep(a, b, x):
    if a == b:
        return 1.0 if x >= b else 0.0
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


# --------------------------------------------------------------------------
# mesh container
# --------------------------------------------------------------------------
class Mesh:
    def __init__(self):
        self.pos = []      # np.array(3) px-space
        self.label = []    # skinning label per vertex (tuple)
        self.aux = []      # optional dict per vertex (data for the shape parameters)
        self.faces = []    # list of vertex-index lists (3 or 4)
        self.ftag = []     # paint tag per face
        self.fuv = []      # per face: list of (u, v) chart-local coords per corner
        self.fchart = []   # chart id per face
        self.nchart = 0
        self.chart_names = []

    # -- vertices / faces
    def v(self, p, label, aux=None):
        self.pos.append(np.asarray(p, float))
        self.label.append(label)
        self.aux.append(aux)
        return len(self.pos) - 1

    def ring(self, pts, label, aux=None):
        return [self.v(p, label, aux) for p in pts]

    def face(self, idx, tag, uv, chart):
        self.faces.append(list(idx))
        self.ftag.append(tag)
        self.fuv.append([tuple(map(float, t)) for t in uv])
        self.fchart.append(chart)

    def new_chart(self, name):
        self.chart_names.append(name)
        self.nchart += 1
        return self.nchart - 1

    # -- tube: rows of equal vertex count, unrolled to a true-scale chart
    def tube(self, rows, tag, name, seam=0, skip=(), tags=None):
        """rows: list of vertex-id rings (same length N, closed).
        Quads are made between consecutive rows.  `skip` holds (row, seg)
        pairs to leave open.  `tags` may override the tag per row interval."""
        chart = self.new_chart(name)
        n = len(rows[0])
        pos = self.pos
        vv = [0.0]
        for i in range(1, len(rows)):
            d = np.mean([np.linalg.norm(pos[rows[i][k]] - pos[rows[i - 1][k]]) for k in range(n)])
            vv.append(vv[-1] + max(d, 1e-3))
        uu = []
        for i, row in enumerate(rows):
            acc = [0.0]
            for c in range(n):
                a = row[(seam + c) % n]
                b = row[(seam + c + 1) % n]
                acc.append(acc[-1] + np.linalg.norm(pos[a] - pos[b]))
            half = acc[-1] / 2
            uu.append([t - half for t in acc])
        for i in range(len(rows) - 1):
            t = tags[i] if tags else tag
            for k in range(n):
                if (i, k) in skip:
                    continue
                c = (k - seam) % n
                k1 = (k + 1) % n
                idx = [rows[i][k], rows[i][k1], rows[i + 1][k1], rows[i + 1][k]]
                uv = [(uu[i][c], vv[i]), (uu[i][c + 1], vv[i]),
                      (uu[i + 1][c + 1], vv[i + 1]), (uu[i + 1][c], vv[i + 1])]
                # drop degenerate corners (rows may share vertices)
                keep = [j for j in range(4) if idx[j] != idx[(j + 1) % 4]]
                if len(keep) < 3:
                    continue
                self.face([idx[j] for j in keep], t, [uv[j] for j in keep], chart)
        return chart

    # -- disk: fan around a pole followed by rings, polar (equidistant) chart
    def disk(self, pole, rows, tag, name):
        chart = self.new_chart(name)
        n = len(rows[0])
        pos = self.pos
        rr = []
        prev = None
        for i, row in enumerate(rows):
            if i == 0:
                d = np.mean([np.linalg.norm(pos[v] - pos[pole]) for v in row])
            else:
                d = np.mean([np.linalg.norm(pos[row[k]] - pos[prev[k]]) for k in range(n)])
            rr.append((rr[-1] if rr else 0.0) + max(d, 1e-3))
            prev = row

        def uv(i, k):
            a = 2 * pi * k / n
            return (rr[i] * cos(a), rr[i] * sin(a))
        for k in range(n):
            k1 = (k + 1) % n
            self.face([pole, rows[0][k], rows[0][k1]], tag, [(0.0, 0.0), uv(0, k), uv(0, k + 1)], chart)
        for i in range(len(rows) - 1):
            for k in range(n):
                k1 = (k + 1) % n
                self.face([rows[i][k], rows[i][k1], rows[i + 1][k1], rows[i + 1][k]], tag,
                          [uv(i, k), uv(i, k + 1), uv(i + 1, k + 1), uv(i + 1, k)], chart)
        return chart

    def cap(self, ring, tag, name, label, offset=None, aux=None):
        """close a ring with a centre fan"""
        c = np.mean([self.pos[v] for v in ring], axis=0)
        if offset is not None:
            c = c + np.asarray(offset, float)
        pole = self.v(c, label, aux)
        return self.disk(pole, [ring], tag, name)

    # -- finishing --------------------------------------------------------
    def compact(self):
        used = sorted({v for f in self.faces for v in f})
        remap = {old: new for new, old in enumerate(used)}
        self.pos = [self.pos[o] for o in used]
        self.label = [self.label[o] for o in used]
        self.aux = [self.aux[o] for o in used]
        self.faces = [[remap[v] for v in f] for f in self.faces]

    def orient(self, verbose=True):
        """make winding consistent per connected shell and outward-facing"""
        edge_faces = {}
        for fi, f in enumerate(self.faces):
            m = len(f)
            for j in range(m):
                a, b = f[j], f[(j + 1) % m]
                edge_faces.setdefault((min(a, b), max(a, b)), []).append((fi, a, b))
        bad = {e: fs for e, fs in edge_faces.items() if len(fs) != 2}
        if bad and verbose:
            print(f'  WARNING: {len(bad)} non-manifold/boundary edges')
            for e, fs in list(bad.items())[:12]:
                pa, pb = self.pos[e[0]], self.pos[e[1]]
                print('   edge', e, len(fs), 'faces', [self.ftag[x[0]] for x in fs],
                      np.round(pa, 1), np.round(pb, 1))
        nf = len(self.faces)
        comp = [-1] * nf
        flip = [False] * nf
        adj = [[] for _ in range(nf)]
        for e, fs in edge_faces.items():
            if len(fs) == 2:
                (f0, a0, b0), (f1, a1, b1) = fs
                same_dir = (a0 == a1)       # same direction => inconsistent
                adj[f0].append((f1, same_dir))
                adj[f1].append((f0, same_dir))
        ncomp = 0
        for s in range(nf):
            if comp[s] != -1:
                continue
            comp[s] = ncomp
            stack = [s]
            while stack:
                f = stack.pop()
                for g, same in adj[f]:
                    if comp[g] == -1:
                        comp[g] = ncomp
                        flip[g] = flip[f] ^ same
                        stack.append(g)
            ncomp += 1
        for fi in range(nf):
            if flip[fi]:
                self.faces[fi].reverse()
                self.fuv[fi].reverse()
        # signed volume per component
        vol = [0.0] * ncomp
        for fi, f in enumerate(self.faces):
            p0 = self.pos[f[0]]
            for j in range(1, len(f) - 1):
                vol[comp[fi]] += np.dot(p0, np.cross(self.pos[f[j]], self.pos[f[j + 1]])) / 6.0
        for fi in range(nf):
            if vol[comp[fi]] < 0:
                self.faces[fi].reverse()
                self.fuv[fi].reverse()
        self.fcomp = comp
        self.ncomp = ncomp
        self.nonmanifold = len(bad)
        if verbose:
            print(f'  shells: {ncomp}, volume(px^3) total {sum(abs(v) for v in vol):.0f}')

    def triangulate(self):
        """quads -> triangles along the shorter diagonal. returns list of
        (face index, (corner a, corner b, corner c))"""
        tris = []
        for fi, f in enumerate(self.faces):
            if len(f) == 3:
                tris.append((fi, (0, 1, 2)))
            else:
                p = [self.pos[v] for v in f]
                if np.linalg.norm(p[0] - p[2]) <= np.linalg.norm(p[1] - p[3]):
                    tris.append((fi, (0, 1, 2)))
                    tris.append((fi, (0, 2, 3)))
                else:
                    tris.append((fi, (0, 1, 3)))
                    tris.append((fi, (1, 2, 3)))
        return tris

    def corner_normals(self, crease_deg=62.0):
        """smooth normals with a crease angle; returns dict (fi, corner)->n"""
        fn = []
        fa = []
        for f in self.faces:
            p = [self.pos[v] for v in f]
            n = np.zeros(3)
            for j in range(len(p)):          # Newell
                a, b = p[j], p[(j + 1) % len(p)]
                n += np.cross(a, b)
            area = np.linalg.norm(n) / 2
            fn.append(n / (np.linalg.norm(n) + 1e-12))
            fa.append(area)
        inc = {}
        for fi, f in enumerate(self.faces):
            for j, v in enumerate(f):
                inc.setdefault(v, []).append(fi)
        cosc = cos(math.radians(crease_deg))
        out = {}
        self.cmembers = {}      # (fi, corner) -> faces averaged into that corner's normal
        for fi, f in enumerate(self.faces):
            for j, v in enumerate(f):
                n = np.zeros(3)
                members = []
                for g in inc[v]:
                    if np.dot(fn[fi], fn[g]) >= cosc:
                        n += fn[g] * fa[g]
                        members.append(g)
                out[(fi, j)] = n / (np.linalg.norm(n) + 1e-12)
                self.cmembers[(fi, j)] = members
        self.fnormal = fn
        return out


# --------------------------------------------------------------------------
# shape tables (reference pixels)
# --------------------------------------------------------------------------
GAP = 0.4          # half gap between the thighs

# leg stations: ypx, x outer, x centre, x inner (before clamping), z front, z back, exponent
LEG = [
    (522, 79.0, 40.0, -30.0, 58.0, -45.0, 2.3),   # 0  split ring (shared with torso)
    (545, 80.0, 40.0, -30.0, 58.5, -40.5, 2.3),   # 1
    (567, 80.0, 40.0, -24.0, 58.0, -35.0, 2.3),   # 2  thigh guide ring
    (590, 76.5, 39.5, -10.0, 57.0, -28.5, 2.2),   # 3
    (612, 70.5, 37.5, 1.0, 54.0, -22.5, 2.1),     # 4
    (632, 65.0, 34.5, 3.5, 50.5, -17.0, 2.1),     # 5
    (650, 61.0, 32.8, 4.5, 46.5, -13.5, 2.1),     # 6  knee
    (664, 64.5, 36.0, 7.5, 40.5, -25.0, 2.1),     # 7
    (682, 68.5, 40.0, 11.5, 32.5, -33.5, 2.1),    # 8
    (704, 73.0, 44.8, 16.5, 26.0, -41.5, 2.1),    # 9  calf
    (728, 72.5, 45.3, 18.0, 19.5, -43.0, 2.1),    # 10
    (752, 71.0, 45.0, 19.0, 17.0, -43.5, 2.1),    # 11 calf guide ring
    (778, 69.0, 44.0, 19.0, 14.0, -41.0, 2.1),    # 12
    (800, 67.5, 43.8, 20.0, 11.5, -39.0, 2.1),    # 13
    (816, 66.5, 43.0, 19.5, 10.0, -38.0, 2.1),    # 14 ankle band top
    (842, 65.5, 42.0, 18.5, 12.0, -39.5, 2.2),    # 15 ankle band bottom
    (873, 65.0, 40.8, 16.5, 13.0, -44.0, 2.4),    # 16 heel
    (903, 63.5, 40.8, 18.0, 13.0, -45.5, 2.4),    # 17 sole
]
ANKLE_BAND = (816.0, 842.0)
THIGH_RING, CALF_RING, KNEE_BACK_RING = 567.0, 752.0, 651.0

# forefoot stations: z, x centre, half width, top ypx, bottom ypx
FOOT = [
    (31.0, 40.5, 25.0, 855.5, 903.0),
    (52.0, 40.2, 25.5, 865.5, 903.0),
    (71.0, 39.8, 24.5, 870.0, 903.0),
    (83.0, 39.5, 21.0, 872.5, 902.5),
    (88.5, 39.5, 14.5, 878.5, 899.0),
]
FOOT_SECTION = [(-0.92, 0.62), (-0.55, 0.93), (0.0, 1.0), (0.55, 0.93), (0.92, 0.62), (1.0, -0.1),
                (0.93, -0.88), (0.6, -1.0), (0.0, -1.0), (-0.6, -1.0), (-0.93, -0.88), (-1.0, -0.1)]

# torso stations (above the split ring): ypx, half width, z front, z back, cz, p front, p back
TORSO = [
    (503.0, 77.0, 55.0, -48.5, 5.0, 2.4, 2.4),
    (482.0, 73.5, 52.5, -49.5, 5.0, 2.4, 2.4),
    (457.0, 64.0, 52.0, -38.5, 5.0, 2.4, 2.3),    # panties top
    (444.0, 57.0, 52.0, -28.5, 5.5, 2.45, 2.25),
    (432.0, 52.6, 52.0, -25.5, 6.0, 2.5, 2.2),    # waist guide ring
    (408.0, 48.8, 50.5, -27.5, 6.0, 2.5, 2.2),
    (386.0, 46.4, 48.0, -29.0, 5.0, 2.5, 2.2),    # chest guide ring
    (365.0, 44.8, 41.5, -30.5, 4.0, 2.5, 2.2),    # armpit
    (347.0, 45.0, 34.0, -28.0, 3.0, 2.4, 2.2),    # shoulder joint
    (334.0, 46.5, 20.5, -22.5, 2.0, 2.3, 2.2),    # shoulder top
    (329.3, 28.0, 14.0, -18.0, 0.5, 2.1, 2.1),    # trapezius
    (326.3, 14.0, 11.0, -13.5, 0.0, 2.0, 2.0),    # neck base
    (321.5, 8.6, 10.0, -10.0, 0.0, 2.0, 2.0),     # neck
    (296.0, 8.0, 10.0, -10.0, 0.0, 2.0, 2.0),     # neck top (inside head)
]
_TY = [t[0] for t in TORSO]
# row indices in the torso tube (row 0 = split ring)
I_ARMPIT, I_SHJOINT, I_SHTOP = (1 + _TY.index(y) for y in (365.0, 347.0, 334.0))
NECK_PAINT_YPX = 325.6
WAIST_RING, CHEST_RING, PANTIES_TOP = 432.0, 386.0, 457.0

# arm stations: centre (x, ypx, z), outward unit vector in the XY plane given as (dx, dy_up),
# half width (along outward), half depth (z), exponent, upper-arm skin fraction
ARM = [
    ((52.6, 356.2, 2.5), (0.52, 0.854), 13.6, 19.5, 2.0, 0.60),    # A0 deltoid
    ((56.6, 366.5, 1.5), (0.886, 0.464), 11.8, 19.0, 2.0, 0.88),   # A1
    ((59.6, 393.0, -3.0), (0.987, 0.16), 12.3, 16.5, 2.0, 1.0),    # A2 guide ring
    ((63.5, 426.0, -5.5), (0.987, 0.16), 11.9, 14.5, 2.0, 1.0),    # A3 elbow band top
    ((67.0, 445.0, -6.0), (0.979, 0.204), 11.7, 13.8, 2.0, 1.0),   # A4 elbow band bottom
    ((74.2, 479.0, -2.5), (0.979, 0.204), 10.6, 13.0, 2.0, 1.0),   # A5 guide ring
    ((80.8, 510.0, 0.5), (0.979, 0.204), 9.5, 12.0, 2.0, 1.0),     # A6 wrist band top
    ((83.6, 525.5, 2.0), (0.979, 0.204), 9.2, 12.0, 2.2, 1.0),     # A7 wrist band bottom
    ((88.8, 540.0, 4.0), (0.97, 0.243), 9.4, 17.0, 3.0, 1.0),      # H1 palm
    ((91.6, 556.0, 5.0), (0.995, 0.10), 10.4, 19.5, 3.2, 1.0),     # H2 knuckles
    ((91.2, 567.5, 5.0), (1.0, 0.0), 8.4, 18.6, 3.4, 1.0),         # H3 palm end
]
I_A2, I_A3, I_A4, I_A5, I_A6, I_A7 = 2, 3, 4, 5, 6, 7
SHOULDER_CAP = (37.5, 356.0, 48.0, 0.33)      # x min, ypx at x0, x0, slope

# head stations: ypx, half width, z front, z back, cz, p front, p back
HEAD_TOP = (0.0, 165.0, -8.0)
HEAD = [
    (171.0, 25.0, 18.0, -34.0, -7.0, 2.0, 2.0),
    (180.0, 39.5, 35.0, -52.0, -7.0, 2.0, 2.0),
    (192.0, 48.0, 46.0, -64.5, -6.5, 2.0, 2.0),
    (208.0, 54.5, 52.0, -70.0, -6.0, 2.1, 2.0),
    (226.0, 57.0, 55.0, -72.0, -6.0, 2.2, 2.0),
    (243.0, 56.2, 53.5, -72.5, -6.0, 2.3, 2.0),
    (259.0, 55.0, 49.8, -68.0, -5.5, 2.4, 2.0),     # eye line
    (272.0, 53.5, 56.5, -62.0, -5.0, 2.4, 2.0),     # cheeks
    (284.0, 50.0, 54.0, -53.0, -3.0, 2.3, 2.0),
    (294.0, 42.0, 50.5, -44.5, 1.0, 2.2, 2.0),
    (300.6, 31.0, 46.5, -28.5, 9.0, 2.1, 2.0),
    (305.0, 19.0, 43.5, -12.0, 15.5, 2.0, 2.0),
]
HEAD_BOTTOM = (0.0, 307.6, 33.0)
EYE_LINE = 259.0
EAR = dict(c=(52.0, 275.8, -5.0), length=20.5, ry=16.4, rz=10.5)

# bust
BUST = dict(c=(23.6, 371.5), rx=25.2, ry=30.5, apex=(23.5, 377.0, 69.0),
            top=(341.0, 27.0), bottom=(402.0, 48.0), embed=1.2, bulge=7.5, skirt=14.0)
BUST_LINE_Y, BUST_LINE_X = 372.0, 23.5

# bones: name, parent, (x, ypx, z)
BONES = [
    ('Hips', None, (0, 500, 4)),
    ('Spine', 'Hips', (0, 462, 6)),
    ('Chest', 'Spine', (0, 418, 8)),
    ('UpperChest', 'Chest', (0, 378, 5)),
    ('Neck', 'UpperChest', (0, 328, 0)),
    ('Head', 'Neck', (0, 305, 0)),
]
for _s, _n in ((+1, 'Left'), (-1, 'Right')):
    BONES += [
        (_n + 'Shoulder', 'UpperChest', (_s * 16, 338, 0)),
        (_n + 'UpperArm', _n + 'Shoulder', (_s * 51, 347, 2)),
        (_n + 'LowerArm', _n + 'UpperArm', (_s * 65.8, 435.5, -6)),
        (_n + 'Hand', _n + 'LowerArm', (_s * 83.5, 520, 1.5)),
        (_n + 'UpperLeg', 'Hips', (_s * 40, 512, 8)),
        (_n + 'LowerLeg', _n + 'UpperLeg', (_s * 33.5, 652, 16)),
        (_n + 'Foot', _n + 'LowerLeg', (_s * 42.5, 838, -14)),
        (_n + 'Toes', _n + 'Foot', (_s * 40, 893, 42)),
    ]
BONE_INDEX = {b[0]: i for i, b in enumerate(BONES)}


# --------------------------------------------------------------------------
# ring generators
# --------------------------------------------------------------------------
def leg_ring_pts(st, side):
    ypx, xo, xc, xi, zf, zb, p = st
    cz = (zf + zb) / 2
    e = 2.0 / p
    pts = []
    for j in range(12):
        ph = 2 * pi * j / 12
        s, c = sgnpow(sin(ph), e), sgnpow(cos(ph), e)
        x = xc + ((xo - xc) * s if s >= 0 else (xc - xi) * s)
        x = max(x, GAP)
        z = cz + ((zf - cz) * c if c >= 0 else (cz - zb) * c)
        pts.append(P(side * x, ypx, z))
    return pts


def leg_centre(ypx):
    """centre x and side z of the leg at a given height (for guide lines)"""
    ys = [s[0] for s in LEG]
    xc = np.interp(ypx, ys, [s[2] for s in LEG])
    cz = np.interp(ypx, ys, [(s[4] + s[5]) / 2 for s in LEG])
    return xc, cz


def torso_ring_pts(st):
    ypx, a, zf, zb, cz, pf, pb = st
    pts = []
    for k in range(16):
        th = 2 * pi * k / 16
        s, c = sin(th), cos(th)
        if c >= 0:
            x = a * sgnpow(s, 2 / pf)
            z = cz + (zf - cz) * sgnpow(c, 2 / pf)
        else:
            x = a * sgnpow(s, 2 / pb)
            z = cz + (cz - zb) * sgnpow(c, 2 / pb)
        pts.append(P(x, ypx, z))
    return pts


def arm_frame(st, side):
    (cx, cy, cz), (ox, oy), hw, hd, p, frac = st
    C = P(side * cx, cy, cz)
    o = np.array([side * ox, oy, 0.0])
    o /= np.linalg.norm(o)
    f = np.array([0.0, 0.0, 1.0])
    return C, o, f


def arm_ring_pts(st, side):
    (cx, cy, cz), (ox, oy), hw, hd, p, frac = st
    C, o, f = arm_frame(st, side)
    e = 2.0 / p
    pts = []
    for m_ in range(8):
        ps = 2 * pi * m_ / 8
        pts.append(C + hd * sgnpow(cos(ps), e) * f + hw * sgnpow(sin(ps), e) * o)
    return pts


def arm_plane(i, side):
    """ring plane of arm station i: (point, unit normal pointing down the arm)"""
    C, o, f = arm_frame(ARM[i], side)
    n = np.cross(o, f)          # o x f
    if n[1] > 0:
        n = -n
    return C, n / np.linalg.norm(n)


# --------------------------------------------------------------------------
# body construction
# --------------------------------------------------------------------------
def build():
    m = Mesh()

    # ---- crotch line (shared by torso and both legs) ----------------------
    Cf = m.v(P(0, 522.0, 50.5), ('torso',))
    c3 = m.v(P(0, 527.0, 31.0), ('torso',))
    c2 = m.v(P(0, 528.5, 6.0), ('torso',))
    c1 = m.v(P(0, 527.5, -18.0), ('torso',))
    Cb = m.v(P(0, 524.5, -39.5), ('torso',))

    leg_rows = {}
    for side in (+1, -1):
        S = 'L' if side > 0 else 'R'
        rows = []
        own = leg_ring_pts(LEG[0], side)[:7]
        rows.append([m.v(p, ('leg', side)) for p in own] + [Cb, c1, c2, c3, Cf])
        for st in LEG[1:]:
            rows.append(m.ring(leg_ring_pts(st, side), ('leg', side)))
        leg_rows[side] = rows
        skip = {(i, j) for i in (15, 16) for j in (10, 11, 0, 1)}
        m.tube(rows, 'leg' + S, 'leg' + S, seam=9, skip=skip)
        m.cap(rows[17], 'leg' + S, 'heel_sole' + S, ('foot', side))

        # forefoot, extruded from the front of the heel column
        r15, r16, r17 = rows[15], rows[16], rows[17]
        frows = [[r15[10], r15[11], r15[0], r15[1], r15[2], r16[2],
                  r17[2], r17[1], r17[0], r17[11], r17[10], r16[10]]]
        for (z, fx, hw, top, bot) in FOOT:
            yc, hh = (top + bot) / 2, (bot - top) / 2
            frows.append(m.ring([P(side * (fx + hw * sx), yc - hh * sy, z) for sx, sy in FOOT_SECTION],
                                ('foot', side)))
        m.tube(frows, 'foot' + S, 'foot' + S, seam=8)
        z, fx, hw, top, bot = FOOT[-1]
        m.cap(frows[-1], 'foot' + S, 'toe_tip' + S, ('foot', side), offset=(0, 0, 1.2))

    # ---- torso -------------------------------------------------------------
    L0, R0 = leg_rows[+1][0], leg_rows[-1][0]
    trows = [[Cf] + L0[0:7] + [Cb] + R0[6::-1]]
    for st in TORSO:
        trows.append(m.ring(torso_ring_pts(st), ('torso',)))
    skip = {(i, k) for i in (I_ARMPIT, I_SHJOINT) for k in (3, 4, 11, 12)}
    m.tube(trows, 'torso', 'torso', seam=8, skip=skip)
    m.cap(trows[-1], 'cap', 'neck_top', ('torso',))

    # ---- arms + palms --------------------------------------------------------
    t7, t8, t9 = trows[I_ARMPIT], trows[I_SHJOINT], trows[I_SHTOP]
    for side in (+1, -1):
        S = 'L' if side > 0 else 'R'
        if side > 0:
            rim = [t8[3], t9[3], t9[4], t9[5], t8[5], t7[5], t7[4], t7[3]]
        else:
            rim = [t8[13], t9[13], t9[12], t9[11], t8[11], t7[11], t7[12], t7[13]]
        for v in rim:
            m.label[v] = ('rim', side)
        rows = [rim]
        for i, st in enumerate(ARM):
            lab = ('arm', side, st[5]) if i < 8 else ('hand', side)
            rows.append(m.ring(arm_ring_pts(st, side), lab))
        tags = ['arm' + S] * 8 + ['palm'] * 3
        m.tube(rows, 'arm' + S, 'arm' + S, seam=6, tags=tags)
        m.cap(rows[-1], 'palm', 'palm_end' + S, ('hand', side))

        # fingers (separate closed shells stuck into the palm)
        base = np.array([92.2, 563.5])
        seg = [10.5, 12.5, 9.9]
        thick = [8.4, 8.0, 7.0, 5.8]
        # z centre, length factor, width, curl factor, base tilt (deg): index .. pinky
        for n_, (zc, length, wz, curl, tilt) in enumerate([(19.0, 0.93, 8.6, 1.0, 0.0), (9.7, 1.0, 8.8, 1.15, 3.0),
                                                           (0.4, 0.94, 8.6, 1.3, 6.0), (-8.6, 0.78, 8.0, 1.45, 9.0)]):
            angs = [tilt, tilt + 28.6 * curl, tilt + 41.3 * curl]
            pts = [base.copy()]
            for L_, a_ in zip(seg, angs):
                a_ = math.radians(a_)
                pts.append(pts[-1] + L_ * length * np.array([-sin(a_), cos(a_)]))
            frows = []
            for i, q in enumerate(pts):
                a = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
                a = a / np.linalg.norm(a)
                nrm = np.array([a[1], -a[0]])       # in (x, ypx) plane, pointing outward (+x)
                if nrm[0] < 0:
                    nrm = -nrm
                t = thick[i] / 2
                w = wz / 2 * (1.0 if i < 3 else 0.86)
                ring = []
                for (su, sw) in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
                    xy = q + nrm * t * su
                    ring.append(P(side * xy[0], xy[1], zc + sw * w))
                frows.append(m.ring(ring, ('hand', side)))
            m.tube(frows, 'finger', f'finger{n_}{S}', seam=0)
            m.cap(frows[0], 'finger', f'finger{n_}{S}_base', ('hand', side))
            d_ = (pts[-1] - pts[-2]) * 0.12
            m.cap(frows[-1], 'finger', f'finger{n_}{S}_tip', ('hand', side), offset=(side * d_[0], -d_[1], 0))
        # thumb
        tp = [(87.4, 536.5, 18.5), (87.2, 548.0, 27.0), (86.2, 558.5, 32.5), (84.4, 567.0, 36.5)]
        tt = [8.6, 8.2, 7.4, 6.0]
        tx = [6.2, 6.0, 5.4, 4.3]
        frows = []
        for i, q in enumerate(tp):
            q = np.array(q)
            a = np.array(tp[min(i + 1, 3)]) - np.array(tp[max(i - 1, 0)])
            a = a / np.linalg.norm(a)
            # cross-section basis: u = x axis, w = perpendicular to path within (ypx, z)
            w_ = np.array([0.0, -a[2], a[1]])
            w_ /= np.linalg.norm(w_)
            t = tt[i] / 2
            ring = []
            for (su, sw) in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
                xyz = q + np.array([tx[i] * su, 0, 0]) + w_ * t * sw
                ring.append(P(side * xyz[0], xyz[1], xyz[2]))
            frows.append(m.ring(ring, ('hand', side)))
        m.tube(frows, 'finger', f'thumb{S}', seam=0)
        m.cap(frows[0], 'finger', f'thumb{S}_base', ('hand', side))
        m.cap(frows[-1], 'finger', f'thumb{S}_tip', ('hand', side), offset=P(0, FLOOR_YPX + 1.0, 0.6))

    # ---- head ------------------------------------------------------------------
    hrows = [m.ring(torso_ring_pts(st), ('head',)) for st in HEAD]
    m.tube(hrows, 'head', 'head', seam=8)
    m.disk(m.v(P(*HEAD_TOP), ('head',), {'probe': 'head_top'}), [hrows[0]], 'head', 'head_top')
    m.disk(m.v(P(*HEAD_BOTTOM), ('head',), {'probe': 'chin'}), [hrows[-1]], 'head', 'head_bottom')

    # ---- ears --------------------------------------------------------------------
    for side in (+1, -1):
        S = 'L' if side > 0 else 'R'
        cx, cy, cz = EAR['c']
        L, ry, rz = EAR['length'], EAR['ry'], EAR['rz']
        ear = {'ear': side}
        pole = m.v(P(side * (cx + L), cy - 2.4, cz), ('head',), ear)
        rows = []
        for t_, fac, x_ in ((0.97, 0.45, None), (0.87, 0.74, None), (0.66, 0.93, None), (0.0, 1.0, None),
                            (0.0, 0.8, cx - 12.0)):
            x = cx + L * t_ if x_ is None else x_
            ring = []
            for k in range(8):
                a = 2 * pi * k / 8
                yy = sgnpow(cos(a), 0.72) * ry * fac          # squared-off lobe
                zz = sgnpow(sin(a), 0.72) * rz * fac
                ring.append(P(side * x, cy - yy - 2.4 * t_ ** 2, cz + zz))
            rows.append(m.ring(ring, ('head',), ear))
        m.disk(pole, rows, 'ear', 'ear' + S)
        m.cap(rows[-1], 'cap', 'ear_base' + S, ('head',), aux=ear)

    # ---- bust -----------------------------------------------------------------------
    for side in (+1, -1):
        S = 'L' if side > 0 else 'R'
        b = BUST
        (ty, tz), (by, bz) = b['top'], b['bottom']
        tvec = np.array([0.0, -(by - ty), bz - tz])           # px-space Y up: down & forward
        tvec /= np.linalg.norm(tvec)
        nvec = np.array([0.0, tvec[2], -tvec[1]])              # forward & up
        A = P(side * b['apex'][0], b['apex'][1], b['apex'][2])
        C0 = P(side * b['c'][0], b['top'][0], b['top'][1])     # a point on the base plane
        H = np.dot(A - C0, nvec)
        foot = A - nvec * H                                    # apex projected on the base plane
        nseg = 16
        rim = []
        for k in range(nseg):
            a = 2 * pi * k / nseg                              # k=0: top, then towards the outer side
            x = b['c'][0] + b['rx'] * sin(a)
            y = b['c'][1] - b['ry'] * cos(a)
            aa, zf, cz, pf = (np.interp(y, _TY[::-1], [t[i] for t in TORSO][::-1]) for i in (1, 2, 4, 5))
            x = min(max(x, -1.6), 0.985 * aa)                 # outer rim wraps round the rib cage
            xs = abs(x)
            z = cz + (zf - cz) * (1 - (xs / aa) ** pf) ** (1 / pf) - b['embed']
            rim.append(P(side * x, y, z))
        rows = []
        cen = np.mean(rim, axis=0)
        # aux: 'flat' is where the vertex sits when the dome is pressed flat (bust_size = 0)
        for r in (0.3, 0.56, 0.78, 0.93, 1.0):
            ring = []
            for k in range(nseg):
                a = 2 * pi * k / nseg
                u = cos(a)
                qa, qb = (lerp(1.8, 2.25, u), lerp(2.0, 1.0, u)) if u >= 0 else (lerp(1.8, 1.3, -u), lerp(2.0, 3.5, -u))
                h = (1 - r ** qa) ** (1 / qb)
                bulge = b['bulge'] * max(0.0, sin(a)) ** 1.5 * 4 * r * (1 - r)
                flat = foot + (rim[k] - foot) * r
                ring.append(m.v(flat + nvec * H * h + np.array([side * bulge, 0, 0]), ('bust',),
                                {'bust': side, 'centre': cen, 'flat': flat}))
            rows.append(ring)
        skirt = []
        for k in range(nseg):
            skirt.append(lerp(rim[k], cen, 0.25) - nvec * b['skirt'])
        rows.append(m.ring(skirt, ('bust',), {'bust': side, 'centre': cen}))
        m.disk(m.v(A, ('bust',), {'bust': side, 'centre': cen, 'flat': foot}), rows, 'bust' + S, 'bust' + S)
        m.cap(rows[-1], 'cap', 'bust_base' + S, ('bust',), aux={'bust': side, 'centre': cen})

    m.compact()
    m.orient()
    return m


# --------------------------------------------------------------------------
# skin weights
# --------------------------------------------------------------------------
def spine_weights(ypx):
    joints = [('Spine', 462, 22), ('Chest', 418, 20), ('UpperChest', 378, 20), ('Neck', 328, 7), ('Head', 305, 6)]
    s = [smoothstep(-d, d, j - ypx) for _, j, d in joints]
    names = ['Hips'] + [j[0] for j in joints]
    w = {}
    prev = 1.0
    for i, nm in enumerate(names):
        cur = s[i] if i < len(s) else 0.0
        if prev - cur > 1e-6:
            w[nm] = prev - cur
        prev = cur
    return w


def hip_blend(ypx):
    return smoothstep(478, 562, ypx)


def vertex_weights(p, label):
    x, ypx, z = p[0], FLOOR_YPX - p[1], p[2]
    kind = label[0]
    w = {}
    if kind == 'head':
        return {'Head': 1.0}
    if kind == 'bust':
        return {'UpperChest': 1.0}
    if kind == 'hand':
        return {('Left' if label[1] > 0 else 'Right') + 'Hand': 1.0}
    if kind in ('torso', 'rim'):
        w = spine_weights(ypx)
        side = 'Left' if x > 0 else 'Right'
        if kind == 'rim':
            side = 'Left' if label[1] > 0 else 'Right'
            w = {'UpperChest': 0.2, side + 'Shoulder': 0.55, side + 'UpperArm': 0.25}
            return w
        ws = 0.75 * smoothstep(18, 44, abs(x)) * smoothstep(378, 350, ypx) * smoothstep(322, 330, ypx)
        wl = hip_blend(ypx) * smoothstep(4, 34, abs(x))
        if ws > 1e-4:
            w = {k: v * (1 - ws) for k, v in w.items()}
            w[side + 'Shoulder'] = ws
        if wl > 1e-4:
            w = {k: v * (1 - wl) for k, v in w.items()}
            w[side + 'UpperLeg'] = wl
        return w
    side = 'Left' if label[1] > 0 else 'Right'
    if kind == 'arm':
        frac = label[2]
        if frac < 1.0:
            return {side + 'UpperArm': frac, side + 'Shoulder': 1 - frac}
        e = smoothstep(436 - 17, 436 + 17, ypx)
        h = smoothstep(520 - 9, 520 + 9, ypx)
        w = {side + 'UpperArm': 1 - e, side + 'LowerArm': e * (1 - h), side + 'Hand': h}
        return {k: v for k, v in w.items() if v > 1e-5}
    if kind == 'leg':
        lat = smoothstep(4, 34, abs(x)) if ypx < 535 else 1.0
        up = hip_blend(ypx) * lat
        k = smoothstep(652 - 21, 652 + 21, ypx)
        f = smoothstep(838 - 15, 838 + 9, ypx)
        w = {'Hips': 1 - up, side + 'UpperLeg': up * (1 - k), side + 'LowerLeg': k * (1 - f), side + 'Foot': f}
        return {k_: v for k_, v in w.items() if v > 1e-5}
    if kind == 'foot':
        t = smoothstep(42 - 13, 42 + 13, z)
        w = {side + 'Foot': 1 - t, side + 'Toes': t}
        return {k_: v for k_, v in w.items() if v > 1e-5}
    raise ValueError(label)


def skin(m):
    nv = len(m.pos)
    J = np.zeros((nv, 4), np.uint8)
    W = np.zeros((nv, 4), np.float32)
    for i in range(nv):
        w = vertex_weights(m.pos[i], m.label[i])
        items = sorted(w.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(v for _, v in items)
        for j, (nm, v) in enumerate(items):
            J[i, j] = BONE_INDEX[nm]
            W[i, j] = v / tot
    return J, W


# --------------------------------------------------------------------------
# UV atlas
# --------------------------------------------------------------------------
def pack_atlas(m, size=2048, pad=6):
    """shelf-pack the charts; returns per-face-corner uv in atlas pixels and
    the texel density (texels per reference pixel)"""
    nch = m.nchart
    lo = np.full((nch, 2), np.inf)
    hi = np.full((nch, 2), -np.inf)
    for fi, uv in enumerate(m.fuv):
        c = m.fchart[fi]
        a = np.array(uv)
        lo[c] = np.minimum(lo[c], a.min(axis=0))
        hi[c] = np.maximum(hi[c], a.max(axis=0))
    used = [c for c in range(nch) if np.isfinite(lo[c, 0])]
    ext = hi - lo

    def try_pack(scale):
        order = sorted(used, key=lambda c: -ext[c, 1])
        x = y = pad
        shelf = 0
        place = {}
        for c in order:
            w = ext[c, 0] * scale + pad
            h = ext[c, 1] * scale + pad
            if w > size - pad:
                return None
            if x + w > size:
                x = pad
                y += shelf
                shelf = 0
            if y + h > size:
                return None
            place[c] = (x, y)
            x += w
            shelf = max(shelf, h)
        return place
    a, b = 0.2, 20.0
    best = None
    for _ in range(40):
        mid = (a + b) / 2
        pl = try_pack(mid)
        if pl is None:
            b = mid
        else:
            a, best = mid, (mid, pl)
    scale, place = best
    out = []
    for fi, uv in enumerate(m.fuv):
        c = m.fchart[fi]
        ox, oy = place[c]
        out.append([((u - lo[c, 0]) * scale + ox, (v - lo[c, 1]) * scale + oy) for u, v in uv])
    return out, scale


# --------------------------------------------------------------------------
# texture painting (rule based, evaluated on the 3D position of every texel)
# --------------------------------------------------------------------------
TAGS = ['torso', 'legL', 'legR', 'footL', 'footR', 'armL', 'armR', 'palm', 'finger',
        'head', 'ear', 'bustL', 'bustR', 'cap']
TAG_ID = {t: i for i, t in enumerate(TAGS)}


def hexrgb(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


PALETTE = {              # name: (lit, shade)
    'skin': ('#c9dce2', '#96b2c7'),
    'mid': ('#96b2c7', '#5c7490'),       # bust, panties, toe caps
    'joint': ('#3e5a89', '#3e5a89'),
    'finger': ('#5c7490', '#425d8a'),
    'line': ('#4a50a8', '#4a50a8'),
}
LINE_HALF = 1.45        # guide line half width (reference px)


def paint(Pm, tag, texel):
    """Pm: (N,3) px-space positions, tag: (N,) tag ids, texel: size of one
    texel in reference px.  Returns (lit, shade) colour arrays (N,3)."""
    X = Pm[:, 0]
    ypx = FLOOR_YPX - Pm[:, 1]
    Z = Pm[:, 2]
    ax = np.abs(X)
    sgn = np.where(X >= 0, 1.0, -1.0)
    N = len(X)

    def is_(*names):
        r = np.zeros(N, bool)
        for n_ in names:
            r |= tag == TAG_ID[n_]
        return r

    def cover(d):          # signed distance (px, + inside) -> coverage
        return np.clip(d / texel + 0.5, 0.0, 1.0)

    lit = np.tile(hexrgb(PALETTE['skin'][0]), (N, 1))
    shd = np.tile(hexrgb(PALETTE['skin'][1]), (N, 1))

    def put(name, alpha):
        nonlocal lit, shd
        a = alpha[:, None]
        lit = lit * (1 - a) + hexrgb(PALETTE[name][0]) * a
        shd = shd * (1 - a) + hexrgb(PALETTE[name][1]) * a

    torso, leg, foot = is_('torso'), is_('legL', 'legR'), is_('footL', 'footR')
    arm, head = is_('armL', 'armR'), is_('head')
    bust, finger = is_('bustL', 'bustR'), is_('finger')
    W = LINE_HALF
    BIG = 1e3
    off = np.full(N, -BIG)

    # --- solid parts ---------------------------------------------------------
    put('finger', finger.astype(float))
    put('mid', bust.astype(float))
    # toe caps
    d = Z - (36.0 + np.clip(878.0 - ypx, 0.0, 15.0) * 0.95)
    put('mid', cover(np.where((foot | leg) & (ypx > 846), d, off)))

    # --- guide lines -----------------------------------------------------------
    line = off.copy()

    def add_line(mask, d):
        nonlocal line
        line = np.maximum(line, np.where(mask, d, off))
    # head: sagittal + eye line
    add_line(head, W - ax)
    add_line(head, W - np.abs(ypx - EYE_LINE))
    # torso: sagittal, waist ring, chest ring
    add_line(torso & (ypx < PANTIES_TOP + 4), W - ax)
    add_line(torso, W - np.abs(ypx - WAIST_RING))
    add_line(torso, W - np.abs(ypx - CHEST_RING))
    # legs: centre line front/back + rings
    ys = np.array([s[0] for s in LEG])
    xc = np.interp(ypx, ys, [s[2] for s in LEG])
    czl = np.interp(ypx, ys, [(s[4] + s[5]) / 2 for s in LEG])
    xc = np.where(foot | (leg & (ypx > 845)),
                  np.interp(Z, [10, 31, 52, 71, 90], [41.5, 40.5, 40.2, 39.8, 39.5]), xc)
    legish = leg | foot | (torso & (ypx > 470))
    add_line(legish & (ax > 12), W - np.abs(ax - xc))
    add_line(leg, W - np.abs(ypx - THIGH_RING))
    add_line(leg, W - np.abs(ypx - CALF_RING))
    add_line(leg & (Z < czl - 2), W - np.abs(ypx - KNEE_BACK_RING))
    # arms: outer side line + rings
    for side in (+1, -1):
        am = is_('armL' if side > 0 else 'armR')
        ays = [ARM[i][0][1] for i in range(8)]
        zline = np.interp(ypx, ays, [ARM[i][0][2] for i in range(8)])
        xline = np.interp(ypx, ays, [ARM[i][0][0] for i in range(8)])
        add_line(am & (side * X > xline) & (ypx > ARM[1][0][1] - 8), W - np.abs(Z - zline))
        for i in (I_A2, I_A5):
            C, n = arm_plane(i, side)
            add_line(am, W - np.abs((Pm - C) @ n))
    put('line', cover(line))

    # --- panties ----------------------------------------------------------------
    d_top = ypx - PANTIES_TOP
    d_front = (522.0 - 0.53 * ax - ypx) / math.hypot(1, 0.53)
    d_back = (525.0 - 0.52 * ax - ypx) / math.hypot(1, 0.52)
    t = np.clip((Z + 10.0) / 30.0, 0, 1)
    d_leg = d_back * (1 - t) + d_front * t
    put('mid', cover(np.where(torso | leg, np.minimum(d_top, d_leg), off)))

    # --- bust: the chest wall inside the bust outline + guide lines -------------------
    bc, brx, bry = BUST['c'], BUST['rx'], BUST['ry']
    rho = np.sqrt(((ax - bc[0]) / brx) ** 2 + ((ypx - bc[1]) / bry) ** 2)
    on_chest = torso & (Z > 14.0) & (ypx > 330) & (ypx < 410)
    put('mid', cover(np.where(on_chest, (1 - rho) * brx, off)))
    bl = np.maximum(W - np.abs(ypx - BUST_LINE_Y), W - np.abs(ax - BUST_LINE_X))
    put('line', cover(np.where(bust | (on_chest & (rho < 1)), bl, off)))

    # --- joints -----------------------------------------------------------------------
    joint = off.copy()

    def add_joint(mask, d):
        nonlocal joint
        joint = np.maximum(joint, np.where(mask, d, off))
    add_joint(torso, NECK_PAINT_YPX - ypx)
    x0, y0, xr, sl = SHOULDER_CAP
    add_joint(torso | arm, np.minimum(ax - x0, (y0 - sl * (ax - xr)) - ypx))
    add_joint(leg, np.minimum(ypx - ANKLE_BAND[0], ANKLE_BAND[1] - ypx))
    # knee cap: wedge on the front half of the knee
    zt = 12.0
    d_up = (ypx - (657.0 - 0.74 * (Z - zt))) / math.hypot(1, 0.74)
    d_lo = ((657.0 + 0.79 * (Z - zt)) - ypx) / math.hypot(1, 0.79)
    add_joint(leg & (ypx > 600) & (ypx < 700), np.minimum(d_up, d_lo))
    for side in (+1, -1):
        am = is_('armL' if side > 0 else 'armR')
        for ia, ib in ((I_A3, I_A4), (I_A6, I_A7)):
            Ca, na = arm_plane(ia, side)
            Cb_, nb = arm_plane(ib, side)
            add_joint(am, np.minimum((Pm - Ca) @ na, -((Pm - Cb_) @ nb)))
    put('joint', cover(joint))
    return lit, shd


def bake_textures(m, atlas_uv, scale, size=2048):
    """rasterise 3D position + tag into the atlas, then paint"""
    posmap = np.zeros((size, size, 3), np.float32)
    tagmap = np.full((size, size), -1, np.int16)
    tris = m.triangulate()
    for fi, cs in tris:
        uv = np.array([atlas_uv[fi][c] for c in cs])
        p3 = np.array([m.pos[m.faces[fi][c]] for c in cs])
        x0 = max(int(math.floor(uv[:, 0].min() - 1)), 0)
        x1 = min(int(math.ceil(uv[:, 0].max() + 1)), size - 1)
        y0 = max(int(math.floor(uv[:, 1].min() - 1)), 0)
        y1 = min(int(math.ceil(uv[:, 1].max() + 1)), size - 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        (ax_, ay_), (bx_, by_), (cx_, cy_) = uv
        den = (by_ - cy_) * (ax_ - cx_) + (cx_ - bx_) * (ay_ - cy_)
        if abs(den) < 1e-9:
            continue
        w0 = ((by_ - cy_) * (gx - cx_) + (cx_ - bx_) * (gy - cy_)) / den
        w1 = ((cy_ - ay_) * (gx - cx_) + (ax_ - cx_) * (gy - cy_)) / den
        w2 = 1 - w0 - w1
        # slightly conservative so chart borders get a ring of valid texels
        eps = 0.75 / max(np.sqrt(abs(den)), 1e-6)
        inside = (w0 >= -eps) & (w1 >= -eps) & (w2 >= -eps)
        if not inside.any():
            continue
        pm = w0[..., None] * p3[0] + w1[..., None] * p3[1] + w2[..., None] * p3[2]
        sub_t = tagmap[y0:y1 + 1, x0:x1 + 1]
        sub_p = posmap[y0:y1 + 1, x0:x1 + 1]
        strict = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        write = inside & ((sub_t < 0) | strict)
        sub_p[write] = pm[write]
        sub_t[write] = TAG_ID[m.ftag[fi]]
    mask = tagmap >= 0
    lit, shd = paint(posmap[mask].astype(np.float64), tagmap[mask], 1.0 / scale)
    out = []
    for col in (lit, shd):
        img = np.zeros((size, size, 3), np.float32)
        img[mask] = col
        filled = mask.copy()
        for _ in range(8):                      # dilate into the padding
            acc = np.zeros_like(img)
            cnt = np.zeros((size, size), np.float32)
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                sh = np.roll(np.roll(img, dy, 0), dx, 1)
                sf = np.roll(np.roll(filled, dy, 0), dx, 1)
                acc += sh * sf[..., None]
                cnt += sf
            new = (~filled) & (cnt > 0)
            img[new] = acc[new] / cnt[new][:, None]
            filled |= new
        bg = hexrgb(PALETTE['skin'][0] if col is lit else PALETTE['skin'][1])
        img[~filled] = bg
        out.append(np.clip(np.rint(img), 0, 255).astype(np.uint8))
    return out[0], out[1], mask


# --------------------------------------------------------------------------
# final vertex buffers
# --------------------------------------------------------------------------
def bone_world_px():
    return {b[0]: P(*b[2]) for b in BONES}


def make_buffers(m, atlas_uv, size):
    cn = m.corner_normals()
    J, W = skin(m)
    key_index = {}
    pos, nrm, uv, jj, ww, src, members = [], [], [], [], [], [], []
    indices = []
    tri_face = []
    for fi, cs in m.triangulate():
        tri_face.append(fi)
        for c in cs:
            vid = m.faces[fi][c]
            n = cn[(fi, c)]
            u, v = atlas_uv[fi][c]
            key = (vid, round(u, 2), round(v, 2), round(float(n[0]), 3), round(float(n[1]), 3), round(float(n[2]), 3))
            if key not in key_index:
                key_index[key] = len(pos)
                pos.append(m.pos[vid])
                nrm.append(n)
                uv.append((u / size, v / size))
                jj.append(J[vid])
                ww.append(W[vid])
                src.append(vid)
                members.append(m.cmembers[(fi, c)])
            indices.append(key_index[key])
    buf = dict(position=np.array(pos, np.float32) * SCALE,
               position_px=np.array(pos, np.float64),
               normal=np.array(nrm, np.float32),
               uv=np.array(uv, np.float32),
               joints=np.array(jj, np.uint8),
               weights=np.array(ww, np.float32),
               indices=np.array(indices, np.uint32),
               src=np.array(src, np.int32),
               members=members,                       # faces averaged into each vertex normal
               tri_face=np.array(tri_face, np.uint16),  # polygon face of each output triangle
               bones_px=np.array([P(*b[2]) for b in BONES]),
               scale=SCALE)                           # metres per px
    buf['info'] = body_info(m, np.array(m.pos), SCALE, 0.0)
    return buf


def probes(m):
    return {a['probe']: i for i, a in enumerate(m.aux) if a and 'probe' in a}


def body_info(m, pos, scale, spread_deg):
    pr = probes(m)
    height = (pos[:, 1].max() - pos[:, 1].min()) * scale
    head = (pos[pr['head_top'], 1] - pos[pr['chin'], 1]) * scale
    return {'height_m': round(float(height), 4), 'head_height_m': round(float(head), 4),
            'heads': round(float(height / head), 2), 'arm_spread_deg': round(float(spread_deg), 2)}


def vertex_normals(m, pos, members):
    """normals of a reshaped body; every vertex averages the same faces as in the default model"""
    fv = np.zeros((len(m.faces), 3))
    for fi, f in enumerate(m.faces):
        p = pos[f]
        fv[fi] = np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)       # Newell: area-weighted normal
    n = np.array([fv[g].sum(axis=0) for g in members])
    return (n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


# --------------------------------------------------------------------------
# shape parameters (see shape_params.py)
# --------------------------------------------------------------------------
def shape_context(m):
    J4, W4 = skin(m)
    nv = len(m.pos)
    Wd = np.zeros((nv, len(BONES)))
    for j in range(4):
        np.add.at(Wd, (np.arange(nv), J4[:, j]), W4[:, j])
    edges = sorted({(min(a, b), max(a, b)) for f in m.faces for a, b in zip(f, f[1:] + f[:1])})
    pos = np.array(m.pos)
    aux = [a or {} for a in m.aux]
    flat, centre = pos.copy(), pos.copy()
    for i, a in enumerate(aux):
        if 'bust' in a:
            centre[i] = a['centre']
            flat[i] = a.get('flat', pos[i])
    ys = [s[0] for s in LEG]
    ex, ey, ez = EAR['c']
    return SP.Context(
        pos, Wd, np.array([P(*b[2]) for b in BONES]), [b[0] for b in BONES],
        [lab[0] for lab in m.label], edges, FLOOR_YPX,
        leg_xc=lambda y: np.interp(y, ys, [s[2] for s in LEG]),
        leg_cz=lambda y: np.interp(y, ys, [(s[4] + s[5]) / 2 for s in LEG]),
        torso_cz=lambda y: np.interp(y, _TY[::-1], [t[4] for t in TORSO][::-1]),
        ear=[a.get('ear', 0) for a in aux], ear_centre=P(ex - 6.0, ey, ez),   # a point inside the head
        bust=['bust' in a for a in aux], bust_flat=flat, bust_centre=centre)


def reshape(m, buf, values=None, warn=print):
    """apply shape parameters; returns a new buffer dict (the default one is not modified)"""
    sh = buf['shape']
    v = SP.resolve(values, warn)
    pos, bones, deg = SP.apply(sh['ctx'], sh['fields'], sh['coef'], v)
    ground = np.array([0.0, pos[:, 1].min(), 0.0])
    pos, bones = pos - ground, bones - ground                   # feet back on the floor
    scale = v['height'] / pos[:, 1].max()
    out = dict(buf)
    out['position_px'] = pos[buf['src']]
    out['position'] = (out['position_px'] * scale).astype(np.float32)
    out['normal'] = vertex_normals(m, pos, buf['members'])
    out['bones_px'] = bones
    out['scale'] = scale
    out['info'] = body_info(m, pos, scale, deg)
    out['values'] = v
    return out


def load_presets(folder):
    """presets/*.json -> [{'name', 'label', 'params'}], sorted by their 'order'"""
    out = []
    if not os.path.isdir(folder):
        return out
    for fn in sorted(os.listdir(folder)):
        if fn.endswith('.json'):
            with open(os.path.join(folder, fn), encoding='utf-8') as f:
                d = json.load(f)
            name = d.get('name') or os.path.splitext(fn)[0]
            params = {k: float(x) for k, x in d.get('params', {}).items() if k in SP.PARAM}
            out.append((d.get('order', 100), name, {'name': name, 'label': d.get('label', name), 'params': params}))
    return [x[2] for x in sorted(out, key=lambda t: t[:2])]


def shape_extras(m, buf, presets=()):
    """what the viewer needs to reshape the model: parameter list, per-target bone offsets"""
    sh = buf['shape']
    scale = buf['scale']
    tindex = {k: i for i, k in enumerate(SP.FIELD_NAMES)}
    params = []
    for p in SP.PARAMS:
        e = {'key': p.key, 'label': p.label, 'group': p.group, 'min': p.lo, 'max': p.hi,
             'default': p.default, 'step': p.step, 'unit': p.unit}
        if p.key in tindex:
            e['target'] = tindex[p.key]
        if p.key in SP.NEG_FIELDS:
            e['target_neg'] = tindex[SP.NEG_FIELDS[p.key]]
        params.append(e)
    targets = []
    for k in SP.FIELD_NAMES:
        T = sh['fields'][k][1]
        bones = {BONES[i][0]: [round(float(x) * scale, 6) for x in T[i]]
                 for i in range(len(BONES)) if np.abs(T[i]).max() > 1e-9}
        targets.append({'name': k, 'bones': bones, 'spread': sh['coef'][k]})
    src = buf['src']
    probe = {k: int(np.nonzero(src == vid)[0][0]) for k, vid in probes(m).items()}
    # tri_face lets a viewer rebuild normals per polygon exactly as vertex_normals() does
    return {'version': 1, 'params': params, 'targets': targets, 'spread_range': list(SP.SPREAD_RANGE),
            'probe': probe, 'presets': list(presets),
            'tri_face': base64.b64encode(buf['tri_face'].astype('<u2').tobytes()).decode('ascii')}


def morph_targets(buf):
    """[(name, per-vertex displacement in metres)] for the default model"""
    sh = buf['shape']
    return [(k, (sh['fields'][k][0][buf['src']] * buf['scale']).astype(np.float32)) for k in SP.FIELD_NAMES]


# --------------------------------------------------------------------------
# exporters
# --------------------------------------------------------------------------
def write_glb(path, buf, png_bytes, name='Sotai5', morphs=None, extras=None):
    """morphs: [(name, (nv, 3) float32 displacement)] exported as morph targets (shape keys)"""
    scale = buf['scale']
    bw = buf['bones_px']
    bin_parts = []
    views = []
    accessors = []

    def add_view(data, target=None):
        off = sum(len(b) for b in bin_parts)
        pad = (-len(data)) % 4
        bin_parts.append(data + b'\x00' * pad)
        v = {'buffer': 0, 'byteOffset': off, 'byteLength': len(data)}
        if target:
            v['target'] = target
        views.append(v)
        return len(views) - 1

    def add_acc(arr, ctype, atype, target=None, minmax=False, normalized=False):
        arr = np.ascontiguousarray(arr)
        view = add_view(arr.tobytes(), target)
        a = {'bufferView': view, 'componentType': ctype, 'count': int(arr.shape[0]), 'type': atype}
        if minmax:
            a['min'] = [float(x) for x in arr.min(axis=0)]
            a['max'] = [float(x) for x in arr.max(axis=0)]
        accessors.append(a)
        return len(accessors) - 1

    nv = len(buf['position'])
    idx = buf['indices'].astype(np.uint16 if nv < 65536 else np.uint32)
    a_idx = add_acc(idx, 5123 if nv < 65536 else 5125, 'SCALAR', 34963)
    a_pos = add_acc(buf['position'], 5126, 'VEC3', 34962, minmax=True)
    a_nrm = add_acc(buf['normal'], 5126, 'VEC3', 34962)
    a_uv = add_acc(buf['uv'], 5126, 'VEC2', 34962)
    a_j = add_acc(buf['joints'], 5121, 'VEC4', 34962)
    a_w = add_acc(buf['weights'], 5126, 'VEC4', 34962)
    ibm = np.zeros((len(BONES), 4, 4), np.float32)
    for i in range(len(BONES)):
        mat = np.eye(4, dtype=np.float32)
        mat[3, :3] = -bw[i] * scale             # column-major: translation in last column
        ibm[i] = mat
    a_ibm = add_acc(ibm.reshape(-1, 16), 5126, 'MAT4')
    v_img = add_view(png_bytes)

    targets, target_names = [], []
    for tname, d in (morphs or []):
        d = np.ascontiguousarray(d, np.float32)
        acc = {'componentType': 5126, 'count': nv, 'type': 'VEC3',
               'min': [float(x) for x in d.min(axis=0)], 'max': [float(x) for x in d.max(axis=0)]}
        moved = np.nonzero(np.abs(d).max(axis=1) > 1e-7)[0]
        if 0 < len(moved) < 0.7 * nv and nv < 65536:
            # sparse accessor: only the vertices that move are stored
            acc['sparse'] = {'count': int(len(moved)),
                             'indices': {'bufferView': add_view(moved.astype(np.uint16).tobytes()),
                                         'componentType': 5123},
                             'values': {'bufferView': add_view(d[moved].tobytes())}}
        else:
            acc['bufferView'] = add_view(d.tobytes(), 34962)
        accessors.append(acc)
        targets.append({'POSITION': len(accessors) - 1})
        target_names.append(tname)

    nodes = []
    for i, (nm, parent, _) in enumerate(BONES):
        t = bw[i] - (bw[BONE_INDEX[parent]] if parent else np.zeros(3))
        nodes.append({'name': nm, 'translation': [float(x) for x in t * scale]})
    for i, (nm, parent, _) in enumerate(BONES):
        if parent:
            nodes[BONE_INDEX[parent]].setdefault('children', []).append(i)
    mesh_node = len(nodes)
    info = buf['info']
    node_extras = {'height_m': info['height_m'], 'heads': info['heads'], 'head_height_m': info['head_height_m']}
    node_extras.update(extras or {})
    nodes.append({'name': name + '_Body', 'mesh': 0, 'skin': 0, 'extras': node_extras})
    root = len(nodes)
    nodes.append({'name': name + '_Armature', 'children': [BONE_INDEX['Hips']]})
    prim = {'attributes': {'POSITION': a_pos, 'NORMAL': a_nrm, 'TEXCOORD_0': a_uv,
                           'JOINTS_0': a_j, 'WEIGHTS_0': a_w},
            'indices': a_idx, 'material': 0, 'mode': 4}
    mesh = {'name': name + '_Body', 'primitives': [prim]}
    if targets:
        prim['targets'] = targets
        mesh['weights'] = [0.0] * len(targets)
        mesh['extras'] = {'targetNames': target_names}
    gltf = {
        'asset': {'version': '2.0', 'generator': '3danimator tools/build_sotai.py'},
        'scene': 0,
        'scenes': [{'name': name, 'nodes': [root, mesh_node]}],
        'nodes': nodes,
        'meshes': [mesh],
        'skins': [{'name': name + '_Rig', 'joints': list(range(len(BONES))),
                   'skeleton': BONE_INDEX['Hips'], 'inverseBindMatrices': a_ibm}],
        'materials': [{'name': 'SotaiSkin', 'pbrMetallicRoughness': {
            'baseColorTexture': {'index': 0}, 'metallicFactor': 0.0, 'roughnessFactor': 0.9}}],
        'textures': [{'sampler': 0, 'source': 0, 'name': 'sotai5_base'}],
        'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071}],
        'images': [{'name': 'sotai5_base', 'bufferView': v_img, 'mimeType': 'image/png'}],
        'accessors': accessors,
        'bufferViews': views,
        'buffers': [{'byteLength': sum(len(b) for b in bin_parts)}],
    }
    js = json.dumps(gltf, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    js += b' ' * ((-len(js)) % 4)
    blob = b''.join(bin_parts)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, 'wb') as f:
        f.write(struct.pack('<4sII', b'glTF', 2, total))
        f.write(struct.pack('<I4s', len(js), b'JSON'))
        f.write(js)
        f.write(struct.pack('<I4s', len(blob), b'BIN\x00'))
        f.write(blob)


def write_obj(path, buf, texname):
    base = os.path.splitext(os.path.basename(path))[0]
    with open(os.path.splitext(path)[0] + '.mtl', 'w') as f:
        f.write(f'newmtl SotaiSkin\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nillum 1\nmap_Kd {texname}\n')
    with open(path, 'w') as f:
        f.write(f'# sotai base body (metres, Y up, facing +Z)\nmtllib {base}.mtl\no {base}\n')
        for p in buf['position']:
            f.write('v %.5f %.5f %.5f\n' % tuple(p))
        for t in buf['uv']:
            f.write('vt %.5f %.5f\n' % (t[0], 1 - t[1]))
        for n in buf['normal']:
            f.write('vn %.4f %.4f %.4f\n' % tuple(n))
        f.write('usemtl SotaiSkin\ns 1\n')
        idx = buf['indices'].reshape(-1, 3) + 1
        for a, b, c in idx:
            f.write(f'f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n')


def png_bytes(arr, key=None):
    bio = io.BytesIO()
    meta = None
    if key:
        meta = PngInfo()
        meta.add_text(TEXTURE_KEY, key)
    Image.fromarray(arr).save(bio, format='PNG', optimize=True, pnginfo=meta)
    return bio.getvalue()


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
MODELS = os.path.join(ROOT, 'models')
TEXTURE_KEY = 'sotai_key'
TEXTURE_FILES = ('sotai5_base.png', 'sotai5_shade.png')


def texture_key(size):
    """textures only depend on this file, so its hash tells whether baked ones are still valid"""
    with open(os.path.abspath(__file__), 'rb') as f:
        return hashlib.sha1(f.read() + str(size).encode()).hexdigest()[:16]


def cached_textures(folder, key):
    out = []
    for fn in TEXTURE_FILES:
        path = os.path.join(folder, fn)
        if not os.path.exists(path):
            return None
        with Image.open(path) as im:
            if getattr(im, 'text', {}).get(TEXTURE_KEY) != key:
                return None
            out.append(np.asarray(im.convert('RGB')))
    return out


def generate(size=2048, verbose=True, cache=MODELS):
    """build the default model.  Returns (mesh, buffers, lit texture, shade texture).
    Baking the textures is the slow part; up-to-date ones in `cache` are reused."""
    m = build()
    atlas_uv, scale = pack_atlas(m, size)
    tex = cached_textures(cache, texture_key(size)) if cache else None
    if tex is None:
        lit, shd, mask = bake_textures(m, atlas_uv, scale, size)
    else:
        lit, shd = tex
    buf = make_buffers(m, atlas_uv, size)
    ctx = shape_context(m)
    fields = SP.build_fields(ctx)
    buf['shape'] = {'ctx': ctx, 'fields': fields, 'coef': SP.spread_coefficients(ctx, fields)}
    if verbose:
        ntri = len(buf['indices']) // 3
        print(f'  vertices {len(m.pos)} (split {len(buf["position"])}), faces {len(m.faces)}, triangles {ntri}')
        print(f'  atlas density {scale:.2f} texel/px, textures {"reused" if tex else "baked"}')
    return m, buf, lit, shd


def parse_sets(pairs):
    out = {}
    for item in pairs or []:
        k, sep, v = item.partition('=')
        if not sep:
            raise SystemExit(f'--set expects KEY=VALUE, got {item!r}')
        out[k.strip()] = float(v)
    return out


def read_preset(path):
    with open(path, encoding='utf-8') as f:
        d = json.load(f)
    params = d.get('params', d)
    return d.get('name') or os.path.splitext(os.path.basename(path))[0], \
        {k: v for k, v in params.items() if isinstance(v, (int, float))}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Build the sotai base body.  Without options the default model is written to models/ '
                    '(with every shape parameter as a shape key).  With --preset / --set a reshaped '
                    'character is written to models/<name>.glb.')
    ap.add_argument('--preset', metavar='FILE', help='JSON file with {"name": ..., "params": {...}}')
    ap.add_argument('--set', metavar='KEY=VALUE', action='append', help='override one parameter (repeatable)')
    ap.add_argument('--name', help='output name for a reshaped character')
    ap.add_argument('--out', metavar='DIR', default=MODELS, help='output folder (default: models/)')
    ap.add_argument('--obj', action='store_true', help='also write an OBJ of a reshaped character')
    ap.add_argument('--list-params', action='store_true', help='print the shape parameters and exit')
    a = ap.parse_args(argv)

    if a.list_params:
        print(f'{"key":<17}{"default":>8}{"min":>7}{"max":>7}  label')
        for p in SP.PARAMS:
            print(f'{p.key:<17}{p.default:>8g}{p.lo:>7g}{p.hi:>7g}  {p.group} / {p.label}'
                  + (f' ({p.unit})' if p.unit else ''))
        return 0

    values, name = {}, a.name
    if a.preset:
        pname, values = read_preset(a.preset)
        name = name or pname
    values.update(parse_sets(a.set))
    custom = bool(a.preset or a.set)
    if custom and (not name or name == 'sotai5'):
        raise SystemExit('give the character a name with --name (sotai5 is the default model)')

    os.makedirs(a.out, exist_ok=True)
    print(f'building {name if custom else "sotai5"} ...')
    m, buf, lit, shd = generate()
    key = texture_key(lit.shape[0])
    if custom:
        out = reshape(m, buf, values)
        changed = {k: v for k, v in out['values'].items() if v != SP.PARAM[k].default}
        write_glb(os.path.join(a.out, name + '.glb'), out, png_bytes(lit), name=name,
                  extras={'sotai_params': changed})
        if a.obj:
            tex = os.path.join(a.out, TEXTURE_FILES[0])
            if not os.path.exists(tex):
                with open(tex, 'wb') as f:
                    f.write(png_bytes(lit, key))
            write_obj(os.path.join(a.out, name + '.obj'), out, TEXTURE_FILES[0])
        i = out['info']
        print(f'  height {i["height_m"]:.2f} m, {i["heads"]:.1f} heads, arms swung out {i["arm_spread_deg"]:.1f} deg')
        print('wrote', os.path.join(a.out, name + '.glb'))
    else:
        for fn, arr in zip(TEXTURE_FILES, (lit, shd)):
            with open(os.path.join(a.out, fn), 'wb') as f:
                f.write(png_bytes(arr, key))
        presets = load_presets(os.path.join(ROOT, 'presets'))
        write_glb(os.path.join(a.out, 'sotai5.glb'), buf, png_bytes(lit),
                  morphs=morph_targets(buf), extras={'sotai': shape_extras(m, buf, presets)})
        write_obj(os.path.join(a.out, 'sotai5.obj'), buf, TEXTURE_FILES[0])
        print(f'  {len(SP.FIELD_NAMES)} shape keys, {len(presets)} presets')
        print('wrote', a.out)
    return 0 if m.nonmanifold == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
