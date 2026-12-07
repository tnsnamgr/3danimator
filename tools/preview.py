#!/usr/bin/env python3
"""Software renderer used to check the generated model against the reference
sheet: orthographic front / side / back views with 2-tone toon shading, laid
out like the reference image.

    python3 tools/preview.py [out.png] [--ref reference.png] [--pose name] [--turn]
                             [--preset file.json] [--set key=value ...]
    python3 tools/preview.py out.png --sheet presets/a.json presets/b.json ...
"""
import math
import os
import sys

import numpy as np
from PIL import Image

import build_sotai as B

LIGHT = np.array([0.0, 0.10, 1.0])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
OUTLINE = np.array([111, 119, 122], float)

VIEWS = {            # name: (screen x of X/Z origin, axis fn)
    'front': 397.5,
    'side': 620.0,
    'back': 850.6,
}


def project(view, pos):
    X, Y, Z = pos[:, 0], pos[:, 1], pos[:, 2]
    sy = B.FLOOR_YPX - Y
    if view == 'front':
        return VIEWS[view] + X, sy, Z, np.array([0, 0, 1.0])
    if view == 'side':
        return VIEWS[view] - Z, sy, X, np.array([1.0, 0, 0])
    if view == 'back':
        return VIEWS[view] - X, sy, -Z, np.array([0, 0, -1.0])
    if view == 'side_r':
        return VIEWS['side'] + Z, sy, -X, np.array([-1.0, 0, 0])
    if isinstance(view, tuple):                 # ('yaw', degrees, screen centre x)
        a = math.radians(view[1])
        c, s = math.cos(a), math.sin(a)
        return view[2] + X * c - Z * s, sy, X * s + Z * c, np.array([s, 0, c])
    raise ValueError(view)


def rasterize(view, pos, nrm, uv, idx, lit_tex, shd_tex, ids, S, W, H, canvas, zbuf, idbuf):
    sx, sy, dep, vdir = project(view, pos)
    sx, sy = sx * S, sy * S
    tris = idx.reshape(-1, 3)
    p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    facing = fn @ vdir > 0
    th, tw = lit_tex.shape[:2]
    for t in np.nonzero(facing)[0]:
        a, b, c = tris[t]
        xs = np.array([sx[a], sx[b], sx[c]])
        ys = np.array([sy[a], sy[b], sy[c]])
        x0, x1 = max(int(math.floor(xs.min())), 0), min(int(math.ceil(xs.max())), W - 1)
        y0, y1 = max(int(math.floor(ys.min())), 0), min(int(math.ceil(ys.max())), H - 1)
        if x1 < x0 or y1 < y0:
            continue
        den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(den) < 1e-9:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / den
        w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / den
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        z = w0 * dep[a] + w1 * dep[b] + w2 * dep[c]
        zb = zbuf[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (z > zb)
        if not upd.any():
            continue
        n = w0[..., None] * nrm[a] + w1[..., None] * nrm[b] + w2[..., None] * nrm[c]
        ndl = n @ LIGHT / (np.linalg.norm(n, axis=-1) + 1e-9)
        tu = w0 * uv[a, 0] + w1 * uv[b, 0] + w2 * uv[c, 0]
        tv = w0 * uv[a, 1] + w1 * uv[b, 1] + w2 * uv[c, 1]
        px = np.clip((tu * tw).astype(int), 0, tw - 1)
        py = np.clip((tv * th).astype(int), 0, th - 1)
        col = np.where((ndl > -0.12)[..., None], lit_tex[py, px], shd_tex[py, px])
        zb[upd] = z[upd]
        canvas[y0:y1 + 1, x0:x1 + 1][upd] = col[upd]
        idbuf[y0:y1 + 1, x0:x1 + 1][upd] = ids[t]


def render(buf, lit, shd, S=2, views=('front', 'side', 'back'), pos=None, nrm=None, tri_ids=None,
           size=1000):
    W = H = size * S
    canvas = np.full((H, W, 3), 255.0)
    pos = buf['position_px'] if pos is None else pos
    nrm = buf['normal'].astype(float) if nrm is None else nrm
    ids = tri_ids if tri_ids is not None else np.zeros(len(buf['indices']) // 3, np.int32)
    fg = np.zeros((H, W), bool)
    for view in views:
        zbuf = np.full((H, W), -1e9)
        idbuf = np.full((H, W), -1, np.int32)
        layer = np.full((H, W, 3), 255.0)
        rasterize(view, pos, nrm, buf['uv'], buf['indices'], lit.astype(float), shd.astype(float),
                  ids, S, W, H, layer, zbuf, idbuf)
        m = idbuf >= 0
        # outline: silhouette + shell changes + depth steps
        e = np.zeros((H, W), bool)
        for dy, dx in ((0, 1), (1, 0)):
            a = idbuf
            b = np.roll(np.roll(idbuf, -dy, 0), -dx, 1)
            za, zb_ = zbuf, np.roll(np.roll(zbuf, -dy, 0), -dx, 1)
            edge = (a != b) | ((np.abs(za - zb_) > 7.0) & (a >= 0) & (b >= 0))
            e |= edge
        if S > 1:
            e2 = e.copy()
            e2 |= np.roll(e, 1, 0) | np.roll(e, 1, 1)
            e = e2
        layer[e & (m | np.roll(m, 1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 0) | np.roll(m, -1, 1))] = OUTLINE
        sel = m | e
        canvas[sel] = layer[sel]
        fg |= m
    return np.clip(canvas, 0, 255).astype(np.uint8), fg


# ---------------------------------------------------------------- posing (LBS)
def rot(axis, deg):
    a = math.radians(deg)
    x, y, z = axis
    c, s = math.cos(a), math.sin(a)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


POSES = {
    'rest': {},
    'walk': {'LeftUpperLeg': ((1, 0, 0), -32), 'LeftLowerLeg': ((1, 0, 0), 28),
             'RightUpperLeg': ((1, 0, 0), 22), 'RightLowerLeg': ((1, 0, 0), 36),
             'LeftUpperArm': ((1, 0, 0), 30), 'RightUpperArm': ((1, 0, 0), -30),
             'LeftLowerArm': ((1, 0, 0), -25), 'RightLowerArm': ((1, 0, 0), -45),
             'Spine': ((0, 1, 0), 6), 'Head': ((0, 1, 0), -8)},
    'tpose': {'LeftUpperArm': ((0, 0, 1), 80), 'RightUpperArm': ((0, 0, 1), -80),
              'LeftLowerArm': ((0, 0, 1), 12), 'RightLowerArm': ((0, 0, 1), -12)},
    # legs apart: the feet turn back flat and the arms clear the thighs
    'wide': {'LeftUpperLeg': ((0, 0, 1), 24), 'RightUpperLeg': ((0, 0, 1), -24),
             'LeftFoot': ((0, 0, 1), -24), 'RightFoot': ((0, 0, 1), 24),
             'LeftUpperArm': ((0, 0, 1), 30), 'RightUpperArm': ((0, 0, 1), -30)},
    'sit': {'LeftUpperLeg': ((1, 0, 0), -85), 'RightUpperLeg': ((1, 0, 0), -85),
            'LeftLowerLeg': ((1, 0, 0), 85), 'RightLowerLeg': ((1, 0, 0), 85),
            'LeftUpperArm': ((0, 0, 1), 25), 'RightUpperArm': ((0, 0, 1), -25),
            'Neck': ((1, 0, 0), 10)},
}


def pose_mesh(buf, pose):
    bw = {b[0]: buf['bones_px'][i] for i, b in enumerate(B.BONES)}
    world = {}
    for nm, parent, _ in B.BONES:
        R = np.eye(4)
        if nm in pose:
            ax, deg = pose[nm]
            R[:3, :3] = rot(np.array(ax, float) / np.linalg.norm(ax), deg)
        T = np.eye(4)
        T[:3, 3] = bw[nm] - (bw[parent] if parent else 0)
        local = T @ R
        world[nm] = world[parent] @ local if parent else local
    mats = []
    for nm, parent, _ in B.BONES:
        inv = np.eye(4)
        inv[:3, 3] = -bw[nm]
        mats.append(world[nm] @ inv)
    mats = np.array(mats)
    P4 = np.concatenate([buf['position_px'], np.ones((len(buf['position_px']), 1))], axis=1)
    out = np.zeros((len(P4), 3))
    nout = np.zeros((len(P4), 3))
    for j in range(4):
        Mj = mats[buf['joints'][:, j]]
        w = buf['weights'][:, j][:, None]
        out += w * np.einsum('nij,nj->ni', Mj, P4)[:, :3]
        nout += w * np.einsum('nij,nj->ni', Mj[:, :3, :3], buf['normal'].astype(float))
    nout /= np.linalg.norm(nout, axis=1, keepdims=True) + 1e-9
    return out, nout


def tri_shell_ids(m, buf):
    """shell id per output triangle (for outlines between shells)"""
    ids = []
    for fi, cs in m.triangulate():
        ids.append(m.fcomp[fi])
    return np.array(ids, np.int32)


def compare(img, fg, ref_path, S):
    ref = Image.open(ref_path).convert('RGB')
    refS = np.asarray(ref.resize((ref.width * S, ref.height * S), Image.LANCZOS)).astype(float)
    ref_fg = refS.min(axis=2) < 243
    region = np.zeros_like(fg)
    region[int(150 * S):int(925 * S), int(285 * S):int(965 * S)] = True
    blend = (refS * 0.5 + img.astype(float) * 0.5)
    diff = np.full(img.shape, 255.0)
    both = fg & ref_fg
    diff[both] = (205, 215, 220)
    diff[ref_fg & ~fg & region] = (225, 60, 60)       # reference only  -> model too small
    diff[fg & ~ref_fg & region] = (50, 90, 230)       # model only      -> model too big
    iou = (both & region).sum() / max(((fg | ref_fg) & region).sum(), 1)
    return blend.astype(np.uint8), diff.astype(np.uint8), iou


def sheet(m, buf, lit, shd, presets, out, S=2, pose='rest'):
    """front and 3/4 view of several characters side by side, at their relative heights"""
    ids = tri_shell_ids(m, buf)
    cells = []
    for name, values in presets:
        b = B.reshape(m, buf, values, warn=None)
        rel = b['scale'] / B.SCALE                      # size relative to the default model
        b = dict(b, position_px=b['position_px'] * rel, bones_px=b['bones_px'] * rel)
        pos, nrm = (b['position_px'], b['normal'].astype(float)) if pose == 'rest' else posed(b, pose)
        img, _ = render(b, lit, shd, S, views=[('yaw', 0, 150), ('yaw', 40, 420)], pos=pos, nrm=nrm,
                        tri_ids=ids, size=1000)
        cells.append(img[:, :600 * S])
    img = np.concatenate(cells, axis=1)
    rows = np.nonzero((img < 250).any(axis=(1, 2)))[0]
    img = img[max(rows.min() - 20 * S, 0):min(rows.max() + 20 * S, img.shape[0])]
    Image.fromarray(img).save(out)
    print('wrote', out)


ARM_ANGLE = {'tpose': 80, 'wide': 30}     # poses that give the arm angle from the modelled rest pose
GROUNDED = ('wide',)                      # poses that keep the feet on the floor


def posed(buf, name):
    """Vertex positions (px) and normals of the body in the named pose."""
    pose = dict(POSES[name])
    out = buf['info'].get('arm_spread_deg', 0.0)      # a reshaped body may already hold its arms out
    if name in ARM_ANGLE and out:
        for bone, sign in (('LeftUpperArm', 1), ('RightUpperArm', -1)):
            pose[bone] = ((0, 0, 1), sign * max(ARM_ANGLE[name] - out, 0))
    pos, nrm = pose_mesh(buf, pose)
    if name in GROUNDED:
        pos[:, 1] += buf['position_px'][:, 1].min() - pos[:, 1].min()
    return pos, nrm


USAGE = """usage: preview.py [OUT.png] [options]

  --pose rest|tpose|wide|walk|sit   pose the skinned mesh
  --turn                       also write OUT_turn.png (four oblique views)
  --ref IMAGE                  compare the silhouette with a reference sheet
  --scale N                    supersampling factor (default 2)
  --preset FILE                reshape with a preset JSON
  --set KEY=VALUE              reshape with one parameter (repeatable)
  --sheet FILE...              line up several presets in one image (last option)"""


def main(argv):
    out = 'preview.png'
    ref = None
    pose = 'rest'
    S = 2
    turn = False
    values = {}
    sheet_files = None
    args = list(argv)
    while args:
        a = args.pop(0)
        if a == '--ref':
            ref = args.pop(0)
        elif a == '--pose':
            pose = args.pop(0)
        elif a == '--scale':
            S = int(args.pop(0))
        elif a == '--turn':
            turn = True
        elif a == '--preset':
            values.update(B.read_preset(args.pop(0))[1])
        elif a == '--set':
            values.update(B.parse_sets([args.pop(0)]))
        elif a == '--sheet':
            sheet_files, args = args, []
        elif a in ('-h', '--help'):
            print(USAGE)
            return
        elif a.startswith('-'):
            sys.exit('unknown option %s\n%s' % (a, USAGE))
        else:
            out = a
    m, buf, lit, shd = B.generate()
    if sheet_files is not None:
        sheet(m, buf, lit, shd, [B.read_preset(f) for f in sheet_files], out, S, pose)
        return
    if values:
        buf = B.reshape(m, buf, values)
    ids = tri_shell_ids(m, buf)
    pos = nrm = None
    if pose != 'rest':
        pos, nrm = posed(buf, pose)
    img, fg = render(buf, lit, shd, S, pos=pos, nrm=nrm, tri_ids=ids)
    Image.fromarray(img).save(out)
    print('wrote', out)
    if turn:
        views = [('yaw', a, 130 + 250 * i) for i, a in enumerate((35, 90 + 55, 180 + 35, -55))]
        img2, _ = render(buf, lit, shd, S, views=views, pos=pos, nrm=nrm, tri_ids=ids)
        Image.fromarray(img2).save(os.path.splitext(out)[0] + '_turn.png')
    if ref:
        blend, diff, iou = compare(img, fg, ref, S)
        base = os.path.splitext(out)[0]
        Image.fromarray(blend).save(base + '_blend.png')
        Image.fromarray(diff).save(base + '_diff.png')
        print('silhouette IoU vs reference: %.3f' % iou)


if __name__ == '__main__':
    main(sys.argv[1:])
