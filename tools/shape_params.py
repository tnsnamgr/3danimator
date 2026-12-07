#!/usr/bin/env python3
"""Body-shape parameters for the sotai base body.

The default model is built once by build_sotai.py.  Every shape parameter is a
displacement field over that model, written in the same reference-pixel space
(Y up):

    vertex' = vertex + sum_k influence_k * D_k[vertex]
    joint'  = joint  + sum_k influence_k * T_k[joint]        influence = value - default

A field is described per bone ("how would a point attached to this bone move?")
and blended with the skin weights.  Limbs therefore stretch along their own
bones, the joints stay inside the mesh, and UVs, texture and skin weights of
the default model stay valid for every reshaped body.

The same fields are exported as morph targets (shape keys) plus per-bone
offsets, which is what the browser viewer blends in real time.

Two parameters are not fields: `height` is a uniform scale applied last, and
`arm_spread` swings the arms out from the body.  Fields that bring the body
closer to the hands (wider hips, thicker arms, ...) add to that swing
automatically through their `spread` coefficient; the sum of those
contributions is never allowed to swing the arms inwards.
"""
from collections import namedtuple

import numpy as np

Param = namedtuple('Param', 'key label group lo hi default step unit')


def _p(key, label, group, lo, hi, default=1.0, step=0.01, unit=''):
    return Param(key, label, group, lo, hi, default, step, unit)


PARAMS = [
    _p('height', '身長', '全体', 0.80, 2.00, 1.50, 0.01, 'm'),
    _p('head_size', '頭の大きさ', '頭・首', 0.60, 1.50),
    _p('head_width', '頭の幅', '頭・首', 0.80, 1.25),
    _p('ear_size', '耳の大きさ', '頭・首', 0.00, 1.80),
    _p('neck_length', '首の長さ', '頭・首', 0.50, 3.00),
    _p('neck_width', '首の太さ', '頭・首', 0.70, 2.50),
    _p('torso_length', '胴の長さ', '胴体', 0.75, 1.40),
    _p('shoulder_width', '肩幅', '胴体', 0.75, 1.50),
    _p('chest_width', '胸郭の幅', '胴体', 0.80, 1.40),
    _p('bust_size', '胸の大きさ', '胴体', 0.00, 2.00),
    _p('waist_width', 'ウエスト', '胴体', 0.70, 1.50),
    _p('hip_width', '腰幅', '胴体', 0.75, 1.40),
    _p('hip_depth', 'お尻の厚み', '胴体', 0.70, 1.50),
    _p('body_depth', '胴の厚み', '胴体', 0.75, 1.40),
    _p('arm_length', '腕の長さ', '腕', 0.60, 1.50),
    _p('arm_thickness', '腕の太さ', '腕', 0.60, 1.80),
    _p('hand_size', '手の大きさ', '腕', 0.60, 1.60),
    _p('arm_spread', '腕の開き', '腕', -8.0, 70.0, 0.0, 0.5, '°'),
    _p('leg_length', '脚の長さ', '脚', 0.50, 1.60),
    _p('thigh_thickness', '太ももの太さ', '脚', 0.65, 1.50),
    _p('calf_thickness', 'ふくらはぎの太さ', '脚', 0.60, 1.50),
    _p('foot_size', '足の大きさ', '脚', 0.60, 1.50),
]
PARAM = {p.key: p for p in PARAMS}
NOT_FIELDS = ('height', 'arm_spread')
# parameters whose decrease is a different shape from the reverse of their increase
NEG_FIELDS = {'bust_size': 'bust_size_neg'}
FIELD_NAMES = [p.key for p in PARAMS if p.key not in NOT_FIELDS] + list(NEG_FIELDS.values())
SPREAD_RANGE = (-8.0, 80.0)        # total arm swing allowed (degrees)
SIDES = (('Left', 1.0), ('Right', -1.0))


def resolve(values=None, warn=print):
    """fill in defaults and clamp to the allowed range"""
    out = {p.key: p.default for p in PARAMS}
    for k, v in (values or {}).items():
        if k not in PARAM:
            if warn:
                warn(f'  unknown parameter ignored: {k}')
            continue
        p = PARAM[k]
        v = float(v)
        c = min(max(v, p.lo), p.hi)
        if c != v and warn:
            warn(f'  {k}={v:g} is outside {p.lo:g}..{p.hi:g}, using {c:g}')
        out[k] = c
    return out


def influences(values):
    """parameter values -> influence per field"""
    out = {}
    for p in PARAMS:
        if p.key in NOT_FIELDS:
            continue
        d = values[p.key] - p.default
        if p.key in NEG_FIELDS:
            out[p.key] = max(d, 0.0)
            out[NEG_FIELDS[p.key]] = max(-d, 0.0)
        else:
            out[p.key] = d
    return out


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def ss(a, b, x):
    """smoothstep from a to b (a may be larger than b)"""
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def stretch(p, a, b):
    """unit stretch of the segment a->b: points slide along it by their distance from a"""
    d = b - a
    length = np.linalg.norm(d)
    d = d / length
    t = np.clip((p - a) @ d, 0.0, length)
    return t[:, None] * d


def perp(p, a, d):
    """part of p - a perpendicular to the unit direction d"""
    v = p - a
    return v - (v @ d)[:, None] * d


def rot_z(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Context:
    """the default model as the fields see it (reference px, Y up)"""

    def __init__(self, P, W, J, bones, kind, edges, floor, leg_xc, leg_cz, torso_cz,
                 ear=None, ear_centre=None, bust=None, bust_flat=None, bust_centre=None):
        self.P = np.asarray(P, float)          # (n, 3) vertices
        self.W = np.asarray(W, float)          # (n, nb) dense skin weights
        self.J = np.asarray(J, float)          # (nb, 3) joints
        self.bone = {nm: i for i, nm in enumerate(bones)}
        self.kind = np.asarray(kind)           # (n,) part name of each vertex
        self.edges = np.asarray(edges, int)    # (m, 2)
        self.floor = float(floor)
        self.leg_xc, self.leg_cz, self.torso_cz = leg_xc, leg_cz, torso_cz
        n = len(self.P)
        self.ear = np.zeros(n) if ear is None else np.asarray(ear, float)      # side sign, 0 = not an ear
        self.ear_centre = ear_centre
        self.bust = np.zeros(n, bool) if bust is None else np.asarray(bust, bool)
        self.bust_flat = bust_flat             # (n, 3) position with the dome pressed flat
        self.bust_centre = bust_centre         # (n, 3) centre of the dome's base
        # shells that ride on the trunk rigidly are evaluated at their anchor point
        self.A = self.P.copy()
        if self.bust.any():
            self.A[self.bust] = bust_centre[self.bust]

    def ypx(self, p):
        return self.floor - p[:, 1]

    def blend(self, G):
        """G: {bone index: fn(points) -> displacement}.  Returns (D, T)."""
        D = np.zeros_like(self.P)
        T = np.zeros_like(self.J)
        for b, fn in G.items():
            w = self.W[:, b]
            nz = w > 0
            if nz.any():
                D[nz] += w[nz, None] * fn(self.A[nz])
            T[b] = fn(self.J[b][None])[0]
        return D, T

    def local(self, mask, disp):
        """a displacement that moves no bone"""
        D = np.zeros_like(self.P)
        D[mask] = disp[mask]
        return D, np.zeros_like(self.J)


# --------------------------------------------------------------------------
# the fields
# --------------------------------------------------------------------------
def build_fields(c):
    """returns {field name: (D (n,3), T (nb,3))} at unit influence"""
    b, J = c.bone, c.J
    nb = len(J)
    up = np.array([0.0, 1.0, 0.0])

    def const(vec):
        vec = np.asarray(vec, float)
        return lambda p: np.tile(vec, (len(p), 1))

    def at(fn, joint):
        return const(fn(J[joint][None])[0])

    def chain(s, names):
        return [b[s + n] for n in names]

    def trunk(fn):
        """a field over the trunk; the arms and the lower legs ride along rigidly"""
        G = {i: fn for i in range(nb)}
        for s, _ in SIDES:
            for i in chain(s, ('UpperArm', 'LowerArm', 'Hand')):
                G[i] = at(fn, b[s + 'UpperArm'])
            for i in chain(s, ('LowerLeg', 'Foot', 'Toes')):
                G[i] = at(fn, b[s + 'LowerLeg'])
        return c.blend(G)

    def limb(names, tail=()):
        """stretch each segment of a bone chain along itself; the last bone only moves"""
        G = {}
        for s, _ in SIDES:
            j = [J[i] for i in chain(s, names)]
            base = np.zeros(3)
            for k, i in enumerate(chain(s, names)):
                if k + 1 < len(names):
                    G[i] = (lambda p, o=base.copy(), a=j[k], e=j[k + 1]: o + stretch(p, a, e))
                    base = base + (j[k + 1] - j[k])
                else:
                    G[i] = const(base)
                    for t in chain(s, tail):
                        G[t] = G[i]
        return c.blend(G)

    def vec(x=None, y=None, z=None, like=None):
        out = np.zeros_like(like)
        for i, comp in enumerate((x, y, z)):
            if comp is not None:
                out[:, i] = comp
        return out

    F = {}
    y_hip = J[b['LeftUpperLeg']][1]
    y_neck = J[b['Neck']][1]
    y_head = J[b['Head']][1]

    # ---- lengths -------------------------------------------------------------
    F['leg_length'] = limb(('UpperLeg', 'LowerLeg', 'Foot'), tail=('Toes',))
    F['arm_length'] = limb(('UpperArm', 'LowerArm', 'Hand'))
    F['torso_length'] = trunk(lambda p: vec(y=np.clip(p[:, 1] - y_hip, 0.0, y_neck - y_hip), like=p))
    neck = lambda p: vec(y=np.clip(p[:, 1] - y_neck, 0.0, y_head - y_neck), like=p)
    F['neck_length'] = c.blend({b['Neck']: neck, b['Head']: neck})

    # ---- head ------------------------------------------------------------------
    F['head_size'] = c.blend({b['Head']: lambda p: p - J[b['Head']]})
    F['head_width'] = c.blend({b['Head']: lambda p: vec(x=p[:, 0], like=p)})
    ec = np.asarray(c.ear_centre, float)
    F['ear_size'] = c.local(c.ear != 0, c.P - ec * np.stack([c.ear, np.ones_like(c.ear), np.ones_like(c.ear)], 1))
    yp = c.ypx(c.P)
    F['neck_width'] = c.local(c.kind == 'torso',
                              vec(x=c.P[:, 0], z=c.P[:, 2], like=c.P) * (1 - ss(323, 331, yp))[:, None])

    # ---- trunk widths (profiles over the reference height, in ypx) ---------------
    def widen(prof, depth=0.0):
        def fn(p):
            k = prof(c.ypx(p))
            return vec(x=p[:, 0] * k, z=(p[:, 2] - c.torso_cz(c.ypx(p))) * k * depth, like=p)
        return trunk(fn)

    F['shoulder_width'] = widen(lambda y: ss(324, 332, y) * (1 - ss(352, 400, y)))
    F['chest_width'] = widen(lambda y: ss(336, 366, y) * (1 - ss(398, 440, y)))
    F['waist_width'] = widen(lambda y: ss(386, 425, y) * (1 - ss(440, 490, y)), depth=0.6)
    F['hip_width'] = widen(lambda y: ss(440, 495, y) * (1 - 0.6 * ss(545, 650, y)))

    def hip_depth(p):
        y = c.ypx(p)
        cz = c.torso_cz(y)
        k = ss(440, 490, y) * (1 - ss(545, 625, y)) * ss(cz + 6, cz - 14, p[:, 2])
        return vec(z=(p[:, 2] - cz) * k, like=p)
    F['hip_depth'] = trunk(hip_depth)

    def body_depth(p):
        y = c.ypx(p)
        return vec(z=(p[:, 2] - c.torso_cz(y)) * ss(326, 336, y) * (1 - ss(520, 600, y)), like=p)
    F['body_depth'] = trunk(body_depth)

    # ---- bust: grows as a scaled dome, shrinks by pressing the dome flat -----------
    d = c.P - c.bust_centre
    F['bust_size'] = c.local(c.bust, d * np.array([0.72, 0.85, 1.12]) + np.array([0.0, -12.0, 0.0]))
    F['bust_size_neg'] = c.local(c.bust, c.bust_flat - c.P)

    # ---- arms ------------------------------------------------------------------------
    G = {}
    for s, _ in SIDES:
        sh, el, wr = (J[i] for i in chain(s, ('UpperArm', 'LowerArm', 'Hand')))
        du = (el - sh) / np.linalg.norm(el - sh)
        dl = (wr - el) / np.linalg.norm(wr - el)
        # keep most of the shoulder cap: full effect from 30 px down the upper arm
        G[b[s + 'UpperArm']] = (lambda p, a=sh, d_=du:
                                perp(p, a, d_) * (0.35 + 0.65 * ss(0, 30, (p - a) @ d_))[:, None])
        G[b[s + 'LowerArm']] = (lambda p, a=el, d_=dl: perp(p, a, d_))
    F['arm_thickness'] = c.blend(G)
    F['hand_size'] = c.blend({b[s + 'Hand']: (lambda p, a=J[b[s + 'Hand']]: p - a) for s, _ in SIDES})

    # ---- legs --------------------------------------------------------------------------
    def thigh(p):
        y = c.ypx(p)
        k = ss(470, 562, y) * (1 - 0.5 * ss(600, 655, y))
        # about the body centre line, so the thighs keep touching instead of crossing
        return vec(x=p[:, 0] * k, z=(p[:, 2] - c.leg_cz(y)) * k, like=p)
    F['thigh_thickness'] = trunk(thigh)

    def calf(p):
        y = c.ypx(p)
        k = ss(655, 712, y) * (1 - ss(736, 826, y))
        return vec(x=(p[:, 0] - np.sign(p[:, 0]) * c.leg_xc(y)) * k, z=(p[:, 2] - c.leg_cz(y)) * k, like=p)
    F['calf_thickness'] = c.blend({i: calf for s, _ in SIDES for i in chain(s, ('UpperLeg', 'LowerLeg', 'Foot'))})
    G = {}
    for s, _ in SIDES:
        ank = J[b[s + 'Foot']]
        G[b[s + 'Foot']] = G[b[s + 'Toes']] = (lambda p, a=ank: p - a)
    F['foot_size'] = c.blend(G)

    assert set(F) == set(FIELD_NAMES), sorted(set(F) ^ set(FIELD_NAMES))
    return {k: F[k] for k in FIELD_NAMES}


# --------------------------------------------------------------------------
# arm swing
# --------------------------------------------------------------------------
def spread_arms(c, P, J, deg):
    """swing both arms out by `deg` about the shoulder joints (linear blend skinning)"""
    P2, J2 = P.copy(), J.copy()
    for s, sign in SIDES:
        ua, la, ha = (c.bone[s + n] for n in ('UpperArm', 'LowerArm', 'Hand'))
        R = rot_z(sign * deg)
        w = c.W[:, ua] + c.W[:, la] + c.W[:, ha]
        nz = w > 0
        P2[nz] += w[nz, None] * ((P[nz] - J[ua]) @ R.T + J[ua] - P[nz])
        for i in (la, ha):
            J2[i] = J[ua] + R @ (J[i] - J[ua])
    return P2, J2


def clearance(c, P):
    """smallest horizontal gap between the left forearm/hand and the body in front view"""
    w = c.W
    b = c.bone
    fore = w[:, b['LeftLowerArm']] + w[:, b['LeftHand']] >= 0.5
    arm_any = sum(w[:, b[s + n]] for s, _ in SIDES for n in ('Shoulder', 'UpperArm', 'LowerArm', 'Hand')) > 0
    ea, eb = c.edges[:, 0], c.edges[:, 1]
    sets = {'arm': fore[ea] & fore[eb], 'body': ~arm_any[ea] & ~arm_any[eb]}
    ya, yb, xa, xb = P[ea, 1], P[eb, 1], P[ea, 0], P[eb, 0]
    lo = min(ya[sets['arm']].min(), yb[sets['arm']].min())
    hi = max(ya[sets['arm']].max(), yb[sets['arm']].max())
    gap = np.inf
    for y in np.arange(lo + 1.0, hi, 2.0):
        cross = (ya - y) * (yb - y) <= 0
        den = np.where(yb == ya, 1.0, yb - ya)
        x = xa + (xb - xa) * np.clip((y - ya) / den, 0.0, 1.0)
        ma, mb = cross & sets['arm'], cross & sets['body']
        if ma.any() and mb.any():
            gap = min(gap, x[ma].min() - x[mb].max())
    return gap


def solve_spread(c, P, J, target):
    """arm swing (degrees) that restores the clearance `target`"""
    lo, hi = -30.0, 85.0
    for _ in range(18):
        mid = (lo + hi) / 2
        if clearance(c, spread_arms(c, P, J, mid)[0]) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def spread_coefficients(c, fields, delta=0.15):
    """degrees of arm swing per unit influence that keep the hands clear of the body"""
    g0 = clearance(c, c.P)
    out = {}
    for k, (D, T) in fields.items():
        plus = solve_spread(c, c.P + delta * D, c.J + delta * T, g0)
        if k in NEG_FIELDS.values() or k in NEG_FIELDS:
            coef = plus / delta                      # one-sided fields
        else:
            minus = solve_spread(c, c.P - delta * D, c.J - delta * T, g0)
            coef = (plus - minus) / (2 * delta)
        out[k] = 0.0 if abs(coef) < 0.25 else round(float(coef), 2)
    return out


def apply(c, fields, coef, values):
    """values: resolved parameter dict.  Returns (P, J, arm swing in degrees)."""
    P, J = c.P.copy(), c.J.copy()
    infl = influences(values)
    auto = 0.0
    for k, w in infl.items():
        if w:
            P += w * fields[k][0]
            J += w * fields[k][1]
            auto += w * coef.get(k, 0.0)
    # the automatic part only ever swings the arms out, never into the body
    deg = values['arm_spread'] + max(auto, 0.0)
    deg = float(min(max(deg, SPREAD_RANGE[0]), SPREAD_RANGE[1]))
    if abs(deg) > 1e-9:
        P, J = spread_arms(c, P, J, deg)
    return P, J, deg
