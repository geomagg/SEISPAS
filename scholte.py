""" Scholte-wave dispersion and Vs inversion for the SW Tomografia.

Forward problem: phase velocity c(f) of the fundamental Scholte mode of a 1-D
model (water column with a free surface, elastic layers, half-space).
Inverse problem: Vs of each layer and of the half-space from picked c(f),
with thicknesses, Vp and density fixed.

Physics (P-SV, fields ~ exp(i(kx - wt)), z down):
  motion-stress vector y = (U, W, T, S): ux = U, uz = -iW, sxz = T, szz = iS,
  all real for real k and w; dy/dz = A y in each layer.
  The two solutions that decay into the half-space are carried up to the sea
  floor as their 2x2 minors (compound matrix, Dunkin 1965), which stays stable
  in thick evanescent layers. At the sea floor sxz = 0 and szz/uz must match
  the water column closed by the free surface. The first root of the secular
  function above 0.5 min(Vs) is the fundamental mode.
  The highest trapped velocity is the half-space Vs, NOT the water Vp: at
  wavelengths much longer than the water depth the fundamental mode tends to
  the Rayleigh velocity of the solid and can be faster than the water.

All functions are vectorized with numpy: one call evaluates every frequency
and every trial velocity at once, so the inversion stays fast in Python.
"""

import math
import numpy as np


# minors (i < j) of the components U=0, W=1, T=2, S=3
_PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_IDX = -np.ones((4, 4), dtype=int)
for _p, (_i, _j) in enumerate(_PAIRS):
    _IDX[_i, _j] = _IDX[_j, _i] = _p

# B[p, t] += sign * A[r, q]: the linear map of the compound matrix as a list of
# (p, t, sign, r, q), from d(y1_i y2_j - y1_j y2_i)/dz with dy/dz = A y
_COMPOUND = []
for _p, (_i, _j) in enumerate(_PAIRS):
    for _q in range(4):
        if _q != _j:
            _COMPOUND.append((_p, _IDX[_q, _j], 1 if _q < _j else -1, _i, _q))
        if _q != _i:
            _COMPOUND.append((_p, _IDX[_i, _q], 1 if _i < _q else -1, _j, _q))


class Model:
    """ 1-D model in SI units. Water: hw (0 = no water, free surface on the
    solid), aw, rw. Layers i = 0..n-1: h[i], a[i] (Vp), b[i] (Vs), r[i]
    (density); a, b, r have n+1 values, the last one is the half-space. """

    def __init__(self, h, a, b, r, hw=0.0, aw=1500.0, rw=1030.0):
        self.h = np.asarray(h, float)
        self.a = np.asarray(a, float)
        self.b = np.asarray(b, float)
        self.r = np.asarray(r, float)
        self.hw, self.aw, self.rw = float(hw), float(aw), float(rw)

    def copy(self):
        return Model(self.h.copy(), self.a.copy(), self.b.copy(),
                     self.r.copy(), self.hw, self.aw, self.rw)

    def withVs(self, vs):
        m = self.copy()
        m.b = np.asarray(vs, float).copy()
        return m

    @property
    def n(self):
        return len(self.h)

    def depth(self):
        """ Top of the half-space below the sea floor [m] """
        return float(self.h.sum())

    def maxC(self):
        """ Highest velocity of a trapped mode: the half-space Vs """
        return float(self.b[-1])


def _systemMatrix(a, b, r, w, k, sc):
    """ dy/dz = A y of a solid layer, batched over w, k, sc (same shape);
    stresses scaled by sc = 1000 w c so the entries stay of the same order """
    mu = r * b * b
    lam = r * a * a - 2 * mu
    l2m = lam + 2 * mu
    A = np.zeros(w.shape + (4, 4))
    A[..., 0, 1] = -k
    A[..., 0, 2] = sc / mu
    A[..., 1, 0] = lam * k / l2m
    A[..., 1, 3] = -sc / l2m
    A[..., 2, 0] = (-r * w * w + 4 * k * k * mu * (lam + mu) / l2m) / sc
    A[..., 2, 3] = k * lam / l2m
    A[..., 3, 1] = r * w * w / sc
    A[..., 3, 2] = -k
    return A


def _compound(A):
    B = np.zeros(A.shape[:-2] + (6, 6))
    for p, t, s, i, q in _COMPOUND:
        B[..., p, t] += s * A[..., i, q]
    return B


def _expm(M):
    """ exp(M) of a stack of small matrices: each one scaled by its own 2^-s
    (norm <= 0.5), Taylor series of degree 12, then s squarings. Vectorized
    over the stack (scipy's expm loops matrix by matrix in Python). """
    shp = M.shape
    M = M.reshape((-1,) + shp[-2:])
    nrm = np.abs(M).sum(axis=-1).max(axis=-1)
    s = np.maximum(0, np.ceil(np.log2(np.maximum(nrm, 1e-300) / 0.5))).astype(int)
    X = M * (0.5 ** s)[:, None, None]
    n = shp[-1]
    E = np.broadcast_to(np.eye(n), X.shape).copy()
    T = E.copy()
    for t in range(1, 13):
        T = (T @ X) / t
        E += T
    smax = int(s.max()) if s.size else 0
    for q in range(smax):
        sel = s > q
        if sel.all():
            E = E @ E
        else:
            E[sel] = E[sel] @ E[sel]
    return E.reshape(shp)


def _normalize(m):
    mx = np.max(np.abs(m), axis=-1, keepdims=True)
    return m / np.where(mx > 0, mx, 1.0)


def secular(m, f, c):
    """ Secular function F(f, c) (only its sign and zeros matter), for arrays
    f and c of the same shape (or broadcastable). NaN where c >= half-space Vs. """
    f, c = np.broadcast_arrays(np.asarray(f, float), np.asarray(c, float))
    w = 2 * np.pi * f
    k = w / c
    sc = 1000.0 * w * c
    ah, bh, rh = m.a[-1], m.b[-1], m.r[-1]
    rp2 = k * k - w * w / (ah * ah)
    rs2 = k * k - w * w / (bh * bh)
    bad = (rs2 <= 0) | (rp2 <= 0)
    rp = np.sqrt(np.where(bad, 1.0, rp2))
    rs = np.sqrt(np.where(bad, 1.0, rs2))
    mu = rh * bh * bh
    # half-space solutions decaying with depth (eigenvalues -rp, -rs of A)
    vp = np.stack([k, -rp, -2 * mu * k * rp / sc,
                   (rh * w * w - 2 * mu * k * k) / sc], axis=-1)
    vs = np.stack([rs, -k, -mu * (k * k + rs2) / sc,
                   -2 * mu * k * rs / sc], axis=-1)
    mm = np.stack([vp[..., i] * vs[..., j] - vp[..., j] * vs[..., i]
                   for i, j in _PAIRS], axis=-1)
    mm = _normalize(mm)
    # up through the layers: m(z - h) = exp(-B h) m(z)
    for l in range(m.n - 1, -1, -1):
        h = m.h[l]
        if h <= 0:
            continue
        B = _compound(_systemMatrix(m.a[l], m.b[l], m.r[l], w, k, sc))
        # split very thick layers so that exp() stays far from overflow
        grow = float(np.max(np.abs(B).sum(axis=-1))) if B.size else 0.0
        nsub = max(1, int(math.ceil(grow * h / 200.0)))
        E = _expm(-B * (h / nsub))
        for _ in range(nsub):
            mm = _normalize(np.einsum('...ij,...j->...i', E, mm))
    # water column with a free surface on top
    wf = np.ones_like(w)
    sf = np.zeros_like(w)
    if m.hw > 0:
        H = m.hw
        nu2 = k * k - w * w / (m.aw * m.aw)
        ev = nu2 > 0                                 # evanescent in the water
        nu = np.sqrt(np.where(ev, nu2, 1.0))
        sf_ev = m.rw * w * w * np.tanh(nu * H) / nu / sc    # both / cosh(nu H)
        s = np.sqrt(np.where(ev, 1.0, -nu2))
        sH = s * H
        small = sH < 1e-12
        sf_os = np.where(small, m.rw * w * w * H / sc,
                         m.rw * w * w * np.sin(sH) / np.where(small, 1.0, s) / sc)
        wf = np.where(ev, 1.0, np.cos(sH))
        sf = np.where(ev, sf_ev, sf_os)
    F = wf * mm[..., 5] + sf * mm[..., 3]            # Wf m(T,S) + Sf m(W,T)
    return np.where(bad, np.nan, F)


def dispersion(m, f, step=1.004, tol=1e-7, guess=None, span=0.05):
    """ Fundamental-mode phase velocity at each frequency f: the first sign
    change of F scanning c upward from 0.5 min(Vs) in steps of 0.4 %, refined
    by bisection. NaN where there is no root below the half-space Vs.
    guess: c of a model very close to m (e.g. before a 1 % change of one
    layer, for a Jacobian): only guess x [1/(1+span), 1+span] is scanned,
    ~20x faster; where no root is found there, the full scan is used. """
    f = np.atleast_1d(np.asarray(f, float))
    if guess is not None:
        g = np.broadcast_to(np.asarray(guess, float), f.shape)
        out = np.full(len(f), np.nan)
        ok = np.isfinite(g) & (g > 0)
        if ok.any():
            n = max(3, int(math.ceil(2 * math.log(1 + span) / math.log(step))) + 1)
            ratio = (1 + span) ** np.linspace(-1, 1, n)
            cmax = m.maxC() * (1 - 1e-9)
            out[ok] = _firstRoot(m, f[ok], np.minimum(g[ok][:, None] * ratio[None, :], cmax),
                                 tol)
        need = ~np.isfinite(out)
        if need.any():
            out[need] = dispersion(m, f[need], step, tol)
        return out
    cmax = m.maxC() * (1 - 1e-9)
    cmin = 0.5 * float(m.b.min())
    nc = max(2, int(math.ceil(math.log(cmax / cmin) / math.log(step))) + 1)
    cg = cmin * step ** np.arange(nc)
    cg[-1] = cmax
    cg = np.minimum(cg, cmax)
    return _firstRoot(m, f, np.broadcast_to(cg[None, :], (len(f), nc)), tol)


def _firstRoot(m, f, cg, tol):
    """ First sign change of F along each row of the c grid cg (nf, nc),
    refined by bisection; NaN where there is none """
    F = secular(m, f[:, None], cg)
    ok = np.isfinite(F[:, :-1]) & np.isfinite(F[:, 1:])
    ch = ok & ((F[:, :-1] == 0) | (F[:, :-1] * F[:, 1:] < 0))
    has = ch.any(axis=1)
    j = np.argmax(ch, axis=1)
    out = np.full(len(f), np.nan)
    if not has.any():
        return out
    idx = np.nonzero(has)[0]
    lo = cg[idx, j[idx]]
    hi = cg[idx, j[idx] + 1]
    flo = F[idx, j[idx]]
    fi = f[idx]
    exact = flo == 0
    for _ in range(50):
        if np.all(hi - lo <= tol * hi):
            break
        mid = 0.5 * (lo + hi)
        fm = secular(m, fi, mid)
        left = flo * fm <= 0
        hi = np.where(left, mid, hi)
        lo = np.where(left, lo, mid)
        flo = np.where(left, flo, fm)
    out[idx] = np.where(exact, cg[idx, j[idx]], 0.5 * (lo + hi))
    return out


# ---------------------------------------------------------------- inversion

def initialModel(f, c, n, zmax, vp, rho, hw, aw=1500.0, rw=1030.0):
    """ n layers down to zmax, thicknesses growing geometrically (the first
    ~ lambda_min / 4), Vs from the picks: c ~ 0.9 Vs at depth ~ lambda / 2.5.
    vp and rho: one value for all layers or n+1 values. """
    f = np.asarray(f, float)
    c = np.asarray(c, float)
    lam = c / f
    o = np.argsort(lam)
    lam, cl = lam[o], c[o]
    h1 = min(lam[0] / 4, zmax / n)
    q = 1.0
    if n > 1 and h1 * n < zmax:
        a, b = 1.0001, 10.0
        for _ in range(100):
            q = 0.5 * (a + b)
            if h1 * (q ** n - 1) / (q - 1) > zmax:
                b = q
            else:
                a = q
    h = np.zeros(n)
    vs = np.zeros(n + 1)
    zp, hi = 0.0, h1
    for i in range(n):
        h[i] = max(hi, zmax - zp) if i == n - 1 else hi
        z = zp + h[i]
        vs[i] = np.interp(2.5 * 0.5 * (z + zp), lam, cl) / 0.9
        zp = z
        hi *= q
    vs[n] = max(c.max() / 0.88, vs[n - 1]) * 1.05
    a = np.broadcast_to(np.asarray(vp, float), (n + 1,)).copy()
    r = np.broadcast_to(np.asarray(rho, float), (n + 1,)).copy()
    vs = np.minimum(vs, a / 1.2)
    return Model(h, a, vs, r, hw, aw, rw)


class Result:
    def __init__(self, model, c_calc, c_obs):
        self.model = model
        self.c_calc = c_calc
        miss = ~np.isfinite(c_calc)
        self.n_missing = int(miss.sum())
        e = np.where(miss, 0.0, (c_obs - np.where(miss, 1.0, c_calc)) / c_obs)
        self.rms = float(np.sqrt((e * e).sum() / max(1, len(c_obs) - self.n_missing)))
        self.iters = 0
        self.stop_reason = ''


def invert(start, f, c_obs, iters=15, alpha=0.1, vs_min=30.0, vs_max=4000.0,
           smooth_change=False, progress=None, stop=None, fast=False, damp=0.0):
    """ Vs of every layer and of the half-space from c_obs(f); unknowns
    p = ln Vs; thicknesses, Vp and density fixed. Objective
        (1/N) sum ((c_obs - c(p)) / c_obs)^2 + alpha^2 (1/n) sum (p_i+1 - p_i)^2
    by damped Gauss-Newton (Levenberg-Marquardt), Jacobian by forward
    differences (1 % in Vs), Vs kept in [vs_min, min(vs_max, Vp/1.2)].
    smooth_change: the smoothing acts on ln Vs - ln Vs_start (tomography
    cells, whose start is the 1D reference).
    A frequency where the model has no fundamental mode costs a 50 % residual.
    progress(iter, result) after each iteration; stop() -> True interrupts.
    fast: the Jacobian columns (1 % in one Vs) search the root only near the
    current c (dispersion(guess=...)), ~6x faster per iteration.
    damp: adds damp^2 (1/n) sum (p_i - p_start_i)^2: a layer the data hardly
    see stays at the start (damp 0.1: 10 % in every layer costs as much as
    1 % rms misfit). """
    f = np.asarray(f, float)
    c_obs = np.asarray(c_obs, float)
    np_ = len(f)
    nv = len(start.b)
    hi = np.log(np.minimum(vs_max, start.a / 1.2))
    lo = np.minimum(np.log(vs_min), hi)
    p = np.clip(np.log(start.b), lo, hi)
    ref = p.copy() if smooth_change else np.zeros(nv)
    p0 = p.copy()
    wr = alpha * alpha / max(1, nv - 1)
    wd = damp * damp / nv

    def evaluate(pp, guess=None):
        mm = start.withVs(np.exp(pp))
        if fast and guess is not None:
            # a step of the iteration: search near the current c (+-30 %); a
            # frequency that moved more than 20 % is redone with the full scan
            # so that the root is surely the fundamental mode
            c = dispersion(mm, f, guess=guess, span=0.3)
            far = ~(np.abs(c / guess - 1) <= 0.2)
            if far.any():
                c[far] = dispersion(mm, f[far])
            return Result(mm, c, c_obs)
        return Result(mm, dispersion(mm, f), c_obs)

    def objective(res, pp):
        s = res.rms ** 2 * (np_ - res.n_missing) + 0.25 * res.n_missing
        d = np.diff(pp - ref)
        e = pp - p0
        return s / max(1, np_) + alpha * alpha * float(d @ d) / max(1, nv - 1) + \
            wd * float(e @ e)

    cur = evaluate(p)
    phi = objective(cur, p)
    if progress:
        progress(0, cur)
    mu = 0.01
    why = 'numero maximo de iteracoes'
    it = 0
    D = np.diff(np.eye(nv), axis=0)                  # first differences
    for it in range(1, iters + 1):
        if stop and stop():
            why = 'interrompida'
            it -= 1
            break
        base = cur.c_calc
        J = np.zeros((np_, nv))
        dp = 0.01
        for j in range(nv):
            pp = p.copy()
            step = dp if pp[j] + dp <= hi[j] else -dp
            pp[j] += step
            c2 = dispersion(start.withVs(np.exp(pp)), f,
                            guess=base if fast else None)
            good = np.isfinite(c2) & np.isfinite(base)
            J[:, j] = np.where(good, -(np.where(good, c2, 0) - np.where(good, base, 0))
                               / step / c_obs, 0.0)
        r = np.where(np.isfinite(base), (c_obs - np.where(np.isfinite(base), base, 0)) / c_obs, 0.0)
        A = J.T @ J / np_ + wr * (D.T @ D) + wd * np.eye(nv)
        g = -(J.T @ r) / np_ - wr * (D.T @ (D @ (p - ref))) - wd * (p - p0)
        accepted = False
        tr = max(np.trace(A) / nv, 1e-12)
        for _ in range(8):
            Bm = A + mu * np.diag(np.diag(A) + 1e-3 * tr)
            try:
                d = np.linalg.solve(Bm, g)
            except np.linalg.LinAlgError:
                mu *= 10
                continue
            dmax = np.abs(d).max()
            sc = 0.5 / dmax if dmax > 0.5 else 1.0    # at most x1.65 in Vs per iteration
            pn = np.clip(p + sc * d, lo, hi)
            trial = evaluate(pn, cur.c_calc)
            phin = objective(trial, pn)
            if trial.n_missing <= cur.n_missing and phin < phi:
                gain = (phi - phin) / phi
                p, cur, phi = pn, trial, phin
                accepted = True
                mu = max(1e-6, mu / 3)
                if gain < 1e-4:
                    why = 'convergiu'
                break
            mu *= 10
        if progress:
            progress(it, cur)
        if not accepted:
            why = 'convergiu (sem melhora)'
            break
        if why == 'convergiu':
            break
    cur.iters = min(it, iters)
    cur.stop_reason = why
    return cur


# ------------------------------------------- inversao_vs.csv (same as SeaView)

def readModelCsv(path):
    """ Reads an inversao_vs.csv (written by SEISPAS or by the SeaView Vs
    inversion window). Returns dict with model (inverted Vs), start (initial
    Vs), f, c_pick, alpha and the header text. """
    import re
    hw, aw, rw, alpha = 0.0, 1500.0, 1030.0, None
    layers, curve, head = [], [], []
    sec = None
    with open(path, encoding='utf-8') as fp:
        for line in fp:
            s = line.strip()
            if not s:
                continue
            if s.startswith('#'):
                head.append(s)
                mo = re.search(r"mina d'?.?gua\s*([\d.]+)\s*m.*?Vp .?gua\s*([\d.]+).*?gua\s*([\d.]+)\s*kg", s)
                if mo:
                    hw, aw, rw = map(float, mo.groups())
                mo = re.search(r'suaviza..o\s*([\d.]+)', s)
                if mo:
                    alpha = float(mo.group(1))
                continue
            if s.startswith('camada'):
                sec = 'model'
                continue
            if s.startswith('frequencia'):
                sec = 'curve'
                continue
            cols = s.split(',')
            if sec == 'model':
                layers.append(cols)
            elif sec == 'curve':
                curve.append([float(x) if x else np.nan for x in cols])
    h, a, r, v0, v1 = [], [], [], [], []
    for cols in layers:
        if cols[0].startswith('semi'):
            pass
        else:
            h.append(float(cols[3]))
        a.append(float(cols[4]))
        r.append(float(cols[5]))
        v0.append(float(cols[6]))
        v1.append(float(cols[7]))
    cv = np.array(curve) if curve else np.zeros((0, 4))
    model = Model(h, a, v1, r, hw, aw, rw)
    return dict(model=model, start=model.withVs(v0), f=cv[:, 0], c_pick=cv[:, 1],
                alpha=alpha, header=head)


def writeModelCsv(path, title, start, res, f, c_pick, c_start, alpha):
    """ Writes inversao_vs.csv in the SeaView layout, so both apps read it """
    m = res.model
    with open(path, 'w', encoding='utf-8') as fp:
        fp.write('# Inversao de Vs (Vp e densidade fixos) - %s\n' % title)
        fp.write("# lâmina d'água %.1f m, Vp água %.1f m/s, ρ água %.1f kg/m3; "
                 'erro RMS %.3f%%; %s, %d iterações; suavização %g\n'
                 % (m.hw, m.aw, m.rw, 100 * res.rms, res.stop_reason, res.iters, alpha))
        fp.write('# modelo: profundidades abaixo do fundo do mar\n')
        fp.write('camada,topo_m,base_m,espessura_m,Vp_m_s,densidade_kg_m3,'
                 'Vs_inicial_m_s,Vs_invertido_m_s\n')
        z = 0.0
        for i in range(m.n):
            fp.write('%d,%.2f,%.2f,%.2f,%.1f,%.1f,%.1f,%.1f\n'
                     % (i + 1, z, z + m.h[i], m.h[i], m.a[i], m.r[i], start.b[i], m.b[i]))
            z += m.h[i]
        fp.write('semi-espaco,%.2f,,,%.1f,%.1f,%.1f,%.1f\n'
                 % (z, m.a[-1], m.r[-1], start.b[-1], m.b[-1]))
        fp.write('\n# curva: picks e velocidade de fase calculada pelo modelo invertido\n')
        fp.write('frequencia_Hz,c_pick_m_s,c_inicial_m_s,c_calculada_m_s\n')
        for i in range(len(f)):
            fp.write('%.5f,%.2f,%s,%s\n' % (
                f[i], c_pick[i],
                '' if not np.isfinite(c_start[i]) else '%.2f' % c_start[i],
                '' if not np.isfinite(res.c_calc[i]) else '%.2f' % res.c_calc[i]))
