"""
SW Tomografia, after the per-pair picks: phase-velocity maps c(x, y, f) by
straight-ray tomography of the pair velocities, then Vs(x, y, z) by a 1D
inversion in every cell (scholte.py), written as SEG-Y in the layout of the
SeaView SW Tomografia (vs_3d.sgy, vs_rel_3d.sgy, vs_sens_3d.sgy).

Maps (one per frequency of dispersao_pares.txt):
  Data d_i = c0 / c_i - 1 (relative slowness of pair i; c0 = median of the
  pairs at that frequency). Straight ray between the two nodes:
  d_i = sum_j (L_ij / r_i) m_j, m_j = relative slowness anomaly of cell j.
  The model is m = S u with S a Gaussian of length L (smooth model), and
  minimises |F S u - d|^2 / sd^2 + |u|^2 / sm^2. A second pass drops pairs
  with residual beyond k MAD.
  L (>= lambda / 4, the scale of the Fresnel zone of paths of 1-2.5 lambda)
  and sm are chosen per frequency by 5-fold cross-validation that leaves
  out NODES (every pair touching them): it measures how well the map
  predicts paths at nodes it never saw, so effects local to a node are not
  taken for structure (leaving out random pairs would). Of the (L, sm) whose
  score is within one standard error of the best, the smoothest and weakest
  is taken (one-standard-error rule): the extra detail of the best is not
  distinguishable from noise. sm is at most sm_max (a priori: phase-velocity
  anomalies beyond ~20 % at lambda/4 are not expected in the sediments; at
  0.18-0.20 Hz in S1 the CV alone let the long, along-line pairs build
  +-40 % anomalies). The anomalies are referred to their median
  over the covered cells (edge cells with few rays do not shift the mean).
  A frequency whose
  map predicts less than VR min of the left-out data has no resolvable
  lateral structure: its map stays flat (c0) and it is not used in the cells.
Cells:
  Mean model: the 1D model of inversao_vs.csv (layers, Vp, density, water
  fixed) with Vs re-fitted to c0(f) (the reference curve and the pair median
  differ by a few %), at the frequencies with at least 20 % of the largest
  number of pairs (the median at the edges of the band, with few pairs, is
  biased by the r/lambda selection).
  c_cell(f) = c_mean(f) / (1 + m) where at least `hits` rays cross the cell,
  c_mean = curve of the mean model: the maps give only the anomaly, so a
  cell without anomaly keeps the mean model exactly and vs_rel shows only
  lateral variation. 1D inversion of ln Vs from the mean model, smoothing on
  the change and damping of it (damp): a layer the cell's frequencies hardly
  see (small d ln c / d ln Vs) keeps the mean model instead of taking a large
  change to fit the curve (without it, in S1 the layers below 1.5 km reached
  +-40 % with kernels of 0.02-0.05 at 0.20 Hz).
  Frequencies where c hardly depends on Vs (sum of d ln c / d ln Vs of the
  mean model < ks_min: water and Vp dominate, near f = Vw / 4h) are left out.
  Depth of the sensitivity mask: lambda_max / 2 of the cell.
"""

import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
from scipy import sparse

import scholte

DISP_FILES = ('dispersao_pares.txt', 'dispersao_pares_qc.txt')
CSV_FILE = 'inversao_vs.csv'
MAPS_FILE = 'mapas_velocidade_fase.txt'
CELLS_FILE = 'vs_celulas.txt'
VS_FILES = ('vs_3d.sgy', 'vs_rel_3d.sgy', 'vs_sens_3d.sgy')

# az: None = from the lines; L (in wavelengths) and sm (%) None = cross-validation
DEFAULTS = dict(src='dispersao_pares.txt', cell=500.0, az=None, hits=10, sd=5.0, mad=3.0,
                L=None, sm=None, sm_max=20.0, vr_min=3.0, iters=6, alpha=0.1, nf_min=4,
                dz=10.0, vsmin=30.0, vsmax=4000.0, ks_min=0.5, refit=True, damp=0.2)
L_GRID = (0.25, 0.5, 1.0)              # wavelengths
SM_GRID = (2.5, 5.0, 10.0, 20.0, 40.0)  # %, up to sm_max
MIN_PAIRS = 30
MEAN_PAIRS = 0.2                       # fraction of the largest number of pairs


# ---------------------------------------------------------------- input

def readDispersion(path):
    """ dispersao_pares.txt (SEISPAS or SeaView): the pairs with status ok """
    f = cref = None
    rows, head = [], []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if line.startswith('#'):
                head.append(line.rstrip('\n'))
                continue
            a = line.rstrip('\n').split('\t')
            if a[0] == 'par':
                f = np.array([float(x) for x in a[13:]])
            elif a[0] == 'ref':
                cref = np.array([float(x) if x != 'NaN' else np.nan for x in a[13:]])
            elif len(a) > 13 and a[12] == 'ok':
                rows.append(a)
    if f is None:
        raise ValueError('%s: sem a linha de cabecalho "par ..."' % path)
    if not rows:
        raise ValueError('%s: nenhum par com status ok' % path)
    n = len(rows)
    num = np.array([[float(x) for x in r[5:12]] for r in rows])
    C = np.array([[float(x) if x != 'NaN' else np.nan for x in r[13:13 + len(f)]]
                  for r in rows])
    ints = np.array([[int(float(x)) for x in r[1:5]] for r in rows])
    keys = {}
    na = np.array([keys.setdefault((a, b), len(keys)) for a, b in ints[:, :2]])
    nb = np.array([keys.setdefault((a, b), len(keys)) for a, b in ints[:, 2:4]])
    return dict(path=path, f=f, cref=cref, n=n, par=[r[0] for r in rows],
                la=ints[:, 0], ra=ints[:, 1], lb=ints[:, 2], rb=ints[:, 3],
                xa=num[:, 0], ya=num[:, 1], xb=num[:, 2], yb=num[:, 3], r=num[:, 4],
                azim=num[:, 5], C=C, na=na, nb=nb, nnodes=len(keys), head=head,
                mtime=os.path.getmtime(path))


def nodes(D):
    """ Unique node positions (line, rcv, x, y) of the pairs """
    a = np.c_[D['la'], D['ra'], D['xa'], D['ya']]
    b = np.c_[D['lb'], D['rb'], D['xb'], D['yb']]
    allp = np.r_[a, b]
    _, i = np.unique(allp[:, :2], axis=0, return_index=True)
    return allp[np.sort(i)]


# ---------------------------------------------------------------- grid

class Grid:
    """ Cells aligned with the receiver lines: u along the lines, v across;
    crossline = index along u (1..nu), inline = index along v (1..nv);
    cell k = iv * nu + iu. origin = corner (UTM). """

    def __init__(self, u, origin, cell, nu, nv):
        self.u = np.asarray(u, float)
        self.v = np.array([-self.u[1], self.u[0]])
        self.origin = np.asarray(origin, float)
        self.cell, self.nu, self.nv = float(cell), int(nu), int(nv)
        self.M = self.nu * self.nv

    @property
    def az(self):
        """ Azimuth of u [degrees clockwise from north] """
        return math.degrees(math.atan2(self.u[0], self.u[1])) % 360

    def centres(self):
        iu, iv = np.meshgrid(np.arange(self.nu), np.arange(self.nv))
        uu = (iu.ravel() + 0.5) * self.cell
        vv = (iv.ravel() + 0.5) * self.cell
        return self.origin + uu[:, None] * self.u + vv[:, None] * self.v

    def corners(self):
        """ (X, Y) of the cell corners, shape (nv + 1, nu + 1) """
        iu, iv = np.meshgrid(np.arange(self.nu + 1), np.arange(self.nv + 1))
        P = self.origin + (iu[..., None] * self.cell) * self.u + (iv[..., None] * self.cell) * self.v
        return P[..., 0], P[..., 1]

    def index(self, x, y):
        """ Cell of a point, or -1 outside """
        d = np.array([x, y], float) - self.origin
        iu = int(math.floor(d @ self.u / self.cell))
        iv = int(math.floor(d @ self.v / self.cell))
        if 0 <= iu < self.nu and 0 <= iv < self.nv:
            return iv * self.nu + iu
        return -1

    def ilxl(self, k):
        return k // self.nu + 1, k % self.nu + 1


def lineAxis(D, az=None):
    """ Unit vector along the receiver lines: az (degrees) if given, else the
    mean direction of the pairs on the same line, else the principal axis of
    the nodes. Sign: pointing to +x (east). """
    if az is not None:
        u = np.array([math.sin(math.radians(az)), math.cos(math.radians(az))])
    else:
        same = D['la'] == D['lb']
        if same.sum() >= 3:
            d = np.c_[D['xb'] - D['xa'], D['yb'] - D['ya']][same]
            d /= np.linalg.norm(d, axis=1)[:, None]
            d[d @ d[0] < 0] *= -1
            u = d.mean(axis=0)
        else:
            P = nodes(D)[:, 2:4]
            P = P - P.mean(axis=0)
            w, V = np.linalg.eigh(P.T @ P)
            u = V[:, -1]
        u = u / np.linalg.norm(u)
    if u[0] < -1e-9 or (abs(u[0]) <= 1e-9 and u[1] < 0):
        u = -u
    return u


def makeGrid(D, cell, az=None, xy=None):
    """ Grid over the nodes (xy: (x, y) arrays of all nodes of the subarray,
    else the nodes of the pairs), centred on them """
    u = lineAxis(D, az)
    v = np.array([-u[1], u[0]])
    P = np.c_[xy[0], xy[1]] if xy is not None and len(xy[0]) else nodes(D)[:, 2:4]
    U, V = P @ u, P @ v
    nu = max(1, int(math.ceil((np.ptp(U)) / cell + 1e-9)))
    nv = max(1, int(math.ceil((np.ptp(V)) / cell + 1e-9)))
    u0 = U.min() - 0.5 * (nu * cell - np.ptp(U))
    v0 = V.min() - 0.5 * (nv * cell - np.ptp(V))
    return Grid(u, u0 * u + v0 * v, cell, nu, nv)


def rayMatrix(D, grid, per_cell=20):
    """ F (pairs x cells, sparse): fraction of each straight ray in each cell
    (rows sum to 1), by sampling the ray every cell / per_cell """
    step = grid.cell / per_cell
    ns = np.maximum(2, np.ceil(D['r'] / step).astype(int))
    idx = np.repeat(np.arange(D['n']), ns)
    t = (np.concatenate([np.arange(n) for n in ns]) + 0.5) / np.repeat(ns, ns)
    px = D['xa'][idx] + t * (D['xb'] - D['xa'])[idx] - grid.origin[0]
    py = D['ya'][idx] + t * (D['yb'] - D['ya'])[idx] - grid.origin[1]
    iu = np.clip(np.floor((px * grid.u[0] + py * grid.u[1]) / grid.cell).astype(int),
                 0, grid.nu - 1)
    iv = np.clip(np.floor((px * grid.v[0] + py * grid.v[1]) / grid.cell).astype(int),
                 0, grid.nv - 1)
    return sparse.csr_matrix((1.0 / np.repeat(ns, ns), (idx, iv * grid.nu + iu)),
                             shape=(D['n'], grid.M))


# ---------------------------------------------------------------- maps

def _smoother(grid, L):
    c = grid.centres() - grid.origin
    d2 = ((c[:, None, :] - c[None, :, :]) ** 2).sum(-1)
    S = np.exp(-0.5 * d2 / (L * L))
    return S / S.sum(axis=1, keepdims=True)


def _solve(A, d, sd, sm):
    """ u of min |A u - d|^2 / sd^2 + |u|^2 / sm^2 (A = F S, dense) """
    M = A.shape[1]
    H = A.T @ A / (sd * sd) + np.eye(M) / (sm * sm)
    return np.linalg.solve(H, A.T @ d / (sd * sd))


def _cv(Fs, d, S, sd, sm, test):
    """ Fraction of the variance of the left-out pairs that the map predicts:
    (mean over the folds, its standard error); test: list of boolean masks
    (pairs touching the nodes of each fold) """
    sc = []
    for te in test:
        tr = ~te
        if tr.sum() < 10 or te.sum() < 2:
            continue
        A = Fs[tr] @ S
        e = Fs[te] @ (S @ _solve(A, d[tr], sd, sm)) - d[te]
        v = np.var(d[te])
        if v > 0:
            sc.append(1 - np.var(e) / v)
    if not sc:
        return 0.0, 0.0
    sc = np.array(sc)
    return float(sc.mean()), float(sc.std(ddof=1) / math.sqrt(len(sc))) if len(sc) > 1 else 0.0


def invertMaps(D, grid, F, p, progress=None):
    """ Phase-velocity maps: dict with per frequency (arrays over f) c0,
    L [m], sm [%], cv [%], vr [%], used, rejected, rms_d, rms_r, flat, and
    per frequency x cell m (relative slowness), hits, cov (bool) """
    p = dict(DEFAULTS, **p)
    f = D['f']
    nf, M = len(f), grid.M
    out = dict(f=f, c0=np.full(nf, np.nan), L=np.full(nf, np.nan), sm=np.full(nf, np.nan),
               cv=np.full(nf, np.nan), vr=np.full(nf, np.nan), used=np.zeros(nf, int),
               rejected=np.zeros(nf, int), rms_d=np.full(nf, np.nan),
               rms_r=np.full(nf, np.nan), flat=np.ones(nf, bool), m=np.zeros((nf, M)),
               hits=np.zeros((nf, M), int), cov=np.zeros((nf, M), bool), p=dict(p))
    sd = p['sd'] / 100.0
    nfold = np.random.default_rng(12345).integers(0, 5, D['nnodes'])
    smooth = {}
    for j in range(nf):
        if progress is not None and progress(j, nf) is False:
            return None
        sel = np.flatnonzero(np.isfinite(D['C'][:, j]) & (D['C'][:, j] > 0))
        if len(sel) < MIN_PAIRS:
            continue
        c = D['C'][sel, j]
        c0 = float(np.median(c))
        d = c0 / c - 1
        med = np.median(d)
        mad = 1.4826 * np.median(np.abs(d - med))
        k = np.abs(d - med) <= max(4 * mad, 1e-9) if mad > 0 else np.ones(len(d), bool)
        sel, d = sel[k], d[k]
        gross = int((~k).sum())
        Fs = F[sel].toarray()
        lam = c0 / f[j]
        test = [(nfold[D['na'][sel]] == q) | (nfold[D['nb'][sel]] == q) for q in range(5)]
        # simplest first: longest L, then smallest sm
        cands = [(a, s) for a in sorted(L_GRID if p['L'] is None else (p['L'],), reverse=True)
                 for s in sorted([x for x in SM_GRID if x <= p['sm_max'] + 1e-9] or
                                 [p['sm_max']] if p['sm'] is None else (p['sm'],))]
        scores = []
        for a, s in cands:
            L = max(grid.cell, a * lam)
            key = round(L, 3)
            if key not in smooth:
                smooth[key] = _smoother(grid, L)
            scores.append((L, s) + _cv(Fs, d, smooth[key], sd, s / 100.0, test))
        top = max(scores, key=lambda x: x[2])
        L, s, score, _ = next(x for x in scores if x[2] >= top[2] - top[3])
        S = smooth[round(L, 3)]
        keep = np.ones(len(d), bool)
        for _ in range(2):
            u = _solve(Fs[keep] @ S, d[keep], sd, s / 100.0)
            m = S @ u
            res = Fs @ m - d
            med = np.median(res[keep])
            mad = 1.4826 * np.median(np.abs(res[keep] - med))
            keep = np.abs(res - med) <= p['mad'] * mad if mad > 0 else keep
        hits = np.asarray((F[sel[keep]] > 0).sum(axis=0)).ravel()
        flat = score * 100 < p['vr_min']
        out['c0'][j], out['L'][j], out['sm'][j], out['cv'][j] = c0, L, s, 100 * score
        out['used'][j], out['rejected'][j] = int(keep.sum()), int((~keep).sum()) + gross
        out['rms_d'][j] = float(np.std(d[keep]))
        out['rms_r'][j] = float(np.std(res[keep]))
        v = np.var(d[keep])
        out['vr'][j] = 100 * (1 - np.var(res[keep]) / v) if v > 0 else 0.0
        cov = hits >= p['hits']
        out['flat'][j] = flat
        out['m'][j] = 0.0 if flat or not cov.any() else m - np.median(m[cov])
        out['hits'][j] = hits
        out['cov'][j] = cov
    if progress is not None:
        progress(nf, nf)
    return out


def cellCurves(maps, use=None, base=None):
    """ (nf, M) phase velocity of every cell, NaN where not covered (and, with
    use (nf bool), at the frequencies not used); base: the mean curve the
    anomalies apply to (default c0) """
    c = (maps['c0'] if base is None else np.asarray(base, float))[:, None] / (1 + maps['m'])
    ok = maps['cov'] & np.isfinite(maps['c0'])[:, None]
    if use is not None:
        ok &= np.asarray(use, bool)[:, None]
    return np.where(ok, c, np.nan)


def vsKernel(model, f):
    """ Sum over all layers of d ln c / d ln Vs (Vs x 1.01 everywhere) """
    c = scholte.dispersion(model, f)
    c2 = scholte.dispersion(model.withVs(model.b * 1.01), f, guess=c)
    return (c2 / c - 1) / math.log(1.01)


def meanModel(maps, model, p, use=None):
    """ The 1D model with Vs re-fitted to the pair median c0 (the mean of the
    maps); p['refit'] False: the 1D model as it is. Returns dict(model, c,
    rms, ks (kernel sum per f), use (frequencies for the cells)) """
    p = dict(DEFAULTS, **p)
    f = maps['f']
    ks = vsKernel(model, f)
    if use is None:
        use = np.isfinite(maps['c0']) & ~maps['flat'] & (ks >= p['ks_min'])
    fit = np.isfinite(maps['c0']) & (ks >= p['ks_min']) & \
        (maps['used'] >= MEAN_PAIRS * maps['used'].max())
    out = dict(model=model, ks=ks, use=use, fit=fit, refit=False, rms=np.nan,
               c_start=scholte.dispersion(model, f))
    if p['refit'] and fit.sum() >= 2:
        res = scholte.invert(model, f[fit], maps['c0'][fit], iters=int(p['iters']) + 2,
                             alpha=float(p['alpha']), vs_min=float(p['vsmin']),
                             vs_max=float(p['vsmax']), smooth_change=True, fast=True)
        out.update(model=res.model, refit=True, rms=res.rms)
    out['c'] = scholte.dispersion(out['model'], f)
    return out


# ---------------------------------------------------------------- cells

def startModel(folder):
    """ The inverted 1D model of inversao_vs.csv: dict(model, path, mtime) """
    path = os.path.join(folder, CSV_FILE)
    if not os.path.isfile(path):
        raise ValueError('Sem %s nesta pasta: faca a inversao 1D da curva de referencia.'
                         % CSV_FILE)
    d = scholte.readModelCsv(path)
    return dict(model=d['model'], path=path, mtime=os.path.getmtime(path))


def _modelArrays(m):
    return dict(h=m.h.tolist(), a=m.a.tolist(), b=m.b.tolist(), r=m.r.tolist(),
                hw=m.hw, aw=m.aw, rw=m.rw)


def _invertOne(start, f, c, p):
    res = scholte.invert(start, f, c, iters=int(p['iters']), alpha=float(p['alpha']),
                         vs_min=float(p['vsmin']), vs_max=float(p['vsmax']),
                         smooth_change=True, fast=True, damp=float(p.get('damp', 0.0)))
    return res.model.b, res.c_calc, res.rms


def _tasks(curves, f, p):
    """ Cells with at least nf_min covered frequencies """
    out = []
    for k in range(curves.shape[1]):
        ok = np.isfinite(curves[:, k])
        if ok.sum() >= p['nf_min']:
            out.append(k)
    return out


def invertCells(maps, mean, p, progress=None, workers=None):
    """ Vs of every cell: 1D inversion from the mean model (meanModel) of the
    curve c_mean(f) / (1 + m), at the frequencies mean['use']. Returns dict
    vs (M, n+1) NaN where not inverted, ccalc (nf, M), rms (M), nfu (M),
    lam_max (M), model, use, curves, p; None if progress returned False.
    workers: processes (default: cores - 1; 1 = in this process). """
    p = dict(DEFAULTS, **p)
    f = maps['f']
    model, use = mean['model'], mean['use']
    curves = cellCurves(maps, use, mean['c'])
    M = curves.shape[1]
    nl = len(model.b)
    lam = np.where(np.isfinite(curves), curves / f[:, None], -1.0).max(axis=0)
    out = dict(vs=np.full((M, nl), np.nan), ccalc=np.full((len(f), M), np.nan),
               rms=np.full(M, np.nan), nfu=np.isfinite(curves).sum(0),
               lam_max=np.where(lam > 0, lam, np.nan), model=model, p=dict(p), curves=curves,
               use=None if use is None else np.asarray(use, bool))
    tasks = _tasks(curves, f, p)
    if not tasks:
        return out
    if workers is None:
        workers = max(1, min(len(tasks) // 4, (os.cpu_count() or 2) - 1, 16))
    if getattr(sys, 'frozen', False):
        workers = 1
    if workers > 1:
        done = _parallel(tasks, curves, f, model, p, workers, out, progress)
        if done is None:
            return None
        if done:
            return out
    for i, k in enumerate(tasks):                    # serial (or fallback)
        if progress is not None and progress(i, len(tasks)) is False:
            return None
        ok = np.isfinite(curves[:, k])
        b, cc, rms = _invertOne(model, f[ok], curves[ok, k], p)
        out['vs'][k] = b
        out['ccalc'][ok, k] = cc
        out['rms'][k] = rms
    if progress is not None:
        progress(len(tasks), len(tasks))
    return out


def _parallel(tasks, curves, f, model, p, workers, out, progress):
    """ Worker processes running this file (python tomo3d.py worker in out):
    no multiprocessing, so the app's own script is never re-run. True = done,
    False = could not start (use serial), None = cancelled. """
    tmp = tempfile.mkdtemp(prefix='seispas_tomo3d_')
    chunks = [tasks[i::workers] for i in range(workers)]
    procs, counts, outs = [], [0] * workers, []
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1')
    try:
        for w, ch in enumerate(chunks):
            if not ch:
                continue
            fin = os.path.join(tmp, 'in_%d.npz' % w)
            fout = os.path.join(tmp, 'out_%d.npz' % w)
            np.savez(fin, cells=np.array(ch), f=f, curves=curves[:, ch],
                     model=json.dumps(_modelArrays(model)),
                     p=json.dumps({k: p[k] for k in ('iters', 'alpha', 'vsmin', 'vsmax',
                                                     'damp')}))
            ferr = open(os.path.join(tmp, 'err_%d.txt' % w), 'w')
            pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), 'worker', fin,
                                   fout], stdout=subprocess.PIPE, stderr=ferr,
                                  text=True, env=env, cwd=os.path.dirname(os.path.abspath(__file__)))
            ferr.close()
            pr.errfile = ferr.name
            procs.append(pr)
            outs.append(fout)

            def reader(pr=pr, i=len(procs) - 1):
                for _ in pr.stdout:
                    counts[i] += 1
            threading.Thread(target=reader, daemon=True).start()
    except OSError:
        for pr in procs:
            pr.kill()
        _rmtree(tmp)
        return False
    total = len(tasks)
    try:
        while any(pr.poll() is None for pr in procs):
            if progress is not None and progress(min(sum(counts), total), total) is False:
                for pr in procs:
                    pr.kill()
                return None
            time.sleep(0.1)
        bad = [pr for pr in procs if pr.returncode != 0]
        if bad:
            with open(bad[0].errfile, encoding='utf-8', errors='replace') as fe:
                err = fe.read()[-800:]
            raise RuntimeError('processo de calculo falhou: %s' % err)
        for fout in outs:
            z = np.load(fout)
            for i, k in enumerate(z['cells']):
                out['vs'][k] = z['vs'][i]
                out['ccalc'][:, k] = z['ccalc'][:, i]
                out['rms'][k] = z['rms'][i]
        if progress is not None:
            progress(total, total)
        return True
    finally:
        _rmtree(tmp)


def _rmtree(d):
    try:
        for n in os.listdir(d):
            os.remove(os.path.join(d, n))
        os.rmdir(d)
    except OSError:
        pass


def _workerMain(fin, fout):
    z = np.load(fin)
    mp = json.loads(str(z['model']))
    model = scholte.Model(mp['h'], mp['a'], mp['b'], mp['r'], mp['hw'], mp['aw'], mp['rw'])
    p = json.loads(str(z['p']))
    f, curves, cells = z['f'], z['curves'], z['cells']
    vs = np.full((len(cells), len(model.b)), np.nan)
    cc = np.full((len(f), len(cells)), np.nan)
    rms = np.full(len(cells), np.nan)
    for i in range(len(cells)):
        ok = np.isfinite(curves[:, i])
        b, c, r = _invertOne(model, f[ok], curves[ok, i], p)
        vs[i], cc[ok, i], rms[i] = b, c, r
        print(int(cells[i]), flush=True)
    np.savez(fout, cells=cells, vs=vs, ccalc=cc, rms=rms)


# ---------------------------------------------------------------- output

def depthAxis(model, dz):
    """ Depth below the sea floor of the SEG-Y samples (to 1.2 x the top of
    the half-space) """
    ns = max(2, int(math.ceil(1.2 * model.depth() / dz)))
    return np.arange(ns) * dz


def vsTraces(vs, model, z):
    """ ln Vs interpolated linearly in depth between layer centres
    (constant above the first and below the last), shape (M, len(z)) """
    top = np.r_[0.0, np.cumsum(model.h)]
    zc = np.r_[top[:-1] + 0.5 * model.h, top[-1] + 0.5 * (model.h[-1] if len(model.h) else 1.0)]
    out = np.full((vs.shape[0], len(z)), np.nan)
    for k in range(vs.shape[0]):
        if np.isfinite(vs[k]).all():
            out[k] = np.exp(np.interp(z, zc, np.log(vs[k])))
    return out


def _ebcdic(lines):
    lines = list(lines[:39]) + [''] * (39 - min(39, len(lines))) + ['END TEXTUAL HEADER']
    txt = ''.join(('C%2d %s' % (i + 1, lines[i])).ljust(80)[:80] for i in range(40))
    return txt.encode('cp500')


def writeSegy(path, traces, grid, z, hw, lines):
    """ SEG-Y rev 1, IEEE float (code 5), big endian, one trace per cell
    (inline outer, crossline inner); NaN -> 0 """
    import struct
    M, ns = traces.shape
    dz = z[1] - z[0] if len(z) > 1 else 1.0
    with open(path, 'wb') as fh:
        fh.write(_ebcdic(lines))
        bh = bytearray(400)
        struct.pack_into('>i', bh, 0, 1)                      # job id
        struct.pack_into('>i', bh, 4, 1)                      # line number
        struct.pack_into('>h', bh, 12, 1)                     # traces per ensemble
        struct.pack_into('>h', bh, 16, int(round(dz * 1000)))  # sample interval (dz*1000)
        struct.pack_into('>h', bh, 20, ns)
        struct.pack_into('>h', bh, 24, 5)                     # IEEE float
        struct.pack_into('>h', bh, 26, 1)                     # ensemble fold
        struct.pack_into('>h', bh, 28, 4)                     # sorting: horizontally stacked
        struct.pack_into('>h', bh, 54, 1)                     # metres
        struct.pack_into('>H', bh, 300, 0x0100)               # rev 1
        struct.pack_into('>h', bh, 302, 1)                    # fixed length
        fh.write(bytes(bh))
        C = grid.centres()
        for k in range(M):
            il, xl = grid.ilxl(k)
            th = bytearray(240)
            x, y = int(round(C[k, 0] * 100)), int(round(C[k, 1] * 100))
            struct.pack_into('>i', th, 0, xl)                 # trace in line
            struct.pack_into('>i', th, 4, k + 1)              # trace in file
            struct.pack_into('>i', th, 8, il)                 # field record = inline
            struct.pack_into('>i', th, 12, xl)
            struct.pack_into('>i', th, 20, xl)                # CDP = crossline
            struct.pack_into('>h', th, 28, 1)                 # trace id
            struct.pack_into('>h', th, 70, -100)              # coordinate scalar
            struct.pack_into('>i', th, 72, x)
            struct.pack_into('>i', th, 76, y)
            struct.pack_into('>i', th, 80, x)
            struct.pack_into('>i', th, 84, y)
            struct.pack_into('>h', th, 88, 1)                 # length units: m
            struct.pack_into('>h', th, 108, int(round(hw)))   # delay: sea floor depth
            struct.pack_into('>H', th, 114, ns)
            struct.pack_into('>H', th, 116, int(round(dz * 1000)))
            struct.pack_into('>i', th, 180, x)
            struct.pack_into('>i', th, 184, y)
            struct.pack_into('>i', th, 188, il)
            struct.pack_into('>i', th, 192, xl)
            fh.write(bytes(th))
            tr = np.nan_to_num(np.asarray(traces[k], float), nan=0.0)
            fh.write(tr.astype('>f4').tobytes())


def _segyLines(grid, z, model, what, src, refit):
    dz = z[1] - z[0] if len(z) > 1 else 1.0
    return ['SEISMIC: Vs(x,y,z) from ambient-noise Scholte tomography (SEISPAS, COPPE/UFRJ)',
            'VALUES: %s' % what,
            'DOMAIN: DEPTH below sea surface. Sample interval in header = dz*1000 (read as m)',
            'DZ %.1f m, %d samples, first sample at sea floor %.1f m (delay byte 109)'
            % (dz, len(z), model.hw),
            'GRID: %d inlines (across lines) x %d crosslines (along lines), cell %g m'
            % (grid.nv, grid.nu, grid.cell),
            'INLINE bytes 189 and 9, CROSSLINE bytes 193 and 21, CDP X/Y bytes 181/185',
            'COORD SCALAR -100 (byte 71): X, Y in cm; UTM of the cell centres',
            'AXIS u along lines (%.6f, %.6f), origin UTM (%.2f, %.2f)'
            % (grid.u[0], grid.u[1], grid.origin[0], grid.origin[1]),
            'WATER DEPTH constant from the start model; cells without data = zero traces',
            'VERTICAL: ln Vs interpolated linearly between layer centres (display only)',
            'START MODEL: %s%s' % (CSV_FILE, ', Vs re-fitted to the median of the pairs'
                                   if refit else ''),
            'FORMAT: SEG-Y rev 1, IEEE float 4 bytes (code 5), big endian',
            'DATA: %s' % os.path.basename(src)]


def isSeispasSegy(path):
    """ True if the SEG-Y textual header names SEISPAS """
    try:
        with open(path, 'rb') as fh:
            return 'SEISPAS' in fh.read(3200).decode('cp500', 'replace')
    except OSError:
        return False


def isSeispasText(path):
    try:
        with open(path, encoding='utf-8', errors='replace') as fh:
            return any('SEISPAS' in fh.readline() for _ in range(4))
    except OSError:
        return False


def writeAll(folder, D, grid, maps, cells, mean=None, dz=None):
    """ mapas_velocidade_fase.txt, and with cells (and the mean model of
    meanModel) vs_celulas.txt and the three SEG-Y volumes (sample dz, default
    cells['p']['dz']). Returns the paths written. """
    paths = []
    f = maps['f']
    C = grid.centres()
    curves = cellCurves(maps)
    use = cells['use'] if cells is not None and cells.get('use') is not None else \
        np.ones(len(f), bool)
    path = os.path.join(folder, MAPS_FILE)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('# mapas de velocidade de fase do modo fundamental de Scholte [m/s] por celula '
                 '(NaN = menos de %d raios); SEISPAS %s\n' % (maps['p']['hits'],
                                                            time.strftime('%Y-%m-%d %H:%M:%S')))
        fh.write('# dados: %s; tomografia de raios retos, modelo suave (gaussiana L), L e sigma '
                 'do modelo por validacao cruzada, sigma dos dados %g %%, MAD %g\n'
                 % (D['path'], maps['p']['sd'], maps['p']['mad']))
        fh.write('# grade: %d inlines (v) x %d crosslines (u, ao longo das linhas), celula %g m, '
                 'u = (%.6f, %.6f) (azimute %.2f graus), origem UTM (%.2f, %.2f)\n'
                 % (grid.nv, grid.nu, grid.cell, grid.u[0], grid.u[1], grid.az,
                    grid.origin[0], grid.origin[1]))
        fh.write('# por frequencia: f_hz c0_m_s L_m sigma_modelo_pct VR_validacao_pct pares '
                 'rejeitados plano usada_no_Vs\n')
        for j in range(len(f)):
            fh.write('#   %.4f %.1f %.0f %g %.1f %d %d %s %s\n' % (
                f[j], maps['c0'][j], maps['L'][j], maps['sm'][j], maps['cv'][j],
                maps['used'][j], maps['rejected'][j], 'sim' if maps['flat'][j] else 'nao',
                'sim' if use[j] else 'nao'))
        fh.write('inline\tcrossline\tx\ty\t' + '\t'.join('%.4f' % x for x in f) + '\n')
        for k in range(grid.M):
            il, xl = grid.ilxl(k)
            fh.write('%d\t%d\t%.2f\t%.2f\t%s\n' % (il, xl, C[k, 0], C[k, 1], '\t'.join(
                ('%.1f' % v) if np.isfinite(v) else 'NaN' for v in curves[:, k])))
    paths.append(path)
    if cells is None:
        return paths
    model = cells['model']
    path = os.path.join(folder, CELLS_FILE)
    top = np.r_[0.0, np.cumsum(model.h)]
    refit = bool(mean and mean.get('refit'))
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('# Vs [m/s] por celula: inversao 1D a partir do modelo medio (%s%s; Vp, '
                 'densidade e espessuras fixos); profundidade abaixo do fundo do mar; SEISPAS %s\n'
                 % (CSV_FILE, ' com Vs reajustado a mediana dos pares' if refit else '',
                    time.strftime('%Y-%m-%d %H:%M:%S')))
        fh.write('# frequencias usadas: %s\n' % ' '.join('%.2f' % x for x in f[use]))
        fh.write('# topo das camadas [m]: %s; semi-espaco a partir de %.0f m\n'
                 % (' '.join('%.0f' % t for t in top[:-1]), top[-1]))
        fh.write('inline\tcrossline\tx\ty\tfrequencias\trms_pct\tlambda_max_m\t'
                 + '\t'.join('vs_%d' % (i + 1) for i in range(len(model.h)))
                 + '\tvs_semiespaco\n')
        fh.write('medio\t0\t0\t0\t%d\t%s\t0\t%s\n' % (
            use.sum(), ('%.2f' % (100 * mean['rms'])) if refit else 'NaN',
            '\t'.join('%.1f' % v for v in model.b)))
        for k in range(grid.M):
            if not np.isfinite(cells['vs'][k]).all():
                continue
            il, xl = grid.ilxl(k)
            fh.write('%d\t%d\t%.2f\t%.2f\t%d\t%.2f\t%.0f\t%s\n' % (
                il, xl, C[k, 0], C[k, 1], cells['nfu'][k], 100 * cells['rms'][k],
                cells['lam_max'][k], '\t'.join('%.1f' % v for v in cells['vs'][k])))
    paths.append(path)
    z = depthAxis(model, float(dz or cells['p']['dz']))
    vs = vsTraces(cells['vs'], model, z)
    v1 = vsTraces(model.b[None, :], model, z)[0]
    rel = 100 * (vs / v1[None, :] - 1)
    sens = np.where(np.isfinite(vs) & (z[None, :] < 0.5 * cells['lam_max'][:, None]), 1.0, 0.0)
    for name, tr, what in ((VS_FILES[0], vs, 'Vs [m/s]'),
                           (VS_FILES[1], rel, 'Vs / Vs1D - 1 [%]'),
                           (VS_FILES[2], sens, 'sensitivity mask: 1 above lambda_max/2, 0 below')):
        path = os.path.join(folder, name)
        writeSegy(path, tr, grid, z, model.hw,
                  _segyLines(grid, z, model, what, D['path'], refit))
        paths.append(path)
    return paths


if __name__ == '__main__' and len(sys.argv) == 4 and sys.argv[1] == 'worker':
    _workerMain(sys.argv[2], sys.argv[3])
