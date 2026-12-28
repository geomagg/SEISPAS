"""
Per-pair group velocity of the Scholte fundamental mode by FTAN (SW
Inversion > Inversao de Vs > 2 - FTAN), guided by the reference curve.

Physics (Dziewonski, Bloch & Landisman 1969; Levshin et al. 1972; Bensen et
al. 2007):
  The symmetric correlation of a pair r apart (causal + time-reversed
  acausal side) is passed through narrow Gaussian filters
  G = exp(-alpha ((f - f0) / f0)^2). The envelope of each filtered trace
  (modulus of the analytic signal) peaks at the group time t_g = r / U,
  because the envelope of a narrow-band packet travels at the group velocity
  U = d omega / d k (the oscillations inside it at the phase velocity).
  The peak belongs to the instantaneous frequency there (d phase / dt / 2 pi),
  not to f0: the slope of the spectrum moves it, so U is given at that
  frequency.
  Search window: t_ref (1 -/+ tol) around t_ref = r / U_ref (U of the
  reference curve). Guided modes (U above ~1000 m/s) stay out. The window is
  symmetric in time, so the maximum of pure noise is not pulled to slow or
  fast velocities.

Limits:
  - Group delay in periods n = r f0 / U_ref(f0) >= n_min (3): the envelope is
    +-sqrt(alpha)/pi periods wide (1.4 with alpha 20). With fewer periods it
    overlaps the zero lag and the peak is pulled early (too fast): on S1
    +6 % at 1-2 periods, 0 at 3-4. The rule "r >= 3 lambda" (Bensen et al.
    2007) is this for U ~ c. The Scholte wave has U ~ 0.46 c, so r/lambda
    ~1.4 is enough here. The reference delay (not the measured one) is used,
    so the criterion does not prefer slow picks.
  - The whole window must lie inside the correlation (lag length, 82.7 s on
    S1): a cut window loses its slow side.
  - Peak at an edge of the window: the maximum is outside, rejected.
  - Instantaneous frequency more than 1/sqrt(alpha) from f0 (outside the
    filter): a hole in the spectrum, rejected.
  - SNR: envelope peak / rms of the filtered trace outside the window.
  - No phase-matched filter: windowing a compressed trace keeps group times
    only within the window around the reference, so it would pull U to U_ref.

Output files (same column layout as dispersao_pares.txt, so the map
tomography can read them):
  picks_grupo_pares.txt, grupo_pares.txt.
"""

import math
import os
import time

import numpy as np
import scipy.fft as sfft

import pairpick as pp

PICKS_FILE = 'picks_grupo_pares.txt'
GROUP_FILE = 'grupo_pares.txt'
NFILT = 41                    # Gaussian filters, equally spaced in log f over the band
CHUNK = 60                    # pairs per block (memory ~ CHUNK * NFILT * N * 8 bytes)

DEFAULTS = dict(ref='modelo', fa=0.0, fb=0.0, alpha=20.0, tol=30.0, nmin=3.0, snr=3.0,
                df=0.02)
RUN_KEYS = ('ref', 'fa', 'fb', 'alpha', 'tol')    # changing these needs a new run

OK, SNR_LOW, FINST, EDGE, DELAY, NOWIN = range(6)
CODE_TXT = {OK: 'aceito', SNR_LOW: 'SNR baixo', FINST: 'freq. instantanea fora do filtro',
            EDGE: 'pico na borda da janela', DELAY: 'atraso curto',
            NOWIN: 'janela alem da correlacao'}
STATUS = ('ok', 'SNR', 'sem_pico', 'geometria')
STATUS_TXT = {'ok': 'ok', 'SNR': 'SNR baixo', 'sem_pico': 'sem pico na janela',
              'geometria': 'atraso curto ou janela alem da correlacao'}


def filterFreqs(ref):
    """ Centre frequencies of the filters: NFILT, log-spaced over the band """
    return np.geomspace(ref['fa'], ref['fb'], NFILT)


class _Setup:
    """ FFT grid, filter bank and reference group velocity, shared by all
    pairs """

    def __init__(self, D, ref, p):
        self.nl, self.fs = D['nl'], D['fs']
        self.N = 1 << int(math.ceil(math.log2(2 * (self.nl + 1))))
        f = np.fft.rfftfreq(self.N, 1.0 / self.fs)
        self.f0 = filterFreqs(ref)
        a = p['alpha']
        G = np.exp(-a * ((f[None, :] - self.f0[:, None]) / self.f0[:, None]) ** 2)
        G[:, 0] = 0.0
        self.G = (2.0 * G).astype(np.complex64)        # x 2: one-sided -> analytic signal
        self.t = np.arange(self.nl + 1) / self.fs
        self.tmax = self.t[-1]
        self.Uref = pp.groupVelocity(ref['f'], ref['c'])
        self.U0 = np.interp(self.f0, ref['f'], self.Uref)
        self.ref, self.p = ref, p

    def symmetric(self, two):
        """ (m, 2 nl + 1) correlation -> (m, nl + 1) causal + reversed acausal """
        nl = self.nl
        two = np.asarray(two, float)
        x = two[:, nl:] + two[:, nl::-1]
        x[:, 0] *= 0.5                                  # zero lag counted once
        return x

    def analytic(self, x):
        """ (m, nl + 1) -> (m, NFILT, nl + 1) complex analytic signals """
        m = x.shape[0]
        X = np.fft.rfft(x, self.N).astype(np.complex64)
        S = np.zeros((m, len(self.f0), self.N), np.complex64)
        S[:, :, :X.shape[1]] = X[:, None, :] * self.G[None]
        A = sfft.ifft(S, axis=2, workers=-1)[:, :, :self.nl + 1]
        return A

    def windows(self, r):
        """ (tref, tlo, thi, nowin) of each pair and filter [s] """
        tol = self.p['tol'] / 100.0
        tref = r[:, None] / self.U0[None, :]
        tlo, thi = tref * (1 - tol), tref * (1 + tol)
        nowin = thi > self.tmax - 1.0 / self.f0[None, :]   # one period of margin
        return tref, tlo, thi, nowin

    def peaks(self, A, r):
        """ Envelope peak in the window of every pair and filter: dict of
        (m, NFILT) arrays tg, U, fi, snr, edge, nowin, nref """
        m, nf, nt = A.shape
        E = np.abs(A)
        tref, tlo, thi, nowin = self.windows(r)
        t = self.t[None, None, :]
        win = (t >= tlo[..., None]) & (t <= thi[..., None])
        i = np.where(win, E, -1.0).argmax(2)
        mm, qq = np.meshgrid(np.arange(m), np.arange(nf), indexing='ij')
        il, ir = np.clip(i - 1, 0, nt - 1), np.clip(i + 1, 0, nt - 1)
        e0, el, er = E[mm, qq, i], E[mm, qq, il], E[mm, qq, ir]
        edge = ~win[mm, qq, il] | ~win[mm, qq, ir] | (i == il) | (i == ir) | ~win.any(2)
        den = el - 2 * e0 + er
        with np.errstate(divide='ignore', invalid='ignore'):
            dx = np.where(den < 0, np.clip(0.5 * (el - er) / den, -0.5, 0.5), 0.0)
            tg = (i + dx) / self.fs
            U = np.where(tg > 0, r[:, None] / tg, np.nan)
        ph = np.angle(A[mm, qq, ir] * np.conj(A[mm, qq, il]))
        fi = ph * self.fs / (2 * np.pi * np.maximum(ir - il, 1))
        out = ~win
        cnt = out.sum(2)
        rms = np.sqrt((np.where(out, A.real, 0.0) ** 2).sum(2) / np.maximum(cnt, 1))
        with np.errstate(divide='ignore', invalid='ignore'):
            snr = np.where((cnt >= 20) & (rms > 0), e0 / rms, np.nan)
        return dict(tg=tg, U=U, fi=fi, snr=snr, edge=edge, nowin=nowin,
                    nref=tref * self.f0[None, :])


def pickAll(D, ref, p, progress=None, chunk=CHUNK):
    """ All pairs -> result dict (None if progress returned False): (n,
    NFILT) arrays tg, U, fi, snr, edge, nowin, nref, uref and the codes and
    status of classify() """
    p = dict(DEFAULTS, **p)
    st = _Setup(D, ref, p)
    n, nf = D['n'], len(st.f0)
    keys = ('tg', 'U', 'fi', 'snr', 'nref')
    res = {k: np.full((n, nf), np.nan, np.float32) for k in keys}
    res['edge'] = np.ones((n, nf), bool)
    res['nowin'] = np.ones((n, nf), bool)
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        r = D['r'][c0:c1]
        A = st.analytic(st.symmetric(D['tr'][c0:c1]))
        pk = st.peaks(A, r)
        del A
        for k in keys:
            res[k][c0:c1] = pk[k]
        res['edge'][c0:c1] = pk['edge']
        res['nowin'][c0:c1] = pk['nowin']
        if progress is not None and progress(c1, n) is False:
            return None
    fi = res['fi'].astype(float)
    res['uref'] = np.interp(fi, ref['f'], st.Uref).astype(np.float32)
    res.update(f0=st.f0, ref=ref, p=dict(p), n=n, Uref=st.Uref, zero=D.get('zero'),
               date=time.strftime('%Y-%m-%d %H:%M:%S'))
    classify(res, p)
    return res


def classify(res, p):
    """ Codes of the picks and status of the pairs for the criteria of p
    (minimum delay, SNR): cheap, re-run when only those change """
    p = dict(DEFAULTS, **p)
    ref = res['ref']
    f0 = res['f0'][None, :]
    fi = res['fi']
    code = np.full(fi.shape, OK, np.int8)
    code[~(res['snr'] >= p['snr'])] = SNR_LOW
    bad_fi = ~(np.abs(fi / f0 - 1) <= res['p']['alpha'] ** -0.5) | \
        ~((fi >= ref['f'][0]) & (fi <= ref['f'][-1]))
    code[bad_fi] = FINST
    code[res['edge'] | ~np.isfinite(res['U'])] = EDGE
    code[res['nref'] < p['nmin']] = DELAY
    code[res['nowin']] = NOWIN
    if res.get('zero') is not None:
        code[res['zero']] = NOWIN                  # r = 0: nodes at the same position
    res['code'] = code
    acc = code == OK
    res['n_acc'] = acc.sum(1)
    anyc = lambda c: (code == c).any(1)                # noqa: E731
    status = np.full(res['n'], 'geometria', object)
    status[anyc(EDGE) | anyc(FINST)] = 'sem_pico'
    status[anyc(SNR_LOW)] = 'SNR'
    status[res['n_acc'] > 0] = 'ok'
    res['status'] = status.astype(str)
    with np.errstate(invalid='ignore'):
        s = np.where(acc, res['snr'], np.nan)
        res['pair_snr'] = np.where(acc.any(1), np.nanmax(np.where(acc, s, -np.inf), 1), np.nan)
    res['p'] = dict(res['p'], nmin=p['nmin'], snr=p['snr'], df=p['df'])
    return res


def accepted(res):
    return res['code'] == OK


def grid(res):
    """ Frequency grid of grupo_pares.txt: steps of df over [fa, fb] """
    df = res['p']['df']
    fa, fb = res['ref']['fa'], res['ref']['fb']
    g = np.arange(math.ceil(fa / df - 1e-9) * df, fb + 1e-9, df)
    return g[(g >= fa - 1e-9) & (g <= fb + 1e-9)]


def gridValues(res, g):
    """ (n pairs, len(g)) group velocity on the grid: linear in the
    instantaneous frequency between accepted picks of neighbouring filters;
    an accepted pick alone fills the nearest grid frequency within df/2 """
    n = res['n']
    out = np.full((n, len(g)), np.nan)
    acc = accepted(res)
    fi, U = res['fi'].astype(float), res['U'].astype(float)
    nf = fi.shape[1]
    linked = np.zeros_like(acc)
    for j in range(nf - 1):
        both = acc[:, j] & acc[:, j + 1] & (fi[:, j + 1] > fi[:, j])
        if not both.any():
            continue
        linked[both, j] = linked[both, j + 1] = True
        a, b = fi[both, j], fi[both, j + 1]
        ua, ub = U[both, j], U[both, j + 1]
        idx = np.flatnonzero(both)
        for q, gq in enumerate(g):
            s = (a <= gq) & (gq <= b)
            if s.any():
                w = (gq - a[s]) / (b[s] - a[s])
                out[idx[s], q] = ua[s] + w * (ub[s] - ua[s])
    df = res['p']['df']
    lone = acc & ~linked
    kk, jj = np.nonzero(lone)
    for k, j in zip(kk, jj):
        q = int(np.argmin(np.abs(g - fi[k, j])))
        if abs(g[q] - fi[k, j]) <= 0.5 * df and np.isnan(out[k, q]):
            out[k, q] = U[k, j]
    return out


def gridMedian(res, g, V=None):
    """ Median U of the pairs at each grid frequency (NaN with < 5 pairs) """
    V = gridValues(res, g) if V is None else V
    cnt = np.isfinite(V).sum(0)
    with np.errstate(invalid='ignore'):
        med = np.where(cnt >= 5, np.nanmedian(np.where(cnt >= 5, V, 0.0), 0), np.nan) \
            if V.size else np.full(len(g), np.nan)
    return med, cnt


def pairDetail(D, k, ref, p, umax):
    """ One pair for the FTAN diagram: envelope of every filter (rows
    normalised to 1) resampled on a group-velocity axis 0..umax, the
    band-passed symmetric trace and the window of each filter """
    p = dict(DEFAULTS, **p)
    st = _Setup(D, ref, p)
    r = D['r'][k:k + 1]
    x = st.symmetric(D['tr'][k:k + 1])
    A = st.analytic(x)[0]
    E = np.abs(A)
    ua = np.linspace(umax / 400.0, umax, 400)
    tq = r[0] / ua
    M = np.array([np.interp(tq, st.t, e, left=np.nan, right=np.nan) for e in E])
    with np.errstate(invalid='ignore'):
        mx = np.nanmax(M, 1)
    M = M / np.where(mx > 0, mx, 1.0)[:, None]
    tref, tlo, thi, nowin = st.windows(r)
    return dict(f0=st.f0, u=ua, env=M, ulo=r[0] / thi[0], uhi=r[0] / tlo[0],
                nref=tref[0] * st.f0, nowin=nowin[0], t=st.t, sym=x[0])


def statusCounts(res):
    return {s: int((res['status'] == s).sum()) for s in STATUS}


# ---------------------------------------------------------------- Bessel comparison

def _pairKey(la, ra, lb, rb):
    a, b = (int(la), int(ra)), (int(lb), int(rb))
    return (a, b) if a <= b else (b, a)


def besselFile(folder):
    """ The phase-velocity file of the same subarray (Bessel), or None """
    for name in (pp.DISP_FILE, 'dispersao_pares_qc.txt'):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    return None


def compareBessel(folder, D, res, g, V):
    """ Same pairs, same frequencies: Spearman correlation of ln(U/U_ref)
    (FTAN) with ln(c/c_ref) (Bessel, dispersao_pares.txt). Positive
    correlation = both measure the same path structure. None without the
    Bessel file. """
    path = besselFile(folder)
    if path is None:
        return None
    import tomo3d
    B = tomo3d.readDispersion(path)
    row = {}
    for i in range(B['n']):
        row[_pairKey(B['la'][i], B['ra'][i], B['lb'][i], B['rb'][i])] = i
    kf = [row.get(_pairKey(D['la'][k], D['ra'][k], D['lb'][k], D['rb'][k]), -1)
          for k in range(D['n'])]
    kf = np.asarray(kf)
    has = kf >= 0
    ug = np.interp(g, res['ref']['f'], res['Uref'])
    out = dict(path=path, f=g, n=np.zeros(len(g), int), rho=np.full(len(g), np.nan),
               u_med=np.full(len(g), np.nan), c_med=np.full(len(g), np.nan))
    for q, gq in enumerate(g):
        j = int(np.argmin(np.abs(B['f'] - gq)))
        if abs(B['f'][j] - gq) > 0.006 or not np.isfinite(B['cref'][j]):
            continue
        c = np.full(D['n'], np.nan)
        c[has] = B['C'][kf[has], j] / B['cref'][j]
        u = V[:, q] / ug[q]
        s = np.isfinite(c) & np.isfinite(u) & (c > 0) & (u > 0)
        out['n'][q] = int(s.sum())
        if s.sum() >= 30:
            a, b = np.log(u[s]), np.log(c[s])
            ra = np.argsort(np.argsort(a))
            rb = np.argsort(np.argsort(b))
            out['rho'][q] = float(np.corrcoef(ra, rb)[0, 1])
            out['u_med'][q] = float(np.exp(np.median(a)))
            out['c_med'][q] = float(np.exp(np.median(b)))
    return out


# ---------------------------------------------------------------- files

def write(folder, D, res):
    """ picks_grupo_pares.txt and grupo_pares.txt. Returns the paths. """
    p, ref = res['p'], res['ref']
    acc = accepted(res)
    crit = ('alpha %g (largura relativa %.2f), janela t_ref +-%g%%, atraso >= %g periodos, '
            'SNR >= %g' % (p['alpha'], p['alpha'] ** -0.5, p['tol'], p['nmin'], p['snr']))
    extra = '# SEISPAS %s: pares %s; referência %s' % (res['date'], D['path'], ref['label'])
    paths = []
    path = os.path.join(folder, PICKS_FILE)
    kk, jj = np.nonzero(acc)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('# FTAN: velocidade de grupo da Scholte por par (pico da envoltoria); %s\n'
                 % crit)
        fh.write('# par\tlinha_a\trcv_a\tlinha_b\trcv_b\tdist_m\tazim_graus\tf0_Hz\tfreq_Hz\t'
                 'U_m_s\tU_ref_m_s\tt_grupo_s\tatraso_periodos\tsnr\n')
        for k, j in zip(kk, jj):
            fh.write('%s\t%.1f\t%.1f\t%.5f\t%.5f\t%.1f\t%.1f\t%.2f\t%.2f\t%.2f\n' % (
                pp._pairCols(D, k), D['r'][k], D['azim'][k], res['f0'][j], res['fi'][k, j],
                res['U'][k, j], res['uref'][k, j], res['tg'][k, j], res['nref'][k, j],
                res['snr'][k, j]))
    paths.append(path)
    g = grid(res)
    V = gridValues(res, g)
    ug = np.interp(g, ref['f'], res['Uref'])
    path = os.path.join(folder, GROUP_FILE)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('# velocidade de grupo [m/s] de cada par nas frequências da grade (FTAN; NaN = '
                 'sem valor); referência: %s\n' % ref['path'])
        fh.write('# %s\n' % crit)
        fh.write(extra + '\n')
        fh.write('par\tlinha_a\trcv_a\tlinha_b\trcv_b\tx_a\ty_a\tx_b\ty_b\tdist_m\tazim_graus\t'
                 'snr\tstatus\t' + '\t'.join('%.4f' % x for x in g) + '\n')
        fh.write('ref\t' + '\t'.join(['0'] * 11) + '\treferencia\t'
                 + '\t'.join('%.1f' % x for x in ug) + '\n')
        for k in range(res['n']):
            vals = '\t'.join('NaN' if not np.isfinite(v) else '%.1f' % v for v in V[k])
            sn = res['pair_snr'][k]
            fh.write('%s\t%.2f\t%.2f\t%.2f\t%.2f\t%.1f\t%.1f\t%s\t%s\t%s\n' % (
                pp._pairCols(D, k), D['xa'][k], D['ya'][k], D['xb'][k], D['yb'][k], D['r'][k],
                D['azim'][k], ('%.2f' % sn) if np.isfinite(sn) else 'NaN',
                res['status'][k], vals))
    paths.append(path)
    return paths
