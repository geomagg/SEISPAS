"""
Per-pair phase-velocity picks of the Scholte fundamental mode (SW Inversion,
after the reference curve and its 1D inversion).

Physics (diffuse field; Aki 1957, Ekstrom et al. 2009):
  The real part of the cross-spectrum of two receivers r apart (the even part
  of their correlation) is ~ J0(2 pi f r / c(f)). Its zero crossings f_j lie
  on zeros z_n of J0, so c(f_j) = 2 pi f_j r / z_n. Which n is not known
  (crossings below the band are not seen): Re S goes from + to - at the odd
  zeros (z1, z3, ...) and from - to + at the even ones, and of the zeros of
  that parity the one nearest to the reference phase 2 pi f_j r / c_ref(f_j)
  is taken.
  Phase-matched filter (Herrin & Goforth 1977; Levshin & Ritzwoller 2001): each
  side of the correlation is compressed with the reference phase
  exp(+i k_ref r), windowed |t| <= Tw and decompressed. What does not follow the fundamental
  mode (guided modes faster than the water, noise) is removed.

Limits:
  - r/lambda >= ~1: below it there are few crossings and the bias from a
    non-uniform noise field is large.
  - Two zeros of the same parity give velocities ~ 1/(r/lambda) apart, so
    the tolerance can only reject a wrong branch while r/lambda < 1/(2 tol).
    Beyond that, whenever the true c is more than 1/(2 r/lambda) away from
    the reference the pick jumps to the reference's branch (cycle skip):
    r/lambda max, by default 1/(2 tol).
  - The matched filter needs |r/c - r/c_ref| < Tw.
  - At a crossing r/lambda = r f / c = z_n / (2 pi) exactly, so r/lambda
    limits are limits on n: 1 to 2.5 keeps z3, z4, z5.
  - Consecutive zeros of J0 are ~pi apart in x = 2 pi f r / c, i.e.
    Delta f ~ U / (2 r) (U = group velocity). Crossings much closer than that
    (< 0.5 U / 2r) are noise, and n must grow from one crossing to the next:
    both are rejected (on S1 the spacing peaks at 1.0 U / 2r, 3 % below 0.5).

Output files (same layout as the SeaView SW Inversion, so both read them):
  picks_pares.txt, dispersao_pares.txt, assimetria_pares.txt.
"""

import math
import os
import time

import numpy as np
from scipy.special import jn_zeros

import noise
import scholte

PAIRS_FILE = 'pares.cseis'
CSV_FILE = 'inversao_vs.csv'
CURVE_FILE = 'curva_referencia.txt'
PICKS_FILE = 'picks_pares.txt'
DISP_FILE = 'dispersao_pares.txt'
ASYM_FILE = 'assimetria_pares.txt'
QC_FILES = ('dispersao_pares_qc.txt', 'qc_estado.txt')

REF_SOURCES = [('modelo', 'modelo invertido (%s)' % CSV_FILE),
               ('curva', 'curva de referencia (picks, %s)' % CURVE_FILE)]
STATUS = ('ok', 'SNR', 'sem_cruzamentos', 'longe_da_referência')

# rl_max: None = automatic 1/(2 tol); 0 = no limit. snr 3: on S1 the scatter
# of the picks (r/lambda 1-2.5) is the same for SNR 3-10 and grows below 3
DEFAULTS = dict(ref='modelo', fa=0.0, fb=0.0, pmf=True, tw=5.0, tol=20.0,
                rl_min=1.0, rl_max=None, snr=3.0, df=0.02)
RUN_KEYS = ('ref', 'fa', 'fb', 'pmf', 'tw')      # changing these needs a new run

# pick codes
OK, TOL, RL_MIN, RL_MAX, CLOSE, SEQ = 0, 1, 2, 3, 4, 5
CODE_TXT = {OK: 'aceito', TOL: 'longe da referencia', RL_MIN: 'r/lambda baixo',
            RL_MAX: 'r/lambda alto', CLOSE: 'cruzamentos proximos demais',
            SEQ: 'indice de J0 fora de sequencia'}
SPACING_MIN = 0.5          # crossing spacing / (U / 2r) below this: noise

_Z = None


def j0Zeros(n=1200):
    """ First n zeros of J0 (enough for 2 pi f r / c up to ~3800) """
    global _Z
    if _Z is None or len(_Z) < n:
        _Z = jn_zeros(0, n)
    return _Z


def rlMax(p):
    """ The r/lambda limit in use: p['rl_max'] or 1/(2 tol) """
    v = p.get('rl_max')
    if v is None:
        return 1.0 / (2.0 * max(p['tol'], 1e-3) / 100.0)
    return float(v) if v > 0 else np.inf


# ---------------------------------------------------------------- reference

def readCurvePicks(folder):
    """ (f, c) of curva_referencia.txt, sorted by f """
    rows = []
    with open(os.path.join(folder, CURVE_FILE), encoding='utf-8') as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith('#') or s.startswith('f_hz'):
                continue
            a = s.split('\t')
            try:
                rows.append((float(a[0]), float(a[1])))
            except (ValueError, IndexError):
                pass
    rows.sort()
    a = np.array(rows, float).reshape(-1, 2)
    return a[:, 0], a[:, 1]


def monotonicWarnings(f, c):
    """ The fundamental Scholte mode has c falling with f (normal
    dispersion): steps where c rises by more than 1 % """
    out = []
    for i in range(len(f) - 1):
        if c[i + 1] > 1.01 * c[i]:
            out.append('c sobe de %.0f para %.0f m/s entre %.3f e %.3f Hz' % (
                c[i], c[i + 1], f[i], f[i + 1]))
    return out


def reference(folder, source='modelo', fa=0.0, fb=0.0, n=240):
    """ Reference phase velocity on a fine grid of [fa, fb] (0 = the band of
    the picks): dict(f, c, fa, fb, source, path, label, warn, band_picks).
    'modelo': fundamental mode of the inverted model of inversao_vs.csv;
    'curva': the picks of curva_referencia.txt, slowness linear in f. """
    warn = []
    if source == 'modelo':
        path = os.path.join(folder, CSV_FILE)
        if not os.path.isfile(path):
            raise ValueError('Sem %s nesta pasta: faca a inversao 1D ou use a curva de '
                             'referencia.' % CSV_FILE)
        d = scholte.readModelCsv(path)
        fp = np.sort(np.asarray(d['f'], float))
        fp = fp[np.isfinite(fp)]
        if not len(fp) and not (fa > 0 and fb > fa):
            raise ValueError('%s sem a curva dos picks: de a banda (f de ... a ...).' % CSV_FILE)
        band = (float(fp[0]), float(fp[-1])) if len(fp) else (fa, fb)
        fa = fa if fa > 0 else band[0]
        fb = fb if fb > 0 else band[1]
        if not fb > fa:
            raise ValueError('Banda da referencia vazia (%.3f a %.3f Hz).' % (fa, fb))
        f = np.linspace(fa, fb, n)
        c = scholte.dispersion(d['model'], f)
        if np.isnan(c).any():
            bad = f[np.isnan(c)]
            raise ValueError('O modelo invertido nao tem modo fundamental de %.3f a %.3f Hz '
                             '(acima do Vs do semi-espaco): estreite a banda.'
                             % (bad.min(), bad.max()))
        if fa < band[0] - 1e-6 or fb > band[1] + 1e-6:
            warn.append('banda %.3f-%.3f Hz alem dos picks da inversao (%.3f-%.3f Hz): o modelo '
                        'ali nao foi ajustado a dados' % (fa, fb, band[0], band[1]))
        label = 'modelo invertido (%s), %.3f-%.3f Hz' % (CSV_FILE, fa, fb)
    else:
        path = os.path.join(folder, CURVE_FILE)
        if not os.path.isfile(path):
            raise ValueError('Sem %s nesta pasta: pique a curva de referencia.' % CURVE_FILE)
        fp, cp = readCurvePicks(folder)
        if len(fp) < 2:
            raise ValueError('A curva de referencia precisa de pelo menos 2 picks.')
        band = (float(fp[0]), float(fp[-1]))
        fa = max(fa, band[0]) if fa > 0 else band[0]
        fb = min(fb, band[1]) if fb > 0 else band[1]
        if not fb > fa:
            raise ValueError('Banda da referencia vazia (%.3f a %.3f Hz).' % (fa, fb))
        f = np.linspace(fa, fb, n)
        c = 1.0 / np.interp(f, fp, 1.0 / cp)
        warn += monotonicWarnings(fp, cp)
        label = 'curva de referencia (%d picks), %.3f-%.3f Hz' % (len(fp), fa, fb)
    return dict(f=f, c=c, fa=float(fa), fb=float(fb), source=source, path=path,
                label=label, warn=warn, band_picks=band)


def groupVelocity(f, c):
    """ U = d omega / d k of the reference """
    om = 2 * np.pi * f
    k = om / c
    with np.errstate(divide='ignore', invalid='ignore'):
        U = np.gradient(om, k)
    U = np.where(np.isfinite(U) & (U > 0), U, c)
    return U


# ---------------------------------------------------------------- pairs

def loadPairs(folder):
    """ pares.cseis of a subarray folder (traces stay on disk) """
    path = os.path.join(folder, PAIRS_FILE)
    tr, fs, h = noise.readCseis(path, mmap=True)
    n, ns = tr.shape
    if ns % 2 == 0:
        raise ValueError('%s: os tracos deveriam ter 2 nl + 1 amostras (lag -nl..nl)' % path)

    def col(name, default=0.0):
        return np.asarray(h[name], float) if name in h else np.full(n, default)
    r = col('offset')
    zero = ~(r > 0)
    if zero.all():
        raise ValueError('%s: cabecalho offset (distancia do par) ausente ou zero' % path)
    # r = 0: two nodes at the same position (on LIBRA, a line file that is a
    # copy of another): no dispersion there, the pair is left out
    return dict(path=path, tr=tr, fs=float(fs), nl=(ns - 1) // 2, n=n, r=r, zero=zero,
                azim=col('azim'), trc=col('trcno', 0).astype(int) if 'trcno' in h
                else np.arange(1, n + 1),
                la=col('line_a').astype(int), ra=col('rcv_a').astype(int),
                lb=col('line_b').astype(int), rb=col('rcv_b').astype(int),
                xa=col('sou_x'), ya=col('sou_y'), xb=col('rec_x'), yb=col('rec_y'),
                mtime=os.path.getmtime(path))


class _Setup:
    """ FFT grid, band taper, reference wavenumber and lag window, shared by
    all pairs """

    def __init__(self, D, ref, p):
        self.nl, self.fs = D['nl'], D['fs']
        self.N = 1 << int(math.ceil(math.log2(8 * (self.nl + 1))))
        f = np.fft.rfftfreq(self.N, 1.0 / self.fs)
        fa, fb = ref['fa'], ref['fb']
        tp = max(0.02, 0.1 * (fb - fa))
        B = np.zeros_like(f)
        B[(f >= fa) & (f <= fb)] = 1.0
        lo = (f > fa - tp) & (f < fa)
        B[lo] = np.sin(0.5 * np.pi * (f[lo] - fa + tp) / tp) ** 2
        hi = (f > fb) & (f < fb + tp)
        B[hi] = np.cos(0.5 * np.pi * (f[hi] - fb) / tp) ** 2
        self.f, self.B = f, B
        self.band = np.flatnonzero(B >= 1.0)
        self.k = 2 * np.pi * f * np.interp(f, ref['f'], 1.0 / ref['c'])
        t = np.arange(self.N) / self.fs
        t[self.N // 2:] -= self.N / self.fs
        tt = 1.0                                   # cosine edge of the window [s]
        w = np.clip((p['tw'] + tt - np.abs(t)) / tt, 0, 1)
        self.w = np.sin(0.5 * np.pi * w) ** 2
        self.lag = np.arange(self.nl + 1) / self.fs
        U = groupVelocity(ref['f'], ref['c'])
        self.U = U
        self.c_hi, self.U_lo = float(ref['c'].max()), float(U.min())
        self.ref = ref
        self.p = p

    def window(self, r):
        """ Signal window of the band-passed correlation [s] """
        tw = self.p['tw']
        return np.maximum(r / self.c_hi - tw, 0.0), r / self.U_lo + tw

    def spectra(self, two, r, keep_time=False):
        """ two (m, 2 nl + 1) -> dict(S (m, nf) complex sum of the two sides
        filtered, snr, asym[, pos_f, neg_f, bp (m, 2 nl + 1)]) """
        nl, N, B = self.nl, self.N, self.B
        two = np.asarray(two, float)
        pos = two[:, nl:].copy()
        neg = two[:, nl::-1].copy()
        pos[:, 0] *= 0.5                           # zero lag counted once in pos + neg
        neg[:, 0] *= 0.5
        P = np.fft.rfft(pos, N)
        Q = np.fft.rfft(neg, N)
        # SNR: band-passed even part, peak in the signal window / rms outside
        bp = np.fft.irfft((P + Q) * B, N)[:, :nl + 1]
        lo, hi = self.window(r)
        sig = (self.lag[None, :] >= lo[:, None]) & (self.lag[None, :] <= hi[:, None])
        nz = ~sig
        cnt = nz.sum(1)
        with np.errstate(divide='ignore', invalid='ignore'):
            peak = np.where(sig, np.abs(bp), 0).max(1)
            rms = np.sqrt(np.where(nz, bp ** 2, 0).sum(1) / np.maximum(cnt, 1))
            snr = np.where((cnt >= 20) & (rms > 0) & sig.any(1), peak / rms, np.nan)
        out = dict(snr=snr)
        if self.p['pmf']:
            E = np.exp(1j * self.k[None, :] * r[:, None])
            pc = np.fft.irfft(P * B * E, N) * self.w
            qc = np.fft.irfft(Q * B * E, N) * self.w
            ep, eq = (pc ** 2).sum(1), (qc ** 2).sum(1)
            Pf = np.fft.rfft(pc, N) * np.conj(E)
            Qf = np.fft.rfft(qc, N) * np.conj(E)
            del pc, qc, E
        else:
            Pf, Qf = P * B, Q * B
            tp = np.fft.irfft(Pf, N)[:, :nl + 1]
            tq = np.fft.irfft(Qf, N)[:, :nl + 1]
            ep = np.where(sig, tp ** 2, 0).sum(1)
            eq = np.where(sig, tq ** 2, 0).sum(1)
        with np.errstate(divide='ignore', invalid='ignore'):
            out['asym'] = np.where(ep + eq > 0, (ep - eq) / (ep + eq), np.nan)
        out['S'] = Pf + Qf
        if keep_time:
            fp = np.fft.irfft(Pf, N)[:, :nl + 1]
            fq = np.fft.irfft(Qf, N)[:, :nl + 1]
            out['filt'] = np.concatenate([fq[:, :0:-1], fp], axis=1)
            bpp = np.fft.irfft(P * B, N)[:, :nl + 1]
            bpq = np.fft.irfft(Q * B, N)[:, :nl + 1]
            out['bp'] = np.concatenate([bpq[:, :0:-1], bpp], axis=1)
        return out

    def crossings(self, x, r):
        """ Zero crossings of Re S (on the band bins) of one pair -> arrays
        f, c, c_ref, n (index of the J0 zero), r/lambda """
        fb = self.f[self.band]
        s = np.sign(x)
        i = np.flatnonzero(s[:-1] * s[1:] < 0)
        if not len(i):
            e = np.zeros(0)
            return e, e, e, np.zeros(0, int), e
        fc = fb[i] + (fb[i + 1] - fb[i]) * x[i] / (x[i] - x[i + 1])
        desc = x[i] > 0                            # + -> - : odd zero of J0
        cr = 1.0 / np.interp(fc, self.ref['f'], 1.0 / self.ref['c'])
        xr = 2 * np.pi * fc * r / cr
        Z = j0Zeros()
        n = np.empty(len(fc), int)
        for q in range(len(fc)):
            zz = Z[0::2] if desc[q] else Z[1::2]
            j = int(np.argmin(np.abs(np.log(zz / xr[q]))))
            n[q] = 2 * j + (1 if desc[q] else 2)
        c = 2 * np.pi * fc * r / Z[n - 1]
        return fc, c, cr, n, r * fc / c

    def flags(self, fc, n, r):
        """ (close, seq) of the crossings of one pair: closer than
        SPACING_MIN U / 2r to a neighbour (both flagged); n not growing to
        the next crossing left after that (both flagged) """
        m = len(fc)
        close = np.zeros(m, bool)
        seq = np.zeros(m, bool)
        if m < 2:
            return close, seq
        fm = 0.5 * (fc[1:] + fc[:-1])
        expect = np.interp(fm, self.ref['f'], self.U) / (2.0 * r)
        bad = np.diff(fc) < SPACING_MIN * expect
        close[:-1] |= bad
        close[1:] |= bad
        keep = np.flatnonzero(~close)
        if len(keep) >= 2:
            back = np.diff(n[keep]) <= 0
            seq[keep[:-1][back]] = True
            seq[keep[1:][back]] = True
        return close, seq


def pickAll(D, ref, p, progress=None, chunk=400):
    """ All pairs -> result dict (None if progress returned False):
    snr, asym, status (per pair) and the crossings as flat arrays pk_pair,
    pk_f, pk_c, pk_cref, pk_n, pk_rl, pk_code. """
    p = dict(DEFAULTS, **p)
    st = _Setup(D, ref, p)
    n = D['n']
    snr = np.full(n, np.nan)
    asym = np.full(n, np.nan)
    cols = {k: [] for k in ('pair', 'f', 'c', 'cref', 'n', 'rl', 'close', 'seq')}
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        r = D['r'][c0:c1]
        sp = st.spectra(D['tr'][c0:c1], r)
        snr[c0:c1] = sp['snr']
        asym[c0:c1] = sp['asym']
        R = sp['S'].real[:, st.band]
        for j in range(c1 - c0):
            if not r[j] > 0:                       # same position: no J0 zeros
                continue
            fc, c, cr, nn, rl = st.crossings(R[j], r[j])
            m = len(fc)
            if m:
                close, seq = st.flags(fc, nn, r[j])
                cols['pair'].append(np.full(m, c0 + j))
                cols['f'].append(fc)
                cols['c'].append(c)
                cols['cref'].append(cr)
                cols['n'].append(nn)
                cols['rl'].append(rl)
                cols['close'].append(close)
                cols['seq'].append(seq)
        if progress is not None and progress(c1, n) is False:
            return None
    pk = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    res = dict(snr=snr, asym=asym, ref=ref, p=dict(p), n=n, zero=D.get('zero'),
               pk_pair=pk['pair'].astype(int), pk_f=pk['f'], pk_c=pk['c'],
               pk_cref=pk['cref'], pk_n=pk['n'].astype(int), pk_rl=pk['rl'],
               pk_close=pk['close'].astype(bool), pk_seq=pk['seq'].astype(bool),
               date=time.strftime('%Y-%m-%d %H:%M:%S'))
    classify(res, p)
    return res


def classify(res, p):
    """ Codes of the crossings and status of the pairs for the criteria of p
    (tolerance, r/lambda, SNR): cheap, re-run when only those change """
    p = dict(DEFAULTS, **p)
    rmax = rlMax(p)
    dev = res['pk_c'] / res['pk_cref'] - 1.0
    code = np.full(len(dev), OK, int)
    code[np.abs(dev) > p['tol'] / 100.0] = TOL
    code[res['pk_seq']] = SEQ
    code[res['pk_close']] = CLOSE
    code[res['pk_rl'] > rmax] = RL_MAX
    code[res['pk_rl'] < p['rl_min']] = RL_MIN
    res['pk_code'] = code
    n = res['n']
    good = res['snr'] >= p['snr']
    inr = np.zeros(n, int)
    acc = np.zeros(n, int)
    np.add.at(inr, res['pk_pair'], (code == OK) | (code == TOL))
    np.add.at(acc, res['pk_pair'], code == OK)
    status = np.where(~good, 'SNR', np.where(inr == 0, 'sem_cruzamentos',
                      np.where(acc == 0, 'longe_da_referência', 'ok')))
    if res.get('zero') is not None:
        status = np.where(res['zero'], 'sem_cruzamentos', status)
    res['status'] = status
    res['n_acc'] = np.where(good, acc, 0)
    res['p'] = dict(res['p'], tol=p['tol'], rl_min=p['rl_min'], rl_max=p['rl_max'],
                    snr=p['snr'], df=p['df'])
    # pair -> slice of its crossings (they are stored pair by pair)
    pp = res['pk_pair']
    start = np.searchsorted(pp, np.arange(n), 'left')
    stop = np.searchsorted(pp, np.arange(n), 'right')
    res['slices'] = (start, stop)
    return res


def accepted(res):
    """ Mask of the crossings used: code OK in a pair whose status is ok """
    return (res['pk_code'] == OK) & (res['status'][res['pk_pair']] == 'ok')


ROSE_WIDTH = 15.0          # degrees per sector of the asymmetry rose


def asymRose(D, res, p, width=ROSE_WIDTH):
    """ Causal / acausal asymmetry by direction of arrival (the pairs of
    assimetria_pares.txt: SNR ok and accepted picks; each pair counts both
    ways, A from azim + 180 and -A from azim). Returns the sector centres
    [deg], the fraction (1 + mean A) / 2 of the energy that arrives from
    each (0.5 = as much as from the opposite side; it and the opposite
    sector add to 1) and the number of pairs in each. Only the odd part of
    the noise field: a necessary, not sufficient, test of diffusivity. """
    p = dict(DEFAULTS, **p)
    A = res['asym']
    withp = (res['snr'] >= p['snr']) & (res['n_acc'] > 0) & np.isfinite(A)
    dirs = np.r_[(D['azim'][withp] + 180.0) % 360, D['azim'][withp] % 360]
    vals = np.r_[A[withp], -A[withp]]
    ns = int(round(360.0 / width))
    idx = np.minimum((dirs / width).astype(int), ns - 1)
    cnt = np.bincount(idx, minlength=ns)
    tot = np.bincount(idx, weights=vals, minlength=ns)
    mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    return (np.arange(ns) + 0.5) * width, 0.5 * (1 + mean), cnt


def grid(res):
    """ Frequency grid of dispersao_pares.txt: steps of df over [fa, fb] """
    df = res['p']['df']
    fa, fb = res['ref']['fa'], res['ref']['fb']
    g = np.arange(math.ceil(fa / df - 1e-9) * df, fb + 1e-9, df)
    return g[(g >= fa - 1e-9) & (g <= fb + 1e-9)]


def gridValues(res, g):
    """ (n pairs, len(g)) phase velocity on the grid: linear between two
    accepted crossings that follow each other (no rejected one between); an
    accepted crossing alone fills the nearest grid frequency within df/2 """
    out = np.full((res['n'], len(g)), np.nan)
    df = res['p']['df']
    start, stop = res['slices']
    use = accepted(res)
    # every crossing inside the r/lambda limits counts as a neighbour, so a
    # rejected one (tolerance, spacing, sequence) is never interpolated across
    inr = (res['pk_code'] != RL_MIN) & (res['pk_code'] != RL_MAX)
    for k in np.flatnonzero(res['status'] == 'ok'):
        s = slice(start[k], stop[k])
        m = inr[s]
        f = res['pk_f'][s][m]
        c = res['pk_c'][s][m]
        a = use[s][m]
        o = np.argsort(f)
        f, c, a = f[o], c[o], a[o]
        lone = a.copy()
        for i in range(len(f) - 1):
            if a[i] and a[i + 1]:
                sel = (g >= f[i]) & (g <= f[i + 1])
                out[k, sel] = np.interp(g[sel], f[i:i + 2], c[i:i + 2])
                lone[i] = lone[i + 1] = False
        for i in np.flatnonzero(lone):
            j = int(np.argmin(np.abs(g - f[i])))
            if abs(g[j] - f[i]) <= 0.5 * df and np.isnan(out[k, j]):
                out[k, j] = c[i]
    return out


def pairDetail(D, k, ref, p):
    """ One pair for the plots: lag, band-passed and filtered correlation
    (two-sided), Re S on the band, J0 of the reference, crossings """
    p = dict(DEFAULTS, **p)
    st = _Setup(D, ref, p)
    r = D['r'][k:k + 1]
    sp = st.spectra(D['tr'][k:k + 1], r, keep_time=True)
    fb = st.f[st.band]
    x = sp['S'].real[0, st.band]
    cr = 1.0 / np.interp(fb, ref['f'], 1.0 / ref['c'])
    from scipy.special import j0
    lag = np.arange(-st.nl, st.nl + 1) / st.fs
    lo, hi = st.window(r)
    return dict(lag=lag, bp=sp['bp'][0], filt=sp['filt'][0], f=fb, reS=x,
                j0=j0(2 * np.pi * fb * r[0] / cr), snr=float(sp['snr'][0]),
                asym=float(sp['asym'][0]), win=(float(lo[0]), float(hi[0])))


def zeroPairsText(D, nmax=4):
    """ Warning for the pairs at distance 0 (nodes at the same position), or
    '' """
    z = D.get('zero')
    if z is None or not z.any():
        return ''
    k = np.flatnonzero(z)
    names = ', '.join('%d/%d = %d/%d' % (D['la'][i], D['ra'][i], D['lb'][i], D['rb'][i])
                      for i in k[:nmax])
    return ('%d pares com distancia 0 ficaram de fora: nodes na mesma posicao (%s%s). Se for o '
            'mesmo dado (arquivo de linha copiado de outra), refaca o subarranjo sem uma das '
            'linhas: os pares dela com os outros nodes entram em dobro.'
            % (len(k), names, ', ...' if len(k) > nmax else ''))


def statusCounts(res):
    return {s: int((res['status'] == s).sum()) for s in STATUS}


# ---------------------------------------------------------------- files

def _pairCols(D, k):
    return '%d\t%d\t%d\t%d\t%d' % (D['trc'][k], D['la'][k], D['ra'][k], D['lb'][k], D['rb'][k])


def write(folder, D, res):
    """ picks_pares.txt, dispersao_pares.txt and assimetria_pares.txt in
    the SeaView layout. Returns the paths. """
    p, ref = res['p'], res['ref']
    use = accepted(res)
    rmax = rlMax(p)
    crit = ('filtro casado: %s, tolerância %g%%, r/lambda >= %.2f, SNR >= %.1f'
            % (('sim (Tw %.1f s)' % p['tw']) if p['pmf'] else 'nao', p['tol'], p['rl_min'],
               p['snr']))
    extra = ('# SEISPAS %s: pares %s; r/lambda <= %s; referência %s'
             % (res['date'], D['path'],
                ('%.2f' % rmax) if np.isfinite(rmax) else 'sem limite', ref['label']))
    paths = []
    # picks_pares.txt: every crossing used
    path = os.path.join(folder, PICKS_FILE)
    idx = np.flatnonzero(use)
    idx = idx[np.lexsort((res['pk_f'][idx], res['pk_pair'][idx]))]
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('# par\tlinha_a\trcv_a\tlinha_b\trcv_b\tdist_m\tazim_graus\tsnr\tfreq_Hz\t'
                 'c_m_s\tc_ref_m_s\tzero_J0\tr_sobre_lambda\n')
        for i in idx:
            k = res['pk_pair'][i]
            fh.write('%s\t%.1f\t%.1f\t%.2f\t%.5f\t%.1f\t%.1f\t%d\t%.2f\n' % (
                _pairCols(D, k), D['r'][k], D['azim'][k], res['snr'][k], res['pk_f'][i],
                res['pk_c'][i], res['pk_cref'][i], res['pk_n'][i], res['pk_rl'][i]))
    paths.append(path)
    # dispersao_pares.txt: velocity of every pair on the grid
    g = grid(res)
    V = gridValues(res, g)
    cg = 1.0 / np.interp(g, ref['f'], 1.0 / ref['c'])
    path = os.path.join(folder, DISP_FILE)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('# velocidade de fase [m/s] de cada par nas frequências da grade (NaN = sem '
                 'valor); referência: %s\n' % ref['path'])
        fh.write('# %s\n' % crit)
        fh.write(extra + '\n')
        fh.write('par\tlinha_a\trcv_a\tlinha_b\trcv_b\tx_a\ty_a\tx_b\ty_b\tdist_m\tazim_graus\t'
                 'snr\tstatus\t' + '\t'.join('%.4f' % x for x in g) + '\n')
        fh.write('ref\t' + '\t'.join(['0'] * 11) + '\treferencia\t'
                 + '\t'.join('%.1f' % x for x in cg) + '\n')
        for k in range(res['n']):
            vals = '\t'.join('NaN' if not np.isfinite(v) else '%.1f' % v for v in V[k])
            sn = res['snr'][k]
            fh.write('%s\t%.2f\t%.2f\t%.2f\t%.2f\t%.1f\t%.1f\t%s\t%s\t%s\n' % (
                _pairCols(D, k), D['xa'][k], D['ya'][k], D['xb'][k], D['yb'][k], D['r'][k],
                D['azim'][k], ('%.2f' % sn) if np.isfinite(sn) else 'NaN',
                res['status'][k], vals))
    paths.append(path)
    # assimetria_pares.txt
    path = os.path.join(folder, ASYM_FILE)
    A = res['asym']
    good = res['snr'] >= p['snr']
    withp = good & (res['n_acc'] > 0) & np.isfinite(A)
    # A > 0: wave from A to B, arriving (at B) from azim + 180; each pair counts both ways
    dirs = np.r_[(D['azim'][withp] + 180.0) % 360, D['azim'][withp] % 360]
    vals = np.r_[A[withp], -A[withp]]
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('# Assimetria causal x acausal da onda Scholte: A = (E+ - E-)/(E+ + E-), '
                 'energia em |t| <= Tw de cada lado\n')
        fh.write('# depois do filtro casado com a referência (Tw %.1f s, banda da referência). '
                 'A > 0: onda de A para B, chega de azim+180.\n' % p['tw'] if p['pmf'] else
                 '# sem filtro casado: energia na janela do sinal (banda da referência). '
                 'A > 0: onda de A para B, chega de azim+180.\n')
        fh.write('# Campo difuso: A ~ 0 (necessário, não suficiente). Média por direção de '
                 'chegada (pares com picks aceitos; cada par conta nos dois sentidos):\n')
        for a in range(0, 360, 30):
            s = (dirs >= a) & (dirs < a + 30)
            fh.write('#   chega de %3d-%3d graus: A medio %s  (%d)\n' % (
                a, a + 30, ('%+.2f' % vals[s].mean()) if s.any() else '  NaN', int(s.sum())))
        fh.write('par\tlinha_a\trcv_a\tlinha_b\trcv_b\tdist_m\tazim_graus\tsnr\tpicks\t'
                 'assimetria_scholte\n')
        for k in range(res['n']):
            sn = res['snr'][k]
            a = A[k] if good[k] and np.isfinite(A[k]) else np.nan
            fh.write('%s\t%.1f\t%.1f\t%s\t%d\t%s\n' % (
                _pairCols(D, k), D['r'][k], D['azim'][k],
                ('%.2f' % sn) if np.isfinite(sn) else 'NaN', res['n_acc'][k],
                ('%.3f' % a) if np.isfinite(a) else 'NaN'))
    paths.append(path)
    return paths


def staleQC(folder, before):
    """ QC files of earlier picks (older than `before`, a time stamp) """
    out = []
    for name in QC_FILES:
        f = os.path.join(folder, name)
        if os.path.isfile(f) and os.path.getmtime(f) < before:
            out.append(name)
    return out


def isSeispasFile(path):
    """ True if a dispersao_pares.txt was written by SEISPAS """
    try:
        with open(path, encoding='utf-8') as fh:
            for _ in range(4):
                if fh.readline().startswith('# SEISPAS'):
                    return True
    except OSError:
        pass
    return False
