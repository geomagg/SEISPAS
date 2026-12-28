"""Noise modelling and noise-direction estimation (numpy only, no QGIS).

Modelling (simulate): a noise source somewhere in the water column (x, y,
depth) emits a long signal -- drilling, ship/propeller, broadband or tonal
-- recorded by every OBN with its travel-time delay r/c and 1/r spreading,
optionally with the sea-surface reflection (ghost, reflection -1) and with
independent local noise at each receiver (SNR).

Direction (direction): ambient-noise interferometry. The cross-correlation
C_ij(tau) = sum_t u_i(t) u_j(t + tau) of two receivers has its energy on the
causal side (tau > 0) when the noise reaches i before j, and on the acausal
side otherwise -- the AUTOcorrelation of a single trace is always symmetric,
the asymmetry that points to the source is the one of the pair's
cross-correlation. Asymmetry a_ij = (Ec - Ea) / (Ec + Ea), inside the window
|tau| <= (distance i-j)/c + margin. a_ij > 0 means the source is on i's side,
so a_ij * (unit vector j -> i) points towards it; summing those vectors over
the neighbours of each node gives one arrow per node and the sum over all
pairs the overall azimuth. The lag of each correlation peak (~ difference of
travel times) gives, by grid search, the source position when it is close
enough to the array.
"""
import json
import math
import os
import re
import shutil
import struct
import time
import warnings

import numpy as np

NOISE_TYPES = {
    'drilling': 'Broca de perfuracao (tons harmonicos + banda larga)',
    'ship': 'Navio / helice (cavitacao modulada + harmonicos de pa)',
    'broadband': 'Banda larga (ruido branco filtrado)',
    'tonal': 'Gerador / bomba (tonal puro)',
}


# ---------------------------------------------------------------------------
# Source signal
# ---------------------------------------------------------------------------
def _bandpass(x, fs, fmin, fmax, taper=0.15):
    """Zero-phase band-pass by FFT mask with cosine tapers."""
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1.0 / fs)
    m = np.zeros_like(f)
    lo2, hi2 = fmin * (1 - taper), fmax * (1 + taper)
    m[(f >= fmin) & (f <= fmax)] = 1.0
    r = (f >= lo2) & (f < fmin)
    if fmin > lo2:
        m[r] = 0.5 - 0.5 * np.cos(np.pi * (f[r] - lo2) / (fmin - lo2))
    r = (f > fmax) & (f <= hi2)
    if hi2 > fmax:
        m[r] = 0.5 + 0.5 * np.cos(np.pi * (f[r] - fmax) / (hi2 - fmax))
    return np.fft.irfft(X * m, n)


def detrend(traces, chunk=64):
    """ Traces (n, nt) minus the least-squares straight line (mean + linear
    trend) of each one, float32. """
    tr = np.atleast_2d(np.asarray(traces, dtype=np.float32))
    nt = tr.shape[1]
    if nt < 2:
        return tr - tr.mean(axis=1, keepdims=True)
    t = np.linspace(-1.0, 1.0, nt)
    out = np.empty(tr.shape, np.float32)
    for a in range(0, len(tr), chunk):
        b = tr[a:a + chunk].astype(np.float64)
        m = b.mean(axis=1, keepdims=True)
        k = (b @ t)[:, None] / (t @ t)
        out[a:a + chunk] = b - m - k * t
    return out


def _pink(n, rng):
    """1/f (pink) noise."""
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(X), dtype=float)
    f[0] = 1.0
    return np.fft.irfft(X / np.sqrt(f), n)


def _harmonics(n, fs, f0, fmax, rng, wander=0.002, decay=0.5):
    """Harmonic series k*f0 (k*f0 <= fmax) with slow random frequency
    wander (machinery is never perfectly stable) and amplitude k^-decay."""
    t = np.arange(n) / fs
    out = np.zeros(n)
    # slow random walk of the fundamental, relative units
    drift = np.cumsum(rng.standard_normal(n)) * wander / math.sqrt(fs)
    drift = _bandpass(drift, fs, 1e-3, 0.5) if n > 16 else drift
    k = 1
    while k * f0 <= fmax and k <= 200:
        phase = 2 * np.pi * k * f0 * (t + np.cumsum(drift) / fs)
        out += k ** -decay * np.sin(phase + rng.uniform(0, 2 * np.pi))
        k += 1
    return out


def sourceSignal(kind, n, fs, fmin, fmax, f0, rng):
    """Source time series (n samples, unit RMS) of the given noise kind."""
    t = np.arange(n) / fs
    if kind == 'drilling':
        tones = _harmonics(n, fs, f0, fmax, rng)
        bb = _bandpass(rng.standard_normal(n), fs, fmin, fmax)
        # rotation: slight amplitude modulation at ~f0/4
        am = 1.0 + 0.2 * np.sin(2 * np.pi * (f0 / 4.0) * t)
        s = am * (tones / (tones.std() or 1) + 0.6 * bb / (bb.std() or 1))
    elif kind == 'ship':
        cav = _bandpass(_pink(n, rng), fs, fmin, fmax)
        blade = 1.0 + 0.5 * np.sin(2 * np.pi * f0 * t)
        tones = _harmonics(n, fs, f0, min(fmax, 12 * f0), rng)
        s = blade * cav / (cav.std() or 1) + 0.5 * tones / (tones.std() or 1)
    elif kind == 'tonal':
        s = _harmonics(n, fs, f0, fmax, rng, wander=0.0005, decay=1.0)
    else:
        s = _bandpass(rng.standard_normal(n), fs, fmin, fmax)
    s = _bandpass(s, fs, fmin, fmax)
    return s / (s.std() or 1.0)


# ---------------------------------------------------------------------------
# Modelling
# ---------------------------------------------------------------------------
def simulate(rx, ry, rz, src, kind='drilling', duration=120.0, fs=250.0,
             c=1500.0, fmin=5.0, fmax=80.0, f0=8.0, snr_db=0.0, ghost=True,
             seed=None, progress=None):
    """ Traces (n_rec, nt) float32 recorded at receivers (rx, ry, rz;
    rz = depth, positive down) from a source src = (x, y, depth).
    Amplitude 1/r (r = 3D distance); with `ghost`, plus the sea-surface
    reflection (image source at -depth, reflection coefficient -1).
    Independent band-limited noise is added to every trace at `snr_db`
    (signal/noise RMS ratio of that trace). `progress(i, n)` may return
    False to cancel -> None. """
    rng = np.random.default_rng(seed)
    rx, ry, rz = (np.asarray(a, dtype=float) for a in (rx, ry, rz))
    sx, sy, sz = src
    nt = int(round(duration * fs))
    r_dir = np.sqrt((rx - sx) ** 2 + (ry - sy) ** 2 + (rz - sz) ** 2)
    r_gh = np.sqrt((rx - sx) ** 2 + (ry - sy) ** 2 + (rz + sz) ** 2)
    r_dir = np.maximum(r_dir, 1.0)
    max_delay = (r_gh.max() if ghost else r_dir.max()) / c
    d0 = int(math.ceil(max_delay * fs)) + 1        # output starts here
    nfft = 1 << int(math.ceil(math.log2(nt + d0)))
    S = np.fft.rfft(sourceSignal(kind, nfft, fs, fmin, fmax, f0, rng))
    w = 2 * np.pi * np.fft.rfftfreq(nfft, 1.0 / fs)
    rref = np.median(r_dir)                        # amplitudes relative to it
    out = np.empty((len(rx), nt), dtype=np.float32)
    for i in range(len(rx)):
        H = (rref / r_dir[i]) * np.exp(-1j * w * r_dir[i] / c)
        if ghost:
            H -= (rref / r_gh[i]) * np.exp(-1j * w * r_gh[i] / c)
        u = np.fft.irfft(S * H, nfft)[d0:d0 + nt]
        if snr_db is not None:
            noise = _bandpass(rng.standard_normal(nt), fs, fmin, fmax)
            noise *= (u.std() / (noise.std() or 1)) / 10 ** (snr_db / 20.0)
            u = u + noise
        out[i] = u
        if progress is not None and progress(i + 1, len(rx)) is False:
            return None
    return out


# ---------------------------------------------------------------------------
# Microseism (modelling): ambient noise generated at the sea surface,
# defaults = Mero OBN line 1281, Julian day 045/2018 (swell Tp 12 s ->
# fs = 0.17 Hz; guided modes from WNW, Scholte by conversion from ESE),
# arriving at the array as a sum of plane waves. Made to exercise the
# interferometry tools; calibrated on the Mero OBN survey (h ~ 2 km, fundo
# alpha_b ~ 2100-2200 m/s, Scholte 1280 m/s at 0.17 Hz -> 830 m/s at
# 0.25 Hz, guided modes from their cutoffs 0.27/0.8/1.3/1.9 Hz):
#  - source spectrum A(f): secondary microseism at 2/Tp, generated where
#    opposite swells meet (~ Hs1*Hs2*overlap(angle between the swells)),
#    optional primary at 1/Tp, plus the "local sea" (wind sea, breaking
#    waves): broadband level relative to the swell peak, ~ f^-p, which
#    keeps the 0.5-3 Hz band (guided modes) energetic every day;
#  - directions: von Mises lobes at the two swell directions (weights Hs1^2,
#    Hs2^2) plus an isotropic part;
#  - wave types, each with its own dispersion c(f):
#    * guided acoustic modes of the water layer (Pekeris: pressure-release
#      surface over a fluid half-space vp_b, rho_b), mode n above its cutoff
#      f_n = (n - 1/2) c_w / (2 H sqrt(1 - c_w^2/vp_b^2)); n_modes = 0:
#      every mode with cutoff below fmax; amplitude |sin(gamma H)|;
#    * Scholte (fundamental mode) excited directly by the surface source:
#      evanescent in the water, so its amplitude at a node of depth z is
#      reduced by exp(-gamma z), gamma = w sqrt(1/c^2 - 1/c_w^2) (energy
#      exp(-2 gamma h): ~1e-1 at 0.17 Hz, ~1e-6 at 0.4 Hz for h = 2 km);
#      c(f) from a table of (f, c) picks (default: Mero line 1281) or from
#      c = 0.9 Vs(lambda/3), Vs(z) = vs0 + vs_grad z (capped at vs_max);
#    * Scholte converted from the guided modes at a lateral heterogeneity
#      (optional): no exp(-gamma z) loss, present where the modes exist
#      (f above the first cutoff), arriving from its own direction conv_az;
#    * near-vertical water reverberation (optional, K ~ 0 part of the
#      source, pre-critical): steep plane waves (apparent velocity vert_c)
#      filtered at each node by the surface/bottom resonance
#      (1 + R_b) / (1 + R_b exp(-i 4 pi f z / c_w)), R_b = (rho_b vp_b -
#      rho_w c_w) / (rho_b vp_b + rho_w c_w): peaks at (n + 1/2) c_w / (2z),
#      multiples every 2z/c_w.
#  Every (azimuth, wave type) has an independent random spectrum, so the
#  field is stationary and diffuse within its directional distribution.
# ---------------------------------------------------------------------------
MICRO_VERSION = 3
# Scholte (fundamental mode) phase velocity, Mero OBN line 1281 (picks
# 0.17-0.25 Hz; 0.10, 0.30, 0.40 and 1.0 Hz extrapolated): f:c pairs
SCHOLTE_TABLE_MERO = ('0.10:1400, 0.17:1280, 0.20:1070, 0.25:830, '
                      '0.30:750, 0.40:650, 1.00:650')
MICRO_DEFAULTS = dict(version=MICRO_VERSION,
                      duration=180.0, fs=20.0, fmin=0.05, fmax=3.0,
                      hs1=3.0, tp=12.0, az1=292.5, angle=150.0, hs2=2.0,
                      spread=20.0, iso=0.2, primary=0.1,
                      local_db=-10.0, local_fmin=0.5, local_fmax=3.0,
                      local_p=1.0,
                      c_w=1500.0, rho_w=1000.0, depth=None, vp_b=2150.0,
                      rho_b=2000.0, n_modes=0, w_water=1.0,
                      sch_model='table', sch_table=SCHOLTE_TABLE_MERO,
                      vs0=300.0, vs_grad=1.0, vs_max=1450.0, w_scholte=1.0,
                      sch_coupling=True, conv_level=0.5, conv_az=112.5,
                      conv_spread=15.0, w_vert=0.0, vert_c=6000.0,
                      snr=10.0, n_az=72)
MAX_MODES = 40


def modeCutoffs(H, c_w=1500.0, vp_b=2150.0, n_modes=0, fmax=None):
    """ Cutoff frequencies f_n = (n - 1/2) c_w / (2 H sqrt(1 - c_w^2/vp_b^2))
    of the guided modes; n_modes = 0: all those below fmax (max MAX_MODES).
    [] when vp_b <= c_w (no trapped modes) or H <= 0. """
    if H <= 0 or vp_b <= c_w:
        return []
    q = math.sqrt(1.0 - (c_w / vp_b) ** 2)
    step = c_w / (2.0 * H * q)
    if n_modes and n_modes > 0:
        n = int(n_modes)
    else:
        n = 0 if fmax is None else int(min(MAX_MODES, max(0, fmax / step + 0.5)))
    return [(m + 0.5) * step for m in range(n)]


def bottomReflection(c_w=1500.0, rho_w=1000.0, vp_b=2150.0, rho_b=2000.0):
    """Normal-incidence pressure reflection coefficient of the seafloor."""
    z1, z2 = rho_w * c_w, rho_b * vp_b
    return (z2 - z1) / (z2 + z1)


def pekerisModes(f, H, c_w=1500.0, vp_b=1800.0, rho_w=1000.0, rho_b=1800.0,
                 n_modes=3):
    """ Phase velocity (n_modes, len(f)) of the normal modes of a water
    layer of depth H (pressure-release surface) over a fluid half-space;
    NaN below the mode cutoff. Also returns gamma*H (vertical phase at the
    seafloor), for the mode amplitude sin(gamma H) at the bottom. """
    f = np.asarray(f, dtype=float)
    w = 2 * np.pi * f
    X = w * H * math.sqrt(max(1.0 / c_w ** 2 - 1.0 / vp_b ** 2, 0.0))
    c = np.full((n_modes, len(f)), np.nan)
    gh = np.full((n_modes, len(f)), np.nan)
    r = rho_b / rho_w
    for n in range(1, n_modes + 1):
        lo = np.full(len(f), (n - 0.5) * np.pi)
        ok = X > lo + 1e-9
        if not ok.any():
            continue
        hi = np.minimum(n * np.pi, X)
        a, b = lo[ok] + 1e-9, hi[ok] - 1e-9
        Xo = X[ok]

        def F(x):
            eta = np.sqrt(np.maximum(Xo ** 2 - x ** 2, 1e-30))
            return np.tan(x) + r * x / eta       # increasing in (a, b)
        for _ in range(60):
            m = 0.5 * (a + b)
            neg = F(m) < 0
            a = np.where(neg, m, a)
            b = np.where(neg, b, m)
        x = 0.5 * (a + b)                           # gamma * H
        k = np.sqrt(np.maximum((w[ok] / c_w) ** 2 - (x / H) ** 2, 1e-30))
        c[n - 1, ok] = w[ok] / k
        gh[n - 1, ok] = x
    return c, gh


def scholteVelocity(f, vs0=300.0, vs_grad=1.0, vs_max=1200.0):
    """ Scholte phase velocity c(f) = 0.9 Vs(lambda/3), Vs(z) = vs0 +
    vs_grad*z capped at vs_max (fixed point solved in closed form). """
    f = np.maximum(np.asarray(f, dtype=float), 1e-6)
    cap = 0.9 * vs_max
    den = 1.0 - 0.3 * vs_grad / f
    c = np.where(den > 0, 0.9 * vs0 / np.where(den > 0, den, 1.0), cap)
    return np.clip(c, 0.9 * vs0, cap)


def parseScholteTable(text):
    """ 'f:c, f:c, ...' -> (f (n,), c (n,)) sorted by f; ValueError if
    fewer than 2 valid pairs or a non-positive value. """
    pts = []
    for item in re.split(r'[,;\s]+', (text or '').strip()):
        if not item:
            continue
        try:
            a, b = item.split(':')
            fq, cv = float(a), float(b)
        except ValueError:
            raise ValueError("tabela da Scholte: '%s' nao e f:c" % item)
        if fq <= 0 or cv <= 0:
            raise ValueError("tabela da Scholte: valores devem ser > 0 (%s)" % item)
        pts.append((fq, cv))
    if len(pts) < 2:
        raise ValueError("tabela da Scholte: de pelo menos 2 pares f:c")
    pts.sort()
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def scholteTable(f, table=SCHOLTE_TABLE_MERO):
    """ Scholte phase velocity interpolated (linear in log f) in a table
    'f:c, ...'; constant outside it. """
    tf, tc = parseScholteTable(table)
    f = np.maximum(np.asarray(f, dtype=float), 1e-6)
    return np.interp(np.log(f), np.log(tf), tc)


def scholteDispersion(f, sch_model='table', sch_table=SCHOLTE_TABLE_MERO,
                      vs0=300.0, vs_grad=1.0, vs_max=1450.0):
    if sch_model == 'table':
        return scholteTable(f, sch_table)
    return scholteVelocity(f, vs0, vs_grad, vs_max)


def scholteCoupling(f, c, z, c_w=1500.0):
    """ Amplitude factor exp(-gamma z) of the Scholte excited by a source at
    the sea surface, gamma = 2 pi f sqrt(1/c^2 - 1/c_w^2) (0 if c >= c_w);
    the energy factor is its square, exp(-2 gamma z). Broadcasts. """
    f, c = np.asarray(f, dtype=float), np.asarray(c, dtype=float)
    g = 2 * np.pi * f * np.sqrt(np.maximum(1.0 / c ** 2 - 1.0 / c_w ** 2, 0.0))
    return np.exp(-g * np.asarray(z, dtype=float))


def _bandTaper(f, f0, f1, rel=0.2):
    """1 inside [f0, f1], cosine rolloff over rel*f0 below and rel*f1 above."""
    f = np.asarray(f, dtype=float)
    m = ((f >= f0) & (f <= f1)).astype(float)
    a, b = f0 * (1 - rel), f1 * (1 + rel)
    r = (f >= a) & (f < f0)
    if f0 > a:
        m[r] = 0.5 - 0.5 * np.cos(np.pi * (f[r] - a) / (f0 - a))
    r = (f > f1) & (f <= b)
    if b > f1:
        m[r] = 0.5 + 0.5 * np.cos(np.pi * (f[r] - f1) / (b - f1))
    return m


def microseismSpectrum(f, hs1=3.0, hs2=2.0, tp=12.0, angle=150.0,
                       primary=0.1, local_db=None, local_fmin=0.5,
                       local_fmax=3.0, local_p=1.0, parts=False):
    """ Amplitude spectrum of the source (arbitrary units): secondary peak
    at 2/Tp (~ Hs1*Hs2*overlap), primary at 1/Tp (~ primary *
    (Hs1^2 + Hs2^2)/2) -- gaussian peaks of relative width 0.2 -- plus the
    local sea: 10^(local_db/20) x (swell peak) x (f/local_fmin)^-local_p
    in local_fmin..local_fmax (local_db None or <= -99: none; without
    swell the reference is 1). parts: (swell, local) separately. """
    f = np.asarray(f, dtype=float)
    a = math.radians(angle)
    overlap = 0.05 + 0.95 * ((1.0 - math.cos(a)) / 2.0) ** 2
    f2, f1 = 2.0 / tp, 1.0 / tp
    sec_pk = hs1 * hs2 * overlap
    pri_pk = primary * 0.5 * (hs1 ** 2 + hs2 ** 2)
    swell = sec_pk * np.exp(-0.5 * ((f - f2) / (0.2 * f2)) ** 2) + \
        pri_pk * np.exp(-0.5 * ((f - f1) / (0.2 * f1)) ** 2)
    local = np.zeros_like(f)
    if local_db is not None and local_db > -99 and local_fmax > local_fmin > 0:
        ref = max(sec_pk, pri_pk) or 1.0
        local = ref * 10 ** (local_db / 20.0) * \
            (np.maximum(f, 1e-6) / local_fmin) ** (-local_p) * \
            _bandTaper(f, local_fmin, local_fmax)
    return (swell, local) if parts else swell + local


def microseismDirections(n_az, az1=180.0, angle=150.0, hs1=3.0, hs2=2.0,
                         spread=20.0, iso=0.2):
    """ Azimuths (deg, where the energy comes FROM, N=0 clockwise) and
    energy weights (sum 1): von Mises lobes at az1 and az1 + angle
    (weights Hs1^2, Hs2^2) + an isotropic fraction `iso`. """
    az = np.arange(n_az) * 360.0 / n_az
    kappa = 1.0 / max(math.radians(max(spread, 1.0)) ** 2, 1e-6)
    lobes = np.zeros(n_az)
    for a0, h in ((az1, hs1), (az1 + angle, hs2)):
        d = np.radians(az - a0)
        g = np.exp(kappa * (np.cos(d) - 1.0))
        lobes += h ** 2 * g / g.sum()
    if lobes.sum() <= 0:
        lobes[:] = 1.0
    lobes = lobes / lobes.sum()
    w = (1.0 - iso) * lobes + iso / n_az
    return az, w / w.sum()


def simulateMicroseism(rx, ry, rz, duration=180.0, fs=20.0, fmin=0.05,
                       fmax=3.0, hs1=3.0, tp=12.0, az1=292.5, angle=150.0,
                       hs2=2.0, spread=20.0, iso=0.2, primary=0.1,
                       local_db=-10.0, local_fmin=0.5, local_fmax=3.0,
                       local_p=1.0, c_w=1500.0, rho_w=1000.0, depth=None,
                       vp_b=2150.0, rho_b=2000.0, n_modes=0, w_water=1.0,
                       sch_model='table', sch_table=SCHOLTE_TABLE_MERO,
                       vs0=300.0, vs_grad=1.0, vs_max=1450.0, w_scholte=1.0,
                       sch_coupling=True, conv_level=0.5, conv_az=112.5,
                       conv_spread=15.0, w_vert=0.0, vert_c=6000.0,
                       snr=10.0, n_az=72, seed=None, progress=None,
                       version=None):
    """ Microseism traces (n_rec, nt) float32 at receivers (rx, ry, rz; rz =
    water depth at each node) -- see the block comment above. depth: water
    depth of the modes (None = median of rz). snr (dB): independent local
    noise at every receiver (None = none). `progress(i, n)` may return
    False to cancel -> None. Returns (traces, info). """
    rng = np.random.default_rng(seed)
    rx, ry, rz = (np.asarray(a, dtype=float) for a in (rx, ry, rz))
    n = len(rx)
    nt = int(round(duration * fs))
    H = float(np.median(rz)) if not depth else float(depth)
    freqs = np.fft.rfftfreq(nt, 1.0 / fs)
    band = np.flatnonzero((freqs >= fmin) & (freqs <= fmax) & (freqs > 0))
    if len(band) == 0:
        raise ValueError("nenhuma frequencia na banda %.3f-%.3f Hz" % (fmin, fmax))
    f = freqs[band]
    # band edges tapered (as _bandpass) to avoid ringing
    taper = np.ones(len(f))
    edge = max(0.1 * (fmax - fmin), freqs[1])
    lo, hi = f < fmin + edge, f > fmax - edge
    taper[lo] = 0.5 - 0.5 * np.cos(np.pi * (f[lo] - fmin) / edge)
    taper[hi] = 0.5 - 0.5 * np.cos(np.pi * (fmax - f[hi]) / edge)
    A = microseismSpectrum(f, hs1, hs2, tp, angle, primary, local_db,
                           local_fmin, local_fmax, local_p) * taper
    az, wdir = microseismDirections(n_az, az1, angle, hs1, hs2, spread, iso)
    prop = np.radians(az + 180.0)       # propagation = opposite of "from"
    ex, ey = np.sin(prop), np.cos(prop)
    cuts = modeCutoffs(H, c_w, vp_b, n_modes, fmax)
    nm = len(cuts)
    cs = scholteDispersion(f, sch_model, sch_table, vs0, vs_grad, vs_max)
    R_b = bottomReflection(c_w, rho_w, vp_b, rho_b)
    # wave types: dict(c (F,), amp (F,), w (K,), name, node = per-node
    # factor (z (chunk,), F) -> (chunk, F) or None)
    types = []
    if w_water > 0 and nm:
        cm, gh = pekerisModes(f, H, c_w, vp_b, rho_w, rho_b, nm)
        for m in range(nm):
            ok = np.isfinite(cm[m])
            if ok.any():
                amp = np.where(ok, np.abs(np.sin(np.nan_to_num(gh[m]))), 0.0)
                types.append(dict(c=np.where(ok, cm[m], c_w), amp=w_water * amp,
                                  w=wdir, name='modo guiado n=%d' % (m + 1), node=None))
    if w_scholte > 0:
        node = None
        if sch_coupling:
            def node(z, _c=cs):
                return scholteCoupling(f[None, :], _c[None, :], z[:, None], c_w)
        types.append(dict(c=cs, amp=w_scholte * np.ones(len(f)), w=wdir,
                          name='Scholte', node=node))
    if conv_level > 0:
        f1 = cuts[0] if cuts else 0.0
        step = 0.5 * (1 + np.tanh((f - f1) / max(0.1 * f1, 1e-3))) if f1 else \
            np.ones(len(f))
        _, wconv = microseismDirections(n_az, conv_az, 0.0, 1.0, 0.0,
                                        conv_spread, 0.0)
        types.append(dict(c=cs, amp=conv_level * step, w=wconv,
                          name='Scholte convertida', node=None))
    if w_vert > 0:
        def vnode(z):
            e = np.exp(-1j * 4 * np.pi * f[None, :] * z[:, None] / c_w)
            return (1 + R_b) / (1 + R_b * e)
        types.append(dict(c=np.full(len(f), float(vert_c)),
                          amp=w_vert * np.ones(len(f)), w=wdir,
                          name='reverberacao vertical', node=vnode))
    if not types:
        raise ValueError("nenhum tipo de onda (pesos zero ou modos abaixo "
                         "da frequencia de corte)")
    x0, y0 = rx - rx.mean(), ry - ry.mean()
    proj = (x0[:, None] * ex[None, :] + y0[:, None] * ey[None, :]).astype(np.float32)
    for t in types:
        xi = (rng.standard_normal((len(f), n_az))
              + 1j * rng.standard_normal((len(f), n_az))) / math.sqrt(2)
        t['k'] = (2 * np.pi * f / t['c']).astype(np.float32)
        t['C'] = ((A * t['amp'])[:, None] * np.sqrt(t['w'])[None, :] * xi
                  ).astype(np.complex64)
    U = np.zeros((n, len(freqs)), dtype=np.complex128)
    chunk = max(1, int(3e6 // max(len(f) * n_az, 1)))
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        acc = np.zeros((i1 - i0, len(f)), dtype=np.complex128)
        for t in types:
            ph = np.exp(-1j * (t['k'][None, :, None] * proj[i0:i1, None, :]))
            part = np.einsum('ifk,fk->if', ph, t['C'])
            if t['node'] is not None:
                part = part * t['node'](rz[i0:i1])
            acc += part
        U[i0:i1, band] = acc
        if progress is not None and progress(i1, n) is False:
            return None
    out = np.fft.irfft(U, nt, axis=1) * nt
    if snr is not None:
        rms = float(np.sqrt(np.mean(out ** 2))) or 1.0
        for i in range(n):
            e = _bandpass(rng.standard_normal(nt), fs, fmin, fmax)
            out[i] += e * (rms / (e.std() or 1.0)) / 10 ** (snr / 20.0)
    fpk = 2.0 / tp
    kpk = int(np.argmin(np.abs(f - fpk)))
    cpk = float(scholteDispersion([fpk], sch_model, sch_table, vs0, vs_grad,
                                  vs_max)[0])
    info = dict(depth=H, f_peak=fpk, cutoffs=cuts, n_modes=nm, R_b=R_b,
                comb=c_w / (2 * H),
                coupling_peak=float(scholteCoupling(fpk, cpk, H, c_w) ** 2),
                c_at_peak={t['name']: float(t['c'][kpk]) for t in types
                           if t['amp'][kpk] > 0},
                types=[t['name'] for t in types])
    return out.astype(np.float32), info


def save(path, traces, ids, rx, ry, rz, fs, meta):
    np.savez_compressed(path, traces=traces, ids=np.asarray(ids, dtype=str),
                        x=np.asarray(rx), y=np.asarray(ry), z=np.asarray(rz),
                        fs=float(fs), meta=json.dumps(meta))


def load(path):
    with np.load(path, allow_pickle=False) as d:
        out = {k: d[k] for k in ('traces', 'ids', 'x', 'y', 'z')}
        out['fs'] = float(d['fs'])
        out['meta'] = json.loads(str(d['meta']))
    return out


# ---------------------------------------------------------------------------
# Direction from the cross-correlation asymmetry
# ---------------------------------------------------------------------------
def sectorNeighbours(x, y, i, k, dmax, tree=None, ncand=96):
    """ Neighbours of node i: the nearest one in each of k angular sectors
    (360/k degrees each) within dmax -- so that, in a survey of receiver
    lines, the neighbours are not all on the same line (pairs along one
    line only measure the along-line component of the noise direction).
    Returns indices sorted by distance. """
    from scipy.spatial import cKDTree
    if tree is None:
        tree = cKDTree(np.column_stack([x, y]))
    n = len(x)
    d, idx = tree.query((x[i], y[i]), k=min(ncand, n),
                        distance_upper_bound=dmax)
    d, idx = np.atleast_1d(d), np.atleast_1d(idx)
    ok = (idx < n) & (idx != i) & np.isfinite(d)
    d, idx = d[ok], idx[ok]
    k = max(int(k), 1)
    best = {}
    for dist, j in zip(d, idx):           # sorted by distance
        az = math.atan2(x[j] - x[i], y[j] - y[i]) % (2 * math.pi)
        s = int(az / (2 * math.pi / k)) % k
        if s not in best:
            best[s] = (dist, int(j))
    return [j for _, j in sorted(best.values())]


def _pairs(x, y, k, dmax):
    """Pairs (i < j) of each node with its k nearest neighbours AND its
    nearest neighbour in each of k angular sectors (sectorNeighbours), all
    within dmax."""
    from scipy.spatial import cKDTree
    tree = cKDTree(np.column_stack([x, y]))
    pairs = set()
    d, idx = tree.query(np.column_stack([x, y]), k=min(k + 1, len(x)))
    for i in range(len(x)):
        near = [int(j) for dist, j in zip(np.atleast_1d(d[i])[1:],
                                          np.atleast_1d(idx[i])[1:])
                if j < len(x) and dist <= dmax]
        for j in near + sectorNeighbours(x, y, i, k, dmax, tree):
            pairs.add((min(i, j), max(i, j)))
    return np.array(sorted(pairs), dtype=int).reshape(-1, 2)


def lineSpacing(x, y):
    """ Median distance from each node to the nearest node OFF its local
    line direction (> 45 deg from its nearest neighbour) -- the distance
    between receiver lines; None if there is no such node. """
    from scipy.spatial import cKDTree
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 3:
        return None
    tree = cKDTree(np.column_stack([x, y]))
    d, idx = tree.query(np.column_stack([x, y]), k=min(64, n))
    cross = []
    cos45 = math.cos(math.radians(45))
    for i in range(n):
        j0 = idx[i, 1]
        ux, uy = x[j0] - x[i], y[j0] - y[i]
        nu = math.hypot(ux, uy) or 1.0
        for dist, j in zip(d[i, 2:], idx[i, 2:]):
            if j >= n:
                break
            vx, vy = x[j] - x[i], y[j] - y[i]
            if abs(ux * vx + uy * vy) / (nu * (math.hypot(vx, vy) or 1.0)) < cos45:
                cross.append(dist)
                break
    return float(np.median(cross)) if cross else None


def autoDmax(x, y):
    """ Default maximum pair distance: reaches the neighbouring receiver
    line. 4 x the nearest spacing, or 1.5 x the distance between lines
    (lineSpacing), whichever is larger. """
    base = 4.0 * medianSpacing(x, y)
    ls = lineSpacing(x, y)
    return base if ls is None else max(base, 1.5 * ls)


def medianSpacing(x, y):
    from scipy.spatial import cKDTree
    pts = np.column_stack([x, y])
    if len(pts) < 2:
        return 1.0
    d, _ = cKDTree(pts).query(pts, k=2)
    return float(np.median(d[:, 1]))


def direction(traces, x, y, z, fs, c=1500.0, fmin=5.0, fmax=80.0,
              seg_len=20.0, whiten=True, k=8, dmax=None, src_depth=10.0,
              progress=None):
    """ Noise direction from the asymmetry of the pairs' cross-correlation.
    Returns a dict (see module doc) or None if cancelled:
      pairs (P,2), asym (P,), node_vec (n,2) (sum of a*e per node),
      node_conf (n,) (|sum| / sum|a|, 0..1), azimuth (deg, N=0 clockwise,
      of the sum over all pairs), azimuth_conf, location ((x, y) or None),
      centroid, n_seg. """
    x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
    n, nt = traces.shape
    if dmax is None:
        dmax = autoDmax(x, y)
    pairs = _pairs(x, y, k, dmax)
    if len(pairs) == 0:
        raise ValueError("nenhum par de OBNs dentro de %.0f m" % dmax)

    # segments, each FFT'd once per trace; correlations stacked over them
    spec = None
    for i in range(n):
        sp, nfft = _segSpectra(traces[i:i + 1], fs, fmin, fmax, seg_len, whiten)
        if spec is None:
            spec = np.empty((n,) + sp.shape[1:], dtype=np.complex64)
        spec[i] = sp[0]
        if progress is not None and progress(i + 1, n + len(pairs)) is False:
            return None
    n_seg = spec.shape[1]

    margin = min(2.0 / max(fmin, 0.1), 0.5)
    asym = np.zeros(len(pairs))
    lag = np.zeros(len(pairs))
    chunk = 256
    for c0 in range(0, len(pairs), chunk):
        pp = pairs[c0:c0 + chunk]
        Cf = (np.conj(spec[pp[:, 0]]) * spec[pp[:, 1]]).sum(axis=1)
        cc = np.fft.irfft(Cf, nfft, axis=1)          # lag 0 at 0, negatives at end
        for m, (i, j) in enumerate(pp):
            d3 = math.sqrt((x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2
                           + (z[i] - z[j]) ** 2)
            w = min(int(math.ceil((d3 / c + margin) * fs)), nfft // 2 - 1)
            causal = cc[m, 1:w + 1]
            acausal = cc[m, nfft - w:]
            ec, ea = float((causal ** 2).sum()), float((acausal ** 2).sum())
            asym[c0 + m] = (ec - ea) / (ec + ea) if ec + ea > 0 else 0.0
            win = np.concatenate([acausal, cc[m, :w + 1]])
            lag[c0 + m] = (int(np.argmax(np.abs(win))) - w) / fs
        if progress is not None and progress(
                n + min(c0 + chunk, len(pairs)), n + len(pairs)) is False:
            return None

    # a_ij * unit vector j -> i points towards the source, for both nodes
    e = np.column_stack([x[pairs[:, 0]] - x[pairs[:, 1]],
                         y[pairs[:, 0]] - y[pairs[:, 1]]])
    e /= np.maximum(np.linalg.norm(e, axis=1), 1e-9)[:, None]
    contrib = asym[:, None] * e
    node_vec = np.zeros((n, 2))
    node_abs = np.zeros(n)
    M = np.zeros((n, 2, 2))
    outer = e[:, :, None] * e[:, None, :]
    for col in (0, 1):
        np.add.at(node_vec, pairs[:, col], contrib)
        np.add.at(node_abs, pairs[:, col], np.abs(asym))
        np.add.at(M, pairs[:, col], outer)
    node_conf = np.linalg.norm(node_vec, axis=1) / np.maximum(node_abs, 1e-12)
    # Direction per node: least squares a_ij ~ d . e_ij, i.e. d = M^-1 b --
    # removes the bias of a one-sided neighbourhood (edge/corner nodes),
    # where the plain sum b leans towards where the neighbours are.
    for i in range(n):
        if np.linalg.cond(M[i]) < 20:
            d = np.linalg.solve(M[i], node_vec[i])
            nd, nb = np.linalg.norm(d), np.linalg.norm(node_vec[i])
            if nd > 0:
                node_vec[i] = d / nd * nb

    total = contrib.sum(axis=0)
    azimuth = math.degrees(math.atan2(total[0], total[1])) % 360.0
    azimuth_conf = float(np.linalg.norm(total) / max(np.abs(asym).sum(), 1e-12))

    location, misfit = locate(x, y, z, pairs, lag, c, src_depth, fs)
    return dict(pairs=pairs, asym=asym, lag=lag, node_vec=node_vec,
                node_conf=node_conf, azimuth=azimuth,
                azimuth_conf=azimuth_conf, location=location,
                misfit=misfit, centroid=(float(x.mean()), float(y.mean())),
                n_seg=n_seg, dmax=dmax)


def locate(x, y, z, pairs, lag, c, src_depth=10.0, fs=250.0, n=61):
    """ Source position from the correlation peak lags: lag_ij ~
    (r_j - r_i)/c, grid search (then two finer passes) over the array
    extent enlarged 1.5x on each side, robust misfit = median |error|.
    Returns ((x, y), misfit_s) or (None, misfit_s) when the fit is poor
    (misfit > 3 samples) or the best point is on the search border --
    source too far away: only the azimuth is meaningful. """
    x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
    i, j = pairs[:, 0], pairs[:, 1]
    span = max(x.max() - x.min(), y.max() - y.min(), 1.0)
    cx, cy = (x.max() + x.min()) / 2, (y.max() + y.min()) / 2
    half = span * 2.0
    best = None
    for _ in range(3):
        gx = np.linspace(cx - half, cx + half, n)
        gy = np.linspace(cy - half, cy + half, n)
        GX, GY = [a.ravel() for a in np.meshgrid(gx, gy)]
        mis = np.empty(len(GX))
        for c0 in range(0, len(GX), 512):
            px, py = GX[c0:c0 + 512, None], GY[c0:c0 + 512, None]
            r = np.sqrt((px - x) ** 2 + (py - y) ** 2 + (z - src_depth) ** 2)
            pred = (r[:, j] - r[:, i]) / c
            mis[c0:c0 + 512] = np.median(np.abs(pred - lag[None, :]), axis=1)
        k = int(np.argmin(mis))
        on_border = (k % n in (0, n - 1)) or (k // n in (0, n - 1))
        if best is None:
            first_border = on_border
        best = (GX[k], GY[k], float(mis[k]))
        cx, cy = GX[k], GY[k]
        half = half * 4.0 / (n - 1)
    if first_border or best[2] > 3.0 / fs:
        return None, best[2]
    return (float(best[0]), float(best[1])), best[2]


def azimuthFrom(p0, p1):
    """Azimuth (deg, N=0 clockwise) from point p0 to p1."""
    return math.degrees(math.atan2(p1[0] - p0[0], p1[1] - p0[1])) % 360.0


# ---------------------------------------------------------------------------
# Plot / QC: line and OBN numbers, correlations of one OBN, SEG-Y output
# ---------------------------------------------------------------------------
def lineObn(ids):
    """(line, obn) int arrays from the receiver ids: first 4 digits =
    line, last 4 = node/receiver (OBN ids have 9 digits, PRM ids 8, as in
    the receivers ascii); ids that don't fit (shorter than 8) -> line 0
    and node = position in the file."""
    lines, obns = [], []
    for n, s in enumerate(ids):
        s = str(s).strip()
        try:
            if len(s) < 8:
                raise ValueError(s)
            lines.append(int(s[0:4]))
            obns.append(int(s[-4:]))
        except ValueError:
            lines.append(0)
            obns.append(n + 1)
    return np.array(lines, dtype=int), np.array(obns, dtype=int)


def _segSpectra(traces, fs, fmin, fmax, seg_len, whiten):
    """(spec (n, n_seg, nf), nfft): spectra of the tapered segments of each
    trace, optionally whitened, zero outside fmin..fmax -- the same
    pre-processing as direction()."""
    traces = np.atleast_2d(traces)
    n, nt = traces.shape
    seg = min(max(int(seg_len * fs), 16), nt)
    n_seg = max(nt // seg, 1)
    nfft = 1 << int(math.ceil(math.log2(2 * seg)))
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    band = (f >= fmin) & (f <= fmax)
    taper = np.hanning(seg)
    spec = np.empty((n, n_seg, len(f)), dtype=np.complex64)
    for i in range(n):
        for s in range(n_seg):
            u = traces[i, s * seg:(s + 1) * seg].astype(float)
            U = np.fft.rfft((u - u.mean()) * taper, nfft)
            if whiten:
                amp = np.convolve(np.abs(U), np.ones(9) / 9.0, mode='same')
                U = U / np.maximum(amp, 1e-12 * (amp.max() or 1))
            U[~band] = 0
            spec[i, s] = U
    return spec, nfft


def correlate(traces, master, others, fs, fmin=5.0, fmax=80.0, seg_len=20.0,
              whiten=True, maxlag=2.0):
    """ Cross-correlations C(tau) = sum u_master(t) u_other(t + tau) (stacked
    over segments, same processing as direction()), tau = -maxlag..maxlag.
    Returns (lags (L,), cc (len(others), L)); others may include master
    itself (its autocorrelation, always symmetric). Positive lag energy =
    noise reaches the master first = source on the master's side. """
    idx = [master] + list(others)
    spec, nfft = _segSpectra(traces[idx], fs, fmin, fmax, seg_len, whiten)
    w = min(int(round(maxlag * fs)), nfft // 2 - 1)
    Cf = (np.conj(spec[0:1]) * spec[1:]).sum(axis=1)
    cc = np.fft.irfft(Cf, nfft, axis=1)
    cc = np.concatenate([cc[:, nfft - w:], cc[:, :w + 1]], axis=1)
    return np.arange(-w, w + 1) / fs, cc


def bandSpectra(traces, fs, fmin, fmax, seg_len, whiten, progress=None):
    """ Segment spectra of every trace kept only at the band bins, for
    many correlations with the same traces (VSGs): (spec (n, n_seg, nb)
    complex64, bins (nb,) indices in the rfft of length nfft, nfft), or
    None if cancelled. Same pre-processing as _segSpectra/direction(). """
    traces = np.atleast_2d(traces)
    n, nt = traces.shape
    seg = min(max(int(seg_len * fs), 16), nt)
    n_seg = max(nt // seg, 1)
    nfft = 1 << int(math.ceil(math.log2(2 * seg)))
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    bins = np.flatnonzero((f >= fmin) & (f <= fmax))
    if len(bins) == 0:
        raise ValueError("nenhuma frequencia na banda %.3f-%.3f Hz" % (fmin, fmax))
    taper = np.hanning(seg)
    spec = np.empty((n, n_seg, len(bins)), dtype=np.complex64)
    for i in range(n):
        u = traces[i, :n_seg * seg].reshape(n_seg, seg).astype(float)
        u = (u - u.mean(axis=1, keepdims=True)) * taper
        U = np.fft.rfft(u, nfft, axis=1)
        if whiten:
            k = np.ones(9) / 9.0
            amp = np.array([np.convolve(np.abs(r), k, mode='same') for r in U])
            U = U / np.maximum(amp, 1e-12 * (amp.max() or 1))
        spec[i] = U[:, bins]
        if progress is not None and i % 50 == 0 and progress(i, n) is False:
            return None
    return spec, bins, nfft


def crossCorrelations(spec, bins, nfft, fs, master, others, maxlag,
                      symmetric=False):
    """ Correlations of trace `master` with `others` from bandSpectra
    (stacked over the segments, divided by their number): (lags, cc
    (len(others), L)), lag -maxlag..maxlag; symmetric: causal + acausal
    averaged, lag 0..maxlag. """
    Cf = (np.conj(spec[master])[None] * spec[others]).mean(axis=1)
    full = np.zeros((len(others), nfft // 2 + 1), dtype=np.complex64)
    full[:, bins] = Cf
    cc = np.fft.irfft(full, nfft, axis=1)
    w = min(int(round(maxlag * fs)), nfft // 2 - 1)
    if symmetric:
        pos = cc[:, :w + 1]
        neg = np.concatenate([cc[:, :1], cc[:, nfft - w:][:, ::-1]], axis=1)
        return np.arange(0, w + 1) / fs, 0.5 * (pos + neg)
    cc = np.concatenate([cc[:, nfft - w:], cc[:, :w + 1]], axis=1)
    return np.arange(-w, w + 1) / fs, cc


def dispersionImage(traces, fs, t0, offsets, side='causal', fmin=0.1,
                    fmax=3.0, cmin=200.0, cmax=3000.0, nc=300, eps=1e-3,
                    df=0.005):
    """ Phase-shift stacking (Park et al. 1998; paper eq. 17) of a virtual
    source gather: D(w, c) = |sum_j U(w, x_j)/(|U(w, x_j)| + eps) exp(i w
    x_j / c)|, normalised per frequency (kinematics only, no amplitudes).
    traces (n, ns) with first sample at lag t0 (s); offsets (n,) -> x_j =
    |offset|. side: 'causal' (tau >= 0: propagation away from the virtual
    source), 'acausal' (tau <= 0, time-reversed) or 'both' (their mean).
    df: frequency sampling of the image (zero padding; the true
    resolution stays ~1/tau_max). Returns (f (nf,), c (nc,), D (nc, nf)). """
    tr = np.asarray(traces, dtype=float)
    ns = tr.shape[1]
    lag = t0 + np.arange(ns) / fs
    i0 = int(np.argmin(np.abs(lag)))
    pos = tr[:, i0:]
    neg = tr[:, i0::-1]
    m = min(pos.shape[1], neg.shape[1]) if side == 'both' else None
    if side == 'causal':
        one = pos
    elif side == 'acausal':
        one = neg
    elif side == 'both':
        one = 0.5 * (pos[:, :m] + neg[:, :m])
    else:
        raise ValueError("side: causal, acausal ou both")
    if one.shape[1] < 4:
        raise ValueError("lado %s do VSG sem amostras" % side)
    nt = one.shape[1]
    taper = np.ones(nt)
    k = max(1, nt // 10)
    taper[-k:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(k) / k)
    nfft = 1 << int(np.ceil(np.log2(max(2 * nt, fs / df if df else 0))))
    U = np.fft.rfft(one * taper, nfft, axis=1)
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    keep = (f >= max(fmin, f[1])) & (f <= fmax)
    if not keep.any():
        raise ValueError("nenhuma frequencia entre %.3f e %.3f Hz" % (fmin, fmax))
    f, U = f[keep], U[:, keep]
    Un = U / (np.abs(U) + eps * np.abs(U).max(axis=0, keepdims=True) + 1e-30)
    x = np.abs(np.asarray(offsets, dtype=float))
    c = np.linspace(cmin, cmax, int(nc))
    w = 2 * np.pi * f
    D = np.empty((len(c), len(f)))
    for j, cj in enumerate(c):
        D[j] = np.abs((Un * np.exp(1j * np.outer(x, w) / cj)).sum(axis=0))
    D /= np.maximum(D.max(axis=0, keepdims=True), 1e-30)
    return f, c, D


def asymmetry(lags, cc, window):
    """(Ec - Ea) / (Ec + Ea) of each row of cc inside |tau| <= window[i]."""
    out = np.zeros(len(cc))
    for i in range(len(cc)):
        c = (lags > 0) & (lags <= window[i])
        a = (lags < 0) & (lags >= -window[i])
        ec, ea = float((cc[i, c] ** 2).sum()), float((cc[i, a] ** 2).sum())
        out[i] = (ec - ea) / (ec + ea) if ec + ea > 0 else 0.0
    return out


# ---------------------------------------------------------------------------
# SeaSeis .cseis (format version 0.4, the one SeaView/seaseis write): ASCII
# "CSEIS0.4", int32 size of the file header, file header (super header +
# trace-header definitions), then per trace the header values (packed in the
# order defined, native types) + nsamp float32. Little-endian (as written by
# seaseis on x86).
# ---------------------------------------------------------------------------
_CS_TYPES = {1: '<i4', 2: '<f4', 3: '<f8', 4: 'i1', 6: '<i8', 11: '<i2',
             12: '<u2'}
_CS_CODE = {'i': 1, 'f': 2, 'd': 3}

# (name, type, description) of the trace headers written by writeCseis.
# time_samp1/_us must come first: SeaSeis always defines them first and
# copies the trace-header block as is.
CSEIS_HEADERS = [
    ('time_samp1', 'i', 'Absolute time of first sample [s], seconds since 01-Jan-1970'),
    ('time_samp1_us', 'i', 'Absolute time of first sample [us], fraction'),
    ('trcno', 'i', 'Trace number'),
    ('ffid', 'i', 'Field file ID number'),
    ('chan', 'i', 'Channel number (1: one component; the receiver is rcv)'),
    ('linenum', 'i', 'Line number'),
    ('rcv', 'i', 'Receiver station number'),
    ('obn_id', 'i', 'Receiver id (first 4 digits = line, last 4 = node)'),
    ('source', 'i', 'Source station/Shot point number'),
    ('offset', 'f', 'Source-receiver offset (signed) [m]'),
    ('rec_x', 'd', 'Receiver X coordinate [m]'),
    ('rec_y', 'd', 'Receiver Y coordinate [m]'),
    ('rec_elev', 'f', 'Receiver elevation [m]'),
    ('rec_wdep', 'f', 'Water depth at receiver [m]'),
    ('sou_x', 'd', 'Source X coordinate [m]'),
    ('sou_y', 'd', 'Source Y coordinate [m]'),
    ('sou_z', 'f', 'Source Z coordinate [m]'),
    ('sou_elev', 'f', 'Source elevation [m]'),
    ('delay_time', 'f', 'Delay time [ms]'),
    ('nsamp', 'i', 'Number of live samples'),
    ('sampint_us', 'i', 'Sample interval [us]'),
]


# start of the recording, in the .cseis made from HDF5 (the same as
# time_samp1; with `mes`, `dia` is the day of the month, not the julian day)
TIME_HEADERS = [
    ('ano', 'i', 'Start of the recording: year'),
    ('mes', 'i', 'Start of the recording: month'),
    ('dia', 'i', 'Start of the recording: day of the month'),
    ('hora', 'i', 'Start of the recording: hour'),
    ('min', 'i', 'Start of the recording: minute'),
    ('seg', 'i', 'Start of the recording: second'),
]


def writeCseis(path, data, fs, headers, defs=None):
    """ createCseis with the samples of `data` (n, ns) float32. """
    data = np.atleast_2d(np.asarray(data, dtype='<f4'))
    out = createCseis(path, data.shape[0], data.shape[1], fs, headers, defs)
    out[:] = data
    out.flush()


def createCseis(path, n, ns, fs, headers, defs=None):
    """ .cseis readable by SeaView/seaseis with n traces of ns samples, all
    zero; returns the samples as a writable (n, ns) map of the file, so that
    long data can be written in pieces. Sample interval 1/fs; headers = list (per trace) of
    dicts name -> value for the headers in `defs` (default CSEIS_HEADERS;
    missing values = 0). trcno, nsamp and sampint_us are filled in. """
    head, hv, trace = _cseisHead(n, ns, fs, headers, defs)
    with open(path, 'wb') as fh:
        fh.write(head)
        fh.truncate(len(head) + n * trace.itemsize)
    out = np.memmap(path, dtype=trace, mode='r+', offset=len(head), shape=(n,))
    out['h'] = hv
    return out['s']


def _cseisHead(n, ns, fs, headers, defs=None):
    """ (bytes before the first trace, trace headers (n,), dtype of one trace
    with fields h = headers and s = samples) of a .cseis. """
    defs = defs or CSEIS_HEADERS
    dt_ms = 1000.0 / fs
    h = bytearray()
    h += struct.pack('<ifiiif', ns, dt_ms, 110, 500, 0, 1.0)  # XT domain
    h += struct.pack('<ddiidddd', 0.0, 0.0, 1, 1, 0.0, 0.0, 0.0, 90.0)
    h += struct.pack('<i', 0)                       # no ensemble keys
    rec = np.dtype([(name, _CS_TYPES[_CS_CODE[t]]) for name, t, _ in defs])
    h += struct.pack('<iii', 4, rec.itemsize, len(defs))
    for name, t, desc in defs:
        nb, db = name.encode(), desc.encode()
        h += struct.pack('<bii', _CS_CODE[t], 1, len(nb)) + nb
        h += struct.pack('<i', len(db)) + db
    hv = np.zeros(n, dtype=rec)
    for i in range(n):
        vals = dict(headers[i]) if i < len(headers) else {}
        vals.setdefault('trcno', i + 1)
        vals.setdefault('nsamp', ns)
        vals.setdefault('sampint_us', int(round(1e6 / fs)))
        for k, v in vals.items():
            if k in rec.names and v is not None:
                hv[k][i] = v
    return (b'CSEIS0.4' + struct.pack('<i', len(h)) + bytes(h), hv,
            np.dtype([('h', rec), ('s', '<f4', (ns,))]))


def readCseis(path, mmap=False, headers=True):
    """ (traces (n, ns) float32, fs, headers dict name -> array (n,)) of a
    .cseis written by SeaSeis (versions 0.3/0.4, 4-byte samples). mmap:
    traces stay on disk (read-only memmap, read when indexed) and only the
    headers are loaded -- for indexing big files. headers=False (with
    mmap): not even those (they sit before every trace, so reading them
    touches the whole file on disk) -- shape and fs only, {} headers. """
    with open(path, 'rb') as fh:
        ident = fh.read(8)
        if not ident.startswith((b'CSEIS', b'OSEIS')):
            raise ValueError("%s nao e um arquivo SeaSeis (.cseis)" % path)
        if ident[5:8] not in (b'0.3', b'0.4'):
            raise ValueError("versao .cseis %s nao suportada (so 0.3/0.4)"
                             % ident[5:8].decode('ascii', 'replace'))
        size = struct.unpack('<i', fh.read(4))[0]
        h = fh.read(size)
        ns, dt_ms = struct.unpack('<if', h[:8])
        nkeys = struct.unpack('<i', h[80:84])[0]
        p = 84
        for _ in range(nkeys):
            p += 4 + struct.unpack('<i', h[p:p + 4])[0]
        bps, hblock, nh = struct.unpack('<iii', h[p:p + 12])
        p += 12
        if bps != 4:
            raise ValueError("amostras comprimidas (%d bytes) nao suportadas" % bps)
        fields, used = [], 0
        for k in range(nh):
            t = h[p]
            ne, sn = struct.unpack('<ii', h[p + 1:p + 9])
            name = h[p + 9:p + 9 + sn].decode('ascii', 'replace')
            p += 9 + sn
            p += 4 + struct.unpack('<i', h[p:p + 4])[0]
            if t == 5:
                fmt = 'S%d' % ne
            elif t in _CS_TYPES:
                fmt = _CS_TYPES[t] if ne == 1 else (_CS_TYPES[t], (ne,))
            else:
                raise ValueError("tipo de cabecalho %d (%s) nao suportado" % (t, name))
            if name in [f[0] for f in fields]:
                name = '%s_%d' % (name, k)
            fields.append((name, fmt))
        rec = np.dtype(fields)
        if rec.itemsize != hblock:
            raise ValueError("cabecalho de traco inconsistente (%d != %d bytes)"
                             % (rec.itemsize, hblock))
        dtype = [('h', rec), ('s', '<f4', (ns,))]
        if mmap:
            start = fh.tell()
            nrec, extra = divmod(os.path.getsize(path) - start, np.dtype(dtype).itemsize)
            if extra:                        # incomplete last trace (cut file)
                warnings.warn("%s: arquivo incompleto, %d bytes do ultimo traco "
                              "ignorados (%d tracos inteiros)"
                              % (os.path.basename(path), extra, nrec))
            raw = np.memmap(path, dtype=dtype, mode='r', offset=start, shape=(nrec,))
            if not headers:
                return raw['s'], 1000.0 / dt_ms, {}
            hb = np.array(raw['h'])              # all trace headers in one pass
            heads = {name: hb[name] for name in rec.names}
            return raw['s'], 1000.0 / dt_ms, heads
        raw = np.fromfile(fh, dtype=dtype)
    heads = {name: raw['h'][name] for name in rec.names}
    return raw['s'].astype(np.float32), 1000.0 / dt_ms, heads


def _sidecar(path):
    return os.path.splitext(path)[0] + '.json'


def _idNumber(s):
    try:
        return int(str(s).strip())
    except ValueError:
        return 0


def saveCseis(path, traces, ids, rx, ry, rz, fs, meta):
    """Modelled noise -> .cseis (headers: line/OBN, receiver X/Y/depth,
    source X/Y/depth and offset) + <name>.json with the parameters."""
    lines, obns = lineObn(ids)
    src = meta.get('source')
    heads = []
    for i in range(len(ids)):
        h = dict(ffid=lines[i], linenum=lines[i], chan=1, rcv=obns[i],
                 obn_id=_idNumber(ids[i]), rec_x=rx[i], rec_y=ry[i],
                 rec_wdep=rz[i], rec_elev=-rz[i])
        if src:
            h.update(sou_x=src[0], sou_y=src[1], sou_z=src[2], sou_elev=-src[2],
                     offset=math.hypot(rx[i] - src[0], ry[i] - src[1]))
        heads.append(h)
    writeCseis(path, traces, fs, heads)
    with open(_sidecar(path), 'w') as fh:
        json.dump(dict(meta, ids=[str(x) for x in ids]), fh, indent=1)


_LN_RE = re.compile(r'[Ll]0*(\d+)\D{0,3}[Nn]0*(\d+)')
# a recorded line file: L<line>[_...].cseis (e.g. DATA/L1281.cseis)
_L_RE = re.compile(r'^[Ll]0*(\d{1,4})(?!\d)')


def traceIds(h, path, n, first=0):
    """ (ids, x, y, z) of the n traces of a .cseis from its headers `h`:
    the id from obn_id, else linenum/rcv, else the L<line>N<obn> of the
    file name, else L<line> of the file name + rcv, else ffid/chan; x, y,
    z (depth) NaN when the file has none; ids without any of these =
    line 0, node = first + position. """
    name = os.path.basename(path)
    m = _LN_RE.search(name)
    ml = _L_RE.match(name)

    def get(k):
        return h[k].astype(float) if k in h else np.zeros(n)
    x, y = get('rec_x'), get('rec_y')
    oid, ln, rv = get('obn_id'), get('linenum'), get('rcv')
    ff, ch = get('ffid'), get('chan')
    ids = []
    for i in range(n):
        if oid[i] > 0:
            # the id is stored as a number: rebuild its leading zeros
            # from line/receiver (OBN 9 digits LLLL0NNNN, PRM 8 digits
            # LLLLNNNN), else 9 digits
            rid = '%09d' % oid[i]
            if ln[i] > 0 and rv[i] > 0:
                for fmt in ('%04d%04d', '%04d0%04d'):
                    if int(fmt % (ln[i], rv[i])) == int(oid[i]):
                        rid = fmt % (ln[i], rv[i])
                        break
            ids.append(rid)
        elif ln[i] > 0 and rv[i] > 0:
            ids.append('%04d0%04d' % (ln[i], rv[i]))
        elif m and n == 1:
            ids.append('%04d0%04d' % (int(m.group(1)), int(m.group(2))))
        elif ml and rv[i] > 0:
            ids.append('%04d0%04d' % (int(ml.group(1)), rv[i]))
        elif ff[i] > 0 and ch[i] > 0:
            ids.append('%04d0%04d' % (ff[i], ch[i]))
        else:
            ids.append('%04d0%04d' % (0, first + i + 1))
    wd, el = get('rec_wdep'), get('rec_elev')
    z = np.where(wd != 0, np.abs(wd), np.where(el != 0, np.abs(el), np.nan))
    nox = (x == 0) & (y == 0)
    return ids, np.where(nox, np.nan, x), np.where(nox, np.nan, y), z


# start time of each trace: (year, julian day, hour, min, sec) headers under
# any of these names (day of the month when there is also a month header),
# else time_samp1 (+ time_samp1_us), seconds since 1970
_TIME_NAMES = (('ano', 'year', 'time_year', 'yr'),
               ('dia', 'dia_juliano', 'julian_day', 'jday', 'day', 'time_day'),
               ('hora', 'hour', 'time_hour', 'hr'),
               ('min', 'minute', 'time_min'),
               ('seg', 'sec', 'second', 'time_sec'))
_MONTH_NAMES = ('mes', 'month', 'time_month')


def traceStartTimes(h):
    """ (t0 seconds since 1970 per trace, source) from the headers `h` of a
    .cseis, or (None, reason) when they carry no time. source names the
    headers used, e.g. 'ano dia hora min seg' or 'time_samp1'. """
    found = []
    for names in _TIME_NAMES:
        k = next((k for k in names if k in h), None)
        if k is None:
            break
        found.append(k)
    if len(found) == 5:
        yr, jd, hr, mi, se = (np.asarray(h[k], dtype=float) for k in found)
        if np.all(yr > 0) and np.all(jd > 0):
            k = next((k for k in _MONTH_NAMES if k in h and np.all(h[k] > 0)), None)
            month = np.ones(len(yr)) if k is None else np.asarray(h[k])
            days = np.array([(np.datetime64('%04d-%02d-01' % (int(a), int(m))) -
                              np.datetime64('1970-01-01')).astype(int)
                             for a, m in zip(yr, month)], dtype=float)
            if k is not None:
                found.insert(1, k)
            t0 = (days + jd - 1) * 86400.0 + hr * 3600.0 + mi * 60.0 + se
            if 'time_samp1_us' in h:
                t0 = t0 + np.asarray(h['time_samp1_us'], dtype=float) * 1e-6
            return t0, ' '.join(found)
    if 'time_samp1' in h:
        t0 = np.asarray(h['time_samp1'], dtype=float)
        if 'time_samp1_us' in h:
            t0 = t0 + np.asarray(h['time_samp1_us'], dtype=float) * 1e-6
        if np.any(t0 != 0):
            return t0, 'time_samp1'
    if len(found) == 5:
        return None, "cabecalhos %s com ano/dia zerados" % ' '.join(found)
    return None, ("sem cabecalho de tempo (ano dia hora min seg ou "
                  "time_samp1 preenchido)")


def timeAlignment(h, fs):
    """ dict(t0 (or None), source, aligned (bool or None), spread [s],
    dt0 [s] of each trace from the earliest) -- aligned when every trace
    starts within half a sample of the others. """
    t0, src = traceStartTimes(h)
    if t0 is None:
        return dict(t0=None, source=src, aligned=None, spread=None, dt0=None)
    dt0 = t0 - t0.min()
    spread = float(dt0.max()) if len(dt0) else 0.0
    return dict(t0=t0, source=src, aligned=spread <= 0.5 / fs,
                spread=spread, dt0=dt0)


# ---------------------------------------------------------------------------
# Recorded PRM data in HDF5 (DATA/PRM/*.h5): one group per receiver
#   /<id>  attrs Id, GroupX, GroupY
#   /<id>/<component>/traces      (nrec, ns) float32, attrs dt_s
#   /<id>/<component>/trace_info  TraceIdx, Year, Day (julian), Hour,
#                                 Minute, Second of each record
# Records of one receiver are consecutive pieces of a continuous recording.
#
# OBN recordings use another layout ("array"): one record of every receiver
#   /data (nreceivers, nchannels, ns) float32; with 2 channels:
#       1 = hydrophone, 2 = vertical geophone (H5_CHANNELS)
#   /header/dt [s], /header/time [s since 1970]
#   /metadata/REC_X, REC_Y, elevation, sensor_id ('..._RID<9 digits>.P...'),
#   /metadata/year, day, hour, minute, second
H5_COMPONENT = 'P_Hydrophone'
H5_INSTALL = ("o Python do programa nao tem o modulo h5py (leitura de HDF5). "
              "Instale com:  sudo dnf install python3-h5py")


def _epoch(year, day, hour, minute, second):
    """ Seconds since 1970 of (year, julian day, h, min, s) arrays. """
    year = np.asarray(year, dtype=int)
    days = np.array([(np.datetime64('%04d-01-01' % a) -
                      np.datetime64('1970-01-01')).astype(int) for a in year],
                    dtype=float)
    return ((days + np.asarray(day, dtype=float) - 1) * 86400.0 +
            np.asarray(hour, dtype=float) * 3600.0 +
            np.asarray(minute, dtype=float) * 60.0 +
            np.asarray(second, dtype=float))


H5_CHANNELS = ('hidrofone', 'geofone_vertical')


def h5ChannelName(channel, nchan):
    """ Name of channel 1, 2, ... of the array layout (canal<n> when the
    file does not have the usual 2 channels). """
    if nchan == len(H5_CHANNELS):
        return H5_CHANNELS[channel - 1]
    return 'canal%d' % channel


def h5Channels(path):
    """ Number of channels of an HDF5 file in the array layout (/data);
    0 for the layout with one group per receiver. """
    try:
        import h5py
    except ImportError:
        raise ImportError(H5_INSTALL)
    with h5py.File(path, 'r') as f:
        return _h5ArrayChannels(f)


def _h5ArrayChannels(f):
    d = f.get('data')
    return int(d.shape[1]) if getattr(d, 'ndim', 0) == 3 else 0


def _readH5Array(f, channel, attrs, samples=True):
    """ readH5 of the array layout: channel = 1, 2, ... Also returns z
    (depth, positive) and clock_diff_s = /header/time minus the start in
    /metadata in whole hours (None if one is missing). The start used is
    /header/time moved to the hour of /metadata: the seconds of /metadata
    are always 0, even in the files that start at 10, 20, ... s.
    samples=False: without traces, dead and rms (nothing of /data is read). """
    data = f['data']
    n, nchan, ns = data.shape
    if not 1 <= channel <= nchan:
        raise ValueError("canal %d nao existe (o arquivo tem %d)" % (channel, nchan))
    if not n or not ns:
        raise ValueError("/data esta vazio")

    def get(name):
        d = f.get(name)
        return None if d is None else np.atleast_1d(d[()])

    def column(name):
        v = get('metadata/' + name)
        if v is not None and len(v) != n:
            raise ValueError("metadata/%s tem %d valores para %d receptores"
                             % (name, len(v), n))
        return v
    dt = get('header/dt')
    if dt is None or not dt[0] > 0:
        raise ValueError("sem header/dt")
    fs = 1.0 / float(dt[0])

    sensor = column('sensor_id')
    if sensor is None:
        raise ValueError("sem metadata/sensor_id")
    ids = []
    for s in sensor:
        s = s.decode('utf-8', 'replace') if isinstance(s, bytes) else str(s)
        m = re.search(r'RID(\d+)', s)
        if not m:
            raise ValueError("sensor_id sem RID<numero>: %s" % s)
        ids.append(m.group(1))

    clock = get('header/time')
    clock = None if clock is None else float(clock[0])
    parts = [column(k) for k in ('year', 'day', 'hour', 'minute', 'second')]
    diff = None
    if any(p is None for p in parts):
        if clock is None:
            raise ValueError("sem tempo de inicio (metadata ou header/time)")
        first = np.full(n, clock)
    else:
        first = _epoch(*parts) if clock is None else (
            parts[2] * 3600.0 + parts[3] * 60.0 + parts[4])
        if np.ptp(first) > 0:
            raise ValueError("receptores com inicios diferentes em /metadata")
        if clock is not None:
            # whole hours between the two clocks (either date)
            diff = 3600.0 * round(((clock - first[0] + 43200) % 86400 - 43200) / 3600.0)
            first = np.full(n, clock - diff)
    nan = np.full(n, np.nan)
    x, y, elev = (nan if v is None else v.astype(float)
                  for v in (column('REC_X'), column('REC_Y'), column('elevation')))
    d = dict(fs=fs, t0=float(first[0]), ids=ids, x=x, y=y, z=np.abs(elev),
             first=first, nrec=np.ones(n, int), rec_s=ns / fs,
             gap_s=np.zeros(n), component=h5ChannelName(channel, nchan),
             attrs=attrs, clock_diff_s=diff, nt=ns)
    if samples:
        tr = data[:, channel - 1, :].astype(np.float32)
        d.update(traces=tr, dead=np.ptp(tr, axis=1) == 0,
                 rms=tr.std(axis=1, dtype=np.float64))
    return d


def readH5(path, component=H5_COMPONENT, progress=None, channel=1):
    """ PRM recording in HDF5 -> dict:
    traces (n, nt) float32 -- the records of each receiver placed at their
        start time on a common time axis (zeros where a record is missing),
    fs, t0 (start of the axis, s since 1970), ids (str, from Id), x, y,
    first (start of the first record of each receiver), nrec, rec_s
    (record length), gap_s (missing time of each receiver), dead (receivers
    whose samples are all equal), rms (of each receiver), component, attrs
    (of the file).
    progress(i, n) is called per receiver.
    Files in the array layout (/data): see _readH5Array; `channel` is used
    instead of `component`. """
    try:
        import h5py
    except ImportError:
        raise ImportError(H5_INSTALL)
    with h5py.File(path, 'r') as f:
        attrs = {k: (v.decode() if isinstance(v, bytes) else
                     v.item() if hasattr(v, 'item') else v)
                 for k, v in f.attrs.items()}
        if _h5ArrayChannels(f):
            return _readH5Array(f, channel, attrs)
        keys = [k for k in f.keys() if isinstance(f[k], h5py.Group)]
        recs = []
        dt = None
        for i, k in enumerate(keys):
            g = f[k]
            comp = component if component in g else next(
                (c for c in g.keys() if 'traces' in g[c]), None)
            if comp is None:
                continue
            ds = g[comp]['traces']
            d = float(ds.attrs.get('dt_s', attrs.get('dt_s', 0)) or 0)
            if d <= 0:
                raise ValueError("%s: sem dt_s" % k)
            if dt is None:
                dt = d
            elif abs(d - dt) > 1e-9:
                raise ValueError("amostragem diferente em %s (%g x %g s)"
                                 % (k, d, dt))
            ti = g[comp]['trace_info'][:]
            t = _epoch(ti['Year'], ti['Day'], ti['Hour'], ti['Minute'],
                       ti['Second'])
            recs.append((str(int(g.attrs.get('Id', int(k)))),
                         float(g.attrs.get('GroupX', np.nan)),
                         float(g.attrs.get('GroupY', np.nan)),
                         comp, t, ds[:].astype(np.float32)))
            if progress:
                progress(i + 1, len(keys))
    if not recs:
        raise ValueError("nenhum receptor com tracos em %s" % path)
    fs = 1.0 / dt
    t0 = min(r[4].min() for r in recs)
    nt = max(int(round((r[4].max() - t0) * fs)) + r[5].shape[1] for r in recs)
    n = len(recs)
    out = np.zeros((n, nt), np.float32)
    first, gap, nrec, dead = (np.zeros(n), np.zeros(n), np.zeros(n, int),
                              np.zeros(n, bool))
    for i, (_, _, _, _, t, tr) in enumerate(recs):
        cover = np.zeros(nt, bool)
        for j in np.argsort(t):
            a = int(round((t[j] - t0) * fs))
            b = min(a + tr.shape[1], nt)
            out[i, a:b] = tr[j, :b - a]
            cover[a:b] = True
        first[i] = t.min()
        gap[i] = (nt - cover.sum()) / fs
        nrec[i] = len(t)
        dead[i] = bool(np.ptp(tr) == 0)
    rec_s = max(r[5].shape[1] for r in recs) / fs
    rms = out.std(axis=1, dtype=np.float64)          # RMS about the mean
    return dict(traces=out, fs=fs, t0=float(t0), ids=[r[0] for r in recs],
                x=np.array([r[1] for r in recs]), y=np.array([r[2] for r in recs]),
                first=first, nrec=nrec, rec_s=rec_s, gap_s=gap, dead=dead,
                rms=rms,
                component=recs[0][3], attrs=attrs)


def h5ToCseis(path, out, component=H5_COMPONENT, progress=None, channel=1):
    """ PRM or OBN HDF5 recording -> .cseis (one continuous trace per receiver,
    chan=1, receiver in linenum/rcv/obn_id, rec_x/rec_y, time_samp1 = start
    of the common time axis) + <name>.json (source, ids, per receiver
    first record, missing time, dead). Returns the readH5 dict (without
    the traces). """
    d = readH5(path, component, progress, channel)
    writeCseis(out, d['traces'], d['fs'], _h5Heads(d),
               CSEIS_HEADERS + TIME_HEADERS)
    d.pop('traces')
    _h5Sidecar(out, d, [path])
    return d


def timeHeads(t0):
    """ time_samp1 and the TIME_HEADERS values of a start time (s since 1970). """
    sec = int(math.floor(t0))
    t = time.gmtime(sec)
    return dict(time_samp1=sec, time_samp1_us=int(round((t0 - sec) * 1e6)),
                ano=t.tm_year, mes=t.tm_mon, dia=t.tm_mday, hora=t.tm_hour,
                min=t.tm_min, seg=t.tm_sec)


def _h5Heads(d):
    """ .cseis trace headers of a readH5 dict. """
    lines, obns = lineObn(d['ids'])
    start = timeHeads(d['t0'])
    heads = [dict(start, ffid=lines[i], linenum=lines[i], chan=1, rcv=obns[i],
                  obn_id=_idNumber(d['ids'][i]), rec_x=d['x'][i],
                  rec_y=d['y'][i]) for i in range(len(d['ids']))]
    for i, z in enumerate(d.get('z', ())):
        if np.isfinite(z):
            heads[i]['rec_wdep'] = z
    return heads


def _h5Sidecar(out, d, paths):
    """ <name>.json of a .cseis made from the HDF5 files `paths`. """
    obn = len(d['ids'][0]) == 9             # OBN ids have 9 digits, PRM 8
    meta = dict(kind='data', time_headers=True, clock_diff_s=d.get('clock_diff_s'),
                receivers='obn_receivers' if obn else 'prm_receivers',
                source_h5=os.path.abspath(paths[0]),
                source_h5s=[os.path.abspath(p) for p in paths],
                component=d['component'],
                t0=d['t0'], rec_s=d['rec_s'],
                first=d['first'].tolist(), nrec=d['nrec'].tolist(),
                gap_s=d['gap_s'].tolist(), dead=d['dead'].tolist(),
                rms=d['rms'].tolist(),
                h5_attrs=d['attrs'], ids=list(d['ids']))
    with open(_sidecar(out), 'w') as fh:
        json.dump(meta, fh, indent=1, default=str)


def _joinPlan(parts, out, nfiles=1):
    """ How to join readH5 dicts (with path and nt = samples) in time: sorts
    `parts`, sets a = first sample of each one, and returns (dict with the
    fields common to the result, id -> trace, number of samples). Checks
    that they fit together and that nfiles outputs fit in the disk. """
    parts.sort(key=lambda d: d['t0'])
    ids, pos = [], {}
    x, y, z = [], [], []
    for d in parts:
        name = os.path.basename(d['path'])
        if len(set(d['ids'])) != len(d['ids']):
            raise ValueError("%s: receptor repetido" % name)
        if abs(d['fs'] - parts[0]['fs']) > 1e-6 * d['fs']:
            raise ValueError("%s: amostragem diferente dos outros arquivos" % name)
        if d['component'] != parts[0]['component']:
            raise ValueError("%s: componente %s, os outros tem %s"
                             % (name, d['component'], parts[0]['component']))
        dz = d.get('z', np.full(len(d['ids']), np.nan))
        for i, s in enumerate(d['ids']):
            if s not in pos:
                pos[s] = len(ids)
                ids.append(s)
                x.append(d['x'][i])
                y.append(d['y'][i])
                z.append(dz[i])
    fs, t0 = parts[0]['fs'], parts[0]['t0']
    for d in parts:
        d['a'] = int(round((d['t0'] - t0) * fs))
    for a, b in zip(parts, parts[1:]):
        if b['a'] < a['a'] + a['nt']:
            raise ValueError("%s e %s cobrem o mesmo tempo"
                             % (os.path.basename(a['path']), os.path.basename(b['path'])))
    n, nt = len(ids), parts[-1]['a'] + parts[-1]['nt']
    need = 4.0 * n * nt * nfiles
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(out))).free
    if need > 0.95 * free or nt > 2 ** 31 - 1:
        raise ValueError("de %s a %s sao %.1f h, %.1f GB em .cseis (livres: "
                         "%.1f GB). Escolha arquivos mais proximos no tempo."
                         % (os.path.basename(parts[0]['path']),
                            os.path.basename(parts[-1]['path']),
                            nt / fs / 3600, need / 1e9, free / 1e9))
    res = dict(fs=fs, t0=t0, ids=ids, x=np.array(x), y=np.array(y), z=np.array(z),
               rec_s=max(d['rec_s'] for d in parts),
               component=parts[0]['component'], attrs=parts[0]['attrs'],
               clock_diff_s=parts[0].get('clock_diff_s'))
    return res, pos, nt


H5_JOIN_BYTES = 768e6      # samples in memory while joining array files
H5_JOIN_OPEN = 300         # input files kept open


def h5ArraysToCseis(paths, outs, progress=None):
    """ One or more HDF5 files of the array layout joined in time -> one
    .cseis + .json per channel (outs[0] = channel 1, ...), as h5sToCseis.
    The samples go through memory a block of receivers at a time, with all
    channels together, so that every file is read once and the outputs are
    written from start to end. progress(i, n) per piece read. """
    try:
        import h5py
    except ImportError:
        raise ImportError(H5_INSTALL)
    nchan = len(outs)
    files, tmps, fouts = {}, [o + '.tmp' for o in outs], []

    def opened(path):
        if path not in files:
            if len(files) >= H5_JOIN_OPEN:
                files.pop(next(iter(files))).close()
            files[path] = h5py.File(path, 'r')
        return files[path]
    try:
        parts = []
        for p in paths:
            f = opened(p)
            if _h5ArrayChannels(f) != nchan:
                raise ValueError("%s: numero de canais diferente" % os.path.basename(p))
            d = _readH5Array(f, 1, {}, samples=False)
            d['path'] = p
            parts.append(d)
        res, pos, nt = _joinPlan(parts, outs[0], nchan)
        fs, n = res['fs'], len(res['ids'])
        head, hv, trace = _cseisHead(n, nt, fs, _h5Heads(res),
                                     CSEIS_HEADERS + TIME_HEADERS)
        for d in parts:
            d['row'] = np.array([pos[s] for s in d['ids']])
        first, cover = np.full(n, np.inf), np.zeros(n)
        nrec = np.zeros(n, int)
        for d in parts:
            first[d['row']] = np.minimum(first[d['row']], d['first'])
            cover[d['row']] += d['nt'] / fs
            nrec[d['row']] += 1
        rms = np.zeros((nchan, n))
        low, high = np.full((nchan, n), np.inf), np.full((nchan, n), -np.inf)
        step = max(1, int(H5_JOIN_BYTES / (nchan * trace.itemsize)))
        starts = range(0, n, step)
        done, total = 0, len(starts) * len(parts)
        for t in tmps:
            fouts.append(open(t, 'wb'))
            fouts[-1].write(head)
        for r0 in starts:
            r1 = min(r0 + step, n)
            block = [np.zeros(r1 - r0, dtype=trace) for _ in outs]
            for d in parts:
                src = np.flatnonzero((d['row'] >= r0) & (d['row'] < r1))
                if len(src):
                    data = opened(d['path'])['data']
                    if src[-1] - src[0] + 1 == len(src):
                        tr = data[src[0]:src[-1] + 1]
                    else:
                        tr = data[src]
                    rows = d['row'][src]
                    k = rows - r0
                    if (np.diff(k) == 1).all():
                        k = slice(k[0], k[-1] + 1)
                    for c in range(nchan):
                        block[c]['s'][k, d['a']:d['a'] + d['nt']] = tr[:, c]
                    low[:, rows] = np.minimum(low[:, rows], tr.min(axis=2).T)
                    high[:, rows] = np.maximum(high[:, rows], tr.max(axis=2).T)
                done += 1
                if progress:
                    progress(done, total)
            for c in range(nchan):
                block[c]['h'] = hv[r0:r1]
                rms[c, r0:r1] = [v.std(dtype=np.float64) for v in block[c]['s']]
                block[c].tofile(fouts[c])
            del block
        for fh in fouts:
            fh.close()
        gap = nt / fs - cover
        for c, (t, o) in enumerate(zip(tmps, outs)):
            os.replace(t, o)
            _h5Sidecar(o, dict(res, component=h5ChannelName(c + 1, nchan),
                               first=first, nrec=nrec,
                               gap_s=np.where(gap < 0.5 / fs, 0.0, gap),
                               dead=low[c] == high[c], rms=rms[c]),
                       [d['path'] for d in parts])
    finally:
        for fh in list(files.values()) + fouts:
            fh.close()
        for t in tmps:
            if os.path.exists(t):
                os.remove(t)


def h5sToCseis(paths, out, component=H5_COMPONENT, progress=None, channel=1):
    """ Several HDF5 recordings joined in time -> one .cseis + .json, as
    h5ToCseis: each receiver (matched by id) is one trace and each file goes
    to its start time, whatever the order of `paths`; missing time stays
    zero. One file is in memory at a time. progress(i, n) per file read
    (every file is read twice). """
    if len(paths) == 1:
        return h5ToCseis(paths[0], out, component, progress, channel)
    parts = []
    for k, p in enumerate(paths):
        d = readH5(p, component, None, channel)
        d['nt'] = d.pop('traces').shape[1]
        d['path'] = p
        parts.append(d)
        if progress:
            progress(k + 1, 2 * len(paths))
    res, pos, nt = _joinPlan(parts, out)
    fs, n = res['fs'], len(res['ids'])
    first, cover = np.full(n, np.inf), np.zeros(n)
    nrec = np.zeros(n, int)
    total, square = np.zeros(n), np.zeros(n)
    low, high = np.full(n, np.inf), np.full(n, -np.inf)
    tmp = out + '.tmp'
    try:
        data = createCseis(tmp, n, nt, fs, _h5Heads(res),
                           CSEIS_HEADERS + TIME_HEADERS)
        for k, d in enumerate(parts):
            tr = readH5(d['path'], component, None, channel)['traces']
            rows = np.array([pos[s] for s in d['ids']])
            data[rows, d['a']:d['a'] + d['nt']] = tr
            first[rows] = np.minimum(first[rows], d['first'])
            cover[rows] += d['nt'] / fs - d['gap_s']
            nrec[rows] += d['nrec']
            total[rows] += tr.sum(axis=1, dtype=np.float64)
            square[rows] += (tr.astype(np.float64) ** 2).sum(axis=1)
            low[rows] = np.minimum(low[rows], tr.min(axis=1))
            high[rows] = np.maximum(high[rows], tr.max(axis=1))
            if progress:
                progress(len(parts) + k + 1, 2 * len(parts))
        data.flush()
        del data
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    gap = nt / fs - cover
    res.update(first=first, nrec=nrec, gap_s=np.where(gap < 0.5 / fs, 0.0, gap),
               dead=low == high,
               rms=np.sqrt(np.maximum(square / nt - (total / nt) ** 2, 0)))
    _h5Sidecar(out, res, [d['path'] for d in parts])
    return res


# ---------------------------------------------------------------------------
# Recorded .cseis in records (as exported from the field system): every
# receiver has many short records (e.g. 10 s), one trace per record and
# sensor (SENSOR 11 hydrophone, 12-14 geophones, 95 calibration coil),
# all mixed. Joined here into one continuous trace per receiver and sensor,
# like the PRM HDF5 files.
# ---------------------------------------------------------------------------
SENSOR_NAMES = {11: 'hidrofone', 12: 'geofone_vertical', 13: 'geofone_cross',
                14: 'geofone_inline', 95: 'calibracao'}
SENSOR_SKIP = (95,)          # calibration coil: not converted
RAW_DIR = 'BRUTO'            # raw exports here: the joined files go one folder up
LINES_DIR = 'LINHAS'          # the joined per-cable files go here (DATA/LINHAS)


def _recordKeys(h, n):
    """ (receiver key per trace (int64), id per trace (str), sensor per
    trace or None): the receiver from obnd (8-digit PRM id), else obn_id,
    else cable/obn, else rec_x/rec_y. """
    def col(k):
        return np.asarray(h[k]).astype(np.int64) if k in h else None
    sensor = col('SENSOR') if 'SENSOR' in h else col('sensor')
    for k in ('obnd', 'obn_id'):
        v = col(k)
        if v is not None and np.all(v > 0):
            return v, np.array(['%08d' % x for x in v]), sensor
    cb, ob = col('cable'), col('obn')
    if cb is not None and ob is not None and np.all(cb > 0) and np.all(ob > 0):
        v = cb * 10000 + ob
        return v, np.array(['%04d%04d' % (a, b) for a, b in zip(cb, ob)]), sensor
    x = np.round(np.asarray(h.get('rec_x', np.zeros(n)), float)).astype(np.int64)
    y = np.round(np.asarray(h.get('rec_y', np.zeros(n)), float)).astype(np.int64)
    v = x * 10 ** 8 + y
    _, inv = np.unique(v, return_inverse=True)
    return v, np.array(['%04d%04d' % (0, i + 1) for i in inv]), sensor


def cseisIsRecords(h):
    """ True when a .cseis (headers h) has several records per receiver
    and sensor at different start times (to be joined with
    cseisRecordsToCseis). """
    n = len(next(iter(h.values()))) if h else 0
    if n < 2:
        return False
    t0, _ = traceStartTimes(h)
    if t0 is None:
        return False
    key, _, sensor = _recordKeys(h, n)
    if sensor is not None:
        key = key * 1000 + sensor
    k = np.unique(key)
    return len(k) < n and np.ptp(t0) > 0


def sensorName(code):
    return SENSOR_NAMES.get(code, 'sensor%d' % code) if code else 'continuo'


def cseisRecordPlan(path):
    """ The continuous files a .cseis in records becomes: list of dicts
    sensor (SENSOR code, 0 = no SENSOR header), line (first 4 digits of the
    receiver id: the cable), out (<name>_<sensor>_L<line>.cseis beside
    it in a LINHAS folder; DATA/BRUTO/x.cseis -> DATA/LINHAS/<ANO-DIA-HORA-
    MIN-SEG>/, the start of the data, julian day; DATA/LINHAS/ when the
    headers carry no time) -- one per sensor (calibration excluded) and cable, sensors in
    code order (hydrophone first), cables in order. """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        _, _, h = readCseis(path, mmap=True)
    n = len(next(iter(h.values())))
    _, sid, sensor = _recordKeys(h, n)
    codes = ([0] if sensor is None else
             [int(c) for c in np.unique(sensor) if int(c) not in SENSOR_SKIP])
    line = np.array([s[:4] for s in sid])
    folder, name = os.path.split(os.path.abspath(path))
    if os.path.basename(folder).upper() == RAW_DIR:     # DATA/BRUTO -> DATA
        folder = os.path.dirname(folder)
    folder = os.path.join(folder, LINES_DIR)            # DATA -> DATA/LINHAS
    t0, _ = traceStartTimes(h)
    if t0 is not None and np.min(t0) > 0:               # -> LINHAS/<ANO-DIA-HORA-MIN-SEG>
        folder = os.path.join(folder, time.strftime('%Y-%j-%H-%M-%S',
                                                    time.gmtime(int(np.min(t0)))))
    base = os.path.join(folder, os.path.splitext(name)[0])
    plan = []
    for c in codes:
        sel = np.ones(n, bool) if not c else (sensor == c)
        for ln in sorted(set(line[sel].tolist())):
            plan.append(dict(sensor=c, line=ln, out='%s_%s_L%s.cseis'
                             % (base, sensorName(c), ln)))
    return plan


def cseisRecordsToCseis(path, plan, progress=None):
    """ .cseis in records -> one continuous .cseis (+ .json, as the HDF5
    conversion) per entry of `plan` (cseisRecordPlan: the traces of one
    SENSOR code and one cable). Every receiver is one trace on a
    common time axis from the earliest record: each record goes to its
    start time (time headers), interpolated onto the samples of the axis
    (record length need not be a multiple of the sample interval); time
    not covered by any record stays zero. Receivers that recorded nothing
    (constant signal) are left out of the .cseis and listed in the .json
    (dead_ids, dead_x, dead_y, dead_z). progress(i, n) per receiver. """
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        data, fs, h = readCseis(path, mmap=True)
    warn = '; '.join(str(w.message) for w in wl)
    n, ns = data.shape
    t, src = traceStartTimes(h)
    if t is None:
        raise ValueError("sem tempo nos cabecalhos: %s" % src)
    key, sid, sensor = _recordKeys(h, n)
    dt = 1.0 / fs
    rec_s = ns * dt
    t0 = float(t.min())
    nt = int(math.floor((t.max() + rec_s - t0) * fs + 1e-6))
    keys = list(dict.fromkeys(key[np.argsort(sid, kind='stable')].tolist()))
    line = np.array([s[:4] for s in sid])
    total = n
    step = 0
    for item in plan:
        out, code = item['out'], item['sensor']
        sel = np.ones(n, bool) if not code else (sensor == code)
        sel &= line == item['line']
        rkeys = [k for k in keys if np.any(sel & (key == k))]
        if not rkeys:
            raise ValueError("nenhum traco com SENSOR %d no cabo %s"
                             % (code, item['line']))
        ids, x, y, z = [], [], [], []
        first, nrec, gap = [], [], []
        hx = np.asarray(h.get('rec_x', np.zeros(n)), float)
        hy = np.asarray(h.get('rec_y', np.zeros(n)), float)
        wd = None
        for k in ('wdepth', 'rec_wdep'):
            if k in h and np.any(h[k] != 0):
                wd = np.abs(np.asarray(h[k], float))
                break
        rows_of = []
        dead = dict(ids=[], x=[], y=[], z=[])
        for k in rkeys:
            r = np.flatnonzero(sel & (key == k))
            r = r[np.argsort(t[r], kind='stable')]
            zz = float(np.median(wd[r])) if wd is not None else np.nan
            raw = np.asarray(data[r])
            if raw.min() == raw.max():          # recorded nothing: left out
                for f, v in zip(('ids', 'x', 'y', 'z'),
                                (str(sid[r[0]]), hx[r[0]], hy[r[0]], zz)):
                    dead[f].append(v)
                continue
            rows_of.append(r)
            ids.append(str(sid[r[0]]))
            x.append(hx[r[0]])
            y.append(hy[r[0]])
            z.append(zz)
        if not ids:
            raise ValueError("todos os %d receptores estao mortos (sinal "
                             "constante)" % len(rkeys))
        res = dict(fs=fs, t0=t0, ids=ids, x=np.array(x), y=np.array(y),
                   z=np.array(z))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = out + '.tmp'
        m = len(ids)
        total_s, square = np.zeros(m), np.zeros(m)
        low, high = np.full(m, np.inf), np.full(m, -np.inf)
        grid = t0 + np.arange(nt) * dt
        try:
            dst = createCseis(tmp, m, nt, fs, _h5Heads(res),
                              CSEIS_HEADERS + TIME_HEADERS)
            for i, r in enumerate(rows_of):
                tr = np.asarray(data[r], dtype=np.float64)
                tt = t[r][:, None] + np.arange(ns) * dt
                # a sample past the start of the next record is dropped
                nxt = np.append(t[r][1:], np.inf)[:, None]
                keep = tt < nxt - 1e-9
                tt, vv = tt[keep], tr[keep]
                trace = np.interp(grid, tt, vv, left=0.0, right=0.0)
                # grid samples farther than one sample from any recorded
                # one fall in a hole: zero
                j = np.clip(np.searchsorted(tt, grid), 1, len(tt) - 1)
                near = np.minimum(np.abs(grid - tt[j - 1]), np.abs(tt[j] - grid))
                hole = near > 1.01 * dt
                trace[hole] = 0.0
                dst[i] = trace.astype(np.float32)
                first.append(float(t[r[0]]))
                nrec.append(len(r))
                gap.append(float(hole.sum()) * dt)
                total_s[i] = trace.sum()
                square[i] = (trace ** 2).sum()
                low[i], high[i] = trace.min(), trace.max()
                step += len(r)
                if progress:
                    progress(min(step, total), total)
            dst.flush()
            del dst
            os.replace(tmp, out)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        offsets = (t - t0) * fs
        frac = np.abs(offsets - np.round(offsets))
        meta = dict(kind='data', time_headers=True, clock_diff_s=None,
                    receivers='prm_receivers' if len(ids[0]) == 8 else 'obn_receivers',
                    source_kind='cseis em registros',
                    source_h5=os.path.abspath(path),
                    source_h5s=[os.path.abspath(path)],
                    component=('SENSOR %d (%s)' % (code, sensorName(code))
                               if code else 'todos os tracos'),
                    sensor=int(code), line=item['line'],
                    t0=t0, rec_s=rec_s, first=first, nrec=nrec, gap_s=gap,
                    dead=(low == high).tolist(),
                    rms=np.sqrt(np.maximum(square / nt - (total_s / nt) ** 2,
                                           0)).tolist(),
                    mean=(total_s / nt).tolist(),
                    subsample_shift=float(frac.max()), warn=warn,
                    dead_ids=dead['ids'], dead_x=[float(v) for v in dead['x']],
                    dead_y=[float(v) for v in dead['y']],
                    dead_z=[None if not np.isfinite(v) else float(v)
                            for v in dead['z']],
                    h5_attrs={}, ids=ids)
        with open(_sidecar(out), 'w') as fh:
            json.dump(meta, fh, indent=1, default=str)


class RowStack:
    """ Traces of several .cseis memmaps seen as one (n, nt) float32 array
    without loading them: indexing by rows (int, slice, list/array of
    indices or a boolean mask) reads only those traces from disk. """

    def __init__(self, maps, nt):
        self.maps = maps
        self.off = np.concatenate([[0], np.cumsum([m.shape[0] for m in maps])])
        self.shape = (int(self.off[-1]), int(nt))
        self.dtype = np.dtype(np.float32)
        self.ndim = 2

    def __len__(self):
        return self.shape[0]

    def _rows(self, key):
        if isinstance(key, (int, np.integer)):
            return np.array([key % self.shape[0]]), True
        if isinstance(key, slice):
            return np.arange(self.shape[0])[key], False
        idx = np.asarray(key)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        return idx.astype(np.int64) % max(self.shape[0], 1), False

    def __getitem__(self, key):
        cols = slice(None)
        if isinstance(key, tuple):
            key, cols = key[0], key[1]
        idx, single = self._rows(key)
        out = np.empty((len(idx), self.shape[1]), np.float32)
        for k, m in enumerate(self.maps):
            sel = (idx >= self.off[k]) & (idx < self.off[k + 1])
            if sel.any():
                out[sel] = m[idx[sel] - self.off[k], :self.shape[1]]
        out = out[:, cols]
        return out[0] if single else out

    def __array__(self, dtype=None, copy=None):
        a = self[np.arange(self.shape[0])]
        return a.astype(dtype) if dtype is not None else a

    def astype(self, dtype, copy=True):
        return np.asarray(self).astype(dtype)


def loadNoise(paths, mmap=False):
    """ Noise traces from a .npz (modelling, old format) or one or more
    .cseis (modelled or recorded). Returns dict traces (n, nt) float32,
    ids, x, y, z (NaN when the file has no coordinates/depth -- fill them
    from the OBN receivers layer), fs, meta (the <name>.json of the
    modelling, {} for other files).
    .cseis: one trace per OBN; the id comes from the obn_id header, else
    linenum/rcv, else the L<line>N<obn> of the file name, else ffid/chan.
    A file named L<line>N<obn> with several traces at the same place is
    taken as consecutive records of that OBN and joined in time.
    mmap: the traces of a single .cseis stay on disk (read when indexed). """
    if isinstance(paths, str):
        paths = [paths]
    paths = [p for p in paths if p]
    if not paths:
        raise ValueError("nenhum arquivo")
    if len(paths) == 1 and paths[0].lower().endswith('.npz'):
        return load(paths[0])
    traces, ids, xs, ys, zs, fs, meta = [], [], [], [], [], None, {}
    for p in paths:
        tr, f, h = readCseis(p, mmap=mmap and len(paths) == 1)
        if fs is None:
            fs = f
        elif abs(f - fs) > 1e-6 * fs:
            raise ValueError("amostragem diferente em %s (%.3f x %.3f Hz)"
                             % (os.path.basename(p), f, fs))
        m = _LN_RE.search(os.path.basename(p))
        n = len(tr)
        if m and n > 1 and all(np.ptp(h[k]) == 0 for k in ('rec_x', 'rec_y')
                               if k in h):
            tr = tr.reshape(1, -1)                 # records of one OBN
            h = {k: v[:1] for k, v in h.items()}
            n = 1
        tid, x, y, z = traceIds(h, p, n, len(ids))
        ids.extend(tid)
        xs.append(x)
        ys.append(y)
        zs.append(z)
        traces.append(tr)
        if len(paths) == 1 and os.path.isfile(_sidecar(p)):
            with open(_sidecar(p)) as fh:
                meta = json.load(fh)
            side_ids = meta.pop('ids', None)
            # modelled file: the exact ids (leading zeros, 8 or 9 digits)
            if isinstance(side_ids, list) and len(side_ids) == n:
                ids[-n:] = [str(s) for s in side_ids]
    if len(paths) > 1:            # several files: the kind they all share
        kinds = set()
        for q in paths:
            try:
                with open(_sidecar(q)) as fh:
                    kinds.add(json.load(fh).get('kind'))
            except (OSError, ValueError, AttributeError):
                kinds.add(None)
        if len(kinds) == 1 and None not in kinds:
            meta['kind'] = kinds.pop()
    nt = min(t.shape[1] for t in traces)
    traces = [t[:, :nt] for t in traces]               # common length
    # mmap: one file -> its memmap; several -> RowStack (reads only the
    # traces indexed); else everything in memory
    traces = (traces[0] if mmap and len(traces) == 1 else
              RowStack(traces, nt) if mmap else
              np.vstack(traces).astype(np.float32))
    return dict(traces=traces,
                ids=np.array(ids), x=np.concatenate(xs), y=np.concatenate(ys),
                z=np.concatenate(zs), fs=float(fs), meta=meta)


# ---------------------------------------------------------------------------
# Beamforming (focused / near field): power map over a grid of candidate
# source positions. For each frequency f and segment s, with U_i the
# spectrum of receiver i (phase only, if normalised):
#   B(g) = sum_i U_i exp(+i 2 pi f t_i(g)),  t_i(g) = |r_i - g| / c (3-D)
#   P(g) = (|B|^2 - sum|U_i|^2) / ((sum|U_i|)^2 - sum|U_i|^2)
# (Bartlett without the diagonal = autocorrelations), averaged over
# segments and frequencies: 1 = all receivers in phase for a source at g.
# It is the sum of every pair's cross-correlation read at the lag predicted
# for g. Spatial aliasing: receivers more than lambda/2 = c/(2 f) apart
# give grating lobes (false maxima).
# ---------------------------------------------------------------------------
def aliasFrequencies(x, y, c=1500.0):
    """ (in-line spacing, f_alias in-line, line spacing or None, f_alias
    between lines or None): above f_alias = c / (2 d) the receivers are
    more than half a wavelength apart (spatial aliasing). """
    d1 = medianSpacing(x, y)
    d2 = lineSpacing(x, y)
    if d2 is not None and d2 < 1.5 * d1:
        d2 = None                           # not a line survey
    return (d1, c / (2.0 * d1), d2, None if d2 is None else c / (2.0 * d2))


def beamSpectra(traces, fs, fmin, fmax, seg_len, nfreq, mode='strong',
                normalize=True, progress=None):
    """ Spectra of the segments of every trace at the beamforming
    frequencies: (freqs (F,), U (F, n, S) complex64), or None if cancelled.
    mode 'strong': the nfreq strongest spectral peaks of the band (average
    over receivers -- tones of a drill or a ship); 'uniform': nfreq
    frequencies evenly spread over the band. normalize: phase only
    (|U| = 1), so that every receiver weighs the same. """
    traces = np.atleast_2d(traces)
    n, nt = traces.shape
    seg = min(max(int(seg_len * fs), 16), nt)
    n_seg = max(nt // seg, 1)
    f = np.fft.rfftfreq(seg, 1.0 / fs)
    band = np.flatnonzero((f >= fmin) & (f <= fmax) & (f > 0))
    if len(band) == 0:
        raise ValueError("nenhuma frequencia na banda %.1f-%.1f Hz" % (fmin, fmax))
    taper = np.hanning(seg).astype(np.float32)
    total = 2 * n if mode == 'strong' else n

    def segs(i):
        u = traces[i, :n_seg * seg].reshape(n_seg, seg).astype(np.float32)
        u = (u - u.mean(axis=1, keepdims=True)) * taper
        return np.fft.rfft(u, axis=1)

    if mode == 'strong':
        power = np.zeros(len(f))
        for i in range(n):
            U = segs(i)
            p = (np.abs(U) ** 2).mean(axis=0)
            power += p / max(p[band].mean(), 1e-30)
            if progress is not None and progress(i + 1, total) is False:
                return None
        pb = power[band]
        # local maxima of the band, strongest first
        peaks = [k for k in range(len(pb))
                 if (k == 0 or pb[k] >= pb[k - 1]) and
                    (k == len(pb) - 1 or pb[k] >= pb[k + 1])]
        peaks.sort(key=lambda k: -pb[k])
        pick = sorted(band[np.array(peaks[:nfreq], dtype=int)])
    else:
        idx = np.unique(np.round(np.linspace(0, len(band) - 1,
                                             min(nfreq, len(band)))).astype(int))
        pick = band[idx]
    pick = np.asarray(pick, dtype=int)
    out = np.empty((len(pick), n, n_seg), dtype=np.complex64)
    for i in range(n):
        U = segs(i)[:, pick].T                       # (F, S)
        if normalize:
            U = U / np.maximum(np.abs(U), 1e-30)
        out[:, i, :] = U
        if progress is not None and progress(total - n + i + 1, total) is False:
            return None
    return f[pick], out


def beamform(x, y, z, freqs, U, xs, ys, c=1500.0, src_depth=10.0,
             progress=None, chunk_elems=4000000):
    """ Focused Bartlett power P (len(ys), len(xs)) on the grid xs, ys for
    a source at depth src_depth (see the block comment above); None if
    cancelled. U from beamSpectra. """
    x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
    F, n, S = U.shape
    gx, gy = np.meshgrid(np.asarray(xs, float), np.asarray(ys, float))
    gx, gy = gx.ravel(), gy.ravel()
    G = len(gx)
    absU = np.abs(U)                                 # (F, n, S)
    diag = (absU ** 2).sum(axis=1)                   # (F, S)
    norm = absU.sum(axis=1) ** 2 - diag              # (F, S)
    P = np.zeros(G)
    dz2 = (z - src_depth) ** 2
    step = max(1, chunk_elems // max(n, 1))
    done, total = 0, G * F
    for g0 in range(0, G, step):
        g1 = min(G, g0 + step)
        t = np.sqrt((gx[g0:g1, None] - x[None, :]) ** 2
                    + (gy[g0:g1, None] - y[None, :]) ** 2 + dz2[None, :]) / c
        acc = np.zeros(g1 - g0)
        for k in range(F):
            A = np.exp((2j * np.pi * freqs[k]) * t).astype(np.complex64)
            B = A @ U[k]                             # (g, S)
            pk = ((np.abs(B) ** 2 - diag[k][None, :])
                  / np.maximum(norm[k][None, :], 1e-30)).mean(axis=1)
            acc += pk
            done += g1 - g0
            if progress is not None and progress(done, total) is False:
                return None
        P[g0:g1] = acc / F
    return P.reshape(len(ys), len(xs))


def beamPeaks(P, xs, ys, npk=3, min_sep=None):
    """ The npk highest local maxima of P: [(x, y, value)], at least
    min_sep apart (default: 1/10 of the grid span). """
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if min_sep is None:
        min_sep = 0.1 * max(xs[-1] - xs[0], ys[-1] - ys[0], 1.0)
    from scipy.ndimage import maximum_filter
    loc = (P == maximum_filter(P, size=3, mode='nearest'))
    jj, ii = np.nonzero(loc)
    order = np.argsort(-P[jj, ii])
    out = []
    for o in order:
        px, py, v = xs[ii[o]], ys[jj[o]], float(P[jj[o], ii[o]])
        if all(math.hypot(px - a, py - b) >= min_sep for a, b, _ in out):
            out.append((float(px), float(py), v))
            if len(out) >= npk:
                break
    return out


_BEAM_RATE = None


def beamRate():
    """Measured grid-point x receiver x frequency updates per second (once
    per session), for the time estimate."""
    global _BEAM_RATE
    if _BEAM_RATE is None:
        import time
        n, g, S = 256, 8000, 6
        rng = np.random.default_rng(0)
        x, y = rng.uniform(0, 5000, n), rng.uniform(0, 5000, n)
        U = np.exp(1j * rng.uniform(0, 6.3, (2, n, S))).astype(np.complex64)
        xs = np.linspace(0, 5000, 50)
        ys = np.linspace(0, 5000, g // 50)
        best = 0.0
        for _ in range(2):                  # the first call warms up numpy
            t0 = time.perf_counter()
            beamform(x, y, np.zeros(n), np.array([10.0, 20.0]), U, xs, ys)
            best = max(best, 2 * n * g / max(time.perf_counter() - t0, 1e-3))
        _BEAM_RATE = best
    return _BEAM_RATE
