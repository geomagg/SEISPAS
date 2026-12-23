"""
Nakamura (H/V) of one 4C OBN, from the ambient noise (Computation >
Nakamura H/V (OBN 4C), toolbar H/V).

Data: a .cseis with the 4 components of one or more OBNs, traces of any
length (e.g. 1 min records). Components by the SENSOR header (11 hydrophone,
12 vertical geophone, 13 crossline, 14 inline) or, without it, by chan
1-4 in the same order. Receivers grouped by RECL (or by rec_x/rec_y).

Method (SESAME 2004, adapted to the seafloor):
  - records contiguous in time (no gap, next start = start + length) are
    joined into one long trace (option, default on) and read window by
    window, so windows can be longer than a record and many hours fit in
    memory; records with a gap, or resampled ones (length != step), are
    not joined;
  - windows of `win` s inside each continuous stretch, after dropping
    `edge` s at both ends (edge effects of a trace-by-trace resampling);
  - optional rejection of windows with transients: RMS of Z or H above
    k x median;
  - Welch power spectrum per window (Hann), Konno-Ohmachi smoothing (b);
  - H = sqrt(C^2 + I^2) (vector sum, default), sqrt((C^2 + I^2)/2)
    (quadratic mean) or sqrt(C I) (geometric, SESAME); H/V per window, then the geometric mean
    and the log standard deviation over the windows;
  - P/Z = sqrt(S_P / S_Z): pressure / vertical motion, in data units
    (no calibration) -- only the shape is meaningful.

Physics on the seafloor: the H/V peak follows the trough of Z (Scholte /
Rayleigh ellipticity near the soft-sediment resonance); first-order
f0 ~ Vs / (4 h_sed). The water column adds vertical resonances
f_n = (2n - 1) c_w / (4 H) and guided-mode cutoffs (noise.modeCutoffs),
drawn on the plots to avoid confusing them with f0.
"""
import os
import csv
import datetime
import warnings

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QGridLayout,
                             QLabel, QComboBox, QDoubleSpinBox, QSpinBox,
                             QCheckBox, QPushButton, QMessageBox, QGroupBox)

import noise

# SENSOR header code -> component
SENSOR_COMP = {11: 'P', 12: 'Z', 13: 'C', 14: 'I'}
CHAN_COMP = {1: 'P', 2: 'Z', 3: 'C', 4: 'I'}
COMP_NAME = {'P': 'Hidrofone', 'Z': 'Z (vertical)', 'C': 'Crossline',
             'I': 'Inline'}
COMP_COLOR = {'P': '#1f5f8b', 'Z': '#c2410c', 'C': '#2a9d8f', 'I': '#8e6bbf'}
H_MODES = (('sum', 'Soma vetorial  sqrt(C²+I²)'),
           ('quad', 'Media quadratica  sqrt((C²+I²)/2)'),
           ('geom', 'Media geometrica  sqrt(C·I)  (SESAME)'))

VIEW_DEFAULTS = dict(scale='linear', vmin=0.0, vmax=3.0, font=13, spec=True,
                     hv=True, show_pz=False, each=False, lines=True,
                     overlay=False)
CALC_KEYS = ('join', 'win', 'overlap', 'edge', 'fmin', 'fmax', 'b', 'reject',
             'hcomb', 'search_min', 'search_max')

DEFAULTS = dict(join=True, win=30.0, overlap=50.0, edge=0.25, fmin=0.08, fmax=5.0,
                b=40.0, reject=3.0, hcomb='sum', search_min=0.2,
                search_max=3.0, c_w=1500.0, vp_b=2150.0)


# ---------------------------------------------------------------- reading
def _hcol(h, names):
    for n in names:
        if n in h:
            return np.asarray(h[n])
    return None


def read4C(path):
    """ Receivers of a 4C .cseis: list of dicts id, line, node, x, y,
    wdep, fs, comps {'P','Z','C','I': (ntr, ns) memmap rows}, t (start
    time of each trace, s) -- the 4 components on the same traces (the
    times present in all of them). Raises ValueError if a receiver
    lacks Z, C or I. """
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        data, fs, h = noise.readCseis(path, mmap=True)
    warn = '; '.join(str(w.message) for w in wl)
    n = data.shape[0]
    sensor = _hcol(h, ('SENSOR', 'sensor'))
    chan = _hcol(h, ('chan',))
    if sensor is not None and set(np.unique(sensor)) & set(SENSOR_COMP):
        comp = np.array([SENSOR_COMP.get(int(s), '') for s in sensor])
    elif chan is not None:
        comp = np.array([CHAN_COMP.get(int(c), '') for c in chan])
    else:
        raise ValueError("sem cabecalho SENSOR nem chan: nao sei qual "
                         "traco e qual componente")
    t = None
    if 'time_samp1' in h:
        t = np.asarray(h['time_samp1'], float)
        if 'time_samp1_us' in h:
            t = t + 1e-6 * np.asarray(h['time_samp1_us'], float)
    if t is None or np.ptp(t) == 0:
        t = np.asarray(noise.traceStartTimes(h), float) \
            if hasattr(noise, 'traceStartTimes') else np.arange(n, dtype=float)
    rx = _hcol(h, ('rec_x',))
    ry = _hcol(h, ('rec_y',))
    rx = np.zeros(n) if rx is None else np.asarray(rx, float)
    ry = np.zeros(n) if ry is None else np.asarray(ry, float)
    recl = _hcol(h, ('RECL', 'obn_id', 'rec_station'))
    if recl is not None and len(np.unique(recl)) > 1 or (
            recl is not None and recl[0] != 0):
        key = np.asarray(recl).astype(np.int64)
    else:
        key = np.round(rx).astype(np.int64) * 10 ** 8 + np.round(ry).astype(np.int64)
    wdep = _hcol(h, ('rec_wdep',))
    if wdep is None or not np.any(wdep):
        wdep = _hcol(h, ('rec_elev', 'rec_z'))
    wdep = np.zeros(n) if wdep is None else np.abs(np.asarray(wdep, float))
    out = []
    for k in np.unique(key):
        rows = np.flatnonzero(key == k)
        comps, times = {}, None
        for c in 'PZCI':
            r = rows[comp[rows] == c]
            if not len(r):
                continue
            r = r[np.argsort(t[r], kind='stable')]
            comps[c] = r
            tk = set(np.round(t[r], 3))
            times = tk if times is None else times & tk
        missing = [c for c in 'ZCI' if c not in comps]
        if missing:
            raise ValueError("receptor %s sem a(s) componente(s) %s"
                             % (k, ', '.join(COMP_NAME[c] for c in missing)))
        keep = np.array(sorted(times))
        sel = {}
        for c, r in comps.items():
            tr = np.round(t[r], 3)
            sel[c] = r[np.isin(tr, keep)]
        r0 = sel['Z']
        sid = str(int(k)) if recl is not None else '%d' % len(out)
        line = node = 0
        if len(sid) >= 8:                      # LLLLNNNN[...]: linha, node
            line, node = int(sid[:4]), int(sid[4:8])
        out.append(dict(id=sid, line=line, node=node,
                        x=float(rx[r0[0]]), y=float(ry[r0[0]]),
                        wdep=float(np.median(wdep[r0])), fs=float(fs),
                        rows=sel, t=t[r0], ns=data.shape[1],
                        data=data, path=path, warn=warn))
    if not out:
        raise ValueError("nenhum receptor 4C no arquivo")
    return out


def readMany(paths):
    """ read4C of several files: (receivers sorted by line and node,
    errors [(path, message)]). A receiver id repeated in another file gets
    the suffix #2, #3... (e.g. another day of the same OBN). """
    recs, errs, seen = [], [], {}
    for p in paths:
        try:
            rr = read4C(p)
        except (OSError, ValueError) as e:
            errs.append((p, str(e)))
            continue
        for r in rr:
            k = seen.get(r['id'], 0) + 1
            seen[r['id']] = k
            if k > 1:
                r['id'] = '%s#%d' % (r['id'], k)
            recs.append(r)
    recs.sort(key=lambda r: (r['line'], r['node'], r['id']))
    return recs, errs


def describe(rec):
    """One line about the receiver: id, depth, time span, traces."""
    t = rec['t']
    t0 = datetime.datetime.utcfromtimestamp(float(t.min()))
    t1 = datetime.datetime.utcfromtimestamp(float(t.max()) + rec['ns'] / rec['fs'])
    sg = segmentsOf(rec, True)
    longest = max(len(x) for x in sg) * rec['ns'] / rec['fs']
    return ("OBN %s  (linha %d, node %d)  lamina %.0f m  |  %s a %s  |  "
            "%d tracos de %.1f s por componente, dt %g ms  |  %d trecho(s) "
            "continuo(s), o maior com %.1f min%s"
            % (rec['id'], rec['line'], rec['node'], rec['wdep'],
               t0.strftime('%Y-%m-%d (dia %j) %H:%M:%S'), t1.strftime('%H:%M:%S'),
               len(t), rec['ns'] / rec['fs'], 1000.0 / rec['fs'], len(sg),
               longest / 60.0, '' if 'P' in rec['rows'] else '  |  sem hidrofone')
            + ('  |  ATENCAO: ' + rec['warn'] if rec.get('warn') else ''))


# ---------------------------------------------------------------- spectra
def _windows(ns, fs, win, overlap, edge):
    """Start samples of the windows inside one trace (edges dropped)."""
    nw = int(round(win * fs))
    e = int(round(edge * fs))
    usable = ns - 2 * e
    if nw < 16 or usable < nw:
        return nw, np.array([], int)
    step = max(1, int(round(nw * (1.0 - overlap / 100.0))))
    return nw, e + np.arange(0, usable - nw + 1, step)


def _interpMatrix(x, xo):
    """Linear interpolation matrix (len(xo), len(x)), x increasing."""
    M = np.zeros((len(xo), len(x)))
    j = np.clip(np.searchsorted(x, xo) - 1, 0, len(x) - 2)
    w = np.clip((xo - x[j]) / (x[j + 1] - x[j]), 0.0, 1.0)
    M[np.arange(len(xo)), j] = 1.0 - w
    M[np.arange(len(xo)), j + 1] = w
    return M


def koWeights(f, fo, b):
    """Konno-Ohmachi weight matrix (len(fo), len(f)), rows normalised."""
    with np.errstate(divide='ignore', invalid='ignore'):
        r = f[None, :] / fo[:, None]
        x = b * np.log10(r)
        w = (np.sin(x) / x) ** 4
    w[~np.isfinite(w)] = 0.0
    # only the main lobe and the first side lobe (|x| <= 2 pi): the far
    # tails, summed over thousands of bins, would leak the strong
    # high-frequency energy of the geophones into the low frequencies
    w[np.abs(x) > 2.0 * np.pi] = 0.0
    w[np.isclose(r, 1.0)] = 1.0
    w[:, f <= 0] = 0.0
    s = w.sum(1, keepdims=True)
    s[s == 0] = 1.0
    return w / s


def segmentsOf(rec, join=True):
    """ Groups of consecutive traces (indices into rec['rows'][c]) that are
    contiguous in time (next start = this start + ns/fs, within 1/4 of a
    sample): joined into one long trace when `join`. """
    t, n = rec['t'], len(rec['t'])
    if not join or n < 2:
        return [[i] for i in range(n)]
    dur, tol = rec['ns'] / rec['fs'], 0.25 / rec['fs']
    out, cur = [], [0]
    for i in range(1, n):
        if abs(t[i] - t[i - 1] - dur) <= tol:
            cur.append(i)
        else:
            out.append(cur)
            cur = [i]
    out.append(cur)
    return out


def compute(rec, p=None, progress=None):
    """ H/V, P/Z and spectra of one receiver. Returns dict f (output grid,
    log-spaced fmin..fmax), S {comp: (nwin, nf)} smoothed power spectra,
    hv (nwin, nf), hv_mean, hv_sig (log std), pz_mean, pz_sig, used /
    rejected windows, f0, A0, f0_sig (std of the per-window peaks),
    params. """
    p = dict(DEFAULTS, **(p or {}))
    fs = rec['fs']
    data = rec['data']
    ns = rec['ns']
    rows = rec['rows']
    segments = segmentsOf(rec, p['join'])
    nw = int(round(p['win'] * fs))
    plan = []                                    # (segment, start sample)
    for sg in segments:
        _, starts = _windows(len(sg) * ns, fs, p['win'], p['overlap'], p['edge'])
        plan += [(sg, int(a)) for a in starts]
    if not plan:
        raise ValueError("janela de %.1f s nao cabe nos tracos de %.1f s "
                         "(menos %.2f s de borda em cada ponta): diminua a janela%s"
                         % (p['win'], ns / fs, p['edge'],
                            '' if p['join'] else ' ou marque Juntar tracos contiguos'))
    fnyq = fs / 2.0
    fmax = min(p['fmax'], 0.9 * fnyq)
    fmin = max(p['fmin'], 3.0 / p['win'])          # >= 3 cycles per window
    if fmin >= fmax:
        raise ValueError("faixa de frequencia vazia (fmin %.3f >= fmax %.3f Hz)"
                         % (fmin, fmax))
    f = np.fft.rfftfreq(nw, 1.0 / fs)
    ncol = int(np.searchsorted(f, min(2.0 * fmax, fnyq), 'right'))
    f = f[:ncol]                                 # KO weights vanish above 2 fmax
    fo = np.geomspace(fmin, fmax, 300)
    # Konno-Ohmachi on the FFT bins of the band, then interpolated (log f)
    # to the output grid: no steps where the KO width is below 1/win
    fb = f[(f > 0) & (f <= fmax * 1.5)]
    W = _interpMatrix(np.log(fb), np.log(fo)) @ koWeights(f, fb, p['b'])
    taper = np.hanning(nw)
    norm = 1.0 / (fs * (taper ** 2).sum())
    kk = np.arange(nw) - (nw - 1) / 2.0
    comps = [c for c in 'PZCI' if c in rows]
    S = {c: [] for c in comps}
    rms = {c: [] for c in comps}

    def window(c, sg, a):
        """nw samples from sample a of the segment (traces joined)."""
        i, j = a // ns, (a + nw - 1) // ns
        x = np.concatenate([np.asarray(data[rows[c][sg[k]]], float)
                            for k in range(i, j + 1)])
        o = a - i * ns
        return x[o:o + nw]

    batch = max(1, int(4e6 // nw))
    for b0 in range(0, len(plan), batch):
        part = plan[b0:b0 + batch]
        for c in comps:
            seg = np.stack([window(c, sg, a) for sg, a in part])
            seg -= seg.mean(1, keepdims=True)
            seg -= np.outer((seg * kk).sum(1) / (kk * kk).sum(), kk)   # detrend
            rms[c].append(np.sqrt((seg ** 2).mean(1)))
            P = (np.abs(np.fft.rfft(seg * taper, axis=1)[:, :ncol]) ** 2) * norm
            P[:, 1:] *= 2.0
            S[c].append(P @ W.T)
        if progress and progress(int(100 * min(len(plan), b0 + batch) / len(plan))) is False:
            raise InterruptedError
    S = {c: np.concatenate(v) for c, v in S.items()}
    rms = {c: np.concatenate(v) for c, v in rms.items()}
    nwin = S['Z'].shape[0]
    ok = np.ones(nwin, bool)
    if p['reject'] and p['reject'] > 0:
        for c in ('Z', 'C', 'I'):
            ok &= rms[c] <= p['reject'] * np.median(rms[c])
    if ok.sum() < 3:
        ok[:] = True
    tiny = 1e-30
    if p['hcomb'] == 'geom':
        H2 = np.sqrt(S['C'] * S['I'])
    elif p['hcomb'] == 'sum':
        H2 = S['C'] + S['I']
    else:
        H2 = 0.5 * (S['C'] + S['I'])
    hv = np.sqrt((H2 + tiny) / (S['Z'] + tiny))
    lhv = np.log(hv[ok])
    hv_mean, hv_sig = np.exp(lhv.mean(0)), lhv.std(0)
    pz_mean = pz_sig = None
    if 'P' in S:
        lpz = np.log(np.sqrt((S['P'][ok] + tiny) / (S['Z'][ok] + tiny)))
        pz_mean, pz_sig = np.exp(lpz.mean(0)), lpz.std(0)
    band = (fo >= p['search_min']) & (fo <= p['search_max'])
    if not band.any():
        band[:] = True
    ib = np.flatnonzero(band)
    i0 = ib[np.argmax(hv_mean[ib])]
    peaks = fo[ib[np.argmax(hv[ok][:, ib], axis=1)]]
    f0_sig = float(np.exp(np.log(peaks).std()))
    return dict(f=fo, S=S, hv=hv, ok=ok, hv_mean=hv_mean, hv_sig=hv_sig,
                pz_mean=pz_mean, pz_sig=pz_sig, nwin=nwin,
                used=int(ok.sum()), f0=float(fo[i0]), A0=float(hv_mean[i0]),
                A0_sig=float(np.exp(hv_sig[i0])), f0_sig=f0_sig,
                peaks=peaks, params=p, fmin=fmin, fmax=fmax)


def criteria(res):
    """SESAME (2004) reliability checks of the mean curve: list of
    (text, passed)."""
    p = res['params']
    f0, lw, nw = res['f0'], p['win'], res['used']
    out = [('f0 > 10/lw  (%.2f > %.2f Hz)' % (f0, 10.0 / lw), f0 > 10.0 / lw),
           ('nc = lw·nw·f0 > 200  (%.0f)' % (lw * nw * f0), lw * nw * f0 > 200)]
    sig_lim = 2.0 if f0 > 0.5 else 3.0
    f = res['f']
    m = (f > 0.5 * f0) & (f < 2.0 * f0)
    sa = np.exp(res['hv_sig'][m]).max() if m.any() else np.inf
    out.append(('σA(f) < %.0f entre f0/2 e 2f0  (%.2f)' % (sig_lim, sa), sa < sig_lim))
    out.append(('A0 > 2  (%.2f)' % res['A0'], res['A0'] > 2.0))
    return out


def waterLines(depth, c_w=1500.0, vp_b=2150.0, fmax=5.0):
    """(vertical resonances f_n, guided-mode cutoffs) below fmax."""
    if not depth or depth <= 0:
        return [], []
    res = []
    n = 1
    while True:
        fr = (2 * n - 1) * c_w / (4.0 * depth)
        if fr > fmax or n > 40:
            break
        res.append(fr)
        n += 1
    return res, noise.modeCutoffs(depth, c_w, vp_b, fmax=fmax)


def saveCsv(path, rec, res):
    """f, H/V mean, -sigma, +sigma, P/Z, and the mean spectra (dB)."""
    f = res['f']
    m, s = res['hv_mean'], res['hv_sig']
    ok = res['ok']
    with open(path, 'w', newline='') as fh:
        fh.write('# Nakamura H/V -- OBN %s  x %.1f  y %.1f  lamina %.1f m  '
                 'f0 %.3f Hz  A0 %.2f  janelas %d/%d  arquivo %s\n'
                 % (rec['id'], rec['x'], rec['y'], rec['wdep'], res['f0'],
                    res['A0'], res['used'], res['nwin'], rec['path']))
        w = csv.writer(fh)
        comps = [c for c in 'PZCI' if c in res['S']]
        w.writerow(['f_Hz', 'HV', 'HV_minus', 'HV_plus', 'PZ']
                   + ['PSD_%s_dB' % c for c in comps])
        pz = res['pz_mean'] if res['pz_mean'] is not None else np.full(len(f), np.nan)
        psd = {c: 10 * np.log10(np.median(res['S'][c][ok], 0) + 1e-30) for c in comps}
        for i in range(len(f)):
            w.writerow(['%.5f' % f[i], '%.4f' % m[i], '%.4f' % (m[i] * np.exp(-s[i])),
                        '%.4f' % (m[i] * np.exp(s[i])), '%.5g' % pz[i]]
                       + ['%.2f' % psd[c][i] for c in comps])


def saveSummary(path, recs, results):
    """ One row per computed OBN: position, depth, f0, A0, spreads,
    windows, SESAME (4 criteria), file. """
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['id', 'linha', 'node', 'x', 'y', 'lamina_m', 'f0_Hz',
                    'f0_sig', 'A0', 'A0_sig', 'janelas', 'usadas',
                    'sesame_ok', 'arquivo'])
        for i, r in enumerate(recs):
            res = results.get(i)
            if res is None:
                continue
            crit = criteria(res)
            w.writerow([r['id'], r['line'], r['node'], '%.1f' % r['x'],
                        '%.1f' % r['y'], '%.1f' % r['wdep'], '%.4f' % res['f0'],
                        '%.3f' % res['f0_sig'], '%.3f' % res['A0'],
                        '%.3f' % res['A0_sig'], res['nwin'], res['used'],
                        '%d/%d' % (sum(bool(c) for _, c in crit), len(crit)),
                        os.path.basename(r['path'])])


def saveCurves(path, recs, results):
    """ H/V mean of every computed OBN on a common frequency axis (the one
    of the first; the others interpolated in log f). """
    idx = [i for i in range(len(recs)) if results.get(i) is not None]
    if not idx:
        return
    f = results[idx[0]]['f']
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['f_Hz'] + ['HV_%s' % recs[i]['id'] for i in idx])
        cols = [np.interp(np.log(f), np.log(results[i]['f']), results[i]['hv_mean'],
                          left=np.nan, right=np.nan) for i in idx]
        for k in range(len(f)):
            w.writerow(['%.5f' % f[k]] + ['%.4f' % c[k] for c in cols])


# ---------------------------------------------------------------- window
class NakamuraWindow(QDialog):
    """ Non-modal window: receiver combo (one OBN at a time, or Calcular
    todos for the batch), parameters, plots (spectra, H/V with +-1 sigma
    and the per-window curves, P/Z, the other OBNs overlaid) and the
    SESAME checks; Salvar PNG/CSV and the summary of all OBNs to
    `out_dir`. Results are kept per OBN while the calculation parameters
    stay the same. `on_result`(rec, res) is called after each computation
    (map layer of the app). """

    def __init__(self, parent, recs, out_dir, params=None, on_result=None):
        super().__init__(parent)
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                                       NavigationToolbar2QT)
        from PyQt5.QtWidgets import (QSplitter, QWidget, QFormLayout,
                                     QScrollArea, QApplication)
        self.setWindowTitle('Nakamura H/V -- OBN 4C')
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint)
        self.recs, self.out_dir, self.on_result = recs, out_dir, on_result
        self.res = None
        self.results = {}                  # combo index -> res (same params)
        p = dict(DEFAULTS, **(params or {}))
        v = dict(VIEW_DEFAULTS, **(p.get('view') or {}))
        lay = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(QLabel('<b>OBN:</b>'))
        self.combo = QComboBox()
        for r in recs:
            self.combo.addItem('%s  (L%d N%d)' % (r['id'], r['line'], r['node']))
        self.combo.currentIndexChanged.connect(lambda _: self.showCurrent())
        top.addWidget(self.combo, 1)
        top.addWidget(QLabel('%d OBN(s)' % len(recs)))
        lay.addLayout(top)
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addWidget(self.info)

        def dspin(val, lo, hi, dec, suffix, step=None, tip=None):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setValue(val)
            s.setSuffix(suffix)
            if step:
                s.setSingleStep(step)
            if tip:
                s.setToolTip(tip)
            return s

        # ---- left column: calculation and view parameters
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 4, 0)
        box = QGroupBox('Calculo')
        form = QFormLayout(box)
        self.w_join = QCheckBox('Juntar tracos contiguos')
        self.w_join.setChecked(bool(p['join']))
        self.w_join.setToolTip('Registros que encaixam no tempo (sem buraco) viram '
                               'um traco longo: janelas maiores que um registro')
        self.w_win = dspin(p['win'], 2, 3600, 1, ' s', 10,
                           'Janela da FFT (resolucao 1/janela); 120-200 s para '
                           'o f0 e abaixo de 0,3 Hz')
        self.w_ovl = dspin(p['overlap'], 0, 90, 0, ' %', 10)
        self.w_edge = dspin(p['edge'], 0, 30, 2, ' s', 0.05,
                            'Descartado no inicio e no fim de cada trecho continuo')
        self.w_rej = dspin(p['reject'], 0, 20, 1, ' x mediana', 0.5,
                           'Rejeita janelas com RMS de Z, crossline ou inline '
                           'acima de k x mediana (transientes). 0 = nao rejeita')
        self.w_fmin = dspin(p['fmin'], 0.01, 50, 3, ' Hz', 0.01)
        self.w_fmax = dspin(p['fmax'], 0.1, 500, 2, ' Hz', 0.5)
        self.w_b = dspin(p['b'], 5, 200, 0, '', 5, 'Suavizacao Konno-Ohmachi '
                         '(b = 40 e o usual; maior = menos suave)')
        self.w_h = QComboBox()
        for k, t in H_MODES:
            self.w_h.addItem(t, k)
            if k == p['hcomb']:
                self.w_h.setCurrentIndex(self.w_h.count() - 1)
        self.w_smin = dspin(p['search_min'], 0.01, 50, 2, ' Hz', 0.05)
        self.w_smax = dspin(p['search_max'], 0.05, 500, 2, ' Hz', 0.1)
        self.w_cw = dspin(p['c_w'], 1400, 1600, 0, ' m/s', 5)
        self.w_vpb = dspin(p['vp_b'], 1300, 6000, 0, ' m/s', 50,
                           'Vp efetivo do fundo: so para desenhar os cortes '
                           'dos modos guiados')
        form.addRow(self.w_join)
        for t, w in (('Janela', self.w_win), ('Sobreposicao', self.w_ovl),
                     ('Borda descartada', self.w_edge),
                     ('Rejeitar RMS >', self.w_rej), ('f min', self.w_fmin),
                     ('f max', self.w_fmax), ('Konno-Ohmachi b', self.w_b),
                     ('H', self.w_h), ('Busca f0 de', self.w_smin),
                     ('ate', self.w_smax), ('c agua', self.w_cw),
                     ('Vp fundo', self.w_vpb)):
            form.addRow(t, w)
        b_calc = QPushButton('Calcular')
        b_calc.setDefault(True)
        b_calc.clicked.connect(self.recompute)
        form.addRow(b_calc)
        b_all = QPushButton('Calcular todos')
        b_all.setToolTip('Calcula o H/V de todos os OBNs da lista com estes '
                         'parametros (f0/A0 no mapa)')
        b_all.clicked.connect(self.computeAll)
        b_all.setEnabled(len(recs) > 1)
        form.addRow(b_all)
        lv.addWidget(box)

        vrow = QHBoxLayout()
        self.v_scale = QComboBox()
        self.v_scale.addItem('Linear', 'linear')
        self.v_scale.addItem('Logaritmico', 'log')
        self.v_scale.setCurrentIndex(0 if v['scale'] == 'linear' else 1)
        self.v_from = dspin(v['vmin'], 0, 500, 2, ' Hz', 0.05,
                            'Inicio do eixo de frequencia (0 = f min do calculo)')
        self.v_to = dspin(v['vmax'], 0, 500, 2, ' Hz', 0.25,
                          'Fim do eixo de frequencia (0 = f max do calculo)')
        self.v_font = QSpinBox()
        self.v_font.setRange(7, 30)
        self.v_font.setValue(int(v['font']))
        self.v_spec = QCheckBox('Espectros')
        self.v_hv = QCheckBox('H/V')
        self.v_pz = QCheckBox('P/Z')
        self.v_pz.setToolTip('Hidrofone / Z, sem calibracao: so diagnostico '
                             '(nao entra no H/V)')
        self.v_each = QCheckBox('Curvas por janela')
        self.v_lines = QCheckBox('Ressonancias / cortes')
        self.v_over = QCheckBox('Sobrepor OBNs')
        self.v_over.setToolTip('Desenha o H/V medio dos outros OBNs ja '
                               'calculados (Calcular todos), com os mesmos parametros')
        for w, k in ((self.v_spec, 'spec'), (self.v_hv, 'hv'), (self.v_pz, 'show_pz'),
                     (self.v_each, 'each'), (self.v_lines, 'lines'),
                     (self.v_over, 'overlay')):
            w.setChecked(bool(v[k]))
            w.toggled.connect(lambda _: self.redraw())
        self.v_lines.setToolTip('Pontilhado azul: ressonancias verticais da lamina '
                                '(2n-1)c/4H; laranja: cortes dos modos guiados')
        for w in (self.v_scale,):
            w.currentIndexChanged.connect(lambda _: self.redraw())
        for w in (self.v_from, self.v_to):
            w.valueChanged.connect(lambda _: self.redraw())
        self.v_font.valueChanged.connect(lambda _: self.redraw())
        for t, w in (('Frequencia', self.v_scale), ('de', self.v_from),
                     ('ate', self.v_to), ('Fonte', self.v_font)):
            vrow.addWidget(QLabel(t))
            vrow.addWidget(w)
        vrow.addSpacing(12)
        for w in (self.v_spec, self.v_hv, self.v_pz, self.v_each, self.v_lines,
                  self.v_over):
            vrow.addWidget(w)
        vrow.addStretch(1)

        bt = QHBoxLayout()
        b_png = QPushButton('Salvar PNG')
        b_png.clicked.connect(self.savePng)
        b_csv = QPushButton('Salvar CSV')
        b_csv.clicked.connect(self.saveCsv)
        bt.addWidget(b_png)
        bt.addWidget(b_csv)
        lv.addLayout(bt)
        b_sum = QPushButton('Salvar resumo (todos)')
        b_sum.setToolTip('CSV com f0, A0 e SESAME de cada OBN calculado e '
                         'CSV com as curvas H/V de todos')
        b_sum.clicked.connect(self.saveSummary)
        lv.addWidget(b_sum)
        lv.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(left)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(left.sizeHint().width() + 24)

        # ---- right: plot and result
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.setContentsMargins(4, 0, 0, 0)
        self.fig = Figure(figsize=(10, 8))
        self.canvas = FigureCanvasQTAgg(self.fig)
        rv.addLayout(vrow)
        rv.addWidget(NavigationToolbar2QT(self.canvas, self))
        rv.addWidget(self.canvas, 1)
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        rv.addWidget(self.result)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(scroll)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        lay.addWidget(split, 1)
        bc = QHBoxLayout()
        bc.addStretch(1)
        b_close = QPushButton('Fechar')
        b_close.clicked.connect(self.close)
        bc.addWidget(b_close)
        lay.addLayout(bc)
        scr = QApplication.primaryScreen()
        if scr is not None:
            g = scr.availableGeometry()
            self.resize(int(g.width() * 0.9), int(g.height() * 0.9))
        else:
            self.resize(1500, 950)

    def params(self):
        return dict(join=self.w_join.isChecked(), win=self.w_win.value(),
                    overlap=self.w_ovl.value(),
                    edge=self.w_edge.value(), fmin=self.w_fmin.value(),
                    fmax=self.w_fmax.value(), b=self.w_b.value(),
                    reject=self.w_rej.value(), hcomb=self.w_h.currentData(),
                    search_min=self.w_smin.value(),
                    search_max=self.w_smax.value(), c_w=self.w_cw.value(),
                    vp_b=self.w_vpb.value(), view=self.view())

    def view(self):
        return dict(scale=self.v_scale.currentData(), vmin=self.v_from.value(),
                    vmax=self.v_to.value(), font=self.v_font.value(),
                    spec=self.v_spec.isChecked(), hv=self.v_hv.isChecked(),
                    show_pz=self.v_pz.isChecked(), each=self.v_each.isChecked(),
                    lines=self.v_lines.isChecked(), overlay=self.v_over.isChecked())

    def rec(self):
        return self.recs[max(0, self.combo.currentIndex())]

    def _calc(self):
        p = self.params()
        return {k: p[k] for k in CALC_KEYS}

    def _valid(self, i):
        """Result of OBN i if computed with the current parameters."""
        res = self.results.get(i)
        if res is None:
            return None
        c = self._calc()
        return res if all(res['params'].get(k) == c[k] for k in CALC_KEYS) else None

    def _label(self, i):
        r = self.recs[i]
        res = self._valid(i)
        t = '%s  (L%d N%d)' % (r['id'], r['line'], r['node'])
        if res is not None:
            t += '   f0 %.2f Hz  A0 %.1f' % (res['f0'], res['A0'])
        if r.get('warn'):
            t += '   [incompleto]'
        self.combo.setItemText(i, t)

    def showCurrent(self):
        """Combo change: the stored result if still valid, else compute."""
        i = max(0, self.combo.currentIndex())
        res = self._valid(i)
        if res is None:
            self.recompute()
            return
        self.res = res
        self.info.setText(describe(self.rec()))
        self.redraw()

    def recompute(self):
        from PyQt5.QtWidgets import QApplication
        i = max(0, self.combo.currentIndex())
        rec = self.rec()
        self.info.setText(describe(rec))
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.res = compute(rec, self.params())
        except (ValueError, OSError) as e:
            self.res = None
            QMessageBox.warning(self, 'Nakamura', str(e))
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.results[i] = self.res
        self._label(i)
        self.redraw()
        if self.on_result:
            self.on_result(rec, self.res)

    def computeAll(self):
        """Batch: every OBN of the list with the current parameters."""
        from PyQt5.QtWidgets import QProgressDialog, QApplication
        todo = [i for i in range(len(self.recs)) if self._valid(i) is None]
        if not todo:
            self.redraw()
            return
        dlg = QProgressDialog('Nakamura H/V...', 'Parar', 0, len(todo), self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        errs = []
        p = self.params()
        for n, i in enumerate(todo):
            r = self.recs[i]
            dlg.setValue(n)
            dlg.setLabelText('OBN %s (L%d N%d)  --  %d de %d'
                             % (r['id'], r['line'], r['node'], n + 1, len(todo)))
            QApplication.processEvents()
            if dlg.wasCanceled():
                break
            try:
                res = compute(r, p)
            except (ValueError, OSError) as e:
                errs.append('%s: %s' % (r['id'], e))
                continue
            self.results[i] = res
            self._label(i)
            if self.on_result:
                self.on_result(r, res)
        dlg.setValue(len(todo))
        cur = max(0, self.combo.currentIndex())
        if self._valid(cur) is not None:
            self.res = self.results[cur]
        if not self.v_over.isChecked():
            self.v_over.setChecked(True)          # redraws
        else:
            self.redraw()
        if errs:
            QMessageBox.warning(self, 'Nakamura', 'Sem resultado:\n' + '\n'.join(errs))

    def redraw(self):
        res, rec = self.res, self.rec()
        self.fig.clear()
        if res is None:
            self.canvas.draw_idle()
            return
        if self.on_result and res is not None:      # keep the view settings
            res['params']['view'] = self.view()
        v = self.view()
        fsz = v['font']
        f, ok = res['f'], res['ok']
        has_p = res['pz_mean'] is not None
        show = dict(spec=v['spec'], hv=v['hv'], pz=v['show_pz'])
        panels = [k for k in ('spec', 'hv', 'pz') if show[k] and (k != 'pz' or has_p)]
        if not panels:
            panels = ['hv']
        ratios = {'spec': 1.0, 'hv': 1.6, 'pz': 1.0}
        axs = self.fig.subplots(len(panels), 1, sharex=True, squeeze=False,
                                gridspec_kw=dict(height_ratios=[ratios[k] for k in panels]))[:, 0]
        ax = dict(zip(panels, axs))
        lw = max(1.5, fsz / 7.0)
        if 'spec' in ax:
            a = ax['spec']
            for c in 'PZCI':
                if c in res['S']:
                    a.plot(f, 10 * np.log10(np.median(res['S'][c][ok], 0) + 1e-30),
                           color=COMP_COLOR[c], lw=lw, label=COMP_NAME[c])
            a.set_ylabel('PSD [dB]', fontsize=fsz)
            a.legend(fontsize=fsz * 0.85, loc='lower center', ncol=4)
        if 'hv' in ax:
            a = ax['hv']
            if v['each']:
                for h in res['hv'][ok]:
                    a.plot(f, h, color='0.8', lw=0.4)
            m, s = res['hv_mean'], res['hv_sig']
            others = []
            if v['overlay']:
                cur = max(0, self.combo.currentIndex())
                others = [i for i in range(len(self.recs))
                          if i != cur and self._valid(i) is not None]
                cmap = __import__('matplotlib').colormaps['viridis']
                for n, i in enumerate(others):
                    o, r = self.results[i], self.recs[i]
                    a.plot(o['f'], o['hv_mean'], lw=lw * 0.8, alpha=0.85,
                           color=cmap(n / max(1, len(others) - 1) * 0.9),
                           label='L%d N%d' % (r['line'], r['node'])
                           if len(others) <= 12 else None)
            a.fill_between(f, m * np.exp(-s), m * np.exp(s), color='#f4c7a8',
                           alpha=0.8 if not others else 0.5, label='± 1σ')
            a.plot(f, m, 'k', lw=lw * 1.4, label='H/V')
            fs0 = res['f0_sig']
            a.axvspan(res['f0'] / fs0, res['f0'] * fs0, color='#c2410c', alpha=0.10)
            a.axvline(res['f0'], color='#c2410c', lw=lw,
                      label='f0 = %.2f Hz   A0 = %.1f' % (res['f0'], res['A0']))
            a.set_ylabel('H/V', fontsize=fsz)
            top = float(np.max(m * np.exp(s)))
            for i in others:
                top = max(top, float(np.max(self.results[i]['hv_mean'])))
            if v['each']:
                top = max(top, float(np.percentile(res['hv'][ok], 98)))
            a.set_ylim(0, max(2.0, 1.15 * top))
            a.legend(fontsize=fsz * 0.85 if len(others) <= 4 else fsz * 0.7,
                     loc='upper right', ncol=1 if len(others) <= 4 else 2)
        if 'pz' in ax:
            a = ax['pz']
            pm, ps = res['pz_mean'], res['pz_sig']
            a.fill_between(f, pm * np.exp(-ps), pm * np.exp(ps), color='#cfe0ec')
            a.plot(f, pm, color='#1f5f8b', lw=lw * 1.4)
            a.set_ylabel('P/Z (sem calib.)', fontsize=fsz)
        axs[-1].set_xlabel('Frequencia [Hz]', fontsize=fsz)
        p = res['params']
        x0 = v['vmin'] if v['vmin'] > 0 else res['fmin']
        x1 = v['vmax'] if v['vmax'] > 0 else res['fmax']
        if x1 <= x0:
            x0, x1 = res['fmin'], res['fmax']
        if v['lines']:
            fr, cut = waterLines(rec['wdep'], p['c_w'], p['vp_b'], x1)
            fr, cut = fr[:3], cut[:3]                  # the first three of each
            for a in axs:
                for x in fr:
                    a.axvline(x, color='#0f5f7a', ls=':', lw=1.2)
                for x in cut:
                    a.axvline(x, color='#c2410c', ls=':', lw=1.2)
        for a in axs:
            a.set_xscale(v['scale'])
            a.set_xlim(x0, x1)
            a.grid(True, which='both', alpha=0.3)
            a.tick_params(labelsize=fsz * 0.9)
        if v['scale'] == 'log':
            from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
            ticks = [t for t in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5,
                                 2, 3, 5, 7, 10, 20, 50, 100) if x0 <= t <= x1]
            axs[-1].xaxis.set_major_locator(FixedLocator(ticks))
            axs[-1].xaxis.set_major_formatter(FuncFormatter(lambda t, _: '%g' % t))
            axs[-1].xaxis.set_minor_formatter(NullFormatter())
        t0 = datetime.datetime.utcfromtimestamp(float(rec['t'].min()))
        axs[0].set_title('OBN %s (L%d N%d)   %s   %d/%d janelas de %.0f s'
                         % (rec['id'], rec['line'], rec['node'],
                            t0.strftime('%Y-%m-%d dia %j %H:%M'), res['used'],
                            res['nwin'], p['win']), fontsize=fsz)
        self.fig.tight_layout()
        self.canvas.draw_idle()
        crit = criteria(res)
        txt = ('<span style="font-size:%dpt"><b>f0 = %.3f Hz</b> (picos por janela: '
               '×/÷ %.2f) &nbsp; <b>A0 = %.2f</b> (σ ×%.2f) &nbsp; janelas %d de %d'
               % (max(10, fsz - 2), res['f0'], res['f0_sig'], res['A0'],
                  res['A0_sig'], res['used'], res['nwin']))
        txt += '<br>SESAME: ' + ' &nbsp; '.join(
            ('<span style="color:%s">%s %s</span>'
             % ('#007a3d' if okc else '#b00020', '✔' if okc else '✘', t))
            for t, okc in crit) + '</span>'
        self.result.setText(txt)

    def _base(self):
        rec = self.rec()
        t0 = datetime.datetime.utcfromtimestamp(float(rec['t'].min()))
        os.makedirs(self.out_dir, exist_ok=True)
        return os.path.join(self.out_dir, 'HV_%s_%s' % (rec['id'],
                                                        t0.strftime('%Y%j_%H%M')))

    def savePng(self):
        if self.res is None:
            return
        path = self._base() + '.png'
        try:
            self.fig.savefig(path, dpi=130)
        except OSError as e:
            QMessageBox.warning(self, 'Nakamura', str(e))
            return
        QMessageBox.information(self, 'Nakamura', 'Salvo:\n%s' % path)

    def saveSummary(self):
        idx = [i for i in range(len(self.recs)) if self._valid(i) is not None]
        if not idx:
            QMessageBox.information(self, 'Nakamura', 'Nenhum OBN calculado com '
                                    'estes parametros (use Calcular todos).')
            return
        os.makedirs(self.out_dir, exist_ok=True)
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        res = {i: self.results[i] for i in idx}
        p1 = os.path.join(self.out_dir, 'HV_resumo_%s.csv' % stamp)
        p2 = os.path.join(self.out_dir, 'HV_curvas_%s.csv' % stamp)
        try:
            saveSummary(p1, self.recs, res)
            saveCurves(p2, self.recs, res)
        except OSError as e:
            QMessageBox.warning(self, 'Nakamura', str(e))
            return
        QMessageBox.information(self, 'Nakamura', 'Salvo (%d OBNs):\n%s\n%s'
                                % (len(idx), p1, p2))

    def saveCsv(self):
        if self.res is None:
            return
        path = self._base() + '.csv'
        try:
            saveCsv(path, self.rec(), self.res)
        except OSError as e:
            QMessageBox.warning(self, 'Nakamura', str(e))
            return
        QMessageBox.information(self, 'Nakamura', 'Salvo:\n%s' % path)
