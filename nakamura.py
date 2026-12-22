"""
Nakamura (H/V) of one 4C OBN, from the ambient noise (Computation >
Nakamura H/V (OBN 4C), toolbar H/V).

Data: a .cseis with the 4 components of one or more OBNs, traces of any
length (e.g. 1 min records). Components by the SENSOR header (11 hydrophone,
12 vertical geophone, 13 crossline, 14 inline) or, without it, by chan
1-4 in the same order. Receivers grouped by RECL (or by rec_x/rec_y).

Method (SESAME 2004, adapted to the seafloor):
  - windows of `win` s inside each trace, after dropping `edge` s at both
    ends (edge effects of a trace-by-trace resampling); no window crosses
    the trace boundary, so short records are never glued;
  - optional rejection of windows with transients: RMS of Z or H above
    k x median;
  - Welch power spectrum per window (Hann), Konno-Ohmachi smoothing (b);
  - H = sqrt((C^2 + I^2)/2) (quadratic mean), sqrt(C I) (geometric) or
    sqrt(C^2 + I^2) (vector sum); H/V per window, then the geometric mean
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
H_MODES = (('quad', 'Media quadratica  sqrt((C²+I²)/2)'),
           ('geom', 'Media geometrica  sqrt(C·I)  (SESAME)'),
           ('sum', 'Soma vetorial  sqrt(C²+I²)'))

DEFAULTS = dict(win=30.0, overlap=50.0, edge=0.25, fmin=0.08, fmax=5.0,
                b=40.0, reject=3.0, hmode='quad', search_min=0.2,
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
    data, fs, h = noise.readCseis(path, mmap=True)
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
                        data=data, path=path))
    if not out:
        raise ValueError("nenhum receptor 4C no arquivo")
    return out


def describe(rec):
    """One line about the receiver: id, depth, time span, traces."""
    t = rec['t']
    t0 = datetime.datetime.utcfromtimestamp(float(t.min()))
    t1 = datetime.datetime.utcfromtimestamp(float(t.max()) + rec['ns'] / rec['fs'])
    return ("OBN %s  (linha %d, node %d)  lamina %.0f m  |  %s a %s  |  "
            "%d tracos de %.1f s por componente, dt %.0f ms%s"
            % (rec['id'], rec['line'], rec['node'], rec['wdep'],
               t0.strftime('%Y-%m-%d (dia %j) %H:%M:%S'), t1.strftime('%H:%M:%S'),
               len(t), rec['ns'] / rec['fs'], 1000.0 / rec['fs'],
               '' if 'P' in rec['rows'] else '  |  sem hidrofone'))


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
    w[np.isclose(r, 1.0)] = 1.0
    w[:, f <= 0] = 0.0
    s = w.sum(1, keepdims=True)
    s[s == 0] = 1.0
    return w / s


def compute(rec, p=None, progress=None):
    """ H/V, P/Z and spectra of one receiver. Returns dict f (output grid,
    log-spaced fmin..fmax), S {comp: (nwin, nf)} smoothed power spectra,
    hv (nwin, nf), hv_mean, hv_sig (log std), pz_mean, pz_sig, used /
    rejected windows, f0, A0, f0_sig (std of the per-window peaks),
    params. """
    p = dict(DEFAULTS, **(p or {}))
    fs = rec['fs']
    data = rec['data']
    nw, starts = _windows(rec['ns'], fs, p['win'], p['overlap'], p['edge'])
    if not len(starts):
        raise ValueError("janela de %.1f s nao cabe nos tracos de %.1f s "
                         "(menos %.2f s de borda em cada ponta): diminua a janela"
                         % (p['win'], rec['ns'] / fs, p['edge']))
    fnyq = fs / 2.0
    fmax = min(p['fmax'], 0.9 * fnyq)
    fmin = max(p['fmin'], 3.0 / p['win'])          # >= 3 cycles per window
    if fmin >= fmax:
        raise ValueError("faixa de frequencia vazia (fmin %.3f >= fmax %.3f Hz)"
                         % (fmin, fmax))
    f = np.fft.rfftfreq(nw, 1.0 / fs)
    fo = np.geomspace(fmin, fmax, 300)
    # Konno-Ohmachi on the FFT bins of the band, then interpolated (log f)
    # to the output grid: no steps where the KO width is below 1/win
    fb = f[(f > 0) & (f <= fmax * 1.5)]
    W = koWeights(f, fb, p['b'])
    L = _interpMatrix(np.log(fb), np.log(fo))
    W = L @ W
    taper = np.hanning(nw)
    norm = 1.0 / (fs * (taper ** 2).sum())
    comps = [c for c in 'PZCI' if c in rec['rows']]
    ntr = len(rec['rows']['Z'])
    S = {c: [] for c in comps}
    rms = {c: [] for c in comps}
    for i in range(ntr):
        segs = {}
        for c in comps:
            x = np.asarray(data[rec['rows'][c][i]], float)
            segs[c] = np.stack([x[s:s + nw] for s in starts])
        for c in comps:
            seg = segs[c]
            seg = seg - seg.mean(1, keepdims=True)
            k = np.arange(nw) - (nw - 1) / 2.0           # linear detrend
            seg = seg - np.outer((seg * k).sum(1) / (k * k).sum(), k)
            rms[c].append(np.sqrt((seg ** 2).mean(1)))
            P = (np.abs(np.fft.rfft(seg * taper, axis=1)) ** 2) * norm
            P[:, 1:-1] *= 2.0
            S[c].append(P @ W.T)
        if progress and i % 5 == 0:
            if progress(int(100 * (i + 1) / ntr)) is False:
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
    if p['hmode'] == 'geom':
        H2 = np.sqrt(S['C'] * S['I'])
    elif p['hmode'] == 'sum':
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


# ---------------------------------------------------------------- window
class NakamuraWindow(QDialog):
    """ Non-modal window: receiver combo (one OBN at a time), parameters,
    plots (spectra, H/V with +-1 sigma and the per-window curves, P/Z)
    and the SESAME checks; Salvar PNG/CSV to `out_dir`. `on_result`(rec,
    res) is called after each computation (map layer of the app). """

    def __init__(self, parent, recs, out_dir, params=None, on_result=None):
        super().__init__(parent)
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                                       NavigationToolbar2QT)
        self.setWindowTitle('Nakamura H/V -- OBN 4C')
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint)
        self.recs, self.out_dir, self.on_result = recs, out_dir, on_result
        self.res = None
        p = dict(DEFAULTS, **(params or {}))
        lay = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(QLabel('OBN:'))
        self.combo = QComboBox()
        for r in recs:
            self.combo.addItem('%s  (L%d N%d)' % (r['id'], r['line'], r['node']))
        self.combo.currentIndexChanged.connect(lambda _: self.recompute())
        top.addWidget(self.combo, 1)
        lay.addLayout(top)
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addWidget(self.info)

        box = QGroupBox('Parametros')
        g = QGridLayout(box)

        def dspin(val, lo, hi, dec, suffix, step=None):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setValue(val)
            s.setSuffix(suffix)
            if step:
                s.setSingleStep(step)
            return s
        self.w_win = dspin(p['win'], 2, 3600, 1, ' s', 5)
        self.w_ovl = dspin(p['overlap'], 0, 90, 0, ' %', 10)
        self.w_edge = dspin(p['edge'], 0, 30, 2, ' s', 0.05)
        self.w_fmin = dspin(p['fmin'], 0.01, 50, 3, ' Hz', 0.01)
        self.w_fmax = dspin(p['fmax'], 0.1, 500, 2, ' Hz', 0.5)
        self.w_b = dspin(p['b'], 5, 200, 0, '', 5)
        self.w_rej = dspin(p['reject'], 0, 20, 1, ' x mediana', 0.5)
        self.w_smin = dspin(p['search_min'], 0.01, 50, 2, ' Hz', 0.05)
        self.w_smax = dspin(p['search_max'], 0.05, 500, 2, ' Hz', 0.1)
        self.w_cw = dspin(p['c_w'], 1400, 1600, 0, ' m/s', 5)
        self.w_vpb = dspin(p['vp_b'], 1300, 6000, 0, ' m/s', 50)
        self.w_h = QComboBox()
        for k, t in H_MODES:
            self.w_h.addItem(t, k)
            if k == p['hmode']:
                self.w_h.setCurrentIndex(self.w_h.count() - 1)
        self.w_win.setToolTip('Janela da FFT; cabe dentro de cada traco (nao '
                              'atravessa a emenda entre registros). Resolucao 1/janela.')
        self.w_edge.setToolTip('Descartado no inicio e no fim de cada traco: '
                               'efeito de borda de reamostragem feita traco a traco')
        self.w_rej.setToolTip('Rejeita janelas com RMS de Z, crossline ou inline '
                              'acima de k x mediana (transientes: navio, sismo). 0 = nao rejeita')
        self.w_b.setToolTip('Suavizacao Konno-Ohmachi (b = 40 e o usual)')
        self.w_smin.setToolTip('Faixa de busca do pico f0')
        self.w_vpb.setToolTip('Vp efetivo do fundo: so para desenhar os cortes '
                              'dos modos guiados')
        items = [('Janela', self.w_win), ('Sobreposicao', self.w_ovl),
                 ('Borda descartada', self.w_edge), ('Rejeitar RMS >', self.w_rej),
                 ('f min', self.w_fmin), ('f max', self.w_fmax),
                 ('Konno-Ohmachi b', self.w_b), ('H =', self.w_h),
                 ('Busca f0 de', self.w_smin), ('ate', self.w_smax),
                 ('c agua', self.w_cw), ('Vp fundo', self.w_vpb)]
        for k, (t, w) in enumerate(items):
            g.addWidget(QLabel(t), k // 4, 2 * (k % 4))
            g.addWidget(w, k // 4, 2 * (k % 4) + 1)
        self.w_each = QCheckBox('Curvas por janela')
        self.w_each.setChecked(True)
        self.w_lines = QCheckBox('Ressonancias da lamina / cortes dos modos')
        self.w_lines.setChecked(True)
        self.w_each.toggled.connect(lambda _: self.redraw())
        self.w_lines.toggled.connect(lambda _: self.redraw())
        g.addWidget(self.w_each, 3, 0, 1, 2)
        g.addWidget(self.w_lines, 3, 2, 1, 3)
        lay.addWidget(box)

        self.fig = Figure(figsize=(9, 9))
        self.canvas = FigureCanvasQTAgg(self.fig)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas, 1)
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.result)

        bt = QHBoxLayout()
        b_calc = QPushButton('Calcular')
        b_calc.setDefault(True)
        b_calc.clicked.connect(self.recompute)
        b_png = QPushButton('Salvar PNG')
        b_png.clicked.connect(self.savePng)
        b_csv = QPushButton('Salvar CSV')
        b_csv.clicked.connect(self.saveCsv)
        b_close = QPushButton('Fechar')
        b_close.clicked.connect(self.close)
        bt.addWidget(b_calc)
        bt.addStretch(1)
        bt.addWidget(b_png)
        bt.addWidget(b_csv)
        bt.addWidget(b_close)
        lay.addLayout(bt)
        self.resize(1000, 1080)

    def params(self):
        return dict(win=self.w_win.value(), overlap=self.w_ovl.value(),
                    edge=self.w_edge.value(), fmin=self.w_fmin.value(),
                    fmax=self.w_fmax.value(), b=self.w_b.value(),
                    reject=self.w_rej.value(), hmode=self.w_h.currentData(),
                    search_min=self.w_smin.value(),
                    search_max=self.w_smax.value(), c_w=self.w_cw.value(),
                    vp_b=self.w_vpb.value())

    def rec(self):
        return self.recs[max(0, self.combo.currentIndex())]

    def recompute(self):
        from PyQt5.QtWidgets import QApplication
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
        self.redraw()
        if self.on_result:
            self.on_result(rec, self.res)

    def redraw(self):
        res, rec = self.res, self.rec()
        self.fig.clear()
        if res is None:
            self.canvas.draw_idle()
            return
        f, ok = res['f'], res['ok']
        has_p = res['pz_mean'] is not None
        axs = self.fig.subplots(3 if has_p else 2, 1, sharex=True)
        a0 = axs[0]
        for c in 'PZCI':
            if c in res['S']:
                a0.semilogx(f, 10 * np.log10(np.median(res['S'][c][ok], 0) + 1e-30),
                            color=COMP_COLOR[c], lw=1.6, label=COMP_NAME[c])
        a0.set_ylabel('PSD [dB, unid. do dado]')
        a0.legend(fontsize=8, loc='lower center', ncol=4)
        a1 = axs[1]
        if self.w_each.isChecked():
            for h in res['hv'][ok]:
                a1.semilogx(f, h, color='0.82', lw=0.3)
        m, s = res['hv_mean'], res['hv_sig']
        a1.fill_between(f, m * np.exp(-s), m * np.exp(s), color='#f4c7a8', alpha=0.7,
                        label='± 1σ')
        a1.semilogx(f, m, 'k', lw=2, label='H/V (media geometrica)')
        fs0 = res['f0_sig']
        a1.axvspan(res['f0'] / fs0, res['f0'] * fs0, color='#c2410c', alpha=0.12)
        a1.axvline(res['f0'], color='#c2410c', lw=1.5,
                   label='f0 = %.2f Hz, A0 = %.1f' % (res['f0'], res['A0']))
        a1.set_ylabel('H/V')
        a1.set_ylim(0, max(2.0, 1.6 * float(np.max(m * np.exp(s)))))
        a1.legend(fontsize=8, loc='upper left')
        if has_p:
            a2 = axs[2]
            pm, ps = res['pz_mean'], res['pz_sig']
            a2.fill_between(f, pm * np.exp(-ps), pm * np.exp(ps), color='#cfe0ec')
            a2.semilogx(f, pm, color='#1f5f8b', lw=2)
            a2.set_ylabel('P/Z (sem calibracao)')
        axs[-1].set_xlabel('Frequencia [Hz]')
        p = res['params']
        if self.w_lines.isChecked():
            fr, cut = waterLines(rec['wdep'], p['c_w'], p['vp_b'], res['fmax'])
            fr, cut = fr[:3], cut[:3]                  # the first three of each
            for a in axs:
                for x in fr:
                    a.axvline(x, color='#0f5f7a', ls=':', lw=1)
                for x in cut:
                    a.axvline(x, color='#c2410c', ls=':', lw=1)
        for a in axs:
            a.grid(True, which='both', alpha=0.3)
            a.set_xlim(res['fmin'], res['fmax'])
        t0 = datetime.datetime.utcfromtimestamp(float(rec['t'].min()))
        a0.set_title('OBN %s (L%d N%d) -- %s -- %d/%d janelas de %.0f s\n'
                     'pontilhado azul: ressonancias da lamina (2n-1)c/4H; '
                     'laranja: cortes dos modos guiados'
                     % (rec['id'], rec['line'], rec['node'],
                        t0.strftime('%Y-%m-%d dia %j %H:%M'), res['used'],
                        res['nwin'], p['win']), fontsize=9)
        self.fig.tight_layout()
        self.canvas.draw_idle()
        crit = criteria(res)
        txt = ('<b>f0 = %.3f Hz</b> (picos por janela: ×/÷ %.2f)  &nbsp; '
               '<b>A0 = %.2f</b> (σ ×%.2f)  &nbsp; janelas %d de %d'
               % (res['f0'], res['f0_sig'], res['A0'], res['A0_sig'],
                  res['used'], res['nwin']))
        txt += '<br>SESAME: ' + ' &nbsp; '.join(
            ('<span style="color:%s">%s %s</span>'
             % ('#007a3d' if okc else '#b00020', '✔' if okc else '✘', t))
            for t, okc in crit)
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
