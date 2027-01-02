"""
Espectrograma de um canal ao longo de todo o tempo (toolbar
"Espectrograma", Computation > Espectrograma...).

Data: one .cseis, either
  - in records (SEG-Y export, not joined): many traces per receiver and
    sensor, each with its own start time (time headers) -- e.g. the PRM
    10 s records resampled to 64 ms; or
  - continuous: one trace per receiver (DATA/LINHAS, Load Data output).
A channel = receiver x sensor (SENSOR header: 11 hidrofone, 12-14
geofones, 95 calibracao).

Method:
  - records sorted by start time; record period P = median step between
    starts; a sample at or past the start of the next record is dropped;
  - a record that recorded nothing (constant) is "zerado"; records whose
    next start = start + P (within 1/4 sample) are consecutive;
  - windows of L = win/P whole records (a continuous trace is cut into
    pseudo-records of ~1 s), step S = step/P records, only where the L
    records all have signal and are consecutive; columns sit on one time
    lattice from the first record, so gaps stay in place;
  - no record is butted to the next nor interpolated: the spectrum of each
    window is the Fourier transform at the true times of its samples
    (non-uniform DFT with Voronoi weights dt_j), after removing the mean
    and the linear trend, Hann taper w_j:
        X(f) = sum_j x_j w_j dt_j exp(-2 pi i f t_j)
        S(f) = 2 |X(f)|^2 / sum_j w_j^2 dt_j      (one-sided PSD, un^2/Hz)
    at f = k / T (T = L P) up to Nyquist. When the samples are uniform
    (record length = period, or a continuous trace) this is the ordinary
    FFT, and it is computed so.
  Why: 10 s records at 64 ms have 157 samples for 156.25 sample
  intervals. Butting them compresses time by 0.48 % (every frequency
  0.48 % high, a step every 10 s); linear interpolation onto a uniform
  grid (as the joined LINHAS files) loses up to ~6 dB near Nyquist.
  Checked on a synthetic (records cut from a continuous signal with tones
  at 0.185, 3.3 and 7.1 Hz): same frequencies and levels as the true
  spectrum. Limit: the irregular sampling folds ~ -45 dB of the strong low
  band everywhere, so near Nyquist the floor can read 1-4 dB high when
  the low band is ~45 dB above it.
Display: PSD in dB (rel. 1 un^2/Hz, no calibration) per window and
frequency over the whole time span; white = no record (or a window not
fully covered), grey = zeroed records; side panel = median and 10-90 % of
the windows and the column clicked; optional water-column lines f_n =
(2n - 1) c_w / 4H (rigid bottom) and guided-mode cutoffs
(noise.modeCutoffs), as in the Nakamura window.
"""
import os
import math
import datetime
import warnings

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                             QComboBox, QDoubleSpinBox, QCheckBox,
                             QPushButton, QMessageBox, QGroupBox,
                             QApplication, QFileDialog)

import noise
import fk_gui

DEFAULTS = dict(win=120.0, step=60.0, fmax=0.0)          # fmax 0 = Nyquist
VIEW_DEFAULTS = dict(logf=True, vfmin=0.0, vfmax=0.0, auto=True,
                     vmin=-80.0, vmax=-20.0, cmap='turbo', lines=True,
                     c_w=1500.0, vp_b=2150.0, crop=False)
MAX_LINES = 6           # water-column lines drawn (the first ones)
CMAPS = ('turbo', 'viridis', 'jet', 'magma', 'gray_r')
PSEUDO_S = 1.0          # continuous trace: pseudo-records of ~1 s
BLOCK_BYTES = 64e6      # one block of the non-uniform DFT matrix
MAX_WINDOW_BYTES = 512e6
LOG_BINS = 480          # frequency rows of the image on a log axis

# same green (save) / blue (compute) buttons as the other windows
BTN_GREEN, BTN_BLUE = fk_gui.BTN_GREEN, fk_gui.BTN_BLUE


# ---------------------------------------------------------------- reading
def _col(h, names, n, default=0.0):
    for k in names:
        if k in h:
            return np.asarray(h[k], float)
    return np.full(n, default)


def readChannels(path):
    """ Channels (receiver x sensor) of a .cseis: list of dicts path, id,
    sensor (code, 0 = no SENSOR header), sname, x, y, wdep, fs, ns, rows
    (traces, by start time), t (start time of each, s since 1970; or
    contiguous from 0 when the headers carry no time), kind ('registros':
    several traces, 'continuo': one), timed, tsrc, warn, data (memmap).
    Receivers by id, the hydrophone first. """
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter('always')
        data, fs, h = noise.readCseis(path, mmap=True)
    warn = '; '.join(str(w.message) for w in wl)
    n, ns = data.shape
    if n == 0:
        raise ValueError("arquivo sem tracos")
    t, src = noise.traceStartTimes(h)
    timed = t is not None
    key, sid, sensor = noise._recordKeys(h, n)
    sens = np.zeros(n, np.int64) if sensor is None else np.asarray(sensor, np.int64)
    rx, ry = _col(h, ('rec_x',), n), _col(h, ('rec_y',), n)
    wd = np.zeros(n)
    for k in ('rec_wdep', 'wdepth'):
        if k in h and np.any(np.asarray(h[k]) != 0):
            wd = np.abs(np.asarray(h[k], float))
            break
    pairs = sorted(set(zip(key.tolist(), sens.tolist())),
                   key=lambda ks: (sid[np.flatnonzero(key == ks[0])[0]],
                                   ks[1] != 11, ks[1]))
    out = []
    for k, s in pairs:
        rows = np.flatnonzero((key == k) & (sens == s))
        if timed:
            rows = rows[np.argsort(t[rows], kind='stable')]
            tt = np.asarray(t[rows], float)
            dup = np.r_[False, np.diff(tt) == 0]        # same start twice: first
            rows, tt = rows[~dup], tt[~dup]
        else:
            tt = np.arange(len(rows)) * ns / fs
        r0 = rows[0]
        out.append(dict(path=path, id=str(sid[r0]), sensor=int(s),
                        sname=noise.sensorName(int(s)) if s else 'sem SENSOR',
                        x=float(rx[r0]), y=float(ry[r0]),
                        wdep=float(np.median(wd[rows])), fs=float(fs), ns=ns,
                        rows=rows, t=tt,
                        kind='registros' if len(rows) > 1 else 'continuo',
                        timed=timed, tsrc=src, warn=warn, data=data))
    return out


def layout(ch):
    """ Record structure of a channel (cached in ch['_lay']): X (nrec, nk)
    kept samples, t (start of each record), P (period), dt, nk, live
    (record has signal), cont (record k starts P after k-1), uniform
    (nk dt = P: plain FFT), runs [(first, last)] of consecutive records
    with signal. """
    if '_lay' in ch:
        return ch['_lay']
    fs, ns = ch['fs'], ch['ns']
    dt = 1.0 / fs
    if ch['kind'] == 'continuo':
        tr = np.asarray(ch['data'][ch['rows'][0]], np.float32)
        R = max(4, int(round(PSEUDO_S * fs)))
        nrec = len(tr) // R
        if nrec < 2:
            raise ValueError("traco curto demais (%d amostras)" % len(tr))
        X = tr[:nrec * R].reshape(nrec, R)
        P = R * dt
        t = ch['t'][0] + np.arange(nrec) * P
    else:
        t = ch['t']
        d = np.diff(t)
        d = d[d > 0.5 * dt]
        P = float(np.median(d)) if len(d) else ns * dt
        keep = np.flatnonzero(np.arange(ns) * dt < P - 1e-6)
        X = np.asarray(ch['data'][ch['rows']], np.float32)
        if len(keep) < ns:
            X = X[:, keep]
    nk = X.shape[1]
    live = X.max(1) != X.min(1)
    cont = np.r_[False, np.abs(np.diff(t) - P) <= 0.25 * dt]
    linked = live & np.r_[False, live[:-1]] & cont
    runs, s = [], None
    for k in range(len(t)):
        if live[k] and not linked[k]:
            if s is not None:
                runs.append((s, k - 1))
            s = k
        elif not live[k] and s is not None:
            runs.append((s, k - 1))
            s = None
    if s is not None:
        runs.append((s, len(t) - 1))
    lay = dict(X=X, t=t, P=P, dt=dt, nk=nk, live=live, cont=cont,
               uniform=abs(nk * dt - P) <= 0.25 * dt, runs=runs)
    ch['_lay'] = lay
    return lay


def _utc(s):
    return datetime.datetime.utcfromtimestamp(float(s))


def describe(ch):
    """Summary of a channel: receiver, sensor, time span, records, gaps."""
    lay = layout(ch)
    t, P, dt, nk = lay['t'], lay['P'], lay['dt'], lay['nk']
    nrec = len(t)
    dead = int((~lay['live']).sum())
    runs = lay['runs']
    longest = max(((b - a + 1) * P for a, b in runs), default=0.0)
    total = sum((b - a + 1) * P for a, b in runs)
    holes = int((~lay['cont'][1:]).sum())
    when = ''
    if ch['timed']:
        when = '%s a %s  |  ' % (_utc(t[0]).strftime('%Y-%m-%d (dia %j) %H:%M:%S'),
                                 _utc(t[-1] + P).strftime('dia %j %H:%M:%S'))
    txt = ("Receptor %s  |  %s  |  lamina %.0f m  |  %sdt %g ms (Nyquist %.2f Hz)"
           % (ch['id'], ch['sname'], ch['wdep'], when, 1000.0 * dt, 0.5 / dt))
    if ch['kind'] == 'registros':
        txt += ("  |  %d registros de %d amostras, um a cada %g s%s"
                % (nrec, nk, P, '' if lay['uniform'] else
                   ' (%g s / %g ms = %.2f intervalos: amostragem irregular, '
                   'espectro nos tempos verdadeiros)' % (P, 1000 * dt, P / dt)))
        txt += "  |  %d zerado(s), %d buraco(s) no tempo" % (dead, holes)
    else:
        txt += "  |  traco continuo de %.2f h" % (nrec * P / 3600.0)
        if dead:
            txt += ", %.2f h zeradas" % (dead * P / 3600.0)
    txt += ("  |  com sinal: %.2f h em %d trecho(s), o maior com %.2f h"
            % (total / 3600.0, len(runs), longest / 3600.0))
    if not ch['timed']:
        txt += "  |  SEM TEMPO NOS CABECALHOS: registros supostos continuos"
    if ch.get('warn'):
        txt += "  |  ATENCAO: " + ch['warn']
    return txt


# ---------------------------------------------------------------- spectra
def compute(ch, p=None, progress=None):
    """ Spectrogram of one channel. Returns dict f (F,), S (nwin, F) PSD
    (un^2/Hz, float32), col (nwin,) column of each window on the lattice
    t0 + col * cs, ncol, cs (column step, s), t0, T (window), L, step S
    (records), P, dt, uniform, state (ncol,) 2 = computed, 1 = has zeroed
    records, 0 = no record / not fully covered, p (parameters).
    progress(i, n) per block. """
    p = dict(DEFAULTS, **(p or {}))
    lay = layout(ch)
    X, t, P, dt, nk = lay['X'], lay['t'], lay['P'], lay['dt'], lay['nk']
    nrec = len(t)
    L = max(1, int(round(p['win'] / P)))
    S = max(1, int(round(p['step'] / P)))
    T = L * P
    if L > nrec:
        raise ValueError("janela de %g s maior que o dado (%g s)" % (T, nrec * P))
    nyq = 0.5 / dt
    fmax = nyq if not p.get('fmax') or p['fmax'] <= 0 else min(p['fmax'], nyq)
    f = np.arange(int(math.floor(fmax * T + 1e-9)) + 1) / T
    F = len(f)
    ok = lay['live'].astype(np.int32)
    okw = np.convolve(ok, np.ones(L, np.int32), 'valid') == L
    if L > 1:
        cc = lay['cont'][1:].astype(np.int32)
        cw = np.convolve(cc, np.ones(L - 1, np.int32), 'valid') == L - 1
    else:
        cw = np.ones(len(okw), bool)
    starts = np.flatnonzero(okw & cw)
    lat = np.round((t[starts] - t[0]) / P).astype(np.int64)
    sel = lat % S == 0
    starts, col = starts[sel], lat[sel] // S
    if not len(starts):
        longest = max(((b - a + 1) * P for a, b in lay['runs']), default=0.0)
        raise ValueError("nenhuma janela de %g s inteira com sinal (o maior "
                         "trecho continuo tem %g s): diminua a janela"
                         % (T, longest))
    nwin = len(starts)
    # sample times in the window, Voronoi weights, Hann taper, detrend
    tau = (np.arange(L)[:, None] * P + np.arange(nk)[None, :] * dt).ravel()
    M = len(tau)
    if nwin * M * 4 > MAX_WINDOW_BYTES:
        raise ValueError("%d janelas de %d amostras nao cabem na memoria: "
                         "aumente o passo" % (nwin, M))
    if M > 1:
        d = np.diff(tau)
        dtw = np.r_[d[0], 0.5 * (d[1:] + d[:-1]), d[-1]] if M > 2 else np.r_[d, d]
    else:
        dtw = np.array([dt])
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * (tau + 0.5 * dt) / T)
    nrm = float(np.sum(w * w * dtw))
    A = np.stack([np.ones(M), (tau - tau.mean()) / T], 1)
    Q = np.linalg.solve((A * dtw[:, None]).T @ A, (A * dtw[:, None]).T)   # (2, M)
    Y = np.empty((nwin, M), np.float32)
    idx = np.arange(L)
    chunk = max(1, int(32e6 // (M * 8)))
    for a in range(0, nwin, chunk):
        y = X[starts[a:a + chunk, None] + idx].reshape(-1, M).astype(np.float64)
        y -= (y @ Q.T) @ A.T
        Y[a:a + chunk] = y * (w * dtw)
    out = np.empty((nwin, F), np.float32)
    if lay['uniform']:
        nb = max(1, int(64e6 // (M * 16)))
        nblk = int(math.ceil(nwin / nb))
        for i, a in enumerate(range(0, nwin, nb)):
            Z = np.fft.rfft(Y[a:a + nb].astype(np.float64), axis=1)[:, :F]
            out[a:a + nb] = 2.0 * (Z.real ** 2 + Z.imag ** 2) / nrm
            if progress:
                progress(i + 1, nblk)
    else:
        fb = max(1, int(BLOCK_BYTES // (M * 8)))
        nblk = int(math.ceil(F / fb))
        for i, a in enumerate(range(0, F, fb)):
            E = np.exp(-2j * np.pi * np.outer(tau, f[a:a + fb])).astype(np.complex64)
            Z = Y @ E
            out[:, a:a + fb] = 2.0 * (Z.real ** 2 + Z.imag ** 2) / nrm
            if progress:
                progress(i + 1, nblk)
    # column lattice over the whole span; state of the columns not computed
    cs = S * P
    ncol = int(math.floor((t[-1] + P - t[0] - T) / cs + 1e-9)) + 1
    a0 = t[0] + np.arange(ncol) * cs
    i0 = np.searchsorted(t, a0 - 1e-6)
    i1 = np.searchsorted(t, a0 + T - 0.5 * P)
    deadc = np.r_[0, np.cumsum(~lay['live'])]
    state = np.where(deadc[i1] - deadc[i0] > 0, 1, 0).astype(np.int8)
    state[col] = 2
    return dict(f=f, S=out, col=col, ncol=ncol, cs=cs, t0=float(t[0]), T=T,
                L=L, step=S, P=P, dt=dt, uniform=lay['uniform'], state=state,
                fmax=fmax, p=p)


def waterLines(depth, c_w=1500.0, vp_b=2150.0, fmax=5.0):
    """(vertical resonances f_n = (2n - 1) c_w / 4H, guided-mode cutoffs)."""
    if not depth or depth <= 0:
        return [], []
    res = []
    n = 1
    while n <= 40:
        fr = (2 * n - 1) * c_w / (4.0 * depth)
        if fr > fmax:
            break
        res.append(fr)
        n += 1
    try:
        cut = list(noise.modeCutoffs(depth, c_w, vp_b, fmax=fmax))
    except Exception:
        cut = []
    return res, cut


def _logRebin(f, Z, lo, hi, nb):
    """ Rows of Z (ncol, F) on nb log-spaced frequency bins lo..hi (mean
    power of the bins inside each, nearest bin when none): (centres, Zb,
    edges). """
    edges = np.geomspace(lo, hi, nb + 1)
    cen = np.sqrt(edges[:-1] * edges[1:])
    P = np.where(np.isfinite(Z), Z, 0.0)
    cnt = np.isfinite(Z).astype(np.float64)
    cP = np.concatenate([np.zeros((Z.shape[0], 1)), np.cumsum(P, 1)], 1)
    cN = np.concatenate([np.zeros((Z.shape[0], 1)), np.cumsum(cnt, 1)], 1)
    df = f[1] - f[0] if len(f) > 1 else 1.0
    i0 = np.searchsorted(f, edges[:-1] - 0.5 * df)
    i1 = np.searchsorted(f, edges[1:] - 0.5 * df)
    near = np.clip(np.round((cen - f[0]) / df).astype(int), 0, len(f) - 1)
    empty = i1 <= i0
    i0 = np.where(empty, near, i0)
    i1 = np.where(empty, near + 1, i1)
    s = cP[:, i1] - cP[:, i0]
    c = cN[:, i1] - cN[:, i0]
    with np.errstate(invalid='ignore', divide='ignore'):
        Zb = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return cen, Zb, edges


# ---------------------------------------------------------------- window
class SpectrogramWindow(QDialog):
    """ Non-modal window: channel combo, calculation (window, step, f max)
    and view settings (log/linear f, f and dB ranges, colours, water
    lines); spectrogram over the whole time span + side panel with the
    median / 10-90 % spectra and the column clicked; Salvar PNG to
    `out_dir`. on_params(p) gets the settings to keep them. """

    def __init__(self, parent, chans, out_dir, params=None, on_params=None):
        super().__init__(parent)
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                                       NavigationToolbar2QT)
        self.setWindowTitle('Espectrograma -- %s' % os.path.basename(chans[0]['path']))
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinMaxButtonsHint)
        self.chans, self.out_dir, self.on_params = chans, out_dir, on_params
        self.res = None
        self.results = {}
        self.picked = None
        p = dict(DEFAULTS, **(params or {}))
        v = dict(VIEW_DEFAULTS, **(p.get('view') or {}))
        lay = QVBoxLayout(self)

        top = QHBoxLayout()
        top.addWidget(QLabel('<b>Canal:</b>'))
        self.combo = QComboBox()
        for c in chans:
            self.combo.addItem('%s  %s  (%s)' % (c['id'], c['sname'], c['kind']))
        start = next((i for i, c in enumerate(chans) if c['sensor'] == 11), 0)
        self.combo.setCurrentIndex(start)
        self.combo.currentIndexChanged.connect(lambda _: self.showCurrent())
        top.addWidget(self.combo, 1)
        top.addWidget(QLabel('%d canal(is)' % len(chans)))
        lay.addLayout(top)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.info)

        def dspin(val, lo, hi, dec, suffix, tip, step=None):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setValue(val)
            s.setSuffix(suffix)
            if step:
                s.setSingleStep(step)
            s.setToolTip(tip)
            s.setKeyboardTracking(False)
            return s

        row = QHBoxLayout()
        g = QGroupBox('Calculo')
        gl = QHBoxLayout(g)
        self.s_win = dspin(p['win'], 1.0, 7200.0, 1, ' s',
                           'Duracao de cada janela (arredondada para registros '
                           'inteiros). Resolucao ~1.5/T (Hann): 120 s -> 0.0125 Hz; '
                           'a menor frequencia util e ~2/T. Ondas de infragravidade '
                           '(< 0.03 Hz) pedem 600 s ou mais', 10.0)
        self.s_step = dspin(p['step'], 1.0, 3600.0, 1, ' s',
                            'Passo entre janelas (uma coluna do espectrograma); '
                            'metade da janela = 50 % de superposicao', 10.0)
        self.s_fmax = dspin(p['fmax'], 0.0, 1000.0, 2, ' Hz',
                            'Maior frequencia calculada (0 = Nyquist). Menos '
                            'frequencias = calculo mais rapido', 0.5)
        for lab, wdg in (('Janela', self.s_win), ('Passo', self.s_step),
                         ('f max', self.s_fmax)):
            gl.addWidget(QLabel(lab))
            gl.addWidget(wdg)
        self.b_calc = QPushButton('Calcular')
        self.b_calc.setStyleSheet(BTN_BLUE)
        self.b_calc.setToolTip('Calcula o espectrograma do canal escolhido')
        self.b_calc.clicked.connect(self.recompute)
        gl.addWidget(self.b_calc)
        row.addWidget(g)

        g = QGroupBox('Visualizacao')
        gl = QHBoxLayout(g)
        self.c_log = QCheckBox('f log')
        self.c_log.setChecked(v['logf'])
        self.c_log.setToolTip('Eixo de frequencia logaritmico (microssismo e '
                              'ressonancias da lamina) ou linear')
        self.s_vf0 = dspin(v['vfmin'], 0.0, 1000.0, 3, ' Hz',
                           'Menor frequencia mostrada (0 = a primeira calculada, 1/T)', 0.01)
        self.s_vf1 = dspin(v['vfmax'], 0.0, 1000.0, 3, ' Hz',
                           'Maior frequencia mostrada (0 = a maior calculada)', 0.5)
        self.c_auto = QCheckBox('dB auto')
        self.c_auto.setChecked(v['auto'])
        self.c_auto.setToolTip('Escala de cor pelos percentis 2 e 99.5 do que '
                               'esta na tela (os transientes saturam)')
        self.s_vmin = dspin(v['vmin'], -400.0, 400.0, 1, ' dB', 'Minimo da escala de cor', 5.0)
        self.s_vmax = dspin(v['vmax'], -400.0, 400.0, 1, ' dB', 'Maximo da escala de cor', 5.0)
        self.cb_cmap = QComboBox()
        self.cb_cmap.addItems(CMAPS)
        if v['cmap'] in CMAPS:
            self.cb_cmap.setCurrentText(v['cmap'])
        self.c_crop = QCheckBox('So com sinal')
        self.c_crop.setChecked(v['crop'])
        self.c_crop.setToolTip('Eixo do tempo so no trecho com janelas calculadas '
                               '(sem os registros zerados e os buracos das pontas)')
        self.c_lines = QCheckBox('Linhas da lamina')
        self.c_lines.setChecked(v['lines'])
        self.c_lines.setToolTip(
            'Ressonancias verticais da lamina d agua f_n = (2n-1) c_w / 4H '
            '(superficie livre, fundo rigido; H = lamina do cabecalho) e cortes '
            'dos modos guiados (dependem do Vp do fundo) -- nao confundir os dois')
        self.s_cw = dspin(v['c_w'], 1000.0, 2000.0, 0, ' m/s', 'Velocidade do som na agua', 10.0)
        self.s_vpb = dspin(v['vp_b'], 1500.0, 6000.0, 0, ' m/s',
                           'Vp do fundo (so para os cortes dos modos guiados)', 50.0)
        for wdg in (self.c_log, QLabel('f'), self.s_vf0, QLabel('a'), self.s_vf1,
                    self.c_auto, self.s_vmin, self.s_vmax, self.cb_cmap,
                    self.c_crop, self.c_lines, QLabel('c_w'), self.s_cw, QLabel('Vp fundo'),
                    self.s_vpb):
            gl.addWidget(wdg)
        row.addWidget(g, 1)
        self.b_png = QPushButton('Salvar PNG')
        self.b_png.setStyleSheet(BTN_GREEN)
        self.b_png.setToolTip('Salva a figura em %s' % out_dir)
        self.b_png.clicked.connect(self.savePng)
        row.addWidget(self.b_png)
        lay.addLayout(row)
        for wdg in (self.c_log, self.c_auto, self.c_lines, self.c_crop):
            wdg.toggled.connect(lambda _: self.redraw())
        for wdg in (self.s_vf0, self.s_vf1, self.s_vmin, self.s_vmax,
                    self.s_cw, self.s_vpb):
            wdg.valueChanged.connect(lambda _: self.redraw())
        self.cb_cmap.currentIndexChanged.connect(lambda _: self.redraw())

        self.fig = Figure(figsize=(13, 7))
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.mpl_connect('button_press_event', self._click)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.resize(1500, 950)
        self.showCurrent()

    # ------------------------------------------------------------ state
    def ch(self):
        return self.chans[self.combo.currentIndex()]

    def params(self):
        return dict(win=self.s_win.value(), step=self.s_step.value(),
                    fmax=self.s_fmax.value(), view=self.view())

    def view(self):
        return dict(logf=self.c_log.isChecked(), vfmin=self.s_vf0.value(),
                    vfmax=self.s_vf1.value(), auto=self.c_auto.isChecked(),
                    vmin=self.s_vmin.value(), vmax=self.s_vmax.value(),
                    cmap=self.cb_cmap.currentText(), lines=self.c_lines.isChecked(),
                    c_w=self.s_cw.value(), vp_b=self.s_vpb.value(),
                    crop=self.c_crop.isChecked())

    def _calcKey(self):
        return (self.combo.currentIndex(), self.s_win.value(),
                self.s_step.value(), self.s_fmax.value())

    def showCurrent(self):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            txt = describe(self.ch())
        except (OSError, ValueError) as e:
            txt = 'Erro: %s' % e
        finally:
            QApplication.restoreOverrideCursor()
        self.info.setText(txt)
        self.res = self.results.get(self._calcKey())
        self.picked = None
        if self.res is None:
            self.recompute()
        else:
            self.redraw()

    def recompute(self):
        if self.on_params:
            self.on_params(self.params())
        key = self._calcKey()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.status.setText('Calculando...')
            QApplication.processEvents()

            def prog(i, n):
                self.status.setText('Calculando... bloco %d de %d' % (i, n))
                QApplication.processEvents()
            res = compute(self.ch(), self.params(), progress=prog)
        except (OSError, ValueError, MemoryError) as e:
            QApplication.restoreOverrideCursor()
            self.res = None
            self.status.setText('')
            self.fig.clear()
            self.canvas.draw_idle()
            QMessageBox.warning(self, 'Espectrograma', str(e))
            return
        QApplication.restoreOverrideCursor()
        self.results = {k: r for k, r in self.results.items() if k[1:] == key[1:]}
        self.results[key] = res
        self.res = res
        self.picked = None
        self.redraw()

    # ------------------------------------------------------------ drawing
    def _x(self, epoch):
        """Epoch seconds -> matplotlib date number (days since 1970)."""
        return np.asarray(epoch, float) / 86400.0

    def redraw(self):
        import matplotlib
        import matplotlib.dates as mdates
        from matplotlib.ticker import FuncFormatter, FixedLocator, NullLocator
        if self.on_params:
            self.on_params(self.params())
        self.fig.clear()
        res = self.res
        if res is None:
            self.canvas.draw_idle()
            return
        ch, v = self.ch(), self.view()
        f, S = res['f'], res['S']
        ncol, col = res['ncol'], res['col']
        with np.errstate(divide='ignore'):
            dB = 10.0 * np.log10(np.maximum(S, 1e-300)).astype(np.float32)
        lo = v['vfmin'] if v['vfmin'] > 0 else (f[1] if len(f) > 1 else f[0])
        hi = v['vfmax'] if v['vfmax'] > 0 else f[-1]
        hi = min(hi, f[-1])
        if v['logf']:
            lo = max(lo, f[1] if len(f) > 1 else lo)
        if hi <= lo:
            hi = f[-1]
        Z = np.full((ncol, len(f)), np.nan, np.float32)
        Z[col] = S
        if v['logf']:
            yc, Zp, ye = _logRebin(f, Z, lo, hi, min(LOG_BINS, len(f)))
            yv = np.log10
            ylo, yhi = math.log10(ye[0]), math.log10(ye[-1])
        else:
            m = (f >= lo - 1e-12) & (f <= hi + 1e-12)
            yc, Zp = f[m], Z[:, m]
            df = f[1] - f[0] if len(f) > 1 else 1.0
            yv = lambda x: np.asarray(x, float)
            ylo, yhi = yc[0] - 0.5 * df, yc[-1] + 0.5 * df
        with np.errstate(divide='ignore', invalid='ignore'):
            Zd = 10.0 * np.log10(Zp)
        fin = Zd[np.isfinite(Zd)]
        if v['auto'] and fin.size:
            vmin, vmax = np.percentile(fin, [2.0, 99.5])
        else:
            vmin, vmax = v['vmin'], v['vmax']
        if vmax <= vmin:
            vmax = vmin + 1.0
        x0 = self._x(res['t0'])
        xe0, xe1 = x0, self._x(res['t0'] + (ncol - 1) * res['cs'] + res['T'])
        # column k covers its window centre +- cs/2 on screen
        xc0 = self._x(res['t0'] + 0.5 * res['T'] - 0.5 * res['cs'])
        xc1 = self._x(res['t0'] + 0.5 * res['T'] + (ncol - 0.5) * res['cs'])

        gs = self.fig.add_gridspec(1, 3, width_ratios=[5.2, 1.25, 0.12],
                                   left=0.06, right=0.95, top=0.92,
                                   bottom=0.12, wspace=0.06)
        ax = self.fig.add_subplot(gs[0, 0])
        axs = self.fig.add_subplot(gs[0, 1], sharey=ax)
        cax = self.fig.add_subplot(gs[0, 2])
        cmap = matplotlib.colormaps[v['cmap']].copy()
        cmap.set_bad('white')
        im = ax.imshow(Zd.T, origin='lower', aspect='auto', cmap=cmap,
                       vmin=vmin, vmax=vmax, interpolation='nearest',
                       extent=[xc0, xc1, ylo, yhi])
        st = res['state']
        if np.any(st == 1):
            rgba = np.zeros((1, ncol, 4))
            rgba[0, st == 1] = (0.55, 0.55, 0.55, 0.85)
            ax.imshow(rgba, origin='lower', aspect='auto', interpolation='nearest',
                      extent=[xc0, xc1, ylo, yhi])
        if v['crop']:           # whole columns, the first to the last computed
            ax.set_xlim(self._x(res['t0'] + 0.5 * res['T'] + (col.min() - 0.5) * res['cs']),
                        self._x(res['t0'] + 0.5 * res['T'] + (col.max() + 0.5) * res['cs']))
        else:
            ax.set_xlim(min(xe0, xc0), max(xe1, xc1))
        ax.set_ylim(ylo, yhi)
        self.fig.colorbar(im, cax=cax).set_label('PSD (dB rel. 1 un²/Hz)')
        # time axis: day of year + hh:mm (header time)
        loc = mdates.AutoDateLocator(minticks=5, maxticks=12)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda x, _: mdates.num2date(x).strftime('dia %j\n%H:%M')))
        ax.set_xlabel('tempo (cabecalho)' if ch['timed'] else
                      'tempo (sem tempo no cabecalho: a partir de 0)')
        if v['logf']:
            ticks = [d * 10.0 ** e for e in range(-4, 4) for d in (1, 2, 5)]
            ticks = [tk for tk in ticks if lo * 0.999 <= tk <= hi * 1.001]
            ax.yaxis.set_major_locator(FixedLocator(np.log10(ticks)))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(FuncFormatter(
                lambda y, _: ('%g' % float('%.3g' % 10.0 ** y))))
        ax.set_ylabel('frequencia (Hz)')
        ax.set_title('%s  |  receptor %s  |  %s  |  janela %g s (%d reg.), passo %g s, '
                     'Hann%s' % (os.path.basename(ch['path']), ch['id'], ch['sname'],
                                 res['T'], res['L'], res['cs'],
                                 '' if res['uniform'] else
                                 ', DFT nos tempos verdadeiros'), fontsize=10)
        # side panel: median and 10-90 % of the computed windows
        if v['logf']:
            _, Sb, _ = _logRebin(f, S, lo, hi, min(LOG_BINS, len(f)))
        else:
            Sb = S[:, (f >= lo - 1e-12) & (f <= hi + 1e-12)]
        with np.errstate(divide='ignore', invalid='ignore'):
            q = 10.0 * np.log10(np.nanpercentile(Sb, [10, 50, 90], axis=0))
        yy = yv(yc)
        axs.fill_betweenx(yy, q[0], q[2], color='0.82', lw=0, label='10-90 %')
        axs.plot(q[1], yy, color='k', lw=1.2, label='mediana')
        if self.picked is not None and 0 <= self.picked < len(Sb):
            with np.errstate(divide='ignore'):
                axs.plot(10.0 * np.log10(Sb[self.picked]), yy, color='#c62828',
                         lw=1.0, label='coluna clicada')
            tc = res['t0'] + res['col'][self.picked] * res['cs'] + 0.5 * res['T']
            ax.axvline(self._x(tc), color='#c62828', lw=1.0, ls='--')
            axs.set_title(_utc(tc).strftime('dia %j %H:%M:%S') if ch['timed']
                          else '%.0f s' % tc, fontsize=9, color='#c62828')
        axs.set_xlabel('PSD (dB)')
        axs.tick_params(labelleft=False)
        axs.grid(alpha=0.3)
        res_l, cut_l = ([], [])
        if v['lines'] and ch['wdep'] > 0:
            res_l, cut_l = waterLines(ch['wdep'], v['c_w'], v['vp_b'], fmax=hi)
            res_l = [x for x in res_l if x >= lo][:MAX_LINES]
            cut_l = [x for x in cut_l if x >= lo][:MAX_LINES]
            for i, fr in enumerate(res_l):
                for a in (ax, axs):
                    a.axhline(yv(fr), color='white' if a is ax else '#1f5f8b',
                              lw=0.7, ls='--', alpha=0.7 if a is ax else 0.9,
                              label='f_n = (2n-1) c_w/4H' if (a is axs and i == 0) else None)
            for i, fc in enumerate(cut_l):
                axs.axhline(yv(fc), color='#e07a1f', lw=0.9, ls=':',
                            label='corte modo guiado' if i == 0 else None)
        axs.legend(fontsize=8, loc='lower left')
        st_txt = ('%d janelas calculadas em %d colunas (%.2f h)  |  branco: sem '
                  'registro (ou janela incompleta)  |  cinza: registros zerados  |  '
                  'clique numa coluna: o espectro dela aparece ao lado'
                  % (len(col), ncol, (ncol - 1) * res['cs'] / 3600.0 + res['T'] / 3600.0))
        if res_l:
            st_txt += ('  |  lamina %.0f m: f_n = %s Hz' % (
                ch['wdep'], ', '.join('%.3g' % x for x in res_l[:5])))
        self.status.setText(st_txt)
        self.ax = ax
        self.canvas.draw_idle()

    def _click(self, ev):
        if self.res is None or getattr(self, 'ax', None) is None or ev.inaxes is not self.ax:
            return
        tb = self.canvas.toolbar if hasattr(self.canvas, 'toolbar') else None
        if tb is not None and getattr(tb, 'mode', ''):
            return                                   # zoom / pan active
        res = self.res
        tsec = ev.xdata * 86400.0
        c = int(round((tsec - res['t0'] - 0.5 * res['T']) / res['cs']))
        hit = np.flatnonzero(res['col'] == c)
        self.picked = int(hit[0]) if len(hit) else None
        self.redraw()

    # ------------------------------------------------------------ saving
    def savePng(self):
        if self.res is None:
            return
        ch = self.ch()
        stamp = (_utc(self.res['t0']).strftime('%Y%j_%H%M') if ch['timed'] else 'semtempo')
        base = os.path.splitext(os.path.basename(ch['path']))[0]
        name = 'ESPECTROGRAMA_%s_%s_%s_%s.png' % (base, ch['id'], ch['sname'], stamp)
        try:
            os.makedirs(self.out_dir, exist_ok=True)
        except OSError:
            pass
        path, _ = QFileDialog.getSaveFileName(
            self, 'Salvar PNG do espectrograma', os.path.join(self.out_dir, name),
            'PNG (*.png)', options=QFileDialog.DontUseNativeDialog)
        if not path:
            return
        if not path.lower().endswith('.png'):
            path += '.png'
        try:
            self.fig.savefig(path, dpi=130)
        except OSError as e:
            QMessageBox.warning(self, 'Espectrograma', str(e))
            return
        QMessageBox.information(self, 'Espectrograma', 'Salvo:\n%s' % path)
