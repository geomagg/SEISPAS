"""
Plot of one virtual shot gather (VSG) computed by the VSG button
(<Work Directory>/NOISE/VSG/<noise file>/VSG_L####.cseis) and, optionally,
its dispersion image D(f, c) by phase-shift stacking (paper eq. 17).

VSGIndex: the VSGs of one folder, indexed by virtual source (header `vsg`
= id of the reference receiver; older files: sou_line*10000 + source);
the traces stay on disk (memmap) until a VSG is plotted.
VSGWindow: non-modal window with the VSG (wiggle or density) and D(f, c),
updated when another virtual source is chosen (combo, arrows or a click on
the map). Nomenclature of the group's EAGE paper: C_AB(tau), causal / nao
causal, D(w, c), f_n, alpha_w, alpha_b, c_Sch.
"""
import os
import re
import glob
import json
import datetime

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                             QComboBox, QDoubleSpinBox, QCheckBox, QPushButton,
                             QToolButton, QMessageBox)

import noise

VSG_EXTRA_HEADERS = [
    ('vsg', 'i', 'VSG: id of the virtual source (reference) receiver, '
            'first 4 digits = line, last 4 = receiver'),
    ('sou_line', 'i', 'Virtual source (master receiver) line'),
    ('azim', 'f', 'Azimuth virtual source -> receiver [deg]')]


def vsgSets(root):
    """ VSG folders under `root` (NOISE/VSG), newest first:
    [dict(dir, files, params, time, label)]. """
    out = []
    for d in glob.glob(os.path.join(root, '*')):
        files = sorted(glob.glob(os.path.join(d, 'VSG_L*.cseis')))
        if not files:
            continue
        try:
            with open(os.path.join(d, 'vsg_params.json')) as fh:
                params = json.load(fh)
        except (OSError, ValueError):
            params = {}
        t = max(os.path.getmtime(f) for f in files)
        bits = [os.path.basename(d),
                datetime.datetime.fromtimestamp(t).strftime('%d/%m %H:%M')]
        if params.get('fmin') is not None and params.get('fmax') is not None:
            bits.append('%.3g-%.3g Hz' % (params['fmin'], params['fmax']))
        if params.get('maxlag'):
            bits.append('atraso %.1f s' % params['maxlag'])
        bits.append('%d linha(s)' % len(files))
        if params.get('symmetric'):
            bits.append('simetrizado')
        out.append(dict(dir=d, files=files, params=params, time=t,
                        label='   '.join(bits)))
    out.sort(key=lambda s: -s['time'])
    return out


def mergeSets(sets, root):
    """ One set with the lines of all `sets` (vsgSets, newest first): per
    line (VSG_L<line>.cseis) the file of the newest set. Returns
    (vset with file_sets = set folder of each file, [(line, kept set,
    left-out set)] of the repeated lines). """
    files, fsets, seen, dup = [], [], {}, []
    for vs in sets:
        for f in vs['files']:
            m = re.search(r'VSG_L(\d+)', os.path.basename(f))
            line = int(m.group(1)) if m else f
            if line in seen:
                dup.append((line, os.path.basename(seen[line]), os.path.basename(vs['dir'])))
                continue
            seen[line] = vs['dir']
            files.append(f)
            fsets.append(vs['dir'])
    params = sets[0]['params'] if sets else {}
    vset = dict(dir=root, files=files, params=params, file_sets=fsets,
                time=max([vs['time'] for vs in sets] or [0]),
                label='%s (%d linhas de %d conjunto(s))'
                % (os.path.basename(root), len(files), len(sets)))
    return vset, dup


class VSGIndex:
    def __init__(self, vset):
        self.dir = vset['dir']
        self.params = vset['params']
        self.label = vset['label']
        self.file_sets = vset.get('file_sets') or [self.dir] * len(vset['files'])
        self.files = []
        self.sources = []            # dict(id, line, obn, x, y, file, rows)
        for fi, path in enumerate(vset['files']):
            tr, fs, h = noise.readCseis(path, mmap=True)
            self.files.append((path, tr, fs, h))
            if 'vsg' in h:
                key = h['vsg'].astype(np.int64)
            else:
                key = h['sou_line'].astype(np.int64) * 10000 + h['source']
            for k in np.unique(key):
                rows = np.flatnonzero(key == k)
                r0 = rows[0]
                self.sources.append(dict(
                    id=int(k), line=int(h['sou_line'][r0]),
                    obn=int(h['source'][r0]), x=float(h['sou_x'][r0]),
                    y=float(h['sou_y'][r0]), z=float(h['sou_z'][r0]),
                    file=fi, rows=rows))
        self.sources.sort(key=lambda s: (s['line'], s['obn']))
        self.xy = np.array([[s['x'], s['y']] for s in self.sources])
        self.spacing = 0.0             # median distance to the nearest source
        if len(self.xy) > 1:
            from scipy.spatial import cKDTree
            d, _ = cKDTree(self.xy).query(self.xy, k=2)
            self.spacing = float(np.median(d[:, 1]))
        self.meta = {}
        nf = self.params.get('noise_file')
        if nf:
            try:
                with open(os.path.splitext(nf)[0] + '.json') as fh:
                    d = json.load(fh)
                # the .json of saveCseis is the meta itself (+ ids)
                self.meta = d.get('meta') if isinstance(d.get('meta'), dict) else d
            except (OSError, ValueError, AttributeError):
                self.meta = {}

    def nearest(self, x, y):
        d = np.hypot(self.xy[:, 0] - x, self.xy[:, 1] - y)
        i = int(np.argmin(d))
        return i, float(d[i])

    def gather(self, i):
        """ (traces (n, ns) float, fs, t0 (s), heads of the VSG rows) of
        virtual source i, sorted by offset. """
        s = self.sources[i]
        path, tr, fs, h = self.files[s['file']]
        rows = s['rows'][np.argsort(h['offset'][s['rows']], kind='stable')]
        heads = {k: v[rows] for k, v in h.items()}
        t0 = float(heads['delay_time'][0]) / 1000.0
        return np.asarray(tr[rows], dtype=float), fs, t0, heads


def writeVSG(index, i, plot_dir):
    """ Writes the VSG of virtual source i of `index` (all its headers) as
    <plot_dir>/<set>_VSG_L<line>_R<obn>.cseis, for SeaView; returns the path. """
    s = index.sources[i]
    tr, fs, t0, h = index.gather(i)
    names = set(h)
    defs = [d for d in noise.CSEIS_HEADERS + VSG_EXTRA_HEADERS if d[0] in names]
    keep = [k for k, _, _ in defs if k not in ('trcno', 'nsamp', 'sampint_us')]
    heads = [{k: h[k][j] for k in keep} for j in range(len(tr))]
    out = os.path.join(plot_dir, '%s_VSG_L%04d_R%04d.cseis' % (
        os.path.basename(index.file_sets[s['file']]), s['line'], s['obn']))
    noise.writeCseis(out, tr.astype(np.float32), fs, heads, defs)
    return out


class VSGWindow(QDialog):
    """ One VSG and its dispersion image. on_select(index) is called when
    the virtual source changes (map layers); seaview(path) opens a file. """

    def __init__(self, parent, index, on_select=None, plot_dir=None,
                 seaview=None):
        super().__init__(parent)
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                                       NavigationToolbar2QT)
        self.setWindowTitle("VSG -- %s" % os.path.basename(index.dir))
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.on_select = on_select
        self.plot_dir = plot_dir
        self.seaview = seaview
        self.index = None
        self.cur = None
        lay = QVBoxLayout(self)

        def dspin(val, lo, hi, dec, suffix, special=None, step=None):
            sb = QDoubleSpinBox()
            sb.setRange(lo, hi)
            sb.setDecimals(dec)
            sb.setSuffix(suffix)
            if special:
                sb.setSpecialValueText(special)
            if step:
                sb.setSingleStep(step)
            sb.setValue(val)
            sb.setKeyboardTracking(False)
            return sb

        row1 = QHBoxLayout()
        lay.addLayout(row1)
        self.prev_btn = QToolButton()
        self.prev_btn.setArrowType(Qt.LeftArrow)
        self.next_btn = QToolButton()
        self.next_btn.setArrowType(Qt.RightArrow)
        self.src_combo = QComboBox()
        self.src_combo.setMinimumContentsLength(22)
        row1.addWidget(QLabel("Fonte virtual (referencia A):"))
        row1.addWidget(self.prev_btn)
        row1.addWidget(self.src_combo)
        row1.addWidget(self.next_btn)
        row1.addSpacing(12)
        self.vside = QComboBox()
        self.vside.addItem("causal (tau >= 0)", 'causal')
        self.vside.addItem("nao causal (tau <= 0)", 'acausal')
        self.vside.addItem("media dos dois lados", 'both')
        self.vside.addItem("completo (-tau a +tau)", 'full')
        self.vside.setToolTip("Parte do VSG mostrada; nao causal e media sao "
                              "invertidos no tempo (tau >= 0)")
        row1.addWidget(QLabel("VSG:"))
        row1.addWidget(self.vside)
        self.mode = QComboBox()
        self.mode.addItem("Densidade", 'density')
        self.mode.addItem("Wiggle", 'wiggle')
        row1.addWidget(QLabel("Exibicao:"))
        row1.addWidget(self.mode)
        self.norm = QCheckBox("Normalizar por traco")
        self.norm.setChecked(True)
        row1.addWidget(self.norm)
        self.clip = dspin(98.0, 50.0, 100.0, 1, " %", step=0.5)
        self.clip.setToolTip("Percentil da amplitude usado como clip")
        row1.addWidget(QLabel("Clip:"))
        row1.addWidget(self.clip)
        self.tmax = dspin(0.0, 0.0, 600.0, 1, " s", "todo")
        self.tmax.setToolTip("Atraso |tau| maximo mostrado")
        row1.addWidget(QLabel("|tau| max:"))
        row1.addWidget(self.tmax)
        self.bf1 = dspin(0.0, 0.0, 500.0, 3, " Hz", "sem")
        self.bf2 = dspin(0.0, 0.0, 500.0, 3, " Hz", "sem")
        row1.addWidget(QLabel("Filtro:"))
        row1.addWidget(self.bf1)
        row1.addWidget(QLabel("a"))
        row1.addWidget(self.bf2)
        row1.addStretch(1)

        row2 = QHBoxLayout()
        lay.addLayout(row2)
        self.disp = QCheckBox("Dispersao D(f, c)")
        self.disp.setChecked(True)
        self.disp.setToolTip("Phase-shift stacking (Park et al. 1998; eq. 17 "
                             "do artigo), normalizada por frequencia")
        row2.addWidget(self.disp)
        self.side = QComboBox()
        self.side.addItem("causal (tau > 0)", 'causal')
        self.side.addItem("nao causal (tau < 0)", 'acausal')
        self.side.addItem("media dos dois lados", 'both')
        row2.addWidget(QLabel("Lado:"))
        row2.addWidget(self.side)
        self.offs = QComboBox()
        self.offs.addItem("todos", 'all')
        self.offs.addItem("positivos", 'pos')
        self.offs.addItem("negativos", 'neg')
        row2.addWidget(QLabel("Offsets:"))
        row2.addWidget(self.offs)
        self.f1 = dspin(0.1, 0.001, 500.0, 3, " Hz")
        self.f2 = dspin(3.0, 0.002, 500.0, 3, " Hz")
        row2.addWidget(QLabel("f:"))
        row2.addWidget(self.f1)
        row2.addWidget(QLabel("a"))
        row2.addWidget(self.f2)
        self.c1 = dspin(200.0, 10.0, 20000.0, 0, " m/s", step=50)
        self.c2 = dspin(3000.0, 20.0, 20000.0, 0, " m/s", step=100)
        row2.addWidget(QLabel("c:"))
        row2.addWidget(self.c1)
        row2.addWidget(QLabel("a"))
        row2.addWidget(self.c2)
        self.stack = QCheckBox("Empilhar as fontes da linha")
        self.stack.setToolTip("Soma as imagens D(f, c) normalizadas de todas as "
                              "fontes virtuais da mesma linha (mais SNR; a "
                              "resolucao em c continua dada pela abertura)")
        row2.addWidget(self.stack)
        self.model = QCheckBox("Sobrepor f_n, alpha_w, c_Sch e aliasing")
        self.model.setChecked(True)
        row2.addWidget(self.model)
        row2.addStretch(1)
        self.sv_btn = QPushButton("Abrir no SeaView")
        self.sv_btn.setToolTip("Grava so este VSG em NOISE/PLOT e abre no SeaView")
        row2.addWidget(self.sv_btn)

        self.fig = Figure(figsize=(13, 7.5), constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.fig)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas, 1)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)

        self.setIndex(index)
        self.src_combo.currentIndexChanged.connect(self._sourceChanged)
        self.prev_btn.clicked.connect(lambda: self._step(-1))
        self.next_btn.clicked.connect(lambda: self._step(1))
        self._dcache = {}
        for w in (self.mode, self.side, self.offs, self.vside):
            w.currentIndexChanged.connect(self.redraw)
        for w in (self.norm, self.disp, self.model, self.stack):
            w.toggled.connect(self.redraw)
        for w in (self.clip, self.tmax, self.bf1, self.bf2, self.f1, self.f2,
                  self.c1, self.c2):
            w.valueChanged.connect(self.redraw)
        self.sv_btn.clicked.connect(self._toSeaView)
        self.resize(1400, 900)
        self._sized = False

    def showEvent(self, ev):
        """ First show: twice the height (it came out flat), up to 92 % of
        the screen's available height, at the top of the screen. """
        super().showEvent(ev)
        if self._sized:
            return
        self._sized = True
        scr = self.screen() if hasattr(self, 'screen') else None
        if scr is None:
            return
        av = scr.availableGeometry()
        h = min(2 * self.height(), int(av.height() * 0.92))
        w = min(max(self.width(), 1400), int(av.width() * 0.96))
        self.resize(w, h)
        self.move(av.x() + (av.width() - w) // 2, av.y() + int(av.height() * 0.02))

    # ------------------------------------------------------------- sources
    def setIndex(self, index):
        self.index = index
        self._dcache = {}
        self.setWindowTitle("VSG -- %s" % os.path.basename(index.dir))
        p = index.params
        self.src_combo.blockSignals(True)
        self.src_combo.clear()
        for s in index.sources:
            self.src_combo.addItem("L%d  R%d   (vsg %d)" % (s['line'], s['obn'],
                                                          s['id']))
        self.src_combo.blockSignals(False)
        for w, v in ((self.f1, p.get('fmin')), (self.f2, p.get('fmax'))):
            if v:
                w.blockSignals(True)
                w.setValue(max(float(v), 0.001))
                w.blockSignals(False)
        self.cur = None

    def select(self, i):
        if i == self.cur:
            self.raise_()
            return
        self.src_combo.setCurrentIndex(i)    # -> _sourceChanged
        if self.src_combo.currentIndex() == i and self.cur != i:
            self._sourceChanged(i)

    def _step(self, d):
        n = self.src_combo.count()
        if n:
            self.src_combo.setCurrentIndex((self.src_combo.currentIndex() + d) % n)

    def _sourceChanged(self, i):
        if i < 0:
            return
        self.cur = i
        if self.on_select:
            self.on_select(i)
        self.redraw()

    # ---------------------------------------------------------------- plot
    def _data(self):
        tr, fs, t0, h = self.index.gather(self.cur)
        lo, hi = self.bf1.value(), self.bf2.value()
        if hi > 0 or lo > 0:
            hi = hi if hi > 0 else 0.45 * fs
            if hi > lo:
                tr = np.array([noise._bandpass(t, fs, lo, hi) for t in tr])
        return tr, fs, t0, h

    def redraw(self, *_):
        if self.index is None or self.cur is None:
            return
        s = self.index.sources[self.cur]
        try:
            tr, fs, t0, h = self._data()
        except Exception as e:                    # bad file
            QMessageBox.warning(self, "VSG", str(e))
            return
        off = h['offset'].astype(float)
        lag = t0 + np.arange(tr.shape[1]) / fs
        self.fig.clear()
        show_disp = self.disp.isChecked()
        if show_disp:
            gs = self.fig.add_gridspec(1, 2, width_ratios=[1, 1.35])
            ax = self.fig.add_subplot(gs[0, 0])
        else:
            ax = self.fig.add_subplot(1, 1, 1)
        self._plotGather(ax, tr, lag, off, s)
        txt = ["VSG L%d R%d (vsg %d): %d tracos, offsets %.2f a %.2f km, "
               "tau %.1f a %.1f s, %.1f Hz" % (s['line'], s['obn'], s['id'],
                                                len(off), off.min() / 1000,
                                                off.max() / 1000, lag[0],
                                                lag[-1], fs)]
        if show_disp:
            axd = self.fig.add_subplot(gs[0, 1])
            try:
                msg = self._plotDispersion(axd, tr, fs, t0, off, h)
                txt.append(msg)
            except ValueError as e:
                axd.text(0.5, 0.5, str(e), ha='center', va='center',
                         transform=axd.transAxes)
        self.fig.suptitle("Registro de tiro virtual (VSG) -- fonte virtual A = "
                          "L%d R%d" % (s['line'], s['obn']), fontsize=12)
        self.canvas.draw_idle()
        self.info.setText("  |  ".join(txt))

    @staticmethod
    def _oneSide(tr, lag, side):
        """(traces, lag) of one side of the VSG (tau >= 0; the acausal side
        time-reversed) or the mean of both; 'full' = unchanged."""
        if side == 'full':
            return tr, lag
        i0 = int(np.argmin(np.abs(lag)))
        pos, neg = tr[:, i0:], tr[:, i0::-1]
        m = min(pos.shape[1], neg.shape[1])
        one = {'causal': pos, 'acausal': neg}.get(side)
        if one is None:
            one = 0.5 * (pos[:, :m] + neg[:, :m])
        return one, lag[i0] + np.arange(one.shape[1]) * (lag[1] - lag[0])

    def _plotGather(self, ax, tr, lag, off, s):
        side = self.vside.currentData()
        tr, lag = self._oneSide(tr, lag, side)
        d = tr.copy()
        if self.norm.isChecked():
            d /= np.maximum(np.abs(d).max(axis=1, keepdims=True), 1e-30)
        clip = np.percentile(np.abs(d), self.clip.value()) or 1.0
        T = self.tmax.value() or max(abs(lag[0]), abs(lag[-1]))
        x = off / 1000.0
        if self.mode.currentData() == 'density' or len(x) > 400:
            ux = np.unique(x)
            if len(ux) == len(x) and len(x) > 1:
                dx = np.diff(x)
                edges = np.concatenate([[x[0] - dx[0] / 2], x[:-1] + dx / 2,
                                        [x[-1] + dx[-1] / 2]])
            else:                                # repeated offsets: by trace
                edges = np.arange(len(x) + 1) - 0.5
            dt = lag[1] - lag[0]
            ledges = np.concatenate([lag - dt / 2, [lag[-1] + dt / 2]])
            ax.pcolormesh(edges, ledges, d.T, cmap='gray_r', vmin=-clip,
                          vmax=clip, shading='flat', rasterized=True)
        else:
            sp = np.median(np.diff(x)) if len(x) > 1 else 1.0
            sp = sp if sp > 0 else 1.0
            for xi, t in zip(x, d):
                w = np.clip(t / clip, -1, 1) * 0.5 * sp
                ax.plot(xi + w, lag, color='k', lw=0.4)
                ax.fill_betweenx(lag, xi, xi + w, where=w > 0, color='k', lw=0)
        ax.axhline(0, color='#d32f2f', lw=0.6)
        ax.set_xlabel("offset (km)")
        if side == 'full':
            ax.set_ylim(T, -T)
            ax.set_ylabel("atraso tau (s)   [tau > 0: causal | tau < 0: nao causal]")
        else:
            ax.set_ylim(T, 0)
            ax.set_ylabel("atraso tau (s)" + {'causal': '', 'acausal':
                          "   [nao causal, invertido: -tau]", 'both':
                          "   [media causal + nao causal]"}[side])
        ax.set_title("C_AB(tau), A = L%d R%d -- %s" % (
            s['line'], s['obn'], self.vside.currentText()), fontsize=10)

    def _plotDispersion(self, ax, tr, fs, t0, off, h):
        sel = {'all': np.ones(len(off), bool), 'pos': off >= 0,
               'neg': off <= 0}[self.offs.currentData()]
        if sel.sum() < 3:
            raise ValueError("menos de 3 tracos com esses offsets")
        f1, f2 = self.f1.value(), min(self.f2.value(), 0.5 * fs)
        c1, c2 = self.c1.value(), self.c2.value()
        if f2 <= f1 or c2 <= c1:
            raise ValueError("faixa de f ou c invalida")
        side, mode = self.side.currentData(), self.offs.currentData()
        nst = 1
        if self.stack.isChecked():
            line = self.index.sources[self.cur]['line']
            same = [k for k, q in enumerate(self.index.sources)
                    if q['line'] == line]
            D = None
            from PyQt5.QtWidgets import QApplication
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                for k in same:
                    key = (k, side, mode, f1, f2, c1, c2, self.bf1.value(),
                           self.bf2.value())
                    if key not in self._dcache:
                        t_k, fs_k, t0_k, h_k = self.index.gather(k)
                        if k == self.cur:
                            t_k = tr
                        o_k = h_k['offset'].astype(float)
                        s_k = {'all': np.ones(len(o_k), bool), 'pos': o_k >= 0,
                               'neg': o_k <= 0}[mode]
                        if s_k.sum() < 3:
                            continue
                        self._dcache[key] = noise.dispersionImage(
                            t_k[s_k], fs_k, t0_k, o_k[s_k], side, f1, f2, c1, c2)
                    f, c, Dk = self._dcache[key]
                    D = Dk.copy() if D is None else D + Dk
            finally:
                QApplication.restoreOverrideCursor()
            if D is None:
                raise ValueError("nenhuma fonte com tracos suficientes")
            nst = len(same)
            D /= np.maximum(D.max(axis=0, keepdims=True), 1e-30)
        else:
            f, c, D = noise.dispersionImage(tr[sel], fs, t0, off[sel], side,
                                            f1, f2, c1, c2)
        ax.pcolormesh(f, c, D, cmap='jet', shading='gouraud', rasterized=True)
        ax.set_xlim(f1, f2)
        ax.set_ylim(c1, c2)
        ax.set_xlabel("f (Hz)")
        ax.set_ylabel("velocidade de fase c (m/s)")
        ax.set_title("D(f, c) -- %s, offsets %s%s" % (
            self.side.currentText(), self.offs.currentText(),
            ", %d fontes empilhadas" % nst if nst > 1 else ''), fontsize=10)
        x = np.sort(np.abs(off[sel]))
        dxs = np.diff(x)
        dx = float(np.median(dxs[dxs > 1.0])) if (dxs > 1.0).any() else 0.0
        tmax = max(abs(t0), abs(t0 + (tr.shape[1] - 1) / fs))
        L = x.max() - x.min()
        msg = ("D(f, c): %d tracos; resolucao: df ~ 1/tau_max = %.3f Hz, "
               "dk ~ 1/L com abertura L = %.2f km (dc/c ~ c/(f L))"
               % (sel.sum(), 1.0 / max(tmax, 1e-9), L / 1000))
        if self.model.isChecked():
            m = self.index.meta
            aw = float(m.get('c_w') or 1500.0)
            ab = float(m.get('vp_b') or 2150.0)
            hh = float(m.get('water_depth') or np.median(h['rec_wdep']))
            cuts = noise.modeCutoffs(hh, aw, ab, 0, f2)
            for n, fc in enumerate(cuts):
                ax.axvline(fc, color='w', lw=0.8, ls=':')
                ax.text(fc, c2, ' f$_%d$' % (n + 1), color='w', fontsize=8,
                        va='top')
            ax.axhline(aw, color='w', lw=0.8, ls='--')
            ax.text(f2, aw, 'alpha_w ', color='w', fontsize=8, ha='right',
                    va='bottom')
            if c1 < ab < c2:
                ax.axhline(ab, color='w', lw=0.6, ls='-.')
                ax.text(f2, ab, 'alpha_b ', color='w', fontsize=8, ha='right',
                        va='bottom')
            try:
                tf, tc = noise.parseScholteTable(
                    m.get('sch_table') or noise.SCHOLTE_TABLE_MERO)
                ok = (tf >= f1) & (tf <= f2)
                ax.plot(tf[ok], tc[ok], 'wo', ms=4, mfc='none',
                        label='c_Sch (tabela)')
            except ValueError:
                pass
            if dx > 0:
                ff = np.linspace(f1, f2, 200)
                ax.plot(ff, 2 * ff * dx, color='w', lw=1.0, ls='--',
                        label='aliasing c = 2 f dx')
                msg += ", dx = %.0f m (aliasing abaixo de c = 2 f dx)" % dx
            msg += "; h = %.0f m, alpha_b = %.0f m/s: f_n = %s Hz" % (
                hh, ab, ", ".join("%.2f" % v for v in cuts) or '-')
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8, loc='upper right', framealpha=0.5)
        return msg

    # ------------------------------------------------------------ SeaView
    def _toSeaView(self):
        if self.cur is None or not self.plot_dir:
            return
        try:
            out = writeVSG(self.index, self.cur, self.plot_dir)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "VSG", str(e))
            return
        if self.seaview:
            self.seaview(out)
