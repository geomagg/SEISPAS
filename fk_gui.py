"""SW Inversion > Filtro f-k do supergather (guiada x Scholte) and
SW Inversion > Comparar f-c (sem filtro, Scholte e guiada).

Physics of the split: the guided (acoustic) modes of the water layer have
phase velocity between the water Vp and the Vp of the sea floor (c > c_w),
and exist only above their cutoffs f_n = (n - 1/2) c_w / (2 H sqrt(1 -
c_w^2/vp_b^2)); the fundamental Scholte mode, above the first cutoff, is
slower than the water (c < c_w). In the f-k plane (k = f/c) a line f = c_b k
splits them: above it (high apparent velocity) the guided modes, below it
the Scholte wave. Below the first cutoff there is no guided mode, and the
Scholte wave with lambda >> H tends to the Rayleigh wave of the solid and can
be faster than the water: there everything goes to the Scholte side.

The supergather is one-sided (offset >= 0, lag >= 0); it is mirrored in x
and in t (it is even in both: offset is a distance, and it is the sum of the
causal and acausal sides) and zero-padded before the 2-D FFT, so that the
edges at x = 0 and t = 0 make no artefact and the far edges do not wrap
around. The split is a partition of unity: Scholte + guiada = original."""
import math
import os
import time

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QFontMetrics
from PyQt5.QtWidgets import (QWidget, QDialog, QVBoxLayout, QHBoxLayout,
                             QLabel, QLineEdit, QPushButton, QComboBox,
                             QFileDialog, QMessageBox, QCheckBox, QSpinBox,
                             QTextBrowser, QDialogButtonBox, QSizePolicy,
                             QApplication, QHeaderView)

import noise
import tomo

TITLE = 'Filtro f-k do supergather'
TITLE_CMP = 'Comparar f-c: sem filtro, Scholte e guiada'
OUT_SCH = 'supergather_scholte.cseis'
OUT_GUI = 'supergather_guiada.cseis'
PAR_FILE = 'fk_filtro.txt'
MODES = [('velocidade', 'velocidade constante: f = c k'), ('linha', 'linha desenhada')]
DEFAULTS = dict(mode='velocidade', ccut=1500.0, taper=5.0, f1=None, hw=2000.0,
                aw=1500.0, vpb=2150.0, rhob=1800.0, fplot=2.0, kplot=0.0, db=20.0, norm=True,
                fmin=0.1, fmax=1.5, cmin=150.0, cmax=3000.0, font=10)
BTN_GREEN = ('QPushButton {background: #2e7d32; '
             'color: white; padding: 6px 18px; border-radius: 4px} '
             'QPushButton:hover {background: #388e3c}')
BTN_BLUE = ('QPushButton {background: #1565c0; '
            'color: white; padding: 6px 18px; border-radius: 4px} '
            'QPushButton:hover {background: #1976d2}')

HELP = """
<h3>Filtro f-k do supergather (guiada x Scholte)</h3>
<p>Separa o supergather em duas partes pela velocidade aparente no plano f-k
(k = f/c): <b>acima</b> da linha f = c k (c alto) ficam os <b>modos guiados</b>
da lamina d'agua; <b>abaixo</b> dela, a <b>onda de Scholte</b>. A soma das duas
partes devolve o supergather original.</p>
<ul>
<li><b>Fisica.</b> Os modos guiados tem velocidade de fase entre o Vp da agua e o
Vp do fundo (c &gt; c<sub>w</sub>) e so existem acima dos cortes
f<sub>n</sub> = (n - 1/2) c<sub>w</sub> / (2 H sqrt(1 - c<sub>w</sub><sup>2</sup>/
Vp<sub>fundo</sub><sup>2</sup>)) (curvas pontilhadas: modos de Pekeris com a
lamina H e o Vp do fundo dados). Acima do primeiro corte o modo fundamental de
Scholte e mais lento que a agua, entao a reta c = c<sub>w</sub> separa os dois.
<b>Abaixo do primeiro corte</b> nao ha modo guiado e a Scholte, com lambda muito
maior que a lamina, tende a Rayleigh do solido e pode ser mais rapida que a
agua: abaixo de <i>f Scholte</i> tudo vai para o lado da Scholte (vazio =
primeiro corte calculado; 0 = sem essa regra).</li>
<li><b>Fluxo.</b> A janela mostra so o f-k: escolha a linha nele e clique no botao
verde <b>Filtrar e mostrar sismogramas</b>; outra janela mostra o supergather sem
filtro, a guiada e a Scholte lado a lado (mesma escala e zoom). Mudou a linha?
Clique no botao de novo para atualizar os sismogramas.</li>
<li><b>Linha.</b> <i>velocidade constante</i>: f = c k; um clique no f-k escolhe c
pelo ponto. <i>linha desenhada</i>: clique esquerdo poe um ponto (k, f), direito
apaga o mais proximo; entre os pontos a linha e reta no plano f-k, fora deles
segue a velocidade do ponto da ponta. <i>Transicao</i>: meia-largura do corte
em % da velocidade (tanh em ln c), para nao criar anel no tempo.</li>
<li><b>Limites.</b> Resolucao em k: 1/abertura (reta vertical tracejada). Duas
velocidades c<sub>1</sub> &lt; c<sub>2</sub> so se separam onde
f (1/c<sub>1</sub> - 1/c<sub>2</sub>) &gt; 1/abertura; com 15 km de abertura,
guiada a 2000 m/s e corte em 1500 m/s, isso pede f &gt; ~0,4 Hz. Aliasing:
k<sub>Nyquist</sub> = 1/(2 dx) (borda direita da imagem); Scholte mais lenta que
2 dx f dobra para k menores (velocidade aparente maior) e pode cair no lado
guiado. Classes de offset vazias ficam vazias nas duas saidas.</li>
<li><b>Saida</b> (botao <i>Salvar filtrados</i>), na pasta do subarranjo:
<code>supergather_scholte.cseis</code>, <code>supergather_guiada.cseis</code>
(mesmos cabecalhos do supergather) e <code>fk_filtro.txt</code> (parametros;
ao reabrir a janela eles voltam). O botao verde esta nas tres janelas (f-k,
sismogramas e Comparar f-c). A curva de referencia e a inversao leem os arquivos
salvos: ao fechar com a linha mudada, ou com filtrados mais velhos que o
supergather (nova correlacao), a janela pergunta se salva.</li>
<li><b>Comparar f-c</b> (botao azul): D(f, c) por phase-shift
(Park et al. 1998) do supergather sem filtro, da guiada e da Scholte com a linha
atual (nao precisa salvar antes), lado a lado, com a mesma banda e as mesmas
referencias. Pelo menu SW Inversion, a comparacao usa os arquivos salvos.</li>
<li><b>Fonte</b>: o campo <i>fonte</i> muda o tamanho do texto dos graficos das
tres janelas e fica gravado nas preferencias.</li>
</ul>
"""


def _f(edit, name):
    try:
        return float(edit.text().strip().replace(',', '.'))
    except ValueError:
        raise ValueError('Valor invalido em "%s": %s' % (name, edit.text()))


def _params(folder):
    par = {}
    try:
        with open(os.path.join(folder, 'parametros.txt'), encoding='utf-8') as fh:
            for ln in fh:
                k, _, v = ln.rstrip('\n').partition('\t')
                par.setdefault(k, v)
    except OSError:
        pass
    return par


def fontSize(mw):
    """ Font of the plots of these windows (noiseSettings tomo/fk/font) """
    try:
        return int(mw.noiseSettings.get('tomo', {}).get('fk', {}).get('font',
                                                                       DEFAULTS['font']))
    except (TypeError, ValueError, AttributeError):
        return DEFAULTS['font']


def _fonts(fig, fs):
    """ Titles and labels fs, ticks fs - 1, legends fs - 3 """
    for ax in fig.axes:
        ax.title.set_fontsize(fs)
        ax.xaxis.label.set_fontsize(fs)
        ax.yaxis.label.set_fontsize(fs)
        ax.tick_params(labelsize=max(fs - 1, 5))
        lg = ax.get_legend()
        if lg is not None:
            for t in lg.get_texts():
                t.set_fontsize(max(fs - 3, 5))
    if fig._suptitle is not None:
        fig._suptitle.set_fontsize(fs)


def _uiFont(win, fs):
    """ Font of the controls of a window (buttons, fields, labels): the
    plot font, kept between 9 and 16 pt so that the rows still fit """
    f = win.font()
    f.setPointSize(int(min(max(fs, 9), 16)))
    win.setFont(f)
    for b in win.findChildren(QPushButton):
        if b.styleSheet():                     # the coloured buttons: bold, 1 pt larger
            fb = QFont(f)
            fb.setBold(True)
            fb.setPointSize(f.pointSize() + 1)
            b.setFont(fb)
    for h in win.findChildren(QHeaderView):     # table headers keep their own font otherwise
        h.setFont(f)
    for e in win.findChildren(QLineEdit):
        if e.property('chars'):                # the number fields: width follows the font
            _fitField(e, f)


def numField(text, chars=7, tip=None):
    """ Line edit for a number, wide enough for `chars` digits in any font """
    e = QLineEdit(text)
    e.setProperty('chars', int(chars))
    if tip:
        e.setToolTip(tip)
    _fitField(e)
    return e


def _fitField(e, f=None):
    fm = QFontMetrics(f or e.font())
    n = int(e.property('chars') or 7)
    e.setFixedWidth(fm.horizontalAdvance('0' * (n + 1)) + 16)


def _thick(lw=2.5):
    """ Black outline under a line of width lw, to see it over the jet colours """
    from matplotlib import patheffects
    return [patheffects.Stroke(linewidth=lw + 3, foreground='k'), patheffects.Normal()]


def _tall(win, wfrac, hfrac, wmax):
    """ Size the window to a fraction of the screen, at its top """
    scr = win.screen() if hasattr(win, 'screen') else None
    scr = scr or QApplication.primaryScreen()
    if scr is None:
        return
    g = scr.availableGeometry()
    w, h = min(int(wfrac * g.width()), wmax), int(hfrac * g.height())
    win.resize(w, h)
    win.move(g.x() + (g.width() - w) // 2, g.y())


# ---------------------------------------------------------------- calculation
def readSupergather(path):
    """ dict(tr (n, ns), fs, off (n,), dx, live (n,), headers dict) """
    tr, fs, h = noise.readCseis(path)
    tr = np.asarray(tr, float)
    n = tr.shape[0]
    off = np.asarray(h['offset'], float) if 'offset' in h else np.arange(n) * 100.0 + 50.0
    fold = np.asarray(h['fold'], float) if 'fold' in h else np.ones(n)
    interp = np.asarray(h['interp'], float) if 'interp' in h else np.zeros(n)
    live = ((fold > 0) | (interp > 0)) & (np.abs(tr).max(axis=1) > 0)
    d = np.diff(np.sort(off))
    d = d[d > 1]
    dx = float(np.median(d)) if len(d) else 0.0
    return dict(tr=tr, fs=float(fs), off=off, dx=dx, live=live, headers=h)


def _grid(off, dx):
    """ Index of every trace on the regular grid of offset classes and the
    mirror kind: 'centre' (classes centred at (j + 1/2) dx, mirror whole),
    'zero' (classes at j dx, the x = 0 trace is not repeated) or None (no
    mirror). Raises ValueError for irregular offsets. """
    if dx <= 0:
        raise ValueError('Supergather com uma classe de offset so')
    r = off.min() % dx
    if min(r, dx - r) < 0.05 * dx:
        kind, base = 'zero', 0.0
    elif abs(r - 0.5 * dx) < 0.05 * dx:
        kind, base = 'centre', 0.5 * dx
    else:
        kind, base = None, off.min()
    j = (off - base) / dx
    if np.abs(j - np.round(j)).max() > 0.05 or (j < -0.5).any():
        raise ValueError('Offsets do supergather fora de uma grade regular de %g m' % dx)
    return np.round(j).astype(int), kind


def _fft_len(n):
    """ Smallest 2^a 3^b 5^c >= n """
    best = 1 << int(math.ceil(math.log2(max(n, 1))))
    a = 1
    while a < best:
        b = a
        while b < best:
            c = b
            while c < n:
                c *= 5
            best = min(best, c)
            b *= 3
        a *= 2
    return best


class FK:
    """ 2-D spectrum of a one-sided supergather, mirrored in x and t and
    zero-padded (see the module text); split(w) gives the part kept by a
    weight w(f, k) (nf, nk_full) and its complement. """

    def __init__(self, tr, dt, off, dx):
        tr = np.asarray(tr, float)
        j, kind = _grid(off, dx)
        nx = int(j.max()) + 1
        nt = tr.shape[1]
        g = np.zeros((nx, nt))
        g[j] = tr
        if kind == 'centre':
            gx = np.concatenate([g[::-1], g])
            self.x0 = nx                       # first row of the data in gx
        elif kind == 'zero':
            gx = np.concatenate([g[:0:-1], g])
            self.x0 = nx - 1
        else:
            gx, self.x0 = g, 0
        a = np.concatenate([gx[:, :0:-1], gx], axis=1)   # even in t
        self.t0 = nt - 1
        self.j, self.nx, self.nt = j, nx, nt
        self.NX = _fft_len(4 * a.shape[0])          # finer k for the display
        self.NT = _fft_len(2 * a.shape[1])
        self.F = np.fft.rfft2(a, s=(self.NX, self.NT)).T       # (nf, NX)
        self.f = np.fft.rfftfreq(self.NT, dt)
        self.k = np.fft.fftfreq(self.NX, dx)                   # cycles/m
        self.dx, self.dt = dx, dt
        self.xmax = float(off.max())

    def amplitude(self, fmax, kmax=0.0):
        """ (f (nf,), k >= 0 (nk,), |F| (nf, nk)) up to fmax and kmax
        [cycles/m] (0 = k_Nyquist) """
        sf = self.f <= fmax
        sk = (self.k >= 0) & ((self.k <= kmax) if kmax > 0 else True)
        order = np.argsort(self.k[sk])
        return self.f[sf], self.k[sk][order], np.abs(self.F[sf][:, sk][:, order])

    def split(self, w):
        """ (part with weight w, rest) on the traces of the input """
        a = np.fft.irfft2((self.F * w).T, s=(self.NX, self.NT))
        part = a[self.x0:self.x0 + self.nx, self.t0:self.t0 + self.nt][self.j]
        return part


def boundaryK(f, mode, ccut, pts):
    """ k_b(f) [cycles/m] of the split line: f / ccut, or the drawn polyline
    through the points (k, f) (straight in the f-k plane), continued beyond
    its ends at the velocity of the end point. """
    f = np.asarray(f, float)
    if mode == 'linha' and len(pts) >= 1:
        p = np.array(sorted(pts, key=lambda q: q[1]), float)
        kp, fp = p[:, 0], p[:, 1]
        kb = np.interp(f, fp, kp)
        lo, hi = f < fp[0], f > fp[-1]
        kb[lo] = f[lo] * kp[0] / fp[0]
        kb[hi] = f[hi] * kp[-1] / fp[-1]
        return kb
    return f / ccut


def scholteWeight(f, k, mode, ccut, pts, taper, f1):
    """ Weight (nf, nk) of the Scholte side: |k| > k_b(f) (slower than the
    line), tanh edge of half-width `taper` (fraction) in ln c; below f1
    (Hz, 0 = no rule) everything is Scholte (no guided mode there). """
    kb = boundaryK(f, mode, ccut, pts)[:, None]
    ak = np.abs(k)[None, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.log(ak / kb)
    s = np.where(np.isnan(s), 1.0, s)             # f = 0 and k = 0: Scholte
    w = 0.5 + 0.5 * np.tanh(s / max(taper, 1e-3))
    if f1 and f1 > 0:
        df = max(0.01, 0.05 * f1)
        g = 0.5 + 0.5 * np.tanh((np.asarray(f, float) - f1) / df)
        w = 1.0 - (1.0 - w) * g[:, None]
    return w


def guidedCutoffs(hw, aw, vpb, fmax):
    try:
        return noise.modeCutoffs(hw, aw, vpb, 0, fmax)
    except Exception:                                # noqa: BLE001
        return []


def readFilterFile(folder):
    """ The parameters of fk_filtro.txt (dict), or {} """
    out = {}
    try:
        with open(os.path.join(folder, PAR_FILE), encoding='utf-8') as fh:
            for ln in fh:
                k, _, v = ln.rstrip('\n').partition('\t')
                out[k] = v
    except OSError:
        return {}
    p = {}
    for key, name in (('ccut', 'c_corte_m_s'), ('taper', 'transicao_pct'),
                      ('hw', 'lamina_m'), ('aw', 'vp_agua_m_s'), ('vpb', 'vp_fundo_m_s'),
                      ('rhob', 'rho_fundo_kg_m3')):
        try:
            p[key] = float(out[name])
        except (KeyError, ValueError):
            pass
    try:
        p['f1'] = float(out['f_scholte_hz'])
    except (KeyError, ValueError):
        pass
    if out.get('modo') in [m for m, _ in MODES]:
        p['mode'] = out['modo']
    pts = []
    for q in out.get('linha_k_f', '').split(';'):
        try:
            kk, ff = q.split(':')
            pts.append([float(kk) / 1000.0, float(ff)])
        except ValueError:
            pass
    p['pts'] = pts
    p['supergather'] = out.get('supergather', '')
    return p


def staleFiltered(folder, base=None):
    """ '' if the saved filtered supergathers (Scholte, guided) of the folder
    are not older than the supergather (base, default supergather.cseis),
    else the warning: the f-k filter was not saved after the supergather was
    recomputed, so the next steps would read a filter of an older one """
    base = base or os.path.join(folder, 'supergather.cseis')
    if not os.path.isfile(base):
        return ''
    t0 = os.path.getmtime(base)
    old = [f for f in (OUT_SCH, OUT_GUI) if os.path.isfile(os.path.join(folder, f))
           and os.path.getmtime(os.path.join(folder, f)) < t0]
    if not old:
        return ''
    t1 = min(os.path.getmtime(os.path.join(folder, f)) for f in old)
    return ('%s %s em %s, antes do %s atual (%s): filtro de um supergather '
            'anterior.' % (' e '.join(old), 'salvo' if len(old) == 1 else 'salvos',
                           time.strftime('%d/%m %H:%M', time.localtime(t1)),
                         os.path.basename(base),
                         time.strftime('%d/%m %H:%M', time.localtime(t0))))


def _filterSig(mode, ccut, taper, f1, hw, aw, vpb, pts):
    """ What decides the filter, rounded as fk_filtro.txt writes it """
    line = tuple((round(1000 * k, 5), round(f, 4)) for k, f in sorted(pts, key=lambda q: q[1]))
    return (mode, round(ccut, 3), round(taper, 3), None if f1 is None else round(f1, 4),
            round(hw, 3), round(aw, 3), round(vpb, 3), line if mode == 'linha' else ())


# ---------------------------------------------------------------- filter window
class FKWindow(QWidget):
    """ Supergather -> f-k -> line (picked here) -> button -> guided (above)
    and Scholte (below) in SeisWindow. """

    def __init__(self, mw, path, water_depth=None):
        super().__init__(None, Qt.Window)
        self.mw = mw
        self.setAttribute(Qt.WA_DeleteOnClose)
        cfg = mw.noiseSettings.setdefault('tomo', {})
        self.p = dict(DEFAULTS, **cfg.get('fk', {}))
        self.path = os.path.abspath(path)
        self.folder = os.path.dirname(self.path)
        self.sub = os.path.basename(self.folder)
        self.pts = []                                     # [k (1/m), f]
        if water_depth:
            self.p['hw'] = float(water_depth)
        old = readFilterFile(self.folder)
        saved = None                                      # filter of the saved files
        if old and os.path.abspath(old.get('supergather') or '') == self.path:
            try:
                saved = _filterSig(old['mode'], old['ccut'], old['taper'], old.get('f1'),
                                   old['hw'], old['aw'], old['vpb'], old['pts'])
            except KeyError:
                pass
            self.pts = old.pop('pts', [])
            old.pop('supergather', None)
            self.p.update(old)
        par = _params(self.folder)
        try:
            self.p['fplot'] = min(max(self.p['fplot'], float(par['fmax_hz'])), 5.0)
        except (KeyError, ValueError):
            pass
        self.setWindowTitle('%s -- %s' % (TITLE, self.path))
        self.d = readSupergather(self.path)
        self.fk = FK(self.d['tr'], 1.0 / self.d['fs'], self.d['off'], self.d['dx'])
        self.sch = self.gui = None
        self.f1, self.f1_txt = 0.0, ''
        self.seisWin = None
        self.cmpWin = None
        self._build()
        self.refresh()
        stale = staleFiltered(self.folder, self.path)
        have = all(os.path.isfile(os.path.join(self.folder, f)) for f in (OUT_SCH, OUT_GUI))
        self._saved = saved if (have and not stale) else None
        self._msg('Escolha a linha no f-k (guiada acima, Scholte abaixo) e clique em '
                  '"Filtrar e mostrar sismogramas"; depois "Salvar filtrados".' +
                  (' Atencao: %s' % stale if stale else ''))

    def _edit(self, v, chars=7, tip=None):
        e = numField('' if v is None else ('%g' % v), chars, tip)
        e.returnPressed.connect(self.refresh)
        return e

    def _build(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                                       NavigationToolbar2QT)
        p = self.p
        lay = QVBoxLayout(self)
        r = QHBoxLayout()
        r.addWidget(QLabel('Linha:'))
        self.cb_mode = QComboBox()
        for k, label in MODES:
            self.cb_mode.addItem(label, k)
        self.cb_mode.setCurrentIndex([k for k, _ in MODES].index(p['mode'])
                                     if p['mode'] in [k for k, _ in MODES] else 0)
        self.cb_mode.currentIndexChanged.connect(lambda _=0: self.refresh())
        r.addWidget(self.cb_mode)
        self.e_c = self._edit(p['ccut'], 7, 'Velocidade da linha [m/s]: acima dela (mais '
                              'rapido) = guiada, abaixo = Scholte. Clique no f-k para escolher')
        self.e_tap = self._edit(p['taper'], 5, 'Meia-largura da transicao [% da velocidade]')
        self.e_f1 = self._edit(p['f1'], 6, 'Abaixo desta frequencia tudo vai para a Scholte '
                               '(nao ha modo guiado abaixo do primeiro corte). Vazio = primeiro '
                               'corte calculado com a lamina e o Vp do fundo; 0 = sem a regra')
        for lbl, w in (('c [m/s]', self.e_c), ('transicao [%]', self.e_tap),
                       ('f Scholte < [Hz]', self.e_f1)):
            r.addWidget(QLabel(lbl))
            r.addWidget(w)
        b = QPushButton('Limpar linha')
        b.clicked.connect(self._clearLine)
        r.addWidget(b)
        r.addSpacing(12)
        self.e_hw = self._edit(p['hw'], 7, "Lamina d'agua [m] (modos guiados de Pekeris)")
        self.e_aw = self._edit(p['aw'], 7, 'Vp da agua [m/s]')
        self.e_vpb = self._edit(p['vpb'], 7, 'Vp do fundo [m/s] (semi-espaco fluido de Pekeris)')
        for lbl, w in (("lamina [m]", self.e_hw), ('Vp agua', self.e_aw),
                       ('Vp fundo', self.e_vpb)):
            r.addWidget(QLabel(lbl))
            r.addWidget(w)
        r.addStretch(1)
        lay.addLayout(r)

        r = QHBoxLayout()
        self.e_fp = self._edit(p['fplot'], 6, 'Frequencia maxima do grafico f-k [Hz]')
        self.e_kp = self._edit(p['kplot'] or None, 6, 'Numero de onda maximo do grafico f-k '
                               '[1/km]. Vazio = Nyquist 1/(2 dx)')
        self.e_db = self._edit(p['db'], 5, 'Faixa de cores do f-k [dB]')
        for lbl, w in (('f-k ate [Hz]', self.e_fp), ('k ate [1/km]', self.e_kp),
                       ('faixa [dB]', self.e_db)):
            r.addWidget(QLabel(lbl))
            r.addWidget(w)
        self.cb_norm = QCheckBox('normalizar por frequencia')
        self.cb_norm.setChecked(bool(p['norm']))
        self.cb_norm.toggled.connect(lambda _=0: self.refresh())
        r.addWidget(self.cb_norm)
        r.addWidget(QLabel('  fonte'))
        self.sp_font = QSpinBox()
        self.sp_font.setRange(6, 28)
        self.sp_font.setValue(int(p.get('font', DEFAULTS['font'])))
        self.sp_font.setToolTip('Tamanho da fonte dos graficos (f-k, sismogramas e f-c); '
                                'fica gravado nas preferencias')
        self.sp_font.valueChanged.connect(self._setFont)
        r.addWidget(self.sp_font)
        self.l_hint = QLabel()
        self.l_hint.setStyleSheet('color: #555')
        r.addWidget(self.l_hint)
        r.addStretch(1)
        lay.addLayout(r)

        r = QHBoxLayout()
        self.b_filter = QPushButton('Filtrar e mostrar sismogramas')
        self.b_filter.setToolTip('Aplica a linha ao supergather e mostra, em outra janela, '
                                 'o sem filtro, a guiada (acima da linha) e a Scholte (abaixo)')
        self.b_filter.setStyleSheet(BTN_BLUE)
        self.b_filter.clicked.connect(self.filter)
        r.addWidget(self.b_filter)
        self.b_cmp = QPushButton('Comparar f-c')
        self.b_cmp.setToolTip('D(f, c) do sem filtro, da guiada e da Scholte com a linha '
                              'atual, lado a lado, em outra janela')
        self.b_cmp.setStyleSheet(BTN_BLUE)
        self.b_cmp.clicked.connect(self.compare)
        r.addWidget(self.b_cmp)
        r.addSpacing(16)
        for text, slot, tip in (
                ('Salvar filtrados', self.save, 'Grava %s, %s e %s com a linha atual: a curva '
                 'de referencia e a inversao leem estes arquivos' % (OUT_GUI, OUT_SCH, PAR_FILE)),
                ('Salvar PNG...', self.savePng, 'Figura do f-k'),
                ('Ajuda', self.help, None)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            if tip:
                b.setToolTip(tip)
            if slot == self.save:
                b.setStyleSheet(BTN_GREEN)
            r.addWidget(b)
        r.addStretch(1)
        lay.addLayout(r)

        self.fig = Figure(figsize=(9, 9), layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.tb = NavigationToolbar2QT(self.canvas, self)
        lay.addWidget(self.tb)
        lay.addWidget(self.canvas, 1)
        self.ax_fk = self.fig.add_subplot(111)
        self._press = None
        self.canvas.mpl_connect('button_press_event', self._pressEv)
        self.canvas.mpl_connect('button_release_event', self._releaseEv)
        self.canvas.mpl_connect('scroll_event', self._scroll)
        self.status = QLabel(' ')
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        _uiFont(self, p.get('font', DEFAULTS['font']))
        self.resize(1100, 950)
        _tall(self, 0.6, 0.94, 1300)

    # ------------------------------------------------------------ fields
    def _mode(self):
        return self.cb_mode.currentData()

    def _f1(self):
        """ (f1 used, text) """
        if self.e_f1.text().strip():
            f1 = _f(self.e_f1, 'f Scholte')
            return f1, ('f < %g Hz: tudo Scholte' % f1) if f1 > 0 else 'sem regra de f'
        cut = guidedCutoffs(self.p['hw'], self.p['aw'], self.p['vpb'], 50.0)
        if not cut:
            return 0.0, 'sem modo guiado (Vp fundo <= Vp agua): sem regra de f'
        return cut[0], 'f < %.3f Hz (1o corte): tudo Scholte' % cut[0]

    def _readFields(self, quiet=False):
        """ Fields -> self.p, self.f1; False (with a warning unless quiet) if invalid """
        try:
            p = self.p
            p['ccut'] = _f(self.e_c, 'c')
            p['taper'] = _f(self.e_tap, 'transicao')
            p['hw'], p['aw'], p['vpb'] = (_f(self.e_hw, 'lamina'), _f(self.e_aw, 'Vp agua'),
                                          _f(self.e_vpb, 'Vp fundo'))
            p['fplot'], p['db'] = _f(self.e_fp, 'f-k ate'), _f(self.e_db, 'faixa')
            p['kplot'] = _f(self.e_kp, 'k ate') if self.e_kp.text().strip() else 0.0
            if p['kplot'] < 0:
                raise ValueError('k ate deve ser >= 0 (vazio = Nyquist)')
            if p['ccut'] <= 0 or p['taper'] <= 0 or p['fplot'] <= 0 or p['db'] <= 0:
                raise ValueError('c, transicao, f-k ate e faixa devem ser > 0')
            if p['hw'] < 0 or p['aw'] <= 0 or p['vpb'] <= 0:
                raise ValueError("Lamina >= 0, Vp da agua e do fundo > 0")
            p['mode'] = self._mode()
            p['f1'] = float(self.e_f1.text().replace(',', '.')) if self.e_f1.text().strip() \
                else None
            self.f1, self.f1_txt = self._f1()
        except ValueError as e:
            if not quiet:
                QMessageBox.warning(self, TITLE, str(e))
            return False
        return True

    def _sig(self):
        p = self.p
        return _filterSig(p['mode'], p['ccut'], p['taper'], p['f1'], p['hw'], p['aw'],
                          p['vpb'], self.pts)

    def _unsaved(self):
        """ Why the saved filtered supergathers are not those of the current
        line ('' if they are) """
        if not all(os.path.isfile(os.path.join(self.folder, f)) for f in (OUT_SCH, OUT_GUI)):
            return 'Os supergathers filtrados (%s, %s) nao foram salvos.' % (OUT_SCH, OUT_GUI)
        stale = staleFiltered(self.folder, self.path)
        if stale:
            return stale
        if self._saved is None or not self._readFields(quiet=True) or self._sig() != self._saved:
            return 'A linha mudou desde o ultimo "Salvar filtrados".'
        return ''

    def refresh(self):
        """ Redraws the f-k and the line (no filtering: that is the button) """
        if not self._readFields():
            return
        p = self.p
        if p['mode'] == 'linha' and not self.pts:
            self.l_hint.setText('clique esquerdo no f-k poe ponto, direito apaga '
                                '(sem pontos: usa a velocidade c)')
        else:
            self.l_hint.setText({'linha': 'clique esquerdo no f-k poe ponto, direito apaga',
                                 'velocidade': 'clique no f-k escolhe c pelo ponto'}[p['mode']])
        if self._seisOpen():
            self._msg('Linha alterada: clique em "Filtrar e mostrar sismogramas" para '
                      'atualizar os sismogramas.')
        self._draw()

    def _seisOpen(self):
        try:
            return self.seisWin is not None and self.seisWin.isVisible()
        except RuntimeError:
            return False

    def _lineDesc(self):
        if self.p['mode'] == 'linha' and self.pts:
            return 'linha desenhada (%d pontos)' % len(self.pts)
        return 'linha f = %.0f m/s x k' % self.p['ccut']

    # ------------------------------------------------------------ filter
    def _split(self):
        """ Filters with the current line -> self.sch, self.gui, energies """
        p = self.p
        w = scholteWeight(self.fk.f, self.fk.k, p['mode'], p['ccut'], self.pts,
                          p['taper'] / 100.0, self.f1)
        self.sch = self.fk.split(w)
        self.sch[~self.d['live']] = 0.0
        self.gui = np.where(self.d['live'][:, None], self.d['tr'] - self.sch, 0.0)
        e0 = float((self.d['tr'] ** 2).sum()) or 1.0
        self.e_sch = float((self.sch ** 2).sum()) / e0
        self.e_gui = float((self.gui ** 2).sum()) / e0
        self.desc = '%s; %s' % (self._lineDesc(), self.f1_txt)

    def filter(self):
        if not self._readFields():
            return
        self._draw()
        self._split()
        if not self._seisOpen():
            self.seisWin = SeisWindow(self)
        self.seisWin.showResult()
        self.seisWin.show()
        self.seisWin.raise_()
        self.seisWin.activateWindow()
        self._msg('%s. Energia: guiada %.0f %%, Scholte %.0f %% do supergather. '
                  '"Salvar filtrados" grava %s e %s.' % (
                      self.desc, 100 * self.e_gui, 100 * self.e_sch, OUT_GUI, OUT_SCH))

    # ------------------------------------------------------------ clicks
    def _pressEv(self, ev):
        self._press = (ev.x, ev.y) if ev.inaxes is self.ax_fk else None

    def _releaseEv(self, ev):
        """ A click (press and release at the same place) picks, also with
        the zoom or pan tool of the toolbar selected: a drag zooms or pans """
        p0, self._press = self._press, None
        if p0 is None or ev.inaxes is not self.ax_fk or ev.xdata is None:
            return
        if abs(ev.x - p0[0]) > 4 or abs(ev.y - p0[1]) > 4:
            return
        self._click(ev)

    def _scroll(self, ev):
        """ Mouse wheel: zoom in / out around the cursor """
        ax = self.ax_fk
        if ev.inaxes is not ax or ev.xdata is None:
            return
        s = 1 / 1.3 if ev.button == 'up' else 1.3
        self.tb.push_current()
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        kx, fy = ev.xdata, ev.ydata
        ax.set_xlim(max(self._full[0], kx - (kx - x0) * s), min(self._full[1], kx + (x1 - kx) * s))
        ax.set_ylim(max(self._full[2], fy - (fy - y0) * s), min(self._full[3], fy + (y1 - fy) * s))
        self.canvas.draw_idle()

    def _click(self, ev):
        if ev.inaxes is not self.ax_fk or ev.xdata is None:
            return
        k, f = float(ev.xdata) / 1000.0, float(ev.ydata)
        if self._mode() == 'velocidade':
            if ev.button != 1 or k <= 0 or f <= 0:
                return
            self.e_c.setText('%.0f' % (f / k))
        elif ev.button == 1:
            if k <= 0 or f <= 0:
                return
            self.pts = [q for q in self.pts if abs(q[1] - f) > 1e-6]
            self.pts.append([k, f])
        elif ev.button == 3 and self.pts:
            xy = self.ax_fk.transData.transform(np.array([[q[0] * 1000, q[1]]
                                                          for q in self.pts]))
            self.pts.pop(int(np.argmin(np.hypot(xy[:, 0] - ev.x, xy[:, 1] - ev.y))))
        else:
            return
        self.refresh()

    def _clearLine(self):
        self.pts = []
        self.refresh()

    # ------------------------------------------------------------ plot
    def _draw(self):
        p = self.p
        ax = self.ax_fk
        f, k, A = self.fk.amplitude(p['fplot'], p['kplot'] / 1000.0)
        full = (1000 * k[0], 1000 * k[-1], 0.0, p['fplot'])
        view = None
        if getattr(self, '_full', None) == full and ax.images:
            view = (ax.get_xlim(), ax.get_ylim())     # keep the zoom while picking
        self._full = full
        ax.clear()
        if self.cb_norm.isChecked():
            A = A / np.maximum(A.max(axis=1, keepdims=True), 1e-30)
        else:
            A = A / max(A.max(), 1e-30)
        dB = 20 * np.log10(np.maximum(A, 1e-12))
        kn = 1000 * k
        ax.imshow(dB, aspect='auto', origin='lower', cmap='jet', vmin=-p['db'], vmax=0,
                  extent=[kn[0], kn[-1], f[0], f[-1]], interpolation='nearest')
        ff = np.linspace(0, p['fplot'], 300)
        kb = 1000 * boundaryK(ff, p['mode'], p['ccut'], self.pts)
        if self.f1 > 0:
            sel = ff >= self.f1
            ax.plot(kb[sel], ff[sel], 'r-', lw=3, path_effects=_thick(),
                    label='linha (guiada acima, Scholte abaixo)')
            ax.plot(kb[~sel], ff[~sel], 'r:', lw=2)
            ax.axhline(self.f1, color='r', lw=2, ls='--', path_effects=_thick(),
                       label='f < %.3g Hz: tudo Scholte' % self.f1)
        else:
            ax.plot(kb, ff, 'r-', lw=3, path_effects=_thick(),
                    label='linha (guiada acima, Scholte abaixo)')
        if p['mode'] == 'linha' and self.pts:
            q = np.array(self.pts)
            ax.plot(1000 * q[:, 0], q[:, 1], 'o', ms=10, mfc='w', mec='r', mew=2.5)
        ax.plot(1000 * ff / p['aw'], ff, 'w--', lw=1.6, label='c = %.0f (agua)' % p['aw'])
        cut = guidedCutoffs(p['hw'], p['aw'], p['vpb'], p['fplot'])
        if cut and p['hw'] > 0:
            cm, _ = noise.pekerisModes(ff, p['hw'], p['aw'], p['vpb'], 1000.0,
                                       p['rhob'], len(cut))
            for n in range(len(cut)):
                lab = 'modos guiados (Pekeris)' if n == 0 else None
                ax.plot(1000 * ff / cm[n], ff, 'w:', lw=1.8, label=lab)
        if self.fk.xmax > 0:
            ax.axvline(1000.0 / self.fk.xmax, color='0.85', ls='--', lw=1.2,
                       label='k = 1/abertura')
        if view:
            ax.set_xlim(view[0])
            ax.set_ylim(view[1])
        else:
            ax.set_xlim(full[0], full[1])
            ax.set_ylim(full[2], full[3])
            self.tb.update()                       # home = the whole f-k
        ax.set_xlabel('numero de onda k [1/km]  (Nyquist %.2f)' % (500.0 / self.fk.dx))
        ax.set_ylabel('frequencia [Hz]')
        ax.set_title('f-k do supergather %s (%s) -- %s' % (
            self.sub, 'dB por frequencia' if self.cb_norm.isChecked() else 'dB',
            self._lineDesc()), fontsize=10)
        ax.legend(loc='upper right')
        _fonts(self.fig, self.p['font'])
        self.canvas.draw_idle()

    def _setFont(self, v):
        """ New font size: redraw every window of the filter and save it
        in the preferences (template_params.json and the open project) """
        self.p['font'] = int(v)
        self._saveCfg()
        if hasattr(self.mw, '_saveParams'):
            try:
                self.mw._saveParams()
            except Exception:                        # noqa: BLE001
                pass
        _uiFont(self, v)
        self._draw()
        for w, fn in ((self.seisWin, 'showResult'), (self.cmpWin, '_draw')):
            try:
                if w is not None and w.isVisible():
                    _uiFont(w, v)
                    getattr(w, fn)()
            except RuntimeError:
                pass

    # ------------------------------------------------------------ files
    def save(self, quiet=False):
        """ Writes the filtered supergathers and fk_filtro.txt; True if saved.
        A box confirms it unless quiet """
        if not self._readFields():
            return False
        self._draw()
        self._split()
        h = self.d['headers']
        names = [d[0] for d in tomo.SUPER_HEADERS]
        heads = [{k: h[k][i] for k in names if k in h} for i in range(len(self.d['off']))]
        try:
            for name, data in ((OUT_SCH, self.sch), (OUT_GUI, self.gui)):
                noise.writeCseis(os.path.join(self.folder, name), data.astype(np.float32),
                                 self.d['fs'], heads, tomo.SUPER_HEADERS)
            rows = [('supergather', self.path), ('programa', 'SEISPAS'),
                    ('data', time.strftime('%Y-%m-%d %H:%M:%S')),
                    ('modo', self.p['mode']), ('c_corte_m_s', '%g' % self.p['ccut']),
                    ('linha_k_f', ';'.join('%.5f:%.4f' % (1000 * k, f) for k, f in
                                           sorted(self.pts, key=lambda q: q[1]))),
                    ('transicao_pct', '%g' % self.p['taper']),
                    ('f_scholte_hz', '%g' % self.f1 if self.p['f1'] is not None else ''),
                    ('f_scholte_usado_hz', '%g' % self.f1),
                    ('lamina_m', '%g' % self.p['hw']), ('vp_agua_m_s', '%g' % self.p['aw']),
                    ('vp_fundo_m_s', '%g' % self.p['vpb']),
                    ('rho_fundo_kg_m3', '%g' % self.p['rhob']),
                    ('scholte', OUT_SCH), ('guiada', OUT_GUI),
                    ('energia_scholte_pct', '%.1f' % (100 * self.e_sch)),
                    ('energia_guiada_pct', '%.1f' % (100 * self.e_gui)),
                    ('regra', 'acima da linha f = c k (c alto) = guiada; abaixo = Scholte; '
                              'abaixo de f_scholte tudo Scholte; Scholte + guiada = original')]
            with open(os.path.join(self.folder, PAR_FILE), 'w', encoding='utf-8') as fh:
                for k, v in rows:
                    fh.write('%s\t%s\n' % (k, v))
        except OSError as e:
            QMessageBox.warning(self, TITLE, str(e))
            return False
        self._saved = self._sig()
        self._saveCfg()
        if self._seisOpen():
            self.seisWin.showResult()
        self._msg('Salvos em %s: %s, %s e %s (%s). Use "Comparar f-c..." para ver D(f, c) '
                  'dos tres.' % (self.folder, OUT_GUI, OUT_SCH, PAR_FILE, self.desc))
        upd = False
        w = getattr(self.mw, '_pickWins', {}).get(self.folder)
        if w is not None:
            try:
                upd = w.reloadData()
            except RuntimeError:
                pass
        if not quiet:
            QMessageBox.information(self, TITLE, (
                'Supergathers filtrados salvos as %s em %s\n\n%s (Scholte, %.0f %% da energia)\n'
                '%s (guiada, %.0f %%)\n%s (%s)\n\nProximo passo: Curva de referencia, '
                'Calcular f-c e refazer os picks.%s' % (
                    time.strftime('%H:%M:%S'), self.folder, OUT_SCH, 100 * self.e_sch, OUT_GUI,
                    100 * self.e_gui, PAR_FILE, self.desc,
                    '\n\nA janela da Curva de referencia aberta recalculou o D(f, c) com o filtro '
                    'novo.' if upd else '')))
        return True

    def compare(self):
        """ D(f, c) of the supergather and of its two parts with the current
        line (no need to save first) """
        if not self._readFields():
            return
        self._draw()
        self._split()
        d = self.d
        parts = [('Sem filtro', d), ('Guiada (acima da linha)', dict(d, tr=self.gui)),
                 ('Scholte (abaixo da linha)', dict(d, tr=self.sch))]
        fpar = dict(mode=self.p['mode'], ccut=self.p['ccut'], pts=list(self.pts),
                    f1=self.f1, hw=self.p['hw'], aw=self.p['aw'], vpb=self.p['vpb'],
                    rhob=self.p['rhob'], desc=self.desc)
        try:
            if self.cmpWin is not None and self.cmpWin.isVisible():
                self.cmpWin.setParts(parts, fpar)
                self.cmpWin.raise_()
                self.cmpWin.activateWindow()
                return
        except RuntimeError:
            pass
        self.cmpWin = CompareWindow(self.mw, self.path, parts, fpar, fkw=self)
        self.cmpWin.show()

    def savePng(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Salvar PNG',
                                              os.path.join(self.folder, 'fk_filtro.png'),
                                              'PNG (*.png)',
                                              options=QFileDialog.DontUseNativeDialog)
        if path:
            self.fig.savefig(path, dpi=150)
            self._msg('Salvo: %s' % path)

    def help(self):
        _help(self, TITLE, HELP)

    def _msg(self, text):
        self.status.setText(text)

    def _saveCfg(self):
        cfg = self.mw.noiseSettings.setdefault('tomo', {})
        q = {k: v for k, v in self.p.items() if k in DEFAULTS}
        q['norm'] = self.cb_norm.isChecked()
        cfg['fk'] = dict(cfg.get('fk', {}), **q)

    def closeEvent(self, ev):
        why = self._unsaved()
        if why:
            r = QMessageBox.question(self, TITLE, '%s A curva de referencia e a inversao leem '
                                     'os filtrados salvos. Salvar os filtrados com a linha atual '
                                     'antes de fechar?' % why,
                                     QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if r == QMessageBox.Cancel:
                ev.ignore()
                return
            if r == QMessageBox.Save and not self.save(quiet=True):
                ev.ignore()
                return
        self._saveCfg()
        for w in (self.seisWin, self.cmpWin):
            try:
                if w is not None:
                    w.close()
            except RuntimeError:
                pass
        super().closeEvent(ev)


class SeisWindow(QWidget):
    """ The supergather without filter, its guided part (above the line)
    and its Scholte part (below), side by side, same clip and zoom. """

    def __init__(self, fkw):
        super().__init__(None, Qt.Window)
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                                       NavigationToolbar2QT)
        self.fkw = fkw
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setWindowTitle('%s -- sismogramas -- %s' % (TITLE, fkw.path))
        lay = QVBoxLayout(self)
        r = QHBoxLayout()
        self.e_clip = numField('98', 5)
        self.e_clip.setToolTip('Percentil da amplitude do supergather sem filtro usado como '
                               'escala de cinza (a mesma nos tres)')
        self.e_clip.returnPressed.connect(self.showResult)
        r.addWidget(QLabel('escala: percentil'))
        r.addWidget(self.e_clip)
        self.cb_same = QCheckBox('mesma escala nos tres')
        self.cb_same.setChecked(True)
        self.cb_same.toggled.connect(lambda _=0: self.showResult())
        r.addWidget(self.cb_same)
        b = QPushButton('Comparar f-c')
        b.setStyleSheet(BTN_BLUE)
        b.setToolTip('D(f, c) do sem filtro, da guiada e da Scholte lado a lado')
        b.clicked.connect(fkw.compare)
        r.addWidget(b)
        for text, slot in (('Salvar filtrados', fkw.save), ('Salvar PNG...', self.savePng)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            if slot == fkw.save:
                b.setStyleSheet(BTN_GREEN)
            r.addWidget(b)
        r.addStretch(1)
        lay.addLayout(r)
        self.fig = Figure(figsize=(14, 6.5), layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas, 1)
        gs = self.fig.add_gridspec(1, 3)
        self.axes = [self.fig.add_subplot(gs[i]) for i in range(3)]
        for a in self.axes[1:]:
            a.sharex(self.axes[0])
            a.sharey(self.axes[0])
        self.status = QLabel(' ')
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        _uiFont(self, fkw.p.get('font', DEFAULTS['font']))
        self.resize(1500, 780)
        _tall(self, 0.96, 0.9, 3000)

    def showResult(self):
        w = self.fkw
        if w.sch is None:
            return
        d = w.d
        try:
            pc = float(self.e_clip.text().replace(',', '.'))
            if not 0 < pc <= 100:
                raise ValueError
        except ValueError:
            pc = 98.0
            self.e_clip.setText('98')
        live = d['live']
        off, t = d['off'], np.arange(d['tr'].shape[1]) / d['fs']
        dx = d['dx']
        ext = [off.min() - dx / 2, off.max() + dx / 2, t[-1], 0]
        xm = off.max()

        def clipOf(a):
            c = np.percentile(np.abs(a[live]), pc) if live.any() else 1.0
            return c or 1.0
        c0 = clipOf(d['tr'])
        titles = ['Sem filtro', 'Guiada (acima da linha): %.0f %% da energia' % (100 * w.e_gui),
                  'Scholte (abaixo da linha): %.0f %% da energia' % (100 * w.e_sch)]
        keep = [(a.get_xlim(), a.get_ylim()) for a in self.axes] if self.axes[0].images else None
        for ax, data, ttl in zip(self.axes, (d['tr'], w.gui, w.sch), titles):
            ax.clear()
            clip = c0 if self.cb_same.isChecked() else clipOf(data)
            img = np.where(live[:, None], data, np.nan).T
            ax.imshow(img, aspect='auto', cmap='gray_r', vmin=-clip, vmax=clip, extent=ext,
                      interpolation='nearest')
            ax.plot([0, xm], [0, xm / w.p['aw']], 'c--', lw=0.8)
            ax.set_xlim(0, xm + dx / 2)
            ax.set_ylim(t[-1], 0)
            ax.set_xlabel('offset [m]')
            ax.set_title(ttl, fontsize=10)
        if keep:
            self.axes[0].set_xlim(keep[0][0])
            self.axes[0].set_ylim(keep[0][1])
        self.axes[0].set_ylabel('tempo [s]  (tracejado: x/%.0f)' % w.p['aw'])
        self.fig.suptitle('Supergather %s -- %s' % (w.sub, w.desc))
        _fonts(self.fig, w.p['font'])
        self.status.setText('Guiada + Scholte = sem filtro. Escala de cinza: %s.' % (
            'a do sem filtro nos tres' if self.cb_same.isChecked() else 'propria de cada um'))
        self.canvas.draw_idle()

    def savePng(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Salvar PNG',
                                              os.path.join(self.fkw.folder,
                                                           'fk_sismogramas.png'),
                                              'PNG (*.png)',
                                              options=QFileDialog.DontUseNativeDialog)
        if path:
            self.fig.savefig(path, dpi=150)
            self.status.setText('Salvo: %s' % path)


def _help(parent, title, html):
    dlg = QDialog(parent)
    dlg.setWindowTitle(title + ' -- ajuda')
    v = QVBoxLayout(dlg)
    tb = QTextBrowser()
    tb.setHtml(html)
    v.addWidget(tb)
    bb = QDialogButtonBox(QDialogButtonBox.Close)
    bb.rejected.connect(dlg.reject)
    v.addWidget(bb)
    dlg.resize(720, 620)
    dlg.exec_()


# ---------------------------------------------------------------- f-c comparison
class CompareWindow(QWidget):
    """ D(f, c) of the supergather and of its guided and Scholte parts, side
    by side: the current filter of the f-k window (parts, fpar) or, from the
    menu, the files saved by it. """

    def __init__(self, mw, path, parts=None, fpar=None, fkw=None):
        super().__init__(None, Qt.Window)
        self.mw = mw
        self.fkw = fkw
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.folder = os.path.dirname(os.path.abspath(path))
        self.sub = os.path.basename(self.folder)
        cfg = mw.noiseSettings.setdefault('tomo', {})
        self.p = dict(DEFAULTS, **cfg.get('fk', {}))
        par = _params(self.folder)
        try:
            self.p['fmin'] = max(self.p['fmin'], float(par['fmin_hz']))
            self.p['fmax'] = min(self.p['fmax'], float(par['fmax_hz']))
            if self.p['fmin'] >= self.p['fmax']:
                self.p['fmin'], self.p['fmax'] = float(par['fmin_hz']), float(par['fmax_hz'])
        except (KeyError, ValueError):
            pass
        self.missing = []
        self.stale = ''
        if parts is None:
            parts, fpar = self._readFiles(path)
            self.stale = staleFiltered(self.folder)
        self.setWindowTitle('%s -- %s' % (TITLE_CMP, self.folder))
        self.fc = []
        self._build()
        self.setParts(parts, fpar)

    def _readFiles(self, path):
        base = os.path.join(self.folder, 'supergather.cseis')
        files = [('Sem filtro', base if os.path.isfile(base) else os.path.abspath(path)),
                 ('Guiada (acima da linha)', os.path.join(self.folder, OUT_GUI)),
                 ('Scholte (abaixo da linha)', os.path.join(self.folder, OUT_SCH))]
        parts = [(lbl, readSupergather(f)) for lbl, f in files if os.path.isfile(f)]
        self.missing = [os.path.basename(f) for _, f in files if not os.path.isfile(f)]
        if not parts:
            raise ValueError('Nenhum supergather em %s' % self.folder)
        fpar = readFilterFile(self.folder)
        if fpar:
            fpar['desc'] = 'filtro salvo em %s' % PAR_FILE
        return parts, fpar

    def setParts(self, parts, fpar):
        self.data = parts
        self.fpar = fpar or {}
        for k in ('hw', 'aw', 'vpb', 'rhob'):
            if k in self.fpar:
                self.p[k] = self.fpar[k]
        if len(self.axes) != len(parts):
            self.fig.clear()
            gs = self.fig.add_gridspec(1, len(parts))
            self.axes = [self.fig.add_subplot(gs[i]) for i in range(len(parts))]
            for a in self.axes[1:]:
                a.sharex(self.axes[0])
                a.sharey(self.axes[0])
        self.compute()

    def _edit(self, v, chars=7):
        e = numField('' if v is None else ('%g' % v), chars)
        e.returnPressed.connect(self.compute)
        return e

    def _build(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                                       NavigationToolbar2QT)
        p = self.p
        lay = QVBoxLayout(self)
        r = QHBoxLayout()
        self.e_fmin, self.e_fmax = self._edit(p['fmin']), self._edit(p['fmax'])
        self.e_cmin, self.e_cmax = self._edit(p['cmin']), self._edit(p['cmax'])
        self.e_dmin, self.e_dmax = self._edit(0.0), self._edit(None)
        self.e_dmax.setToolTip('vazio = todos os offsets')
        for lbl, w in (('f [Hz]', self.e_fmin), ('a', self.e_fmax),
                       ('  c [m/s]', self.e_cmin), ('a', self.e_cmax),
                       ('  offset [m]', self.e_dmin), ('a', self.e_dmax)):
            r.addWidget(QLabel(lbl))
            r.addWidget(w)
        for text, slot in (('Calcular f-c', self.compute), ('Salvar PNG...', self.savePng),
                           ('Ajuda', lambda: _help(self, TITLE_CMP, HELP))):
            b = QPushButton(text)
            b.clicked.connect(slot)
            r.addWidget(b)
        if self.fkw is not None:
            b = QPushButton('Salvar filtrados')
            b.setStyleSheet(BTN_GREEN)
            b.setToolTip('Grava %s, %s e %s com a linha atual do Filtro f-k: a curva de '
                         'referencia e a inversao leem estes arquivos' % (OUT_GUI, OUT_SCH,
                                                                          PAR_FILE))
            b.clicked.connect(self.fkw.save)
            r.addWidget(b)
        r.addStretch(1)
        lay.addLayout(r)
        self.fig = Figure(figsize=(14, 5.5), layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas, 1)
        self.axes = []
        self.status = QLabel(' ')
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        _uiFont(self, fontSize(self.mw))
        self.resize(1550, 720)
        _tall(self, 0.96, 0.85, 3000)

    def compute(self):
        try:
            fmin, fmax = _f(self.e_fmin, 'fmin'), _f(self.e_fmax, 'fmax')
            cmin, cmax = _f(self.e_cmin, 'cmin'), _f(self.e_cmax, 'cmax')
            dmin = _f(self.e_dmin, 'offset min') if self.e_dmin.text().strip() else 0.0
            dmax = _f(self.e_dmax, 'offset max') if self.e_dmax.text().strip() else 1e30
            if not (0 < fmin < fmax and 0 < cmin < cmax):
                raise ValueError('Use 0 < fmin < fmax e 0 < cmin < cmax')
            fc = []
            for label, d in self.data:
                sel = d['live'] & (d['off'] >= dmin) & (d['off'] <= dmax)
                if sel.sum() < 2:
                    raise ValueError('%s: menos de 2 tracos vivos na faixa de offset' % label)
                fq, cv, D = noise.dispersionImage(d['tr'][sel], d['fs'], 0.0, d['off'][sel],
                                                  'causal', fmin, min(fmax, 0.5 * d['fs']),
                                                  cmin, cmax, nc=300)
                fc.append((label, fq, cv, D, float(d['off'][sel].max()), d['dx'],
                           int(sel.sum())))
            self.fc = fc
            self.p.update(fmin=fmin, fmax=fmax, cmin=cmin, cmax=cmax)
            cfg = self.mw.noiseSettings.setdefault('tomo', {})
            cfg['fk'] = dict(cfg.get('fk', {}), fmin=fmin, fmax=fmax, cmin=cmin, cmax=cmax)
        except ValueError as e:
            QMessageBox.warning(self, TITLE_CMP, str(e))
            return
        self._draw()

    def _draw(self):
        p = self.p
        fs = fontSize(self.mw)
        for ax, (label, fq, cv, D, xmax, dx, ntr) in zip(self.axes, self.fc):
            ax.clear()
            ax.imshow(D, aspect='auto', origin='lower', cmap='jet', vmin=0, vmax=1,
                      extent=[fq[0], fq[-1], cv[0], cv[-1]])
            fl = np.linspace(fq[0], fq[-1], 200)
            if dx > 0:
                ax.plot(fl, 2 * dx * fl, 'w--', lw=0.9, label='lambda = 2 dx')
            ax.plot(fl, xmax * fl, 'w:', lw=1.1, label='lambda = abertura')
            ax.axhline(p['aw'], color='w', lw=0.8, ls='-.', label='c agua')
            cut = guidedCutoffs(p['hw'], p['aw'], p['vpb'], fq[-1])
            if cut and p['hw'] > 0:
                cm, _ = noise.pekerisModes(fl, p['hw'], p['aw'], p['vpb'], 1000.0, p['rhob'],
                                           len(cut))
                for n in range(len(cut)):
                    ax.plot(fl, cm[n], color='0.9', ls=(0, (1, 2)), lw=1.1,
                            label='Pekeris' if n == 0 else None)
            if self.fpar and label != 'Sem filtro':
                kb = boundaryK(fl, self.fpar.get('mode', 'velocidade'),
                               self.fpar.get('ccut', p['ccut']), self.fpar.get('pts', []))
                with np.errstate(divide='ignore', invalid='ignore'):
                    cb = fl / kb
                f1 = self.fpar.get('f1')
                if f1 is None:
                    c0 = guidedCutoffs(p['hw'], p['aw'], p['vpb'], 50.0)
                    f1 = c0[0] if c0 else 0.0
                cb = np.where(fl >= f1, cb, np.nan)
                ax.plot(fl, cb, 'm-', lw=1.4, label='linha do filtro')
            ax.set_xlim(fq[0], fq[-1])
            ax.set_ylim(cv[0], cv[-1])
            ax.set_xlabel('frequencia [Hz]')
            ax.set_title('%s -- %d tracos' % (label, ntr))
            ax.legend(loc='upper right')
        if self.axes:
            self.axes[0].set_ylabel('velocidade de fase [m/s]')
        desc = self.fpar.get('desc', '') if self.fpar else ''
        self.fig.suptitle('D(f, c) do supergather %s%s' % (self.sub,
                          ('  --  ' + desc) if desc else ''))
        _fonts(self.fig, fs)
        if self.missing:
            self.status.setText('Sem %s: abra o Filtro f-k, escolha a linha e salve os '
                                'filtrados.' % ', '.join(self.missing))
        elif self.stale:
            self.status.setText("<font color='#c00000'>%s Abra o Filtro f-k e clique em "
                                "\"Salvar filtrados\".</font>" % self.stale)
        else:
            self.status.setText('Mesma banda, offsets e normalizacao (so fase, por frequencia) '
                                'nos tres. Pique o modo fundamental na janela de inversao.')
        self.canvas.draw_idle()

    def savePng(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Salvar PNG',
                                              os.path.join(self.folder, 'fc_comparacao.png'),
                                              'PNG (*.png)',
                                              options=QFileDialog.DontUseNativeDialog)
        if path:
            self.fig.savefig(path, dpi=150)
            self.status.setText('Salvo: %s' % path)
