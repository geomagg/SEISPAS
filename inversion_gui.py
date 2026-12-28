"""SW Inversion, two steps of the 1D reference model of a subarray:

1. Curva de dispersao de referencia (PickWindow): the supergather (without
   filter, or the Scholte / guided part of the f-k filter), an optional mute
   of the early arrivals, the dispersion image D(f, c) (noise.dispersionImage,
   Park et al. 1998) and the picks of the fundamental Scholte mode ->
   TOMO/<subarray>/curva_referencia.txt (+ curva_referencia_fc.npz, the image).
2. Inversao 1D da curva de referencia (InversionWindow): that curve inverted
   for Vs per layer (scholte.py; Vp, density and thicknesses fixed) ->
   TOMO/<subarray>/inversao_vs.csv, the same file the SeaView 'SW Inversion'
   writes and reads (both programs read each other's).

Physics of the mute: in the supergather the guided modes of the water layer
travel with phase velocity above the water Vp and arrive early; the Scholte
wave, slower, comes after them. Muting above (before) a line drawn between
the two keeps the Scholte wave and cleans its f-c ridge (only partly: the
group velocity of the guided modes is also below the water Vp)."""
import math
import os
import re
import threading
import time

import numpy as np
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (QWidget, QDialog, QVBoxLayout, QHBoxLayout,
                             QGridLayout, QLabel, QLineEdit, QPushButton,
                             QComboBox, QTableWidget, QTableWidgetItem,
                             QHeaderView, QFileDialog, QMessageBox,
                             QCheckBox, QSplitter, QTextBrowser, QSpinBox,
                             QDialogButtonBox, QSizePolicy)

import noise
import scholte
import fk_gui

TITLE = 'Inversao 1D da curva de referencia'
TITLE_PICK = 'Curva de dispersao de referencia'
CURVE_FILE = 'curva_referencia.txt'
CURVE_IMG = 'curva_referencia_fc.npz'
CSV_FILE = 'inversao_vs.csv'
MUTE_MODES = [('nenhuma', 'sem mutagem'), ('linha', 'linha desenhada'),
              ('velocidade', 'velocidade: t < x/v + folga')]
VARIANTS = [('scholte', 'Scholte (filtro f-k)', fk_gui.OUT_SCH),
            ('sem', 'sem filtro', 'supergather.cseis'),
            ('guiada', 'guiada (filtro f-k)', fk_gui.OUT_GUI)]
COLS = ['Camada', 'Topo [m]', 'Espessura [m]', 'Vp [m/s]', 'rho [kg/m3]',
        'Vs inicial [m/s]', 'Vs invertido [m/s]']
DEFAULTS = dict(fmin=0.1, fmax=2.5, cmin=150.0, cmax=3000.0, dmin=0.0, dmax=0.0,
                mute=True, mute_mode='nenhuma', vcut=1500.0, pad=2.0, edge=1.0, snap=True,
                hw=2000.0, aw=1500.0, rw=1030.0,
                n=12, vp=1700.0, rho=1800.0, iters=15, alpha=0.1, vsmin=30.0,
                vsmax=4000.0)

HELP_PICK = """
<h3>Curva de dispersao de referencia (pick no D(f, c))</h3>
<p>Mede a curva de dispersao do modo fundamental da onda de Scholte no
supergather de um subarranjo. A curva salva (<code>curva_referencia.txt</code>)
e a entrada da <b>Inversao 1D da curva de referencia</b>.</p>
<ol>
<li><b>Supergather</b>: <i>Scholte (filtro f-k)</i> e a parte abaixo da linha do
<b>Filtro f-k do supergather</b> (sem os modos guiados); <i>sem filtro</i> e o
original; <i>guiada</i>, a parte acima da linha (para conferir).</li>
<li><b>Mutagem</b> (opcional), no painel da esquerda: tudo <b>acima</b> (tempos
menores) e zerado, com transicao suave de meia-largura <i>borda</i>.
<ul><li><i>linha desenhada</i>: clique esquerdo poe um ponto, direito apaga o mais
proximo.</li>
<li><i>velocidade</i>: fica t &gt; x/v + folga, o que viaja mais devagar que v; um
clique no supergather escolhe v pelo ponto.</li></ul>
A energia chega com a velocidade de <b>grupo</b>, e a das guiadas tambem e menor
que a da agua (c U ~ c<sub>w</sub><sup>2</sup>): a mutagem separa so em parte; a
separacao principal e pela velocidade de fase (filtro f-k ou o proprio D(f, c)).</li>
<li><b>D(f, c)</b>: imagem phase-shift (Park et al. 1998), so a fase, normalizada
por frequencia. <b>Clique esquerdo = pick</b> (com <i>ajustar ao maximo</i>, o
pick vai para o maximo da coluna dentro de +/-8 %), direito apaga. Um clique sem
arrastar pica mesmo com a lupa ou a mao da barra ativas; a roda do mouse da zoom
no cursor, e o zoom fica enquanto voce pica. Referencias: <i>lambda = 2 dx</i>
(abaixo dela ha aliasing espacial), <i>lambda = abertura</i> (acima dela o arranjo
e curto demais para separar velocidades), a velocidade da agua, os modos guiados
de Pekeris e a linha do filtro f-k.</li>
<li>Uma linha vermelha avisa quando os picks na tela vieram de um D(f, c) anterior
ao supergather atual (curva antiga ou filtro salvo de novo): limpe e repique.
<b>Salvar curva</b> confirma numa caixa (picks, banda, hora) e atualiza a janela
Inversao 1D aberta.</li>
<li><b>Salvar curva</b> grava <code>curva_referencia.txt</code> (picks, supergather
usado, banda e mutagem) e a imagem D(f, c) (<code>curva_referencia_fc.npz</code>,
fundo do grafico da inversao). <b>Inversao 1D</b> salva a curva e abre a inversao.</li>
</ol>
<p>A banda de frequencia comeca na da correlacao (<code>parametros.txt</code>):
fora dela a imagem nao tem sinal.</p>
"""

HELP = """
<h3>Inversao 1D da curva de referencia</h3>
<p>Inverte a curva de dispersao de referencia (picks do modo fundamental de
Scholte, <code>curva_referencia.txt</code>) para Vs por camada. Vp, densidade e
espessuras ficam fixos. O resultado (<code>inversao_vs.csv</code>, botao verde
<b>Salvar Vs(z)</b>, que confirma numa caixa) e o modelo 1D de referencia da
tomografia; o arquivo e o mesmo do SeaView, e os dois programas leem um o do
outro. Ao fechar com uma inversao nao salva, a janela pergunta.</p>
<ol>
<li><b>Curva</b>: lida da pasta do subarranjo ao abrir (ou com <i>Recarregar
curva</i>); os picks sao editados na janela <i>Curva de dispersao de
referencia</i>. O fundo do grafico e a imagem D(f, c) salva com a curva.</li>
<li><b>Modelo inicial</b>: camadas mais finas no topo (a primeira ~ lambda min/4),
crescendo ate a prof. max (padrao lambda max/3: abaixo disso os picks quase nao
enxergam); Vs inicial ~ c/0,9 na profundidade lambda/2,5; Vp linear do fundo do
mar ate o <i>Vp na base</i>. Vazio = automatico: o teto Vs &lt; Vp/1,2 fica em pelo
menos 2 x o pick mais rapido, porque o pick mais longo enxerga ate ~lambda/2,5,
onde o Vs e bem maior que o c dele. A tabela pode ser editada.</li>
<li><b>Inverter</b>: Gauss-Newton amortecido (Levenberg-Marquardt) em ln Vs,
minimizando o erro relativo dos picks mais <i>suavizacao</i> x a rugosidade do
perfil. Vs fica entre Vs min e min(Vs max, Vp/1,2); se alguma camada terminar
presa nesse teto, a janela avisa (o Vp fixo esta limitando o ajuste).</li>
</ol>
<p><b>Fisica.</b> A lamina d'agua entra no problema direto: com lambda muito
maior que a lamina, o modo fundamental tende a Rayleigh do solido e pode ser
mais rapido que a agua; o limite superior de um modo aprisionado e o Vs do
semi-espaco, nao o Vp da agua. Por isso o semi-espaco precisa de Vs maior que o
pick mais rapido (e Vp &gt; 1,2 Vs). Com poucos picks o problema nao e unico:
a suavizacao escolhe o perfil mais liso compativel com eles.</p>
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


def _bandFromParams(p, folder):
    """ Clip the f band of p to the band of the correlation (parametros.txt) """
    par = _params(folder)
    try:
        p['fmin'] = max(p['fmin'], float(par['fmin_hz']))
        p['fmax'] = min(p['fmax'], float(par['fmax_hz']))
        if p['fmin'] >= p['fmax']:
            p['fmin'], p['fmax'] = float(par['fmin_hz']), float(par['fmax_hz'])
    except (KeyError, ValueError):
        pass


def subarrayXY(params_path):
    """ (x, y) arrays of the nodes of the subarray named in parametros.txt
    (columns 3-4 of its subarray file), or None. """
    par = {}
    try:
        with open(params_path, encoding='utf-8') as fh:
            for ln in fh:
                k, _, v = ln.rstrip('\n').partition('\t')
                par.setdefault(k, v)
        name, path = par.get('subarranjo'), par.get('arquivo_subarranjos')
        if not name or not path or not os.path.isfile(path):
            return None
        xs, ys, cur = [], [], None
        with open(path, encoding='utf-8') as fh:
            for s in fh:
                t = s.rstrip('\n\r').split('\t')
                if t[0] == 'subarranjo':
                    cur = t[1] if len(t) > 1 else None
                elif cur == name and len(t) >= 4:
                    try:
                        xs.append(float(t[2]))
                        ys.append(float(t[3]))
                    except ValueError:
                        pass
        return (np.array(xs), np.array(ys)) if xs else None
    except OSError:
        return None


# ---------------------------------------------------------------- curve file
def writeCurve(folder, picks, meta, fc=None):
    """ curva_referencia.txt: '# key<TAB>value' lines, then f_hz c_m_s;
    fc = (f, c, D) -> curva_referencia_fc.npz (float32) """
    path = os.path.join(folder, CURVE_FILE)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('# curva de dispersao de referencia: modo fundamental de Scholte (SEISPAS)\n')
        for k, v in meta:
            fh.write('# %s\t%s\n' % (k, v))
        fh.write('f_hz\tc_m_s\n')
        for f, c in sorted(picks):
            fh.write('%.5f\t%.2f\n' % (f, c))
    if fc is not None:
        f, c, D = fc
        np.savez_compressed(os.path.join(folder, CURVE_IMG), f=np.asarray(f, np.float32),
                            c=np.asarray(c, np.float32), D=np.asarray(D, np.float32))
    return path


def readCurve(folder):
    """ (picks [[f, c]], meta dict) of curva_referencia.txt, or (None, {}) """
    path = os.path.join(folder, CURVE_FILE)
    if not os.path.isfile(path):
        return None, {}
    picks, meta = [], {}
    with open(path, encoding='utf-8') as fh:
        for ln in fh:
            s = ln.rstrip('\n')
            if s.startswith('#'):
                k, _, v = s[1:].strip().partition('\t')
                if v or k in ('mutagem_x_t',):
                    meta[k.strip()] = v
                continue
            t = s.replace(',', '.').split()
            if len(t) >= 2:
                try:
                    picks.append([float(t[0]), float(t[1])])
                except ValueError:
                    pass
    return picks, meta


def readCurveImage(folder):
    try:
        z = np.load(os.path.join(folder, CURVE_IMG))
        return z['f'].astype(float), z['c'].astype(float), z['D'].astype(float)
    except (OSError, KeyError, ValueError):
        return None


# ---------------------------------------------------------------- plot helpers
class _ClickZoom:
    """ Shared mouse handling of the plot windows: a click (press and
    release at the same place) calls on_click, also with the zoom/pan tool of
    the toolbar selected (a drag zooms or pans); the wheel zooms around the
    cursor; view() / restore() keep the zoom of an axes across redraws. """

    def __init__(self, canvas, tb, on_click):
        self.canvas, self.tb, self.on_click = canvas, tb, on_click
        self.press = None
        self.full = {}
        canvas.mpl_connect('button_press_event', self._press)
        canvas.mpl_connect('button_release_event', self._release)
        canvas.mpl_connect('scroll_event', self._scroll)

    def _press(self, ev):
        self.press = (ev.x, ev.y, ev.inaxes) if ev.inaxes is not None else None

    def _release(self, ev):
        p0, self.press = self.press, None
        if p0 is None or ev.inaxes is not p0[2] or ev.xdata is None:
            return
        if abs(ev.x - p0[0]) > 4 or abs(ev.y - p0[1]) > 4:
            return
        self.on_click(ev)

    def _scroll(self, ev):
        ax = ev.inaxes
        if ax is None or ev.xdata is None or ax not in self.full:
            return
        s = 1 / 1.3 if ev.button == 'up' else 1.3
        self.tb.push_current()
        fx0, fx1, fy0, fy1 = self.full[ax]

        def zoom(lim, c, a, b):
            lo, hi = min(a, b), max(a, b)
            n0 = min(max(c - (c - lim[0]) * s, lo), hi)
            n1 = min(max(c + (lim[1] - c) * s, lo), hi)
            return n0, n1
        ax.set_xlim(*zoom(ax.get_xlim(), ev.xdata, fx0, fx1))
        ax.set_ylim(*zoom(ax.get_ylim(), ev.ydata, fy0, fy1))
        self.canvas.draw_idle()

    def view(self, ax, full):
        """ Current (xlim, ylim) if the axes shows the same full extent as
        before (to keep the zoom), else None. Call before ax.clear(). """
        old = self.full.get(ax)
        self.full[ax] = full
        if old == full and (ax.images or ax.lines):
            return ax.get_xlim(), ax.get_ylim()
        return None

    def restore(self, ax, view):
        if view:
            ax.set_xlim(view[0])
            ax.set_ylim(view[1])
            return False
        f = self.full[ax]
        ax.set_xlim(f[0], f[1])
        ax.set_ylim(f[2], f[3])
        return True


def _rlabel(text):
    """ Form label, right-aligned against its field """
    lb = QLabel(text)
    lb.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return lb


def _fontSpin(win, mw, redraw):
    """ 'fonte' spin box shared by the tomography windows (saved in the
    preferences, noiseSettings tomo/fk/font) """
    sp = QSpinBox()
    sp.setRange(6, 28)
    sp.setValue(fk_gui.fontSize(mw))
    sp.setToolTip('Tamanho da fonte dos graficos e dos controles; fica gravado nas preferencias')

    def changed(v):
        cfg = mw.noiseSettings.setdefault('tomo', {})
        cfg['fk'] = dict(cfg.get('fk', {}), font=int(v))
        if hasattr(mw, '_saveParams'):
            try:
                mw._saveParams()
            except Exception:                        # noqa: BLE001
                pass
        fk_gui._uiFont(win, v)
        redraw()
    sp.valueChanged.connect(changed)
    return sp


# ---------------------------------------------------------------- pick window
class PickWindow(QWidget):
    """ Supergather (variant) -> mute -> D(f, c) -> picks -> curva_referencia.txt """

    def __init__(self, mw, path, water_depth=None):
        super().__init__(None, Qt.Window)
        self.mw = mw
        self.setAttribute(Qt.WA_DeleteOnClose)
        cfg = mw.noiseSettings.setdefault('tomo', {})
        self.p = dict(DEFAULTS, **cfg.get('inv', {}))
        self.folder = os.path.dirname(os.path.abspath(path))
        self.sub = os.path.basename(self.folder)
        _bandFromParams(self.p, self.folder)
        self.vars = [(k, lbl, os.path.join(self.folder, f)) for k, lbl, f in VARIANTS
                     if os.path.isfile(os.path.join(self.folder, f))]
        if not self.vars:
            raise ValueError('Nenhum supergather em %s' % self.folder)
        # water layer for the Pekeris overlay: f-k filter file, else nodes
        self.fpar = fk_gui.readFilterFile(self.folder)
        self.wl = dict(hw=self.fpar.get('hw', water_depth or self.p['hw']),
                       aw=self.fpar.get('aw', self.p['aw']),
                       vpb=self.fpar.get('vpb', fk_gui.DEFAULTS['vpb']),
                       rhob=self.fpar.get('rhob', fk_gui.DEFAULTS['rhob']))
        self.picks, self.mute = [], []
        self.fc = None
        self.dirty = False
        picks, meta = readCurve(self.folder)
        start = None
        self.picks_old = None              # (date, mtime) of the curve the picks came from
        if picks is not None:
            self.picks = picks
            cp = os.path.join(self.folder, CURVE_FILE)
            self.picks_old = (meta.get('data', ''), os.path.getmtime(cp))
            start = meta.get('tipo', '').split('\t')[0] or None
            self._metaToParams(meta)
        keys = [k for k, _, _ in self.vars]
        self.var = start if start in keys else ('scholte' if 'scholte' in keys else keys[0])
        self.setWindowTitle('%s -- %s' % (TITLE_PICK, self.folder))
        self._readData()
        self._build()
        self._computeFC()
        self._msg(('Curva lida de %s (%d picks). ' % (CURVE_FILE, len(self.picks))
                   if picks is not None else '') +
                  'Pique o modo fundamental no D(f, c) e clique em "Salvar curva" ou '
                  '"Inversao 1D".')

    def _metaToParams(self, meta):
        mo = re.match(r'f (\S+) (\S+)\tc (\S+) (\S+)\toffset (\S+) (\S+)\tborda (\S+)',
                      meta.get('fc', ''))
        if mo:
            v = [float(x) for x in mo.groups()]
            self.p.update(fmin=v[0], fmax=v[1], cmin=v[2], cmax=v[3], dmin=v[4], dmax=v[5],
                          edge=v[6])
        if meta.get('mutagem_modo') in [k for k, _ in MUTE_MODES]:
            self.p['mute_mode'] = meta['mutagem_modo']
        mo = re.match(r'(\S+) (\S+)', meta.get('mutagem_v', ''))
        if mo:
            self.p['vcut'], self.p['pad'] = float(mo.group(1)), float(mo.group(2))
        self.mute = [[float(v) for v in q.split(':')]
                     for q in meta.get('mutagem_x_t', '').split(';') if ':' in q]

    # ------------------------------------------------------------ data
    def _path(self):
        return [f for k, _, f in self.vars if k == self.var][0]

    def _readData(self):
        d = fk_gui.readSupergather(self._path())
        self.tr, self.fs, self.off = d['tr'], d['fs'], d['off']
        self.live, self.dx = d['live'], d['dx']
        self.t = np.arange(self.tr.shape[1]) / self.fs

    def _muteMode(self):
        return self.cb_mute.currentData()

    def _muteTimes(self):
        mode = self._muteMode()
        if mode == 'linha' and self.mute:
            m = np.array(sorted(self.mute))
            return np.interp(self.off, m[:, 0], m[:, 1])
        if mode == 'velocidade' and self.p['vcut'] > 0:
            return self.off / self.p['vcut'] + self.p['pad']
        return None

    def _muteDesc(self):
        mode = self._muteMode()
        if mode == 'linha' and self.mute:
            return 'mutado acima da linha desenhada (%d pontos)' % len(self.mute)
        if mode == 'velocidade':
            return 'mutado acima de t = x/%.0f + %g s' % (self.p['vcut'], self.p['pad'])
        return ''

    def _muted(self):
        tl = self._muteTimes()
        if tl is None:
            return self.tr
        edge = max(1e-3, self.p['edge'])
        w = 0.5 + 0.5 * np.tanh((self.t[None, :] - tl[:, None]) / edge)
        return self.tr * w

    # ------------------------------------------------------------ layout
    def _edit(self, v, chars=7, tip=None):
        e = fk_gui.numField('' if v is None else ('%g' % v), chars, tip)
        e.returnPressed.connect(self._computeFC)
        return e

    def _build(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                                       NavigationToolbar2QT)
        p = self.p
        lay = QVBoxLayout(self)
        r = QHBoxLayout()
        r.addWidget(QLabel('Supergather:'))
        self.cb_var = QComboBox()
        for k, lbl, _ in self.vars:
            self.cb_var.addItem(lbl, k)
        self.cb_var.setCurrentIndex([k for k, _, _ in self.vars].index(self.var))
        self.cb_var.setToolTip('Scholte = parte abaixo da linha do Filtro f-k (sem os modos '
                               'guiados); sem filtro = original')
        self.cb_var.currentIndexChanged.connect(self._varChanged)
        r.addWidget(self.cb_var)
        self.e_fmin, self.e_fmax = self._edit(p['fmin']), self._edit(p['fmax'])
        self.e_cmin, self.e_cmax = self._edit(p['cmin']), self._edit(p['cmax'])
        self.e_dmin = self._edit(p['dmin'], tip='Offset minimo usado no f-c [m]')
        self.e_dmax = self._edit(p['dmax'] or None,
                                 tip='Offset maximo usado no f-c [m] (vazio = todos)')
        for lbl, w in (('  f [Hz]', self.e_fmin), ('a', self.e_fmax),
                       ('  c [m/s]', self.e_cmin), ('a', self.e_cmax),
                       ('  offset [m]', self.e_dmin), ('a', self.e_dmax)):
            r.addWidget(QLabel(lbl))
            r.addWidget(w)
        b = QPushButton('Calcular f-c')
        b.setToolTip('Recalcula D(f, c) com a banda, os offsets e a mutagem atuais')
        b.clicked.connect(lambda: self._computeFC())
        r.addWidget(b)
        r.addStretch(1)
        lay.addLayout(r)

        r = QHBoxLayout()
        r.addWidget(QLabel('Mutagem:'))
        self.cb_mute = QComboBox()
        for k, label in MUTE_MODES:
            self.cb_mute.addItem(label, k)
        keys = [k for k, _ in MUTE_MODES]
        self.cb_mute.setCurrentIndex(keys.index(p['mute_mode']) if p['mute_mode'] in keys else 0)
        self.cb_mute.setToolTip('Zera o supergather acima (antes) da linha desenhada ou de '
                                't = x/v + folga: fica o que e mais lento que v (a Scholte)')
        self.cb_mute.currentIndexChanged.connect(lambda _=0: self._computeFC())
        r.addWidget(self.cb_mute)
        self.e_vcut = self._edit(p['vcut'], 7, 'Velocidade de corte [m/s]: fica t > x/v + folga. '
                                 'Clique no supergather (modo velocidade) para escolher pelo ponto')
        self.e_pad = self._edit(p['pad'], 6, 'Folga [s] somada a x/v')
        self.e_edge = self._edit(p['edge'], 6, 'Meia-largura da transicao da mutagem [s]')
        for lbl, w in (('v [m/s]', self.e_vcut), ('folga [s]', self.e_pad),
                       ('borda [s]', self.e_edge)):
            r.addWidget(QLabel(lbl))
            r.addWidget(w)
        b = QPushButton('Limpar linha')
        b.clicked.connect(self._clearMute)
        r.addWidget(b)
        self.l_mute = QLabel()
        self.l_mute.setStyleSheet('color: #555')
        r.addWidget(self.l_mute)
        r.addStretch(1)
        lay.addLayout(r)

        r = QHBoxLayout()
        b = QPushButton('Salvar curva')
        b.setStyleSheet(fk_gui.BTN_GREEN)
        b.setToolTip('Grava %s (picks, supergather, banda e mutagem) e a imagem D(f, c)'
                     % CURVE_FILE)
        b.clicked.connect(self.saveCurve)
        r.addWidget(b)
        b = QPushButton('Inversao 1D')
        b.setStyleSheet(fk_gui.BTN_BLUE)
        b.setToolTip('Salva a curva e abre a Inversao 1D da curva de referencia')
        b.clicked.connect(self.invert)
        r.addWidget(b)
        r.addSpacing(16)
        self.cb_snap = QCheckBox('pick ajustado ao maximo')
        self.cb_snap.setChecked(bool(p['snap']))
        r.addWidget(self.cb_snap)
        for text, slot in (('Limpar picks', self._clearPicks), ('Salvar PNG...', self.savePng),
                           ('Ajuda', lambda: fk_gui._help(self, TITLE_PICK, HELP_PICK))):
            b = QPushButton(text)
            b.clicked.connect(slot)
            r.addWidget(b)
        r.addWidget(QLabel('  fonte'))
        r.addWidget(_fontSpin(self, self.mw, self._draw))
        r.addStretch(1)
        lay.addLayout(r)

        self.l_stale = QLabel()
        self.l_stale.setWordWrap(True)
        self.l_stale.setStyleSheet('color: #c00000; font-weight: bold')
        lay.addWidget(self.l_stale)
        self._checkStale()

        self.fig = Figure(figsize=(14, 7), layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.tb = NavigationToolbar2QT(self.canvas, self)
        lay.addWidget(self.tb)
        lay.addWidget(self.canvas, 1)
        gs = self.fig.add_gridspec(1, 2, width_ratios=[1.0, 1.6])
        self.ax_sg = self.fig.add_subplot(gs[0])
        self.ax_fc = self.fig.add_subplot(gs[1])
        self.cz = _ClickZoom(self.canvas, self.tb, self._click)
        self.status = QLabel(' ')
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        fk_gui._uiFont(self, fk_gui.fontSize(self.mw))
        self.resize(1500, 900)
        fk_gui._tall(self, 0.96, 0.92, 3000)

    def _checkStale(self):
        """ Red line when the f-k filtered supergather in use is older than the
        supergather (the filter was not saved after a new correlation) """
        txt = fk_gui.staleFiltered(self.folder) if self.var in ('scholte', 'guiada') else ''
        if txt:
            txt = 'Atencao: %s Refaca o Filtro f-k e clique em "Salvar filtrados" antes de ' \
                  'picar.' % txt
        elif hasattr(self, 'picks_old') and self._oldPicks():
            txt = 'Atencao: %s' % self._oldPicks()
        self.l_stale.setText(txt)
        self.l_stale.setVisible(bool(txt))

    def _varChanged(self, _=0):
        self.var = self.cb_var.currentData()
        try:
            self._readData()
        except Exception as e:                       # noqa: BLE001
            QMessageBox.warning(self, TITLE_PICK, str(e))
            return
        self._checkStale()
        self.dirty = True
        self._computeFC()

    # ------------------------------------------------------------ f-c
    def _computeFC(self):
        try:
            fmin, fmax = _f(self.e_fmin, 'fmin'), _f(self.e_fmax, 'fmax')
            cmin, cmax = _f(self.e_cmin, 'cmin'), _f(self.e_cmax, 'cmax')
            dmin = _f(self.e_dmin, 'offset min') if self.e_dmin.text().strip() else 0.0
            dmax = _f(self.e_dmax, 'offset max') if self.e_dmax.text().strip() else 1e30
            self.p['edge'] = _f(self.e_edge, 'borda')
            self.p['vcut'] = _f(self.e_vcut, 'v de corte')
            self.p['pad'] = _f(self.e_pad, 'folga')
            if self.p['vcut'] <= 0:
                raise ValueError('A velocidade de corte deve ser > 0')
            if not (0 < fmin < fmax and 0 < cmin < cmax):
                raise ValueError('Use 0 < fmin < fmax e 0 < cmin < cmax')
            sel = self.live & (self.off >= dmin) & (self.off <= dmax)
            if sel.sum() < 2:
                raise ValueError('Menos de 2 tracos vivos na faixa de offset')
            fmax = min(fmax, 0.5 * self.fs)
            self.fc = noise.dispersionImage(self._muted()[sel], self.fs, 0.0,
                                            self.off[sel], 'causal', fmin, fmax,
                                            cmin, cmax, nc=300)
            self.fc_xmax = float(self.off[sel].max())
            self.fc_ntr = int(sel.sum())
            self.p.update(fmin=fmin, fmax=fmax, cmin=cmin, cmax=cmax,
                          dmin=dmin, dmax=0.0 if dmax >= 1e30 else dmax,
                          mute_mode=self._muteMode())
        except ValueError as e:
            QMessageBox.warning(self, TITLE_PICK, str(e))
        self._draw()

    def _snap(self, f, c):
        fq, cv, D = self.fc
        j = int(np.argmin(np.abs(fq - f)))
        sel = np.flatnonzero(np.abs(cv - c) <= 0.08 * c)
        if len(sel) == 0:
            return f, c
        i = sel[int(np.argmax(D[sel, j]))]
        return float(fq[j]), float(cv[i])

    def _click(self, ev):
        if ev.inaxes is self.ax_sg:
            mode = self._muteMode()
            if mode == 'velocidade':
                x, t = float(ev.xdata), float(ev.ydata) - self.p['pad']
                if ev.button != 1 or x <= 0 or t <= 0:
                    return
                self.e_vcut.setText('%.0f' % (x / t))
            else:
                if mode == 'nenhuma':
                    self.cb_mute.blockSignals(True)
                    self.cb_mute.setCurrentIndex(1)
                    self.cb_mute.blockSignals(False)
                if ev.button == 1:
                    self.mute.append([float(ev.xdata), float(ev.ydata)])
                elif ev.button == 3 and self.mute:
                    self.mute.pop(self._nearest(self.ax_sg, self.mute, ev))
                else:
                    return
            self.dirty = True
            self._computeFC()
        elif ev.inaxes is self.ax_fc and self.fc is not None:
            if ev.button == 1:
                f, c = float(ev.xdata), float(ev.ydata)
                if self.cb_snap.isChecked():
                    f, c = self._snap(f, c)
                self.picks = [q for q in self.picks if abs(q[0] - f) > 1e-9]
                self.picks.append([f, c])
                self.picks.sort()
            elif ev.button == 3 and self.picks:
                self.picks.pop(self._nearest(self.ax_fc, self.picks, ev))
            else:
                return
            self.dirty = True
            self._picksEdited()
            self._draw()

    @staticmethod
    def _nearest(ax, pts, ev):
        xy = ax.transData.transform(np.asarray(pts, float))
        return int(np.argmin(np.hypot(xy[:, 0] - ev.x, xy[:, 1] - ev.y)))

    def _clearMute(self):
        self.mute = []
        self.dirty = True
        self._computeFC()

    def _clearPicks(self):
        self.picks = []
        self.dirty = True
        self._picksEdited()
        self._draw()

    def _picksEdited(self):
        if self.picks_old is not None:
            self.picks_old = None
            self._checkStale()

    def _oldPicks(self):
        """ '' or the warning: the picks were loaded from a curve saved before
        the supergather in use (picked on a previous D(f, c)) and not edited """
        if self.picks_old is None or not self.picks:
            return ''
        try:
            t_sg = os.path.getmtime(self._path())
        except OSError:
            return ''
        if self.picks_old[1] >= t_sg:
            return ''
        return ('os %d picks%s foram feitos num D(f, c) anterior ao supergather atual (%s). '
                'Limpe os picks e repique.' % (
                    len(self.picks), (' (curva de %s)' % self.picks_old[0])
                    if self.picks_old[0] else '',
                    time.strftime('%d/%m %H:%M', time.localtime(t_sg))))

    # ------------------------------------------------------------ plots
    def _draw(self):
        fs = fk_gui.fontSize(self.mw)
        ax = self.ax_sg
        xm = self.off.max()
        full = (0.0, xm + self.dx / 2, float(self.t[-1]), 0.0)
        view = self.cz.view(ax, full)
        ax.clear()
        d = self._muted()
        live = self.live
        if live.any():
            clip = np.percentile(np.abs(d[live]), 98) or 1.0
            ext = [self.off[0] - self.dx / 2, self.off[-1] + self.dx / 2, self.t[-1], 0]
            img = np.where(live[:, None], d, np.nan).T
            ax.imshow(img, aspect='auto', cmap='gray_r', vmin=-clip, vmax=clip,
                      extent=ext, interpolation='nearest')
        ax.plot([0, xm], [0, xm / 1500.0], 'c--', lw=1.2, label='x/1500')
        mode = self._muteMode()
        if mode == 'linha' and self.mute:
            m = np.array(sorted(self.mute))
            xs = np.r_[0, m[:, 0], xm]
            ts = np.interp(xs, m[:, 0], m[:, 1])
            ax.plot(xs, ts, 'r-', lw=2.5, path_effects=fk_gui._thick(), label='mutagem')
            ax.plot(m[:, 0], m[:, 1], 'o', ms=9, mfc='w', mec='r', mew=2)
        elif mode == 'velocidade':
            ax.plot([0, xm], [self.p['pad'], xm / self.p['vcut'] + self.p['pad']], 'r-',
                    lw=2.5, path_effects=fk_gui._thick(),
                    label='x/%.0f + %g s' % (self.p['vcut'], self.p['pad']))
        self.l_mute.setText({'linha': 'clique esquerdo no supergather poe ponto, direito apaga',
                             'velocidade': 'clique no supergather escolhe v pelo ponto',
                             'nenhuma': 'clique no supergather comeca uma linha'}[mode])
        reset = self.cz.restore(ax, view)
        ax.set_xlabel('offset [m]')
        ax.set_ylabel('tempo [s]')
        ax.set_title('Supergather %s: %s (%d classes)' % (
            self.sub, self.cb_var.currentText(), int(live.sum())))
        ax.legend(loc='lower right')

        ax = self.ax_fc
        if self.fc is not None:
            fq, cv, D = self.fc
            view = self.cz.view(ax, (float(fq[0]), float(fq[-1]), float(cv[0]), float(cv[-1])))
            ax.clear()
            ax.imshow(D, aspect='auto', origin='lower', cmap='jet',
                      extent=[fq[0], fq[-1], cv[0], cv[-1]], vmin=0, vmax=1)
            fl = np.linspace(fq[0], fq[-1], 300)
            if self.dx > 0:
                ax.plot(fl, 2 * self.dx * fl, 'w--', lw=1.2, label='lambda = 2 dx')
            ax.plot(fl, self.fc_xmax * fl, 'w:', lw=1.4, label='lambda = abertura')
            ax.axhline(self.wl['aw'], color='w', lw=1.0, ls='-.', label='c agua')
            cut = fk_gui.guidedCutoffs(self.wl['hw'], self.wl['aw'], self.wl['vpb'], fq[-1])
            if cut and self.wl['hw'] > 0:
                cm, _ = noise.pekerisModes(fl, self.wl['hw'], self.wl['aw'], self.wl['vpb'],
                                           1000.0, self.wl['rhob'], len(cut))
                for n in range(len(cut)):
                    ax.plot(fl, cm[n], color='0.9', ls=(0, (1, 2)), lw=1.4,
                            label='modos guiados (Pekeris)' if n == 0 else None)
            if self.fpar and self.var in ('scholte', 'guiada'):
                kb = fk_gui.boundaryK(fl, self.fpar.get('mode', 'velocidade'),
                                      self.fpar.get('ccut', 1500.0), self.fpar.get('pts', []))
                with np.errstate(divide='ignore', invalid='ignore'):
                    cb = fl / kb
                f1 = self.fpar.get('f1')
                if f1 is None:
                    c0 = fk_gui.guidedCutoffs(self.wl['hw'], self.wl['aw'], self.wl['vpb'], 50.0)
                    f1 = c0[0] if c0 else 0.0
                ax.plot(fl, np.where(fl >= f1, cb, np.nan), 'm-', lw=1.6,
                        label='linha do filtro f-k')
            if self.picks:
                pk = np.array(self.picks)
                ax.plot(pk[:, 0], pk[:, 1], '-', color='w', lw=1.5, alpha=0.8)
                ax.plot(pk[:, 0], pk[:, 1], 'o', ms=9, mfc='w', mec='k', mew=1.8,
                        label='picks (%d)' % len(pk))
            reset = self.cz.restore(ax, view) or reset
            ax.legend(loc='upper right')
            mt = (' -- ' + self._muteDesc()) if self._muteDesc() else ''
            ax.set_title('D(f, c), %d tracos%s' % (self.fc_ntr, mt))
        ax.set_xlabel('frequencia [Hz]')
        ax.set_ylabel('velocidade de fase [m/s]')
        if reset:
            self.tb.update()
        fk_gui._fonts(self.fig, fs)
        self.canvas.draw_idle()

    # ------------------------------------------------------------ files
    def _meta(self):
        return [('supergather', self._path()),
                ('tipo', '%s\t%s' % (self.var, self.cb_var.currentText())),
                ('programa', 'SEISPAS'), ('data', time.strftime('%Y-%m-%d %H:%M:%S')),
                ('fc', 'f %g %g\tc %g %g\toffset %g %g\tborda %g' % (
                    self.p['fmin'], self.p['fmax'], self.p['cmin'], self.p['cmax'],
                    self.p['dmin'], self.p['dmax'], self.p['edge'])),
                ('mutagem_modo', self._muteMode()),
                ('mutagem_desc', self._muteDesc() or 'sem mutagem'),
                ('mutagem_x_t', ';'.join('%.1f:%.3f' % (x, t) for x, t in sorted(self.mute))),
                ('mutagem_v', '%g %g' % (self.p['vcut'], self.p['pad']))]

    def saveCurve(self, quiet=False):
        if len(self.picks) < 3:
            QMessageBox.information(self, TITLE_PICK,
                                    'Faca pelo menos 3 picks do modo fundamental no D(f, c).')
            return False
        try:
            path = writeCurve(self.folder, self.picks, self._meta(), self.fc)
        except OSError as e:
            QMessageBox.warning(self, TITLE_PICK, str(e))
            return False
        self.dirty = False
        self._saveCfg()
        self._msg('Salvo: %s (%d picks, supergather %s%s).' % (
            path, len(self.picks), self.cb_var.currentText(),
            (', ' + self._muteDesc()) if self._muteDesc() else ''))
        upd = False
        w = getattr(self.mw, '_invWins', {}).get(self.folder)
        if w is not None:
            try:
                upd = w.reloadCurve(quiet=True, newer=True)
            except RuntimeError:
                pass
        old = self._oldPicks()
        pk = np.array(sorted(self.picks))
        txt = ('Curva de referencia salva as %s\n\n%s\n%d picks, %.3f a %.3f Hz (c de %.0f a '
               '%.0f m/s)\nsupergather %s%s' % (
                   time.strftime('%H:%M:%S'), path, len(pk), pk[0, 0], pk[-1, 0], pk[0, 1],
                   pk[-1, 1], self.cb_var.currentText(),
                   (', ' + self._muteDesc()) if self._muteDesc() else ''))
        if upd:
            txt += ('\n\nA janela Inversao 1D aberta leu a curva nova: gere o modelo inicial e '
                    'inverta de novo.')
        if old:
            QMessageBox.warning(self, TITLE_PICK, txt + '\n\nAtencao: ' + old)
        elif not quiet:
            QMessageBox.information(self, TITLE_PICK, txt)
        return True

    def invert(self):
        if not self.saveCurve(quiet=True):
            return
        if hasattr(self.mw, 'tomoInversion'):
            self.mw.tomoInversion(self._path())

    def savePng(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Salvar PNG',
                                              os.path.join(self.folder, 'curva_referencia.png'),
                                              'PNG (*.png)',
                                              options=QFileDialog.DontUseNativeDialog)
        if path:
            self.fig.savefig(path, dpi=150)
            self._msg('Salvo: %s' % path)

    def _msg(self, text):
        self.status.setText(text)

    def _saveCfg(self):
        cfg = self.mw.noiseSettings.setdefault('tomo', {})
        q = dict(cfg.get('inv', {}))
        for k in ('fmin', 'fmax', 'cmin', 'cmax', 'dmin', 'dmax', 'mute_mode', 'vcut', 'pad',
                  'edge'):
            q[k] = self.p[k]
        q['snap'] = self.cb_snap.isChecked()
        cfg['inv'] = q

    def closeEvent(self, ev):
        if self.dirty and len(self.picks) >= 3:
            r = QMessageBox.question(self, TITLE_PICK,
                                     'Os picks mudaram desde o ultimo "Salvar curva". '
                                     'Salvar a curva antes de fechar?',
                                     QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if r == QMessageBox.Cancel:
                ev.ignore()
                return
            if r == QMessageBox.Save and not self.saveCurve(quiet=True):
                ev.ignore()
                return
        self._saveCfg()
        super().closeEvent(ev)

    def reloadData(self):
        """ The f-k filter was saved again: reread the supergather in use and
        recompute D(f, c) (the picks stay) """
        try:
            self._readData()
        except Exception:                            # noqa: BLE001
            return False
        if self.picks:                     # picked on the previous D(f, c)
            self.picks_old = (self.picks_old[0] if self.picks_old else '', 0.0)
        self._checkStale()
        self._computeFC()
        return True


# ---------------------------------------------------------------- inversion
class _Worker(QThread):
    step = pyqtSignal(int, object)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, start, f, c, kw):
        super().__init__()
        self.start_model, self.f, self.c, self.kw = start, f, c, kw
        self.stop_ev = threading.Event()

    def run(self):
        try:
            r = scholte.invert(self.start_model, self.f, self.c,
                               progress=lambda i, cur: self.step.emit(i, cur),
                               stop=self.stop_ev.is_set, **self.kw)
            self.done.emit(r)
        except Exception as e:                       # noqa: BLE001
            self.failed.emit('%s: %s' % (type(e).__name__, e))


class InversionWindow(QWidget):
    """ Reference curve (curva_referencia.txt) -> Vs(z). Non-modal. """

    def __init__(self, mw, path, water_depth=None):
        super().__init__(None, Qt.Window)
        self.mw = mw
        self.setAttribute(Qt.WA_DeleteOnClose)
        cfg = mw.noiseSettings.setdefault('tomo', {})
        self.p = dict(DEFAULTS, **cfg.get('inv', {}))
        path = os.path.abspath(path)
        self.folder = path if os.path.isdir(path) else os.path.dirname(path)
        self.sub = os.path.basename(self.folder)
        self.setWindowTitle('%s -- %s' % (TITLE, self.folder))
        self.picks = []                    # [f, c]
        self.meta = {}
        self.img = None                    # (f, c, D) saved with the curve
        self.start = None                  # model of the table when inverting
        self.result = None
        self.c_start = None
        self.worker = None
        self.unsaved = False               # an inversion not yet saved
        self.alpha = self.p['alpha']
        self._build(water_depth)
        self._loadExisting()

    # ------------------------------------------------------------ layout
    def _edit(self, v, chars=7, tip=None):
        return fk_gui.numField('' if v is None else ('%g' % v), chars, tip)

    def _build(self, hw0):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                                       NavigationToolbar2QT)
        p = self.p
        lay = QVBoxLayout(self)
        r = QHBoxLayout()
        self.l_curve = QLabel(' ')
        self.l_curve.setWordWrap(True)
        r.addWidget(self.l_curve, 1)
        b = QPushButton('Recarregar curva')
        b.setToolTip('Le de novo %s (os picks salvos na janela da curva)' % CURVE_FILE)
        b.clicked.connect(self.reloadCurve)
        r.addWidget(b)
        b = QPushButton('Pick da curva...')
        b.setToolTip('Abre a janela Curva de dispersao de referencia deste subarranjo')
        b.clicked.connect(self._openPick)
        r.addWidget(b)
        for text, slot in (('Salvar como CSV...', lambda: self.saveCsv(ask=True)),
                           ('Abrir CSV...', self.openCsv), ('Salvar PNG...', self.savePng),
                           ('Ajuda', lambda: fk_gui._help(self, TITLE, HELP))):
            b = QPushButton(text)
            b.clicked.connect(slot)
            r.addWidget(b)
        r.addWidget(QLabel('  fonte'))
        r.addWidget(_fontSpin(self, self.mw, self._draw))
        lay.addLayout(r)

        split = QSplitter(Qt.Vertical)
        top = QWidget()
        tv = QVBoxLayout(top)
        tv.setContentsMargins(0, 0, 0, 0)
        self.fig = Figure(figsize=(13, 5.2), layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.tb = NavigationToolbar2QT(self.canvas, self)
        tv.addWidget(self.tb)
        tv.addWidget(self.canvas, 1)
        gs = self.fig.add_gridspec(1, 2, width_ratios=[1.5, 0.8])
        self.ax_fc = self.fig.add_subplot(gs[0])
        self.ax_vs = self.fig.add_subplot(gs[1])
        split.addWidget(top)

        bot = QWidget()
        bv = QVBoxLayout(bot)
        bv.setContentsMargins(0, 0, 0, 0)
        g = QGridLayout()
        self.e_hw = self._edit(hw0 if hw0 else p['hw'], 7,
                               "Espessura da coluna d'agua sobre os nodes (0 = sem agua: Rayleigh)")
        self.e_aw, self.e_rw = self._edit(p['aw']), self._edit(p['rw'])
        row = [("Lamina d'agua [m]", self.e_hw), ('Vp agua [m/s]', self.e_aw),
               ('rho agua [kg/m3]', self.e_rw)]
        for i, (lbl, w) in enumerate(row):
            g.addWidget(_rlabel(lbl), 0, 2 * i)
            g.addWidget(w, 0, 2 * i + 1)
        self.l_hw = QLabel('')
        self.l_hw.setWordWrap(True)
        self.l_hw.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)   # wraps, never widens
        g.addWidget(self.l_hw, 0, 6, 1, 7)
        self.e_n = self._edit(p['n'], 4)
        self.e_zmax = self._edit(None, 7, 'Topo do semi-espaco. Vazio = lambda max/3 dos picks')
        self.e_vp = self._edit(p['vp'], 7, 'Vp no fundo do mar (fixo na inversao)')
        self.e_vphs = self._edit(None, 7, 'Vp no topo do semi-espaco; o Vp cresce linearmente '
                                 'do fundo ate ele. Vazio = automatico (o semi-espaco precisa '
                                 'de Vs > pick mais rapido, e Vs < Vp/1,2)')
        self.e_rho = self._edit(p['rho'], 7)
        self.e_zmax.setToolTip('Profundidade maxima abaixo do fundo do mar = topo do '
                               'semi-espaco. Vazio = lambda max/3 dos picks')
        row = [('Camadas', self.e_n), ('prof. max [m]', self.e_zmax),
               ('Vp [m/s]', self.e_vp), ('Vp na base', self.e_vphs), ('rho [kg/m3]', self.e_rho)]
        for i, (lbl, w) in enumerate(row):
            g.addWidget(_rlabel(lbl), 1, 2 * i)
            g.addWidget(w, 1, 2 * i + 1)
        b = QPushButton('Gerar modelo inicial')
        b.setStyleSheet(fk_gui.BTN_BLUE)
        b.clicked.connect(self.generate)
        g.addWidget(b, 1, 10)
        self.e_it, self.e_al = self._edit(p['iters'], 5), self._edit(p['alpha'], 6,
            'Peso da suavidade entre camadas vizinhas (em ln Vs): 0 = sem; maior = mais liso')
        self.e_vmin, self.e_vmax = self._edit(p['vsmin'], 7), self._edit(p['vsmax'], 7)
        row = [('Iteracoes', self.e_it), ('Suavizacao', self.e_al), ('Vs min', self.e_vmin),
               ('Vs max [m/s]', self.e_vmax)]
        for i, (lbl, w) in enumerate(row):
            g.addWidget(_rlabel(lbl), 2, 2 * i)
            g.addWidget(w, 2, 2 * i + 1)
        self.b_run = QPushButton('Inverter')
        self.b_run.setStyleSheet(fk_gui.BTN_BLUE)
        self.b_run.clicked.connect(self.run)
        self.b_stop = QPushButton('Parar')
        self.b_stop.setEnabled(False)
        self.b_stop.clicked.connect(self._stop)
        g.addWidget(self.b_run, 2, 10)         # under "Gerar modelo inicial"
        g.addWidget(self.b_stop, 2, 11)
        self.b_save = QPushButton('Salvar Vs(z)')
        self.b_save.setStyleSheet(fk_gui.BTN_GREEN)
        self.b_save.setToolTip('Grava o modelo invertido em %s deste subarranjo: e dele que os '
                               'picks por par, o FTAN e o Vs por celula leem' % CSV_FILE)
        self.b_save.clicked.connect(lambda: self.saveCsv(ask=False))
        g.addWidget(self.b_save, 2, 12)
        g.setColumnStretch(13, 1)              # spare width goes to the right, not between fields
        g.setHorizontalSpacing(8)
        bv.addLayout(g)
        self.status = QLabel(' ')
        self.status.setWordWrap(True)
        bv.addWidget(self.status)
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.itemChanged.connect(self._tableEdited)
        bv.addWidget(self.table, 1)
        split.addWidget(bot)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        lay.addWidget(split, 1)
        fk_gui._uiFont(self, fk_gui.fontSize(self.mw))
        self.resize(1450, 950)
        fk_gui._tall(self, 0.9, 0.92, 2400)

    # ------------------------------------------------------------ curve
    def _curveText(self):
        if not self.meta:
            return ''
        tipo = self.meta.get('tipo', '').split('\t')
        return 'Curva de referencia: %d picks, supergather %s, %s (%s)' % (
            len(self.picks), tipo[-1] if tipo else '?',
            self.meta.get('mutagem_desc', 'sem mutagem'), self.meta.get('data', ''))

    def reloadCurve(self, quiet=False, newer=False):
        """ Reads the curve of the folder; newer: only if the file changed
        since it was read (keeps an inversion not yet saved otherwise) """
        cpath = os.path.join(self.folder, CURVE_FILE)
        mt = os.path.getmtime(cpath) if os.path.isfile(cpath) else None
        if newer and mt is not None and mt == getattr(self, 'curve_mtime', None):
            return True
        picks, meta = readCurve(self.folder)
        if picks is None:
            if not quiet:
                QMessageBox.information(self, TITLE, 'Sem %s em %s: use "Pick da curva...".'
                                        % (CURVE_FILE, self.folder))
            return False
        self.picks, self.meta, self.curve_mtime = picks, meta, mt
        self.img = readCurveImage(self.folder)
        self.start, self.result, self.c_start = None, None, None
        self.unsaved = False
        self.table.setRowCount(0)
        self.l_curve.setText(self._curveText())
        self._msg('Curva lida (%d picks). Clique em "Gerar modelo inicial" e depois em '
                  '"Inverter".' % len(picks))
        self._draw()
        return True

    def _openPick(self):
        sg = self.meta.get('supergather') or os.path.join(self.folder, 'supergather.cseis')
        if hasattr(self.mw, 'tomoPickCurve'):
            self.mw.tomoPickCurve(sg)

    # ------------------------------------------------------------ plots
    def _draw(self):
        fs = fk_gui.fontSize(self.mw)
        ax = self.ax_fc
        ax.clear()
        fpk = np.array([q[0] for q in self.picks])
        if self.img is not None:
            fq, cv, D = self.img
            ax.imshow(D, aspect='auto', origin='lower', cmap='jet',
                      extent=[fq[0], fq[-1], cv[0], cv[-1]], vmin=0, vmax=1)
            ax.set_xlim(fq[0], fq[-1])
            ax.set_ylim(cv[0], cv[-1])
        else:
            ax.grid(alpha=0.3)
        light = self.img is not None
        if self.c_start is not None and len(self.c_start) == len(fpk):
            ax.plot(fpk, self.c_start, '--', color='0.85' if light else '0.4', lw=2,
                    label='modelo inicial')
        if self.result is not None and len(self.result.c_calc) == len(fpk):
            # white with a black outline over the D(f, c) image; magenta on a blank plot
            ax.plot(fpk, self.result.c_calc, '-', color='w' if light else 'm', lw=4.5,
                    path_effects=fk_gui._thick(4.5), zorder=3, label='modelo invertido')
        if self.picks:
            pk = np.array(self.picks)
            ax.plot(pk[:, 0], pk[:, 1], 'o', ms=9, mfc='w', mec='k', mew=1.8, zorder=4,
                    label='curva de referencia (%d picks)' % len(pk))
            ax.legend(loc='upper right')
        ax.set_xlabel('frequencia [Hz]')
        ax.set_ylabel('velocidade de fase [m/s]')
        ax.set_title('Curva de referencia %s' % self.sub)

        ax = self.ax_vs
        ax.clear()
        m0 = self.start if self.start is not None else self._tableModelQuiet()
        if m0 is not None:
            self._stairs(ax, m0, m0.b, '--', '0.4', 'Vs inicial')
            self._stairs(ax, m0, m0.a, ':', 'tab:blue', 'Vp (fixo)')
        if self.result is not None:
            self._stairs(ax, self.result.model, self.result.model.b, '-', 'm', 'Vs invertido')
        ax.invert_yaxis()
        ax.set_xlabel('velocidade [m/s]')
        ax.set_ylabel('profundidade abaixo do fundo [m]')
        ax.set_title('Perfil')
        ax.grid(alpha=0.3)
        if m0 is not None or self.result is not None:
            ax.legend(loc='lower left')
        fk_gui._fonts(self.fig, fs)
        self.canvas.draw_idle()

    @staticmethod
    def _stairs(ax, m, v, ls, color, label):
        z = np.r_[0, np.cumsum(m.h)]
        zb = z[-1] + max(0.25 * z[-1], 100.0)
        zz = np.r_[np.repeat(z, 2)[1:], zb]
        vv = np.repeat(v, 2)
        ax.plot(vv, zz, ls=ls, color=color, lw=2, label=label)

    # ------------------------------------------------------------ model
    def _picksArr(self):
        pk = np.array(sorted(self.picks)) if self.picks else np.zeros((0, 2))
        return pk[:, 0], pk[:, 1]

    def generate(self):
        try:
            f, c = self._picksArr()
            if len(f) < 3:
                raise ValueError('A curva de referencia precisa de pelo menos 3 picks '
                                 '(janela "Pick da curva...").')
            n = int(_f(self.e_n, 'camadas'))
            if not 1 <= n <= 60:
                raise ValueError('Camadas: de 1 a 60')
            if not self.e_zmax.text().strip():
                self.e_zmax.setText('%d' % round((c / f).max() / 3))
            zmax, vp, rho = _f(self.e_zmax, 'prof. max'), _f(self.e_vp, 'Vp'), _f(self.e_rho, 'rho')
            hw, aw, rw = _f(self.e_hw, 'lamina'), _f(self.e_aw, 'Vp agua'), _f(self.e_rw, 'rho agua')
            if zmax <= 0 or vp <= 0 or rho <= 0:
                raise ValueError('Prof. max, Vp e rho devem ser > 0')
            m = scholte.initialModel(f, c, n, zmax, vp, rho, hw, aw, rw)
            cmx = float(c.max())
            # the longest pick sees down to ~lambda/2.5, where Vs is well above
            # its c: keep the cap Vs < Vp/1.2 at >= 2 x the fastest pick
            vneed = math.ceil(1.2 * 2.0 * cmx / 100) * 100
            auto = not self.e_vphs.text().strip()
            vphs = max(vp, vneed) if auto else _f(self.e_vphs, 'Vp na base')
            # Vp linear with depth, sea floor -> top of the half-space
            zc = np.cumsum(m.h) - 0.5 * m.h
            m.a[:n] = vp + (vphs - vp) * zc / zmax
            m.a[n] = vphs
            m.b[:n] = np.minimum(m.b[:n], m.a[:n] / 1.2)
            m.b[n] = min(max(cmx / 0.88, m.b[n - 1]) * 1.05, vphs / 1.2)
            self.start, self.result, self.c_start = None, None, None
            self._fillTable(m)
            if vphs / 1.2 < 2.0 * cmx:
                self._msg("<font color='#c00000'>Com Vp = %.0f m/s na base o Vs fica limitado a "
                          "%.0f m/s, menos que 2 x o pick mais rapido (c = %.0f m/s): as camadas "
                          "fundas podem ficar presas nesse teto. Use Vp na base >= %.0f m/s "
                          "(ou deixe vazio).</font>" % (vphs, vphs / 1.2, cmx, vneed))
            elif auto and vphs != vp:
                self._msg('Modelo inicial gerado. Vp de %.0f no fundo a %.0f m/s na base '
                          '(automatico: teto Vs < Vp/1,2 >= 2 x o pick mais rapido, %.0f m/s). '
                          'Ajuste a tabela se quiser e clique em Inverter.' % (vp, vphs, cmx))
            else:
                self._msg('Modelo inicial gerado. Ajuste a tabela se quiser e clique em Inverter.')
            self._draw()
        except ValueError as e:
            QMessageBox.warning(self, TITLE, str(e))

    def _fillTable(self, m, inv=None):
        self.table.blockSignals(True)
        self.table.setRowCount(m.n + 1)
        z = 0.0
        for i in range(m.n + 1):
            last = i == m.n
            vals = ['semi-espaco' if last else str(i + 1), '%.0f' % z,
                    'inf' if last else '%.0f' % m.h[i], '%.0f' % m.a[i], '%.0f' % m.r[i],
                    '%.0f' % m.b[i], '' if inv is None else '%.0f' % inv.b[i]]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                editable = (j == 2 and not last) or 3 <= j <= 5
                if not editable:
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(i, j, it)
            if not last:
                z += m.h[i]
        self.table.blockSignals(False)

    def _tableEdited(self, item):
        if item.column() in (1, 6):
            return
        self.table.blockSignals(True)
        z = 0.0
        for i in range(self.table.rowCount()):
            self.table.item(i, 1).setText('%.0f' % z)
            if i < self.table.rowCount() - 1:
                try:
                    z += float(self.table.item(i, 2).text().replace(',', '.'))
                except ValueError:
                    break
        self.table.blockSignals(False)
        self.start, self.result, self.c_start = None, None, None
        self._draw()

    def _tableModel(self):
        rows = self.table.rowCount()
        if rows < 2:
            raise ValueError('A tabela precisa de pelo menos 1 camada e o semi-espaco: '
                             'clique em "Gerar modelo inicial".')
        n = rows - 1
        h, a, r, b = np.zeros(n), np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)
        for i in range(rows):
            try:
                if i < n:
                    h[i] = float(self.table.item(i, 2).text().replace(',', '.'))
                a[i] = float(self.table.item(i, 3).text().replace(',', '.'))
                r[i] = float(self.table.item(i, 4).text().replace(',', '.'))
                b[i] = float(self.table.item(i, 5).text().replace(',', '.'))
            except ValueError:
                raise ValueError('Numero invalido na linha %d da tabela' % (i + 1))
            if (i < n and h[i] <= 0) or min(a[i], r[i], b[i]) <= 0:
                raise ValueError('Linha %d da tabela: valores devem ser > 0' % (i + 1))
        b = np.minimum(b, a / 1.2 * 0.999)
        hw, aw, rw = _f(self.e_hw, 'lamina'), _f(self.e_aw, 'Vp agua'), _f(self.e_rw, 'rho agua')
        if hw < 0 or aw <= 0 or rw <= 0:
            raise ValueError("Agua: lamina >= 0, Vp e rho > 0")
        return scholte.Model(h, a, b, r, hw, aw, rw)

    def _tableModelQuiet(self):
        try:
            return self._tableModel()
        except ValueError:
            return None

    # ------------------------------------------------------------ inversion
    def run(self):
        try:
            f, c = self._picksArr()
            if len(f) < 3:
                raise ValueError('A curva de referencia precisa de pelo menos 3 picks.')
            m = self._tableModel()
            kw = dict(iters=int(_f(self.e_it, 'iteracoes')), alpha=_f(self.e_al, 'suavizacao'),
                      vs_min=_f(self.e_vmin, 'Vs min'), vs_max=_f(self.e_vmax, 'Vs max'))
            if kw['iters'] < 1 or kw['alpha'] < 0 or not 0 < kw['vs_min'] < kw['vs_max']:
                raise ValueError('Iteracoes >= 1, suavizacao >= 0, 0 < Vs min < Vs max')
            vtop = min(kw['vs_max'], m.a[-1] / 1.2)
            if c.max() >= vtop:
                raise ValueError(
                    'O pick mais rapido tem c = %.0f m/s: o semi-espaco precisa de Vs maior '
                    'que isso, mas o Vs dele esta limitado a %.0f m/s (%s).\n\nAumente o Vp do '
                    'semi-espaco (campo "Vp na base" ou a tabela; >= %.0f m/s)%s.' % (
                        c.max(), vtop, 'Vp/1,2 com Vp = %.0f m/s' % m.a[-1]
                        if vtop < kw['vs_max'] else 'Vs max',
                        math.ceil(1.5 * c.max() / 100) * 100,
                        '' if vtop < kw['vs_max'] else ' ou o Vs max'))
        except ValueError as e:
            QMessageBox.warning(self, TITLE, str(e))
            return
        self.p.update(iters=kw['iters'], alpha=kw['alpha'], vsmin=kw['vs_min'],
                      vsmax=kw['vs_max'], hw=m.hw, aw=m.aw, rw=m.rw)
        self._saveCfg()
        self.start, self.result, self.c_start = m, None, None
        self.alpha = kw['alpha']
        self.t_run = time.time()
        self.worker = _Worker(m, f, c, kw)
        self.worker.step.connect(self._step)
        self.worker.done.connect(self._done)
        self.worker.failed.connect(self._failed)
        self.b_run.setEnabled(False)
        self.b_stop.setEnabled(True)
        self._msg('Calculando a curva do modelo inicial...')
        self.worker.start()

    def _missing(self, r):
        return ('  -- %d frequencia(s) sem modo fundamental' % r.n_missing) if r.n_missing else ''

    def _step(self, it, cur):
        if it == 0:
            self.c_start = cur.c_calc
        self.result = cur
        self._msg('Iteracao %d de %s: erro RMS %.2f%%%s   (%.0f s)' % (
            it, self.e_it.text(), 100 * cur.rms, self._missing(cur), time.time() - self.t_run))
        self._fillTable(self.start, cur.model)
        self._draw()

    def _capped(self, r):
        """ Layers whose Vs ended on the cap min(Vs max, Vp/1.2) """
        m = r.model
        cap = np.minimum(float(self.p['vsmax']), m.a / 1.2)
        idx = np.flatnonzero(m.b >= 0.995 * cap)
        if not len(idx):
            return ''
        names = ['semi-espaco' if i == m.n else str(i + 1) for i in idx]
        return ("<br><font color='#c00000'>Vs no teto (Vp/1,2 ou Vs max) em: %s. O ajuste "
                "pode estar limitado por ele: aumente o Vp dessas camadas (ou o Vs max) "
                "e inverta de novo.</font>" % ', '.join(names))

    def _done(self, r):
        self.result = r
        self.unsaved = True
        self._fillTable(self.start, r.model)
        self._msg('Fim (%s): %d iteracoes, erro RMS %.2f%%%s   (%.0f s). Clique em "Salvar Vs(z)" '
                  'para usar o modelo na tomografia.%s' % (r.stop_reason, r.iters, 100 * r.rms,
                                                  self._missing(r), time.time() - self.t_run,
                                                  self._capped(r)))
        self._endRun()
        self._draw()

    def _failed(self, msg):
        self._msg('Erro: ' + msg)
        self._endRun()

    def _endRun(self):
        self.b_run.setEnabled(True)
        self.b_stop.setEnabled(False)
        self.worker = None

    def _stop(self):
        if self.worker is not None:
            self.worker.stop_ev.set()

    def _msg(self, text):
        self.status.setText(text)

    # ------------------------------------------------------------ files
    def saveCsv(self, ask=True, quiet=False):
        """ The inverted model -> inversao_vs.csv of the folder (ask: choose
        the file); a box confirms it unless quiet. True if saved. """
        if self.result is None or self.start is None:
            QMessageBox.information(self, TITLE, 'Rode a inversao antes de salvar.')
            return False
        path = os.path.join(self.folder, CSV_FILE)
        if ask:
            path, _ = QFileDialog.getSaveFileName(self, 'Salvar inversao de Vs', path,
                                                  'CSV (*.csv)',
                                                  options=QFileDialog.DontUseNativeDialog)
            if not path:
                return False
        f, c = self._picksArr()
        sg = self.meta.get('supergather', '')
        mute = self.meta.get('mutagem_desc', '')
        mute = '' if mute in ('', 'sem mutagem') else mute + ', '
        mo = re.match(r'f (\S+) (\S+)', self.meta.get('fc', ''))
        band = ('%.3f-%.2f Hz' % (float(mo.group(1)), float(mo.group(2)))) if mo else \
            '%.3f-%.2f Hz' % (f.min(), f.max())
        title = 'SEISPAS %s (%s%s)' % (os.path.basename(sg) or self.sub, mute, band)
        cs = self.c_start if self.c_start is not None else np.full(len(f), np.nan)
        try:
            scholte.writeModelCsv(path, title, self.start, self.result, f, c, cs, self.alpha)
            with open(path, 'a', encoding='utf-8') as fh:
                fh.write('\n# curva\t%s\n' % os.path.join(self.folder, CURVE_FILE))
                if sg:
                    fh.write('# supergather\t%s\n' % sg)
                for k in ('tipo', 'fc', 'mutagem_modo', 'mutagem_x_t', 'mutagem_v'):
                    if self.meta.get(k):
                        fh.write('# %s\t%s\n' % (k, self.meta[k]))
        except OSError as e:
            QMessageBox.warning(self, TITLE, str(e))
            return False
        main = os.path.abspath(path) == os.path.abspath(os.path.join(self.folder, CSV_FILE))
        if main:
            self.unsaved = False
        self._msg('Salvo: %s' % path)
        if not quiet:
            QMessageBox.information(self, TITLE, 'Modelo Vs(z) salvo as %s\n\n%s\n%d camadas, '
                                    'erro RMS %.2f%%, %d picks da curva de %s%s' % (
                                        time.strftime('%H:%M:%S'), path, self.result.model.n,
                                        100 * self.result.rms, len(f),
                                        self.meta.get('data', '?'),
                                        '\n\nE este arquivo que os picks por par, o FTAN e o Vs '
                                        'por celula leem.' if main else
                                        '\n\nOutro nome: os passos seguintes leem %s.' % CSV_FILE))
        return True

    def _loadCsv(self, path):
        d = scholte.readModelCsv(path)
        self.e_hw.setText('%g' % d['model'].hw)
        self.e_aw.setText('%g' % d['model'].aw)
        self.e_rw.setText('%g' % d['model'].rw)
        if d['alpha'] is not None:
            self.e_al.setText('%g' % d['alpha'])
        self.picks = [[float(a), float(b)] for a, b in zip(d['f'], d['c_pick'])]
        self.start = d['start']
        self.alpha = d['alpha'] if d['alpha'] is not None else _f(self.e_al, 'suavizacao')
        f = d['f']
        self.c_start = scholte.dispersion(d['start'], f)
        self.result = scholte.Result(d['model'], scholte.dispersion(d['model'], f), d['c_pick'])
        self.result.stop_reason = 'lido do CSV'
        self.unsaved = False
        self._fillTable(d['start'], d['model'])
        self._draw()
        self._msg('Lido %s: %d picks, %d camadas, erro RMS %.2f%%' % (
            path, len(f), d['model'].n, 100 * self.result.rms))

    def openCsv(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Abrir inversao de Vs', self.folder,
                                              'CSV (*.csv);;Todos (*)',
                                              options=QFileDialog.DontUseNativeDialog)
        if path:
            try:
                self._loadCsv(path)
            except Exception as e:                   # noqa: BLE001
                QMessageBox.warning(self, TITLE, 'Nao consegui ler %s:\n%s' % (path, e))

    def _loadExisting(self):
        """ The reference curve of the folder; the inversion saved from it
        (inversao_vs.csv newer than the curve) is loaded on top. Without a
        curve, an inversao_vs.csv (e.g. of the SeaView) gives the picks. """
        cpath = os.path.join(self.folder, CURVE_FILE)
        vpath = os.path.join(self.folder, CSV_FILE)
        has_c = self.reloadCurve(quiet=True)
        if os.path.isfile(vpath) and (not has_c or
                                      os.path.getmtime(vpath) >= os.path.getmtime(cpath)):
            try:
                self._loadCsv(vpath)
                if not has_c:
                    self.l_curve.setText('Sem %s: picks lidos de %s (feito antes, talvez no '
                                         'SeaView).' % (CURVE_FILE, CSV_FILE))
                return
            except Exception:                        # noqa: BLE001
                pass
        if has_c:
            if os.path.isfile(vpath):
                self._msg('A curva de referencia e mais nova que o %s da pasta: gere o modelo '
                          'inicial e inverta de novo.' % CSV_FILE)
            return
        self.l_curve.setText('Sem curva de referencia nesta pasta: use "Pick da curva..." '
                             '(ou o menu SW Inversion).')
        self._draw()

    def savePng(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Salvar PNG',
                                              os.path.join(self.folder, 'inversao_vs.png'),
                                              'PNG (*.png)',
                                              options=QFileDialog.DontUseNativeDialog)
        if path:
            self.fig.savefig(path, dpi=150)
            self._msg('Salvo: %s' % path)

    def setWaterInfo(self, text):
        self.l_hw.setText(text)

    def _saveCfg(self):
        cfg = self.mw.noiseSettings.setdefault('tomo', {})
        q = dict(cfg.get('inv', {}))
        try:
            q.update(n=int(_f(self.e_n, 'camadas')), vp=_f(self.e_vp, 'Vp'),
                     rho=_f(self.e_rho, 'rho'))
        except ValueError:
            pass
        for k in ('iters', 'alpha', 'vsmin', 'vsmax', 'hw', 'aw', 'rw'):
            q[k] = self.p[k]
        cfg['inv'] = q

    def closeEvent(self, ev):
        if self.unsaved and self.result is not None and self.worker is None:
            r = QMessageBox.question(self, TITLE, 'A inversao ainda nao foi salva em %s. Salvar o '
                                     'Vs(z) antes de fechar?' % CSV_FILE,
                                     QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if r == QMessageBox.Cancel:
                ev.ignore()
                return
            if r == QMessageBox.Save and not self.saveCsv(ask=False, quiet=True):
                ev.ignore()
                return
        if self.worker is not None:
            self.worker.stop_ev.set()
            self.worker.wait(5000)
        self._saveCfg()
        super().closeEvent(ev)
