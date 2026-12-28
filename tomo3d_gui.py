"""
SW Inversion > Mapas c(x, y, f) e Vs 3D: phase-velocity maps from the pair
velocities (dispersao_pares.txt), the 1D Vs inversion of every cell and the
SeaView volumes vs_3d.sgy, vs_rel_3d.sgy and vs_sens_3d.sgy (tomo3d.py).
"""

import os
import time

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                             QComboBox, QCheckBox, QSpinBox, QFileDialog, QMessageBox,
                             QProgressDialog, QSizePolicy, QApplication, QMenu)

import fk_gui
import inversion_gui
import tomo3d as T

TITLE = 'Tomografia: mapas c(x, y, f) e Vs 3D'

MAP_KEYS = ('src', 'cell', 'az', 'hits', 'mad', 'L', 'sm', 'sm_max', 'vr_min')
CELL_KEYS = ('iters', 'alpha', 'damp', 'nf_min', 'vsmin', 'vsmax', 'ks_min', 'refit')
SHOW = (('rel', 'Vs / Vs medio - 1 [%]'), ('vs', 'Vs [m/s]'))

HELP = """
<h3>Tomografia: mapas c(x, y, f) e Vs 3D</h3>
<p>Ultimo passo da SW Inversion: das velocidades de fase de cada par
(<code>dispersao_pares.txt</code>, dos Picks por par) aos mapas de velocidade de fase
por frequencia e, celula a celula, ao Vs em profundidade.</p>

<h4>Mapas (uma inversao por frequencia)</h4>
<ul>
<li><b>Raios retos</b> entre os dois nodes de cada par: o tempo de fase e a soma do
caminho em cada celula, entao d<sub>i</sub> = c0/c<sub>i</sub> - 1 = &Sigma;<sub>j</sub>
(L<sub>ij</sub>/r<sub>i</sub>) m<sub>j</sub>, com m = anomalia relativa de vagarosidade
e c0 = mediana dos pares.</li>
<li><b>Modelo suave</b>: m = S u, S = gaussiana de comprimento L; minimiza
|d - F S u|&sup2;/&sigma;<sub>d</sub>&sup2; + |u|&sup2;/&sigma;<sub>m</sub>&sup2;.
Duas passadas tiram os pares com residuo alem de k MAD.</li>
<li><b>L e &sigma;<sub>m</sub> pela validacao cruzada</b> (vazio = automatico): 5
grupos de <b>nodes</b>; em cada um, os pares que tocam esses nodes ficam de fora e o
mapa feito com o resto tem de preve-los. Tirar pares ao acaso deixaria efeitos locais
de cada node (que todos os seus pares compartilham) passarem por estrutura: no S1 isso
escolhia L do tamanho da celula. Dos (L, &sigma;<sub>m</sub>) a menos de um erro padrao
do melhor fica o mais suave (regra de um erro padrao).</li>
<li><b>L &ge; &lambda;/4</b>: com r/&lambda; de 1 a 2,5, a zona de Fresnel do par tem
meia-largura ~0,5-0,8 &lambda;; detalhe menor que isso nao e de raio.</li>
<li><b>&sigma; max</b>: limite a priori da anomalia (20 %). No S1, sem ele, 0,18-0,20 Hz
(pares longos, quase so ao longo das linhas) montavam &plusmn;40 %.</li>
<li><b>VR min</b>: se o mapa preve menos que isso da variancia dos pares deixados de
fora, nao ha estrutura lateral resolvida nessa frequencia: o mapa fica plano (c0) e
a frequencia nao entra no Vs. No S1, acima de 0,36 Hz o mapa preve &le; 2 %: o ruido
dos pares domina.</li>
<li><b>Cobertura</b>: celula com pelo menos <i>raios min</i> raios. A anomalia e
referida a mediana das celulas cobertas.</li>
</ul>

<h4>Vs por celula</h4>
<ul>
<li><b>Modelo medio</b>: o modelo de <code>inversao_vs.csv</code> (camadas, Vp,
densidade e agua fixos) com Vs reajustado a mediana dos pares c0(f). A curva de
referencia e a mediana dos pares diferem alguns % (no S1, -4,6 a +6,5 %); sem o
reajuste esse desvio iria inteiro para o vs_rel. So entram frequencias com pelo menos
20 % do maior numero de pares (nas bordas da banda a mediana e enviesada pela
selecao de r/&lambda;).</li>
<li><b>Curva da celula</b> = curva do modelo medio / (1 + m): os mapas dao so a
anomalia; celula sem anomalia fica igual ao modelo medio.</li>
<li><b>Inversao</b>: a mesma da Inversao 1D (Levenberg-Marquardt em ln Vs), partindo do
modelo medio, suavizando a mudanca entre camadas e <b>amortecendo</b> a mudanca. Nao
linear: para &plusmn;10-15 % de Vs, a previsao linear erra 6-9 %.</li>
<li><b>Amortecimento</b>: so a suavizacao deixa as camadas que os dados quase nao veem
mudarem muito para ajustar a curva (no S1, abaixo de 1,5 km chegavam a &plusmn;40 % com
kernels de 0,02-0,05 em 0,20 Hz). Com o amortecimento elas ficam no modelo medio.
0,1 = 10 % em todas as camadas custa o mesmo que 1 % de erro rms. Padrao 0,2: no S1 o
erro rms mediano das celulas fica em 2 % (o ruido esperado da curva da celula) e as
camadas abaixo de ~2 km variam &le; 5 %; com 0 elas variavam 18 %.</li>
<li><b>Kernel Vs min</b>: frequencias onde c quase nao depende de Vs
(&Sigma; d ln c / d ln Vs do modelo medio abaixo disso) ficam fora. Perto de
f = V<sub>agua</sub>/4h (0,18 Hz com 2 km de agua) c e dominado pela agua e pelo Vp
(no S1, 0,23 em 0,18 Hz; Vp 1,26).</li>
<li><b>Profundidade resolvida</b>: ~&lambda;<sub>max</sub>/2 da celula
(<code>vs_sens_3d.sgy</code> = 1 acima, 0 abaixo). A resolucao lateral e a dos mapas
(~L).</li>
<li>Processos em paralelo (nucleos - 1).</li>
</ul>

<h4>Limites</h4>
<ul>
<li>Raios retos: anomalias de c fortes curvam os raios; aqui elas ficam &le; 20 %.</li>
<li>Lamina d'agua constante (a do modelo): 100 m a mais mudam c em -1,2 % em 0,18 Hz,
-0,4 % em 0,22 Hz e nada acima de 0,26 Hz.</li>
<li>Vp, densidade e espessuras fixos: so Vs e invertido.</li>
</ul>

<h4>Uso</h4>
<ul>
<li><b>Inverter mapas</b> (azul, ~3 s): refeito tambem ao mudar um parametro dos
mapas (Enter).</li>
<li><b>Inverter Vs por celula</b> (azul, ~1 min no S1).</li>
<li>Graficos:
  <ul>
  <li><i>Mapa</i>: anomalia de c na frequencia escolhida, vermelho = lento; pontos =
  nodes; branco = sem cobertura.</li>
  <li><i>Validacao</i>: quanto da variancia dos pares de fora cada mapa preve. Verde =
  entra no Vs; cinza = plano; laranja = kernel de Vs pequeno.</li>
  <li><i>Curvas</i>: mediana dos pares, modelo do CSV, modelo medio, curva da celula e
  o ajuste.</li>
  <li><i>Fatia, secao e perfil</i>: Vs em profundidade. Cinza = sem dado ou abaixo de
  &lambda;<sub>max</sub>/2.</li>
  </ul></li>
<li>Clique num mapa ou na secao para escolher a celula; nas barras ou nas curvas, a
frequencia. A roda do mouse da zoom.</li>
<li><b>Salvar SEGY</b> (verde; grava tambem os dois arquivos de texto e confirma numa caixa):
  <ul>
  <li><code>mapas_velocidade_fase.txt</code>: c de cada celula por frequencia, com os
  parametros de cada mapa.</li>
  <li><code>vs_celulas.txt</code>: Vs por camada de cada celula e o modelo medio.</li>
  <li><code>vs_3d.sgy</code>, <code>vs_rel_3d.sgy</code>, <code>vs_sens_3d.sgy</code>,
  no formato do SeaView: profundidade, cabecalhos de inline/crossline e coordenadas
  UTM das celulas. Antes de substituir os do SeaView, pergunta.</li>
  </ul></li>
<li><b>Mostrar no mapa</b>: o mapa c(f) da frequencia escolhida ou a fatia de Vs da
profundidade escolhida vira uma camada no mapa do SEISPAS: uma celula por poligono, em
UTM (CRS do projeto) e girada com a grade, com as cores e a escala desta janela e barra
de cor na Legenda. So entram celulas com valor (cobertura no mapa; acima de
&lambda;<sub>max</sub>/2 na fatia). A camada e temporaria (como as outras camadas
calculadas); a ferramenta Info mostra inline, crossline e os valores da celula.</li>
</ul>
"""


class TomoWindow(QWidget):
    """ One window per subarray folder """

    def __init__(self, mw, folder):
        super().__init__(None, Qt.Window)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.mw = mw
        self.folder = os.path.abspath(folder)
        self.sub = os.path.basename(self.folder)
        cfg = mw.noiseSettings.setdefault('tomo', {})
        self.p = dict(T.DEFAULTS, **cfg.get('tomo3d', {}))
        if not os.path.isfile(os.path.join(self.folder, self.p['src'])):
            self.p['src'] = T.DISP_FILES[0]
        self.D = self.grid = self.F = self.maps = self.mean = self.cells = None
        self.start = None
        self.map_p = self.cell_p = None
        self.stale = False
        self.saved = True
        self.fi = -1
        self.fsel = None                # frequency shown [Hz], kept across runs by value
        self.cell = None
        self.zd = None
        self._startErr = ''
        self._cbs = []
        self.setWindowTitle('%s -- %s' % (TITLE, self.folder))
        self._build()
        fk_gui._tall(self, 0.96, 0.94, 2800)
        self._msg(self._oldFiles())
        QTimer.singleShot(50, self.runMaps)

    # ------------------------------------------------------------ layout
    def _edit(self, v, chars, tip):
        e = fk_gui.numField('' if v is None else ('%g' % v), chars, tip)
        e.returnPressed.connect(self.apply)
        return e

    def _row(self, lay, items):
        r = QHBoxLayout()
        for it in items:
            if isinstance(it, str):
                r.addWidget(QLabel(it))
            else:
                r.addWidget(it)
        r.addStretch(1)
        lay.addLayout(r)
        return r

    def _build(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                                       NavigationToolbar2QT)
        p = self.p
        lay = QVBoxLayout(self)
        self.cb_src = QComboBox()
        for name in T.DISP_FILES:
            path = os.path.join(self.folder, name)
            if os.path.isfile(path):
                self.cb_src.addItem('%s (%s, %s)' % (
                    name, 'SEISPAS' if T.isSeispasText(path) else 'SeaView',
                    time.strftime('%d/%m %H:%M', time.localtime(os.path.getmtime(path)))), name)
        i = self.cb_src.findData(p['src'])
        self.cb_src.setCurrentIndex(max(0, i))
        self.cb_src.setToolTip('Velocidades de fase dos pares (status ok): dos Picks por par '
                               'ou do QC do SeaView')
        self.cb_src.currentIndexChanged.connect(lambda _: self.apply())
        self.e_cell = self._edit(p['cell'], 6, 'Lado da celula [m] (inlines atraves das linhas, '
                                 'crosslines ao longo)')
        self.e_az = self._edit(p['az'], 6, 'Azimute das linhas [graus]: vazio = media dos pares '
                               'da mesma linha')
        self.e_hits = self._edit(p['hits'], 4, 'Raios minimos para a celula ter valor')
        self.e_mad = self._edit(p['mad'], 4, 'Pares com residuo alem de k MAD saem (2 passadas)')
        self.e_L = self._edit(p['L'], 5, 'Comprimento da suavizacao em comprimentos de onda; '
                              'vazio = validacao cruzada entre 0,25, 0,5 e 1')
        self.e_sm = self._edit(p['sm'], 5, 'Desvio a priori da anomalia [%]; vazio = validacao '
                               'cruzada ate o sigma max')
        self.e_smmax = self._edit(p['sm_max'], 5, 'Maior desvio a priori que a validacao pode '
                                  'escolher [%]')
        self.e_vr = self._edit(p['vr_min'], 5, 'Abaixo dessa previsao dos pares de fora [%], o '
                               'mapa fica plano e a frequencia nao entra no Vs')
        self._row(lay, ['Mapas -- dados:', self.cb_src, '  celula [m]', self.e_cell,
                        '  azimute linhas', self.e_az, '  raios min', self.e_hits,
                        '  MAD', self.e_mad, '  L [lambda]', self.e_L, '  sigma [%]', self.e_sm,
                        '  sigma max [%]', self.e_smmax, '  VR min [%]', self.e_vr])

        self.ck_refit = QCheckBox('modelo medio = 1D reajustado aos pares')
        self.ck_refit.setChecked(bool(p['refit']))
        self.ck_refit.setToolTip('Reajusta o Vs do inversao_vs.csv a mediana dos pares antes das '
                                 'celulas (sem isso a diferenca entre a curva de referencia e os '
                                 'pares vai para o vs_rel)')
        self.ck_refit.toggled.connect(lambda _: self.apply())
        self.e_ks = self._edit(p['ks_min'], 5, 'Frequencias com soma de d ln c / d ln Vs abaixo '
                               'disso (agua e Vp dominam) ficam fora')
        self.e_nf = self._edit(p['nf_min'], 3, 'Frequencias minimas com cobertura para inverter '
                               'a celula')
        self.e_it = self._edit(p['iters'], 3, 'Iteracoes da inversao de cada celula')
        self.e_alpha = self._edit(p['alpha'], 5, 'Suavizacao da mudanca de ln Vs entre camadas')
        self.e_damp = self._edit(p['damp'], 5, 'Amortecimento da mudanca em relacao ao modelo '
                                 'medio: 0,1 = 10 %% em todas as camadas custa o mesmo que 1 %% '
                                 'de erro rms; camada que os dados quase nao veem fica no medio')
        self.e_vsmin = self._edit(p['vsmin'], 6, 'Vs minimo [m/s]')
        self.e_vsmax = self._edit(p['vsmax'], 6, 'Vs maximo [m/s]')
        self.e_dz = self._edit(p['dz'], 5, 'Amostragem em profundidade dos SEG-Y [m]')
        self._row(lay, ['Vs --', self.ck_refit, '  kernel Vs min', self.e_ks,
                        '  freqs min', self.e_nf, '  iteracoes', self.e_it,
                        '  suavizacao', self.e_alpha, '  amortecimento', self.e_damp,
                        '  Vs min', self.e_vsmin, 'max',
                        self.e_vsmax, '  dz SEG-Y [m]', self.e_dz])

        r = QHBoxLayout()
        b = QPushButton('Inverter mapas')
        b.setStyleSheet(fk_gui.BTN_BLUE)
        b.setToolTip('Tomografia de raios retos em cada frequencia de %s' % T.DISP_FILES[0])
        b.clicked.connect(lambda _=False: self.runMaps())
        r.addWidget(b)
        b = QPushButton('Inverter Vs por celula')
        b.setStyleSheet(fk_gui.BTN_BLUE)
        b.setToolTip('Inversao 1D de Vs em cada celula coberta, a partir do modelo medio')
        b.clicked.connect(lambda _=False: self.runCells())
        r.addWidget(b)
        b = QPushButton('Salvar SEGY')
        b.setStyleSheet(fk_gui.BTN_GREEN)
        b.setToolTip('Grava %s, %s e %s nesta pasta' % (T.MAPS_FILE, T.CELLS_FILE,
                                                        ', '.join(T.VS_FILES)))
        b.clicked.connect(lambda _=False: self.save())
        r.addWidget(b)
        b = QPushButton('Mostrar no mapa')
        b.setToolTip('Camada no mapa do SEISPAS (UTM, celulas giradas com a grade) com o mapa '
                     'c(f) ou a fatia de Vs, nas cores desta janela')
        menu = QMenu(b)
        self.act_map = menu.addAction('Mapa c(f)', lambda: self.showOnMap('map'))
        self.act_vs = menu.addAction('Fatia de Vs', lambda: self.showOnMap('vs'))
        menu.aboutToShow.connect(self._mapMenu)
        b.setMenu(menu)
        r.addWidget(b)
        for text, slot in (('Salvar PNG...', self.savePng),
                           ('Ajuda', lambda: fk_gui._help(self, TITLE, HELP))):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, s=slot: s())
            r.addWidget(b)
        r.addWidget(QLabel('  fonte'))
        r.addWidget(inversion_gui._fontSpin(self, self.mw, self._drawAll))
        r.addStretch(1)
        lay.addLayout(r)

        self.fig = Figure(figsize=(16, 10), layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.tb = NavigationToolbar2QT(self.canvas, self)
        gs = self.fig.add_gridspec(3, 2, width_ratios=[2.3, 1])
        self.ax_map = self.fig.add_subplot(gs[0, 0])
        self.ax_slice = self.fig.add_subplot(gs[1, 0], sharex=self.ax_map, sharey=self.ax_map)
        self.ax_sec = self.fig.add_subplot(gs[2, 0], sharex=self.ax_map)
        self.ax_cv = self.fig.add_subplot(gs[0, 1])
        self.ax_disp = self.fig.add_subplot(gs[1, 1])
        self.ax_prof = self.fig.add_subplot(gs[2, 1])
        self.cz = inversion_gui._ClickZoom(self.canvas, self.tb, self._click)
        lay.addWidget(self.tb)
        lay.addWidget(self.canvas, 1)

        r = QHBoxLayout()
        r.addWidget(QLabel('f [Hz]'))
        self.cb_f = QComboBox()
        self.cb_f.currentIndexChanged.connect(self._fChanged)
        r.addWidget(self.cb_f)
        r.addWidget(QLabel('  profundidade [m]'))
        self.sp_z = QSpinBox()
        self.sp_z.setRange(0, 0)
        self.sp_z.setSingleStep(50)
        self.sp_z.setToolTip('Profundidade da fatia de Vs, abaixo do fundo do mar')
        self.sp_z.valueChanged.connect(lambda _: self._vsChanged())
        r.addWidget(self.sp_z)
        r.addWidget(QLabel('  inline'))
        self.sp_il = QSpinBox()
        self.sp_il.setRange(1, 1)
        self.sp_il.setToolTip('Inline da secao (atraves das linhas); a secao corre ao longo das '
                              'linhas')
        self.sp_il.valueChanged.connect(lambda _: self._vsChanged())
        r.addWidget(self.sp_il)
        r.addWidget(QLabel('  mostrar'))
        self.cb_show = QComboBox()
        for k, lbl in SHOW:
            self.cb_show.addItem(lbl, k)
        self.cb_show.currentIndexChanged.connect(lambda _: self._vsChanged())
        r.addWidget(self.cb_show)
        self.l_cell = QLabel(' ')
        self.l_cell.setWordWrap(True)
        self.l_cell.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        r.addWidget(self.l_cell, 1)
        lay.addLayout(r)
        self.status = QLabel(' ')
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        fk_gui._uiFont(self, fk_gui.fontSize(self.mw))

    def _msg(self, text):
        self.status.setText(text)

    def _err(self, text):
        self._msg("<font color='#c00000'>%s</font>" % text)

    # ------------------------------------------------------------ parameters
    def _readParams(self):
        def num(e, name, empty=False):
            s = e.text().strip().replace(',', '.')
            if not s:
                if empty:
                    return None
                raise ValueError('%s vazio' % name)
            try:
                return float(s)
            except ValueError:
                raise ValueError('%s: "%s" nao e numero' % (name, s))
        p = dict(self.p)
        p['src'] = self.cb_src.currentData() or T.DISP_FILES[0]
        p['cell'] = num(self.e_cell, 'celula')
        p['az'] = num(self.e_az, 'azimute', True)
        p['hits'] = int(num(self.e_hits, 'raios min'))
        p['mad'] = num(self.e_mad, 'MAD')
        p['L'] = num(self.e_L, 'L', True)
        p['sm'] = num(self.e_sm, 'sigma', True)
        p['sm_max'] = num(self.e_smmax, 'sigma max')
        p['vr_min'] = num(self.e_vr, 'VR min')
        p['refit'] = self.ck_refit.isChecked()
        p['ks_min'] = num(self.e_ks, 'kernel Vs min')
        p['nf_min'] = int(num(self.e_nf, 'freqs min'))
        p['iters'] = int(num(self.e_it, 'iteracoes'))
        p['alpha'] = num(self.e_alpha, 'suavizacao')
        p['damp'] = num(self.e_damp, 'amortecimento')
        p['vsmin'] = num(self.e_vsmin, 'Vs min')
        p['vsmax'] = num(self.e_vsmax, 'Vs max')
        p['dz'] = num(self.e_dz, 'dz')
        if p['cell'] < 50 or p['hits'] < 1 or p['mad'] <= 0 or p['sm_max'] <= 0 or \
                p['dz'] <= 0 or p['iters'] < 1 or p['nf_min'] < 1:
            raise ValueError('celula >= 50 m; raios, iteracoes e freqs min >= 1; MAD, sigma max '
                             'e dz > 0')
        if (p['L'] is not None and p['L'] <= 0) or (p['sm'] is not None and p['sm'] <= 0):
            raise ValueError('L e sigma precisam ser > 0 (ou vazios)')
        if p['alpha'] < 0 or p['damp'] < 0:
            raise ValueError('suavizacao e amortecimento >= 0')
        if not 0 < p['vsmin'] < p['vsmax']:
            raise ValueError('0 < Vs min < Vs max')
        return p

    def _saveCfg(self):
        cfg = self.mw.noiseSettings.setdefault('tomo', {})
        cfg['tomo3d'] = {k: self.p[k] for k in T.DEFAULTS}
        if hasattr(self.mw, '_saveParams'):
            try:
                self.mw._saveParams()
            except Exception:                        # noqa: BLE001
                pass

    def apply(self):
        """ Enter in a field / a combo or check box changed: maps again if a
        map parameter changed; the mean model again if a Vs parameter changed
        (the cells become out of date) """
        try:
            p = self._readParams()
        except ValueError as e:
            self._err(e)
            return
        if self.maps is None or any(p[k] != self.map_p.get(k) for k in MAP_KEYS):
            self.p = p
            return self.runMaps()
        changed = any(p[k] != self.p.get(k) for k in CELL_KEYS)
        self.p = p
        self._saveCfg()
        if changed:
            self._meanModel()
            if self.cells is not None:
                self.stale = True
            self._summary()
        self._redrawVs()
        self._drawAll()

    # ------------------------------------------------------------ run
    def _progress(self, text, n):
        prog = QProgressDialog(text, 'Cancelar', 0, n, self)
        prog.setWindowTitle(TITLE)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(300)

        def progress(i, tot):
            if prog.maximum() != tot:
                prog.setMaximum(tot)
            prog.setValue(i)
            QApplication.processEvents()
            return not prog.wasCanceled()
        return prog, progress

    def runMaps(self):
        try:
            p = self._readParams()
        except ValueError as e:
            self._err(e)
            return
        path = os.path.join(self.folder, p['src'])
        try:
            if self.D is None or self.D['path'] != path or \
                    os.path.getmtime(path) != self.D['mtime']:
                self.D = T.readDispersion(path)
            xy = inversion_gui.subarrayXY(os.path.join(self.folder, 'parametros.txt'))
            grid = T.makeGrid(self.D, p['cell'], p['az'], xy)
            F = T.rayMatrix(self.D, grid)
        except Exception as e:                       # noqa: BLE001
            self._err('Nao consegui ler %s: %s' % (path, e))
            return
        prog, progress = self._progress('Mapas de velocidade de fase (%d pares, %d frequencias)'
                                        '...' % (self.D['n'], len(self.D['f'])), len(self.D['f']))
        t0 = time.time()
        try:
            maps = T.invertMaps(self.D, grid, F, p, progress)
        except Exception as e:                       # noqa: BLE001
            prog.close()
            self._err('Erro nos mapas: %s' % e)
            return
        prog.close()
        if maps is None:
            self._msg('Cancelado.')
            return
        new_grid = self.grid is None or self.grid.M != grid.M or \
            not np.allclose(self.grid.origin, grid.origin)
        self.grid, self.F, self.maps, self.p, self.map_p = grid, F, maps, p, dict(p)
        if self.cells is not None:
            self.stale = True
        if new_grid:
            self.cells = None
            self.stale = False
            self.cell = None
        self.saved = False
        self._saveCfg()
        self._meanModel()
        self._fillF()
        self.sp_il.blockSignals(True)
        self.sp_il.setRange(1, grid.nv)
        self.sp_il.blockSignals(False)
        if self.cell is None or self.cell >= grid.M:
            hits = maps['hits'][self.fi] if maps['hits'].any() else np.zeros(grid.M)
            self.cell = int(np.argmax(hits))
        self.sp_il.blockSignals(True)
        self.sp_il.setValue(self.cell // grid.nu + 1)
        self.sp_il.blockSignals(False)
        self._summary(time.time() - t0)
        self._redrawVs()
        self._drawAll()

    def _meanModel(self):
        self.mean = None
        try:
            self.start = T.startModel(self.folder)
        except Exception as e:                       # noqa: BLE001
            self.start = None
            self._startErr = str(e)
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.mean = T.meanModel(self.maps, self.start['model'], self.p)
        except Exception as e:                       # noqa: BLE001
            self._startErr = 'modelo medio: %s' % e
        finally:
            QApplication.restoreOverrideCursor()

    def runCells(self):
        try:
            p = self._readParams()
        except ValueError as e:
            self._err(e)
            return
        if self.maps is None or any(p[k] != self.map_p.get(k) for k in MAP_KEYS):
            self.p = p
            self.runMaps()
            if self.maps is None or any(p[k] != self.map_p.get(k) for k in MAP_KEYS):
                return
        if any(p[k] != self.p.get(k) for k in CELL_KEYS) or self.mean is None:
            self.p = p
            self._meanModel()
        self.p = p
        if self.mean is None:
            self._err('Sem modelo de partida: %s' % getattr(self, '_startErr', ''))
            return
        if not self.mean['use'].any():
            self._err('Nenhuma frequencia com estrutura lateral (VR &ge; %g %%) e kernel de Vs '
                      '&ge; %g: nada a inverter.' % (p['vr_min'], p['ks_min']))
            return
        n = len(T._tasks(T.cellCurves(self.maps, self.mean['use']), self.maps['f'], p))
        prog, progress = self._progress('Vs de %d celulas (%d frequencias)...' % (
            n, int(self.mean['use'].sum())), max(n, 1))
        t0 = time.time()
        try:
            cells = T.invertCells(self.maps, self.mean, p, progress)
        except Exception as e:                       # noqa: BLE001
            prog.close()
            self._err('Erro na inversao das celulas: %s' % e)
            return
        prog.close()
        if cells is None:
            self._msg('Cancelado.')
            return
        self.cells, self.cell_p, self.stale = cells, dict(p), False
        self.saved = False
        self._saveCfg()
        self._summary(time.time() - t0)
        self._redrawVs(reset=True)
        self._drawAll()

    def _fillF(self):
        f = self.maps['f']
        self.cb_f.blockSignals(True)
        self.cb_f.clear()
        for x in f:
            self.cb_f.addItem('%.3f' % x)
        # same frequency as before (by value: another file may have another grid), else the
        # map that best predicts the pairs left out
        j = -1
        if self.fsel is not None and len(f):
            k = int(np.argmin(np.abs(f - self.fsel)))
            if abs(f[k] - self.fsel) <= 0.5 * (np.min(np.diff(f)) if len(f) > 1 else 1e9):
                j = k
        if j < 0:
            ok = np.flatnonzero(~self.maps['flat'])
            j = int(ok[np.argmax(self.maps['cv'][ok])]) if len(ok) else 0
        self.fi = j
        self.fsel = float(f[j]) if len(f) else None
        self.cb_f.setCurrentIndex(self.fi)
        self.cb_f.blockSignals(False)

    def _fChanged(self, i):
        if self.maps is None or i < 0:
            return
        self.fi = int(i)
        self.fsel = float(self.maps['f'][self.fi])
        self._drawAll()

    def _summary(self, dt=None, note=''):
        m = self.maps
        if m is None:
            return
        ok = ~m['flat'] & np.isfinite(m['c0'])
        txt = ('%d pares, grade %d inlines x %d crosslines de %g m (azimute %.1f). Mapas com '
               'estrutura lateral: <b>%s</b> Hz; planos: %s.' % (
                   self.D['n'], self.grid.nv, self.grid.nu, self.grid.cell, self.grid.az,
                   _ranges(m['f'][ok]) or 'nenhuma', _ranges(m['f'][~ok]) or 'nenhum'))
        if self.mean is None:
            txt += (" <font color='#c00000'>Vs: %s</font>" % getattr(self, '_startErr', ''))
        else:
            mm = self.mean
            txt += ' Vs com %s Hz' % (_ranges(m['f'][mm['use']]) or 'nenhuma frequencia')
            if mm['refit']:
                txt += ', modelo medio ajusta os pares com %.2f %%' % (100 * mm['rms'])
            txt += '.'
        if self.cells is not None:
            c = self.cells
            k = np.isfinite(c['vs'][:, 0])
            txt += (' <b>%d celulas invertidas</b>, erro rms mediano %.2f %% (p90 %.2f %%).' % (
                k.sum(), 100 * np.nanmedian(c['rms']), 100 * np.nanpercentile(c['rms'], 90))
                if k.any() else ' Nenhuma celula invertida.')
            if self.stale:
                txt += (" <font color='#c00000'>O Vs por celula e de parametros anteriores: "
                        "inverta de novo.</font>")
        else:
            txt += ' Vs por celula: botao azul Inverter Vs por celula.'
        if dt is not None:
            txt += ' %.1f s.' % dt
        txt += (' <b>Ainda nao salvo</b> (botao verde "Salvar SEGY").' if not self.saved
                else ' Salvo.')
        self._msg(txt + note)

    def _oldFiles(self):
        old = []
        for name in (T.MAPS_FILE, T.CELLS_FILE) + T.VS_FILES:
            f = os.path.join(self.folder, name)
            if os.path.isfile(f):
                who = 'SEISPAS' if (T.isSeispasSegy(f) if name.endswith('.sgy')
                                    else T.isSeispasText(f)) else 'SeaView'
                old.append('%s (%s, %s)' % (name, who, time.strftime(
                    '%d/%m %H:%M', time.localtime(os.path.getmtime(f)))))
        if not old:
            return 'Invertendo os mapas...'
        return 'Ja existem nesta pasta: %s. "Salvar SEGY" substitui.' % ', '.join(old)

    # ------------------------------------------------------------ main map
    def _iz(self):
        z = self.zd['z']
        return int(np.argmin(np.abs(z - self.sp_z.value())))

    def _mapMenu(self):
        """ Texts of the "Mostrar no mapa" menu: what each entry would show """
        ok = self.maps is not None
        self.act_map.setEnabled(ok)
        self.act_map.setText('Mapa c(f) a %.3f Hz' % self.maps['f'][self.fi] if ok
                             else 'Mapa c(f)')
        okv = ok and self.zd is not None
        self.act_vs.setEnabled(okv)
        if okv:
            what = 'Vs' if self.cb_show.currentData() == 'vs' else 'Vs / Vs medio - 1'
            self.act_vs.setText('Fatia de %s a %.0f m abaixo do fundo%s' % (
                what, self.zd['z'][self._iz()], ' (Vs anterior)' if self.stale else ''))
        else:
            self.act_vs.setText('Fatia de Vs (falta "Inverter Vs por celula")')

    def showOnMap(self, kind):
        """ The map c(f) (kind 'map') or the Vs slice ('vs') shown here as a
        polygon layer of the SEISPAS map (seispasMenu.showTomoCells), with the
        colours and scale of this window """
        if not hasattr(self.mw, 'showTomoCells'):
            self._err('Este SEISPAS nao tem "Mostrar no mapa": feche e reabra o app.')
            return
        if self.maps is None or (kind == 'vs' and self.zd is None):
            return
        g = self.grid
        C = g.centres()
        head = [('inline', int), ('crossline', int), ('x', float), ('y', float)]
        if kind == 'map':
            m, j = self.maps, self.fi
            f = float(m['f'][j])
            dv = 100 * (1 / (1 + m['m'][j]) - 1)
            ok = m['cov'][j] & np.isfinite(dv)
            c = m['c0'][j] / (1 + m['m'][j])
            lim = max(2.0, float(np.nanpercentile(np.abs(dv[ok]), 98))) if ok.any() else 2.0
            vmin, vmax, cmap = -lim, lim, 'RdBu'
            fields = head + [('dc_pct', float), ('c_ms', float), ('raios', int)]
            field = 'dc_pct'
            extra = [(dv[k], c[k], int(m['hits'][j, k])) for k in range(g.M)]
            key = 'tomo_map_%s' % self.sub
            title = 'Tomo %s: c a %.3f Hz%s' % (self.sub, f, ' (plano)' if m['flat'][j] else '')
            caption = 'c / c0 - 1 [%%] a %.3f Hz, c0 = %.0f m/s (vermelho = mais lento)' % (
                f, m['c0'][j])
        else:
            zd, iz = self.zd, self._iz()
            depth = float(zd['z'][iz])
            vs = zd['vs'][:, iz]
            rel = 100 * (vs / zd['v1'][iz] - 1)
            ok = zd['sens'][:, iz] & np.isfinite(vs)
            absolute = self.cb_show.currentData() == 'vs'
            if absolute:
                val, field, cmap = vs, 'vs_ms', 'viridis'
                vmin, vmax = (np.nanpercentile(val[ok], [2, 98]) if ok.any() else (0.0, 1.0))
                if vmax <= vmin:
                    vmin, vmax = vmin - 1.0, vmax + 1.0
                caption = 'Vs [m/s] a %.0f m abaixo do fundo' % depth
            else:
                val, field, cmap = rel, 'vs_rel_pct', 'RdBu'
                lim = max(2.0, float(np.nanpercentile(np.abs(val[ok]), 98))) if ok.any() \
                    else 2.0
                vmin, vmax = -lim, lim
                caption = ('Vs / Vs medio - 1 [%%] a %.0f m abaixo do fundo (vermelho = mais '
                           'lento)' % depth)
            fields = head + [('vs_ms', float), ('vs_rel_pct', float), ('prof_m', float)]
            extra = [(vs[k], rel[k], depth) for k in range(g.M)]
            key = 'tomo_vs_%s' % self.sub
            title = 'Tomo %s: %s a %.0f m%s' % (self.sub, 'Vs' if absolute else
                                                'Vs/Vs medio - 1', depth,
                                                ' (Vs anterior)' if self.stale else '')
        idx = np.flatnonzero(ok)
        if not len(idx):
            self._err('Nenhuma celula com valor para mostrar.')
            return
        X, Y = g.corners()
        rings, rows = [], []
        for k in idx:
            iu, iv = k % g.nu, k // g.nu
            rings.append([(X[a, b], Y[a, b]) for a, b in
                          ((iv, iu), (iv, iu + 1), (iv + 1, iu + 1), (iv + 1, iu))])
            il, xl = g.ilxl(k)
            rows.append([int(il), int(xl), round(float(C[k, 0]), 1), round(float(C[k, 1]), 1)]
                        + [_num(v) for v in extra[k]])
        classes, stops = _colourClasses(float(vmin), float(vmax), cmap)
        try:
            n = self.mw.showTomoCells(key, title, rings, fields, rows, field, classes, stops,
                                      caption, self.folder)
        except Exception as e:                       # noqa: BLE001
            self._err('Nao consegui criar a camada: %s' % e)
            return
        self._summary(note=' Camada "%s" no mapa do SEISPAS (%d celulas).' % (title, n))

    # ------------------------------------------------------------ plot data
    def _uv(self, x, y):
        g = self.grid
        d = np.c_[np.asarray(x) - g.origin[0], np.asarray(y) - g.origin[1]]
        return d @ g.u / 1000.0, d @ g.v / 1000.0

    def _edges(self):
        g = self.grid
        return np.arange(g.nu + 1) * g.cell / 1000.0, np.arange(g.nv + 1) * g.cell / 1000.0

    def _z(self):
        """ Depth axis of the display / SEG-Y (below the sea floor) """
        if self.cells is None:
            return None
        return T.depthAxis(self.cells['model'], self.p['dz'])

    def _redrawVs(self, reset=False):
        """ Vs traces on the depth axis (after the cells or a change of dz) """
        if self.cells is None:
            self.zd = None
            return
        z = self._z()
        if self.zd is None or len(self.zd['z']) != len(z) or not np.allclose(self.zd['z'], z):
            vs = T.vsTraces(self.cells['vs'], self.cells['model'], z)
            v1 = T.vsTraces(self.cells['model'].b[None, :], self.cells['model'], z)[0]
            sens = np.isfinite(vs) & (z[None, :] < 0.5 * self.cells['lam_max'][:, None])
            self.zd = dict(z=z, vs=vs, v1=v1, sens=sens)
            self.sp_z.blockSignals(True)
            self.sp_z.setRange(0, int(z[-1]))
            self.sp_z.setSingleStep(max(int(self.p['dz']), 10) * 5)
            if reset:
                lam = np.nanmedian(self.cells['lam_max'])
                self.sp_z.setValue(int(round(0.15 * lam / 50.0) * 50) if np.isfinite(lam)
                                   else int(z[len(z) // 4]))
            self.sp_z.blockSignals(False)

    def _vsChanged(self):
        """ Depth, inline or quantity of the Vs plots changed """
        if self.maps is None:
            return
        self._drawVs()
        fk_gui._fonts(self.fig, fk_gui.fontSize(self.mw))
        self.canvas.draw_idle()

    # ------------------------------------------------------------ plots
    def _drawAll(self):
        if self.maps is None:
            return
        self._drawMap()
        self._drawCV()
        self._drawDisp()
        self._drawVs()
        fk_gui._fonts(self.fig, fk_gui.fontSize(self.mw))
        self.canvas.draw_idle()

    def _colorbar(self, mappable, ax, label):
        cb = self.fig.colorbar(mappable, ax=ax, pad=0.01, fraction=0.04)
        cb.set_label(label)
        self._cbs.append(cb)

    def _clearCbs(self, axes):
        keep = []
        for cb in self._cbs:
            if cb.mappable.axes in axes:
                try:
                    cb.remove()
                except Exception:                    # noqa: BLE001
                    pass
            else:
                keep.append(cb)
        self._cbs = keep

    def _nodes(self, ax):
        D = self.D
        u, v = self._uv(np.r_[D['xa'], D['xb']], np.r_[D['ya'], D['yb']])
        ax.plot(u, v, '.', color='k', ms=3, zorder=4)

    def _cellBox(self, ax):
        if self.cell is None:
            return
        g = self.grid
        iu, iv = self.cell % g.nu, self.cell // g.nu
        from matplotlib.patches import Rectangle
        s = g.cell / 1000.0
        ax.add_patch(Rectangle((iu * s, iv * s), s, s, fill=False, ec='k', lw=2.5, zorder=6))

    def _drawMap(self):
        ax, m, g, j = self.ax_map, self.maps, self.grid, self.fi
        ue, ve = self._edges()
        full = (ue[0], ue[-1], ve[0], ve[-1])
        view = self.cz.view(ax, full)
        self._clearCbs([ax])
        ax.clear()
        dv = 100 * (1 / (1 + m['m'][j]) - 1)
        dv = np.where(m['cov'][j], dv, np.nan).reshape(g.nv, g.nu)
        lim = np.nanpercentile(np.abs(dv), 98) if np.isfinite(dv).any() else 0.0
        lim = max(2.0, float(lim))
        im = ax.pcolormesh(ue, ve, dv, cmap='RdBu', vmin=-lim, vmax=lim, shading='flat')
        self._colorbar(im, ax, 'c / c0 - 1 [%]')
        self._nodes(ax)
        self._cellBox(ax)
        ax.set_aspect('equal', adjustable='box')
        self.cz.restore(ax, view)
        ax.set_ylabel('atraves [km]')
        flat = ' -- PLANO (o mapa nao preve os pares de fora)' if m['flat'][j] else ''
        ax.set_title('f = %.3f Hz: c0 = %.0f m/s, L = %.0f m (%.2f lambda), sigma %g %%, '
                     'preve %.1f %% dos pares de fora, %d pares%s' % (
                         m['f'][j], m['c0'][j], m['L'][j], m['L'][j] * m['f'][j] / m['c0'][j],
                         m['sm'][j], m['cv'][j], m['used'][j], flat))

    def _drawCV(self):
        ax, m = self.ax_cv, self.maps
        ax.clear()
        f = m['f']
        w = 0.8 * (np.min(np.diff(f)) if len(f) > 1 else 0.02)
        use = self.mean['use'] if self.mean is not None else ~m['flat']
        col = np.where(use, '#2e7d32', np.where(m['flat'], '0.65', '#ef6c00'))
        ax.bar(f, np.nan_to_num(m['cv']), width=w, color=col)
        ax.plot(f, m['vr'], 'o', color='k', mfc='w', ms=5, label='ajuste dos pares usados')
        ax.axhline(self.map_p['vr_min'], color='r', ls='--', lw=1.5,
                   label='VR min %g %%' % self.map_p['vr_min'])
        ax.axvspan(f[self.fi] - w / 2, f[self.fi] + w / 2, color='y', alpha=0.35, lw=0)
        if self.mean is not None:
            ax2 = ax.twinx() if not hasattr(self, '_ax_ks') else self._ax_ks
            self._ax_ks = ax2
            ax2.clear()
            ax2.yaxis.set_label_position('right')
            ax2.yaxis.tick_right()
            ax2.plot(f, self.mean['ks'], '-', color='#6a1b9a', lw=2)
            ax2.axhline(self.p['ks_min'], color='#6a1b9a', ls=':', lw=1.5)
            ax2.set_ylabel('soma d ln c / d ln Vs', color='#6a1b9a')
            ax2.tick_params(axis='y', colors='#6a1b9a')
            ax2.set_ylim(0, max(2.5, 1.1 * float(np.nanmax(self.mean['ks']))))
            ax.set_zorder(ax2.get_zorder() + 1)       # bars and legend over the kernel curve
            ax.patch.set_visible(False)
        ax.set_xlabel('frequencia [Hz]')
        ax.set_ylabel('variancia prevista [%]')
        ax.set_title('Previsao dos pares de fora\nverde: entra no Vs, cinza: plano, '
                     'laranja: kernel Vs pequeno')
        ax.legend(loc='center right')
        ax.grid(alpha=0.3)

    def _drawDisp(self):
        ax, m = self.ax_disp, self.maps
        f = m['f']
        full = (f[0] - 0.03, f[-1] + 0.03, 0.0, 1.25 * float(np.nanmax(m['c0'])))
        view = self.cz.view(ax, full)
        ax.clear()
        ax.plot(f, m['c0'], 'o', color='k', ms=6, label='mediana dos pares')
        k = self.cell
        txt = ''
        if self.mean is not None:
            ax.plot(f, self.mean['c_start'], '--', color='0.5', lw=2, label=T.CSV_FILE)
            if self.mean['refit']:
                ax.plot(f, self.mean['c'], '-', color='k', lw=2, label='modelo medio')
            if k is not None:
                cc = T.cellCurves(m, None, self.mean['c'])[:, k]
                use = self.mean['use']
                ax.plot(f[use], cc[use], 's', color='r', ms=7, label='celula (usada)')
                ax.plot(f[~use], cc[~use], 's', color='r', mfc='none', ms=7,
                        label='celula (fora)')
                if self.cells is not None and np.isfinite(self.cells['ccalc'][:, k]).any():
                    ok = np.isfinite(self.cells['ccalc'][:, k])
                    ax.plot(f[ok], self.cells['ccalc'][ok, k], '-', color='r', lw=2.5,
                            label='ajuste da celula')
                    txt = ', erro %.2f %%' % (100 * self.cells['rms'][k])
        ax.axvline(f[self.fi], color='y', lw=6, alpha=0.4)
        self.cz.restore(ax, view)
        ax.set_xlabel('frequencia [Hz]')
        ax.set_ylabel('velocidade de fase [m/s]')
        if k is not None:
            il, xl = self.grid.ilxl(k)
            ax.set_title('Curvas -- celula inline %d, crossline %d%s' % (il, xl, txt))
        ax.legend(loc='upper right')
        ax.grid(alpha=0.3)
        self._cellText()

    def _vsValues(self, vs, v1):
        if self.cb_show.currentData() == 'vs':
            return vs, 'Vs [m/s]', 'viridis', None
        return 100 * (vs / v1 - 1), 'Vs / Vs medio - 1 [%]', 'RdBu', True

    def _drawVs(self):
        axes = (self.ax_slice, self.ax_sec, self.ax_prof)
        self._clearCbs(list(axes))
        if self.zd is None:
            for ax in axes:
                ax.clear()
                ax.text(0.5, 0.5, 'Vs por celula: botao azul "Inverter Vs por celula"'
                        if self.mean is not None else
                        'Sem %s: faca a Inversao 1D' % T.CSV_FILE,
                        ha='center', va='center', transform=ax.transAxes,
                        fontsize=fk_gui.fontSize(self.mw))
                ax.set_axis_off()       # not set_xticks([]): the x axis is shared with the map
            return
        for ax in axes:
            ax.set_axis_on()
        g, zd = self.grid, self.zd
        z = zd['z']
        ue, ve = self._edges()
        iz = int(np.argmin(np.abs(z - self.sp_z.value())))
        val, label, cmap, sym = self._vsValues(zd['vs'], zd['v1'][None, :])
        val = np.where(zd['sens'], val, np.nan)
        def scale(v):
            if not np.isfinite(v).any():
                return (-5.0, 5.0) if sym else (0.0, 1.0)
            if sym:
                lim = max(2.0, float(np.nanpercentile(np.abs(v), 98)))
                return -lim, lim
            lo, hi = np.nanpercentile(v, [2, 98])
            return (lo, hi) if hi > lo else (lo - 1.0, hi + 1.0)
        vmin, vmax = scale(val)                     # section: whole volume
        smin, smax = scale(val[:, iz])              # slice: its own depth (lateral contrast)
        old = ' -- Vs ANTERIOR: inverta de novo' if self.stale else ''
        tcol = '#c00000' if self.stale else 'k'
        # depth slice
        ax = self.ax_slice
        view = self.cz.view(ax, (ue[0], ue[-1], ve[0], ve[-1]))
        ax.clear()
        ax.set_facecolor('0.85')
        im = ax.pcolormesh(ue, ve, val[:, iz].reshape(g.nv, g.nu), cmap=cmap, vmin=smin,
                           vmax=smax, shading='flat')
        self._colorbar(im, ax, label)
        self._nodes(ax)
        self._cellBox(ax)
        il = self.sp_il.value()
        s = g.cell / 1000.0
        ax.axhline((il - 0.5) * s, color='k', ls='--', lw=1.5)
        ax.set_aspect('equal', adjustable='box')
        self.cz.restore(ax, view)
        ax.set_ylabel('atraves [km]')
        ax.set_title('Fatia a %.0f m abaixo do fundo (escala desta profundidade; cinza = sem '
                     'dado ou abaixo de lambda_max/2); tracejado = secao%s' % (z[iz], old),
                     color=tcol)
        # section along the lines at the inline
        ax = self.ax_sec
        ze = np.r_[z - 0.5 * (z[1] - z[0]), z[-1] + 0.5 * (z[1] - z[0])] if len(z) > 1 else \
            np.array([0.0, 1.0])
        view = self.cz.view(ax, (ue[0], ue[-1], ze[-1], max(0.0, ze[0])))
        ax.clear()
        ax.set_facecolor('0.85')
        rows = np.arange(g.nu) + (il - 1) * g.nu
        im = ax.pcolormesh(ue, ze, val[rows].T, cmap=cmap, vmin=vmin, vmax=vmax,
                           shading='flat')
        self._colorbar(im, ax, label)
        ax.axhline(z[iz], color='k', ls='--', lw=1.5)
        if self.cell is not None and self.cell // g.nu == il - 1:
            iu = self.cell % g.nu
            ax.axvline(iu * s, color='k', lw=2)
            ax.axvline((iu + 1) * s, color='k', lw=2)
        self.cz.restore(ax, view)
        ax.set_xlabel('ao longo das linhas (azimute %.0f) [km]' % g.az)
        ax.set_ylabel('prof. abaixo do fundo [m]')
        ax.set_title('Secao na inline %d%s' % (il, old), color=tcol)
        # profile of the cell
        ax = self.ax_prof
        ax.clear()
        k = self.cell
        model = self.cells['model']
        top = np.r_[0.0, np.cumsum(model.h)]
        zz = np.r_[np.repeat(top, 2)[1:], 1.2 * top[-1]]

        def steps(b):
            return np.repeat(b, 2)
        if self.start is not None:
            ax.plot(steps(self.start['model'].b), zz, '--', color='0.5', lw=2, label=T.CSV_FILE)
        ax.plot(steps(model.b), zz, '-', color='k', lw=2, label='modelo medio')
        if k is not None and np.isfinite(self.cells['vs'][k]).all():
            ax.plot(steps(self.cells['vs'][k]), zz, '-', color='r', lw=3, label='celula')
            ax.plot(zd['vs'][k], z, ':', color='r', lw=1.5, label='interpolado (SEG-Y)')
            lam = self.cells['lam_max'][k]
            if np.isfinite(lam):
                ax.axhline(0.5 * lam, color='b', ls='--', lw=1.5, label='lambda_max/2')
        ax.axhline(z[iz], color='k', ls=':', lw=1)
        ax.set_ylim(zz[-1], 0)
        ax.set_xlabel('Vs [m/s]')
        ax.set_ylabel('prof. abaixo do fundo [m]')
        if k is not None:
            il_, xl_ = g.ilxl(k)
            ax.set_title('Perfil -- inline %d, crossline %d%s' % (il_, xl_, old), color=tcol)
        ax.legend(loc='lower left')
        ax.grid(alpha=0.3)

    def _cellText(self):
        k = self.cell
        if k is None or self.maps is None:
            self.l_cell.setText(' ')
            return
        g, m = self.grid, self.maps
        il, xl = g.ilxl(k)
        x, y = g.centres()[k]
        txt = 'Celula inline %d, crossline %d (UTM %.0f, %.0f): %d raios em %.3f Hz' % (
            il, xl, x, y, m['hits'][self.fi, k], m['f'][self.fi])
        if self.cells is not None:
            c = self.cells
            if np.isfinite(c['vs'][k]).all():
                txt += ', %d frequencias, erro %.2f %%, lambda_max/2 = %.0f m' % (
                    c['nfu'][k], 100 * c['rms'][k], 0.5 * c['lam_max'][k])
            else:
                txt += ' -- nao invertida (cobertura em menos de %d frequencias)' % \
                    self.p['nf_min']
        self.l_cell.setText(txt)

    # ------------------------------------------------------------ clicks
    def _click(self, ev):
        if self.maps is None or ev.button != 1 or ev.xdata is None:
            return
        g = self.grid
        s = g.cell / 1000.0
        if ev.inaxes in (self.ax_map, self.ax_slice):
            iu, iv = int(ev.xdata // s), int(ev.ydata // s)
            if 0 <= iu < g.nu and 0 <= iv < g.nv:
                self.cell = iv * g.nu + iu
                self.sp_il.blockSignals(True)
                self.sp_il.setValue(iv + 1)
                self.sp_il.blockSignals(False)
                self._drawAll()
        elif ev.inaxes is self.ax_sec:
            iu = int(ev.xdata // s)
            if 0 <= iu < g.nu:
                self.cell = (self.sp_il.value() - 1) * g.nu + iu
                self.sp_z.blockSignals(True)
                self.sp_z.setValue(int(round(ev.ydata)))
                self.sp_z.blockSignals(False)
                self._drawAll()
        elif ev.inaxes in (self.ax_cv, self.ax_disp) or \
                (hasattr(self, '_ax_ks') and ev.inaxes is self._ax_ks):
            self.cb_f.setCurrentIndex(int(np.argmin(np.abs(self.maps['f'] - ev.xdata))))

    # ------------------------------------------------------------ files
    def save(self, quiet=False):
        """ Maps (and Vs per cell + SEG-Y) into the folder; a box confirms
        it unless quiet. True if saved. """
        if self.maps is None:
            return False
        if self.cells is None:
            ans = QMessageBox.question(
                self, TITLE, 'O Vs por celula ainda nao foi invertido. Gravar so os mapas (%s)?'
                % T.MAPS_FILE, QMessageBox.Yes | QMessageBox.No)
            if ans != QMessageBox.Yes:
                return False
        elif self.stale:
            ans = QMessageBox.question(
                self, TITLE, 'O Vs por celula e de parametros anteriores aos atuais. Gravar '
                'assim mesmo?', QMessageBox.Yes | QMessageBox.No)
            if ans != QMessageBox.Yes:
                return False
        names = [T.MAPS_FILE] + ([T.CELLS_FILE] + list(T.VS_FILES) if self.cells is not None
                                 else [])
        foreign = []
        for n in names:
            f = os.path.join(self.folder, n)
            if os.path.isfile(f) and not (T.isSeispasSegy(f) if n.endswith('.sgy')
                                          else T.isSeispasText(f)):
                foreign.append('%s  (%s)' % (n, time.strftime(
                    '%d/%m %H:%M', time.localtime(os.path.getmtime(f)))))
        if foreign:
            ans = QMessageBox.question(
                self, TITLE, 'Substituir os arquivos do SeaView nesta pasta?\n\n%s'
                % '\n'.join(foreign), QMessageBox.Yes | QMessageBox.No)
            if ans != QMessageBox.Yes:
                return False
        try:
            paths = T.writeAll(self.folder, self.D, self.grid, self.maps, self.cells,
                               self.mean if self.cells is not None else None, self.p['dz'])
        except Exception as e:                       # noqa: BLE001
            QMessageBox.warning(self, TITLE, 'Nao consegui gravar:\n%s' % e)
            return False
        self.saved = True
        self._summary()
        self._msg(self.status.text() + ' Gravados: %s.' % ', '.join(
            os.path.basename(x) for x in paths))
        if not quiet:
            QMessageBox.information(
                self, TITLE, 'Salvo as %s em %s:\n\n%s%s' % (
                    time.strftime('%H:%M:%S'), self.folder,
                    '\n'.join(os.path.basename(x) for x in paths),
                    '\n\nOs .sgy abrem no OpendTect.' if self.cells is not None else
                    '\n\nSo os mapas: o Vs por celula ainda nao foi invertido.'))
        return True

    def savePng(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Salvar PNG',
                                              os.path.join(self.folder, 'tomografia.png'),
                                              'PNG (*.png)',
                                              options=QFileDialog.DontUseNativeDialog)
        if path:
            self.fig.savefig(path, dpi=150)
            self._msg('Salvo: %s' % path)

    def closeEvent(self, ev):
        if self.maps is not None and not self.saved:
            ans = QMessageBox.question(
                self, TITLE, 'Os mapas e o Vs nao foram salvos. Salvar agora?',
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if ans == QMessageBox.Cancel or (ans == QMessageBox.Save and not self.save(quiet=True)):
                ev.ignore()
                return
        ev.accept()


def _num(v):
    """ Attribute value: int / rounded float; NaN -> None (NULL) """
    if isinstance(v, (int, np.integer)):
        return int(v)
    v = float(v)
    return round(v, 2) if np.isfinite(v) else None


def _colourClasses(vmin, vmax, cmap, n=20):
    """ n colour classes of a matplotlib colour map between vmin and vmax
    (the end classes open, so values beyond take the end colours) as
    [(lo, hi, (r, g, b)), ...], and 11 stops [(value, (r, g, b))] for the
    colour bar of the legend """
    import matplotlib
    cm = matplotlib.colormaps[cmap]

    def rgb(t):
        return tuple(int(round(255 * c)) for c in cm(float(t))[:3])
    edges = np.linspace(vmin, vmax, n + 1)
    classes = [(-1e30 if i == 0 else float(edges[i]), 1e30 if i == n - 1 else
                float(edges[i + 1]), rgb((i + 0.5) / n)) for i in range(n)]
    stops = [(float(vmin + (vmax - vmin) * t), rgb(t)) for t in np.linspace(0, 1, 11)]
    return classes, stops


def _ranges(f):
    """ '0.20-0.34, 0.40' from a sorted frequency array """
    f = np.asarray(f, float)
    if not len(f):
        return ''
    step = np.min(np.diff(f)) if len(f) > 1 else 0.0
    out, a = [], f[0]
    for i in range(1, len(f) + 1):
        if i == len(f) or f[i] - f[i - 1] > 1.5 * step:
            out.append('%.2f' % a if f[i - 1] == a else '%.2f-%.2f' % (a, f[i - 1]))
            if i < len(f):
                a = f[i]
    return ', '.join(out)
