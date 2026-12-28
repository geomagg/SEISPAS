"""
SW Inversion > Picks por par: phase velocity of the Scholte fundamental mode
for every pair of a subarray from the zero crossings of J0 (pairpick.py),
guided by the reference curve. QC plots, a pair browser, and the SeaView
files picks_pares.txt, dispersao_pares.txt and assimetria_pares.txt.
"""

import os
import time

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                             QComboBox, QCheckBox, QSpinBox, QFileDialog, QMessageBox,
                             QProgressDialog, QSizePolicy, QApplication)

import fk_gui
import inversion_gui
import pairpick as pp

TITLE = 'Picks por par (zeros de J0)'

HELP = """
<h3>Picks por par (zeros de J0)</h3>
<p>Velocidade de fase do <b>modo fundamental de Scholte</b> de cada par do
subarranjo (<code>pares.cseis</code>), guiada pela curva de referencia. E o passo
entre a inversao 1D e a tomografia.</p>

<h4>Fisica</h4>
<ul>
<li><b>Campo difuso</b> (Aki 1957): a parte real do espectro cruzado de dois
receptores a distancia r (a parte par da correlacao) e ~ J0(2&pi; f r / c(f)).</li>
<li><b>Zeros</b> (Ekstrom et al. 2009): cada cruzamento por zero f<sub>j</sub> cai num
zero z<sub>n</sub> de J0, logo c(f<sub>j</sub>) = 2&pi; f<sub>j</sub> r / z<sub>n</sub>.
Qual n nao se sabe (cruzamentos abaixo da banda nao sao vistos). Re S passa de + para
- nos zeros impares (z1, z3...) e de - para + nos pares. Dos zeros dessa paridade
fica o mais proximo da fase da referencia 2&pi; f r / c<sub>ref</sub>.</li>
<li><b>Filtro casado</b> (phase-matched filter: Herrin e Goforth 1977; Levshin e
Ritzwoller 2001): cada lado da correlacao e comprimido com a fase da referencia,
janelado em |t| &le; Tw e descomprimido. Sai o que nao segue o modo fundamental:
modos guiados (mais rapidos que a agua) e ruido.
Tw deve ser &ge; 1 periodo da menor frequencia.</li>
</ul>

<h4>Limites</h4>
<ul>
<li><b>r/&lambda; minimo</b> (~1): abaixo, ha poucos cruzamentos e o vies de um campo
de ruido nao uniforme e grande (no S1, mediana -9 % com r/&lambda; &lt; 1).</li>
<li><b>r/&lambda; maximo</b>: dois zeros da mesma paridade dao velocidades a ~1/(r/&lambda;)
uma da outra. A tolerancia so rejeita um ramo errado enquanto
r/&lambda; &lt; 1/(2 tolerancia), que da 2,5 com 20 %. Acima, quando o c verdadeiro esta
a mais de 1/(2 r/&lambda;) da referencia, o pick pula para o ramo da referencia (salto
de ciclo). Vazio = automatico 1/(2 tolerancia); 0 = sem limite.</li>
<li><b>r/&lambda; e o indice do zero</b>: num cruzamento, r/&lambda; = r f / c =
z<sub>n</sub>/2&pi; exatamente (0,38, 0,88, 1,38, 1,88, 2,38...). Os limites de r/&lambda;
sao limites em n: 1 a 2,5 usa z3, z4 e z5. Por isso o grafico de desvio tem uma faixa
por zero.</li>
<li><b>Espacamento e sequencia</b>: zeros vizinhos de J0 distam ~&pi; em
x = 2&pi; f r / c, ou seja &Delta;f ~ U/(2r) (U = velocidade de grupo da referencia).
No S1 o espacamento medido tem pico em 1,0 U/(2r). Sao rejeitados, como espurios:
  <ul>
  <li>dois cruzamentos a menos de 0,5 U/(2r), que sao ruido em Re S de baixa
  amplitude;</li>
  <li>um indice n que nao cresce de um cruzamento para o seguinte.</li>
  </ul>
A grade de <code>dispersao_pares.txt</code> nao interpola atraves de um cruzamento
rejeitado.</li>
<li><b>Filtro casado</b>: exige |r/c - r/c<sub>ref</sub>| &lt; Tw. Se a referencia
estiver muito longe do par, o sinal sai da janela.</li>
<li><b>SNR do par</b>: pico da parte par filtrada na banda da referencia, na janela do
sinal [r/c<sub>max</sub> - Tw, r/U<sub>min</sub> + Tw] (U = velocidade de grupo da
referencia), sobre o rms fora dela. No S1, o espalhamento dos picks e o mesmo para
SNR de 3 a 10 e cresce abaixo de 3.</li>
</ul>

<h4>Uso</h4>
<ul>
<li><b>Referencia</b>:
  <ul>
  <li><i>modelo invertido</i>: modo fundamental do modelo do <code>inversao_vs.csv</code>,
  suave e fisicamente consistente. Padrao: a banda dos picks da inversao.</li>
  <li><i>curva de referencia</i>: os picks da <code>curva_referencia.txt</code>,
  interpolados em vagarosidade. Um aviso aparece se a velocidade subir com a
  frequencia (o modo fundamental tem c decrescente).</li>
  </ul></li>
<li><b>Picar todos os pares</b>: refaz tudo. Mudar referencia, banda, filtro ou Tw
tambem refaz. Tolerancia, r/&lambda;, SNR e grade so reclassificam (instantaneo).</li>
<li><b>Graficos</b>:
  <ul>
  <li>f-c: picks aceitos, cor = r/&lambda;; cinza = fora da tolerancia.</li>
  <li>Desvio x r/&lambda;: todos os cruzamentos dos pares com SNR ok. Linhas: a
  tolerancia, o meio ramo de J0 e os limites de r/&lambda;.</li>
  <li>Correlacao do par: cinza = filtrada na banda, vermelho = depois do filtro
  casado, faixa amarela = janela do sinal.</li>
  <li>Re S(f) do par: com J0 da referencia e os cruzamentos (verde = aceito,
  vermelho = fora da tolerancia, laranja = espurio, cinza = fora de r/&lambda;).</li>
  <li>Roseta: fracao (1 + A)/2 da energia da Scholte que chega de cada direcao
  (azimute a partir do norte, setores de 15 graus), media dos pares com SNR ok e
  picks aceitos; cada par conta nos dois sentidos, entao um setor e o oposto somam 1.
  Tracejado = 0,5 (tanto de um lado quanto do outro); vermelho = chega mais energia
  dali; linha cinza = numero relativo de pares em cada direcao (onde ha poucos, a
  media vale pouco); agulha preta = o par escolhido.<br>
  Fisica: A mede so a parte impar do campo (fontes de um lado contra o oposto).
  Campo difuso exige A ~ 0, mas A ~ 0 nao basta. Os zeros de J0 (parte real)
  dependem so da parte par (fontes em &theta; mais &theta; + 180): a roseta nao mede o
  vies dos picks; ela mostra de onde vem o ruido.</li>
  </ul></li>
<li><b>Par</b>: numero, &lt; &gt; (filtrando pelo status escolhido), ou clique num ponto
dos graficos de cima. A roda do mouse da zoom.</li>
<li><b>Salvar picks</b> (verde; confirma numa caixa) grava, no formato do SeaView:
  <ul>
  <li><code>picks_pares.txt</code>: cada cruzamento aceito.</li>
  <li><code>dispersao_pares.txt</code>: c de cada par na grade de frequencias. E linear
  entre cruzamentos aceitos vizinhos, sem atravessar um rejeitado; NaN = sem valor.</li>
  <li><code>assimetria_pares.txt</code>: assimetria depois do filtro casado e media
  por direcao de chegada.</li>
  </ul>
  O QC antigo (<code>dispersao_pares_qc.txt</code>, <code>qc_estado.txt</code>) fica
  desatualizado: refaca o QC.</li>
</ul>
"""


class PairPickWindow(QWidget):
    """ One window per subarray folder """

    def __init__(self, mw, folder):
        super().__init__(None, Qt.Window)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.mw = mw
        self.folder = os.path.abspath(folder)
        self.sub = os.path.basename(self.folder)
        cfg = mw.noiseSettings.setdefault('tomo', {})
        self.p = dict(pp.DEFAULTS, **cfg.get('pairs', {}))
        has_csv = os.path.isfile(os.path.join(self.folder, pp.CSV_FILE))
        if self.p['ref'] == 'modelo' and not has_csv:
            self.p['ref'] = 'curva'
        self.D = pp.loadPairs(self.folder)
        self.res = self.ref = None
        self.cur = 0
        self.saved = True
        self._cb = None
        self._sel = {}
        self.setWindowTitle('%s -- %s' % (TITLE, self.folder))
        self._build()
        fk_gui._tall(self, 0.96, 0.92, 2600)
        self._msg(self._oldFiles())
        QTimer.singleShot(50, self.run)

    # ------------------------------------------------------------ layout
    def _edit(self, v, chars, tip):
        e = fk_gui.numField('' if v is None else ('%g' % v), chars, tip)
        e.returnPressed.connect(self.apply)
        return e

    def _build(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                                       NavigationToolbar2QT)
        p = self.p
        lay = QVBoxLayout(self)
        r = QHBoxLayout()
        r.addWidget(QLabel('Referencia:'))
        self.cb_ref = QComboBox()
        for k, lbl in pp.REF_SOURCES:
            self.cb_ref.addItem(lbl, k)
        self.cb_ref.setCurrentIndex([k for k, _ in pp.REF_SOURCES].index(p['ref']))
        self.cb_ref.setToolTip('Modelo invertido: modo fundamental do modelo de inversao_vs.csv '
                               '(suave). Curva: os picks de curva_referencia.txt')
        self.cb_ref.currentIndexChanged.connect(lambda _: self.apply())
        r.addWidget(self.cb_ref)
        self.e_fa = self._edit(p['fa'] or None, 6, 'Inicio da banda [Hz]; vazio = banda dos picks')
        self.e_fb = self._edit(p['fb'] or None, 6, 'Fim da banda [Hz]; vazio = banda dos picks')
        r.addWidget(QLabel('  f [Hz]'))
        r.addWidget(self.e_fa)
        r.addWidget(QLabel('a'))
        r.addWidget(self.e_fb)
        self.l_ref = QLabel(' ')
        self.l_ref.setWordWrap(True)
        self.l_ref.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        r.addWidget(self.l_ref, 1)
        lay.addLayout(r)

        r = QHBoxLayout()
        self.ck_pmf = QCheckBox('filtro casado')
        self.ck_pmf.setChecked(bool(p['pmf']))
        self.ck_pmf.setToolTip('Comprime cada lado com a fase da referencia, janela |t| <= Tw e '
                               'descomprime: tira modos guiados e ruido')
        self.ck_pmf.toggled.connect(lambda _: self.apply())
        r.addWidget(self.ck_pmf)
        self.e_tw = self._edit(p['tw'], 5, 'Meia-largura da janela do filtro casado [s] '
                               '(>= 1 periodo da menor frequencia)')
        self.e_tol = self._edit(p['tol'], 5, 'Tolerancia |c - c_ref| / c_ref [%]')
        self.e_rlmin = self._edit(p['rl_min'], 5, 'r/lambda minimo (r f / c)')
        self.e_rlmax = self._edit(p['rl_max'], 5, 'r/lambda maximo: vazio = automatico '
                                  '1/(2 tolerancia), onde a tolerancia ainda separa os ramos '
                                  'de J0; 0 = sem limite')
        self.e_snr = self._edit(p['snr'], 5, 'SNR minimo do par (pico na janela do sinal / rms '
                                'fora dela, na banda da referencia)')
        self.e_df = self._edit(p['df'], 6, 'Passo da grade de frequencias de '
                               'dispersao_pares.txt [Hz]')
        for lbl, w in (('Tw [s]', self.e_tw), ('  tolerancia [%]', self.e_tol),
                       ('  r/lambda min', self.e_rlmin), ('max', self.e_rlmax),
                       ('  SNR min', self.e_snr), ('  grade df [Hz]', self.e_df)):
            r.addWidget(QLabel(lbl))
            r.addWidget(w)
        r.addStretch(1)
        lay.addLayout(r)

        r = QHBoxLayout()
        b = QPushButton('Picar todos os pares')
        b.setStyleSheet(fk_gui.BTN_BLUE)
        b.setToolTip('Filtro casado e zeros de J0 em todos os pares de pares.cseis')
        b.clicked.connect(lambda _=False: self.run())
        r.addWidget(b)
        b = QPushButton('Salvar picks')
        b.setStyleSheet(fk_gui.BTN_GREEN)
        b.setToolTip('Grava %s, %s e %s nesta pasta (formato do SeaView)'
                     % (pp.PICKS_FILE, pp.DISP_FILE, pp.ASYM_FILE))
        b.clicked.connect(lambda _=False: self.save())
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

        self.fig = Figure(figsize=(15, 9.5), layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.tb = NavigationToolbar2QT(self.canvas, self)
        gs = self.fig.add_gridspec(2, 3, height_ratios=[1.15, 1],
                                   width_ratios=[1.0, 0.62, 0.42])
        self.ax_fc = self.fig.add_subplot(gs[0, 0])
        self.ax_dev = self.fig.add_subplot(gs[0, 1:])
        self.ax_tr = self.fig.add_subplot(gs[1, 0])
        self.ax_sp = self.fig.add_subplot(gs[1, 1])
        self.ax_rose = self.fig.add_subplot(gs[1, 2], projection='polar')
        self.cz = inversion_gui._ClickZoom(self.canvas, self.tb, self._click)
        lay.addWidget(self.tb)
        lay.addWidget(self.canvas, 1)

        r = QHBoxLayout()
        r.addWidget(QLabel('Par:'))
        self.sp_pair = QSpinBox()
        self.sp_pair.setRange(1, self.D['n'])
        self.sp_pair.setToolTip('Numero do par (traco de pares.cseis, em ordem de distancia)')
        self.sp_pair.valueChanged.connect(lambda v: self._goto(v - 1, spin=False))
        r.addWidget(self.sp_pair)
        for text, step, tip in (('<', -1, 'Par anterior com o status escolhido'),
                                ('>', 1, 'Proximo par com o status escolhido')):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, s=step: self._step(s))
            r.addWidget(b)
        r.addWidget(QLabel('  mostrar'))
        self.cb_show = QComboBox()
        self.cb_show.addItems(['todos'] + list(pp.STATUS))
        self.cb_show.setCurrentText('ok')
        r.addWidget(self.cb_show)
        self.l_pair = QLabel(' ')
        self.l_pair.setWordWrap(True)
        self.l_pair.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        r.addWidget(self.l_pair, 1)
        lay.addLayout(r)
        self.status = QLabel(' ')
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        fk_gui._uiFont(self, fk_gui.fontSize(self.mw))

    def _msg(self, text):
        self.status.setText(text)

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
        p['ref'] = self.cb_ref.currentData()
        p['fa'] = num(self.e_fa, 'f inicial', True) or 0.0
        p['fb'] = num(self.e_fb, 'f final', True) or 0.0
        p['pmf'] = self.ck_pmf.isChecked()
        p['tw'] = num(self.e_tw, 'Tw')
        p['tol'] = num(self.e_tol, 'tolerancia')
        p['rl_min'] = num(self.e_rlmin, 'r/lambda min')
        p['rl_max'] = num(self.e_rlmax, 'r/lambda max', True)
        p['snr'] = num(self.e_snr, 'SNR min')
        p['df'] = num(self.e_df, 'grade df')
        if p['tw'] <= 0 or p['tol'] <= 0 or p['df'] <= 0 or p['rl_min'] < 0:
            raise ValueError('Tw, tolerancia e grade precisam ser > 0, r/lambda min >= 0')
        return p

    def _saveCfg(self):
        cfg = self.mw.noiseSettings.setdefault('tomo', {})
        cfg['pairs'] = {k: self.p[k] for k in pp.DEFAULTS}
        if hasattr(self.mw, '_saveParams'):
            try:
                self.mw._saveParams()
            except Exception:                        # noqa: BLE001
                pass

    def apply(self):
        """ Enter in a field / a combo or check box changed: a new run if the
        reference, band, filter or Tw changed, else only reclassify """
        if self.res is None:
            return self.run()
        try:
            p = self._readParams()
        except ValueError as e:
            self._msg("<font color='#c00000'>%s</font>" % e)
            return
        if any(p[k] != self.res['p'].get(k) for k in pp.RUN_KEYS):
            return self.run()
        self.p = p
        pp.classify(self.res, p)
        self.saved = False
        self._saveCfg()
        self._summary()
        self._drawAll()

    # ------------------------------------------------------------ run
    def run(self):
        try:
            p = self._readParams()
        except ValueError as e:
            self._msg("<font color='#c00000'>%s</font>" % e)
            return
        try:
            ref = pp.reference(self.folder, p['ref'], p['fa'], p['fb'])
        except Exception as e:                       # noqa: BLE001
            self.l_ref.setText("<font color='#c00000'>%s</font>" % e)
            self._msg("<font color='#c00000'>Sem referencia: %s</font>" % e)
            return
        self._showRef(ref)
        n = self.D['n']
        prog = QProgressDialog('Filtro casado e zeros de J0 em %d pares...' % n, 'Cancelar',
                               0, n, self)
        prog.setWindowTitle(TITLE)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(400)

        def progress(i, tot):
            prog.setValue(i)
            QApplication.processEvents()
            return not prog.wasCanceled()
        t0 = time.time()
        try:
            res = pp.pickAll(self.D, ref, p, progress)
        except Exception as e:                       # noqa: BLE001
            prog.close()
            self._msg("<font color='#c00000'>Erro: %s</font>" % e)
            return
        prog.close()
        if res is None:
            self._msg('Cancelado.')
            return
        first = self.res is None
        self.res, self.ref, self.p = res, ref, p
        self.saved = False
        self._saveCfg()
        if first or not 0 <= self.cur < n:
            ok = np.flatnonzero(res['status'] == 'ok')
            self.cur = int(ok[np.argmax(res['n_acc'][ok])]) if len(ok) else 0
        self._summary(time.time() - t0)
        self._drawAll()

    def _showRef(self, ref):
        txt = ref['label']
        warn = list(ref['warn'])
        csv = os.path.join(self.folder, pp.CSV_FILE)
        cur = os.path.join(self.folder, pp.CURVE_FILE)
        if ref['source'] == 'modelo' and os.path.isfile(cur) and \
                os.path.getmtime(cur) > os.path.getmtime(csv) + 1.0:
            warn.append('a curva de referencia (%s) foi salva depois da inversao (%s): se mudou '
                        'os picks, inverta de novo' % (
                            time.strftime('%d/%m %H:%M', time.localtime(os.path.getmtime(cur))),
                            time.strftime('%d/%m %H:%M', time.localtime(os.path.getmtime(csv)))))
        if ref['source'] == 'curva' and ref['warn']:
            warn.append('modo fundamental de Scholte tem c decrescente com f: confira o pick '
                        '(clique direito apaga na janela da curva) ou use o modelo invertido')
        if warn:
            txt += "  <font color='#c00000'>Atencao: %s</font>" % '; '.join(warn)
        self.l_ref.setText(txt)

    def _summary(self, dt=None):
        res, p = self.res, self.p
        c = pp.statusCounts(res)
        rmax = pp.rlMax(p)
        acc = pp.accepted(res)
        txt = ('%d pares: <b>ok %d</b> (%d picks aceitos), SNR &lt; %g: %d, sem cruzamentos com '
               'r/&lambda; %g-%s: %d, longe da referencia (&gt; %g %%): %d.' % (
                   res['n'], c['ok'], int(acc.sum()), p['snr'], c['SNR'], p['rl_min'],
                   ('%.2f' % rmax) if np.isfinite(rmax) else 'sem limite',
                   c['sem_cruzamentos'], p['tol'], c['longe_da_referência']))
        if dt is not None:
            txt += ' %.1f s.' % dt
        txt += (' <b>Ainda nao salvo</b> (botao verde Salvar picks).' if not self.saved else ' Salvo.')
        zt = pp.zeroPairsText(self.D)
        if zt:
            txt += " <font color='#c00000'>%s</font>" % zt
        self._msg(txt)

    def _oldFiles(self):
        old = []
        for name in (pp.PICKS_FILE, pp.DISP_FILE, pp.ASYM_FILE):
            f = os.path.join(self.folder, name)
            if os.path.isfile(f):
                old.append('%s (%s)' % (name, time.strftime(
                    '%d/%m %H:%M', time.localtime(os.path.getmtime(f)))))
        if not old:
            return 'Picando os pares...'
        who = 'SEISPAS' if pp.isSeispasFile(os.path.join(self.folder, pp.DISP_FILE)) else \
            'SeaView ou versao anterior'
        return 'Ja existem nesta pasta: %s, de %s. "Salvar picks" substitui.' % (
            ', '.join(old), who)

    # ------------------------------------------------------------ plots
    def _drawAll(self):
        if self.res is None:
            return
        self._drawFC()
        self._drawDev()
        self._drawPair()
        fk_gui._fonts(self.fig, fk_gui.fontSize(self.mw))
        self.canvas.draw_idle()

    def _drawFC(self):
        ax, res, ref, p = self.ax_fc, self.res, self.ref, self.p
        fa, fb = ref['fa'], ref['fb']
        pad = 0.08 * (fb - fa)
        full = (fa - pad, fb + pad, 0.0, 1.6 * float(ref['c'].max()))
        view = self.cz.view(ax, full)
        if self._cb is not None:
            try:
                self._cb.remove()
            except Exception:                        # noqa: BLE001
                pass
            self._cb = None
        ax.clear()
        snr_ok = res['status'][res['pk_pair']] != 'SNR'
        tol = (res['pk_code'] == pp.TOL) & snr_ok
        acc = pp.accepted(res)
        ax.fill_between(ref['f'], ref['c'] * (1 - p['tol'] / 100.0),
                        ref['c'] * (1 + p['tol'] / 100.0), color='k', alpha=0.07, lw=0)
        ax.plot(res['pk_f'][tol], res['pk_c'][tol], '.', color='0.6', ms=3, rasterized=True,
                label='fora da tolerancia (%d)' % int(tol.sum()))
        rmax = pp.rlMax(p)
        sc = ax.scatter(res['pk_f'][acc], res['pk_c'][acc], c=res['pk_rl'][acc], s=7,
                        cmap='viridis', vmin=p['rl_min'],
                        vmax=rmax if np.isfinite(rmax) else max(5.0, p['rl_min'] + 1),
                        rasterized=True, label='aceitos (%d)' % int(acc.sum()))
        self._cb = self.fig.colorbar(sc, ax=ax, pad=0.01)
        self._cb.set_label('r/lambda')
        ax.plot(ref['f'], ref['c'], '-', color='k', lw=3, label='referencia')
        self._sel['fc'], = ax.plot([], [], 'o-', color='r', mfc='w', mec='r', ms=11, mew=2.5,
                                   lw=2, zorder=5, label='par escolhido')
        ax.set_xlabel('frequencia [Hz]')
        ax.set_ylabel('velocidade de fase [m/s]')
        ax.set_title('Picks aceitos -- %d de %d pares (%s)' % (
            int((res['status'] == 'ok').sum()), res['n'], self.sub))
        ax.grid(alpha=0.3)
        ax.legend(loc='upper right')
        self.cz.restore(ax, view)

    def _drawDev(self):
        ax, res, p = self.ax_dev, self.res, self.p
        full = (0.3, 40.0, -60.0, 60.0)
        view = self.cz.view(ax, full)
        ax.clear()
        m = (res['status'][res['pk_pair']] != 'SNR') & (res['pk_rl'] > 0)
        x = np.log10(res['pk_rl'][m])
        y = 100 * (res['pk_c'][m] / res['pk_cref'][m] - 1)
        H, xe, ye = np.histogram2d(x, y, bins=[150, 120],
                                   range=[[np.log10(full[0]), np.log10(full[1])],
                                          [full[2], full[3]]])
        ax.pcolormesh(10 ** xe, ye, np.log10(1 + H.T), cmap='Greys', shading='flat',
                      rasterized=True)
        ax.set_xscale('log')
        rl = np.logspace(np.log10(full[0]), np.log10(full[1]), 200)
        ax.plot(rl, 50 / rl, ':', color='tab:blue', lw=2.2, label='meio ramo de J0 = 1/(2 r/lambda)')
        ax.plot(rl, -50 / rl, ':', color='tab:blue', lw=2.2)
        ax.axhline(p['tol'], color='r', ls='--', lw=2, label='tolerancia %g %%' % p['tol'])
        ax.axhline(-p['tol'], color='r', ls='--', lw=2)
        ax.axvline(p['rl_min'], color='tab:green', ls='--', lw=2,
                   label='r/lambda %g a %s' % (p['rl_min'], ('%.2f' % pp.rlMax(p))
                                               if np.isfinite(pp.rlMax(p)) else 'sem limite'))
        if np.isfinite(pp.rlMax(p)):
            ax.axvline(pp.rlMax(p), color='tab:green', ls='--', lw=2)
        self._sel['dev'], = ax.plot([], [], 'o', color='r', mfc='w', mec='r', ms=10, mew=2.5,
                                    zorder=5)
        # at a crossing r/lambda = z_n / 2 pi: one stripe per zero of J0
        for n, z in enumerate(pp.j0Zeros()[:14], 1):
            x = z / (2 * np.pi)
            if full[0] < x < full[1] and (n <= 8 or n % 2 == 0):
                ax.text(x, full[3] * 0.97, 'z%d' % n, ha='center', va='top', color='tab:purple',
                        fontsize=max(fk_gui.fontSize(self.mw) - 3, 6))
        ax.set_xlabel('r/lambda = r f / c  (= z_n / 2 pi no zero n de J0)')
        ax.set_ylabel('c / c_ref - 1 [%]')
        ax.set_title('Desvio da referencia (todos os cruzamentos, pares com SNR ok)')
        ax.legend(loc='lower right')
        self.cz.restore(ax, view)

    def _pairSlice(self, k):
        start, stop = self.res['slices']
        return slice(start[k], stop[k])

    def _drawPair(self):
        res, D, k = self.res, self.D, self.cur
        s = self._pairSlice(k)
        f, c, cr = res['pk_f'][s], res['pk_c'][s], res['pk_cref'][s]
        code, rl, nn = res['pk_code'][s], res['pk_rl'][s], res['pk_n'][s]
        use = (code == pp.OK) & (res['status'][k] == 'ok')
        self._sel['fc'].set_data(f[use], c[use])
        self._sel['dev'].set_data(rl, 100 * (c / cr - 1))
        det = pp.pairDetail(D, k, self.ref, self.res['p'])
        ax = self.ax_tr
        ax.clear()
        lo, hi = det['win']
        for a, b in ((lo, hi), (-hi, -lo)):
            ax.axvspan(a, b, color='gold', alpha=0.25, lw=0)
        sc = np.abs(det['bp']).max() or 1.0
        ax.plot(det['lag'], det['bp'] / sc, color='0.45', lw=1.2, label='filtrada na banda')
        ax.plot(det['lag'], det['filt'] / sc, color='r', lw=2.2,
                label='filtro casado' if res['p']['pmf'] else 'filtrada (sem filtro casado)')
        tm = min(det['lag'][-1], hi + 15)
        ax.set_xlim(-tm, tm)
        ax.set_xlabel('lag [s]  (> 0: de A para B)')
        ax.set_ylabel('amplitude')
        ax.set_title('Correlacao do par %d: %d/%d x %d/%d, r = %.0f m' % (
            D['trc'][k], D['la'][k], D['ra'][k], D['lb'][k], D['rb'][k], D['r'][k]))
        ax.grid(alpha=0.3)
        ax.legend(loc='upper right')
        ax = self.ax_sp
        ax.clear()
        x = det['reS'] / (np.abs(det['reS']).max() or 1.0)
        j0 = det['j0'] / (np.abs(det['j0']).max() or 1.0)
        ax.axhline(0, color='0.5', lw=1)
        ax.plot(det['f'], x, color='k', lw=2.2, label='Re S(f) do par')
        ax.plot(det['f'], j0, '--', color='tab:blue', lw=1.8, label='J0(2 pi f r / c_ref)')
        z = np.zeros_like(f)
        for m, mk, col, lbl in ((use, 'o', 'tab:green', 'aceito'),
                                ((code == pp.TOL) | ((code == pp.OK) & ~use), 'x', 'r',
                                 'fora da tolerancia'),
                                ((code == pp.CLOSE) | (code == pp.SEQ), 'D', 'tab:orange',
                                 'espurio (espacamento ou sequencia)'),
                                ((code == pp.RL_MIN) | (code == pp.RL_MAX), '|', '0.5',
                                 'fora de r/lambda')):
            if m.any():
                ax.plot(f[m], z[m], mk, color=col, ms=11, mew=2.5, mfc='none' if mk == 'o'
                        else col, label=lbl)
        ax.set_xlim(det['f'][0], det['f'][-1])
        ax.set_ylim(-1.15, 1.15)
        ax.set_xlabel('frequencia [Hz]')
        ax.set_ylabel('normalizado')
        ax.set_title('Re S(f): status %s, SNR %.1f' % (res['status'][k], det['snr']))
        ax.grid(alpha=0.3)
        ax.legend(loc='upper right', ncol=2)
        acc_txt = ', '.join('%.3f Hz %.0f m/s (z%d, r/lambda %.1f)' % (a, b, n, q)
                            for a, b, n, q in zip(f[use], c[use], nn[use], rl[use]))
        self.l_pair.setText('par %d: %d/%d x %d/%d, %.0f m, azim %.1f, SNR %.1f, assimetria '
                            '%+.2f, <b>%s</b>%s' % (
                                D['trc'][k], D['la'][k], D['ra'][k], D['lb'][k], D['rb'][k],
                                D['r'][k], D['azim'][k], det['snr'], det['asym'],
                                res['status'][k], (' -- ' + acc_txt) if acc_txt else ''))
        self._drawRose()

    def _drawRose(self):
        """ Rose of the causal / acausal asymmetry (pp.asymRose), with the
        selected pair """
        ax, res, D, k = self.ax_rose, self.res, self.D, self.cur
        ax.clear()
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)                 # azimuth, clockwise from north
        th, frac, cnt = pp.asymRose(D, res, self.p)
        ok = cnt > 0
        if ok.any():
            ax.bar(np.radians(th[ok]), frac[ok], width=np.radians(pp.ROSE_WIDTH) * 0.92,
                   color=np.where(frac[ok] > 0.5, '#c0392b', '#2e6fb7'), alpha=0.8,
                   edgecolor='k', lw=0.4, zorder=2)
            tt = np.radians(np.r_[th, th[0]])
            ax.plot(tt, np.r_[cnt, cnt[0]] / cnt.max(), color='0.45', lw=1.2, zorder=3)
        ax.plot(np.linspace(0, 2 * np.pi, 181), np.full(181, 0.5), '--', color='k', lw=1.4,
                zorder=3)
        a = res['asym'][k]
        if np.isfinite(a):                         # A > 0: from A to B, arriving from azim + 180
            d = np.radians((D['azim'][k] + (180.0 if a >= 0 else 0.0)) % 360)
            fr = 0.5 * (1 + abs(a))
            ax.plot([d, d], [0, fr], color='k', lw=2.5, zorder=4)
            ax.plot([d], [fr], 'o', mfc='w', mec='k', ms=8, mew=2, zorder=5)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75])
        ax.set_yticklabels(['', '0.5', ''])
        ax.grid(alpha=0.35)
        if ok.any() and np.isfinite(frac).any():
            j = int(np.nanargmax(frac))
            fm = frac[j]
            ax.set_title('Energia por direcao de chegada, (1 + A)/2\nmaior: %.0f-%.0f graus, %.2f '
                         '(%.1fx o lado oposto)' % (th[j] - pp.ROSE_WIDTH / 2,
                                                    th[j] + pp.ROSE_WIDTH / 2, fm,
                                                    fm / max(1 - fm, 1e-6)))
        else:
            ax.set_title('Energia por direcao de chegada: sem pares')

    # ------------------------------------------------------------ navigation
    def _goto(self, k, spin=True):
        if self.res is None or not 0 <= k < self.D['n']:
            return
        self.cur = int(k)
        if spin:
            self.sp_pair.blockSignals(True)
            self.sp_pair.setValue(self.cur + 1)
            self.sp_pair.blockSignals(False)
        self._drawPair()
        fk_gui._fonts(self.fig, fk_gui.fontSize(self.mw))
        self.canvas.draw_idle()

    def _step(self, step):
        if self.res is None:
            return
        want = self.cb_show.currentText()
        idx = np.arange(self.D['n']) if want == 'todos' else \
            np.flatnonzero(self.res['status'] == want)
        if not len(idx):
            self._msg('Nenhum par com status %s.' % want)
            return
        if step > 0:
            nxt = idx[idx > self.cur]
            k = nxt[0] if len(nxt) else idx[0]
        else:
            prv = idx[idx < self.cur]
            k = prv[-1] if len(prv) else idx[-1]
        self._goto(int(k))

    def _click(self, ev):
        res = self.res
        if res is None or ev.button != 1:
            return
        if ev.inaxes is self.ax_fc:
            m = pp.accepted(res)
            pts = np.c_[res['pk_f'][m], res['pk_c'][m]]
        elif ev.inaxes is self.ax_dev:
            m = (res['status'][res['pk_pair']] != 'SNR') & (res['pk_rl'] > 0)
            pts = np.c_[res['pk_rl'][m], 100 * (res['pk_c'][m] / res['pk_cref'][m] - 1)]
        else:
            return
        if not len(pts):
            return
        xy = ev.inaxes.transData.transform(pts)
        d = np.hypot(xy[:, 0] - ev.x, xy[:, 1] - ev.y)
        j = int(np.argmin(d))
        if d[j] > 20:
            return
        self._goto(int(res['pk_pair'][np.flatnonzero(m)[j]]))

    # ------------------------------------------------------------ files
    def save(self, quiet=False):
        """ picks_pares / dispersao_pares / assimetria_pares; a box confirms
        it unless quiet. True if saved. """
        if self.res is None:
            return False
        disp = os.path.join(self.folder, pp.DISP_FILE)
        if os.path.isfile(disp) and not pp.isSeispasFile(disp):
            names = [n for n in (pp.PICKS_FILE, pp.DISP_FILE, pp.ASYM_FILE)
                     if os.path.isfile(os.path.join(self.folder, n))]
            ans = QMessageBox.question(
                self, TITLE, 'Substituir os arquivos do SeaView (ou de versao anterior) nesta '
                'pasta?\n\n%s\n\nEles foram feitos com outros pares; os novos usam %s.'
                % ('\n'.join('%s  (%s)' % (n, time.strftime('%d/%m %H:%M', time.localtime(
                    os.path.getmtime(os.path.join(self.folder, n))))) for n in names),
                   pp.PAIRS_FILE), QMessageBox.Yes | QMessageBox.No)
            if ans != QMessageBox.Yes:
                return False
        t = time.time()
        try:
            paths = pp.write(self.folder, self.D, self.res)
        except Exception as e:                       # noqa: BLE001
            QMessageBox.warning(self, TITLE, 'Nao consegui gravar:\n%s' % e)
            return False
        self.saved = True
        self._summary()
        txt = self.status.text() + ' Gravados: %s.' % ', '.join(os.path.basename(x) for x in paths)
        stale = pp.staleQC(self.folder, t)
        if stale:
            txt += (" <font color='#c00000'>%s sao de picks anteriores (a numeracao dos pares "
                    "pode ser outra): refaca o QC.</font>" % ', '.join(stale))
        self._msg(txt)
        if not quiet:
            c = pp.statusCounts(self.res)
            QMessageBox.information(
                self, TITLE, 'Picks por par salvos as %s em %s:\n\n%s\n\n%d de %d pares ok '
                '(%d picks aceitos).%s\n\nProximo passo: 1 - Bessel > Mapas c(x, y, f) e Vs 3D '
                '(Inverter mapas).' % (
                    time.strftime('%H:%M:%S'), self.folder,
                    '\n'.join(os.path.basename(x) for x in paths), c['ok'], self.res['n'],
                    int(pp.accepted(self.res).sum()),
                    ('\n\nAtencao: %s sao de picks anteriores: refaca o QC.' % ', '.join(stale))
                    if stale else ''))
        return True

    def savePng(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Salvar PNG',
                                              os.path.join(self.folder, 'picks_pares.png'),
                                              'PNG (*.png)',
                                              options=QFileDialog.DontUseNativeDialog)
        if path:
            self.fig.savefig(path, dpi=150)
            self._msg('Salvo: %s' % path)

    def closeEvent(self, ev):
        if self.res is not None and not self.saved:
            ans = QMessageBox.question(
                self, TITLE, 'Os picks por par nao foram salvos. Salvar agora?',
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if ans == QMessageBox.Cancel or (ans == QMessageBox.Save and not self.save(quiet=True)):
                ev.ignore()
                return
        ev.accept()
