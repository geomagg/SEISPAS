"""
SW Inversion > Inversao de Vs > 2 - FTAN > Picks de velocidade de grupo
por par: group velocity of the Scholte fundamental mode for every pair of a
subarray from the envelope peak of narrow-band filters (ftan.py), guided by
the reference curve. QC plots (with the Bessel phase picks of the same
pairs), the FTAN diagram of each pair, and the files picks_grupo_pares.txt
and grupo_pares.txt.
"""

import os
import time

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                             QComboBox, QSpinBox, QFileDialog, QMessageBox,
                             QProgressDialog, QSizePolicy, QApplication)

import fk_gui
import inversion_gui
import pairpick as pp
import ftan

TITLE = 'FTAN: velocidade de grupo por par'

HELP = """
<h3>FTAN: velocidade de grupo por par</h3>
<p>Segundo metodo da <b>Inversao de Vs</b> (1 - Bessel, 2 - FTAN, 3 - Minigather).
Mede a <b>velocidade de grupo</b> U(f) do modo fundamental de Scholte em cada par do
subarranjo (<code>pares.cseis</code>), pelo pico da envoltoria, guiado pela curva de
referencia. O Bessel mede a velocidade de fase pelos zeros de J0; as duas medidas sao
independentes.</p>

<h4>Fisica</h4>
<ul>
<li><b>FTAN</b> (frequency-time analysis: Dziewonski, Bloch e Landisman 1969;
Levshin et al. 1972; Bensen et al. 2007). A correlacao simetrica do par (lado causal
mais o acausal invertido) passa por filtros gaussianos estreitos
G = exp(-&alpha; ((f - f0)/f0)<sup>2</sup>), em 41 frequencias da banda.</li>
<li><b>Envoltoria</b>: o modulo do sinal analitico de cada traco filtrado. Num pacote
de banda estreita a envoltoria anda com a velocidade de grupo U = d&omega;/dk (as
oscilacoes dentro dela, com a de fase). O pico chega em t<sub>g</sub> = r/U.</li>
<li><b>Frequencia instantanea</b>: o pico pertence a frequencia instantanea ali
(d fase/dt / 2&pi;), nao a f0. A inclinacao do espectro a desloca; U e dado nela.</li>
<li><b>Janela</b>: t<sub>ref</sub> (1 &plusmn; tol), com t<sub>ref</sub> = r/U<sub>ref</sub>
(U da referencia). Os modos guiados (U acima de ~1000 m/s) ficam fora. A janela e
simetrica no tempo, para o maximo de puro ruido nao puxar U para lento ou rapido.</li>
<li><b>Sem filtro casado</b>: janelar o traco comprimido so guarda tempos de grupo
perto da referencia, o que puxaria U para U<sub>ref</sub>.</li>
</ul>

<h4>Limites</h4>
<ul>
<li><b>Atraso minimo</b>, em periodos: n = r f0 / U<sub>ref</sub>(f0) &ge; 3. A envoltoria
tem &plusmn;&radic;&alpha;/&pi; periodos (1,4 com &alpha; = 20). Com menos periodos ela encosta
no lag zero e o pico sai cedo (U rapido demais): no S1, +6 % com 1-2 periodos e 0 com
3-4. A regra "r &ge; 3&lambda;" (Bensen et al. 2007) e esta com U ~ c. A Scholte tem
U ~ 0,46 c, entao aqui basta r/&lambda; ~ 1,4. O atraso e o da referencia, nao o medido,
para o criterio nao preferir picks lentos.</li>
<li><b>Janela dentro da correlacao</b>: com a janela cortada pelo fim do lag (82,7 s no
S1) perde-se o lado lento; filtro rejeitado.</li>
<li><b>Pico na borda da janela</b>: o maximo esta fora dela; rejeitado.</li>
<li><b>Frequencia instantanea</b> a mais de 1/&radic;&alpha; de f0 (fora do filtro): buraco
no espectro; rejeitado.</li>
<li><b>SNR</b>: pico da envoltoria / rms do traco filtrado fora da janela. No S1 o
espalhamento de U/U<sub>ref</sub> cai de &plusmn;16 % (SNR 2-3) para &plusmn;11 % (4-5) e
&plusmn;8 % (5-8).</li>
<li><b>&alpha;</b>: maior = filtro mais estreito em f e envoltoria mais longa no tempo
(precisa de mais atraso). No S1, &alpha; 10 a 40 dao o mesmo U com atraso &ge; 3-4
periodos.</li>
<li>U e ~2x mais sensivel que c a estrutura (depende de dc/df): o espalhamento entre
pares e maior que no Bessel.</li>
</ul>

<h4>Graficos</h4>
<ul>
<li><b>f-U</b>: picks aceitos de todos os pares (cor = atraso em periodos),
referencia (preto) e mediana dos pares na grade (branco).</li>
<li><b>Desvio x atraso</b>: U/U<sub>ref</sub> - 1 de todos os picks com pico valido e
SNR ok, contra o atraso da referencia; linha laranja = mediana. Mostra o vies com
poucos periodos (escolha do atraso minimo) e os limites da janela.</li>
<li><b>Diagrama FTAN do par</b>: envoltoria de cada filtro (normalizada a 1 por
frequencia) contra U = r/t. Branco tracejado = U da referencia; pontilhado = janela;
circulos = picks aceitos, x = rejeitados; sombra = atraso abaixo do minimo ou janela
alem da correlacao.</li>
<li><b>Comparacao com o Bessel</b>: nos mesmos pares e frequencias, correlacao de
postos (Spearman) entre ln(U/U<sub>ref</sub>) do FTAN e ln(c/c<sub>ref</sub>) do
<code>dispersao_pares.txt</code>. Positiva = as duas medidas, independentes, veem a
mesma estrutura no caminho. No S1: +0,5 a +0,6 em 0,28-0,32 Hz; ~0 em 0,20 Hz (pares
curtos demais para o FTAN ali).</li>
</ul>

<h4>Uso</h4>
<ul>
<li><b>Picar todos os pares</b>: refaz tudo. Mudar referencia, banda, &alpha; ou janela
tambem refaz. Atraso minimo, SNR e grade so reclassificam (instantaneo).</li>
<li><b>Par</b>: numero, &lt; &gt; (filtrando pelo status escolhido), ou clique num ponto
dos graficos de cima. A roda do mouse da zoom.</li>
<li><b>Salvar picks</b> (verde; confirma numa caixa) grava:
  <ul>
  <li><code>picks_grupo_pares.txt</code>: cada pick aceito (f0, frequencia instantanea,
  U, U<sub>ref</sub>, tempo de grupo, atraso, SNR).</li>
  <li><code>grupo_pares.txt</code>: U de cada par na grade de frequencias, no mesmo
  layout do <code>dispersao_pares.txt</code> (linear entre picks aceitos de filtros
  vizinhos; NaN = sem valor). E a entrada da tomografia de grupo (proximo passo).</li>
  </ul></li>
</ul>
"""


class FtanWindow(QWidget):
    """ One window per subarray folder """

    def __init__(self, mw, folder):
        super().__init__(None, Qt.Window)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.mw = mw
        self.folder = os.path.abspath(folder)
        self.sub = os.path.basename(self.folder)
        cfg = mw.noiseSettings.setdefault('tomo', {})
        self.p = dict(ftan.DEFAULTS, **cfg.get('ftan', {}))
        if self.p['ref'] == 'modelo' and not os.path.isfile(
                os.path.join(self.folder, pp.CSV_FILE)):
            self.p['ref'] = 'curva'
        self.D = pp.loadPairs(self.folder)
        self.res = self.ref = self.cmp = None
        self.g = self.V = None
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
        self.cb_ref.setToolTip('Modelo invertido: U do modo fundamental do modelo de '
                               'inversao_vs.csv. Curva: U dos picks de curva_referencia.txt')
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
        self.e_alpha = self._edit(p['alpha'], 5, 'Filtro gaussiano exp(-alpha ((f - f0)/f0)^2): '
                                  'largura relativa 1/sqrt(alpha); maior = mais estreito em f e '
                                  'envoltoria mais longa no tempo')
        self.e_tol = self._edit(p['tol'], 5, 'Janela de busca do pico: t_ref (1 -/+ tol), '
                                't_ref = r / U_ref [%]')
        self.e_nmin = self._edit(p['nmin'], 5, 'Atraso minimo do grupo em periodos, '
                                 'r f0 / U_ref(f0): abaixo, a envoltoria encosta no lag zero e '
                                 'o pico sai cedo')
        self.e_snr = self._edit(p['snr'], 5, 'SNR minimo do pick (pico da envoltoria / rms do '
                                'traco filtrado fora da janela)')
        self.e_df = self._edit(p['df'], 6, 'Passo da grade de frequencias de grupo_pares.txt [Hz]')
        for lbl, w in (('alpha', self.e_alpha), ('  janela +- [%]', self.e_tol),
                       ('  atraso min [periodos]', self.e_nmin), ('  SNR min', self.e_snr),
                       ('  grade df [Hz]', self.e_df)):
            r.addWidget(QLabel(lbl))
            r.addWidget(w)
        self.l_rl = QLabel(' ')
        r.addWidget(self.l_rl)
        r.addStretch(1)
        lay.addLayout(r)

        r = QHBoxLayout()
        b = QPushButton('Picar todos os pares')
        b.setStyleSheet(fk_gui.BTN_BLUE)
        b.setToolTip('Filtros gaussianos e pico da envoltoria em todos os pares de pares.cseis')
        b.clicked.connect(lambda _=False: self.run())
        r.addWidget(b)
        b = QPushButton('Salvar picks')
        b.setStyleSheet(fk_gui.BTN_GREEN)
        b.setToolTip('Grava %s e %s nesta pasta' % (ftan.PICKS_FILE, ftan.GROUP_FILE))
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
        gs = self.fig.add_gridspec(2, 3, height_ratios=[1.1, 1], width_ratios=[1.0, 0.62, 0.62])
        self.ax_fu = self.fig.add_subplot(gs[0, 0])
        self.ax_dev = self.fig.add_subplot(gs[0, 1:])
        self.ax_ft = self.fig.add_subplot(gs[1, :2])
        self.ax_cmp = self.fig.add_subplot(gs[1, 2])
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
        self.cb_show.addItems(['todos'] + list(ftan.STATUS))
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
        p['alpha'] = num(self.e_alpha, 'alpha')
        p['tol'] = num(self.e_tol, 'janela')
        p['nmin'] = num(self.e_nmin, 'atraso min')
        p['snr'] = num(self.e_snr, 'SNR min')
        p['df'] = num(self.e_df, 'grade df')
        if p['alpha'] <= 0 or p['df'] <= 0 or p['nmin'] < 0:
            raise ValueError('alpha e grade precisam ser > 0, atraso min >= 0')
        if not 0 < p['tol'] < 90:
            raise ValueError('janela: entre 0 e 90 %')
        return p

    def _saveCfg(self):
        cfg = self.mw.noiseSettings.setdefault('tomo', {})
        cfg['ftan'] = {k: self.p[k] for k in ftan.DEFAULTS}
        if hasattr(self.mw, '_saveParams'):
            try:
                self.mw._saveParams()
            except Exception:                        # noqa: BLE001
                pass

    def apply(self):
        """ Enter in a field / the combo changed: a new run if the reference,
        band, alpha or window changed, else only reclassify """
        if self.res is None:
            return self.run()
        try:
            p = self._readParams()
        except ValueError as e:
            self._msg("<font color='#c00000'>%s</font>" % e)
            return
        if any(p[k] != self.res['p'].get(k) for k in ftan.RUN_KEYS):
            return self.run()
        self.p = p
        ftan.classify(self.res, p)
        self._derived()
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
        self.l_ref.setText(ref['label'] + (("  <font color='#c00000'>Atencao: %s</font>"
                                            % '; '.join(ref['warn'])) if ref['warn'] else ''))
        n = self.D['n']
        prog = QProgressDialog('FTAN em %d pares...' % n, 'Cancelar', 0, n, self)
        prog.setWindowTitle(TITLE)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(400)

        def progress(i, tot):
            prog.setValue(i)
            QApplication.processEvents()
            return not prog.wasCanceled()
        t0 = time.time()
        try:
            res = ftan.pickAll(self.D, ref, p, progress)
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
        self._derived()
        self.saved = False
        self._saveCfg()
        if first or not 0 <= self.cur < n:
            ok = np.flatnonzero(res['status'] == 'ok')
            self.cur = int(ok[np.argmax(res['n_acc'][ok])]) if len(ok) else 0
            self.sp_pair.blockSignals(True)
            self.sp_pair.setValue(self.cur + 1)
            self.sp_pair.blockSignals(False)
        self._summary(time.time() - t0)
        self._drawAll()

    def _derived(self):
        """ Grid values, their median and the Bessel comparison """
        res = self.res
        self.g = ftan.grid(res)
        self.V = ftan.gridValues(res, self.g)
        self.med, self.cnt = ftan.gridMedian(res, self.g, self.V)
        try:
            self.cmp = ftan.compareBessel(self.folder, self.D, res, self.g, self.V)
        except Exception as e:                       # noqa: BLE001
            self.cmp = dict(error=str(e))
        # r/lambda equivalent of the minimum delay: r f / c = n U / c
        q = res['Uref'] / self.ref['c']
        self.l_rl.setText('  (= r/lambda %.1f a %.1f)' % (self.p['nmin'] * q.min(),
                                                           self.p['nmin'] * q.max()))

    def _summary(self, dt=None):
        res, p = self.res, self.p
        c = ftan.statusCounts(res)
        acc = ftan.accepted(res)
        txt = ('%d pares: <b>ok %d</b> (%d picks aceitos em %d filtros), SNR &lt; %g: %d, sem '
               'pico na janela: %d, atraso &lt; %g periodos ou janela alem da correlacao: %d.' % (
                   res['n'], c['ok'], int(acc.sum()), len(res['f0']), p['snr'], c['SNR'],
                   c['sem_pico'], p['nmin'], c['geometria']))
        if dt is not None:
            txt += ' %.1f s.' % dt
        txt += (' <b>Ainda nao salvo</b> (botao verde Salvar picks).' if not self.saved else ' Salvo.')
        zt = pp.zeroPairsText(self.D)
        if zt:
            txt += " <font color='#c00000'>%s</font>" % zt
        self._msg(txt)

    def _oldFiles(self):
        old = []
        for name in (ftan.PICKS_FILE, ftan.GROUP_FILE):
            f = os.path.join(self.folder, name)
            if os.path.isfile(f):
                old.append('%s (%s)' % (name, time.strftime(
                    '%d/%m %H:%M', time.localtime(os.path.getmtime(f)))))
        if not old:
            return 'FTAN nos pares...'
        return 'Ja existem nesta pasta: %s. "Salvar picks" substitui.' % ', '.join(old)

    # ------------------------------------------------------------ plots
    def _drawAll(self):
        if self.res is None:
            return
        self._drawFU()
        self._drawDev()
        self._drawCmp()
        self._drawPair()
        fk_gui._fonts(self.fig, fk_gui.fontSize(self.mw))
        self.canvas.draw_idle()

    def _umax(self):
        return 1.6 * float(np.max(self.res['Uref']))

    def _drawFU(self):
        ax, res, ref, p = self.ax_fu, self.res, self.ref, self.p
        fa, fb = ref['fa'], ref['fb']
        pad = 0.06 * (fb - fa)
        full = (fa - pad, fb + pad, 0.0, self._umax())
        view = self.cz.view(ax, full)
        if self._cb is not None:
            try:
                self._cb.remove()
            except Exception:                        # noqa: BLE001
                pass
            self._cb = None
        ax.clear()
        acc = ftan.accepted(res)
        sc = ax.scatter(res['fi'][acc], res['U'][acc], c=res['nref'][acc], s=4,
                        cmap='viridis', vmin=p['nmin'], vmax=max(4 * p['nmin'], p['nmin'] + 5),
                        alpha=0.5, lw=0, rasterized=True,
                        label='aceitos (%d)' % int(acc.sum()))
        self._cb = self.fig.colorbar(sc, ax=ax, pad=0.01)
        self._cb.set_label('atraso [periodos]')
        ax.plot(ref['f'], res['Uref'], '-', color='k', lw=3, label='U da referencia')
        ok = np.isfinite(self.med)
        ax.plot(self.g[ok], self.med[ok], 'o-', color='w', mec='k', mew=1.5, ms=7, lw=2.5,
                path_effects=fk_gui._thick(2.5), label='mediana dos pares (grade)')
        self._sel['fu'], = ax.plot([], [], 'o-', color='r', mfc='w', mec='r', ms=8, mew=2,
                                   lw=2, zorder=5, label='par escolhido')
        ax.set_xlabel('frequencia (instantanea) [Hz]')
        ax.set_ylabel('velocidade de grupo [m/s]')
        ax.set_title('Picks aceitos -- %d de %d pares (%s)' % (
            int((res['status'] == 'ok').sum()), res['n'], self.sub))
        ax.grid(alpha=0.3)
        ax.legend(loc='upper right')
        self.cz.restore(ax, view)

    def _devMask(self):
        code = self.res['code']
        return (code == ftan.OK) | (code == ftan.DELAY)

    def _drawDev(self):
        ax, res, p = self.ax_dev, self.res, self.p
        full = (0.3, 40.0, -50.0, 60.0)
        view = self.cz.view(ax, full)
        ax.clear()
        m = self._devMask() & (res['nref'] > 0)
        x = res['nref'][m].astype(float)
        y = 100 * (res['U'][m] / res['uref'][m] - 1)
        H, xe, ye = np.histogram2d(np.log10(x), y, bins=[150, 110],
                                   range=[[np.log10(full[0]), np.log10(full[1])],
                                          [full[2], full[3]]])
        ax.pcolormesh(10 ** xe, ye, np.log10(1 + H.T), cmap='Greys', shading='flat',
                      rasterized=True)
        ax.set_xscale('log')
        edges = np.logspace(np.log10(full[0]), np.log10(full[1]), 25)
        xm, ym = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            s = (x >= a) & (x < b)
            if s.sum() >= 30:
                xm.append(np.sqrt(a * b))
                ym.append(np.median(y[s]))
        ax.plot(xm, ym, 'o-', color='tab:orange', lw=2.5, ms=6, label='mediana')
        tol = p['tol'] / 100.0
        lo, hi = 100 * (1 / (1 + tol) - 1), 100 * (1 / (1 - tol) - 1)
        ax.axhline(lo, color='r', ls='--', lw=2, label='janela t_ref +-%g %%' % p['tol'])
        ax.axhline(hi, color='r', ls='--', lw=2)
        ax.axhline(0, color='k', lw=1)
        ax.axvline(p['nmin'], color='tab:green', ls='--', lw=2,
                   label='atraso minimo %g periodos' % p['nmin'])
        self._sel['dev'], = ax.plot([], [], 'o', color='r', mfc='w', mec='r', ms=9, mew=2.2,
                                    zorder=5)
        ax.set_xlabel('atraso do grupo da referencia [periodos] = r f0 / U_ref')
        ax.set_ylabel('U / U_ref - 1 [%]')
        ax.set_title('Desvio da referencia (picks com pico valido e SNR ok)')
        ax.legend(loc='upper right')
        self.cz.restore(ax, view)

    def _drawCmp(self):
        ax, cmp = self.ax_cmp, self.cmp
        ax.clear()
        g = self.g
        if cmp is None or 'error' in cmp:
            ax.text(0.5, 0.5, 'Sem dispersao_pares.txt nesta pasta:\nfaca os Picks por par '
                    '(1 - Bessel)\npara comparar' if cmp is None else
                    'Nao consegui ler o Bessel:\n%s' % cmp['error'],
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_axis_off()
            return
        ax.set_axis_on()
        ok = np.isfinite(cmp['rho'])
        ax.axhline(0, color='k', lw=1)
        ax.plot(g[ok], cmp['rho'][ok], 'o-', color='tab:purple', lw=2.5, ms=8,
                label='correlacao FTAN x Bessel')
        ax.set_ylim(-0.3, 1.0)
        ax.set_xlim(g[0] - 0.01, g[-1] + 0.01)
        ax.set_xlabel('frequencia [Hz]')
        ax.set_ylabel('correlacao de postos (Spearman)')
        ax.set_title('Mesmos pares: ln(U/U_ref) x ln(c/c_ref)\n(Bessel: %s)'
                     % os.path.basename(cmp['path']))
        ax.grid(alpha=0.3)
        ax2 = ax.twinx()
        ax2.bar(g, cmp['n'], width=0.6 * (g[1] - g[0]) if len(g) > 1 else 0.01, color='0.6',
                alpha=0.35, zorder=0)
        ax2.set_ylabel('pares com as duas medidas')
        ax2.set_ylim(0, 3.0 * max(cmp['n'].max(), 1))
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.legend(loc='upper right')

    def _drawPair(self):
        res, D, k = self.res, self.D, self.cur
        acc = ftan.accepted(res)[k]
        fi, U = res['fi'][k], res['U'][k]
        self._sel['fu'].set_data(fi[acc], U[acc])
        m = self._devMask()[k]
        self._sel['dev'].set_data(res['nref'][k][m], 100 * (U[m] / res['uref'][k][m] - 1))
        umax = self._umax()
        det = ftan.pairDetail(D, k, self.ref, res['p'], umax)
        ax = self.ax_ft
        full = (det['f0'][0], det['f0'][-1], 0.0, umax)
        view = self.cz.view(ax, full)
        ax.clear()
        f0 = det['f0']
        fe = np.r_[f0[0], np.sqrt(f0[1:] * f0[:-1]), f0[-1]]
        du = det['u'][1] - det['u'][0]
        ue = np.r_[det['u'] - du / 2, det['u'][-1] + du / 2]
        ax.pcolormesh(fe, ue, det['env'].T, cmap='magma', vmin=0, vmax=1, shading='flat',
                      rasterized=True)
        ax.plot(self.ref['f'], res['Uref'], '--', color='w', lw=2.5, label='U da referencia')
        ax.plot(f0, det['ulo'], ':', color='w', lw=2, label='janela')
        ax.plot(f0, np.minimum(det['uhi'], umax), ':', color='w', lw=2)
        bad = (det['nref'] < res['p']['nmin']) | det['nowin']
        if bad.any():
            for j in np.flatnonzero(bad):
                ax.axvspan(fe[j], fe[j + 1], color='k', alpha=0.45, lw=0)
        code = res['code'][k]
        rej = ~acc & np.isfinite(U) & (code != ftan.DELAY) & (code != ftan.NOWIN)
        ax.plot(fi[acc], U[acc], 'o', mfc='none', mec='c', ms=9, mew=2.2, label='aceito')
        if rej.any():
            ax.plot(fi[rej], U[rej], 'x', color='0.75', ms=8, mew=2, label='rejeitado')
        ax.set_xlabel('frequencia [Hz]  (sombra: atraso < %g periodos ou janela alem da '
                      'correlacao)' % res['p']['nmin'])
        ax.set_ylabel('U = r / t [m/s]')
        ax.set_title('Diagrama FTAN do par %d: %d/%d x %d/%d, r = %.0f m, status %s' % (
            D['trc'][k], D['la'][k], D['ra'][k], D['lb'][k], D['rb'][k], D['r'][k],
            ftan.STATUS_TXT[res['status'][k]]))
        ax.legend(loc='upper right', ncol=4, facecolor='0.25', edgecolor='0.6', labelcolor='w',
                  framealpha=0.85)
        self.cz.restore(ax, view)
        sn = res['pair_snr'][k]
        txt = ', '.join('%.3f Hz %.0f m/s' % (a, b) for a, b in zip(fi[acc], U[acc]))
        if len(txt) > 400:
            txt = txt[:400] + '...'
        self.l_pair.setText('par %d: %d/%d x %d/%d, %.0f m, azim %.1f, %d picks aceitos, SNR '
                            'max %s, <b>%s</b>%s' % (
                                D['trc'][k], D['la'][k], D['ra'][k], D['lb'][k], D['rb'][k],
                                D['r'][k], D['azim'][k], int(acc.sum()),
                                ('%.1f' % sn) if np.isfinite(sn) else '-', res['status'][k],
                                (' -- ' + txt) if txt else ''))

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
        if ev.inaxes is self.ax_fu:
            m = ftan.accepted(res)
            pts = np.c_[res['fi'][m], res['U'][m]]
        elif ev.inaxes is self.ax_dev:
            m = self._devMask() & (res['nref'] > 0)
            pts = np.c_[res['nref'][m], 100 * (res['U'][m] / res['uref'][m] - 1)]
        else:
            return
        if not len(pts):
            return
        xy = ev.inaxes.transData.transform(pts.astype(float))
        d = np.hypot(xy[:, 0] - ev.x, xy[:, 1] - ev.y)
        j = int(np.argmin(d))
        if d[j] > 20:
            return
        self._goto(int(np.nonzero(m)[0][j]))

    # ------------------------------------------------------------ files
    def save(self, quiet=False):
        """ picks_grupo_pares / grupo_pares; a box confirms it unless
        quiet. True if saved. """
        if self.res is None:
            return False
        try:
            paths = ftan.write(self.folder, self.D, self.res)
        except Exception as e:                       # noqa: BLE001
            QMessageBox.warning(self, TITLE, 'Nao consegui gravar:\n%s' % e)
            return False
        self.saved = True
        self._summary()
        self._msg(self.status.text() + ' Gravados: %s.'
                  % ', '.join(os.path.basename(x) for x in paths))
        if not quiet:
            c = ftan.statusCounts(self.res)
            QMessageBox.information(
                self, TITLE, 'Picks de velocidade de grupo salvos as %s em %s:\n\n%s\n\n'
                '%d de %d pares ok (%d picks aceitos).' % (
                    time.strftime('%H:%M:%S'), self.folder,
                    '\n'.join(os.path.basename(x) for x in paths), c['ok'], self.res['n'],
                    int(ftan.accepted(self.res).sum())))
        return True

    def savePng(self):
        path, _ = QFileDialog.getSaveFileName(self, 'Salvar PNG',
                                              os.path.join(self.folder, 'ftan_pares.png'),
                                              'PNG (*.png)',
                                              options=QFileDialog.DontUseNativeDialog)
        if path:
            self.fig.savefig(path, dpi=150)
            self._msg('Salvo: %s' % path)

    def closeEvent(self, ev):
        if self.res is not None and not self.saved:
            ans = QMessageBox.question(
                self, TITLE, 'Os picks de grupo nao foram salvos. Salvar agora?',
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if ans == QMessageBox.Cancel or (ans == QMessageBox.Save and not self.save(quiet=True)):
                ev.ignore()
                return
        ev.accept()
