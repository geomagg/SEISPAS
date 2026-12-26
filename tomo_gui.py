"""SW Tomografia windows of SEISPAS (steps 1-2): subarrays of nodes chosen
on the map and the correlation of every pair with the supergather. The
calculations are in tomo.py; the files are the ones the SeaView 'SW
Tomografia' reads for its next steps (pick, QC, section, maps)."""
import os
import shutil
import time

import numpy as np
from PyQt5.QtCore import Qt, QVariant
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
                             QLabel, QLineEdit, QPushButton, QComboBox,
                             QTableWidget, QTableWidgetItem, QHeaderView,
                             QFileDialog, QMessageBox, QInputDialog,
                             QColorDialog, QDoubleSpinBox, QSpinBox,
                             QCheckBox, QProgressDialog, QApplication,
                             QDialogButtonBox, QAbstractItemView)
from qgis.core import QgsFeature, QgsGeometry, QgsPointXY

import tomo

NODES_KEY = 'tomo_nodes'          # map layer with the nodes of the line folder


def nodeId(k):
    return '%d_%d' % (int(k[0]), int(k[1]))


def keyOf(nid):
    a, b = str(nid).split('_')
    return int(a), int(b)


class SubarrayWindow(QDialog):
    """ SW Tomografia > Subarranjos: reads a folder of line .cseis (one
    continuous trace per node), shows the nodes on the map (layer 'SW
    Tomografia: nodes') and keeps named subarrays chosen with the map
    selection tool (drag = replace, Ctrl adds, Shift removes, click
    toggles) or whole lines from the table. Saves/opens the subarray file
    (same format as the SeaView 'SW Tomografia'). """

    def __init__(self, mw):
        super().__init__(mw)
        self.mw = mw
        self.setWindowTitle('SW Tomografia -- subarranjos')
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.lines, self.nodes, self.subs = [], {}, []
        self.cur = -1
        self.file = None
        self.dirty = False
        self._sync = False
        cfg = self._cfg()
        lay = QVBoxLayout(self)
        r = QHBoxLayout()
        r.addWidget(QLabel('Pasta das linhas (.cseis, um traco por node):'))
        self.folder = QLineEdit(cfg.get('folder') or self._defaultFolder())
        r.addWidget(self.folder, 1)
        b = QPushButton('Escolher...')
        b.clicked.connect(self.chooseFolder)
        r.addWidget(b)
        b = QPushButton('Ler pasta')
        b.clicked.connect(lambda: self.readFolder())
        r.addWidget(b)
        lay.addLayout(r)
        r = QHBoxLayout()
        r.addWidget(QLabel('Subarranjo:'))
        self.combo = QComboBox()
        self.combo.setMinimumWidth(300)
        self.combo.currentIndexChanged.connect(self.setCurrent)
        r.addWidget(self.combo)
        for txt, fn in (('Novo', self.newSub), ('Renomear...', self.renameSub),
                        ('Cor...', self.colorSub), ('Esvaziar', self.clearSub),
                        ('Apagar', self.deleteSub), ('Gerenciar...', self.manage)):
            b = QPushButton(txt)
            b.clicked.connect(fn)
            r.addWidget(b)
        r.addStretch(1)
        lay.addLayout(r)
        r = QHBoxLayout()
        for txt, fn in (('Abrir...', self.openFile), ('Salvar', self.save),
                        ('Salvar como...', self.saveAs),
                        ('Selecionar no mapa', self.startSelect),
                        ('Enquadrar', self.zoomNodes),
                        ('Correlacao dos pares...', self.correlate)):
            b = QPushButton(txt)
            b.clicked.connect(fn)
            r.addWidget(b)
        r.addStretch(1)
        lay.addLayout(r)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(['Usar', 'Linha', 'Nodes', 'Arquivo', 'Aviso'])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(3, QHeaderView.Stretch)
        for c in (0, 1, 2, 4):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.table.itemChanged.connect(self._useChanged)
        lay.addWidget(self.table, 1)
        self.info = QLabel()
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        self.resize(1000, 620)
        self.mw._dataSelListeners.append(self._selChanged)
        last = cfg.get('file')
        if last and os.path.isfile(last):
            self.openFile(last)
        elif self.folder.text() and os.path.isdir(self.folder.text()):
            self.readFolder(quiet=True)
        self._refresh()

    # ------------------------------------------------------------ helpers
    def _cfg(self):
        return self.mw.noiseSettings.setdefault('tomo', {})

    def _defaultFolder(self):
        df = (self.mw.noiseSettings.get('data_file') or '').split(';')[0].strip()
        return os.path.dirname(df) if df else ''

    def _keysOf(self, s):
        return [tuple(k) for k in s['keys']]

    def _setDirty(self, v=True):
        self.dirty = v
        name = os.path.basename(self.file) if self.file else 'sem arquivo'
        self.setWindowTitle('SW Tomografia -- subarranjos -- %s%s' % (name, ' *' if v else ''))

    # ------------------------------------------------------------ folder
    def chooseFolder(self):
        d = QFileDialog.getExistingDirectory(self, 'Pasta das linhas', self.folder.text()
                                             or os.path.expanduser('~'),
                                             QFileDialog.DontUseNativeDialog)
        if d:
            self.folder.setText(d)
            self.readFolder()

    def readFolder(self, quiet=False):
        d = self.folder.text().strip()
        if not os.path.isdir(d):
            QMessageBox.warning(self, 'SW Tomografia', "Pasta nao encontrada:\n%s" % d)
            return False
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.lines, errs = tomo.scanFolder(d)
        finally:
            QApplication.restoreOverrideCursor()
        self.nodes = tomo.nodeTable(self.lines)
        self._cfg()['folder'] = d
        self._nodesLayer()
        self._refresh()
        if errs and not quiet:
            QMessageBox.information(self, 'SW Tomografia', "Arquivos ignorados:\n" + "\n".join(
                "%s: %s" % (os.path.basename(p), m) for p, m in errs[:15]))
        return True

    def _nodesLayer(self):
        mw = self.mw
        lay = mw._memLayer('Point', [('id', QVariant.String), ('linha', QVariant.Int),
                                     ('receptor', QVariant.Int), ('arquivo', QVariant.String)])
        feats = []
        for k, n in sorted(self.nodes.items()):
            f = QgsFeature(lay.fields())
            f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(n['x'], n['y'])))
            f.setAttributes([nodeId(k), int(k[0]), int(k[1]), os.path.basename(n['file'])])
            feats.append(f)
        lay.dataProvider().addFeatures(feats)
        lay.updateExtents()
        mw._addGeneratedLayer(NODES_KEY, 'SW Tomografia: nodes -- %d linhas, %d nodes'
                              % (len(self.lines), len(feats)), lay,
                              self.folder.text(), 'point',
                              style=dict(color=QColor('#606060'), size=2.5, shape='circle'))
        # the Load Data layer of this folder already shows these nodes: this
        # one stays only inside (subarray drawing / map selection), not drawn
        folder = os.path.abspath(self.folder.text().strip() or '.')
        for k, d in mw.dynDefs.items():
            if d.get('data') and k in mw.layers and k != NODES_KEY:
                dirs = {os.path.dirname(os.path.abspath(q)) for q in mw._dataLayerFiles(k)}
                if dirs == {folder}:
                    if NODES_KEY in mw.layerOrder:
                        mw.layerOrder.remove(NODES_KEY)
                    break
        mw.refreshCanvas()

    def zoomNodes(self):
        lay = self.mw.layers.get(NODES_KEY)
        if lay is not None:
            r = lay.extent()
            r.grow(max(r.width(), r.height()) * 0.05 + 100)
            self.mw.map_canvas.setExtent(r)
            self.mw.refreshCanvas()

    # ------------------------------------------------------------ subarrays
    def newSub(self):
        name = 'S%d' % (len(self.subs) + 1)
        self.subs.append(dict(name=name, color=tomo.SUB_COLORS[len(self.subs) % len(tomo.SUB_COLORS)],
                              keys=[]))
        self._setDirty()
        self._fillCombo(len(self.subs) - 1)

    def renameSub(self):
        if self.cur < 0:
            return
        s = self.subs[self.cur]
        name, ok = QInputDialog.getText(self, 'Renomear', 'Nome do subarranjo:', text=s['name'])
        if ok and name.strip():
            s['name'] = name.strip()
            self._setDirty()
            self._fillCombo(self.cur)

    def colorSub(self):
        if self.cur < 0:
            return
        s = self.subs[self.cur]
        c = QColorDialog.getColor(QColor(s['color']), self, 'Cor do subarranjo')
        if c.isValid():
            s['color'] = c.name()
            self._setDirty()
            self._fillCombo(self.cur)

    def clearSub(self):
        if self.cur >= 0:
            self.subs[self.cur]['keys'] = []
            self._setDirty()
            self._pushSel()

    def deleteSub(self):
        if self.cur < 0:
            return
        s = self.subs[self.cur]
        if QMessageBox.question(self, 'SW Tomografia', 'Apagar o subarranjo "%s" (%d nodes)?'
                                % (s['name'], len(s['keys']))) != QMessageBox.Yes:
            return
        del self.subs[self.cur]
        self._setDirty()
        self._fillCombo(min(self.cur, len(self.subs) - 1))

    def manage(self):
        """ Gerenciar: delete several subarrays at once and, if asked, their
        result folders (TOMO/<name>). """
        if not self.subs and not self.file:
            QMessageBox.information(self, 'SW Tomografia', 'Nenhum subarranjo aberto.')
            return
        ManageDialog(self).exec_()

    def _fillCombo(self, idx):
        self._sync = True
        self.combo.clear()
        for s in self.subs:
            self.combo.addItem('%s  (%d nodes)' % (s['name'], len(s['keys'])))
            self.combo.setItemData(self.combo.count() - 1, QColor(s['color']), Qt.DecorationRole)
        self._sync = False
        self.cur = -1
        if self.subs:
            self.combo.setCurrentIndex(max(idx, 0))
            self.setCurrent(max(idx, 0))
        else:
            self._pushSel()

    def setCurrent(self, i):
        if self._sync or i < 0 or i >= len(self.subs):
            return
        self.cur = i
        self._pushSel()

    def _pushSel(self):
        """ The current subarray -> map selection (green layer). """
        keys = self._keysOf(self.subs[self.cur]) if self.cur >= 0 else []
        s = self.subs[self.cur] if self.cur >= 0 else None
        self.mw._dataSelLabel[NODES_KEY] = (
            'Subarranjo %s' % (s['name'] if s else ''), s['color'] if s else '#00c853')
        self._sync = True
        try:
            if NODES_KEY in self.mw.layers:
                self.mw._setDataSel(NODES_KEY, {nodeId(k) for k in keys})
        finally:
            self._sync = False
        self._refresh()

    def _selChanged(self, key):
        """ Map selection changed (selection tool): it becomes the current
        subarray (a new one is made when there is none). """
        if key != NODES_KEY or self._sync:
            return
        if self.cur < 0:
            self.newSub()
        ids = self.mw._dataSel.get(NODES_KEY) or set()
        self.subs[self.cur]['keys'] = sorted(keyOf(i) for i in ids)
        self._setDirty()
        self._refresh()

    def startSelect(self):
        if NODES_KEY not in self.mw.layers:
            if not self.readFolder():
                return
        if self.cur < 0:
            self.newSub()
        self.mw.startDataSelect(NODES_KEY)

    def _useChanged(self, item):
        if self._sync or item.column() != 0 or self.cur < 0:
            return
        L = self.lines[item.row()]
        keys = set(self._keysOf(self.subs[self.cur]))
        lk = {(n['line'], n['rcv']) for n in L['nodes']}
        keys = keys | lk if item.checkState() == Qt.Checked else keys - lk
        self.subs[self.cur]['keys'] = sorted(keys)
        self._setDirty()
        self._pushSel()

    def _refresh(self):
        self._sync = True
        try:
            keys = set(self._keysOf(self.subs[self.cur])) if self.cur >= 0 else set()
            self.table.setRowCount(len(self.lines))
            for r, L in enumerate(self.lines):
                lk = [(n['line'], n['rcv']) for n in L['nodes']]
                m = sum(k in keys for k in lk)
                it = QTableWidgetItem()
                it.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
                it.setCheckState(Qt.Checked if m == len(lk) and m else
                                 Qt.PartiallyChecked if m else Qt.Unchecked)
                self.table.setItem(r, 0, it)
                for c, v in ((1, str(L['line'])), (2, '%d de %d' % (m, len(lk))),
                             (3, os.path.basename(L['file'])), (4, L['warning'])):
                    t = QTableWidgetItem(v)
                    if c == 4 and v:
                        t.setForeground(QColor('#b00000'))
                    self.table.setItem(r, c, t)
            if self.cur >= 0:
                self.combo.setItemText(self.cur, '%s  (%d nodes)' % (
                    self.subs[self.cur]['name'], len(keys)))
            sel = [self.nodes[k] for k in sorted(keys) if k in self.nodes]
            miss = len(keys) - len(sel)
            sm = tomo.summary(sel)
            txt = ("<b>%d nodes</b> em %d linha(s); abertura %.1f km; espacamento "
                   "tipico %.0f m; <b>%d pares</b>." % (sm['nodes'], sm['lines'],
                   sm['aperture'] / 1000.0, sm['spacing'], sm['pairs']))
            if miss:
                txt += (" <font color='#b00000'>%d node(s) do subarranjo nao estao na "
                        "pasta.</font>" % miss)
            self.info.setText(txt + "<br>Mapa: <b>Selecionar no mapa</b> -- arrastar troca, "
                              "Ctrl+arrastar soma, Shift+arrastar tira, clique liga/desliga.")
        finally:
            self._sync = False

    # ------------------------------------------------------------ files
    def openFile(self, path=None):
        if not path:
            start = self.file or self.folder.text() or os.path.expanduser('~')
            path, _ = QFileDialog.getOpenFileName(self, 'Abrir subarranjos', start,
                                                  'Subarranjos (*.txt);;Todos (*)',
                                                  options=QFileDialog.DontUseNativeDialog)
            if not path:
                return
        try:
            folder, subs = tomo.loadSubarrays(path)
        except Exception as e:
            QMessageBox.warning(self, 'SW Tomografia', "Nao foi possivel ler %s:\n%s" % (path, e))
            return
        self.file = path
        self._cfg()['file'] = path
        if folder and os.path.isdir(folder):
            self.folder.setText(folder)
        self.readFolder(quiet=True)
        self.subs = subs
        self._setDirty(False)
        self._fillCombo(0)

    def save(self):
        if not self.file:
            return self.saveAs()
        try:
            tomo.saveSubarrays(self.file, self.folder.text().strip(), self.subs, self.nodes)
        except Exception as e:
            QMessageBox.warning(self, 'SW Tomografia', "Nao foi possivel gravar:\n%s" % e)
            return False
        self._cfg()['file'] = self.file
        self.mw._saveParams()
        self._setDirty(False)
        return True

    def saveAs(self):
        d = self.folder.text().strip()
        if d and os.path.isdir(d) and not self.file:
            os.makedirs(tomo.tomoDir(d), exist_ok=True)
        start = self.file or (os.path.join(tomo.tomoDir(d), 'subarranjos.txt') if d
                              else os.path.join(os.path.expanduser('~'), 'subarranjos.txt'))
        path, _ = QFileDialog.getSaveFileName(self, 'Salvar subarranjos', start,
                                              'Subarranjos (*.txt)',
                                              options=QFileDialog.DontUseNativeDialog)
        if not path:
            return False
        if not path.lower().endswith('.txt'):
            path += '.txt'
        self.file = path
        return self.save()

    def correlate(self):
        if self.dirty or not self.file:
            if QMessageBox.question(self, 'SW Tomografia', "Salvar os subarranjos antes da "
                                    "correlacao?") != QMessageBox.Yes or not self.save():
                return
        XcorrDialog(self.mw, self.file, self.cur).exec_()

    def closeEvent(self, ev):
        if self.dirty:
            r = QMessageBox.question(self, 'SW Tomografia', "Os subarranjos foram alterados. "
                                     "Salvar antes?", QMessageBox.Yes | QMessageBox.No |
                                     QMessageBox.Cancel)
            if r == QMessageBox.Cancel or (r == QMessageBox.Yes and not self.save()):
                ev.ignore()
                return
        if self._selChanged in self.mw._dataSelListeners:
            self.mw._dataSelListeners.remove(self._selChanged)
        if self.mw._dataSelKey == NODES_KEY:
            self.mw.stopDataSelect()
        self.mw._saveParams()
        super().closeEvent(ev)


class XcorrDialog(QDialog):
    """ SW Tomografia > Correlacao dos pares e supergather: one subarray of
    a subarray file -> TOMO/<subarray>/ beside the line files (pares.cseis,
    pares_soma.cseis, supergather.cseis, pares.txt, parametros.txt). """

    FIELDS = [('t0', 'Inicio no trecho comum [s]', 0, 1e7, 0),
              ('t1', 'Fim [s] (0 = ate o fim)', 0, 1e7, 0),
              ('win', 'Janela de empilhamento [s]', 10, 1e6, 0),
              ('overlap', 'Sobreposicao [%]', 0, 90, 0),
              ('fmin', 'fmin [Hz]', 0.001, 100, 3), ('fmax', 'fmax [Hz]', 0.001, 100, 3),
              ('ram_win', 'Media movel [s]', 0.1, 600, 1),
              ('maxlag', 'Lag maximo [s] (0 = dist max / 200 m/s + 10 s)', 0, 1e4, 1),
              ('dx', 'Classe de offset do supergather [m]', 1, 1e5, 0),
              ('dmin', 'Distancia minima dos pares [m]', 0, 1e5, 0),
              ('max_gap', 'Preencher buracos ate [m]', 0, 1e5, 0),
              ('qc_cmin', 'QC: c minima [m/s]', 10, 1e5, 0),
              ('qc_cmax', 'QC: c maxima [m/s]', 10, 1e5, 0),
              ('qc_pad', 'QC: folga [s]', 0, 1e3, 1)]

    def __init__(self, mw, sub_file, cur=0):
        super().__init__(mw)
        self.mw = mw
        self.setWindowTitle('SW Tomografia -- correlacao dos pares e supergather')
        cfg = mw.noiseSettings.setdefault('tomo', {})
        p = dict(tomo.DEFAULTS, **cfg.get('xcorr', {}))
        form = QFormLayout(self)
        r = QHBoxLayout()
        self.file = QLineEdit(sub_file or cfg.get('file') or '')
        r.addWidget(self.file, 1)
        b = QPushButton('...')
        b.clicked.connect(self._pick)
        r.addWidget(b)
        form.addRow('Arquivo de subarranjos:', r)
        self.sub = QComboBox()
        form.addRow('Subarranjo:', self.sub)
        self.w = {}
        for k, label, lo, hi, dec in self.FIELDS:
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setValue(float(p[k]))
            self.w[k] = s
            if k in ('t0',):
                form.addRow(QLabel('<b>Dado</b>'))
            if k == 'ram_win':
                self.norm = QComboBox()
                self.norm.addItems(tomo.NORMS)
                self.norm.setCurrentIndex(int(p['norm']))
                form.addRow('Normalizacao no tempo:', self.norm)
            if k == 'maxlag':
                self.whiten = QCheckBox('branqueamento espectral')
                self.whiten.setChecked(bool(p['whiten']))
                form.addRow('', self.whiten)
            if k == 'dx':
                form.addRow(QLabel('<b>Supergather</b>'))
            if k == 'max_gap':
                self.fill = QCheckBox('preencher classes vazias (interpolacao)')
                self.fill.setChecked(bool(p['fill']))
                form.addRow('', self.fill)
                self.fold = QSpinBox()
                self.fold.setRange(1, 1000)
                self.fold.setValue(int(p['min_fold']))
                form.addRow('Fold minimo da classe:', self.fold)
            if k == 'qc_cmin':
                form.addRow(QLabel('<b>QC dos pares</b> (janela de sinal d/cmax - folga '
                                   '... d/cmin + folga)'))
            form.addRow(label + ':', s)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText('Calcular')
        bb.accepted.connect(self.run)
        bb.rejected.connect(self.reject)
        form.addRow(bb)
        self._loadSubs(cur)

    def _pick(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Arquivo de subarranjos', self.file.text(),
                                              'Subarranjos (*.txt);;Todos (*)',
                                              options=QFileDialog.DontUseNativeDialog)
        if path:
            self.file.setText(path)
            self._loadSubs(0)

    def _loadSubs(self, cur):
        self.sub.clear()
        self.folder, self.subs = None, []
        if not os.path.isfile(self.file.text()):
            return
        try:
            self.folder, self.subs = tomo.loadSubarrays(self.file.text())
        except Exception as e:
            QMessageBox.warning(self, 'SW Tomografia', str(e))
            return
        for s in self.subs:
            self.sub.addItem('%s  (%d nodes)' % (s['name'], len(s['keys'])))
        if self.subs:
            self.sub.setCurrentIndex(min(max(cur, 0), len(self.subs) - 1))

    def params(self):
        p = {k: s.value() for k, s in self.w.items()}
        p.update(norm=self.norm.currentIndex(), whiten=self.whiten.isChecked(),
                 fill=self.fill.isChecked(), min_fold=self.fold.value())
        return p

    def run(self):
        title = 'SW Tomografia'
        i = self.sub.currentIndex()
        if i < 0:
            QMessageBox.warning(self, title, "Escolha um arquivo de subarranjos com um subarranjo.")
            return
        if not self.folder or not os.path.isdir(self.folder):
            QMessageBox.warning(self, title, "A pasta das linhas do arquivo nao existe:\n%s"
                                % self.folder)
            return
        p = self.params()
        if p['fmax'] <= p['fmin']:
            QMessageBox.warning(self, title, "fmax precisa ser maior que fmin.")
            return
        cfg = self.mw.noiseSettings.setdefault('tomo', {})
        cfg['xcorr'] = p
        cfg['file'] = self.file.text()
        self.mw._saveParams()
        s = self.subs[i]
        lines, _ = tomo.scanFolder(self.folder)
        nodes = tomo.nodeTable(lines)
        sel = [nodes[tuple(k)] for k in s['keys'] if tuple(k) in nodes]
        sel.sort(key=lambda d: (d['line'], d['rcv']))
        if len(sel) < len(s['keys']):
            if QMessageBox.question(self, title, "%d node(s) do subarranjo nao estao na pasta. "
                                    "Continuar sem eles?" % (len(s['keys']) - len(sel))) \
                    != QMessageBox.Yes:
                return
        out = os.path.join(tomo.tomoDir(self.folder), s['name'])
        if os.path.isfile(os.path.join(out, 'pares.cseis')) and QMessageBox.question(
                self, title, "A pasta ja tem resultados:\n%s\nSobrescrever?" % out) \
                != QMessageBox.Yes:
            return
        npair = len(sel) * (len(sel) - 1) // 2
        # one bar for the whole run: windows 0-75 %, pair traces 75-92 %,
        # supergather 92-95 %, files 95-100 %
        SPAN = {'janelas': (0, 750), 'pares': (750, 920), 'supergather': (920, 950),
                'gravando': (950, 1000)}
        prog = QProgressDialog("Correlacionando %d nodes (%d pares)..." % (len(sel), npair),
                               "Parar", 0, 1000, self)
        prog.setWindowTitle("%s -- supergather %s" % (title, s['name']))
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        prog.setMinimumWidth(520)
        prog.setValue(0)
        prog.show()
        QApplication.processEvents()
        t_start = time.time()

        def stage(name, k=0, n=1, text=None):
            a, b = SPAN[name]
            v = a + (b - a) * (k / float(max(n, 1)))
            prog.setValue(int(v))
            el = time.time() - t_start
            eta = ""
            if v > 5:
                rest = el * (1000.0 - v) / v
                eta = "  --  falta ~%s" % (time.strftime('%H:%M:%S', time.gmtime(rest))
                                          if rest >= 3600 else "%d min %02d s" % divmod(int(rest), 60))
            prog.setLabelText("%s\n%d nodes, %d pares  --  %d min %02d s%s" % (
                text, len(sel), npair, int(el) // 60, int(el) % 60, eta))
            QApplication.processEvents()
            return not prog.wasCanceled()

        def on_progress(k, n, phase='janelas'):
            if phase == 'pares':
                return stage('pares', k, n, "Montando os tracos dos pares: %d de %d" % (k, n))
            return stage('janelas', k, n, "Correlacionando: janela %d de %d" % (k, n))
        QApplication.setOverrideCursor(Qt.WaitCursor)
        res = None
        try:
            res = tomo.correlatePairs(sel, p, on_progress, scratch=out)
            if res is None:
                return
            stage('supergather', 0, 1, "Empilhando o supergather (classes de %g m)..." % p['dx'])
            sg = tomo.supergather(res, p)
            stage('gravando', 0, 1, "Gravando pares.cseis, supergather.cseis... em %s" % out)
            tomo.write(out, res, sg, sel, p, s['name'], self.file.text())
            stage('gravando', 1, 1, "Pronto")
        except MemoryError:
            QMessageBox.warning(self, title, "Memoria insuficiente para %d nodes: use menos "
                                "nodes, banda ou janela menor." % len(sel))
            return
        except Exception as e:
            QMessageBox.warning(self, title, "Erro:\n%s" % e)
            return
        finally:
            tomo.cleanup(res)
            QApplication.restoreOverrideCursor()
            prog.close()
        snr = np.array([q['snr'] for q in res['pairs']])
        asym = np.array([q['asym'] for q in res['pairs']])
        msg = ("<b>%s</b>: %d nodes, %d pares, %d janela(s) de %g s (trecho comum de "
               "%.0f s); lag maximo %.1f s.<br>SNR mediano %.1f (90%%: %.1f); assimetria "
               "mediana %+.2f (campo difuso: ~0).<br>Supergather: %d classes de %g m."
               % (s['name'], len(sel), len(res['pairs']), res['nwin'], p['win'],
                  res['t1'] - res['t0'], res['maxlag'], np.median(snr),
                  np.percentile(snr, 90), np.median(asym), len(sg['fold']), p['dx']))
        for w in res['warnings'] + sg['warnings']:
            msg += "<br><font color='#b00000'>%s</font>" % w
        msg += ("<br><br>Arquivos em <b>%s</b>.<br>Proximo passo no SeaView: no supergather, "
                "Plugins &gt; FK e Dispersao f-c (pique a Scholte, Exportar CSV como "
                "referencia.csv nesta pasta); depois SW Tomografia &gt; Pick automatico "
                "da Scholte nos pares." % out)
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setTextFormat(Qt.RichText)
        box.setText(msg)
        sv = box.addButton('Abrir supergather no SeaView', QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Close)
        box.exec_()
        if box.clickedButton() is sv:
            self.mw._openSeaView(os.path.join(out, 'supergather.cseis'))
        self.accept()


def _dirSize(path):
    tot = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot


def _human(n):
    for u in ('B', 'kB', 'MB', 'GB'):
        if n < 1024 or u == 'GB':
            return ('%.0f %s' if u in ('B', 'kB') else '%.1f %s') % (n, u)
        n /= 1024.0


# files a correlation run writes in TOMO/<name> (the .tmp.npy only while it runs)
RESULT_FILES = {'pares.cseis', 'pares_soma.cseis', 'supergather.cseis', 'pares.txt',
                '.pares_two.tmp.npy', '.pares_sym.tmp.npy'}


def resultInfo(tomo_dir, name, sub_file):
    """ Result folder TOMO/<name> of a subarray: dict(path, exists, mine
    (parametros.txt says this subarray of this file), owner (its subarray
    file), size, date, inv (has inversao_vs.csv)). Only 'mine' folders may
    be deleted from here. """
    path = os.path.join(tomo_dir, name)
    d = dict(path=path, exists=os.path.isdir(path), mine=False, owner='', size=0,
             date='', inv=False, incomplete=False)
    if not d['exists']:
        return d
    par = {}
    try:
        with open(os.path.join(path, 'parametros.txt'), encoding='utf-8') as fh:
            for ln in fh:
                k, _, v = ln.rstrip('\n').partition('\t')
                par.setdefault(k, v)
    except OSError:
        pass
    d['owner'] = par.get('arquivo_subarranjos', '')
    d['mine'] = (par.get('subarranjo') == name and bool(sub_file) and bool(d['owner']) and
                 os.path.abspath(d['owner']) == os.path.abspath(sub_file))
    if not par:
        # interrupted run (parametros.txt is written last): deletable only if
        # it holds nothing but the files of a correlation
        files = set(os.listdir(path))
        d['incomplete'] = d['mine'] = bool(files) and files <= RESULT_FILES and \
            'supergather.cseis' not in files
    d['size'] = _dirSize(path)
    f = os.path.join(path, 'supergather.cseis')
    if os.path.isfile(f):
        d['date'] = time.strftime('%d/%m/%Y %H:%M', time.localtime(os.path.getmtime(f)))
    d['inv'] = os.path.isfile(os.path.join(path, 'inversao_vs.csv'))
    return d


class ManageDialog(QDialog):
    """ Subarranjos > Gerenciar: every subarray of the open file with its
    correlation results; mark and delete several at once (from the file and,
    optionally, their TOMO/<name> folders). Also the orphan result folders of
    this file (subarray already deleted). A folder is deleted only when its
    parametros.txt names this subarray AND this subarray file. """

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle('SW Tomografia -- gerenciar subarranjos')
        self.tdir = tomo.tomoDir(win.folder.text().strip()) if win.folder.text().strip() else ''
        v = QVBoxLayout(self)
        v.addWidget(QLabel('Arquivo: <b>%s</b><br>Resultados em: %s' % (
            win.file or '(nao salvo)', self.tdir or '?')))
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(['Subarranjo', 'Nodes', 'Correlacao (TOMO/<nome>)',
                                              'Tamanho', 'Inversao'])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        for c in (0, 1, 3, 4):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        v.addWidget(self.table, 1)
        r = QHBoxLayout()
        for txt, fn in (('Marcar todos', lambda: self._mark(lambda i: True)),
                        ('Nenhum', lambda: self._mark(lambda i: False)),
                        ('Sem correlacao', lambda: self._mark(lambda i: not i['res']['exists'])),
                        ('Correlacionados', lambda: self._mark(lambda i: i['res']['exists']))):
            b = QPushButton(txt)
            b.clicked.connect(fn)
            r.addWidget(b)
        r.addStretch(1)
        v.addLayout(r)
        self.cb_res = QCheckBox('apagar tambem as pastas de resultado (correlacao, supergather, '
                                'inversao) dos marcados')
        v.addWidget(self.cb_res)
        self.info = QLabel()
        self.info.setWordWrap(True)
        v.addWidget(self.info)
        bb = QDialogButtonBox(QDialogButtonBox.Close)
        self.b_del = bb.addButton('Apagar marcados...', QDialogButtonBox.ActionRole)
        self.b_del.clicked.connect(self.deleteMarked)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self.resize(820, 520)
        self._fill()

    def _fill(self):
        win = self.win
        self.items = []
        for s in win.subs:
            res = resultInfo(self.tdir, s['name'], win.file) if self.tdir else \
                dict(exists=False, mine=False, owner='', size=0, date='', inv=False, path='')
            self.items.append(dict(kind='sub', name=s['name'], sub=s, res=res))
        # orphan result folders of this file (their subarray no longer in it)
        names = {s['name'] for s in win.subs}
        if self.tdir and os.path.isdir(self.tdir) and win.file:
            for d in sorted(os.listdir(self.tdir)):
                if d in names or not os.path.isdir(os.path.join(self.tdir, d)):
                    continue
                res = resultInfo(self.tdir, d, win.file)
                if res['mine'] and not res['incomplete']:
                    self.items.append(dict(kind='orphan', name=d, sub=None, res=res))
        self.table.setRowCount(len(self.items))
        for r, it in enumerate(self.items):
            res = it['res']
            c0 = QTableWidgetItem(it['name'])
            c0.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            c0.setCheckState(Qt.Unchecked)
            if it['sub'] is not None:
                c0.setData(Qt.DecorationRole, QColor(it['sub']['color']))
            nodes = str(len(it['sub']['keys'])) if it['sub'] is not None else '-'
            if not res['exists']:
                corr = '-'
            elif it['kind'] == 'orphan':
                corr = 'pasta orfa: o subarranjo ja saiu do arquivo (%s)' % (res['date'] or 'sem supergather')
            elif res['incomplete']:
                corr = 'incompleta: correlacao interrompida (sem supergather)'
            elif res['mine']:
                corr = res['date'] or 'pasta sem supergather'
            else:
                corr = ('de outro arquivo (%s): nao sera apagada' % os.path.basename(res['owner'])
                        if res['owner'] else 'sem parametros.txt e com outros arquivos: nao '
                        'sera apagada')
            vals = [nodes, corr, _human(res['size']) if res['exists'] else '',
                    'sim' if res['inv'] else '']
            self.table.setItem(r, 0, c0)
            for c, t in enumerate(vals, 1):
                cell = QTableWidgetItem(t)
                if it['kind'] == 'orphan' or (res['exists'] and not res['mine']):
                    cell.setForeground(QColor('#8a5a00'))
                self.table.setItem(r, c, cell)
        tot = sum(i['res']['size'] for i in self.items if i['res']['mine'])
        no = sum(1 for i in self.items if i['res']['exists'] and not i['res']['mine'])
        self.info.setText('%d subarranjo(s), %d pasta(s) orfa(s); resultados deste arquivo: %s.%s' % (
            len(self.win.subs), sum(1 for i in self.items if i['kind'] == 'orphan'), _human(tot),
            ('  %d pasta(s) com o mesmo nome sao de outro arquivo de subarranjos e ficam '
             'como estao.' % no) if no else ''))

    def _mark(self, pred):
        for r, it in enumerate(self.items):
            self.table.item(r, 0).setCheckState(Qt.Checked if pred(it) else Qt.Unchecked)

    def deleteMarked(self):
        marked = [it for r, it in enumerate(self.items)
                  if self.table.item(r, 0).checkState() == Qt.Checked]
        if not marked:
            QMessageBox.information(self, 'SW Tomografia', 'Marque o que deseja apagar.')
            return
        subs = [it for it in marked if it['kind'] == 'sub']
        orphans = [it for it in marked if it['kind'] == 'orphan']
        dirs = [it for it in orphans]
        if self.cb_res.isChecked():
            dirs += [it for it in subs if it['res']['exists'] and it['res']['mine']]
        kept = [it for it in subs if self.cb_res.isChecked() and it['res']['exists']
                and not it['res']['mine']]
        lines = []
        if subs:
            lines.append('Tirar do arquivo %d subarranjo(s): %s' % (
                len(subs), ', '.join(it['name'] for it in subs)))
        if dirs:
            lines.append('Apagar %d pasta(s) de resultado (%s):\n  %s' % (
                len(dirs), _human(sum(it['res']['size'] for it in dirs)),
                '\n  '.join(it['res']['path'] for it in dirs)))
        elif subs and not self.cb_res.isChecked() and any(it['res']['exists'] for it in subs):
            lines.append('As pastas de resultado ficam (marque "apagar tambem as pastas" para '
                         'apaga-las).')
        if kept:
            lines.append('Ficam (sao de outro arquivo de subarranjos): %s' % ', '.join(
                it['name'] for it in kept))
        if QMessageBox.question(self, 'SW Tomografia', '\n\n'.join(lines) +
                                '\n\nIsso nao pode ser desfeito. Continuar?') != QMessageBox.Yes:
            return
        errs = []
        for it in dirs:
            try:
                shutil.rmtree(it['res']['path'])
            except OSError as e:
                errs.append('%s: %s' % (it['res']['path'], e))
        if subs:
            gone = {id(it['sub']) for it in subs}
            win = self.win
            cur = win.subs[win.cur]['name'] if 0 <= win.cur < len(win.subs) else None
            win.subs = [s for s in win.subs if id(s) not in gone]
            win._setDirty()
            names = [s['name'] for s in win.subs]
            win._fillCombo(names.index(cur) if cur in names else 0)
            if win.file:
                win.save()
        if errs:
            QMessageBox.warning(self, 'SW Tomografia', 'Nao foi possivel apagar:\n' + '\n'.join(errs))
        self._fill()
