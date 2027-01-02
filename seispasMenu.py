import os
import json
import glob
import math
import re
import shutil
import tempfile
import datetime
import time
import warnings

import numpy as np

from PyQt5.QtWidgets import (QMainWindow, QAction, QActionGroup, QMenu,
                             QToolButton,
                             QVBoxLayout, QHBoxLayout, QLabel, QGridLayout,
                             QFileDialog, QFrame, QMessageBox, QColorDialog,
                             QDialog, QTextEdit, QPushButton, QListWidget,
                             QListWidgetItem, QAbstractItemView, QFormLayout,
                             QDoubleSpinBox, QSlider, QDialogButtonBox,
                             QComboBox, QCheckBox, QInputDialog, QLineEdit,
                             QProgressDialog, QApplication, QSpinBox,
                             QWidget, QSizePolicy)
from PyQt5.QtGui import (QIcon, QColor, QPixmap, QPainter, QPen, QFontMetrics,
                         QLinearGradient, QFont, QPainterPath, QBrush, QCursor)
from PyQt5.QtCore import (Qt, QUrl, QUrlQuery, QVariant, QSize, QPoint,
                          QRectF, QPointF, QEvent, QTimer, QProcess)
from qgis.gui import (QgsMapCanvas, QgsMapToolZoom, QgsMapToolPan,
                      QgsMapToolEmitPoint, QgsRubberBand,
                      QgsProjectionSelectionDialog)
from qgis.core import (QgsProject, QgsVectorLayer, QgsFeatureRequest,
                       QgsCoordinateTransform, QgsCsException,
                       QgsMarkerSymbol, QgsSingleSymbolRenderer,
                       QgsCoordinateReferenceSystem, QgsField, QgsFeature,
                       QgsGeometry, QgsPointXY, QgsSymbolLayerUtils, QgsRectangle,
                       QgsLineSymbol, QgsFillSymbol, QgsProviderRegistry,
                       QgsMapLayerType, QgsWkbTypes, QgsRasterLayer,
                       QgsRasterShader, QgsColorRampShader,
                       QgsSingleBandPseudoColorRenderer, QgsVectorFileWriter,
                       QgsCategorizedSymbolRenderer, QgsRendererCategory,
                       QgsGraduatedSymbolRenderer, QgsRendererRange,
                       QgsPalLayerSettings, QgsTextFormat,
                       QgsTextBufferSettings, QgsVectorLayerSimpleLabeling,
                       QgsMarkerLineSymbolLayer, QgsSimpleMarkerSymbolLayer,
                       Qgis)

from map_tool import MeasureTool, infoTool, RectSelectTool, SelectTool
from map_panels import MovablePanel, DraggableLegend, clamp_to_parent
import snapshots
import seafloor
import noise
import vsg_plot
import nakamura
import spectro
import quake
import tomo
import tomo_gui
import inversion_gui
import fk_gui
import pairpick_gui
import ftan_gui
import tomo3d
import tomo3d_gui
import icons  # noqa: F401 -- registers the ":/icons/..." Qt resources

# ---------------------------------------------------------------------------
# SEISPAS -- map viewer derived from the OBN Design app.
#
# Two kinds of layers:
#   - ascii receivers layers, from Import layers > New ascii layers: any
#     number of each type of LAYER_DEFS (PRM receivers, OBN receivers),
#     each with a user-given name;
#   - any number of GPKG/OGR layers, from Import layers > Input GPKG layers,
#     each with a user-given name.
#
# The ascii types are data-driven: every entry in LAYER_DEFS gets its own
# Load layers/Preferences menu entries, styling and persisted settings.
# To add a new ascii point layer, add one entry there -- nothing else.
# ---------------------------------------------------------------------------

APP_NAME = "SEISPAS"
APP_VERSION = "1.0"
APP_PROJECT = "Template"

APP_DIR = os.path.dirname(os.path.realpath(__file__))

# Small JSON file, next to seispasMenu.py, holding persisted app settings
# (input/output folders, layer colors/sizes, View checkboxes). Safe to
# delete -- the app falls back to the defaults below.
PARAMS_FILENAME = "template_params.json"

# Project file looked for in the Work Directory: opened automatically at
# startup (and offered when File > Work Directory switches to a folder that
# has one). Also the default name in File > Save Project As.
PROJECT_FILENAME = "prm_project.json"

# Default project CRS (File > Set Project CRS...): used for the map canvas
# and assumed for the X/Y columns of .txt files.
DEFAULT_CRS = "EPSG:31983"

# Logo in the bottom-left corner of the map canvas: drawn by seispasLogo
# (the former COPPE logo, coppe.png, stays in icons.py but is not used).
LOGO_RESOURCE = ":/icons/coppe.png"
TOOLBAR_ICON_SIZE = 48   # px (Qt default here was 25)
LOGO_HEIGHT = 132   # 3x the original 44 px

# Marker shapes offered in Layer Preferences: (QGIS name, label).
MARKER_SHAPES = (
    ('circle', 'Circulo'), ('square', 'Quadrado'), ('diamond', 'Losango'),
    ('triangle', 'Triangulo'), ('equilateral_triangle', 'Triangulo equilatero'),
    ('pentagon', 'Pentagono'), ('hexagon', 'Hexagono'), ('star', 'Estrela'),
    ('cross_fill', 'Cruz cheia'), ('cross', 'Cruz (+)'), ('cross2', 'Xis (x)'),
    ('arrow', 'Seta'),
)
# shapes drawn only with a stroke (no fill) -- their stroke takes the color
LINE_ONLY_SHAPES = ('cross', 'cross2', 'line')

# Import layers > Input GPKG layers...: any number of vector layers (points,
# lines or polygons) from GeoPackage or any other OGR format. Each table
# loaded becomes its own layer, named by the user (a nickname -- the file
# name is suggested). Default colors cycle through this list.
GPKG_COLORS = ('#e0a000', '#8e24aa', '#00897b', '#d81b60', '#3949ab',
               '#6d4c41', '#7cb342', '#f4511e')
GPKG_FILTER = ("GeoPackage (*.gpkg);;"
               "Vector files (*.gpkg *.shp *.geojson *.json *.kml *.gml *.sqlite);;"
               "All files (*)")

# One entry per point layer, in drawing order (first one is drawn on top).
#   title  -- name shown in menus/messages
#   icon   -- Qt resource used in the Import layers menu
#   shape  -- QgsSimpleMarkerSymbolLayer shape name
#   color/size/opacity -- default styling (overridable in Preferences)
#   formats -- where it can be loaded from: 'txt' (Import layers > New ascii
#              layers); GPKG goes through Input GPKG layers (any layer)
#   group  -- a separator is put between groups in the Import layers menus
#   txt_layouts -- optional: accepted column layouts of a header-less
#              ascii file, each a tuple of (name, type) pairs in file
#              order (must include 'x' and 'y'); each line is read with
#              the longest layout that fits its number of columns, and
#              the fields not in that layout stay empty. Without it the
#              .txt must have a header row.
#   txt_split -- optional: {column: ((name, start, end, type), ...)} --
#              extra attributes sliced out of a text column (0-based
#              [start:end] character positions, end None = to the end,
#              negative = from the end), e.g. line/node number
#              from a combined id (left empty if the id is too short).
#   crs_warning -- optional: before loading, remind which project CRS the
#              coordinates will be read in (OK/Cancel)
#   txt_datetime -- optional: (year, julian day, hour, min, sec) column
#              names used to add a computed 'data_hora' attribute.
# receivers ascii (no header), both PRM and OBN:
#   ID X Y DEPTH ANO DIA(juliano) HORA MIN SEG
# ID: first 4 digits = line, last 4 digits = node/receiver number (OBN:
# 9 digits, digits 6-9; PRM: 8 digits, digits 5-8). Older layouts are
# still read: ID X Y DEPTH (OBN) and X Y Z ANO DIA HORA MIN SEG (coord.txt).
_RCV_DATE = (('ano', int), ('dia_juliano', int), ('hora', int),
             ('min', int), ('seg', float))
_RCV_LAYOUTS = (
    (('id', str), ('x', float), ('y', float), ('depth', float)) + _RCV_DATE,
    (('x', float), ('y', float), ('depth', float)) + _RCV_DATE,
    (('id', str), ('x', float), ('y', float), ('depth', float)),
)
_RCV_COMMON = dict(icon=':/icons/nodes.png', size=3, opacity=1.0,
                   formats=('txt',), group='receivers', crs_warning=True,
                   txt_layouts=_RCV_LAYOUTS,
                   txt_split={'id': (('line', 0, 4, int),
                                     ('obn', -4, None, int))},
                   txt_datetime=('ano', 'dia_juliano', 'hora', 'min', 'seg'))
LAYER_DEFS = {
    'prm_receivers': dict(title='PRM receivers', shape='square',
                          color='#00a000', **_RCV_COMMON),
    'obn_receivers': dict(title='OBN receivers', shape='diamond',
                          color='#ff8c00', **_RCV_COMMON),
}

# Computation > Batimetria (toolbar: Batimetria / Curvas de nivel): same
# calculation as nodesqc's Fundo do Mar -- IDW grid of the Z of a receivers
# layer, written as a raster AND contour lines (from the same grid) to
# <Work Directory>/GPKG_out, shown as two layers per source (fixed keys
# bathy_raster_<tag>/bathy_contour_<tag>: a new calculation replaces them).
BATHY_SOURCES = {
    'obn_receivers': dict(field='depth', tag='obn', name='OBN'),
    'prm_receivers': dict(field='depth', tag='prm', name='PRM'),
}
BATHY_DIR = 'GPKG_out'
BATHY_CONTOUR_COLOR = '#1f3a93'
# per-source settings (persisted): None = automatic
BATHY_DEFAULTS = dict(cell_size=None, palette=seafloor.DEFAULT_PALETTE_NAME,
                      invert=False, vmin=None, vmax=None, color_interval=None,
                      discrete=False, contour_interval=None,
                      contour_ramp=False, contour_labels=False)
BATHY_MAX_CELLS = 200000

# Modelagem de Ruido (menu) and Computation > Direcao do ruido: a noise
# source in the water column recorded by every OBN (noise.simulate, traces
# in <Work Directory>/NOISE/*.cseis + .json; old RUIDO/*.npz still read) and
# its direction from the asymmetry of the OBN pairs' cross-correlation
# (noise.direction). Plots for SeaView go to NOISE/PLOT.
NOISE_DIR = 'NOISE'
NOISE_FILTER = "Ruido (*.cseis *.npz);;SeaSeis (*.cseis);;Todos os arquivos (*)"
# receiver layers the noise can be modelled at (first = default) and used
# to fill the X/Y/depth missing in a noise file
NOISE_RECEIVERS = ('obn_receivers', 'prm_receivers')
NOISE_DEFAULTS = dict(kind='drilling', x=None, y=None, depth=10.0, f0=8.0,
                      fmin=5.0, fmax=80.0, duration=120.0, fs=250.0,
                      c=1500.0, snr=0.0, ghost=True, last_file='',
                      dir_fmin=None, dir_fmax=None, dir_c=None, seg_len=20.0,
                      whiten=True, k=8, dmax=None, dir_src_depth=10.0,
                      seaview='', plot_line=None, plot_fmin=None, plot_fmax=None,
                      plot_detrend=True,
                      receivers='obn_receivers', receivers_file='', beam_nfreq=16,
                      beam_mode='strong', beam_phase=True, beam_margin=None,
                      beam_cell=None,
                      file_kind=None, data_file='', data_file_obn='', data_file_prm='',
                      hv_file='', hv_params=None, spec_file='', spec_params=None,
                      quake_file='', quake_params=None,
                      vsg_masters='line', vsg_line=None, vsg_step=1,
                      vsg_rcv='line', vsg_radius=5000.0, vsg_sym=False,
                      vsg_maxlag=None, vsg_plot_mode='window', vsg_root_chosen='',
                      vsg_root_last='', tomo={}, data_dirs=[], data_dir_pick='',
                      lines_dir_obn='', lines_dir_prm='', bathy_last={}, spiral={},
                      **{'ms_' + k: v for k, v in noise.MICRO_DEFAULTS.items()})
# Modelagem de Ruido > VSGs por interferometria: <data>/VSG/<file>/ (beside the
# recorded data: DATA/VSG; modeled noise: NOISE/VSG)
VSG_DIR = 'VSG'
VSG_MICRO_C = 500.0       # default VSG velocity for microseism [m/s]
VSG_MAX_FILE = 2e9          # bytes: one .cseis per line of virtual sources
# Modelagem de Ruido > Gerar microssismo: traces in NOISE/MICROSSISMO
MICRO_DIR = 'MICROSSISMO'
# Gerar ruido (fonte pontual): NOISE/FONTE
FONTE_DIR = 'FONTE'
# noise dialogs: "Tipo de ruido" first, then the files of that kind
# (newest first). Kinds from the 'kind' of the file's .json.
NOISE_FILE_KINDS = (('drilling', 'Broca'), ('ship', 'Navio'),
                    ('broadband', 'Banda larga'), ('tonal', 'Tonal'),
                    ('microseism', 'Microssismo'),
                    ('data', 'Dados gravados (DATA)'),
                    ('other', 'Outros / dados reais (sem .json)'))
# Load Data: recorded .cseis (long records, one trace per receiver) in
# <Work Directory>/DATA; also listed as 'Dados gravados' in the noise dialogs
DATA_DIR = 'DATA'
# its subfolders by receiver type: DATA/OBN (.cseis per line or .h5) and DATA/PRM
# (.h5 recordings, converted to a .cseis beside them on loading); WORK
# folders (intermediate files) are not listed
DATA_KINDS = {'obn': dict(sub='OBN', name='OBN',
                          filter="Dado OBN (*.cseis *.h5 *.hdf5);;"
                                 "So HDF5 (*.h5 *.hdf5);;"
                                 "Todos os arquivos (*)"),
              'prm': dict(sub='PRM', name='PRM',
                          filter="Dado PRM (*.cseis *.h5 *.hdf5);;"
                                 "SeaSeis em registros (*.cseis);;"
                                 "So HDF5 (*.h5 *.hdf5);;Todos os arquivos (*)")}
DATA_SKIP = ('WORK', 'BRUTO', 'TOMO', 'VSG', 'SUPERGATHER')
# arrow tool: line (Plotar ruido, VSG, Supergather) or area (only Supergather)
SEL_MODES = (('line', 'Selecionar por linha (Plotar ruido, VSG, Supergather)'),
             ('rect', 'Selecionar por retangulo (so Supergather)'),
             ('circle', 'Selecionar por circulo (so Supergather)'),
             ('spiral', 'Espiral de Fibonacci a partir de um OBN (so Supergather)'))
GOLDEN = (1.0 + 5 ** 0.5) / 2.0
GOLDEN_ANGLE = 360.0 * (1.0 - 1.0 / GOLDEN)      # 137.508 deg
DATA_RMS_FACTOR = 10   # Load Data PRM: warn about receivers this much louder/weaker
DATA_NEAR_M = 50.0     # a trace and a layer receiver closer than this = same
# Beamforming do ruido: rasters in NOISE/BeamForming
BEAM_DIR = 'BeamForming'
NOISE_BEAM_MAX_CELLS = 250000
# velocity accepted in the noise dialogs: water (~1500 m/s) but also the
# slow Scholte / fast seafloor waves of the microseism
NOISE_C_RANGE = (100.0, 6000.0)
NOISE_BEAM_PALETTE = 'Espectral (arco-iris)'
NOISE_BEAM_DB_FLOOR = -20.0      # raster: dB relative to the peak

HELP_HTML = """
<h2>SEISPAS 1.0 -- Manual rapido</h2>
<p><b>SEISPAS</b> (antes <i>PRM analysis</i>): visualizador de mapa derivado do app OBN Design: <b>PRM receivers</b> e
<b>OBN receivers</b> (ascii) e quantas camadas GPKG forem necessarias.</p>
<p><b>Import layers > Input GPKG layers...</b> (Ctrl+S) -- carrega quantas camadas
quiser (GeoPackage, shapefile ou qualquer formato que o OGR leia; pontos,
linhas ou poligonos; varios arquivos de uma vez). Para cada camada o
programa pede um <b>nome (apelido)</b>, sugerindo o nome do arquivo; a
camada entra no topo do Layer Order e pode ser renomeada depois (botao
direito &gt; Renomear camada). Nome e estilo ficam lembrados para a
proxima vez que o mesmo arquivo for carregado.</p>
<p><b>Import layers > New ascii layers</b> (arquivo .txt delimitado por
espacos/tabs) -- carrega <b>PRM receivers</b> e <b>OBN receivers</b>, quantos
arquivos quiser de cada tipo. Cada arquivo vira uma camada com o <b>nome</b>
que voce der (o do arquivo e sugerido) e as anteriores ficam no mapa;
renomear, estilo e remover: botao direito no Layer Order. Ler de novo um
arquivo que ja esta no mapa atualiza a camada dele. Nome e estilo ficam
lembrados por arquivo. Na modelagem de ruido, <b>Receptores</b> lista cada
camada pelo nome; quando o dado nao traz coordenadas e o mesmo linha + node
existe em varias camadas do mesmo tipo, vale a ultima carregada.
Atalho na barra de ferramentas: o botao <b>R</b> azul (Receptores) -- clique
(esquerdo ou direito) e escolha <b>Carregar OBN receivers</b> ou <b>Carregar
PRM receivers</b>. O dialogo abre na <b>Work Directory</b> ja com o arquivo
selecionado: o ultimo carregado desse tipo ou, se nao houver, o .txt da
pasta cujo nome contem <code>obn</code> (ou <code>prm</code>) e
<code>rec</code> (ex.: <code>OBN_receivers.txt</code>).
Formato esperado do .txt:</p>
<ul>
<li><b>PRM receivers</b> e <b>OBN receivers</b> usam o mesmo formato (sem
cabecalho), 9 colunas: <code>ID X Y PROFUNDIDADE ANO DIA HORA MIN SEG</code>
(DIA = dia juliano). No ID, os <b>4 primeiros</b> digitos sao o numero da
<b>linha</b> e os <b>4 ultimos</b> o numero do <b>node</b>/receptor: OBN com 9
digitos (ex.: <code>1001X0025</code> -&gt; linha 1001, node 25), PRM com 8
(ex.: <code>10100011</code> -&gt; linha 1010, receptor 11). O Info mostra id, line, obn, depth, a data e a
<code>data_hora</code> calculada (ex.: <code>2026 118 16 0 0</code> -&gt;
2026-04-28 16:00:00).</li>
<li>Formatos antigos continuam aceitos, linha a linha: <code>ID X Y
PROFUNDIDADE</code> (sem data) e <code>X Y Z ANO DIA HORA MIN SEG</code> (o
coord.txt antigo, sem ID). Os campos que faltam ficam vazios.</li>
</ul>
<p><b>Batimetria</b> (icone na barra, Ctrl+9, ou Computation) -- pergunta a
camada de pontos e o campo de profundidade: qualquer camada <b>importada</b>
(Import layers &gt; Input GPKG layers) ou <b>carregada</b> (OBN/PRM receivers,
campo depth; Load Data, campo lamina_dagua) -- o campo e sugerido pelo nome
(depth, lamina_dagua, profundidade, wd, z...) -- e faz o mesmo calculo do Fundo do Mar do nodesqc: interpola (IDW, 12
vizinhos, peso 1/d&sup2;) os valores numa grade regular e gera, da MESMA
grade, um <b>raster</b> e as <b>curvas de nivel</b> (marching squares), como
camadas separadas no Layer Order, salvas em
<code>GPKG_out/batimetria_&lt;camada&gt;_&lt;campo&gt;.gpkg</code> /
<code>_contour.gpkg</code> na Work Directory. Calcular de novo substitui o
resultado anterior daquela camada.</p>
<p><b>Curvas de nivel</b> (icone na barra, Ctrl+0) -- escolhe o raster de
batimetria e abre o dialogo das curvas: equidistancia (automatica =
variacao/10, ou fixa), cor unica ou pela escala de cores do raster, largura
e rotulos com o valor; <b>Calcular</b> refaz as curvas a partir do raster (sem
refazer o IDW).</p>
<p>No <b>Layer Order</b>, duplo clique ou botao direito no raster abre a
<b>Escala de cores / intervalos</b>: paleta, inverter, intervalo de valores
(automatico ou min/max fixos), uma cor a cada N m, classes (faixas sem
degrade), opacidade e tamanho da celula (mudar a celula recalcula a
batimetria). Nas curvas abre o dialogo de curvas acima. As escolhas ficam
guardadas por camada de origem. O Info sobre o raster mostra o valor
interpolado.</p>
<h3>Organizacao das pastas do dado (ex.: DATA/PRM)</h3>
<pre>
DATA/PRM/
  BRUTO/    export original (.cseis em registros de 10 s, com o canal 95)
  LINHAS/
    ANO-DIA-HORA-MIN-SEG/   inicio do dado (dia juliano), ex. 2019-045-12-00-00:
                um .cseis continuo por cabo/linha, so receptores vivos, + .json
                (feito pelo Load Data ao abrir o arquivo de BRUTO)
      SUPERGATHER/
        S1/     um arranjo: os nodes (subarranjo.txt) e TODA a inversao dele
                (pares, supergather, filtrados, curva, Vs(z), picks, mapas, SEG-Y)
  VSG/      VSGs calculados dos arquivos de LINHAS (botao VSG), um conjunto
            por arquivo; o Plotar VSG le todos daqui
</pre>
<p>Pasta de linhas fora dessa estrutura: a janela Subarranjos oferece copiar as
linhas para <code>LINHAS/ANO-DIA-HORA-MIN-SEG/</code> (data dos cabecalhos, ou
digitada se eles nao tem tempo; os originais ficam). Pastas antigas continuam
funcionando com <code>TOMO/</code> ao lado de <code>LINHAS/</code>.</p>
<ol>
<li>Salve o export em <code>BRUTO/</code>.</li>
<li><b>Load Data &gt; PRM</b> no arquivo de <code>BRUTO/</code>: junta os registros,
separa por cabo, tira o canal 95 e os mortos e grava em <code>LINHAS/</code>
(abrir de novo reaproveita o que ja existe).</li>
<li><b>SW Inversion &gt; Subarranjos</b>: escolha a pasta <code>LINHAS/</code>; os
nodes vao para o mapa e o subarranjo se escolhe no mapa ou pela coluna Usar.</li>
<li><b>Correlacao dos pares</b>: resultados em
<code>LINHAS/&lt;data&gt;/SUPERGATHER/&lt;arranjo&gt;/</code> (pasta antiga:
<code>TOMO/&lt;subarranjo&gt;/</code>).</li>
</ol>
<h3>SW Inversion (onda de Scholte por ruido ambiente)</h3>
<p>A tomografia esta sendo trazida inteira para o SEISPAS: subarranjos,
correlacao, supergather e inversao de Vs 1D ja estao aqui; os passos seguintes
(pick automatico nos pares, QC, secao e mapas de Vs) por enquanto continuam no
SeaView, menu <b>SW Inversion</b>. Os dois programas leem os mesmos arquivos.
Os botoes <b>S</b> e <b>SV</b> da barra abrem o SeaView.</p>
<ul>
<li><b>SW Inversion &gt; Subarranjos...</b> -- pasta com um <code>.cseis</code>
por linha e um traco continuo por node (ex.: os <code>_hidrofone_L&lt;cabo&gt;</code>
do Load Data; arquivos em registros sao ignorados). Os nodes vao para a camada
<i>SW Inversion: nodes</i>; o subarranjo atual aparece na cor dele.
<b>Selecionar no mapa</b>: arrastar troca, Ctrl+arrastar soma, Shift+arrastar
tira, clique liga/desliga; a coluna <b>Usar</b> poe/tira a linha inteira.
Resumo: nodes, linhas, abertura, espacamento tipico e pares. <b>Salvar</b> grava
o arquivo de subarranjos (mesmo formato do SeaView: <code>pasta_dados</code>,
<code>subarranjo nome cor</code>, uma linha por node). Use um arquivo por
conjunto de dados (PRM separado do OBN). <b>Gerenciar...</b>: todos os
subarranjos do arquivo com a correlacao (data, tamanho, inversao); marque
varios (todos, os sem correlacao, os correlacionados) e apague do arquivo junto
com as pastas <code>TOMO/&lt;nome&gt;</code> (o botao Apagar da janela tambem leva
a pasta, e o arquivo e gravado na hora). Um nome repetido nao e aceito: o atalho
do mapa pergunta se substitui o subarranjo antigo (e os resultados dele), e
Renomear nao troca o nome de um subarranjo com resultados. So e apagada a pasta
cujo <code>parametros.txt</code> aponta este subarranjo e este arquivo, ou a
correlacao interrompida (sem <code>parametros.txt</code>, so com arquivos da
correlacao); pastas de mesmo nome feitas por outro arquivo de subarranjos
ficam. Pastas orfas (subarranjo ja apagado) tambem aparecem.
<b>Posicoes repetidas</b>: uma linha com as mesmas coordenadas de outra (arquivo
copiado) e marcada em vermelho na tabela; a original e a que fica ao lado das
linhas de numero vizinho. Nos subarranjos, um node por posicao: o da copia vira o
da original (aviso no resumo); a correlacao e o <b>Salvar</b> limpam os
subarranjos antigos.</li>
<li><b>SW Inversion &gt; Correlacao dos pares e supergather...</b> -- para o
subarranjo escolhido: em cada janela (com sobreposicao) e em cada node, media
fora, taper, passa-banda, normalizacao no tempo (one-bit ou media movel) e
branqueamento; C<sub>AB</sub>(&tau;) = media das janelas de conj(A)B, &tau; &gt; 0
= onda de A para B; janelas com o node zerado ficam fora do par. Os arquivos
precisam ter o mesmo dt; o trecho usado e o tempo comum a todos (cabecalhos de
tempo). QC por par: SNR na janela d/c<sub>max</sub> - folga ... d/c<sub>min</sub>
+ folga e assimetria (E+ - E-)/(E+ + E-). Supergather: soma dos dois lados,
empilhada em classes de offset (fold minimo, buracos curtos interpolados).
Saida em <code>LINHAS/&lt;data&gt;/SUPERGATHER/&lt;arranjo&gt;/</code>, a pasta
do arranjo (pasta antiga, nao datada: <code>TOMO/&lt;subarranjo&gt;/</code> ao
lado de <code>LINHAS/</code>, ou dentro da pasta se ela tiver outro nome):
<code>pares.cseis</code>, <code>pares_soma.cseis</code>,
<code>supergather.cseis</code>, <code>pares.txt</code>,
<code>parametros.txt</code>; o supergather pode ser aberto no SeaView no fim.
Banda: comece em fmin = 0,1 Hz (abaixo disso o modo comum lento do PRM domina
com o branqueamento).</li>
<li><b>SW Inversion &gt; Filtro f-k do supergather (guiada x Scholte)...</b> --
f-k do supergather (espelhado em offset e tempo, com zeros nas bordas) e uma
linha f = c k: <i>velocidade constante</i> (um clique no f-k escolhe c) ou
<i>linha desenhada</i> (cliques poem pontos, direito apaga). Acima da linha
(c alto) ficam os <b>modos guiados</b> (c &gt; Vp da agua, so acima dos cortes;
curvas de Pekeris com a lamina e o Vp do fundo); abaixo, a <b>Scholte</b>. Abaixo
do primeiro corte nao ha guiada e tudo vai para a Scholte. Escolhida a linha, o
botao azul <b>Filtrar e mostrar sismogramas</b> abre outra janela com o
supergather sem filtro, a guiada e a Scholte; o botao verde <b>Salvar filtrados</b>
grava <code>supergather_guiada.cseis</code>, <code>supergather_scholte.cseis</code> e
<code>fk_filtro.txt</code> (guiada + Scholte = original). Ao fechar sem salvar a
linha atual, a janela pergunta; a Curva de referencia avisa em vermelho se os
filtrados sao mais velhos que o supergather (filtro de uma correlacao anterior).</li>
<li>No Filtro f-k, o botao azul <b>Comparar f-c</b> mostra o D(f, c) do sem filtro,
da guiada e da Scholte lado a lado, com a linha atual.</li>
<li><b>SW Inversion &gt; Curva de dispersao de referencia (pick no D(f, c))...</b> --
escolha o subarranjo e o supergather (<i>Scholte (filtro f-k)</i>, <i>sem filtro</i>
ou <i>guiada</i>). <b>Mutagem</b> opcional (acima e zerado): <i>linha desenhada</i>
ou <i>velocidade</i> (fica t &gt; x/v + folga). D(f, c) por phase-shift (Park et al.
1998): clique esquerdo = pick do modo fundamental de Scholte (ajustado ao maximo
da coluna), direito apaga; um clique sem arrastar pica tambem com a lupa ativa, e
a roda do mouse da zoom. Referencias: lambda = 2 dx (aliasing), lambda = abertura,
velocidade da agua, modos de Pekeris e a linha do filtro f-k. <b>Salvar curva</b>
grava <code>curva_referencia.txt</code> (e a imagem D(f, c)); <b>Inversao 1D</b>
salva e abre a inversao.</li>
<li><b>SW Inversion &gt; Inversao 1D da curva de referencia...</b> -- le a curva do
subarranjo. <b>Gerar modelo inicial</b> (camadas crescendo com a profundidade,
Vs ~ c/0,9 em lambda/2,5, Vp linear ate o Vp na base) e <b>Inverter</b>
(Levenberg-Marquardt em ln Vs com suavizacao; Vp, densidade e espessuras fixos;
Vs &lt; Vp/1,2). A lamina d'agua vem da camada OBN/PRM receivers (profundidade nos
nodes do subarranjo) quando carregada. Resultado em
<code>TOMO/&lt;subarranjo&gt;/inversao_vs.csv</code>, no formato do SeaView; ao
reabrir, o CSV salvo depois da curva e carregado. Botao <b>Ajuda</b> das janelas:
detalhes e a fisica.</li>
<li><b>SW Inversion &gt; Inversao de Vs</b>: tres metodos, um submenu cada.
<b>1 - Bessel</b> (velocidade de fase pelos zeros de J0): os dois itens abaixo.
<b>2 - FTAN</b> (velocidade de grupo pelo pico da envoltoria): item mais abaixo.
<b>3 - Minigather</b> (supergathers locais): em breve.</li>
<li><b>1 - Bessel &gt; Picks por par (zeros de J0)...</b> -- velocidade de fase do
modo fundamental de Scholte de cada par de <code>pares.cseis</code>:
  <ul>
  <li>Cruzamentos por zero da parte real do espectro cruzado (~ J0(2&pi; f r / c)),
  depois do filtro casado com a referencia. A referencia e o modelo invertido ou a
  curva de referencia.</li>
  <li>Criterios: tolerancia, r/&lambda; minimo e maximo (automatico 1/(2 tolerancia),
  onde a tolerancia ainda separa os ramos de J0) e SNR.</li>
  <li>Graficos de QC e navegacao par a par.</li>
  <li>Grava <code>picks_pares.txt</code>, <code>dispersao_pares.txt</code> e
  <code>assimetria_pares.txt</code> no formato do SeaView.</li>
  </ul></li>
<li><b>1 - Bessel &gt; Mapas c(x, y, f) e Vs 3D...</b> -- de
<code>dispersao_pares.txt</code> ao Vs em profundidade:
  <ul>
  <li>Mapas de velocidade de fase por frequencia: raios retos entre os nodes, modelo
  suave. Suavizacao e amplitude escolhidas por validacao cruzada deixando nodes de fora;
  frequencia cujo mapa nao preve os pares de fora fica plana e nao entra no Vs.</li>
  <li>Modelo medio: o <code>inversao_vs.csv</code> reajustado a mediana dos pares.</li>
  <li>Vs 1D em cada celula (anomalias dos mapas sobre a curva do modelo medio),
  processos em paralelo.</li>
  <li><i>Mostrar no mapa</i>: o mapa c(f) ou a fatia de Vs como camada de celulas
  (UTM, girada com a grade) neste mapa, com barra de cor na legenda.</li>
  <li>Grava <code>mapas_velocidade_fase.txt</code>, <code>vs_celulas.txt</code> e
  <code>vs_3d.sgy</code>, <code>vs_rel_3d.sgy</code>, <code>vs_sens_3d.sgy</code> no
  formato do SeaView (pergunta antes de substituir os do SeaView).</li>
  </ul></li>
<li><b>2 - FTAN &gt; Picks de velocidade de grupo por par...</b> -- velocidade de
grupo do modo fundamental de Scholte de cada par de <code>pares.cseis</code>:
  <ul>
  <li>A correlacao simetrica passa por 41 filtros gaussianos estreitos; o pico da
  envoltoria (sinal analitico) da o tempo de grupo r/U, na frequencia instantanea.</li>
  <li>Janela de busca t<sub>ref</sub> &plusmn;30 % em torno do U da referencia: os modos
  guiados ficam fora. Atraso do grupo &ge; 3 periodos (a envoltoria nao pode encostar no
  lag zero; com U ~ 0,46 c, r/&lambda; ~ 1,4), pico dentro da janela, SNR.</li>
  <li>Diagrama FTAN de cada par e comparacao com o Bessel nos mesmos pares
  (correlacao das anomalias de U e de c).</li>
  <li>Grava <code>picks_grupo_pares.txt</code> e <code>grupo_pares.txt</code> (layout do
  <code>dispersao_pares.txt</code>). Proximo passo: mapas U(x, y, f) e Vs.</li>
  </ul></li>
</ul>
<h3>Load Data (dado gravado)</h3>
<p>A pasta <code>DATA</code> da Work Directory tem uma subpasta por tipo de
receptor (as pastas <code>WORK</code> dentro delas sao ignoradas). O botao
<b>D</b> azul da barra abre o mesmo menu.</p>
<ul>
<li><b>Load Data &gt; Carregar pasta de linhas OBN / PRM</b> (Ctrl+D /
Ctrl+Shift+D) -- o uso normal: escolha a pasta <code>DATA/LINHAS</code>; todas
as linhas dela entram numa <b>camada so</b>, lendo so os cabecalhos, com
<i>id, linha, node, x, y, lamina_dagua, arquivo, traco, inicio</i> (lamina das
camadas OBN/PRM receivers quando o arquivo nao tem). O relatorio da duracao,
amostragem e alinhamento de cada arquivo. A pasta passa a ser a pasta de dados
do <b>Plotar ruido</b>, do <b>VSG</b> e da <b>SW Inversion</b>, onde se
escolhe a linha (botao direito na camada &gt; plotar tambem abre o Plotar dado
com todas as linhas). Uma pasta de exports em registros (fora de LINHAS) e
juntada antes, como no item abaixo.</li>
<li><b>Seta</b> (Selecionar, Ctrl+7) -- com o dado carregado. O <b>modo</b> e
escolhido na setinha ao lado do icone (ou botao direito nele, ou no menu do
mapa): <b>linha</b> -- um clique num receptor seleciona a linha dele, clicar
noutra troca, Ctrl+clique soma/tira linhas; <b>retangulo</b> / <b>circulo</b>
-- arraste a area (Ctrl soma, Shift tira); <b>espiral de Fibonacci</b> --
clique no OBN central: <i>caracol</i> (espiral aurea de um braco, r = r0
&phi;<sup>2&theta;/&pi;</sup>, o raio cresce &phi; = 1,618 a cada quarto de volta;
OBNs igualmente espacados em log r, entao as distancias entre pares ficam em
escala log -- boa para dispersao de banda larga) ou <i>girassol</i> (angulo
aureo 137,5&deg;, r = R&radic;(k/N): area e azimutes uniformes, distancias
concentradas no meio). Parametros: nº de OBNs, raio maximo, r0 (padrao = o
espacamento), azimute inicial e sentido; previa ao vivo no mapa (curva teorica,
pontos x e OBNs escolhidos = o mais proximo de cada ponto, sem repetir, a menos
de 0,75 do espacamento). Os nodes ficam amarelos e o canto
inferior direito do mapa mostra a selecao (linha, nodes, comprimento,
azimute, espacamento, lamina d'agua, duracao; ou nodes por linha, area,
distancias entre pares e cobertura de azimutes em classes de 10&deg;).
<b>Botao direito no mapa</b>: <i>Plotar ruido</i> e <i>Calcular VSGs</i> so com
UMA linha selecionada por linha (selecao por area serve so ao supergather);
<i>Supergather dos nodes selecionados</i> com qualquer selecao -- vira um
subarranjo (nome sugerido L1281, Ret1, Circ1...) -- na pasta datada, a pasta
<code>SUPERGATHER/&lt;nome&gt;/</code>; na antiga, em
<code>TOMO/subarranjos.txt</code> da pasta (ou
<code>subarranjos_&lt;pasta&gt;.txt</code> se aquele for de outra pasta) -- e abre
a correlacao dos pares e supergather. Clique fora limpa; Pan solta a
ferramenta.</li>
<li><b>Load Data &gt; Carregar arquivo(s) OBN</b> -- um <code>.cseis</code>
de <code>DATA/OBN</code> (ex.: <code>DATA/OBN/L1281.cseis</code>), um traco
por receptor, que pode ser de longa duracao: so os cabecalhos sao lidos (as
amostras ficam no disco). Camada <i>Dado OBN</i> (quadrados azuis).
Tambem aceita <code>.h5</code> com um unico <code>/data</code> (receptor x
canal x amostra), <code>/header</code> e <code>/metadata</code> (ex.:
<code>0103100900.h5</code>): e convertido direto em
<code>&lt;nome&gt;_hidrofone.cseis</code> e
<code>&lt;nome&gt;_geofone_vertical.cseis</code> ao lado do <code>.h5</code>, e o
hidrofone e carregado (para o geofone, abra o <code>.cseis</code> dele).
<b>Varios .h5</b> (Ctrl ou Shift + clique) sao juntados no tempo num so
<code>.cseis</code>, um traco longo por receptor; tempo sem arquivo fica com
zeros. Os cabecalhos <code>ano mes dia hora min seg</code> tem o inicio do
primeiro arquivo. O id vem
do numero depois de <code>RID</code> em <code>sensor_id</code>. O inicio e o
<code>/header/time</code> na hora de <code>/metadata</code>; se as horas forem
diferentes, a mensagem avisa.</li>
<li><b>Load Data &gt; Carregar dado PRM</b> (Ctrl+Shift+D) -- formato
padrao: <code>.cseis</code> exportado em registros (ver <i>.cseis em
registros</i> abaixo, ex.: <code>DATA/PRM/PRM_118_16_00_L101-102.cseis</code>);
o dialogo mostra <code>.cseis</code> e <code>.h5</code> juntos. Tambem aceita
uma gravacao do PRM em HDF5 de <code>DATA/PRM</code> (ex.:
<code>20260214083000_HIDROFONE_50ms.h5</code>): um grupo por receptor (id de
8 digitos, GroupX/GroupY) com os registros curtos (ex.: 10 s) do componente
<code>P_Hydrophone</code> e o inicio de cada registro (Year Day Hour Minute
Second). Na primeira vez os registros de cada receptor sao juntados, cada um
no seu tempo, num <code>.cseis</code> ao lado do <code>.h5</code> (mesmo
nome, com um <code>.json</code>); depois ele e reaproveitado. A mensagem diz
se algum receptor comeca mais tarde, se faltam registros (ficam zeros) e
quais receptores estao mortos (sinal constante). Camada <i>Dado PRM</i>
(quadrados laranja). Precisa do modulo <code>h5py</code>
(<code>sudo dnf install python3-h5py</code>).</li>
<li><b>.cseis em registros</b> (OBN ou PRM) -- arquivo exportado do campo com
varios registros curtos por receptor (ex.: <code>PRM_118_16_00_L101-102.cseis</code>,
registros de 10 s, <code>SENSOR</code> 11 hidrofone e 95 bobina de
calibracao, tudo misturado). E reconhecido sozinho e, na primeira vez, os
registros de cada receptor (id de <code>obnd</code>, senao <code>obn_id</code>,
<code>cable/obn</code> ou <code>rec_x/rec_y</code>) sao juntados, cada um no
seu tempo (<code>ano dia hora min seg</code> ou <code>time_samp1</code>), num
<code>&lt;nome&gt;_&lt;sensor&gt;_L&lt;cabo&gt;.cseis</code> ao lado (ex.:
<code>_hidrofone_L1010</code>), <b>um arquivo por sensor e por cabo</b> (o cabo
= 4 primeiros digitos do id; um traco por receptor, como as linhas da
SW Inversion do SeaView); a calibracao (95) fica de fora. Os arquivos do
hidrofone sao carregados juntos, uma camada por cabo. Os
registros sao interpolados no eixo de tempo comum, entao o comprimento do
registro nao precisa ser multiplo do dt (10 s a 64 ms = 156,25 amostras).
Guarde o export bruto numa subpasta <code>BRUTO</code> (ex.:
<code>DATA/PRM/BRUTO/</code>): os arquivos juntados vao para
<code>DATA/PRM/LINHAS/</code>, que e a pasta a escolher na SW Inversion
(do SeaView ou do SEISPAS), so com as linhas. Tempo sem registro fica zero. Arquivo cortado: usa os tracos inteiros e
avisa. Receptores que nao registraram nada (sinal constante) ficam
<b>fora do .cseis</b> -- o SeaView so recebe os vivos -- e vao para a camada
<i>Mortos</i> (cruz cinza), ao lado da camada <i>Dado</i> dos vivos.</li>
</ul>
<p>Ao ler:</p>
<ul>
<li><b>alinhamento do tempo</b> -- compara o inicio de cada traco pelos
cabecalhos <code>ano dia hora min seg</code> (tambem aceitos
<code>year/julian_day/hour/min/sec</code>) ou, sem eles,
<code>time_samp1</code> (+ <code>time_samp1_us</code>). Alinhados = todos
comecam dentro de meia amostra; se nao, lista os tracos atrasados e o
atraso. Sem cabecalho de tempo o aviso diz que nao foi possivel checar;</li>
<li><b>camada no mapa</b> (<i>Dado &lt;arquivo&gt;</i>) com os receptores do
arquivo: coordenadas de <code>rec_x/rec_y</code> ou, se faltarem, das camadas
OBN/PRM receivers (mesma linha + node). Info: id, linha, receptor, traco,
profundidade, inicio e atraso. A linha vem de <code>linenum</code> ou do
nome do arquivo (<code>L&lt;linha&gt;</code>) e o node de <code>rcv</code>.</li>
</ul>
<p><b>Para plotar o dado</b>: no <b>Layer Order</b>, botao direito na camada
dele &gt; <b>Plotar dado (SeaView)...</b>. Cada arquivo carregado fica na sua
propria camada.</p>
<p><b>Plotar so alguns nodes</b>: botao direito na camada &gt; <b>Selecionar
nodes no mapa para plotar...</b> (ou o botao <b>Selecionar no mapa</b> do
dialogo Plotar dado). No mapa: <b>arrastar</b> um retangulo troca a selecao,
<b>Ctrl+arrastar</b> soma, <b>Shift+arrastar</b> tira e um <b>clique</b> num
node liga/desliga. Os nodes escolhidos ficam em verde (camada <i>Nodes
selecionados para plotar</i>) e o dialogo passa para <b>Nodes selecionados
no mapa</b>: <b>Plotar</b> grava so esses tracos (ordenados por linha e node)
para o SeaView. A selecao fica guardada enquanto o programa esta aberto:
botao direito na camada &gt; <b>Plotar nodes selecionados</b> ou <b>Limpar
selecao de nodes</b>.</p>
<p>O arquivo passa a ser tambem o atual de <b>Plotar ruido</b> e dos outros dialogos de
ruido (direcao, beamforming, VSG): em <b>Tipo de ruido</b> escolha <b>Dados
gravados (DATA)</b>. Esses dialogos leem as amostras inteiras na memoria --
num arquivo muito longo isso pode demorar. Os arquivos de DATA nunca
aparecem em <i>Apagar ruidos e derivados</i>.</p>
<h3>Espectrograma (todo o tempo)</h3>
<p>Botao <b>Espectrograma</b> da barra (ao lado do H/V), <i>Computation &gt;
Espectrograma (todo o tempo)...</i> ou <b>Ctrl+E</b>: escolha um .cseis
<b>em registros</b> (export SEG-Y nao concatenado, cada traco com o seu tempo
nos cabecalhos) ou <b>continuo</b> (DATA/LINHAS). A janela mostra o
espectrograma de um canal (receptor x sensor, o hidrofone primeiro) em todo o
intervalo de tempo do arquivo: <b>branco</b> = sem registro (ou janela
incompleta), <b>cinza</b> = registros zerados (sem sinal).</p>
<ul>
<li>Janelas de registros inteiros e consecutivos com sinal (padrao 120 s,
passo 60 s). Resolucao ~1,5/T: 120 s -&gt; 0,0125 Hz; infragravidade
(&lt; 0,03 Hz) pede 600 s ou mais.</li>
<li>Os registros nao sao emendados nem interpolados: o espectro de cada janela
e a transformada de Fourier nos <b>tempos verdadeiros</b> das amostras (DFT nao
uniforme), depois de tirar media e tendencia, Hann; PSD em dB rel. 1 un²/Hz
(sem calibracao). Registros de 10 s a 64 ms tem 157 amostras para 156,25
intervalos: emendar deslocaria todas as frequencias 0,48 % e interpolar perde
ate ~6 dB perto de Nyquist. Limite: perto de Nyquist o piso pode ler 1-4 dB
alto quando a banda baixa esta ~45 dB acima.</li>
<li>Ao lado: mediana e 10-90 % das janelas; <b>clique numa coluna</b> e o
espectro dela aparece em vermelho. <b>So com sinal</b> limita o tempo ao
trecho calculado.</li>
<li><b>Linhas da lamina</b>: ressonancias f_n = (2n-1) c_w/4H (fundo rigido,
H do cabecalho) e cortes dos modos guiados (Vp do fundo) -- nao confundir os
dois.</li>
<li><b>Salvar PNG</b> (verde): NOISE/ESPECTROGRAMA.</li>
</ul>
<h3>Terremotos no dado</h3>
<p>Botao <b>Terremotos</b> da barra, <i>Computation &gt; Terremotos no dado...</i>,
<b>Ctrl+Shift+E</b> ou botao direito numa camada de Load Data &gt; <i>Achar
terremotos no dado</i>. <b>Buscar no USGS</b> baixa o catalogo publico (precisa
de internet; so as datas e a magnitude minima sao enviadas) e guarda o .csv em
NOISE/SISMOS, usado de novo sem internet. O cabecalho precisa ter hora (UTC) e
coordenadas, e o CRS do projeto precisa ser o do dado.</p>
<ul>
<li>Para cada sismo: distancia ao receptor, hora da P (P, Pdif ou PKP) e da S no
modelo IASP91 e janela das ondas de superficie (U = 4,2 a 2,6 km/s).</li>
<li><b>visto</b>: energia em 0,5-2 Hz na hora da P, 3 dB acima do maior valor do
ruido anterior (40 min ou mais). Teste em horas ao acaso no PRM 40200161: 0
falsos em 261.</li>
<li><b>possivel</b>: so ondas de superficie (0,04-0,1 Hz). A janela e longa e outro
sismo ou ruido pode cair nela: no mesmo teste, ~1 em cada 4 por acaso.</li>
<li><b>degraus no dado</b>: saltos de DC nas emendas dos registros criam energia
falsa em baixa frequencia; a superficie nao e avaliada.</li>
<li>Clique num sismo: mapa (distancia e azimute a partir do receptor), as duas
bandas, espectrograma e a P de perto. Linhas vermelhas = degraus.</li>
</ul>
<h3>Modelagem de Ruido</h3>
<p>Simula uma fonte de ruido continua na lamina d'agua (sonda de perfuracao,
navio, bomba...) gravada por todos os OBNs e estima de onde ela vem pela
<b>assimetria da correlacao cruzada</b> entre pares de OBNs (interferometria
de ruido). Fluxo de trabalho:</p>
<ol>
<li>carregue a camada <b>OBN receivers</b> e/ou <b>PRM receivers</b>
(posicao e profundidade de cada receptor);</li>
<li><b>Modelagem de Ruido &gt; Gerar ruido</b> -- escolha em
<b>Receptores</b> onde o ruido e gravado (OBN receivers ou PRM receivers) e
gere os tracos (<code>NOISE/FONTE/ruido_&lt;tipo&gt;_*.cseis</code>; nas posicoes do
PRM, <code>NOISE/FONTE/ruido_prm_&lt;tipo&gt;_*.cseis</code>). Tudo o que segue
(direcao, plot, QC) vale igual para os dois; onde o texto diz OBN, leia
"receptor". Um PRM sem ID (coord.txt antigo) recebe o id
<code>0000P&lt;n&gt;</code> (linha 0, node = posicao no arquivo);</li>
<li><b>Computation &gt; Direcao do ruido</b> -- setas por OBN, azimute e
posicao estimada no mapa;</li>
<li><b>Computation &gt; Beamforming do ruido</b> -- mapa de potencia das
posicoes possiveis da fonte (mais resolucao, separa fontes; cuidado com
aliasing e tempo de calculo);</li>
<li><b>Plotar ruido</b> (icone na barra) -- os tracos no SeaView; a
correlacao entre receptores e feita no <b>VSG</b>.</li>
<li><b>SV</b> (icone na barra) -- abre o SeaView vazio (por exemplo para o
menu SW Inversion); usa o caminho de Preferences &gt; Caminho do seaview.sh.</li>
<li><b>S</b> (icone na barra, Ctrl+Shift+S; tambem em SW Inversion &gt; Abrir
supergather) -- lista os subarranjos ja correlacionados (TOMO/&lt;subarranjo&gt;,
o mais recente primeiro, com nodes, pares, janela e banda) e abre o
supergather escolhido no SeaView; "Outro arquivo..." para escolher um
.cseis qualquer.</li>
</ol>
<p>Ruido ambiente do swell (microssismo, sem fonte pontual):
<b>Modelagem de Ruido &gt; Gerar microssismo</b> (ver abaixo).</p>
<p><b>Escolha do arquivo</b> (Plotar ruido, Direcao, Beamforming e VSG):
primeiro o <b>Tipo de ruido</b> (Broca, Navio, Banda larga, Tonal,
Microssismo; entre parenteses quantos arquivos ha), depois o <b>Arquivo</b>
-- so os daquele tipo, do mais novo para o mais antigo, com data/hora,
receptores (OBN/PRM) e os parametros principais (fonte e banda, ou Tp/Hs/
angulo do microssismo). O tipo vem do <code>.json</code> de cada arquivo;
<code>.cseis</code> sem <code>.json</code> (dados reais) aparecem em
<b>Outros</b>. O botao <b>...</b> continua escolhendo qualquer arquivo (ou
varios .cseis). Pastas: <code>NOISE/FONTE</code> (fonte pontual),
<code>NOISE/MICROSSISMO</code>, <code>NOISE/VSG</code>,
<code>NOISE/BeamForming</code> e <code>NOISE/PLOT</code>.</p>
<p><b>Linha no mapa</b> (Plotar ruido e VSG): ao escolher a linha, os seus
receptores aparecem no mapa (camada <b>Linha N -- k OBNs/PRMs</b>, circulos
magenta; o Info mostra id, linha, receptor e profundidade). No VSG (fontes virtuais de uma linha), as <b>fontes virtuais</b>
aparecem como estrelas verdes (uma a cada N). Com <b>Todas</b> as linhas a
camada sai do mapa.</p>

<h4>Gerar ruido</h4>
<p><b>Modelagem de Ruido &gt; Gerar ruido</b> (ou <b>clicar a fonte no
mapa</b>) -- parametros:</p>
<ul>
<li><b>Tipo de ruido</b> -- ver "Tipos de ruido e espectro" abaixo;</li>
<li><b>X, Y, profundidade</b> da fonte (o dialogo mostra a lamina d'agua do
OBN mais proximo, para a fonte nao ficar abaixo do fundo);</li>
<li><b>f0</b> -- frequencia fundamental das linhas tonais (broca, tonal) ou
taxa de pa do helice (navio);</li>
<li><b>Banda</b> fmin-fmax -- todo o sinal e filtrado nela;</li>
<li><b>Duracao</b> e <b>amostragem</b> -- quanto mais longo, mais janelas
para empilhar a correlacao e mais estavel a direcao (120 s com janelas de
20 s = 6 janelas); o dialogo estima a memoria;</li>
<li><b>Velocidade do som</b> c (agua homogenea);</li>
<li><b>SNR</b> -- ruido local independente somado a cada OBN (razao RMS
sinal/ruido em dB; 0 dB = mesma energia; valores negativos = ruido da fonte
abaixo do ruido local);</li>
<li><b>Ghost</b> -- reflexao na superficie do mar.</li>
</ul>
<p>Propagacao: cada OBN recebe o sinal da fonte atrasado de r/c e atenuado
por 1/r (r = distancia 3D fonte-OBN). Com o ghost, soma-se a fonte-imagem
(acima da superficie, na mesma profundidade, coeficiente de reflexao -1).
Nao ha reflexao no fundo nem variacao de velocidade com a profundidade.
Os tracos (hidrofone, pressao) vao para
<code>NOISE/FONTE/ruido_&lt;tipo&gt;_&lt;data&gt;.cseis</code> na Work Directory
(formato SeaSeis, abre direto no SeaView), com um
<code>.json</code> de mesmo nome guardando os parametros da modelagem
(tipo, fonte, banda, c...), e a fonte aparece no mapa (estrela vermelha).
Cabecalhos de cada traco: <code>ffid</code>/<code>linenum</code> = linha,
<code>rcv</code> = OBN, <code>chan</code> = 1 (uma componente; o plugin
Interferometria do SeaView pareia por <code>chan</code>), <code>obn_id</code> = id do OBN,
<code>rec_x</code>/<code>rec_y</code>/<code>rec_wdep</code> = posicao e
profundidade do OBN, <code>sou_x</code>/<code>sou_y</code>/<code>sou_z</code>
= posicao e profundidade da fonte, <code>offset</code> = distancia
horizontal fonte-OBN.</p>

<h4>Tipos de ruido e espectro</h4>
<ul>
<li><b>Broca de perfuracao</b> -- soma de:
  <ol>
  <li>uma <b>serie harmonica</b>: senoides em f0, 2&middot;f0, 3&middot;f0...
  ate fmax, com amplitude caindo como 1/&radic;k (k = numero do
  harmonico);</li>
  <li>um <b>ruido de banda larga</b> filtrado na banda -- o "chao" entre os
  picos;</li>
  <li>uma <b>modulacao de amplitude</b> de 20 % em f0/4, imitando a
  rotacao.</li>
  </ol>
  No espectro aparece <b>um pico a cada f0</b> (com f0 = 8 Hz: 8, 16, 24,
  32 Hz...) com picos laterais pequenos a &plusmn;f0/4 de cada um (efeito da
  modulacao). A frequencia de cada linha varia devagar e ao acaso (~0,2 %),
  porque maquina nenhuma gira perfeitamente estavel -- por isso os picos tem
  alguma largura, maior nos harmonicos altos.</li>
<li><b>Navio / helice</b> -- cavitacao (ruido 1/f, "rosa") modulada em
amplitude pela taxa de pa f0, mais harmonicos de f0 ate 12&middot;f0.</li>
<li><b>Banda larga</b> -- ruido branco filtrado na banda, sem picos.</li>
<li><b>Gerador / bomba (tonal puro)</b> -- so a serie harmonica (amplitude
1/k, variacao de frequencia minima), sem banda larga.</li>
</ul>
<p><b>Na vida real</b>, uma sonda ou navio-sonda tem exatamente esse tipo de
espectro -- linhas tonais com harmonicos sobre um fundo de banda larga --
vindas da rotacao da coluna/broca (alguns Hz), das bombas de lama
(golpes por minuto), dos geradores a diesel (ex.: 1800 rpm = 30 Hz, mais a
frequencia de ignicao dos cilindros) e dos thrusters do posicionamento
dinamico (frequencia de pa). O f0 = 8 Hz padrao e so um exemplo, nao um valor
medido: com o espectro de uma sonda real ajuste f0 e a banda para ficar
parecido. Para conferir, gere com outro f0 (os picos mudam de espacamento)
ou com banda larga (os picos somem).</p>
<p>O <b>ghost</b> tambem deixa uma marca periodica no espectro, mas sao
<b>vales</b> (notches), nao picos: em multiplos de ~c/(2 &middot;
profundidade da fonte) -- com a fonte a 10 m, a cada ~75 Hz.</p>

<h4>VSGs por interferometria</h4>
<p><b>Botao VSG</b> (verde, na barra; Ctrl+G) ou <b>Modelagem de Ruido &gt;
VSGs por interferometria</b>. Cada receptor escolhido vira uma <b>fonte
virtual</b> A: as correlacoes empilhadas &Ccirc;<sub>AB</sub>(&tau;) com os
receptores B formam o seu <b>registro de tiro virtual</b> (virtual shot
gather, VSG). Na matriz de correlacoes C<sub>ij</sub> (referencia i, receptor
j), uma linha (i fixo) e um VSG e uma coluna (j fixo) e um CRG virtual. Com
iluminacao favoravel, &Ccirc;<sub>AB</sub>(&tau;) &prop; [G(B, A, &tau;) +
G(B, A, -&tau;)] * S(&tau;) (eq. 16): estimativa da resposta entre os
receptores, nao um tiro impulsivo; a assimetria causal/nao causal informa a
direcao das fontes efetivas. Dispersao dos VSGs: D(&omega;, c) por
phase-shift stacking (eq. 17).</p>
<ul>
<li>Ao apertar o botao, as <b>fontes virtuais ja calculadas</b> (estrelas verdes,
como no Plotar VSG) aparecem no mapa; a linha nova entra assim que termina.</li>
<li><b>Dados gravados</b>: escolha so a <b>Pasta</b> (ex.: <code>DATA/LINHAS</code>);
entram todas as linhas dela (so os cabecalhos sao lidos) e a <b>Linha</b> abaixo
escolhe qual -- no calculo so os tracos usados sao lidos do disco, e o conjunto
leva o nome dos arquivos usados (ex.: <code>DATA/VSG/L1281</code>). Arquivo sem
<code>.json</code> conta como dado gravado (velocidade "do arquivo" = 500 m/s).</li>
<li><b>Fontes virtuais</b>: os receptores de uma linha ou de todas, um a cada
N (N = 1: todos).</li>
<li><b>Receptores do VSG</b>: os da mesma linha (offset com sinal: negativo
para numeros menores) ou todos dentro de um raio (offset = distancia; o
cabecalho <code>azim</code> da o azimute fonte virtual -&gt; receptor).</li>
<li><b>Banda, janela, branqueamento</b>: como na Direcao do ruido. A
<b>velocidade</b> deve ser a da onda mais lenta que se quer ver (ex.:
Scholte), pois define o atraso maximo automatico = maior distancia/c +
0,5 s; "do arquivo" = 500 m/s para microssismo e dado gravado (Scholte),
senao a velocidade do arquivo. <b>Simetrizar</b>: media dos lados causal e nao causal (so atrasos
&tau; &gt;= 0), util com ruido pouco direcional.</li>
</ul>
<p>Os espectros de cada receptor sao calculados uma vez so e reaproveitados
em todos os pares. Antes de calcular, o dialogo mostra o numero de fontes
virtuais, de tracos e o tamanho (todas as linhas com raio grande pode
chegar a dezenas de GB: use uma fonte a cada N). Saida:
<code>VSG/&lt;arquivo de ruido&gt;/VSG_L&lt;linha&gt;.cseis</code>, com a pasta VSG
<b>ao lado do dado</b> (dado PRM de <code>DATA/LINHAS</code> -&gt; <code>DATA/VSG</code>;
OBN de <code>OBN/DATA</code> -&gt; <code>OBN/DATA/VSG</code>; ruido modelado -&gt;
<code>NOISE/VSG</code>) (um
arquivo por linha de fontes virtuais; <code>_sim</code> se simetrizado) e
<code>vsg_params.json</code> com os parametros. Cabecalhos:
<code>vsg</code> = id do receptor de referencia A (4 primeiros digitos =
linha, 4 ultimos = receptor; identifica o VSG, para ordenar/selecionar no
SeaView), <code>ffid</code>/<code>source</code> = receptor da fonte virtual,
<code>sou_line</code> = sua linha, <code>sou_x/sou_y</code> = sua posicao,
<code>rcv</code>/<code>linenum</code> = receptor, <code>chan</code> = 1,
<code>offset</code>, <code>azim</code>, <code>delay_time</code> = atraso do
primeiro sample (ms, negativo).</p>
<h4>Plotar VSG e dispersao D(f, c)</h4>
<p><b>Botao VSG com estrela</b> (Ctrl+Shift+G) ou <b>Modelagem de Ruido &gt;
Plotar VSG</b>. Aparecem no mapa <b>todos os OBNs</b> (fontes virtuais,
estrelas verdes) de todas as linhas do diretorio (padrao <code>DATA/VSG</code>,
ou o ultimo usado: junta todos os conjuntos, uma linha por arquivo de ruido;
linha repetida vem do conjunto mais recente). <b>Clique o OBN de
referencia</b>: a linha e a dele; cada clique plota outro VSG. <b>Botao
direito no icone</b> (ou a setinha): <i>Escolher diretorio de VSGs (e
modo)</i> -- outro diretorio ou um conjunto so -- e o modo: <b>Janela do
SEISPAS</b> (padrao, descrita abaixo) ou <b>SeaView direto</b> (cada
referencia clicada grava aquele VSG em NOISE/PLOT,
<code>&lt;conjunto&gt;_VSG_L&lt;linha&gt;_R&lt;receptor&gt;.cseis</code>, e abre no
SeaView). <b>Clique no receptor de
referencia A</b>: abre a janela com o seu VSG, &Ccirc;<sub>AB</sub>(&tau;)
para os receptores B (eixo x = offset, &tau; para baixo). <b>VSG</b>: padrao
so o lado <b>causal</b> (&tau; &gt;= 0); opcoes nao causal (invertido no
tempo), media dos dois lados ou completo (-&tau; a +&tau;). No mapa aparecem
a fonte virtual (estrela amarela) e os receptores do VSG (magenta). Cada novo clique troca o VSG; as setas e a
lista da janela tambem. Volte ao Pan para sair do modo de clique.</p>
<ul>
<li><b>Exibicao</b>: densidade ou wiggle, normalizado por traco, clip em
percentil, |&tau;| maximo e filtro passa-banda opcional.</li>
<li><b>Dispersao D(f, c)</b>: phase-shift stacking (Park et al. 1998; eq. 17
do artigo), D(&omega;, c) = |&Sigma;<sub>j</sub> U(&omega;, x<sub>j</sub>) /
(|U(&omega;, x<sub>j</sub>)| + &epsilon;) exp(i&omega;x<sub>j</sub>/c)|,
x<sub>j</sub> = |offset|, normalizada por frequencia (mostra a cinematica dos
ramos, nao as amplitudes relativas). <b>Lado</b>: causal (propagacao
saindo de A), nao causal (invertido no tempo) ou a media dos dois; com
ruido direcional os lados diferem. <b>Offsets</b>: todos, so positivos ou so
negativos (um lado da linha). <b>Empilhar as fontes da linha</b>: soma as
imagens D(f, c) normalizadas de todas as fontes virtuais da linha -- mais
SNR, ramos mais nitidos (as imagens ficam em cache: trocar a fonte nao
recalcula).</li>
<li><b>Sobrepor</b>: cortes f<sub>n</sub> dos modos guiados (eq. 10, com h,
&alpha;<sub>w</sub> e &alpha;<sub>b</sub> do arquivo de ruido, ou h dos
receptores e &alpha;<sub>b</sub> = 2150 m/s), &alpha;<sub>w</sub>,
&alpha;<sub>b</sub>, os pontos da tabela c<sub>Sch</sub> e a reta de
<b>aliasing espacial</b> c = 2 f &Delta;x: abaixo dela os ramos sao aliasing
(como os ramos crescentes da Figura 5 do artigo).</li>
<li><b>Abrir no SeaView</b>: grava so este VSG em
<code>NOISE/PLOT/&lt;pasta&gt;_VSG_L&lt;linha&gt;_R&lt;receptor&gt;.cseis</code>.</li>
</ul>
<p><b>Resolucao de D(f, c)</b>: em frequencia ~1/&tau;<sub>max</sub> (VSGs
com atraso maximo curto, ex. 4 s, dao df ~ 0,25 Hz e nao resolvem a
Scholte); em numero de onda ~1/L, com L = abertura dos offsets usados
(&Delta;c/c ~ c/(f L)): uma referencia na <b>ponta da linha</b> da L = todo
o comprimento (11 km na linha 1281), uma no meio so metade. O SNR depende do
tempo empilhado: o artigo usa 600 min do dia 045; um microssismo modelado
de 3 min tem poucas janelas -- gere 30-60 min ou empilhe as fontes. Para
microssismo o VSG usa por padrao c = 500 m/s no atraso maximo automatico
(maior distancia/c), suficiente para a Scholte; para a banda abaixo de
0,5 Hz use tambem janela de correlacao longa (60 s ou mais).</p>

<h4>Microssismo (swell na superficie)</h4>
<p><i>Nomenclatura do artigo do grupo (Microssismos em aguas profundas como
fonte para interferometria OBN, EAGE/NSG): f, T = frequencia e periodo das
ondas do mar; f<sub>s</sub> = 2f = frequencia do microssismo; &delta; =
desvio da oposicao entre os dois trens; K = numero de onda horizontal;
c = &omega;<sub>s</sub>/K; h = lamina d'agua; &alpha;<sub>w</sub>,
&rho; = velocidade e densidade da agua; &alpha;<sub>b</sub> = velocidade
compressional efetiva do fundo; c<sub>Sch</sub>, K<sub>Sch</sub> = Scholte
(modo fundamental); c<sub>n</sub>, K<sub>n</sub>, f<sub>n</sub> = modo
acustico guiado n e seu corte; &gamma; = taxa de decaimento vertical na
agua; E<sub>dir,Sch</sub> = acoplamento direto (energia) da fonte a
Scholte. Numeros de equacao (eq. n) = os do artigo.</i></p>
<p><b>Modelagem de Ruido &gt; Gerar microssismo</b>. Ruido ambiente gerado
na superficie do mar, que chega a malha como soma de ondas planas, para
testar a interferometria (VSGs, imagens de dispersao, separacao de modos).
Os padroes (<b>Padroes (Mero)</b>) reproduzem a linha 1281 de Mero no dia
juliano 045/2018: h ~ 2 km, &alpha;<sub>b</sub> = 2150 m/s, swell de T = 12 s
(f<sub>s</sub> = 0,17 Hz), modos guiados chegando de <b>WNW</b> e Scholte
por conversao chegando de <b>ESE</b>. A imagem de dispersao resultante tem
o ramo Scholte lento (0,1-0,45 Hz) e os ramos rapidos dos modos guiados
(1500-2400 m/s) a partir de f<sub>1</sub> ~ 0,27, f<sub>2</sub> ~ 0,8,
f<sub>3</sub> ~ 1,3, f<sub>4</sub> ~ 1,9 Hz.</p>
<p><b>Linhas</b> -- modela so as linhas de receptores digitadas
(<code>1281</code>, <code>1281, 1301</code> ou <code>1281-1301</code>; vazio =
todas). Com uma linha (~20-25 PRMs) o registro pode ser muito mais longo
(30-60 min ou mais, em segundos de calculo), que e o que aproxima a imagem
D(f, c) dos 600 min empilhados no artigo; o arquivo leva a linha no nome
(<code>microssismo_prm_L1281_...</code>) e no <code>.json</code>.
<b>Mapa...</b> (ou o menu <b>Gerar microssismo -- clicar a linha no
mapa</b>) fecha o dialogo, guarda os valores e espera um clique num
receptor: o dialogo volta com a linha dele; <b>Ctrl+clique</b> soma a linha
as ja escritas (ou tira, se ja estiver). A linha escolhida vira uma
<b>feicao no mapa</b> (camada <i>Linha(s) do microssismo</i>, laranja, com
linha, receptores e comprimento), refeita ao gerar e ao abrir o Plotar VSG
desse ruido; e nela que se escolhe a fonte virtual do VSG.</p>
<ul>
<li><b>Fonte</b> -- microssismo de frequencia dupla, f<sub>s</sub> = 2f
(Longuet-Higgins; eq. 3), de trens opostos: amplitude ~ Hs1 x Hs2 x fator
do desvio &delta; da oposicao (angulo entre os swells = &pi; - &delta;;
maximo em &delta; = 0); primario opcional em f<sub>s</sub> = f; e o <b>mar
local</b> (vento, ondas curtas), banda larga (padrao 0,5-3 Hz,
~f<sub>s</sub><sup>-q</sup>) com nivel em dB relativo ao pico do swell. Como
no espectrograma de Mero: energia de 0,7-2 Hz (modos guiados)
persistente, e abaixo de 0,5 Hz (Scholte) so em episodios de swell longo
(dia calmo = swell fraco + mar local). O modelo nao limita K: como no
artigo (eqs. 5-6), a fonte contem os numeros de onda de todos os modos, e
o que decide e o acoplamento de cada modo.</li>
<li><b>Direcoes</b> -- lobulos nas direcoes dos dois swells (swell 1 de onde
vem; swell 2 = swell 1 + angulo), largura = espalhamento direcional, pesos
Hs1&sup2; e Hs2&sup2;, mais uma fracao isotropica.</li>
<li><b>Modos acusticos guiados</b> (c &gt; &alpha;<sub>w</sub>, pressao
oscilatoria em toda a coluna, eq. 8) -- guia de Pekeris: o modo n existe
acima do corte f<sub>n</sub> (eq. 10), com c<sub>n</sub> de
&alpha;<sub>b</sub> (no corte) a &alpha;<sub>w</sub>. Excitados diretamente
pela fonte. Numero de modos <b>automatico</b> = todos com f<sub>n</sub> &lt;
fmax.</li>
<li><b>Scholte direta</b> (c<sub>Sch</sub> &lt; &alpha;<sub>w</sub>,
evanescente na agua, eq. 9) -- a fonte na superficie a excita com
E<sub>dir,Sch</sub> &prop; e<sup>-2&gamma;h</sup> (eq. 11; Tabela 2:
2x10<sup>-1</sup> em 0,17 Hz, 9x10<sup>-7</sup> em 0,4 Hz para h = 2 km).
c<sub>Sch</sub>(f<sub>s</sub>) vem de uma <b>tabela f<sub>s</sub>:c<sub>Sch</sub></b>
(padrao: Tabela 2 da linha 1281, mais 1400 m/s em 0,10 Hz e 650 m/s em
1 Hz) ou do modelo Vs(z).</li>
<li><b>Scholte por conversao</b> -- modos guiados convertidos em Scholte numa
heterogeneidade lateral (&Delta;K = |K<sub>Sch</sub> - K<sub>n</sub>|,
eq. 12): sem a perda e<sup>-&gamma;h</sup>, presente acima de f<sub>1</sub>,
chegando de uma direcao propria (padrao ESE = 112,5 graus, nivel 0,5; nivel
0 = desligada).</li>
<li><b>Reverberacao vertical</b> (opcional, desligada) -- a componente K = 0
da fonte (c &rarr; &infin;, pre-critica), ressoando entre a superficie e o
fundo com a lamina h de <b>cada no</b>.</li>
<li>Cada direcao e cada tipo de onda tem um espectro aleatorio independente
(campo estacionario), mais o ruido local de cada receptor (SNR).</li>
</ul>
<p align="center"><img src=":/icons/help_microssismo.png"><br>
<i>(a) geracao pelos trens opostos, modos guiados na coluna d'agua e
Scholte no fundo; (b) espectro da fonte (swell para varios angulos + mar
local); (c) c<sub>n</sub>, c<sub>Sch</sub> e E<sub>dir,Sch</sub> (padroes de
Mero).</i></p>
<p><b>Equacoes do modelo</b> (noise.simulateMicroseism):</p>
<p>Registro do receptor A (transformada inversa do espectro, mais o ruido
local e<sub>A</sub>):<br>
<code>u<sub>A</sub>(t) = F<sup>-1</sup>[U<sub>A</sub>(&omega;<sub>s</sub>)] + e<sub>A</sub>(t)</code><br>
<code>U<sub>A</sub>(&omega;<sub>s</sub>) = &Sigma;<sub>m</sub> &Sigma;<sub>k</sub>
S(f<sub>s</sub>) a<sub>m</sub>(f<sub>s</sub>) b<sub>m</sub>(f<sub>s</sub>, h<sub>A</sub>)
&radic;w<sub>m,k</sub> &xi;<sub>m,k</sub>(f<sub>s</sub>)
exp(-i K<sub>m</sub>(f<sub>s</sub>) e<sub>k</sub>&middot;x<sub>A</sub>)</code><br>
m = tipo de onda (modos guiados n = 1..N, Scholte direta, Scholte
convertida, reverberacao vertical); k = azimute de chegada (72);
x<sub>A</sub> = posicao do receptor relativa ao centro da malha;
h<sub>A</sub> = lamina no receptor; e<sub>k</sub> = direcao de propagacao;
K<sub>m</sub> = &omega;<sub>s</sub>/c<sub>m</sub>(f<sub>s</sub>);
b<sub>m</sub> = fator por receptor (1, e<sup>-&gamma;h<sub>A</sub></sup>
da Scholte direta ou o filtro da reverberacao vertical); &xi; = complexo
gaussiano aleatorio; e<sub>A</sub> com RMS = RMS do microssismo /
10<sup>SNR/20</sup>.</p>
<p>Espectro da fonte (frequencia dupla + primario + mar local):<br>
<code>S(f<sub>s</sub>) = Hs1 Hs2 O(&delta;) G(f<sub>s</sub>; 2/T) + p (Hs1&sup2; + Hs2&sup2;)/2 G(f<sub>s</sub>; 1/T)
+ S<sub>ref</sub> 10<sup>L/20</sup> (f<sub>s</sub>/f<sub>L1</sub>)<sup>-q</sup> W(f<sub>s</sub>; f<sub>L1</sub>, f<sub>L2</sub>)</code><br>
<code>O(&delta;) = 0,05 + 0,95 ((1 + cos &delta;)/2)&sup2;</code>,
<code>G(f<sub>s</sub>; f<sub>0</sub>) = exp(-&frac12; ((f<sub>s</sub> - f<sub>0</sub>)/(0,2 f<sub>0</sub>))&sup2;)</code>;
S<sub>ref</sub> = pico do swell; L = nivel do mar local (dB); q =
inclinacao; W = 1 na banda f<sub>L1</sub>-f<sub>L2</sub> com rampas
cosseno.</p>
<p>Direcoes (lobulos de von Mises de largura &sigma; mais a fracao
isotropica):<br>
<code>w<sub>k</sub> = (1 - iso) [Hs1&sup2; V(&phi;<sub>k</sub>; &theta;1) +
Hs2&sup2; V(&phi;<sub>k</sub>; &theta;1 + &pi; - &delta;)] / soma + iso/K<sub>az</sub></code>,
&nbsp; <code>V &prop; exp([cos(&phi; - &theta;) - 1]/&sigma;&sup2;)</code>.
A Scholte convertida usa um lobulo so, na sua direcao.</p>
<p>Modos guiados (Pekeris: superficie livre sobre fundo fluido
&alpha;<sub>b</sub>, &rho;<sub>b</sub>):<br>
<code>tan(k<sub>z</sub>h) = -(&rho;<sub>b</sub>/&rho;) k<sub>z</sub>/&eta;</code>,
&nbsp; <code>k<sub>z</sub> = &radic;(&omega;<sub>s</sub>&sup2;/&alpha;<sub>w</sub>&sup2; - K<sub>n</sub>&sup2;)</code> (eq. 8),
&nbsp; <code>&eta; = &radic;(K<sub>n</sub>&sup2; - &omega;<sub>s</sub>&sup2;/&alpha;<sub>b</sub>&sup2;)</code><br>
modo n: raiz com k<sub>z</sub>h entre (n - &frac12;)&pi; e n&pi; (bissecao);
c<sub>n</sub> = &omega;<sub>s</sub>/K<sub>n</sub>; amplitude a<sub>n</sub> =
peso &times; |sin k<sub>z</sub>h|; corte (eq. 10)
<code>f<sub>n</sub> = (2n - 1) &alpha;<sub>w</sub> / (4h &radic;(1 - &alpha;<sub>w</sub>&sup2;/&alpha;<sub>b</sub>&sup2;))</code>.</p>
<p>Scholte: c<sub>Sch</sub>(f<sub>s</sub>) interpolada (em log f<sub>s</sub>)
na tabela, ou <code>c<sub>Sch</sub> = 0,9 Vs(&lambda;/3) = 0,9 Vs<sub>0</sub> / (1 - 0,3 g<sub>Vs</sub>/f<sub>s</sub>)</code>
(limitada a [0,9 Vs<sub>0</sub>, 0,9 Vs<sub>max</sub>]). Acoplamento direto
(eqs. 9 e 11):<br>
<code>b = e<sup>-&gamma;h<sub>A</sub></sup></code>, &nbsp;
<code>&gamma; = &omega;<sub>s</sub> &radic;(1/c<sub>Sch</sub>&sup2; - 1/&alpha;<sub>w</sub>&sup2;)</code>,
&nbsp; <code>E<sub>dir,Sch</sub> = b&sup2; = e<sup>-2&gamma;h</sup></code>.
Scholte convertida: amplitude = nivel &times; &frac12;[1 +
tanh((f<sub>s</sub> - f<sub>1</sub>)/(0,1 f<sub>1</sub>))], sem
e<sup>-&gamma;h</sup>.</p>
<p>Reverberacao vertical (velocidade aparente alta, filtro em cada
receptor):<br>
<code>b = (1 + R<sub>b</sub>) / (1 + R<sub>b</sub> exp(-i 4&pi; f<sub>s</sub> h<sub>A</sub> / &alpha;<sub>w</sub>))</code>,
&nbsp; <code>R<sub>b</sub> = (&rho;<sub>b</sub>&alpha;<sub>b</sub> - &rho;&alpha;<sub>w</sub>) /
(&rho;<sub>b</sub>&alpha;<sub>b</sub> + &rho;&alpha;<sub>w</sub>)</code>:
picos a cada &alpha;<sub>w</sub>/(2h), multiplas a cada 2h/&alpha;<sub>w</sub>.</p>
<p><b>De onde vem o modelo.</b> A fisica segue o artigo do grupo (secoes 2 e
3: fonte de segunda ordem, regimes oscilatorio/evanescente, cortes dos
modos guiados, acoplamento direto da Scholte e conversao de modos), com
base em Longuet-Higgins (1950), Ardhuin et al. (2011, 2015), Farra et al.
(2016), Pekeris (1948) e Jensen et al. (<i>Computational Ocean
Acoustics</i>); o campo de ruido como soma de ondas planas aleatorias segue
os testes de interferometria (Wapenaar 2004; Snieder 2004; Tsai 2009).
<b>Simplificacoes proprias</b>: a forma de O(&delta;), picos gaussianos de
largura 20% (em vez de JONSWAP), o mar local como f<sub>s</sub><sup>-q</sup>
numa banda, lobulos de von Mises, a regra 0,9 Vs(&lambda;/3) quando nao se
usa a tabela, a amplitude |sin k<sub>z</sub>h| dos modos, a conversao como
uma fonte de Scholte numa direcao (sem modelar a heterogeneidade nem a
atenuacao Q), fases independentes entre tipos de onda e amplitudes em
unidades arbitrarias: cinematica (f<sub>s</sub>, c, f<sub>n</sub>, direcoes)
calibrada em Mero, amplitudes relativas aproximadas.</p>
<p>O dialogo mostra f<sub>s</sub> = 2/T, os cortes f<sub>n</sub> para a
lamina usada (padrao: mediana dos receptores), c<sub>Sch</sub> e
E<sub>dir,Sch</sub> em f<sub>s</sub> e, com a reverberacao vertical,
R<sub>b</sub>. Padrao: <b>180 s</b> a <b>20 Hz</b>, banda 0,05-3 Hz. Saida:
<code>NOISE/MICROSSISMO/microssismo_&lt;data&gt;.cseis</code> (+
<code>.json</code>); nas posicoes do PRM,
<code>microssismo_prm_&lt;data&gt;.cseis</code>. Na correlacao o pico aparece
no atraso da velocidade de grupo U; com o campo direcional, os lados causal
e nao causal diferem (Scholte de ESE e modos de WNW dao assimetrias
opostas). Para ver a Scholte use janelas longas (60 s ou mais) e registros
longos.</p>
<h4>Direcao do ruido -- assimetria da correlacao</h4>
<p><b>Computation &gt; Direcao do ruido</b> (ou Modelagem de Ruido &gt;
Direcao do ruido).</p>
<p><b>Por que nao a autocorrelacao:</b> a autocorrelacao de um unico traco
e <b>sempre simetrica</b> (C<sub>AA</sub>(-&tau;) = C<sub>AA</sub>(&tau;)): ela
mostra o conteudo de frequencia do ruido, mas nao de onde ele vem. A direcao
esta na <b>correlacao cruzada de um par</b> de receptores A e B (eqs. 13-14
do artigo):</p>
<p style="margin-left:20px">C<sub>AB</sub>(&tau;) = &Sigma;<sub>t</sub>
u<sub>A</sub>(t) &middot; u<sub>B</sub>(t + &tau;) = F<sup>-1</sup>{U<sub>A</sub>*(&omega;)
U<sub>B</sub>(&omega;)}(&tau;)</p>
<p>Se o ruido chega primeiro em A, o registro de B e uma copia atrasada e o
pico de C<sub>AB</sub> fica em &tau; = (r<sub>B</sub> - r<sub>A</sub>)/c &gt; 0
(lado <b>causal</b>); se chega primeiro em B, o pico fica em &tau; &lt; 0 (lado
<b>nao causal</b>). C<sub>AB</sub>(&tau;) = C<sub>BA</sub>(-&tau;), mas isso nao
implica simetria em &tau; = 0. A <b>assimetria</b></p>
<p style="margin-left:20px">a = (E<sub>c</sub> - E<sub>nc</sub>) / (E<sub>c</sub> + E<sub>nc</sub>)</p>
<p>(E<sub>c</sub>, E<sub>nc</sub> = energia de C<sub>AB</sub> nos lados causal e
nao causal, dentro da janela |&tau;| &lt;= distancia do par/c + margem) vai
de +1 (fonte do lado de A) a -1 (fonte do lado de B); perto de 0 quando a
fonte esta na mediatriz do par.</p>
<p><b>Processamento:</b> o traco e cortado em <b>janelas</b> (Janela de
correlacao, ex. 20 s), cada uma com taper; as correlacoes das janelas sao
<b>empilhadas</b>: &Ccirc;<sub>AB</sub>(&tau;) = &Sigma;<sub>w</sub> a<sub>w</sub>
C<sub>AB</sub><sup>(w)</sup>(&tau;) / &Sigma;<sub>w</sub> a<sub>w</sub>, com
a<sub>w</sub> = 1 e N<sub>w</sub> janelas (eq. 15). O <b>branqueamento espectral</b> divide o espectro pela sua
amplitude suavizada: achata os picos tonais e deixa a parte de banda larga
dominar. Cada receptor e correlacionado com os <b>N vizinhos</b> mais
proximos e tambem com o mais proximo em cada um de N <b>setores de
direcao</b> (Vizinhos por receptor, ex. 8 = 8 setores de 45 graus), ate a
<b>distancia maxima</b>. A
automatica alcanca a <b>linha vizinha</b> (1,5x a distancia entre linhas, ou
4x o espacamento na linha, o maior). Isso e essencial em levantamentos de
linhas (OBN ou PRM): um par mede so a componente da direcao <b>ao longo do
par</b>; se todos os pares ficassem na mesma linha, as setas sairiam deitadas
sobre a linha, virando no ponto da linha mais proximo da fonte, sem a
componente perpendicular.</p>
<p><b>Resultado no mapa:</b></p>
<ul>
<li><b>uma seta por OBN</b> -- a assimetria varia como o cosseno do angulo
entre o par e a direcao da fonte (a &asymp; d &middot; e, e = vetor unitario
do vizinho para o OBN); o ajuste por minimos quadrados nos vizinhos da a
direcao d (o que tambem corrige a tendencia dos OBNs da borda, que so tem
vizinhos de um lado). Comprimento da seta = coerencia (0 a 1);</li>
<li><b>azimute geral</b> (seta roxa a partir do centro da malha) -- soma de
todos os pares, com sua coerencia;</li>
<li><b>posicao estimada</b> (estrela azul) -- os atrasos dos picos das
correlacoes (diferencas de tempo de chegada) ajustados por busca em grade
(com a profundidade suposta da fonte). So e mostrada quando o ajuste e bom
(residuo &lt;= 3 amostras) e o ponto nao cai na borda da busca; fonte longe
da malha -&gt; vale so o azimute.</li>
</ul>
<p>Se o arquivo veio da modelagem, o relatorio mostra o erro de azimute e de
posicao em relacao a fonte verdadeira.</p>
<p><b>Efeito dos harmonicos na correlacao:</b> um sinal que se repete a cada
1/f0 (125 ms com f0 = 8 Hz) da uma correlacao com lobulos repetidos a cada
1/f0 em volta do pico. Por isso o branqueamento ajuda, e o ruido <b>tonal
puro</b> (sem banda larga) da direcao pouco confiavel: a correlacao fica
periodica e nao se sabe qual lobulo e o certo (a posicao nao e estimada).</p>

<h4>Beamforming do ruido -- mapa de potencia</h4>
<p><b>Computation &gt; Beamforming do ruido</b> (ou Modelagem de Ruido &gt;
Beamforming). Usa <b>todos os receptores ao mesmo tempo</b>: para cada
posicao candidata g da fonte (uma grade sobre a area, na profundidade
suposta) calcula o tempo de percurso ate cada receptor,
t<sub>i</sub>(g) = |r<sub>i</sub> - g| / c, corrige a fase de cada receptor
por esse tempo e soma. Onde a hipotese esta certa, todos somam em fase e a
potencia e maxima:</p>
<p><code>B(g) = &Sigma;<sub>i</sub> U<sub>i</sub>(f) e<sup>i2&pi;f
t<sub>i</sub>(g)</sup> &nbsp;&nbsp; P(g) = (|B|&sup2; - &Sigma;|U<sub>i</sub>|&sup2;)
/ ((&Sigma;|U<sub>i</sub>|)&sup2; - &Sigma;|U<sub>i</sub>|&sup2;)</code></p>
<p>(Bartlett focado, campo proximo; sem a diagonal = sem as
autocorrelacoes), media sobre as janelas e as frequencias. P vai de 0 a 1
(1 = todos os receptores em fase). E o mesmo que somar as correlacoes de
<b>todos os pares</b> lidas no atraso previsto para g.</p>
<p><b>Passo a passo:</b></p>
<ol>
<li><b>Malha de candidatos</b> -- uma grade 2-D (x, y) de posicoes
possiveis da fonte, na profundidade suposta (fixa).</li>
<li><b>Atrasos e alinhamento</b> -- para cada ponto g, o tempo de percurso
ate cada receptor, t<sub>i</sub> = |r<sub>i</sub> - g| / c; o sinal de cada
receptor e alinhado por deslocamento de fase no dominio da frequencia
(U<sub>i</sub> x e<sup>i2&pi;f t<sub>i</sub></sup>), so nas frequencias
escolhidas (picos mais fortes ou espalhadas na banda). Com <b>so a
fase</b>, |U<sub>i</sub>| = 1 e todos os receptores pesam igual.</li>
<li><b>Soma</b> -- soma <b>complexa</b> dos espectros alinhados, B(g). Se g
for a fonte verdadeira as fases coincidem e a soma e grande; se nao, as
fases se cancelam.</li>
<li><b>Potencia</b> -- P = |B|&sup2; menos as autocorrelacoes
(&Sigma;|U<sub>i</sub>|&sup2;, que nao trazem informacao de posicao),
normalizada de 0 a 1, e media sobre as janelas de tempo e as
frequencias.</li>
<li><b>Pico</b> -- repetindo 2-4 para todos os pontos da malha obtem-se o
mapa; o maximo e a posicao estimada da fonte.</li>
</ol>
<p><b>Diferenca para a Direcao do ruido (assimetria):</b> a assimetria so
pergunta se a energia da correlacao de cada par esta no lado causal ou
nao causal (de que lado do par esta a fonte) -- robusta, rapida, pouco
sensivel ao espacamento, mas com resolucao baixa, e com duas fontes as setas
apontam para uma media. O beamforming usa a <b>fase exata</b>: resolucao
muito maior (~&lambda; / abertura), <b>separa varias fontes</b> (picos
distintos) -- mas sofre de <b>aliasing</b> e e bem mais caro. Use os dois e
compare: as setas devem convergir para o pico do mapa.</p>
<p><b>Parametros:</b> banda e velocidade (como na Direcao), janela (a
resolucao em frequencia e 1/janela), <b>frequencias</b>: os N picos mais
fortes da banda (bom para tons de broca/navio) ou N espalhadas
uniformemente (banda larga); <b>so a fase</b> (cada receptor pesa igual,
robusto a ganhos diferentes); profundidade suposta da fonte; margem alem
dos receptores (automatica = 25% da malha) e celula da grade (automatica
~150 celulas no lado maior; maximo 250000 celulas).</p>
<p><b>ALIASING ESPACIAL.</b> Para a soma em fase ser unica, os receptores
precisam estar a menos de meio comprimento de onda:
<b>espacamento &lt; &lambda;/2 = c/(2f)</b>, ou seja, sem aliasing ate
f = c/(2&middot;espacamento). Na agua (c = 1500 m/s): 50 m -&gt; 15 Hz;
100 m -&gt; 7,5 Hz; 300 m -&gt; 2,5 Hz. Acima disso aparecem <b>maximos
falsos</b> (lobulos de grade): faixas ou picos repetidos, em geral
perpendiculares as linhas quando o espacamento entre linhas e grande (caso
tipico do PRM). Antes de calcular, o programa mostra o espacamento na linha
e entre linhas, as frequencias-limite e avisa se a banda passa delas.
Atenuam o problema: fonte dentro ou perto da malha, varias frequencias
(os lobulos falsos mudam de lugar com f e se cancelam na media, o
verdadeiro fica), e comparar com as setas da Direcao.</p>
<p><b>TEMPO DE CALCULO.</b> Proporcional a <b>receptores x frequencias x
celulas da grade</b> (cada celula e cada frequencia exigem a fase de todos
os receptores). O programa mede a velocidade da maquina e mostra o tempo
estimado antes de comecar (da para cancelar durante). Ex.: 427 receptores x
16 frequencias x 151 x 136 celulas ~ 5 s; 3000 receptores x 64
frequencias x 250000 celulas pode levar dezenas de minutos. Para reduzir:
celula maior, menos frequencias, margem menor (ou primeiro uma grade
grossa, depois uma fina com margem menor em volta do pico).</p>
<p><b>Resultado no mapa:</b> raster <code>NOISE/BeamForming/beamforming_&lt;data&gt;.gpkg</code>
em <b>dB relativo ao pico</b> (-20 a 0 dB, paleta espectral: azul-escuro =
-20 dB ou menos, verde ~ -10 dB, vermelho = 0 dB; a <b>Legenda</b> mostra a
barra de cores com a escala em dB, e o Info o valor de cada celula) e a camada <b>Fonte de ruido (beamforming, picos)</b> com os 3
maiores maximos (atributos ordem, potencia, relativa). O relatorio lista os
picos e a razao pico 1 / pico 2: &gt;= 2 = pico bem definido; perto de 1 =
<b>ambiguo</b> (aliasing ou mais de uma fonte). Com ruido modelado mostra
tambem o erro de posicao.</p>
<p><b>Limitacoes:</b> so a onda direta na agua (sem reflexao no fundo nem
ghost no modelo de tempo), velocidade constante, profundidade da fonte
suposta; erros de posicao/relogio dos receptores maiores que ~&lambda;/4
borram o pico.</p>

<h4>Arquivos de ruido: ler o ruido</h4>
<p>Os dialogos de <b>Direcao do ruido</b> e <b>Plotar ruido</b> leem:</p>
<ul>
<li>o <code>.cseis</code> da modelagem (com o <code>.json</code> ao lado: o
relatorio compara com a fonte verdadeira);</li>
<li>qualquer <code>.cseis</code> gravado (ex.: ruido real dos OBNs) -- um
arquivo com um traco por OBN, ou <b>varios arquivos</b> (selecione todos no
dialogo, ex. um por OBN). O OBN de cada traco vem do cabecalho
<code>obn_id</code>, senao de <code>linenum</code>/<code>rcv</code>, senao do
nome do arquivo (<code>L&lt;linha&gt;N&lt;obn&gt;</code>, como
<code>comp1_L1191N2397.cseis</code>), senao da linha do nome
(<code>L&lt;linha&gt;</code>, como <code>L1281.cseis</code>) com o
<code>rcv</code>, senao de <code>ffid</code>/
<code>chan</code>. Um arquivo <code>L...N...</code> com varios tracos no
mesmo lugar e tratado como registros seguidos do mesmo OBN (emendados no
tempo). Se o arquivo nao tiver coordenadas (<code>rec_x</code>/
<code>rec_y</code>) ou profundidade (<code>rec_wdep</code>), elas vem da
camada <b>OBN receivers</b> ou <b>PRM receivers</b> pelo id (linha + node;
primeiro a camada usada na modelagem, depois OBN, depois PRM -- carregue-a
antes). Todos os arquivos
precisam ter a mesma amostragem; tracos de tamanhos diferentes sao cortados
no menor. Amostras comprimidas (1-2 bytes) nao sao lidas;</li>
<li>os <code>.npz</code> antigos (<code>RUIDO/</code>).</li>
</ul>
<p>Sem o <code>.json</code> (dados reais), banda e velocidade "do arquivo"
passam a ser 5-80 Hz e 1500 m/s -- ajuste nos dialogos.</p>
<p><b>Modelagem de Ruido &gt; Apagar ruidos e derivados</b> -- lista os
ruidos de <code>NOISE/FONTE</code> e <code>NOISE/MICROSSISMO</code>, cada um
com o que foi feito a partir dele (tamanho em MB): os VSGs
(<code>NOISE/VSG/&lt;nome&gt;</code>) e os <code>.cseis</code> dos plots
(<code>NOISE/PLOT/&lt;nome&gt;_*</code>, inclusive os VSGs abertos no
SeaView). Marque e <b>Apagar selecionados</b> (pede confirmacao com a lista;
nao ha lixeira). <b>Manter o ruido</b> apaga so os derivados. A ultima linha
(<i>orfaos</i>) junta VSGs e plots cujo ruido ja nao existe. Os mapas de
beamforming (<code>NOISE/BeamForming</code>) nao entram.</p>

<h4>Plotar ruido (SeaView)</h4>
<p><b>Plotar ruido</b> (icone na barra, Ctrl+R, ou Modelagem de Ruido &gt;
Plotar ruido...) -- so plota: grava os
tracos da linha escolhida (ou de todas, ordenadas por linha/OBN) num
<code>.cseis</code> e abre no <b>SeaView</b>, com os cabecalhos linha,
receptor, coordenadas e profundidade. <b>Filtro passa-banda</b> opcional: com
fmin e fmax em zero os tracos saem como estao no arquivo. A correlacao entre
receptores (fonte virtual) e feita no <b>VSG</b>.</p>
<p>Os arquivos dos plots vao para <code>NOISE/PLOT</code>. O
<code>seaview.sh</code> e procurado no PATH; se nao estiver, o app pergunta
onde esta uma vez (muda em <b>Preferences &gt; Caminho do
seaview.sh...</b>). Cada plot abre um SeaView separado; o dialogo fica aberto
para outros plots. O arquivo da modelagem (<code>NOISE/*.cseis</code>) tambem
pode ser aberto direto no SeaView.</p>

<h4>Dicas e limitacoes</h4>
<ul>
<li>Mais duracao = mais janelas empilhadas = direcao mais estavel; com SNR
baixo (ruido da fonte abaixo do local), aumente a duracao.</li>
<li>Use a banda onde o ruido da fonte e forte; fora dela so entra ruido
local.</li>
<li>O modelo e acustico (hidrofone) em agua homogenea: sem geofones, sem
reflexao no fundo, sem varias fontes ao mesmo tempo.</li>
<li>Dados reais: so a componente que estiver no arquivo (normalmente o
hidrofone); o metodo supoe uma fonte dominante e ruido de fundo
incoerente.</li>
</ul>
<p><b>File</b> -- <b>Work Directory</b> (pasta inicial dos dialogos "Open
file"), <b>Set Project CRS</b> (CRS do mapa e das coordenadas dos .txt),
<b>New / Save / Save As / Open Project</b> (guarda as configuracoes -- CRS,
pasta, cores, View -- num arquivo .json do projeto; as camadas em si sao
recarregadas pelo menu Import layers) e <b>Show Project Info</b>. Se a Work
Directory tiver um <code>prm_project.json</code>, ele e aberto
automaticamente quando o programa inicia (e oferecido ao trocar de Work
Directory).</p>
<p><b>View</b> -- mostra/esconde a barra de status, o painel <b>Layer
Order</b> e a <b>Legend</b> (cada camada e ligada/desligada no checkbox do
Layer Order); <b>Reset panel positions</b>
devolve os dois aos cantos.</p>
<p><b>LAYER ORDER</b> (caixa sobre o mapa) -- arraste pelo titulo para
mover, pelo canto inferior direito para esticar. Checkbox liga/desliga a
camada; arraste as linhas para mudar a ordem (a de cima e desenhada por
cima). Duplo clique ou botao direito &gt; <b>Layer Preferences</b>:
simbolo, cor, tamanho e opacidade (com previa ao vivo). Botao direito tambem tem
<b>Zoom na camada</b>, <b>Remover camada</b> e <b>Descarregar Todas</b>.</p>
<p><b>Legenda</b> -- mostra simbolo, nome e numero de pontos das camadas
visiveis, na ordem do Layer Order. Arraste para mover; duplo clique volta ao
canto; o x fecha (reabrir em View &gt; Legend).</p>
<p><b>Preferences</b> -- cor de fundo do mapa e <b>Layer Preferences</b>
(cor, tamanho e opacidade de cada camada).</p>
<p>Barra de ferramentas: <b>Pan</b>, <b>Zoom In</b>, <b>Full Zoom</b>,
<b>Zoom Out</b>, <b>Info</b> (clique num ponto para ver seus atributos) e
<b>Connect</b> (Ctrl+6) -- dois modos, escolhidos na setinha ao lado do
icone ou com o botao direito sobre ele: <b>distancia/azimute</b> (clique os
pontos; a medida aparece ao vivo, com total acumulado; direito ou duplo
clique termina) e <b>area de poligono</b> (clique os vertices; area e
perimetro ao vivo; direito ou duplo clique fecha). Esc apaga, Backspace
desfaz o ultimo ponto, o cursor gruda em pontos proximos (segure Ctrl para
desligar),
no canto direito da barra, <b>Snapshot</b> (Ctrl+7: salva o mapa como esta na tela, com Layer Order e
legenda, em PNG na pasta <code>SNAPSHOTS</code> da Work Directory) e
<b>Snapshots</b> (Ctrl+8: ver, reordenar, comparar 2 ou mais -- alternar ou
grade --, renomear e apagar os snapshots; tambem em Import layers).</p>
"""



def seispasLogo(h):
    """ SEISPAS logo, h px high: rounded light panel; left, a glyph of
    seismic traces over the seafloor crossed by an orange Scholte wave;
    right, SEIS (dark) PAS (teal) and 'sismica passiva'. """
    g = h * 0.86                       # glyph size
    pad = h * 0.07
    big = QFont('Sans'); big.setBold(True); big.setPixelSize(int(h * 0.42))
    small = QFont('Sans'); small.setPixelSize(int(h * 0.15))
    small.setLetterSpacing(QFont.PercentageSpacing, 112)
    fm = QFontMetrics(big)
    tw = max(fm.horizontalAdvance('SEISPAS'),
             QFontMetrics(small).horizontalAdvance('SÍSMICA PASSIVA'))
    w = int(pad * 3 + g + tw + pad * 1.2)
    pm = QPixmap(w, int(h))
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setRenderHint(QPainter.TextAntialiasing)
    # panel
    p.setPen(QPen(QColor('#dcd9cf'), max(1.0, h / 90)))
    p.setBrush(QColor(246, 245, 240, 235))
    p.drawRoundedRect(QRectF(1, 1, w - 2, h - 2), h * 0.14, h * 0.14)
    # glyph: rounded square, sea gradient
    x0, y0 = pad, (h - g) / 2
    sq = QRectF(x0, y0, g, g)
    grad = QLinearGradient(sq.topLeft(), sq.bottomLeft())
    grad.setColorAt(0, QColor('#0f5f7a')); grad.setColorAt(1, QColor('#0a3b4d'))
    p.setPen(Qt.NoPen); p.setBrush(QBrush(grad))
    p.drawRoundedRect(sq, g * 0.2, g * 0.2)
    p.save(); clip = QPainterPath(); clip.addRoundedRect(sq, g * 0.2, g * 0.2)
    p.setClipPath(clip)
    # seafloor
    sea = y0 + g * 0.78
    floor = QPainterPath(QPointF(x0, sea))
    for i in range(41):
        xx = x0 + g * i / 40
        floor.lineTo(xx, sea + g * 0.03 * math.sin(i / 40 * 2 * math.pi * 1.3))
    floor.lineTo(x0 + g, y0 + g); floor.lineTo(x0, y0 + g); floor.closeSubpath()
    p.setBrush(QColor('#c9b98f')); p.drawPath(floor)
    # traces (wiggles) with the wave moving out: arrival time grows with x
    ntr = 5
    for k in range(ntr):
        cx = x0 + g * (0.18 + 0.64 * k / (ntr - 1))
        t0 = y0 + g * (0.22 + 0.36 * k / (ntr - 1))
        path = QPainterPath(QPointF(cx, y0 + g * 0.08))
        fill = QPainterPath(QPointF(cx, y0 + g * 0.08))
        for i in range(121):
            yy = y0 + g * (0.08 + 0.66 * i / 120)
            a = g * 0.11 * math.exp(-((yy - t0) / (g * 0.07)) ** 2) * \
                math.sin((yy - t0) / (g * 0.045) * math.pi / 2 + 0.6)
            path.lineTo(cx + a, yy)
            fill.lineTo(cx + max(a, 0), yy)
        fill.lineTo(cx, y0 + g * 0.74)
        p.setPen(Qt.NoPen); p.setBrush(QColor(255, 255, 255, 230)); p.drawPath(fill)
        p.setPen(QPen(QColor(255, 255, 255), max(1.0, g / 45))); p.setBrush(Qt.NoBrush)
        p.drawPath(path)
    # Scholte moveout line, orange
    p.setPen(QPen(QColor(242, 140, 40, 210), max(1.5, g / 30), Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(x0 + g * 0.10, y0 + g * 0.17), QPointF(x0 + g * 0.92, y0 + g * 0.66))
    p.restore()
    # text
    tx = x0 + g + pad * 1.4
    p.setFont(big)
    base = h * 0.58
    p.setPen(QColor('#18232d')); p.drawText(QPointF(tx, base), 'SEIS')
    p.setPen(QColor('#0f5f7a'))
    p.drawText(QPointF(tx + fm.horizontalAdvance('SEIS'), base), 'PAS')
    p.setFont(small); p.setPen(QColor('#5b6670'))
    p.drawText(QPointF(tx + h * 0.01, h * 0.80), 'SÍSMICA PASSIVA')
    p.end()
    return pm

class MainWindow(QMainWindow):
    def __init__(self):
        QMainWindow.__init__(self)
        self.setWindowTitle("%s %s" % (APP_NAME, APP_VERSION))
        # normal (non-maximized) size; Map.py opens the window maximized
        self.resize(1400, 900)
        self.project = QgsProject.instance()

        # File > Work Directory sets both: input_dir is where the "Open
        # file" dialogs start, output_dir is kept for future outputs.
        self.input_dir = APP_DIR
        self.output_dir = APP_DIR
        self.projectCRS = DEFAULT_CRS
        self.canvasColor = QColor(200, 200, 200)
        self.viewStatusbar = True

        # per-layer state, keyed like LAYER_DEFS
        self.layers = {}       # key -> loaded QgsVectorLayer
        self.styles = {key: dict(color=QColor(d['color']), size=d['size'],
                                 opacity=d['opacity'], shape=d['shape'])
                       for key, d in LAYER_DEFS.items()}
        # key -> visible on the map (toggled in the LAYER ORDER panel)
        self.layerVisible = {}

        # layers added with New ascii layers (key 'ascii_<n>', 'ascii' = its
        # LAYER_DEFS type) or Input GPKG layers: key 'gpkg_<n>' -> dict(title
        # (the nickname), geom 'point'/'line'/'polygon', source, file,
        # visible). gpkgStyles remembers nickname + style per source, so
        # loading the same file/table again restores them (persisted).
        self.dynDefs = {}
        self.gpkgStyles = {}
        # Batimetria: per-source settings (see BATHY_DEFAULTS, persisted)
        # and contour styles chosen before their layer exists
        self.bathySettings = {s: dict(BATHY_DEFAULTS) for s in BATHY_SOURCES}
        self._pendingStyle = {}
        self.noiseSettings = dict(NOISE_DEFAULTS)   # persisted
        self.noiseSettings['tomo'] = {}             # own dict (SW Inversion)
        self._prevMapTool = None
        self._gpkgCounter = 0
        self._asciiCounter = 0

        # on-canvas LAYER ORDER panel and legend (same idea as nodesqc):
        # layerOrder is top-first; panelGeom keeps where the user dragged/
        # stretched them ('legend': [x, y], 'layer_order': [x, y],
        # 'layer_order_size': [w, h]) -- missing key = default place/size.
        self.layerOrder = list(LAYER_DEFS)
        self.legendVisible = True
        self.layerOrderVisible = True
        self.panelGeom = {}

        # project file opened/saved with File > Open/Save Project (As)
        self.currentProjectPath = None
        # snapshot of the hard-coded defaults, used by File > New Project
        self._factoryDefaultParams = self._buildParamsDict()

        self._loadParams()
        self.initUI()
        self._syncUIFromState()

        # a prm_project.json in the Work Directory is opened automatically
        path = self._workDirProjectPath()
        if path:
            self._openProject(path, quiet=True)

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------
    def initUI(self):
        self.statusbar = self.statusBar()
        self.statusbar.showMessage('Ready')

        # Canvas
        frame = QFrame(self)
        self.setCentralWidget(frame)
        self.grid_layout = QGridLayout(frame)
        self.map_canvas = QgsMapCanvas()
        self.grid_layout.addWidget(self.map_canvas)
        self.map_canvas.setCanvasColor(self.canvasColor)
        # cache each layer's rendered image across zoom/pan and render
        # layers in parallel -- helps once a layer has many points.
        self.map_canvas.setCachingEnabled(True)
        self.map_canvas.setParallelRenderingEnabled(True)
        self.map_canvas.installEventFilter(self)   # keep panels inside on resize

        # LAYER ORDER panel (top-left): checkbox = visible, drag rows to
        # reorder (first row = drawn on top), right-click for style/remove.
        self.layerOrderList = QListWidget()
        self.layerOrderList.setDragDropMode(QAbstractItemView.InternalMove)
        self.layerOrderList.setDefaultDropAction(Qt.MoveAction)
        self.layerOrderList.setSelectionMode(QAbstractItemView.SingleSelection)
        self.layerOrderList.setIconSize(QSize(16, 16))
        self.layerOrderList.setContextMenuPolicy(Qt.CustomContextMenu)
        self.layerOrderList.itemChanged.connect(self._onLayerOrderItemChanged)
        self.layerOrderList.model().rowsMoved.connect(self._onLayerOrderRowsMoved)
        self.layerOrderList.customContextMenuRequested.connect(
            self._layerOrderContextMenu)
        self.layerOrderList.itemDoubleClicked.connect(
            lambda item: self._editLayer(item.data(Qt.UserRole)))
        self.layerOrderPanel = MovablePanel(
            self.map_canvas, "LAYER ORDER", self.layerOrderList,
            on_moved=lambda pos: self._panelMoved('layer_order', pos),
            on_resized=self._layerOrderResized,
            on_close=lambda: self.setLayerOrderVisible(False))
        self.layerOrderPanel.hide()

        # SEISPAS logo (bottom-left): mouse-transparent, never blocks the map;
        # kept in the corner on resize (eventFilter) and included in
        # snapshots since it is a child of the canvas.
        self.logoLabel = None
        logo = seispasLogo(LOGO_HEIGHT)
        if not logo.isNull():
            self.logoLabel = QLabel(self.map_canvas)
            self.logoLabel.setPixmap(logo)
            self.logoLabel.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            self.logoLabel.adjustSize()
            self.logoLabel.raise_()   # above the map; panels raise above it
            self._positionLogo()

        # Legend (top-right): symbol + name + point count of every visible
        # layer, in layer order. Drag to move, double-click = back to corner.
        self.legend = DraggableLegend(
            self.map_canvas,
            on_moved=lambda pos: self._panelMoved('legend', pos),
            on_reset=self._resetLegendPosition,
            on_close=lambda: self.setLegendVisible(False))
        self.legend.hide()

        # coordinates / scale in the status bar
        self.lblXY = QLabel()
        self.lblXY.setFrameStyle(QFrame.Box)
        self.lblXY.setMinimumWidth(170)
        self.lblXY.setAlignment(Qt.AlignCenter)
        self.statusbar.setSizeGripEnabled(False)
        self.statusbar.addPermanentWidget(self.lblXY, 0)
        self.map_canvas.xyCoordinates.connect(self.showXY)

        self.lblScale = QLabel()
        self.lblScale.setFrameStyle(QFrame.StyledPanel)
        self.lblScale.setMinimumWidth(140)
        self.statusbar.addPermanentWidget(self.lblScale, 0)
        self.map_canvas.scaleChanged.connect(self.showScale)

        self.lblCRS = QLabel()
        self.lblCRS.setFrameStyle(QFrame.StyledPanel)
        self.lblCRS.setMinimumWidth(100)
        self.lblCRS.setAlignment(Qt.AlignCenter)
        self.statusbar.addPermanentWidget(self.lblCRS, 0)

        menubar = self.menuBar()

        # File
        fileMenu = menubar.addMenu('&File')
        self._addMenuAction(fileMenu, 'Work Directory...', self.setWorkDir,
            tip='Default folder for the "Open file" dialogs (Layers) and '
                'for anything the app writes')
        self._addMenuAction(fileMenu, 'Set Project CRS...', self.setProjectCRS,
            tip="Choose this project's coordinate reference system (map "
                "canvas and X/Y of .txt files)")
        fileMenu.addSeparator()
        self._addMenuAction(fileMenu, 'New Project', self.newProject,
            shortcut='Ctrl+N',
            tip='Unload every layer and reset folder/CRS/Preferences/View '
                'to their defaults (asks for confirmation first)')
        self._addMenuAction(fileMenu, 'Save Project', self.saveProject,
            shortcut='Ctrl+Shift+S',
            tip='Save the current settings to the open project file -- or, '
                'if none is open yet, behaves like Save Project As')
        self._addMenuAction(fileMenu, 'Save Project As...', self.saveProjectAs,
            tip='Save the current settings to a new (or different) project '
                '.json file')
        self._addMenuAction(fileMenu, 'Open Project...', self.openProjectFile,
            tip='Load settings from a project .json file previously saved '
                'with Save Project (As)')
        self._addMenuAction(fileMenu, 'Show Project Info...',
            self.showProjectInfo,
            tip='List every current value: project file, CRS, folder, '
                'loaded layers and their styling')
        fileMenu.addSeparator()
        exitAct = QAction(QIcon(":/icons/quit.png"), '&Exit', self)
        exitAct.setShortcut('Ctrl+Q')
        exitAct.setStatusTip('Exit application')
        exitAct.triggered.connect(self.close)
        fileMenu.addAction(exitAct)

        # Load layers: Input GPKG layers (any number, each with a nickname)
        # and New ascii layers (one entry per LAYER_DEFS layer).
        layerMenu = self.layerMenu = menubar.addMenu('Import layers')
        gpkgAct = QAction(QIcon(':/icons/open.png'), 'Input GPKG layers...', self)
        gpkgAct.setStatusTip('Load one or more GeoPackage (or other OGR) layers; '
                             'each one gets a name you choose')
        gpkgAct.setShortcut('Ctrl+S')
        gpkgAct.triggered.connect(self.inputGpkgLayers)
        layerMenu.addAction(gpkgAct)
        for fmt, label, tip in (('txt', 'New ascii layers', 'ascii .txt'),):
            menu = layerMenu.addMenu(label)
            group = None
            for key, d in LAYER_DEFS.items():
                if fmt not in d['formats']:
                    continue
                if group is not None and d['group'] != group:
                    menu.addSeparator()
                group = d['group']
                act = QAction(QIcon(d['icon']), d['title'] + '...', self)
                act.setStatusTip('Read %s file (%s)' % (d['title'], tip))
                act.triggered.connect(
                    lambda _=False, k=key, f=fmt: self.loadLayer(k, f))
                menu.addAction(act)

        # Load Data: recorded data of <Work Directory>/DATA/OBN and DATA/PRM
        dataMenu = self.dataMenu = menubar.addMenu('Load Data')
        self._addMenuAction(dataMenu, 'Carregar pasta de linhas OBN (LINHAS)...',
            lambda _=False: self.loadLinesFolder('obn'), shortcut='Ctrl+D',
            tip='Todas as linhas .cseis de uma pasta (DATA/LINHAS): uma camada com '
                'node, linha, x, y e lamina d agua (so os cabecalhos); os dialogos '
                'de ruido e VSG abrem nesta pasta')
        self._addMenuAction(dataMenu, 'Carregar pasta de linhas PRM (LINHAS)...',
            lambda _=False: self.loadLinesFolder('prm'), shortcut='Ctrl+Shift+D',
            tip='Todos os cabos .cseis de uma pasta (DATA/LINHAS; exports em '
                'registros sao juntados antes): uma camada com node, linha, x, y e '
                'lamina d agua')
        dataMenu.addSeparator()
        self._addMenuAction(dataMenu, 'Carregar arquivo(s) OBN (.cseis ou .h5)...',
            lambda _=False: self.loadData('obn'),
            tip='Dado gravado de OBN (.cseis por linha, pode ser longo): checa '
                'se os tracos comecam no mesmo tempo e mostra os receptores no mapa')
        self._addMenuAction(dataMenu, 'Converter/carregar arquivo(s) PRM (BRUTO, .h5)...',
            lambda _=False: self.loadData('prm'),
            tip='Gravacao do PRM em HDF5 (registros de cada receptor): junta '
                'os registros num .cseis, checa o tempo e mostra os receptores '
                'no mapa')

        # Computation
        compMenu = menubar.addMenu('Computation')
        self._addMenuAction(compMenu, 'Batimetria (camada importada ou carregada)...',
            self.computeBathymetryToolbar,
            tip='Raster + curvas de nivel (IDW) da profundidade de uma camada de '
                'pontos: importada (GPKG) ou carregada (ascii, Load Data)')
        self._addMenuAction(compMenu, 'Curvas de nivel (do raster)...',
                            self.contoursToolbar,
                            tip='Equidistancia/cores e (re)calculo das curvas '
                                'de nivel a partir do raster de batimetria')

        compMenu.addSeparator()
        self._addMenuAction(compMenu,
            'Direcao do ruido (assimetria da correlacao)...',
            self.computeNoiseDirection,
            tip='Direcao/posicao de uma fonte de ruido a partir da correlacao '
                'cruzada entre pares de OBNs')
        self._addMenuAction(compMenu,
            'Beamforming do ruido (mapa de potencia)...',
            self.computeNoiseBeamforming,
            tip='Mapa de potencia (beamforming focado) das posicoes possiveis '
                'da fonte -- cuidado com aliasing e tempo de calculo')
        compMenu.addSeparator()
        self._addMenuAction(compMenu, 'Nakamura H/V (OBN 4C)...',
            lambda _=False: self.nakamuraHV(),
            tip='H/V e P/Z do ruido ambiente de um OBN 4C (.cseis com '
                'hidrofone, Z, crossline e inline): f0 e A0 com criterios SESAME')
        self._addMenuAction(compMenu, 'Espectrograma (todo o tempo)...',
            lambda _=False: self.spectrogram(), shortcut='Ctrl+E',
            tip='Espectrograma de um canal (hidrofone, geofone...) ao longo de '
                'todo o tempo: .cseis em registros (SEG-Y nao concatenado) ou '
                'continuo; espectro de cada janela nos tempos verdadeiros das amostras')
        self._addMenuAction(compMenu, 'Terremotos no dado...',
            lambda _=False: self.findQuakes(), shortcut='Ctrl+Shift+E',
            tip='Procura num canal continuo os sismos do catalogo do USGS: hora '
                'prevista da P e das ondas de superficie (IASP91) e energia no dado')

        # SW Inversion (Scholte wave) in SEISPAS; toolbar S / SV open SeaView
        tomoMenu = menubar.addMenu('SW Inversion')
        self._addMenuAction(tomoMenu, 'Subarranjos (selecao de nodes e linhas)...',
            lambda _=False: self.tomoSubarrays(),
            tip='Pasta de linhas .cseis (um traco por node): subarranjos escolhidos '
                'no mapa, gravados no formato da SW Inversion do SeaView')
        self._addMenuAction(tomoMenu, 'Correlacao dos pares e supergather...',
            lambda _=False: self.tomoXcorr(),
            tip='Interferometria de todos os pares de um subarranjo e supergather '
                '(classes de offset) em TOMO/<subarranjo>, para o SeaView')
        self._addMenuAction(tomoMenu, 'Filtro f-k do supergather (guiada x Scholte)...',
            lambda _=False: self.tomoFKFilter(),
            tip='f-k do supergather: linha f = c k (velocidade ou desenhada); acima = '
                'modos guiados, abaixo = Scholte. Grava supergather_guiada.cseis e '
                'supergather_scholte.cseis em TOMO/<subarranjo>')
        self._addMenuAction(tomoMenu, 'Curva de dispersao de referencia (pick no D(f, c))...',
            lambda _=False: self.tomoPickCurve(),
            tip='D(f, c) do supergather (Scholte do filtro f-k, sem filtro ou guiada), '
                'mutagem opcional e picks do modo fundamental de Scholte '
                '(TOMO/<subarranjo>/curva_referencia.txt)')
        self._addMenuAction(tomoMenu, 'Inversao 1D da curva de referencia...',
            lambda _=False: self.tomoInversion(),
            tip='Curva de referencia -> Vs por camada (Vp, densidade e espessuras fixos); '
                'TOMO/<subarranjo>/inversao_vs.csv, o mesmo arquivo do SeaView')
        # Inversao de Vs: three methods, each with its own submenu
        vsMenu = tomoMenu.addMenu('Inversao de Vs')
        m = vsMenu.addMenu('1 - Bessel (velocidade de fase, zeros de J0)')
        self._addMenuAction(m, 'Picks por par (zeros de J0)...',
            lambda _=False: self.tomoPairPicks(),
            tip='Velocidade de fase de cada par (zeros de J0 com filtro casado na referencia); '
                'picks_pares.txt e dispersao_pares.txt em TOMO/<subarranjo>, para o SeaView')
        self._addMenuAction(m, 'Mapas c(x, y, f) e Vs 3D...',
            lambda _=False: self.tomoMaps(),
            tip='Tomografia das velocidades dos pares (mapas por frequencia), Vs 1D em cada '
                'celula e vs_3d.sgy, vs_rel_3d.sgy, vs_sens_3d.sgy em TOMO/<subarranjo>')
        m = vsMenu.addMenu('2 - FTAN (velocidade de grupo, pico da envoltoria)')
        self._addMenuAction(m, 'Picks de velocidade de grupo por par...',
            lambda _=False: self.tomoFtan(),
            tip='Velocidade de grupo de cada par pelo pico da envoltoria de filtros '
                'gaussianos estreitos; picks_grupo_pares.txt e grupo_pares.txt em '
                'TOMO/<subarranjo>')
        a = self._addMenuAction(m, 'Mapas U(x, y, f) e Vs 3D (em breve)', lambda _=False: None,
            tip='Proximo passo: tomografia da velocidade de grupo e Vs por celula '
                '(so grupo ou fase + grupo)')
        a.setEnabled(False)
        m = vsMenu.addMenu('3 - Minigather (supergathers locais)')
        a = self._addMenuAction(m, 'Vs(z) nos centros dos minigathers (em breve)',
            lambda _=False: None,
            tip='Supergathers pequenos (espirais de Fibonacci) ao longo do subarranjo: f-k, '
                'pick e Vs(z) em cada centro, sem tomografia')
        a.setEnabled(False)
        tomoMenu.addSeparator()
        self._addMenuAction(tomoMenu, 'Abrir supergather no SeaView...',
            lambda _=False: self.tomoOpenSupergather(), shortcut='Ctrl+Shift+S',
            tip='Lista os subarranjos ja correlacionados (TOMO/<subarranjo>/'
                'supergather.cseis) e abre o escolhido no SeaView')

        # Modelagem de Ruido
        noiseMenu = menubar.addMenu('Modelagem de Ruido')
        self._addMenuAction(noiseMenu, 'Gerar ruido (fonte na lamina d\'agua)...',
            lambda _=False: self.generateNoise(),
            tip='Fonte de ruido (broca, navio, ...) gravada por todos os OBNs')
        self._addMenuAction(noiseMenu, 'Gerar ruido -- clicar a fonte no mapa...',
            self.pickNoiseSource,
            tip='Clique no mapa a posicao da fonte; abre o dialogo de ruido')
        self._addMenuAction(noiseMenu, 'Gerar microssismo (swell na superficie)...',
            lambda _=False: self.generateMicroseism(),
            tip='Ruido ambiente do swell: reverberacao dispersiva na lamina '
                'd\'agua + onda Scholte no fundo (NOISE/MICROSSISMO)')
        self._addMenuAction(noiseMenu, 'Gerar microssismo -- clicar a linha no mapa...',
            self.pickMicroseismLine,
            tip='Clique um receptor: o microssismo e modelado so na linha dele '
                '(Ctrl+clique soma linhas); abre o dialogo do microssismo')
        noiseMenu.addSeparator()
        self._addMenuAction(noiseMenu,
            'Direcao do ruido (assimetria da correlacao)...',
            self.computeNoiseDirection)
        self._addMenuAction(noiseMenu,
            'Beamforming do ruido (mapa de potencia)...',
            self.computeNoiseBeamforming)
        noiseMenu.addSeparator()
        self._addMenuAction(noiseMenu,
            'VSGs por interferometria (DATA/VSG)...',
            lambda _=False: self.computeVSG(),
            tip='Virtual source gathers: correlacao de cada receptor (fonte '
                'virtual) com os outros, em .cseis para o SeaView')
        self._addMenuAction(noiseMenu,
            'Plotar VSG (clicar a fonte virtual) e dispersao D(f, c)...',
            lambda _=False: self.plotVSG(),
            tip='Um VSG ja calculado, escolhido clicando no mapa o receptor '
                'de referencia, com a imagem de dispersao opcional')
        self._addMenuAction(noiseMenu,
            'Plotar ruido por linha (SeaView)...',
            lambda _=False: self.plotNoise(),
            tip='Tracos por linha de receptor em .cseis, com filtro passa-banda opcional '
                '(SeaView); correlacao = VSG')
        noiseMenu.addSeparator()
        self._addMenuAction(noiseMenu,
            'Apagar ruidos e derivados (VSG, PLOT)...',
            lambda _=False: self.deleteNoiseFiles(),
            tip='Lista os ruidos de NOISE com os VSGs e .cseis de plot feitos a '
                'partir deles; apaga os marcados (com confirmacao)')

        # View
        viewMenu = menubar.addMenu('View')
        self.viewStatAct = QAction('View statusbar', self, checkable=True)
        self.viewStatAct.setChecked(self.viewStatusbar)
        self.viewStatAct.triggered.connect(self.toggleStatusbar)
        viewMenu.addAction(self.viewStatAct)
        self.statusbar.setVisible(self.viewStatusbar)

        viewMenu.addSeparator()
        self.actLayerOrder = QAction('Layer Order panel', self, checkable=True)
        self.actLayerOrder.setStatusTip('Show the LAYER ORDER box over the map')
        self.actLayerOrder.triggered.connect(self.setLayerOrderVisible)
        viewMenu.addAction(self.actLayerOrder)
        self.actLegend = QAction('Legend', self, checkable=True)
        self.actLegend.setStatusTip('Show the legend box over the map')
        self.actLegend.triggered.connect(self.setLegendVisible)
        viewMenu.addAction(self.actLegend)
        self._addMenuAction(viewMenu, 'Reset panel positions',
                            self.resetPanels,
                            tip='Put LAYER ORDER and the legend back in their '
                                'default corners and size')

        # Preferences
        prefMenu = menubar.addMenu('Preferences')
        self._addMenuAction(prefMenu, 'Canvas background color...',
                            self.colorDialog)
        self._addMenuAction(prefMenu, 'Caminho do seaview.sh...',
            lambda _=False: self._seaviewExecutable(ask=True),
            tip='seaview.sh (OpenSeaSeis) usado para plotar o ruido')
        stylesMenu = prefMenu.addMenu('Layer Preferences')
        for key, d in LAYER_DEFS.items():
            self._addMenuAction(stylesMenu, '%s (padrao das novas camadas)...' % d['title'],
                                lambda _=False, k=key: self.editLayerStyle(k),
                                tip='Estilo padrao das proximas camadas %s; as ja '
                                    'carregadas: botao direito no Layer Order' % d['title'])

        # Help
        helpMenu = menubar.addMenu('&Help')
        self._addMenuAction(helpMenu, 'Manual', self.showHelp)
        self._addMenuAction(helpMenu, 'About', self.showAbout)

        # Toolbar. Modal map tools (Pan, Zoom In, Info, Connect) are
        # checkable and mutually exclusive; Full Zoom / Zoom Out are
        # one-shot commands and don't change the active tool.
        self.toolbar = self.addToolBar("Map Tools")
        self.toolbar.setIconSize(QSize(TOOLBAR_ICON_SIZE, TOOLBAR_ICON_SIZE))
        self.toolGroup = QActionGroup(self)
        self.toolGroup.setExclusive(True)

        self.tool_pan_tool = QgsMapToolPan(self.map_canvas)
        self.tool_zoomin = QgsMapToolZoom(self.map_canvas, False)
        self.tool_info = infoTool(self.map_canvas)
        self.tool_connect = MeasureTool(self.map_canvas, self)
        self.tool_noisepick = QgsMapToolEmitPoint(self.map_canvas)
        self.tool_noisepick.canvasClicked.connect(self._noisePicked)
        self.tool_mslinepick = QgsMapToolEmitPoint(self.map_canvas)
        self.tool_mslinepick.setCursor(Qt.PointingHandCursor)
        self.tool_mslinepick.canvasClicked.connect(self._msLinePicked)
        self.tool_vsgpick = QgsMapToolEmitPoint(self.map_canvas)
        self.tool_vsgpick.setCursor(Qt.CrossCursor)
        self.tool_vsgpick.canvasClicked.connect(self._vsgPicked)
        # Selecionar linha (arrow): left click = the line of a data node,
        # right click = menu Plotar ruido / VSG of that line
        self.tool_linesel = SelectTool(self.map_canvas)
        self.tool_linesel.setCursor(Qt.ArrowCursor)
        self.tool_linesel.picked.connect(
            lambda p, b, m: self._lineSelClicked(p, Qt.MouseButton(b), m))
        self.tool_linesel.area.connect(self._areaSelected)
        self._lineSel = None            # dict(key, line, files, all_files, n, rec)
        self.lineInfo = QLabel(self.map_canvas)    # box with the selected line (bottom-right)
        self.lineInfo.setTextFormat(Qt.RichText)
        self.lineInfo.setStyleSheet(
            "QLabel { background: rgba(255,255,255,225); border: 1px solid #b0b0b0;"
            " border-radius: 4px; padding: 6px 9px; color: #18232d; }")
        self.lineInfo.hide()
        # LAYER ORDER > Selecionar nodes: nodes of a data layer to plot
        self.tool_datasel = RectSelectTool(self.map_canvas)
        self.tool_datasel.setCursor(Qt.CrossCursor)
        self.tool_datasel.area_selected.connect(self._dataSelArea)
        self._dataSel = {}              # data layer key -> set of node ids
        self._dataSelKey = None
        self._dataSelLabel = {}         # data layer key -> (title, color) of its selection
        self._tomoWin = None
        self._dataSelListeners = []     # open Plotar dado dialogs
        self._vsgIndex = None
        self._vsgWin = None
        self._hvWin = None
        self._specWin = None
        self._quakeWin = None

        self.actionPan = self._addToolAction(
            "pan.png", 'Pan', "Ctrl+1", 'Pan mode', tool=self.tool_pan_tool)
        self.actionZoomin = self._addToolAction(
            "zoomin.png", 'Zoom In', "Ctrl+2", 'Zoom in mode',
            tool=self.tool_zoomin)
        self.actionFullZoom = self._addToolAction(
            "fullzoom.png", 'Full Zoom', "Ctrl+3", 'Zoom to full extent',
            slot=self.zoomExtent)
        self.actionZoomout = self._addToolAction(
            "zoomout.png", 'Zoom Out', "Ctrl+4", 'Zoom out',
            slot=self.zoomOut)
        self.actionInfo = self._addToolAction(
            "info.png", 'Info', "Ctrl+5",
            'Info mode -- click a point to see its attributes',
            tool=self.tool_info)
        self.actionLineSel = QAction(self._arrowIcon('#202020'), 'Selecionar linha', self)
        self.actionLineSel.setShortcut('Ctrl+7')
        self.actionLineSel.setCheckable(True)
        self.actionLineSel.setStatusTip(
            'Selecionar linha: clique num receptor do dado carregado (Load Data) '
            'escolhe a linha dele; botao direito abre Plotar ruido / VSG dessa linha')
        self.toolGroup.addAction(self.actionLineSel)
        self.actionLineSel.triggered.connect(
            lambda: self.map_canvas.setMapTool(self.tool_linesel))
        self.toolbar.addAction(self.actionLineSel)
        # selection mode: little arrow next to the icon or right click on it
        self.selModeMenu = QMenu(self)
        smg = QActionGroup(self.selModeMenu)
        self.selModeActs = {}
        for mode, label in SEL_MODES:
            a = self.selModeMenu.addAction(label)
            a.setCheckable(True)
            smg.addAction(a)
            a.triggered.connect(lambda _=False, m=mode: self.setSelMode(m))
            self.selModeActs[mode] = a
        btn = self.toolbar.widgetForAction(self.actionLineSel)
        btn.setMenu(self.selModeMenu)
        btn.setPopupMode(QToolButton.MenuButtonPopup)
        self.setSelMode('line', activate=False)
        self.connect_action = self._addToolAction(
            "distance.png", 'Connect', "Ctrl+6", '', tool=self.tool_connect)
        # Connect mode (as in nodesqc): distance/azimuth or polygon area,
        # chosen in the little arrow next to the icon or by right-clicking it
        self.connectModeMenu = QMenu(self)
        modeGroup = QActionGroup(self.connectModeMenu)
        self.connectModeActs = {}
        for mode, label in (('distance', 'Medir distancia / azimute'),
                            ('area', 'Medir area de poligono')):
            a = self.connectModeMenu.addAction(label)
            a.setCheckable(True)
            modeGroup.addAction(a)
            a.triggered.connect(lambda _=False, m=mode: self.setConnectMode(m))
            self.connectModeActs[mode] = a
        btn = self.toolbar.widgetForAction(self.connect_action)
        btn.setMenu(self.connectModeMenu)
        btn.setPopupMode(QToolButton.MenuButtonPopup)
        # Right-click on the toolbar: over Connect opens its mode menu (over
        # Receptores, its load menu), anywhere else does nothing (no Qt "Map Tools" show/hide popup --
        # see also createPopupMenu below)
        self.toolbar.setContextMenuPolicy(Qt.CustomContextMenu)
        self.toolbar.customContextMenuRequested.connect(self._toolbarContextMenu)
        self.setConnectMode('distance', activate=False)

        # Receptores ("R"): menu to load OBN receivers / PRM receivers; the
        # file dialog starts in the Work Directory with the matching file
        # already selected. Left click or right click opens the menu.
        self.toolbar.addSeparator()
        self.receiversMenu = QMenu(self)
        for key in ('obn_receivers', 'prm_receivers'):
            d = LAYER_DEFS[key]
            a = self.receiversMenu.addAction('Carregar %s...' % d['title'])
            a.triggered.connect(lambda _=False, k=key: self.loadLayer(k, 'txt'))
        self.actionReceivers = QAction(
            self._letterIcon('R', '#0050c8'), 'Receptores', self)
        self.actionReceivers.setStatusTip(
            'Receptores: carregar OBN receivers ou PRM receivers (arquivos '
            'da Work Directory)')
        self.actionReceivers.setMenu(self.receiversMenu)
        self.toolbar.addAction(self.actionReceivers)
        self.toolbar.widgetForAction(self.actionReceivers).setPopupMode(
            QToolButton.InstantPopup)

        self.actionData = QAction(self._letterIcon('D', '#0050c8'),
                                  'Load Data', self)
        self.actionData.setStatusTip(
            'Load Data: pasta de linhas (DATA/LINHAS) de OBN ou PRM -- uma camada '
            'com node, linha, x, y e lamina d agua; ou arquivos (BRUTO, .h5)')
        self.actionData.setMenu(self.dataMenu)
        self.toolbar.addAction(self.actionData)
        self.toolbar.widgetForAction(self.actionData).setPopupMode(
            QToolButton.InstantPopup)

        # Batimetria / Curvas de nivel (icons from nodesqc)
        self.toolbar.addSeparator()
        self.actionBathy = self._addToolAction(
            "fmar.png", 'Batimetria', "Ctrl+9",
            'Batimetria: raster + curvas de nivel (pergunta a camada, importada '
            'ou carregada, e o campo de profundidade)', slot=self.computeBathymetryToolbar)
        self.actionContours = self._addToolAction(
            "curves.png", 'Curvas de nivel', "Ctrl+0",
            'Curvas de nivel: equidistancia/cores e (re)calculo a partir do '
            'raster de batimetria', slot=self.contoursToolbar)
        self.actionPlotNoise = self._addToolAction(
            "gather.png", 'Plotar ruido', "Ctrl+R",
            'Plotar ruido: tracos por linha de receptor no SeaView (filtro '
            'passa-banda opcional); correlacao = VSG',
            slot=lambda: self.plotNoise())
        self.actionVSG = QAction(self._letterIcon('VSG', '#007a3d'),
                                 'VSGs por interferometria', self)
        self.actionVSG.setShortcut('Ctrl+G')
        self.actionVSG.setStatusTip(
            'VSGs (fonte virtual em cada receptor) por correlacao cruzada do '
            'ruido -> VSG ao lado do dado (DATA/VSG; ruido modelado: NOISE/VSG)')
        self.actionVSG.triggered.connect(lambda: self.computeVSG())
        self.toolbar.addAction(self.actionVSG)
        self.actionPlotVSG = QAction(self._vsgPlotIcon(),
                                     'Plotar VSG (clicar a fonte virtual)', self)
        self.actionPlotVSG.setShortcut('Ctrl+Shift+G')
        self.actionPlotVSG.setStatusTip(
            'Plotar um VSG ja calculado: clique no mapa o receptor de '
            'referencia (fonte virtual); opcional a imagem de dispersao D(f, c)')
        # a map tool like Pan/Zoom: stays pressed (and the click stays on
        # "choose the reference") until another tool is chosen
        self.actionPlotVSG.setCheckable(True)
        self.toolGroup.addAction(self.actionPlotVSG)
        self.actionPlotVSG.triggered.connect(lambda: self.plotVSG())
        self.toolbar.addAction(self.actionPlotVSG)
        self.map_canvas.mapToolSet.connect(lambda *_: self._syncToolChecks())
        # how a clicked VSG is shown: SEISPAS window (VSG + D(f, c)) or
        # straight to SeaView -- little arrow next to the icon / right click
        self.vsgModeMenu = QMenu(self)
        a = self.vsgModeMenu.addAction('Escolher diretorio de VSGs (e modo)...')
        a.triggered.connect(lambda _=False: self.plotVSG(choose=True))
        self.vsgModeMenu.addSeparator()
        vgroup = QActionGroup(self.vsgModeMenu)
        self.vsgModeActs = {}
        for mode, label in (('window', 'Janela do SEISPAS (VSG + dispersao D(f, c))'),
                            ('seaview', 'SeaView direto (cada clique abre o VSG no SeaView)')):
            a = self.vsgModeMenu.addAction(label)
            a.setCheckable(True)
            vgroup.addAction(a)
            a.triggered.connect(lambda _=False, m=mode: self.setVSGPlotMode(m))
            self.vsgModeActs[mode] = a
        btn = self.toolbar.widgetForAction(self.actionPlotVSG)
        btn.setMenu(self.vsgModeMenu)
        btn.setPopupMode(QToolButton.MenuButtonPopup)
        self.vsgModeMenu.aboutToShow.connect(self._vsgModeRefresh)
        self.actionHV = QAction(self._fractionIcon('H', 'V', '#6a1b9a'),
                                'Nakamura H/V (OBN 4C)', self)
        self.actionHV.setStatusTip(
            'Nakamura: carregar um .cseis 4C (hidrofone, Z, crossline, inline) '
            'e calcular H/V, P/Z e espectros, um OBN por vez')
        self.actionHV.triggered.connect(lambda: self.nakamuraHV())
        self.toolbar.addAction(self.actionHV)
        self.actionSpec = QAction(self._spectroIcon(), 'Espectrograma (todo o tempo)', self)
        self.actionSpec.setStatusTip(
            'Espectrograma: um canal de um .cseis (em registros ou continuo) ao '
            'longo de todo o tempo, com buracos e registros zerados no lugar (Ctrl+E)')
        self.actionSpec.triggered.connect(lambda: self.spectrogram())
        self.toolbar.addAction(self.actionSpec)
        self.actionQuake = QAction(self._quakeIcon(), 'Terremotos no dado', self)
        self.actionQuake.setStatusTip(
            'Terremotos: sismos do catalogo do USGS procurados num canal de um '
            '.cseis (em registros ou continuo)')
        self.actionQuake.triggered.connect(lambda: self.findQuakes())
        self.toolbar.addAction(self.actionQuake)
        self.actionSuper = QAction(self._letterIcon('S', '#0f5f7a'),
                                   'Supergather (SW Inversion)', self)
        self.actionSuper.setStatusTip(
            'Supergather: abrir no SeaView o supergather de um subarranjo ja '
            'correlacionado (SW Inversion, TOMO/<subarranjo>)')
        self.actionSuper.triggered.connect(lambda: self.tomoOpenSupergather())
        self.toolbar.addAction(self.actionSuper)
        self.actionSeaView = QAction(self._letterIcon('SV', '#b45000'),
                                     'Abrir o SeaView', self)
        self.actionSeaView.setStatusTip(
            'Abrir o SeaView (OpenSeaSeis) vazio, em janela separada -- '
            'caminho em Preferences > Caminho do seaview.sh...')
        self.actionSeaView.triggered.connect(lambda: self.launchSeaView())
        self.toolbar.addAction(self.actionSeaView)

        # Snapshot shortcuts (same as nodesqc): save the map as shown to
        # <Work Directory>/SNAPSHOTS, and browse/compare/rename/delete them;
        # at the far right of the bar (expanding spacer before them)
        spacer = QWidget(self.toolbar)
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        spacer.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.toolbar.addWidget(spacer)
        self.actionSnapshot = self._addToolAction(
            "camera.png", 'Snapshot', "Ctrl+7",
            'Save a PNG snapshot of the map (with LAYER ORDER/legend) to '
            'the SNAPSHOTS subdirectory of the Work Directory',
            slot=lambda: snapshots.take_snapshot(self))
        self.actionSnapshots = self._addToolAction(
            "rolo.png", 'Snapshots', "Ctrl+8",
            'Browse, compare, rename and delete the PNG snapshots saved in '
            'SNAPSHOTS',
            slot=lambda: snapshots.view_snapshots(self))
        self.layerMenu.addSeparator()
        self._addMenuAction(self.layerMenu,
            'Snapshots (Ver / Comparar / Renomear / Apagar)...',
            lambda _=False: snapshots.view_snapshots(self),
            tip='Browse, compare, rename and delete the map snapshots (.png) '
                'saved in the SNAPSHOTS subdirectory')

        # start in Pan mode
        self.actionPan.trigger()

    def _addMenuAction(self, menu, text, slot, shortcut=None, tip=None):
        act = QAction(text, self)
        if shortcut:
            act.setShortcut(shortcut)
        if tip:
            act.setStatusTip(tip)
        act.triggered.connect(slot)
        menu.addAction(act)
        return act

    @staticmethod
    def _toolbarIcon(name):
        """Toolbar icon at TOOLBAR_ICON_SIZE: Qt never enlarges a QIcon past
        its source pixmap, so the small (24 px) PNGs are scaled up here."""
        pm = QPixmap(":/icons/" + name)
        if pm.isNull():
            return QIcon()
        return QIcon(pm.scaled(TOOLBAR_ICON_SIZE, TOOLBAR_ICON_SIZE,
                               Qt.KeepAspectRatio, Qt.SmoothTransformation))

    @staticmethod
    def _letterIcon(letter, color):
        """Toolbar icon: one bold letter in `color`, TOOLBAR_ICON_SIZE px."""
        n = TOOLBAR_ICON_SIZE
        pm = QPixmap(n, n)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        font = QFont()
        font.setBold(True)
        font.setPixelSize(int(n * 0.85))
        while (font.pixelSize() > 6
               and QFontMetrics(font).horizontalAdvance(letter) > n - 2):
            font.setPixelSize(font.pixelSize() - 1)
        p.setFont(font)
        p.setPen(QColor(color))
        p.drawText(pm.rect(), Qt.AlignCenter, letter)
        p.end()
        return QIcon(pm)

    @staticmethod
    def _arrowIcon(color):
        """Toolbar icon: a selection arrow (mouse pointer)."""
        n = TOOLBAR_ICON_SIZE
        pm = QPixmap(n, n)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        pts = [(0.25, 0.08), (0.25, 0.80), (0.42, 0.64), (0.55, 0.92),
               (0.66, 0.87), (0.53, 0.60), (0.76, 0.60)]
        path = QPainterPath()
        path.moveTo(QPointF(pts[0][0] * n, pts[0][1] * n))
        for a, b in pts[1:]:
            path.lineTo(QPointF(a * n, b * n))
        path.closeSubpath()
        p.setPen(QPen(QColor('#ffffff'), max(1.0, n / 24.0)))
        p.setBrush(QBrush(QColor(color)))
        p.drawPath(path)
        p.end()
        return QIcon(pm)

    @staticmethod
    def _fractionIcon(top, bottom, color):
        """Toolbar icon: `top` over `bottom` with a fraction bar (H/V),
        each letter about half the icon high."""
        n = TOOLBAR_ICON_SIZE
        pm = QPixmap(n, n)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        font = QFont()
        font.setBold(True)
        font.setPixelSize(int(n * 0.58))
        p.setFont(font)
        p.setPen(QColor(color))
        h = int(n * 0.5)
        p.drawText(0, 0, n, h, Qt.AlignCenter, top)
        p.drawText(0, n - h, n, h, Qt.AlignCenter, bottom)
        p.setPen(QPen(QColor(color), max(2, n // 16), Qt.SolidLine, Qt.RoundCap))
        p.drawLine(int(n * 0.18), n // 2, int(n * 0.82), n // 2)
        p.end()
        return QIcon(pm)

    @staticmethod
    def _vsgPlotIcon():
        """Toolbar icon of Plotar VSG: green 'VSG' with a yellow star."""
        n = TOOLBAR_ICON_SIZE
        pm = QPixmap(n, n)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        font = QFont()
        font.setBold(True)
        font.setPixelSize(int(n * 0.6))
        while (font.pixelSize() > 6
               and QFontMetrics(font).horizontalAdvance('VSG') > n - 2):
            font.setPixelSize(font.pixelSize() - 1)
        p.setFont(font)
        p.setPen(QColor('#007a3d'))
        p.drawText(0, 0, n, int(n * 0.62), Qt.AlignCenter, 'VSG')
        cx, cy, r = n * 0.5, n * 0.78, n * 0.2
        pts = [QPoint(int(cx + (r if k % 2 == 0 else r * 0.42)
                          * math.sin(math.pi * k / 5)),
                      int(cy - (r if k % 2 == 0 else r * 0.42)
                          * math.cos(math.pi * k / 5))) for k in range(10)]
        p.setPen(QPen(QColor('#333333'), 1))
        p.setBrush(QColor('#ffd400'))
        p.drawPolygon(*pts)
        p.end()
        return QIcon(pm)

    @staticmethod
    def _quakeIcon():
        """Toolbar icon of Terremotos: a seismogram with P and surface waves."""
        n = TOOLBAR_ICON_SIZE
        pm = QPixmap(n, n)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        pen = p.pen()
        pen.setColor(QColor('#c2410c'))
        pen.setWidthF(n / 22.0)
        p.setPen(pen)
        amp = (0, 0, 0, 0, .35, -.3, .2, -.15, .1, -.1, .1, -.5, .8, -.95, .9, -.7,
               .45, -.25, .12, 0, 0)
        pts = [QPoint(int(2 + i * (n - 4) / (len(amp) - 1)), int(n / 2 - a * n * .42))
               for i, a in enumerate(amp)]
        for a, b in zip(pts[:-1], pts[1:]):
            p.drawLine(a, b)
        p.end()
        return QIcon(pm)

    @staticmethod
    def _spectroIcon():
        """Toolbar icon of Espectrograma: a small time x frequency image."""
        n = TOOLBAR_ICON_SIZE
        pm = QPixmap(n, n)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        cols = ('#30123b', '#4662d7', '#1ac7c2', '#a2fc3c', '#fabb37', '#e4460a', '#7a0403')
        m = int(n * 0.08)
        nx, ny = 8, 6
        cw, chh = (n - 2 * m) / nx, (n - 2 * m) / ny
        for i in range(nx):
            for j in range(ny):
                # strong low band, a ridge drifting in time, weaker at the top
                v = 5.6 - 1.0 * j + 1.6 * math.exp(-((j - 1.5 - 0.35 * i) ** 2)) \
                    + 0.6 * math.sin(1.7 * i + j)
                c = cols[max(0, min(len(cols) - 1, int(round(v))))]
                p.fillRect(int(m + i * cw), int(n - m - (j + 1) * chh),
                           int(math.ceil(cw)), int(math.ceil(chh)), QColor(c))
        p.setPen(QPen(QColor('#333333'), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(m, m, n - 2 * m - 1, n - 2 * m - 1)
        p.end()
        return QIcon(pm)

    def _addToolAction(self, icon, text, shortcut, tip, tool=None, slot=None):
        act = QAction(self._toolbarIcon(icon), text, self)
        act.setShortcut(shortcut)
        act.setStatusTip(tip)
        if tool is not None:
            act.setCheckable(True)
            self.toolGroup.addAction(act)
            act.triggered.connect(lambda: self.map_canvas.setMapTool(tool))
        else:
            act.triggered.connect(slot)
        self.toolbar.addAction(act)
        return act

    # ------------------------------------------------------------------
    # Layer management
    # ------------------------------------------------------------------
    def loadLayer(self, kind, fmt):
        """ Import layers > New ascii layers: pick one or more files of type
        `kind` (LAYER_DEFS key); each becomes its own layer, with a name
        asked for (the file name is suggested; Cancel skips the file). The
        layers already loaded stay -- only the same file read again updates
        its own layer. """
        title = LAYER_DEFS[kind]['title']
        if LAYER_DEFS[kind].get('crs_warning') and not self._confirmProjectCRS(title):
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self, 'Open %s file(s)' % title, self._layerStartPath(kind, fmt),
            options=QFileDialog.DontUseNativeDialog)
        loaded = []
        for path in paths:
            layer = self._readAscii(path, kind)
            if layer is None:
                continue
            same = self._asciiKeyOfFile(path, kind)
            saved = self.gpkgStyles.get(self._asciiSource(path, kind), {})
            default = (self._title(same) if same else saved.get('name')
                       or os.path.splitext(os.path.basename(path))[0])
            name, ok = QInputDialog.getText(
                self, '%s -- nome da camada' % title,
                "Arquivo: %s  (%d pontos)\n%s\nNome da camada no mapa:"
                % (os.path.basename(path), layer.featureCount(),
                   "Este arquivo ja esta no mapa: a camada dele sera atualizada.\n"
                   if same else ""),
                QLineEdit.Normal, default)
            if not ok:
                continue
            key = self._addAsciiLayer(layer, name.strip() or default, path, kind)
            loaded.append("%s (%d)" % (self._title(key), layer.featureCount()))
        if loaded:
            self._fullZoomSoon()
            self._saveParams()
            self.statusbar.showMessage('%s: %s' % (title, ', '.join(loaded)), 8000)

    def _readAscii(self, path, kind):
        """ The ascii file as a point layer, or None after a message. """
        if LAYER_DEFS[kind].get('txt_layouts'):
            return self._readColumnsTxt(path, kind)
        # header row with (at least) x, y columns; any other column is
        # auto-detected and kept as an attribute, readable with the Info tool
        url = QUrl.fromLocalFile(path)
        query = QUrlQuery()
        for k, v in (('type', 'regexp'), ('delimiter', r'\s+'),
                     ('crs', self.projectCRS), ('spatialIndex', 'yes'),
                     ('xField', 'x'), ('yField', 'y')):
            query.addQueryItem(k, v)
        url.setQuery(query)
        layer = QgsVectorLayer(url.toString(), kind, 'delimitedtext')
        if not layer.isValid():
            QMessageBox.warning(self, "Layers", "%s file NOT loaded:\n%s"
                                % (LAYER_DEFS[kind]['title'], path))
            return None
        return layer

    @staticmethod
    def _asciiSource(path, kind):
        """Key of an ascii file in gpkgStyles (remembered name + style)."""
        return 'ascii:%s:%s' % (kind, os.path.abspath(path))

    def _asciiKeyOfFile(self, path, kind):
        """Loaded layer of this same file and type, or None."""
        src = self._asciiSource(path, kind)
        return next((k for k, d in self.dynDefs.items()
                     if d.get('ascii') and d['source'] == src), None)

    def _asciiKeys(self, kind):
        """Loaded ascii layers of type `kind`, the last loaded first."""
        return [k for k in reversed(list(self.dynDefs))
                if self.dynDefs[k].get('ascii') == kind and k in self.layers]

    def _receiverType(self, key):
        """LAYER_DEFS type ('obn_receivers'/'prm_receivers') of a layer."""
        return self.dynDefs.get(key, {}).get('ascii')

    def _addAsciiLayer(self, layer, name, path, kind):
        """ Put an ascii layer on the map, on top of the layer order; the
        same file already loaded is replaced in place. Returns its key. """
        source = self._asciiSource(path, kind)
        key = self._asciiKeyOfFile(path, kind)
        if key:
            self.project.removeMapLayer(self.layers.pop(key).id())
        else:
            self._asciiCounter += 1
            key = 'ascii_%d' % self._asciiCounter
            st = dict(self.styles[kind], color=QColor(self.styles[kind]['color']),
                      width=0.5, fill=False)
            used = {self.styles[k]['color'].name() for k in self.layers
                    if self._receiverType(k)}
            if st['color'].name() in used:      # tell it from the others
                st['color'] = QColor(next(
                    (c for c in GPKG_COLORS if c not in used),
                    GPKG_COLORS[self._asciiCounter % len(GPKG_COLORS)]))
            self._restoreStyle(st, self.gpkgStyles.get(source, {}))
            self.styles[key] = st
            self.layerOrder.insert(0, key)
            self._setVisible(key, True)
        title = self._uniqueTitle(name, skip_key=key)
        self.dynDefs[key] = dict(title=title, geom='point', source=source,
                                 file=path, ascii=kind)
        layer.setName(title)
        layer.setCustomProperty('prm_file', path)   # used to name snapshots
        self.project.addMapLayer(layer, False)
        self.layers[key] = layer
        self._applyStyle(key)
        self._rememberGpkg(key)
        return key

    def _layerStartPath(self, key, fmt):
        """ Where the "Open file" dialog of type `key` starts: the last file
        loaded of that type, if still there; else a file of the Work
        Directory whose name looks like it (e.g. OBN_receivers*.txt for
        obn_receivers: has both 'obn' and 'rec'); else the Work Directory."""
        keys = self._asciiKeys(key)
        prev = self.dynDefs[keys[0]]['file'] if keys else None
        if prev and os.path.isfile(prev):
            return prev
        d = self.input_dir
        words = key.lower().replace('receivers', 'rec').split('_')
        try:
            names = sorted(os.listdir(d))
        except OSError:
            return d
        for name in names:
            low = name.lower()
            if (low.endswith('.' + fmt) and all(w in low for w in words)
                    and os.path.isfile(os.path.join(d, name))):
                return os.path.join(d, name)
        return d

    def _confirmProjectCRS(self, title):
        """ Warn that the file's X/Y will be read in the project CRS
        (File > Set Project CRS); returns False if the user cancels. """
        crs = QgsCoordinateReferenceSystem(self.projectCRS)
        desc = crs.description() if crs.isValid() else '?'
        reply = QMessageBox.warning(self, "CRS -- %s" % title,
            "Os %s serao carregados usando o CRS do projeto:\n\n"
            "    %s  --  %s\n\n"
            "Se as coordenadas do arquivo estiverem em outro CRS, cancele e "
            "ajuste em File > Set Project CRS... antes de carregar."
            % (title, self.projectCRS, desc),
            QMessageBox.Ok | QMessageBox.Cancel, QMessageBox.Ok)
        return reply == QMessageBox.Ok

    def _readColumnsTxt(self, path, key):
        """ Read a header-less, whitespace-delimited ascii file whose
        columns follow one of LAYER_DEFS[key]['txt_layouts'] (per line, the
        longest layout that fits its number of columns) into an in-memory
        point layer (with a spatial index). A non-numeric first line is
        taken as a header and skipped; any other bad line is skipped and
        reported. Returns the layer, or None on failure. """
        d = LAYER_DEFS[key]
        layouts = sorted(d['txt_layouts'], key=len, reverse=True)
        dt_cols = d.get('txt_datetime')
        splits = d.get('txt_split', {})

        columns = []                    # union of the layouts, first seen
        for lay in d['txt_layouts']:
            for c in lay:
                if c[0] not in (n for n, _ in columns):
                    columns.append(c)
        names = [n for n, _ in columns]
        for col in list(names):
            names += [n for n, _, _, _ in splits.get(col, ())]

        layer = QgsVectorLayer('Point?crs=%s' % self.projectCRS, key, 'memory')
        qtype = {float: QVariant.Double, int: QVariant.Int,
                 str: QVariant.String}
        fields = [QgsField(name, qtype[typ]) for name, typ in columns]
        for col in (c[0] for c in columns):
            fields += [QgsField(name, qtype[typ])
                       for name, _, _, typ in splits.get(col, ())]
        if dt_cols:
            fields.append(QgsField('data_hora', QVariant.String))
        prov = layer.dataProvider()
        prov.addAttributes(fields)
        layer.updateFields()

        feats, bad = [], []
        try:
            with open(path, 'r', errors='replace') as f:
                for lineno, line in enumerate(f, 1):
                    parts = line.split()
                    if not parts:
                        continue
                    try:
                        lay = next((l for l in layouts if len(parts) >= len(l)),
                                   None)
                        if lay is None:
                            raise ValueError('too few columns')
                        row = {name: (typ(float(v)) if typ is int else typ(v))
                               for (name, typ), v in zip(lay, parts)}
                        for col, _ in columns:
                            for name, a, b, typ in splits.get(col, ()):
                                piece = str(row.get(col) or '').strip()[a:b]
                                width = (b if b is not None else 0) - a
                                try:
                                    row[name] = typ(piece) if len(piece) == width else None
                                except ValueError:
                                    row[name] = None
                    except ValueError:
                        if lineno == 1 and not feats:
                            continue          # header row
                        bad.append(lineno)
                        continue
                    values = [row.get(n) for n in names]
                    if dt_cols:
                        dt = [row.get(c) for c in dt_cols]
                        values.append('' if None in dt else self._julianToText(*dt))
                    feat = QgsFeature(layer.fields())
                    feat.setGeometry(QgsGeometry.fromPointXY(
                        QgsPointXY(row['x'], row['y'])))
                    feat.setAttributes(values)
                    feats.append(feat)
        except OSError as e:
            QMessageBox.warning(self, "Layers", "Could not read %s:\n%s"
                                % (path, e))
            return None

        if not feats:
            QMessageBox.warning(self, "Layers",
                "%s: no valid lines in %s\nExpected columns: %s"
                % (d['title'], path, ' '.join(c[0] for c in layouts[0])))
            return None
        prov.addFeatures(feats)
        prov.createSpatialIndex()
        layer.updateExtents()
        if bad:
            QMessageBox.warning(self, "Layers",
                "%s: %d line(s) skipped (wrong format), e.g. line(s) %s"
                % (d['title'], len(bad), ', '.join(map(str, bad[:10]))))
        return layer

    @staticmethod
    def _julianToText(year, jday, hour, minute, sec):
        """ (2026, 118, 16, 0, 0) -> '2026-04-28 16:00:00'; '' if invalid. """
        try:
            t = (datetime.datetime(int(year), 1, 1)
                 + datetime.timedelta(days=int(jday) - 1, hours=hour,
                                      minutes=minute, seconds=sec))
        except (ValueError, OverflowError):
            return ''
        return t.strftime('%Y-%m-%d %H:%M:%S')

    def _applyStyle(self, key):
        layer = self.layers.get(key)
        if layer is None:
            return
        st = self.styles[key]
        if self._geomKind(key) == 'raster':
            layer.renderer().setOpacity(st['opacity'])
            layer.triggerRepaint()
            return
        if self.dynDefs.get(key, {}).get('bathy'):
            self._styleContours(key)
            return
        if self.dynDefs.get(key, {}).get('tomo'):
            self._applyTomoRenderer(key)
            return
        layer.setRenderer(QgsSingleSymbolRenderer(self._layerSymbol(key)))
        layer.setOpacity(st['opacity'])
        layer.triggerRepaint()

    def _applyTomoRenderer(self, key):
        """ Graduated colours of a tomography cell layer (showTomoCells):
        the classes come from the tomography window; only the opacity of the
        style applies """
        layer, d = self.layers[key], self.dynDefs[key]
        ranges = []
        for lo, hi, rgb in d['classes']:
            col = '%d,%d,%d,255' % tuple(rgb)
            sym = QgsFillSymbol.createSimple({'color': col, 'outline_color': col,
                                              'outline_width': '0.1'})
            label = ('< %.4g' % hi if lo <= -1e29 else '> %.4g' % lo if hi >= 1e29
                     else '%.4g - %.4g' % (lo, hi))
            ranges.append(QgsRendererRange(lo, hi, sym, label))
        layer.setRenderer(QgsGraduatedSymbolRenderer(d['field'], ranges))
        layer.setOpacity(self.styles[key]['opacity'])
        layer.triggerRepaint()

    def _visibleKeys(self):
        """Loaded + checked layers, in layer order (top first)."""
        return [k for k in self.layerOrder
                if k in self.layers and self._isVisible(k)]

    def refreshCanvas(self, zoom=False):
        """Show the loaded layers whose View checkbox is checked, in
        layer order, and refresh the LAYER ORDER panel and the legend."""
        self.map_canvas.setLayers([self.layers[k] for k in self._visibleKeys()])
        if zoom:
            self.map_canvas.zoomToFullExtent()
        self.map_canvas.refresh()
        self._updateLayerOrderPanel()
        self._updateLegend()

    def _unloadLayer(self, key):
        layer = self.layers.pop(key, None)
        if layer is not None:
            self.project.removeMapLayer(layer.id())
        self._setVisible(key, False)
        self.layerVisible.pop(key, None)
        if key in self.dynDefs:          # these exist only while loaded
            del self.dynDefs[key]
            self.styles.pop(key, None)
            if key in self.layerOrder:
                self.layerOrder.remove(key)

    # ------------------------------------------------------------------
    # Input GPKG layers
    # ------------------------------------------------------------------
    def inputGpkgLayers(self):
        """ Import layers > Input GPKG layers...: pick one or more files
        (GeoPackage or any OGR format); every vector table in them is
        loaded as its own layer, ON TOP of the layer order, after asking
        a name for it (the file name -- plus the table name when the file
        has several -- is suggested). Cancel on a name skips that table.
        Layers already loaded stay; this can be used as often as needed. """
        paths, _ = QFileDialog.getOpenFileNames(
            self, 'Input GPKG layers', self.input_dir, GPKG_FILTER,
            options=QFileDialog.DontUseNativeDialog)
        loaded, problems = [], []
        for path in paths:
            fname = os.path.basename(path)
            stem = os.path.splitext(fname)[0]
            subs = [d for d in QgsProviderRegistry.instance().querySublayers(path)
                    if d.type() == QgsMapLayerType.VectorLayer
                    and d.wkbType() not in (QgsWkbTypes.NoGeometry,)]
            if not subs:
                problems.append("%s: nenhuma camada vetorial com geometria" % fname)
                continue
            for d in subs:
                layer = QgsVectorLayer(d.uri(), d.name() or stem, 'ogr')
                if not layer.isValid() or layer.geometryType() not in (
                        QgsWkbTypes.PointGeometry, QgsWkbTypes.LineGeometry,
                        QgsWkbTypes.PolygonGeometry):
                    problems.append("%s / %s: nao carregada" % (fname, d.name()))
                    continue
                remembered = self.gpkgStyles.get(d.uri(), {})
                default = remembered.get('name') or (
                    stem if len(subs) == 1 else "%s_%s" % (stem, d.name()))
                kind = {QgsWkbTypes.PointGeometry: 'pontos',
                        QgsWkbTypes.LineGeometry: 'linhas',
                        QgsWkbTypes.PolygonGeometry: 'poligonos'}[layer.geometryType()]
                name, ok = QInputDialog.getText(
                    self, 'Input GPKG layers -- nome da camada',
                    "Arquivo: %s\nTabela: %s  (%s, %d feicoes)\n\n"
                    "Nome (apelido) da camada no mapa:"
                    % (fname, d.name(), kind, layer.featureCount()),
                    QLineEdit.Normal, default)
                if not ok:
                    continue
                key = self._addGpkgLayer(layer, name.strip() or default, path, d.uri())
                loaded.append(self._title(key))
        if loaded:
            self._fullZoomSoon()
            self._saveParams()
            self.statusbar.showMessage('GPKG layers loaded: %s'
                                       % ', '.join(loaded), 8000)
        if problems:
            QMessageBox.warning(self, 'Input GPKG layers', '\n'.join(problems))

    def _uniqueTitle(self, name, skip_key=None):
        taken = {self._title(k) for k in self.layers if k != skip_key}
        title, n = name, 2
        while title in taken:
            title = "%s (%d)" % (name, n)
            n += 1
        return title

    def _addGpkgLayer(self, layer, name, path, uri):
        self._gpkgCounter += 1
        key = 'gpkg_%d' % self._gpkgCounter
        kind = {QgsWkbTypes.PointGeometry: 'point',
                QgsWkbTypes.LineGeometry: 'line'}.get(layer.geometryType(), 'polygon')
        title = self._uniqueTitle(name)
        self.dynDefs[key] = dict(title=title, geom=kind, source=uri, file=path,
                                 )
        color = GPKG_COLORS[(self._gpkgCounter - 1) % len(GPKG_COLORS)]
        st = dict(color=QColor(color), size=2.0, opacity=1.0, shape='circle',
                  width=0.6, fill=False)
        saved = self.gpkgStyles.get(uri, {})
        self._restoreStyle(st, saved)
        self.styles[key] = st
        layer.setName(title)
        layer.setCustomProperty('prm_file', path)
        self.project.addMapLayer(layer, False)
        self.layers[key] = layer
        self.layerOrder.insert(0, key)
        self._setVisible(key, True)
        self._applyStyle(key)
        self._rememberGpkg(key)
        return key

    @staticmethod
    def _restoreStyle(st, saved):
        """Put the remembered style `saved` (gpkgStyles entry) into `st`."""
        if QColor(saved.get('color') or '').isValid():
            st['color'] = QColor(saved['color'])
        for k in ('size', 'opacity', 'width'):
            if isinstance(saved.get(k), (int, float)):
                st[k] = saved[k]
        if saved.get('shape') in dict(MARKER_SHAPES):
            st['shape'] = saved['shape']
        st['fill'] = bool(saved.get('fill', st['fill']))

    def _rememberGpkg(self, key):
        """Store nickname + style of a GPKG or ascii layer by its source."""
        d = self.dynDefs.get(key)
        if d is None or d.get('generated'):
            return
        st = self.styles[key]
        self.gpkgStyles[d['source']] = dict(
            name=d['title'], color=st['color'].name(), size=st['size'],
            opacity=st['opacity'], shape=st['shape'], width=st['width'],
            fill=st['fill'])

    def renameLayer(self, key):
        """Layer Order > Renomear camada: change a layer's name."""
        d = self.dynDefs.get(key)
        if d is None:
            return
        name, ok = QInputDialog.getText(
            self, 'Renomear camada',
            "Arquivo: %s\n\nNovo nome da camada:" % os.path.basename(d['file']),
            QLineEdit.Normal, d['title'])
        if not ok or not name.strip():
            return
        d['title'] = self._uniqueTitle(name.strip(), skip_key=key)
        self.layers[key].setName(d['title'])
        self._rememberGpkg(key)
        self.refreshCanvas()
        self._saveParams()

    def removeLayer(self, key):
        """Layer Order > Remover camada: take the layer off the map (the
        file on disk is not touched)."""
        title = self._title(key)
        if QMessageBox.question(self, 'Remover camada',
                "Remover a camada '%s' do mapa?\n\n"
                "O arquivo original no disco nao sera apagado." % title,
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No) != QMessageBox.Yes:
            return
        self._unloadLayer(key)
        self.refreshCanvas()
        self._saveParams()

    def unloadAllLayers(self):
        if not self.layers:
            return
        if QMessageBox.question(self, 'Descarregar Todas',
                "Remover todas as camadas do mapa?\n\n"
                "Os arquivos no disco nao serao apagados.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No) != QMessageBox.Yes:
            return
        for key in list(self.layers):
            self._unloadLayer(key)
        self.refreshCanvas()
        self._saveParams()

    def snapshot_base_name(self):
        """ (file base name, label) for a new snapshot, from the topmost
        layer actually drawn: the name of the file it came from (falls
        back to the next drawn layer with a file), and its title. """
        keys = self._visibleKeys()
        if not keys:
            return None, None
        for key in keys:
            path = self.layers[key].customProperty('prm_file', '')
            if path:
                return os.path.splitext(os.path.basename(path))[0], \
                    self._title(keys[0])
        return None, self._title(keys[0])

    def zoomToLayer(self, key):
        layer = self.layers.get(key)
        if layer is None:
            return
        extent = self.map_canvas.mapSettings().layerExtentToOutputExtent(
            layer, layer.extent())
        extent.scale(1.05)
        self.map_canvas.setExtent(extent)
        self.map_canvas.refresh()

    # ------------------------------------------------------------------
    # Computation > Batimetria -- as nodesqc's Fundo do Mar
    # ------------------------------------------------------------------
    @staticmethod
    def _bathyKeys(src):
        """(raster key, contour key) of the bathymetry of source `src`."""
        tag = BATHY_SOURCES[src]['tag']
        return 'bathy_raster_' + tag, 'bathy_contour_' + tag

    def _bathyTitle(self, src):
        d = BATHY_SOURCES[src]
        if 'layer' in d:
            return d['name']
        return LAYER_DEFS[src]['title']

    def _bathyLayerKey(self, src):
        return BATHY_SOURCES[src].get('layer', src)

    def _bathyLabel(self, src):
        return "%s (%s)" % (self._bathyTitle(src), BATHY_SOURCES[src]['field'])

    BATHY_FIELD_GUESS = ('depth', 'lamina_dagua', 'profundidade', 'water_depth', 'wd',
                         'prof', 'z', 'elev', 'elevation', 'cota')

    def _bathyCandidates(self):
        """ Point layers on the map with a numeric field: [(key, label,
        [fields])] -- imported (Import layers > GPKG) or loaded (ascii
        receivers, Load Data). Generated layers (bathymetry...) left out. """
        out = []
        for key in self.layerOrder:
            lay = self.layers.get(key)
            d = self.dynDefs.get(key, {})
            if not isinstance(lay, QgsVectorLayer) or d.get('bathy') or \
                    lay.geometryType() != QgsWkbTypes.PointGeometry:
                continue
            flds = [f.name() for f in lay.fields() if f.isNumeric() and f.name() != 'fid']
            if not flds:
                continue
            if key.startswith('gpkg_'):
                kind = 'importada'
            elif d.get('ascii'):
                kind = 'carregada, %s' % LAYER_DEFS[d['ascii']]['title']
            elif d.get('data'):
                kind = 'carregada, Load Data'
            else:
                kind = 'gerada'
            out.append((key, "%s  (%s, %d pontos)" % (self._title(key), kind,
                                                       lay.featureCount()), flds))
        return out

    def _askBathyLayer(self, title):
        """ Dialog: layer (imported or loaded) + depth field -> bathymetry
        source key (registered in BATHY_SOURCES), or None. """
        cands = self._bathyCandidates()
        if not cands:
            QMessageBox.warning(self, title,
                "Nenhuma camada de pontos com campo numerico no mapa: importe "
                "(Import layers > Input GPKG layers) ou carregue (Import layers > "
                "New ascii layers, Load Data) antes.")
            return None
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        form = QFormLayout(dlg)
        lay_box = QComboBox()
        for key, label, _f in cands:
            lay_box.addItem(label, key)
        fld_box = QComboBox()
        form.addRow("Camada:", lay_box)
        form.addRow("Profundidade (campo):", fld_box)
        last = self.noiseSettings.get('bathy_last') or {}

        def fill(_=None):
            key = lay_box.currentData()
            flds = next(f for k, _l, f in cands if k == key)
            fld_box.clear()
            fld_box.addItems(flds)
            low = [f.lower() for f in flds]
            want = last.get(self._title(key)) or next(
                (flds[low.index(g)] for g in self.BATHY_FIELD_GUESS if g in low), flds[0])
            fld_box.setCurrentIndex(max(0, fld_box.findText(want)))
        lay_box.currentIndexChanged.connect(fill)
        prev = last.get('_layer')
        i = next((k for k, c in enumerate(cands) if self._title(c[0]) == prev), None)
        if i is None:
            i = next((k for k, c in enumerate(cands) if self._receiverType(c[0])), 0)
        lay_box.setCurrentIndex(i)
        fill()
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dlg)
        bb.button(QDialogButtonBox.Ok).setText("Calcular")
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        if dlg.exec_() != QDialog.Accepted:
            return None
        key, field = lay_box.currentData(), fld_box.currentText()
        name = self._title(key)
        last = dict(last, _layer=name, **{name: field})
        self.noiseSettings['bathy_last'] = last
        tag = re.sub(r'[^A-Za-z0-9]+', '_', "%s_%s" % (name, field)).strip('_').lower()
        src = 'lyr_' + tag
        BATHY_SOURCES[src] = dict(field=field, tag=tag, name=name, layer=key)
        # a receivers layer starts from the settings kept for its type
        self.bathySettings.setdefault(src, dict(
            self.bathySettings.get(self._receiverType(key)) or BATHY_DEFAULTS))
        return src

    def _bathyPoints(self, src):
        """(x, y, z) of every point of `src` with a valid Z; (pts, skipped)."""
        field = BATHY_SOURCES[src]['field']
        points, skipped = [], 0
        for feat in self.layers[self._bathyLayerKey(src)].getFeatures():
            geom = feat.geometry()
            try:
                z = float(feat[field])
            except (TypeError, ValueError, KeyError):
                z = None
            if z is None or math.isnan(z) or geom is None or geom.isEmpty():
                skipped += 1
                continue
            pt = geom.asPoint()
            points.append((pt.x(), pt.y(), z))
        return points, skipped

    def _askBathySource(self, title, sources, prompt='Calcular a partir de:'):
        """Ask which source (of `sources`) to use; None if cancelled."""
        if len(sources) == 1:
            return sources[0]
        labels = [self._bathyLabel(s) + ('' if s in self.layers
                                         else '  -- nao carregada')
                  for s in sources]
        first = next((i for i, s in enumerate(sources) if s in self.layers), 0)
        choice, ok = QInputDialog.getItem(self, title, prompt, labels, first, False)
        return sources[labels.index(choice)] if ok else None

    def computeBathymetryToolbar(self):
        """Toolbar Batimetria: ask the source, then compute raster + curves."""
        src = self._askBathyLayer('Batimetria')
        if src:
            self.computeBathymetry(src)

    def computeBathymetry(self, src):
        """ IDW grid of the Z of source `src` (OBN receivers depth or PRM
        receivers z) -> raster + contour lines (marching squares on the
        same grid), saved in GPKG_out and added as two layers. Cell size
        and contour interval are automatic ((extent)/60 and (Z range)/10)
        unless set in the raster / contour dialogs, as in nodesqc. """
        title = 'Batimetria -- %s' % self._bathyTitle(src)
        if self._bathyLayerKey(src) not in self.layers:
            QMessageBox.warning(self, title,
                "A camada %s nao esta no mapa (Import layers)." % self._bathyTitle(src))
            return
        cfg = self.bathySettings[src]
        points, skipped = self._bathyPoints(src)
        if len(points) < 3:
            QMessageBox.warning(self, title,
                "Menos de 3 pontos com %s valido (%d)."
                % (BATHY_SOURCES[src]['field'], len(points)))
            return
        zs = [p[2] for p in points]
        zmin, zmax = min(zs), max(zs)
        if zmax <= zmin:
            QMessageBox.warning(self, title,
                "Todos os pontos tem o mesmo valor (%.2f) -- nao ha superficie "
                "para contornar." % zmin)
            return
        xmin, xmax = min(p[0] for p in points), max(p[0] for p in points)
        ymin, ymax = min(p[1] for p in points), max(p[1] for p in points)
        cell = cfg['cell_size'] or seafloor.autoCellSize(xmin, xmax, ymin, ymax)
        n_cols = max(int((xmax - xmin) / cell) + 1, 2)
        n_rows = max(int((ymax - ymin) / cell) + 1, 2)
        if n_cols * n_rows > BATHY_MAX_CELLS and cfg['cell_size']:
            # a fixed cell too small for this area: automatic, this time only
            cell = seafloor.autoCellSize(xmin, xmax, ymin, ymax)
            n_cols = max(int((xmax - xmin) / cell) + 1, 2)
            n_rows = max(int((ymax - ymin) / cell) + 1, 2)
        n_cells = n_cols * n_rows
        if n_cells > BATHY_MAX_CELLS:
            QMessageBox.warning(self, title,
                "Grade muito grande (%d x %d celulas)." % (n_cols, n_rows))
            return
        xs = [xmin + i * cell for i in range(n_cols)]
        ys = [ymin + j * cell for j in range(n_rows)]
        interval = self._contourInterval(src, zmin, zmax)

        out_dir = self._bathyDir()
        if out_dir is None:
            return
        tag = BATHY_SOURCES[src]['tag']
        raster_path = os.path.join(out_dir, 'batimetria_%s.gpkg' % tag)

        progress = QProgressDialog(title, "Cancelar", 0, n_cells, self)
        progress.setWindowTitle(title)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setLabelText("Interpolando grade (%d x %d celulas, %d pontos)..."
                              % (n_cols, n_rows, len(points)))
        progress.show()
        QApplication.processEvents()
        every = max(1, n_cells // 200)

        def on_progress(done, tot):
            if done % every == 0 or done == tot:
                progress.setValue(done)
                QApplication.processEvents()
                if progress.wasCanceled():
                    return False
            return True

        rkey, ckey = self._bathyKeys(src)
        tmp = tempfile.mkdtemp(prefix='prm_bathy_')
        raster = None
        prev = {}
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            grid = seafloor.idwGrid(points, xs, ys, progress=on_progress)
            if grid is None or progress.wasCanceled():
                return
            progress.setLabelText("Gravando raster...")
            QApplication.processEvents()
            # replace the previous result: its layers keep the files open
            for k in (rkey, ckey):
                if k in self.layers:
                    prev[k] = (self.styles.get(k), self.layerOrder.index(k),
                               self._isVisible(k))
                    self._unloadLayer(k)
            self._removeFile(raster_path)
            bin_path = os.path.join(tmp, 'batimetria.bin')
            seafloor.writeEnviGrid(bin_path, grid, xs, ys, cell,
                                   crs_wkt=QgsCoordinateReferenceSystem(
                                       self.projectCRS).toWkt())
            tmp_layer = QgsRasterLayer(bin_path, 'tmp', 'gdal')
            if tmp_layer.isValid() and seafloor.writeRasterLayerAsGpkg(
                    tmp_layer, raster_path, 'batimetria_%s' % tag):
                raster = QgsRasterLayer(raster_path, 'raster', 'gdal')
                if not raster.isValid():
                    raster = None
            del tmp_layer
        finally:
            progress.close()
            QApplication.restoreOverrideCursor()
            shutil.rmtree(tmp, ignore_errors=True)

        if raster is None:
            QMessageBox.warning(self, title,
                "Nao foi possivel gravar o raster:\n%s" % raster_path)
            return
        self._addGeneratedLayer(rkey, 'Batimetria %s (raster)' % BATHY_SOURCES[src]['name'],
                                raster, raster_path, 'raster', prev.get(rkey),
                                top=False, bathy=src, zrange=(zmin, zmax),
                                cell=cell)
        n_lines = self._contoursFromGrid(src, grid, xs, ys, zmin, zmax,
                                         interval, prev.get(ckey))
        self.refreshCanvas()
        self._saveParams()
        QMessageBox.information(self, title, "\n".join([
            "%d pontos (%d ignorados sem %s valido)"
            % (len(points), skipped, BATHY_SOURCES[src]['field']),
            "Valores: %.2f a %.2f m" % (zmin, zmax),
            "Grade: %d x %d celulas de %.1f m (IDW)" % (n_cols, n_rows, cell),
            "Raster: %s" % raster_path,
            "Curvas de nivel: %d linhas, equidistancia %.2f m"
            % (n_lines, interval)]))

    def _bathyDir(self):
        out_dir = os.path.join(self.output_dir or self.input_dir or APP_DIR,
                               BATHY_DIR)
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, 'Batimetria',
                                "Nao foi possivel criar %s:\n%s" % (out_dir, e))
            return None
        return out_dir

    @staticmethod
    def _removeFile(path):
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass

    def _contourInterval(self, src, zmin, zmax):
        """Fixed equidistance of `src`, or automatic ((range)/10); never
        more than 500 levels."""
        auto = seafloor.autoInterval(zmin, zmax)
        iv = self.bathySettings[src]['contour_interval'] or auto
        return iv if (zmax - zmin) / iv <= 500 else auto

    def _contoursFromGrid(self, src, grid, xs, ys, zmin, zmax, interval,
                          prev=None):
        """ Contour lines of `grid` every `interval`, written to GPKG_out
        and added as the contour layer of `src` (replacing the previous
        one). Returns the number of lines (0 = none / failed). """
        rkey, ckey = self._bathyKeys(src)
        if prev is None and ckey in self.layers:
            prev = (self.styles.get(ckey), self.layerOrder.index(ckey),
                    self._isVisible(ckey))
            self._unloadLayer(ckey)
        out_dir = self._bathyDir()
        if out_dir is None:
            return 0
        path = os.path.join(out_dir, 'batimetria_%s_contour.gpkg'
                            % BATHY_SOURCES[src]['tag'])
        self._removeFile(path)
        mem = QgsVectorLayer("LineString?crs=%s" % self.projectCRS, 'curvas', 'memory')
        mem.dataProvider().addAttributes([QgsField('level', QVariant.Double)])
        mem.updateFields()
        feats = []
        for level in seafloor.levels(zmin, zmax, interval):
            for chain in seafloor.chainSegments(
                    seafloor.marchingSquares(grid, xs, ys, level)):
                if len(chain) < 2:
                    continue
                f = QgsFeature(mem.fields())
                f.setGeometry(QgsGeometry.fromPolylineXY(
                    [QgsPointXY(x, y) for x, y in chain]))
                f.setAttribute('level', level)
                feats.append(f)
        if not feats:
            return 0
        mem.dataProvider().addFeatures(feats)
        opts = QgsVectorFileWriter.SaveVectorOptions()
        opts.driverName = 'GPKG'
        opts.layerName = 'curvas_nivel'
        res = QgsVectorFileWriter.writeAsVectorFormatV3(
            mem, path, self.project.transformContext(), opts)
        if res[0] != QgsVectorFileWriter.NoError:
            return 0
        layer = QgsVectorLayer(path, 'curvas', 'ogr')
        if not layer.isValid():
            return 0
        self._addGeneratedLayer(ckey, 'Batimetria %s (curvas)' % BATHY_SOURCES[src]['name'],
                                layer, path, 'line', prev, top=True, bathy=src,
                                zrange=(zmin, zmax), interval=interval)
        return len(feats)

    # -- contour lines straight from the raster (toolbar Curvas de nivel)
    def contoursToolbar(self):
        """Toolbar Curvas de nivel: pick a computed bathymetry raster, set
        interval / colors, and (re)calculate its contour lines."""
        srcs = [s for s in BATHY_SOURCES if self._bathyKeys(s)[0] in self.layers]
        if not srcs:
            QMessageBox.information(self, 'Curvas de nivel',
                "Nenhum raster de batimetria no mapa -- calcule antes com o "
                "botao Batimetria (ou Computation > Batimetria).")
            return
        src = self._askBathySource('Curvas de nivel', srcs, 'Raster:')
        if src:
            self.editContours(src)

    def recomputeContours(self, src):
        """Contour lines from the raster of `src` (no new IDW): the raster
        is read through its provider, downsampled if very large."""
        rkey, ckey = self._bathyKeys(src)
        raster = self.layers.get(rkey)
        if raster is None:
            return
        zmin, zmax = self.dynDefs[rkey]['zrange']
        prov = raster.dataProvider()
        ext = raster.extent()
        w, h = seafloor.downsampledDims(raster.width(), raster.height(),
                                        BATHY_MAX_CELLS)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            block = prov.block(1, ext, w, h)
            dx, dy = ext.width() / w, ext.height() / h
            xs = [ext.xMinimum() + (i + 0.5) * dx for i in range(w)]
            ys = [ext.yMinimum() + (j + 0.5) * dy for j in range(h)]
            grid = [[None if block.isNoData(h - 1 - j, i)
                     else block.value(h - 1 - j, i) for i in range(w)]
                    for j in range(h)]
            interval = self._contourInterval(src, zmin, zmax)
            n = self._contoursFromGrid(src, grid, xs, ys, zmin, zmax, interval)
        finally:
            QApplication.restoreOverrideCursor()
        self.refreshCanvas()
        self._saveParams()
        self.statusbar.showMessage(
            "Curvas de nivel %s: %d linhas, equidistancia %.2f m"
            % (BATHY_SOURCES[src]['name'], n, interval), 8000)
        if not n:
            QMessageBox.warning(self, 'Curvas de nivel',
                "Nenhuma curva gerada -- tente uma equidistancia menor.")

    def editContours(self, src):
        """ Dialog: equidistance (automatic or fixed), color (one color or
        following the raster color scale), width and labels of the contour
        lines of `src`; OK (re)calculates them from the raster. """
        rkey, ckey = self._bathyKeys(src)
        if rkey not in self.layers:
            return
        cfg = self.bathySettings[src]
        zmin, zmax = self.dynDefs[rkey]['zrange']
        st = self.styles.get(ckey) or dict(color=QColor(BATHY_CONTOUR_COLOR),
                                           width=0.4)
        dlg = QDialog(self)
        dlg.setWindowTitle("Curvas de nivel -- Batimetria %s"
                           % BATHY_SOURCES[src]['name'])
        form = QFormLayout(dlg)
        form.addRow(QLabel("Valores do raster: %.2f a %.2f m" % (zmin, zmax)))

        auto_iv = QCheckBox("Automatica (%.2f m)" % seafloor.autoInterval(zmin, zmax))
        auto_iv.setChecked(not cfg['contour_interval'])
        iv = QDoubleSpinBox()
        iv.setRange(0.01, 1.0e5)
        iv.setDecimals(2)
        iv.setSuffix(" m")
        iv.setValue(cfg['contour_interval'] or seafloor.autoInterval(zmin, zmax))
        iv.setEnabled(not auto_iv.isChecked())
        auto_iv.toggled.connect(lambda on: iv.setEnabled(not on))
        form.addRow("Equidistancia:", auto_iv)
        form.addRow("", iv)

        color = [QColor(st['color'])]
        color_btn = QPushButton()

        def paint():
            color_btn.setStyleSheet("background-color: %s;" % color[0].name())

        def pick():
            c = QColorDialog.getColor(color[0], dlg)
            if c.isValid():
                color[0] = c
                paint()
        paint()
        color_btn.clicked.connect(pick)
        ramp_chk = QCheckBox("Colorir pela escala de cores do raster")
        ramp_chk.setChecked(bool(cfg['contour_ramp']))
        color_btn.setEnabled(not ramp_chk.isChecked())
        ramp_chk.toggled.connect(lambda on: color_btn.setEnabled(not on))
        form.addRow("Cor:", color_btn)
        form.addRow("", ramp_chk)
        width = QDoubleSpinBox()
        width.setRange(0.1, 10.0)
        width.setSingleStep(0.1)
        width.setDecimals(1)
        width.setSuffix(" mm")
        width.setValue(float(st.get('width', 0.4)))
        form.addRow("Largura:", width)
        labels = QCheckBox("Mostrar o valor nas curvas")
        labels.setChecked(bool(cfg['contour_labels']))
        form.addRow("Rotulos:", labels)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dlg)
        buttons.button(QDialogButtonBox.Ok).setText("Calcular")
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)
        if dlg.exec_() != QDialog.Accepted:
            return
        cfg['contour_interval'] = None if auto_iv.isChecked() else iv.value()
        cfg['contour_ramp'] = ramp_chk.isChecked()
        cfg['contour_labels'] = labels.isChecked()
        new_style = dict(self.styles.get(ckey) or dict(
            size=2.0, opacity=1.0, shape='circle', fill=False))
        new_style.update(color=color[0], width=width.value())
        if ckey in self.layers:
            self.styles[ckey] = new_style
        self._pendingStyle[ckey] = new_style
        self.recomputeContours(src)

    def _styleContours(self, key):
        """Renderer of a bathymetry contour layer: one color, or each level
        colored by the raster scale; optional value labels."""
        layer, d, st = self.layers[key], self.dynDefs[key], self.styles[key]
        cfg = self.bathySettings[d['bathy']]
        width = str(st.get('width', 0.4))
        if cfg['contour_ramp']:
            stops = self._rasterStops(d['bathy'], *d['zrange'])
            cats = []
            for lv in sorted({f['level'] for f in layer.getFeatures()}):
                sym = QgsLineSymbol.createSimple({
                    'color': '%d,%d,%d' % seafloor.colorAtValue(stops, lv),
                    'width': width})
                cats.append(QgsRendererCategory(lv, sym, "%g" % lv))
            layer.setRenderer(QgsCategorizedSymbolRenderer('level', cats))
        else:
            layer.setRenderer(QgsSingleSymbolRenderer(self._layerSymbol(key)))
        layer.setOpacity(st['opacity'])
        if cfg['contour_labels']:
            pal = QgsPalLayerSettings()
            pal.fieldName = 'level'
            pal.placement = QgsPalLayerSettings.Line
            fmt = QgsTextFormat()
            fmt.setSize(8)
            fmt.setColor(QColor(st['color']) if not cfg['contour_ramp']
                         else QColor(30, 30, 30))
            buf = QgsTextBufferSettings()
            buf.setEnabled(True)
            buf.setSize(0.8)
            fmt.setBuffer(buf)
            pal.setFormat(fmt)
            layer.setLabeling(QgsVectorLayerSimpleLabeling(pal))
            layer.setLabelsEnabled(True)
        else:
            layer.setLabelsEnabled(False)
        layer.triggerRepaint()

    # -- raster color scale / intervals
    def _rasterStops(self, src, zmin, zmax):
        cfg = self.bathySettings[src]
        lo = cfg['vmin'] if cfg['vmin'] is not None else zmin
        hi = cfg['vmax'] if cfg['vmax'] is not None else zmax
        if hi <= lo:
            lo, hi = zmin, zmax
        palette = seafloor.PALETTES.get(cfg['palette'], seafloor.DEFAULT_PALETTE)
        return seafloor.colorStops(lo, hi, palette, cfg['invert'],
                                   cfg['color_interval'])

    def _applyRasterRenderer(self, key):
        layer, d = self.layers[key], self.dynDefs[key]
        ramp = QgsColorRampShader()
        if d.get('beam'):
            stops = seafloor.colorStops(d['zrange'][0], d['zrange'][1],
                                        seafloor.PALETTES[NOISE_BEAM_PALETTE],
                                        False, None)
            ramp.setColorRampType(QgsColorRampShader.Interpolated)
            fmt = "%.0f dB"
        else:
            cfg = self.bathySettings[d['bathy']]
            stops = self._rasterStops(d['bathy'], *d['zrange'])
            ramp.setColorRampType(QgsColorRampShader.Discrete if cfg['discrete']
                                  else QgsColorRampShader.Interpolated)
            fmt = "%.1f"
        d['stops'] = stops
        ramp.setColorRampItemList([
            QgsColorRampShader.ColorRampItem(lv, QColor(*rgb), fmt % lv)
            for lv, rgb in stops])
        shader = QgsRasterShader()
        shader.setRasterShaderFunction(ramp)
        renderer = QgsSingleBandPseudoColorRenderer(layer.dataProvider(), 1, shader)
        renderer.setOpacity(self.styles[key]['opacity'])
        layer.setRenderer(renderer)
        layer.triggerRepaint()

    def editRasterColors(self, src):
        """ Dialog: palette, invert, value range (automatic or fixed),
        color interval (a color stop every N m), discrete classes and
        opacity of the bathymetry raster of `src`, previewed live; and the
        grid cell size (changing it recalculates the bathymetry). """
        rkey, ckey = self._bathyKeys(src)
        if rkey not in self.layers:
            return
        cfg = self.bathySettings[src]
        original = dict(cfg)
        orig_opacity = self.styles[rkey]['opacity']
        d = self.dynDefs[rkey]
        zmin, zmax = d['zrange']

        dlg = QDialog(self)
        dlg.setWindowTitle("Escala de cores -- Batimetria %s (raster)"
                           % BATHY_SOURCES[src]['name'])
        form = QFormLayout(dlg)
        form.addRow(QLabel("Valores do raster: %.2f a %.2f m" % (zmin, zmax)))
        pal = QComboBox()
        pal.setIconSize(QSize(60, 14))
        for name, colors in seafloor.PALETTES.items():
            stops = seafloor.colorStops(0.0, 1.0, colors, False, 0.1)
            pal.addItem(QIcon(self._rampPixmap(stops, 60, 14, horizontal=True)),
                        name)
        pal.setCurrentIndex(max(0, pal.findText(cfg['palette'])))
        form.addRow("Paleta:", pal)
        inv = QCheckBox("Inverter (raso <-> fundo)")
        inv.setChecked(bool(cfg['invert']))
        form.addRow("", inv)

        auto_rng = QCheckBox("Automatica (min / max do raster)")
        auto_rng.setChecked(cfg['vmin'] is None and cfg['vmax'] is None)
        vmin, vmax = QDoubleSpinBox(), QDoubleSpinBox()
        for sb, val in ((vmin, cfg['vmin'] if cfg['vmin'] is not None else zmin),
                        (vmax, cfg['vmax'] if cfg['vmax'] is not None else zmax)):
            sb.setRange(-1.0e6, 1.0e6)
            sb.setDecimals(2)
            sb.setSuffix(" m")
            sb.setValue(val)
        rng_row = QHBoxLayout()
        rng_row.addWidget(QLabel("de"))
        rng_row.addWidget(vmin)
        rng_row.addWidget(QLabel("a"))
        rng_row.addWidget(vmax)
        form.addRow("Intervalo de valores:", auto_rng)
        form.addRow("", rng_row)

        step = QDoubleSpinBox()
        step.setRange(0.0, 1.0e5)
        step.setDecimals(2)
        step.setSuffix(" m")
        step.setSpecialValueText("Automatico (min / meio / max)")
        step.setValue(cfg['color_interval'] or 0.0)
        form.addRow("Cor a cada:", step)
        discrete = QCheckBox("Classes (cores em faixas, sem degrade)")
        discrete.setChecked(bool(cfg['discrete']))
        form.addRow("", discrete)

        opac_row = QHBoxLayout()
        opac = QSlider(Qt.Horizontal)
        opac.setRange(0, 100)
        opac.setValue(int(round(orig_opacity * 100)))
        opac_lbl = QLabel("%d%%" % opac.value())
        opac_row.addWidget(opac, 1)
        opac_row.addWidget(opac_lbl)
        form.addRow("Opacidade:", opac_row)

        auto_cell = QCheckBox("Automatica ((extensao da area)/60)")
        auto_cell.setChecked(not cfg['cell_size'])
        cell = QDoubleSpinBox()
        cell.setRange(0.1, 1.0e5)
        cell.setDecimals(1)
        cell.setSuffix(" m")
        cell.setValue(cfg['cell_size'] or d.get('cell') or 10.0)
        cell.setEnabled(not auto_cell.isChecked())
        auto_cell.toggled.connect(lambda on: cell.setEnabled(not on))
        form.addRow("Celula da grade:", auto_cell)
        form.addRow("", cell)
        form.addRow(QLabel("<i>Mudar a celula recalcula a batimetria (IDW).</i>"))

        def preview(*_):
            vmin.setEnabled(not auto_rng.isChecked())
            vmax.setEnabled(not auto_rng.isChecked())
            cfg['palette'] = pal.currentText()
            cfg['invert'] = inv.isChecked()
            fixed = not auto_rng.isChecked()
            cfg['vmin'] = vmin.value() if fixed else None
            cfg['vmax'] = vmax.value() if fixed else None
            cfg['color_interval'] = step.value() or None
            cfg['discrete'] = discrete.isChecked()
            self.styles[rkey]['opacity'] = opac.value() / 100.0
            opac_lbl.setText("%d%%" % opac.value())
            self._applyRasterRenderer(rkey)
            if ckey in self.layers and cfg['contour_ramp']:
                self._styleContours(ckey)
            self._updateLayerOrderPanel()
            self._updateLegend()
        for w, sig in ((pal, 'currentIndexChanged'), (inv, 'toggled'),
                       (auto_rng, 'toggled'), (vmin, 'valueChanged'),
                       (vmax, 'valueChanged'), (step, 'valueChanged'),
                       (discrete, 'toggled'), (opac, 'valueChanged')):
            getattr(w, sig).connect(preview)
        preview()

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dlg)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)
        if dlg.exec_() != QDialog.Accepted:
            cfg.clear()
            cfg.update(original)
            self.styles[rkey]['opacity'] = orig_opacity
            preview_off = True
        else:
            preview_off = False
            new_cell = None if auto_cell.isChecked() else cell.value()
            if new_cell != cfg['cell_size']:
                cfg['cell_size'] = new_cell
                self._saveParams()
                self.computeBathymetry(src)
                return
        if preview_off:
            self._applyRasterRenderer(rkey)
            if ckey in self.layers:
                self._styleContours(ckey)
            self._updateLayerOrderPanel()
            self._updateLegend()
        self._saveParams()

    # ------------------------------------------------------------------
    # Modelagem de Ruido / Computation > Direcao do ruido
    # ------------------------------------------------------------------
    def _noiseDir(self):
        d = os.path.join(self.output_dir or self.input_dir or APP_DIR, NOISE_DIR)
        try:
            os.makedirs(d, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, 'Ruido', "Nao foi possivel criar %s:\n%s"
                                % (d, e))
            return None
        return d

    def _vsgRootFor(self, path):
        """ Folder of the VSG sets of a noise file: VSG beside the recorded
        data it came from (DATA/LINHAS/x.cseis -> DATA/VSG, OBN/DATA/x.cseis
        -> OBN/DATA/VSG); modeled noise (under a NOISE folder, of this
        project or another: OBN/NOISE/MICROSSISMO/x -> OBN/NOISE/VSG) -> that
        NOISE/VSG. """
        noise_dir = os.path.abspath(os.path.join(
            self.output_dir or self.input_dir or APP_DIR, NOISE_DIR))
        if not path:
            return os.path.join(noise_dir, VSG_DIR)
        path = (self._noisePaths(path) or [path])[0]     # several files: the first
        d = os.path.dirname(os.path.abspath(path))
        up = d                       # modeled noise of any project: <its NOISE>/VSG
        while os.path.dirname(up) != up:
            if os.path.basename(up).upper() == NOISE_DIR.upper():
                return os.path.join(up, VSG_DIR)
            up = os.path.dirname(up)
        if tomo.isDated(d):                      # LINHAS/<data> -> LINHAS
            d = os.path.dirname(d)
        if os.path.basename(d).upper() in (noise.LINES_DIR, noise.RAW_DIR):
            d = os.path.dirname(d)
        return os.path.join(d, VSG_DIR)

    def _vsgRoots(self):
        """ Every folder that may hold VSG sets: the last used / computed,
        DATA (PRM, OBN) /VSG and NOISE/VSG -- existing ones, no repeats. """
        cfg = self.noiseSettings
        noise_root = os.path.join(self.output_dir or self.input_dir or APP_DIR,
                                  NOISE_DIR, VSG_DIR)
        cand = [cfg.get('vsg_root_last'), os.path.join(self._dataDir('prm'), VSG_DIR),
                os.path.join(self._dataDir('obn'), VSG_DIR), noise_root]
        out = []
        for c in cand:
            if c and os.path.isdir(c) and os.path.abspath(c) not in out:
                out.append(os.path.abspath(c))
        return out

    @staticmethod
    def _noisePaths(text):
        """File names of the noise file field (several separated by ';')."""
        return [p.strip() for p in (text or '').split(';') if p.strip()]

    def _noiseFilesLabel(self, text):
        paths = self._noisePaths(text)
        if len(paths) == 1:
            return os.path.basename(paths[0])
        return "%d arquivos (%s ...)" % (len(paths), os.path.basename(paths[0]))

    def _pickNoiseFiles(self, parent, edit):
        """File dialog for the noise: one .cseis/.npz or several .cseis
        (e.g. one per OBN); fills `edit` ('; '-separated). True if chosen."""
        cur = self._noisePaths(edit.text())
        start = os.path.dirname(cur[0]) if cur else (self._noiseDir() or self.input_dir)
        paths, _ = QFileDialog.getOpenFileNames(
            parent, 'Arquivo(s) de ruido (.cseis: um ou varios, ex. um por OBN)',
            start, NOISE_FILTER, options=QFileDialog.DontUseNativeDialog)
        if not paths:
            return False
        edit.setText('; '.join(paths))
        edit.editingFinished.emit()      # the file list of _noiseFileChooser follows
        return True

    def _noiseCatalog(self):
        """ Noise files of the Work Directory (NOISE/FONTE, NOISE/MICROSSISMO
        and old ones loose in NOISE): [dict(path, kind, time, label)],
        newest first. kind from the .json beside the file ('other' if there
        is none); read once per file (cached by modification time). """
        wd = self.output_dir or self.input_dir or APP_DIR
        base = os.path.join(wd, NOISE_DIR)
        data_dir = os.path.join(wd, DATA_DIR)
        cache = getattr(self, '_noiseCatCache', None)
        if cache is None:
            cache = self._noiseCatCache = {}
        out = []
        data_dirs = self._dataDirs(data_dir)
        for d in [os.path.join(base, FONTE_DIR), os.path.join(base, MICRO_DIR),
                  base] + data_dirs:
            try:
                names = os.listdir(d)
            except OSError:
                continue
            for name in names:
                if not name.lower().endswith(('.cseis', '.npz')):
                    continue
                path = os.path.join(d, name)
                try:
                    mtime = os.path.getmtime(path)
                except OSError:
                    continue
                hit = cache.get(path)
                if hit is None or hit['mtime'] != mtime:
                    if d in data_dirs:
                        hit = dict(self._dataFileInfo(path), path=path,
                                   mtime=mtime)
                    else:
                        hit = dict(self._noiseFileInfo(path), path=path,
                                   mtime=mtime)
                    cache[path] = hit
                out.append(hit)
        out.sort(key=lambda e: -e['time'])
        return out

    @staticmethod
    def _dataFileInfo(path):
        """ kind 'data', time and label of a recorded file in DATA --
        e.g. '13/12 14:22   DADO   L1281.cseis: 23 tracos, 24000 s a 10 Hz'
        (headers only). """
        t = os.path.getmtime(path)
        txt = os.path.basename(path)
        if path.lower().endswith('.cseis'):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    tr, fs, _ = noise.readCseis(path, mmap=True, headers=False)
                txt += ": %d tracos, %.0f s a %g Hz" % (
                    tr.shape[0], tr.shape[1] / fs, fs)
            except Exception:
                pass
        label = "%s   DADO   %s" % (
            datetime.datetime.fromtimestamp(t).strftime('%d/%m %H:%M'), txt)
        return dict(kind='data', time=t, label=label)

    @staticmethod
    def _noiseFileInfo(path):
        """ kind, time and a readable label of a noise file, from its .json
        (modelled) -- e.g. '12/12 13:22  PRM  Tp 12 s, Hs 3/2 m, 150 graus'. """
        meta = {}
        side = os.path.splitext(path)[0] + '.json'
        if os.path.isfile(side):
            try:
                with open(side) as fh:
                    meta = json.load(fh)
            except (OSError, ValueError):
                meta = {}
        kind = meta.get('kind')
        if kind not in dict(NOISE_FILE_KINDS):
            kind = 'other'
        try:
            t = datetime.datetime.strptime(meta.get('created', ''), '%Y%m%d_%H%M%S')
        except ValueError:
            t = datetime.datetime.fromtimestamp(os.path.getmtime(path))
        rec = {'prm_receivers': 'PRM', 'obn_receivers': 'OBN'}.get(
            meta.get('receivers'), '')
        if not rec and meta:            # older .json: from the file name
            rec = 'PRM' if '_prm_' in os.path.basename(path) else 'OBN'
        bits = []
        if kind == 'microseism':
            bits.append("Tp %g s, Hs %g/%g m, %g graus, %g-%g Hz" % (
                meta.get('tp', 0), meta.get('hs1', 0), meta.get('hs2', 0),
                meta.get('angle', 0), meta.get('fmin', 0), meta.get('fmax', 0)))
        elif kind != 'other':
            src = meta.get('source') or [0, 0, 0]
            bits.append("fonte X %.0f Y %.0f prof. %.0f m, %g-%g Hz" % (
                src[0], src[1], src[2] if len(src) > 2 else 0,
                meta.get('fmin', 0), meta.get('fmax', 0)))
        if meta.get('duration'):
            bits.append("%.0f s" % meta['duration'])
        label = "%s   %s   %s" % (t.strftime('%d/%m %H:%M'), rec or '-',
                                  ", ".join(bits) or os.path.basename(path))
        return dict(kind=kind, time=t.timestamp(), label=label)

    @staticmethod
    def _parseLines(text):
        """ '1281, 1301 1400-1410' -> [1281, 1301, 1400, ..., 1410];
        empty -> []. ValueError on anything else. """
        out = []
        for tok in text.replace(';', ',').replace(',', ' ').split():
            a, sep, b = tok.partition('-')
            try:
                if sep:
                    a, b = int(a), int(b)
                    if b < a or b - a > 10000:
                        raise ValueError
                    out.extend(range(a, b + 1))
                else:
                    out.append(int(a))
            except ValueError:
                raise ValueError("'%s' nao e uma linha (use 1281, 1301 ou "
                                 "1281-1301)" % tok)
        return sorted(set(out))

    # ---- Apagar ruidos e derivados (VSG e PLOT) ---------------------------
    @staticmethod
    def _pathSize(p):
        if os.path.isdir(p):
            tot = 0
            for root, _, names in os.walk(p):
                for n in names:
                    try:
                        tot += os.path.getsize(os.path.join(root, n))
                    except OSError:
                        pass
            return tot
        try:
            return os.path.getsize(p)
        except OSError:
            return 0

    def _noiseDerived(self, path):
        """ What belongs to one noise file: dict(noise=[file, .json],
        vsg=[NOISE/VSG/<nome>, <nome>_e_outros], plot=[NOISE/PLOT/<nome>_*]).
        Only existing paths. """
        base = os.path.join(self.output_dir or self.input_dir or APP_DIR, NOISE_DIR)
        stem = os.path.splitext(os.path.basename(path))[0]
        side = os.path.splitext(path)[0] + '.json'
        out = dict(noise=[p for p in (path, side) if os.path.exists(p)],
                   vsg=[], plot=[])
        for root in sorted({os.path.join(base, VSG_DIR), self._vsgRootFor(path)}):
            for name in (stem, stem + '_e_outros'):
                d = os.path.join(root, name)
                if os.path.isdir(d):
                    out['vsg'].append(d)
        pdir = os.path.join(base, 'PLOT')
        try:
            names = sorted(os.listdir(pdir))
        except OSError:
            names = []
        out['plot'] = [os.path.join(pdir, n) for n in names
                       if n.startswith(stem + '_')
                       and os.path.isfile(os.path.join(pdir, n))]
        return out

    def _noiseOrphans(self, cat):
        """ VSG folders and PLOT files whose noise no longer exists. """
        base = os.path.join(self.output_dir or self.input_dir or APP_DIR, NOISE_DIR)
        stems = [os.path.splitext(os.path.basename(e['path']))[0] for e in cat]
        out = dict(noise=[], vsg=[], plot=[])
        for vdir in self._vsgRoots():
            for n in sorted(os.listdir(vdir)):
                key = n[:-len('_e_outros')] if n.endswith('_e_outros') else n
                if os.path.isdir(os.path.join(vdir, n)) and key not in stems:
                    out['vsg'].append(os.path.join(vdir, n))
        pdir = os.path.join(base, 'PLOT')
        for n in sorted(os.listdir(pdir)) if os.path.isdir(pdir) else []:
            if os.path.isfile(os.path.join(pdir, n)) and \
                    not any(n.startswith(s + '_') for s in stems):
                out['plot'].append(os.path.join(pdir, n))
        return out

    def deleteNoiseFiles(self):
        """ Dialog: list of the noise files (NOISE/FONTE, NOISE/MICROSSISMO)
        with what was made from them (VSGs in NOISE/VSG/<nome>, .cseis of the
        plots in NOISE/PLOT/<nome>_*); deletes the checked ones after a
        confirmation. Optionally keeps the noise and deletes only the
        derived files. """
        cat = self._noiseCatalog()
        kinds = dict(NOISE_FILE_KINDS)
        entries = []
        for e in cat:
            if e['kind'] == 'data':
                continue            # recorded data (DATA) is never deleted here
            entries.append(dict(label="%s   [%s]   %s" % (
                os.path.basename(e['path']), kinds.get(e['kind'], e['kind']),
                e['label']), groups=self._noiseDerived(e['path'])))
        orph = self._noiseOrphans(cat)
        if orph['vsg'] or orph['plot']:
            entries.append(dict(label="(orfaos: VSG/PLOT cujo ruido ja foi apagado)",
                                groups=orph))
        if not entries:
            QMessageBox.information(self, 'Apagar ruidos',
                                    "Nenhum arquivo de ruido em %s." % self._noiseDir())
            return

        def mb(n):
            return "%.1f MB" % (n / 1048576.0)

        dlg = QDialog(self)
        dlg.setWindowTitle('Apagar ruidos e derivados (VSG, PLOT)')
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel(
            "Marque os ruidos a apagar. Junto vao os VSGs (NOISE/VSG/&lt;nome&gt;) "
            "e os .cseis dos plots (NOISE/PLOT/&lt;nome&gt;_*) feitos a partir deles."))
        lst = QListWidget()
        lst.setMinimumWidth(900)
        lst.setMinimumHeight(320)
        for ent in entries:
            g = ent['groups']
            ent['size'] = {k: sum(self._pathSize(p) for p in v) for k, v in g.items()}
            nv = sum(len(glob.glob(os.path.join(d, 'VSG_L*.cseis'))) for d in g['vsg'])
            it = QListWidgetItem("%s\n      ruido %s   |   VSG: %d linha(s), %s   |   "
                                 "PLOT: %d arquivo(s), %s" % (
                ent['label'], mb(ent['size']['noise']), nv, mb(ent['size']['vsg']),
                len(g['plot']), mb(ent['size']['plot'])))
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Unchecked)
            it.setToolTip("\n".join(sum(g.values(), [])))
            lst.addItem(it)
        lay.addWidget(lst)
        only = QCheckBox("Manter o ruido: apagar so os derivados (VSG e PLOT)")
        lay.addWidget(only)
        total = QLabel()
        lay.addWidget(total)

        def selected():
            return [entries[i] for i in range(lst.count())
                    if lst.item(i).checkState() == Qt.Checked]

        def groups_of(ent):
            keys = ('vsg', 'plot') if only.isChecked() else ('noise', 'vsg', 'plot')
            return [(k, p) for k in keys for p in ent['groups'][k]]

        def update(*_):
            sel = selected()
            n = sum(len(groups_of(e)) for e in sel)
            sz = sum(ent['size'][k] for ent in sel for k in
                     (('vsg', 'plot') if only.isChecked() else ('noise', 'vsg', 'plot')))
            total.setText("Selecionado: %d ruido(s), %d item(ns), %s" % (len(sel), n, mb(sz)))
            btn_del.setEnabled(n > 0)

        bb = QDialogButtonBox(QDialogButtonBox.Close)
        btn_all = bb.addButton("Marcar todos", QDialogButtonBox.ActionRole)
        btn_none = bb.addButton("Desmarcar", QDialogButtonBox.ActionRole)
        btn_del = bb.addButton("Apagar selecionados", QDialogButtonBox.DestructiveRole)
        lay.addWidget(bb)

        def check_all(state):
            for i in range(lst.count()):
                lst.item(i).setCheckState(state)
        btn_all.clicked.connect(lambda: check_all(Qt.Checked))
        btn_none.clicked.connect(lambda: check_all(Qt.Unchecked))
        bb.rejected.connect(dlg.reject)
        lst.itemChanged.connect(update)
        only.toggled.connect(update)

        def do_delete():
            items = [p for ent in selected() for _, p in groups_of(ent)]
            if not items:
                return
            sz = sum(self._pathSize(p) for p in items)
            shown = "\n".join(os.path.basename(p) + ('/' if os.path.isdir(p) else '')
                              for p in items[:25])
            if len(items) > 25:
                shown += "\n... e mais %d" % (len(items) - 25)
            if QMessageBox.question(
                    dlg, 'Apagar', "Apagar definitivamente %d item(ns) (%s)?\n\n%s"
                    % (len(items), mb(sz), shown),
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            # the VSG window keeps its files open (memmap): close it first
            idx = self._vsgIndex
            if idx is not None and any(os.path.abspath(idx.dir) == os.path.abspath(p)
                                       for p in items):
                if self._vsgWin is not None:
                    self._vsgWin.close()
                self._vsgIndex = None
                for key in ('vsg_sources', 'vsg_receivers', 'vsg_master'):
                    if key in self.layers:
                        self._unloadLayer(key)
            errors = []
            for p in items:
                try:
                    if os.path.isdir(p):
                        shutil.rmtree(p)
                    elif os.path.exists(p):
                        os.remove(p)
                except OSError as e:
                    errors.append("%s: %s" % (p, e))
                self._noiseCatCache.pop(p, None)
            if errors:
                QMessageBox.warning(dlg, 'Apagar', "Nao foi possivel apagar:\n"
                                    + "\n".join(errors[:20]))
            self.statusBar().showMessage(
                "Apagados %d item(ns), %s" % (len(items) - len(errors), mb(sz)), 8000)
            dlg.accept()
        btn_del.clicked.connect(do_delete)
        update()
        if dlg.exec_() == QDialog.Accepted:
            self.deleteNoiseFiles()         # reopen with the updated list

    def _noiseFileChooser(self, form, file_edit, browse=None, whole_folder=False):
        """ Rows 'Tipo de ruido' and 'Arquivo(s)' of a noise dialog: a list
        with a check box per file of the chosen kind (newest first); the
        checked ones go to `file_edit` ('; '-separated, kept hidden: it is
        what the dialog reads) and its editingFinished is emitted (the
        dialogs that load on the fly listen to it). `browse` ('...') goes
        beside the list and still picks any file(s): those not in the list
        are added to it, checked. whole_folder (VSG): for recorded data the
        list is hidden and every file of the folder is taken (the dialog
        then chooses the line). Returns (kind combo, list). """
        cfg = self.noiseSettings
        cat = self._noiseCatalog()
        kind_of = {e['path']: e['kind'] for e in cat}
        kind_box = QComboBox()
        counts = {}
        for e in cat:
            counts[e['kind']] = counts.get(e['kind'], 0) + 1
        # recorded data: the folder(s) the files are in (PRM/DATA/LINHAS), not "DATA"
        ddirs = sorted({os.path.dirname(e['path']) for e in cat if e['kind'] == 'data'})
        short = ['/'.join(os.path.normpath(d).split(os.sep)[-3:]) for d in ddirs]
        dlabel = 'Dados gravados'          # the folder: row Pasta below
        for k, label in NOISE_FILE_KINDS:
            if counts.get(k) or k != 'other':
                if k == 'data':
                    label = dlabel
                kind_box.addItem("%s (%d)" % (label, counts.get(k, 0)), k)
                if k == 'data' and ddirs:
                    kind_box.setItemData(kind_box.count() - 1, "\n".join(ddirs),
                                         Qt.ToolTipRole)
        form.addRow("Tipo de ruido:", kind_box)
        # recorded data: one folder at a time (DATA folders of the project,
        # folders used before, or any other picked with Escolher...)
        dir_box = QComboBox()
        dir_box.setMinimumContentsLength(40)
        dir_pick = QPushButton("Escolher...")
        dir_pick.setToolTip("Outra pasta de dados (ex.: OBN/DATA/LINHAS de outro projeto)")
        dir_w = QWidget()
        dl = QHBoxLayout(dir_w)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.addWidget(dir_box, 1)
        dl.addWidget(dir_pick)
        form.addRow("Pasta:", dir_w)
        dir_label = form.labelForField(dir_w)
        lst = QListWidget()
        lst.setMinimumWidth(520)
        lst.setMaximumHeight(150)
        lst.setToolTip("Marque um ou varios arquivos (ex.: varios cabos de LINHAS)")
        box = QWidget()
        hl = QHBoxLayout(box)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.addWidget(lst, 1)
        side = QVBoxLayout()
        if browse is not None:
            browse.setText("Outro(s)...")
            browse.setToolTip("Escolher arquivo(s) fora da lista")
            side.addWidget(browse)
        all_btn, none_btn = QPushButton("Todos"), QPushButton("Nenhum")
        side.addWidget(all_btn)
        side.addWidget(none_btn)
        side.addStretch(1)
        hl.addLayout(side)
        file_edit.setParent(box)
        file_edit.hide()
        form.addRow("Arquivo(s):", box)
        box_label = form.labelForField(box)
        state = dict(busy=False)
        disk = {}                       # folder -> [(path, label)] of a folder off the catalog

        def short_dir(d):
            return '/'.join(os.path.normpath(d).split(os.sep)[-3:])

        def add_dir(d, select=False):
            d = os.path.abspath(d)
            i = dir_box.findData(d)
            if i < 0:
                dir_box.addItem(short_dir(d), d)
                i = dir_box.count() - 1
                dir_box.setItemData(i, d, Qt.ToolTipRole)
            if select:
                dir_box.blockSignals(True)
                dir_box.setCurrentIndex(i)
                dir_box.blockSignals(False)

        def data_rows(d):
            """ files of folder d: the catalog ones, else the .cseis on disk """
            rows = [e for e in cat if e['kind'] == 'data' and os.path.dirname(e['path']) == d]
            if rows:
                return [(e['path'], e['label']) for e in rows]
            if d not in disk:
                out = []
                for q in glob.glob(os.path.join(d, '*.cseis')):
                    try:
                        out.append((q, self._dataFileInfo(q)))
                    except OSError:
                        pass
                out.sort(key=lambda r: -r[1]['time'])
                disk[d] = [(q, i['label']) for q, i in out]
            return disk[d]

        def remember(d):
            lst_d = [d] + [x for x in (cfg.get('data_dirs') or []) if x != d]
            cfg['data_dirs'] = lst_d[:8]
            cfg['data_dir_pick'] = d

        def current_rows():
            if kind_box.currentData() == 'data' and dir_box.count():
                return [q for q, _ in data_rows(dir_box.currentData())]
            return [e['path'] for e in cat if e['kind'] == kind_box.currentData()]

        for d in ddirs + [x for x in (cfg.get('data_dirs') or []) if os.path.isdir(x)]:
            add_dir(d)

        def checked():
            return [lst.item(r).data(Qt.UserRole) for r in range(lst.count())
                    if lst.item(r).flags() & Qt.ItemIsUserCheckable
                    and lst.item(r).checkState() == Qt.Checked]

        def fill(paths):
            state['busy'] = True
            lst.clear()
            want = set(paths)
            k = kind_box.currentData()
            is_data = k == 'data'
            dir_w.setVisible(is_data)
            if dir_label is not None:
                dir_label.setVisible(is_data)
            folder_mode = whole_folder and is_data
            box.setVisible(not folder_mode)
            if box_label is not None:
                box_label.setVisible(not folder_mode)
            if is_data and dir_box.count():
                src = data_rows(dir_box.currentData())
            else:
                src = [(e['path'], e['label']) for e in cat if e['kind'] == k]
            # file name first (the cable/line is at its end), then date and kind
            rows = [("%s     %s" % (os.path.basename(q),
                                    lab.split(os.path.basename(q))[0].strip()), q)
                    for q, lab in src]
            known = {p for _, p in rows}
            for p in reversed([p for p in paths if p not in known]):
                rows.insert(0, ("(fora da lista)   " + os.path.basename(p), p))
            for label, path in rows:
                it = QListWidgetItem(label)
                it.setData(Qt.UserRole, path)
                it.setToolTip(path)
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if path in want else Qt.Unchecked)
                lst.addItem(it)
            if not rows:
                it = QListWidgetItem("(nenhum arquivo deste tipo)")
                it.setFlags(Qt.NoItemFlags)
                lst.addItem(it)
            state['busy'] = False

        def push():
            """ checked files -> file_edit (+ editingFinished) """
            if state['busy']:
                return
            text = '; '.join(checked())
            if text != file_edit.text().strip():
                state['busy'] = True
                file_edit.setText(text)
                file_edit.editingFinished.emit()
                state['busy'] = False

        def from_edit():
            """ file_edit changed outside (the '...' button): show those files """
            if state['busy']:
                return
            paths = self._noisePaths(file_edit.text())
            kinds = {kind_of.get(p) for p in paths}
            dirs = {os.path.dirname(os.path.abspath(p)) for p in paths}
            if paths and len(dirs) == 1 and kinds <= {'data', None} and \
                    all(p.lower().endswith('.cseis') for p in paths):
                kinds = {'data'}               # recorded data of one folder
                d = dirs.pop()
                add_dir(d, select=True)
                remember(d)
            if len(kinds) == 1 and None not in kinds:
                i = kind_box.findData(kinds.pop())
                if i >= 0 and i != kind_box.currentIndex():
                    kind_box.blockSignals(True)
                    kind_box.setCurrentIndex(i)
                    kind_box.blockSignals(False)
                    cfg['file_kind'] = kind_box.currentData()
            fill(paths)

        def on_kind(_=None):
            cfg['file_kind'] = kind_box.currentData()
            avail = set(current_rows())
            paths = [p for p in self._noisePaths(file_edit.text()) if p in avail]
            if whole_folder and kind_box.currentData() == 'data':
                paths = current_rows()          # the whole folder
            if not paths:
                first = next(iter(current_rows()), None)
                paths = [first] if first else []
            fill(paths)
            push()

        def on_dir(_=None):
            if dir_box.currentData():
                remember(dir_box.currentData())
            on_kind()

        def pick_dir():
            d = QFileDialog.getExistingDirectory(
                form.parentWidget(), "Pasta de dados (.cseis)",
                dir_box.currentData() or self._dataDir(), QFileDialog.DontUseNativeDialog)
            if d:
                add_dir(d, select=True)
                on_dir()

        def set_all(on):
            state['busy'] = True
            for r in range(lst.count()):
                it = lst.item(r)
                if it.flags() & Qt.ItemIsUserCheckable:
                    it.setCheckState(Qt.Checked if on else Qt.Unchecked)
            state['busy'] = False
            push()

        cur = [p for p in self._noisePaths(file_edit.text()) if os.path.isfile(p)]
        cdirs = {os.path.dirname(os.path.abspath(p)) for p in cur}
        cur_data = bool(cur) and len(cdirs) == 1 and \
            all(kind_of.get(p) in ('data', None) and p.lower().endswith('.cseis') for p in cur)
        if cur_data:
            add_dir(next(iter(cdirs)), select=True)
        elif cfg.get('data_dir_pick') and os.path.isdir(cfg['data_dir_pick']):
            add_dir(cfg['data_dir_pick'], select=True)
        start = ('data' if cur_data else None) \
            or next((kind_of[p] for p in cur if p in kind_of), None) \
            or cfg.get('file_kind') \
            or next((k for k, _ in NOISE_FILE_KINDS if counts.get(k)), None)
        i = kind_box.findData(start)
        kind_box.setCurrentIndex(i if i >= 0 else 0)
        if whole_folder and kind_box.currentData() == 'data':
            cur = current_rows()          # the whole folder: the dialog picks the line
        if not cur:                       # stale/empty: take the newest
            first = next(iter(current_rows()), None)
            cur = [first] if first else []
        fill(cur)
        if '; '.join(cur) != file_edit.text().strip():
            file_edit.setText('; '.join(cur))
            file_edit.editingFinished.emit()
        lst.itemChanged.connect(lambda _it: push())
        kind_box.currentIndexChanged.connect(on_kind)
        dir_box.currentIndexChanged.connect(on_dir)
        dir_pick.clicked.connect(pick_dir)
        file_edit.editingFinished.connect(from_edit)
        all_btn.clicked.connect(lambda: set_all(True))
        none_btn.clicked.connect(lambda: set_all(False))
        return kind_box, lst

    # ---- Load Data: a folder of lines (LINHAS) -> one layer -------------------
    def _linesStartDir(self, kind):
        cfg = self.noiseSettings
        last = cfg.get('lines_dir_' + kind) or ''
        if os.path.isdir(last):
            return last
        d = self._dataDir(kind)
        lin = os.path.join(d, noise.LINES_DIR)
        return lin if os.path.isdir(lin) else d

    def loadLinesFolder(self, kind='obn'):
        """ Load Data > Carregar pasta de linhas (toolbar D): every .cseis of a
        folder (DATA/LINHAS: one continuous trace per node, one file per
        line or cable; .cseis in records are joined first, as Load Data does)
        -> ONE layer with id, line, node, x, y, water depth, file and trace of
        every receiver, read from the trace headers only. The folder becomes
        the data folder of the noise dialogs (Plotar ruido, VSG, ...), where
        the line is chosen. """
        kind = kind if kind in DATA_KINDS else 'obn'
        kd = DATA_KINDS[kind]
        title = 'Load Data %s -- pasta de linhas' % kd['name']
        folder = QFileDialog.getExistingDirectory(
            self, 'Pasta de linhas %s (ex.: DATA/%s)' % (kd['name'], noise.LINES_DIR),
            self._linesStartDir(kind), QFileDialog.DontUseNativeDialog)
        if not folder:
            return
        self._loadLinesFolder(kind, folder, title)

    def _loadLinesFolder(self, kind, folder, title):
        kd = DATA_KINDS[kind]
        folder = os.path.abspath(folder)
        names = sorted(n for n in os.listdir(folder) if n.lower().endswith('.cseis'))
        if not names:
            QMessageBox.warning(self, title, "Nenhum .cseis em %s." % folder)
            return
        prog = QProgressDialog("Lendo os cabecalhos das linhas...", "Parar", 0,
                               len(names), self)
        prog.setWindowTitle(title)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        items, skipped = [], []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for k, nm in enumerate(names):
                prog.setValue(k)
                prog.setLabelText("Lendo %s (%d de %d)..." % (nm, k + 1, len(names)))
                QApplication.processEvents()
                if prog.wasCanceled():
                    return
                p = os.path.join(folder, nm)
                if os.path.basename(folder).upper() == noise.LINES_DIR or tomo.isDated(folder):
                    path, meta = p, None          # LINHAS(/<data>): continuous lines already
                else:
                    path, meta = self._recordsData(p, title)   # records -> joined
                if path is None:
                    skipped.append(nm)
                    continue
                for q, m in (zip(path, meta) if isinstance(path, (list, tuple))
                             else [(path, meta)]):
                    try:
                        items.append((q, m, self._dataFileRecords(q)))
                    except Exception as e:
                        skipped.append("%s (%s)" % (os.path.basename(q), e))
        finally:
            QApplication.restoreOverrideCursor()
            prog.close()
        if not items:
            QMessageBox.warning(self, title, "Nenhuma linha lida em %s." % folder)
            return
        # files made from records go to LINHAS: that is the folder of the layer
        dirs = {os.path.dirname(os.path.abspath(q)) for q, _, _ in items}
        lfolder = dirs.pop() if len(dirs) == 1 else folder
        paths = [q for q, _, _ in items]

        def when(t):
            dt = datetime.datetime(1970, 1, 1) + datetime.timedelta(seconds=float(t))
            return dt.strftime('%Y-%m-%d %H:%M:%S')

        lay = self._memLayer('Point', [
            ('id', QVariant.String), ('linha', QVariant.Int), ('node', QVariant.Int),
            ('x', QVariant.Double), ('y', QVariant.Double),
            ('lamina_dagua', QVariant.Double), ('arquivo', QVariant.String),
            ('traco', QVariant.Int), ('inicio', QVariant.String)])
        feats, nrec, nox, lines_all = [], 0, 0, set()
        rows, fss, t0s = [], set(), []
        for q, m, r in items:
            ok = np.flatnonzero(~(np.isnan(r['x']) | np.isnan(r['y'])))
            nox += r['n'] - len(ok)
            base = os.path.basename(q)
            for i in ok:
                f = QgsFeature(lay.fields())
                f.setGeometry(QgsGeometry.fromPointXY(
                    QgsPointXY(float(r['x'][i]), float(r['y'][i]))))
                f.setAttributes([
                    str(r['ids'][i]), int(r['lines'][i]), int(r['obns'][i]),
                    float(r['x'][i]), float(r['y'][i]),
                    None if np.isnan(r['z'][i]) else float(r['z'][i]), base,
                    int(r['trcno'][i]),
                    when(r['al']['t0'][i]) if r['al']['t0'] is not None else None])
                feats.append(f)
            nrec += len(ok)
            lns = sorted(set(r['lines'][ok].tolist()))
            lines_all.update(lns)
            fss.add(round(r['fs'], 6))
            if r['al']['t0'] is not None:
                t0s.append(float(np.min(r['al']['t0'])))
            al = r['al']['aligned']
            rows.append("<tr><td>%s</td><td>%s</td><td align='right'>%d</td>"
                        "<td align='right'>%.2f h</td><td align='right'>%g Hz</td>"
                        "<td>%s</td></tr>" % (
                            base, ', '.join(map(str, lns)), len(ok),
                            r['ns'] / r['fs'] / 3600.0, r['fs'],
                            "<font color='#007a3d'>sim</font>" if al else
                            ("?" if al is None else "<font color='#b00000'>NAO</font>")))
        lay.dataProvider().addFeatures(feats)
        lay.updateExtents()
        # this folder replaces its old layer and the layers of its single files
        for key, d in list(self.dynDefs.items()):
            if d.get('data') and key in self.layers and (
                    d.get('file') in paths or key == 'data_%s_%s' % (kind, lfolder)):
                self._unloadLayer(key)
                if key in self.layerOrder:
                    self.layerOrder.remove(key)
        lkey = 'data_%s_%s' % (kind, lfolder)
        short = '/'.join(os.path.normpath(lfolder).split(os.sep)[-3:])
        self._addGeneratedLayer(
            lkey, 'Dado %s %s -- %d linhas, %d receptores'
            % (kd['name'], short, len(lines_all), nrec), lay, '; '.join(paths), 'point',
            style=dict(color=QColor('#0050c8' if kind == 'obn' else '#c85000'),
                       size=3.5, shape='square'), data=True)
        dead = dict(dead_ids=[], dead_x=[], dead_y=[], dead_z=[])
        for _q, m, _r in items:
            for k2 in dead:
                dead[k2] += list((m or {}).get(k2) or [])
        self._deadLayer(kind, lfolder, short, dead)
        self._fullZoomSoon()
        # the noise dialogs (Plotar ruido, VSG...) and the SW Inversion start here
        cfg = self.noiseSettings
        files = '; '.join(paths)
        cfg.update({'data_file': files, 'last_file': files, 'file_kind': 'data',
                    'data_dir_pick': lfolder, 'lines_dir_' + kind: lfolder})
        cfg['data_dirs'] = ([lfolder] + [x for x in (cfg.get('data_dirs') or [])
                                         if x != lfolder])[:8]
        self._noiseCatCache = None
        # report
        msg = ["<b>%s</b>: %d arquivo(s), %d linha(s), %d receptores (so os "
               "cabecalhos foram lidos)." % (lfolder, len(items), len(lines_all), nrec)]
        if len(fss) > 1:
            msg.append("<font color='#b00000'><b>Amostragens diferentes</b> entre os "
                       "arquivos: %s Hz.</font>" % ', '.join('%g' % v for v in sorted(fss)))
        if len(t0s) > 1 and max(t0s) - min(t0s) > 1.0:
            msg.append("Inicios diferentes entre os arquivos: de %s a %s (a SW "
                       "Inversion usa o trecho comum)." % (when(min(t0s)), when(max(t0s))))
        if nox:
            msg.append("<font color='#b00000'>%d traco(s) sem coordenadas (fora da "
                       "camada).</font>" % nox)
        if skipped:
            msg.append("<font color='#b00000'>Ignorados: %s.</font>" % ', '.join(skipped))
        if dead['dead_ids']:
            msg.append("%d receptor(es) mortos na camada <i>Mortos</i>." % len(dead['dead_ids']))
        msg.append("<table cellspacing=6><tr><th>arquivo</th><th>linha(s)</th>"
                   "<th>receptores</th><th>duracao</th><th>amostragem</th>"
                   "<th>tracos alinhados</th></tr>%s</table>" % ''.join(rows))
        msg.append("Camada <b>%s</b> (Info: id, linha, node, x, y, lamina_dagua, "
                   "arquivo, traco, inicio). Plotar ruido, VSG e SW Inversion abrem "
                   "nesta pasta; escolha la a linha." % self.dynDefs[lkey]['title'])
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setTextFormat(Qt.RichText)
        box.setText("<br><br>".join(msg))
        box.exec_()

    def _dataFileRecords(self, path):
        """ Header information of one continuous .cseis: ids, x, y, z (water
        depth; from the receivers layers when the file has none), line,
        node, trcno, time alignment, n, ns, fs. """
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            tr, fs, h = noise.readCseis(path, mmap=True)
        n, ns = tr.shape
        if n == 0:
            raise ValueError("sem tracos")
        ids, x, y, z = noise.traceIds(h, path, n)
        x, y, z = self._fillFromReceivers(ids, x, y, z)
        _near_id, near_d, near_z = self._nearestReceivers(x, y)
        fill = np.isnan(z) & (near_d <= DATA_NEAR_M)
        z[fill] = near_z[fill]
        lines, obns = noise.lineObn(ids)
        trcno = (np.asarray(h['trcno'], dtype=int) if 'trcno' in h
                 else np.arange(1, n + 1))
        return dict(ids=ids, x=x, y=y, z=z, lines=lines, obns=obns, trcno=trcno,
                    al=noise.timeAlignment(h, fs), n=n, ns=ns, fs=fs)

    # ---- Load Data: recorded .cseis of DATA ---------------------------------
    def _dataDir(self, kind=None):
        """ <Work Directory>/DATA, or its subfolder of `kind` ('obn' ->
        DATA/OBN, 'prm' -> DATA/PRM) when it exists. """
        d = os.path.join(self.output_dir or self.input_dir or APP_DIR, DATA_DIR)
        sub = os.path.join(d, DATA_KINDS[kind]['sub']) if kind in DATA_KINDS else d
        return sub if os.path.isdir(sub) else d

    @staticmethod
    def _dataDirs(data_dir):
        """ DATA and its subfolders (2 levels: DATA/OBN, DATA/PRM, ...),
        without the WORK folders. """
        out = []
        if not os.path.isdir(data_dir):
            return out
        for root, dirs, _ in os.walk(data_dir):
            dirs[:] = sorted(x for x in dirs if x.upper() not in DATA_SKIP
                             and not x.startswith('.'))
            if os.path.relpath(root, data_dir).count(os.sep) >= 1:
                dirs[:] = []
            out.append(root)
        return out

    def _nearestReceivers(self, x, y):
        """ Nearest receiver of the loaded OBN/PRM receivers layers to each
        (x, y): (ids list, distances, depths); '' / inf / NaN where there
        is none. """
        n = len(x)
        rid, rx, ry, rz = [], [], [], []
        for key in self._noiseReceiverKeys():
            a, b, c, d = self._receiverArrays(key)
            rid += a
            rx += b
            ry += c
            rz += d
        dist = np.full(n, np.inf)
        depth = np.full(n, np.nan)
        out = [''] * n
        if rid:
            rx, ry, rz = (np.asarray(v, dtype=float) for v in (rx, ry, rz))
            for i in range(n):
                if np.isnan(x[i]) or np.isnan(y[i]):
                    continue
                d2 = (rx - x[i]) ** 2 + (ry - y[i]) ** 2
                j = int(np.argmin(d2))
                dist[i], depth[i], out[i] = math.sqrt(d2[j]), rz[j], rid[j]
        return out, dist, depth

    def _h5Data(self, h5s, title):
        """ The .cseis of an HDF5 recording (DATA/PRM/<name>.h5 ->
        DATA/PRM/<name>.cseis + .json), converted now unless it is already
        there and newer than the .h5. Returns (cseis path, meta of the
        .json) or (None, None) after a message. Files with a /data array
        (e.g. OBN): every channel becomes a .cseis (<name>_hidrofone,
        <name>_geofone_vertical) and the first one is returned.
        Several files are joined in time: <first>_a_<last>_<n>arq. """
        h5s = sorted(h5s)
        nchans = set()
        for h5 in h5s:
            try:
                nchans.add(noise.h5Channels(h5))
            except Exception as e:
                QMessageBox.warning(self, title, "Nao foi possivel ler %s:\n%s"
                                    % (os.path.basename(h5), e))
                return None, None
        if len(nchans) > 1:
            QMessageBox.warning(self, title, "Os arquivos escolhidos tem formatos "
                                "ou numero de canais diferentes.")
            return None, None
        nchan = nchans.pop()
        base = os.path.splitext(h5s[0])[0]
        if len(h5s) > 1:
            base += '_a_%s_%darq' % (
                os.path.splitext(os.path.basename(h5s[-1]))[0], len(h5s))
        outs = ([base + '.cseis'] if not nchan else
                ['%s_%s.cseis' % (base, noise.h5ChannelName(c, nchan))
                 for c in range(1, nchan + 1)])
        metas = [self._h5Meta(out, h5s) for out in outs]
        if None in metas:
            if not self._h5Convert(h5s, outs, nchan, title):
                return None, None
            metas = [self._h5Meta(out, h5s) for out in outs]
        return outs[0], metas[0]

    def _recordsData(self, path, title):
        """ A .cseis in records (several short records per receiver, e.g.
        PRM exported in 10 s records with SENSOR 11 hydrophone + 95 coil):
        joined into <name>_<sensor>_L<cable>.cseis (+ .json) beside it, one
        per sensor (calibration left out) and cable, once -- returns (the
        files of the first sensor, their metas), lists. Any other .cseis:
        (path, None). (None, None) after a message. """
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                _, _, h = noise.readCseis(path, mmap=True)
            if not noise.cseisIsRecords(h):
                return path, None
            plan = noise.cseisRecordPlan(path)
        except Exception as e:
            QMessageBox.warning(self, title, "Nao foi possivel ler %s:\n%s"
                                % (os.path.basename(path), e))
            return None, None
        if not plan:
            QMessageBox.warning(self, title, "%s so tem tracos de calibracao."
                                % os.path.basename(path))
            return None, None
        outs = [it['out'] for it in plan]
        metas = [self._h5Meta(out, [path]) for out in outs]
        metas = [m if m is not None and 'dead_ids' in m else None for m in metas]
        if None in metas:
            progress = QProgressDialog("Juntando os registros de cada receptor "
                                       "(%s)..." % os.path.basename(path),
                                       None, 0, 1, self)
            progress.setWindowTitle(title)
            progress.setWindowModality(Qt.WindowModal)
            progress.setMinimumDuration(0)
            progress.show()
            QApplication.processEvents()

            def on_progress(i, n):
                progress.setMaximum(n)
                progress.setValue(i)
                QApplication.processEvents()
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                noise.cseisRecordsToCseis(path, plan, on_progress)
            except Exception as e:
                QMessageBox.warning(self, title, "Nao foi possivel juntar os "
                                    "registros de %s:\n%s"
                                    % (os.path.basename(path), e))
                return None, None
            finally:
                QApplication.restoreOverrideCursor()
                progress.close()
            metas = [self._h5Meta(out, [path]) for out in outs]
        # the first sensor (hydrophone): one file per cable, loaded together
        first = [i for i, it in enumerate(plan) if it['sensor'] == plan[0]['sensor']]
        return [outs[i] for i in first], [metas[i] for i in first]

    @staticmethod
    def _h5Meta(out, h5s):
        """ The .json of a .cseis already made from exactly the files h5s and
        newer than them, else None. """
        side = os.path.splitext(out)[0] + '.json'
        meta = None
        if (os.path.isfile(out) and os.path.isfile(side) and
                os.path.getmtime(out) >= max(map(os.path.getmtime, h5s))):
            try:
                with open(side) as fh:
                    meta = json.load(fh)
                source = meta.get('source_h5s') or [meta.get('source_h5', '')]
                if (sorted(map(os.path.abspath, source)) !=
                        sorted(map(os.path.abspath, h5s)) or
                        not meta.get('time_headers')):     # older version
                    meta = None
            except (OSError, ValueError):
                meta = None
        return meta

    def _h5Convert(self, h5s, outs, nchan, title):
        """ Makes the .cseis (+ .json) of _h5Data; False after a message. """
        what = (os.path.basename(h5s[0]) if len(h5s) == 1
                else '%d arquivos HDF5' % len(h5s))
        progress = QProgressDialog("Lendo %s (registros de cada receptor)..."
                                   % what, None, 0, 1, self)
        progress.setWindowTitle(title)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()
        QApplication.processEvents()

        def on_progress(i, n):
            if i % 20 == 0 or i == n or len(h5s) > 1:
                progress.setMaximum(n)
                progress.setValue(i)
                QApplication.processEvents()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if nchan:
                noise.h5ArraysToCseis(h5s, outs, progress=on_progress)
            else:
                noise.h5sToCseis(h5s, outs[0], progress=on_progress)
        except ImportError as e:
            QMessageBox.warning(self, title, str(e))
            return False
        except Exception as e:
            QMessageBox.warning(self, title, "Nao foi possivel converter %s:\n%s"
                                % (what, e))
            return False
        finally:
            QApplication.restoreOverrideCursor()
            progress.close()
        return True

    def loadData(self, kind='obn'):
        """ Load Data > Carregar dado OBN / PRM: a recorded file of
        <Work Directory>/DATA/OBN (.cseis, one long trace per receiver) or
        DATA/PRM (.h5 with the records of each receiver: joined into a
        .cseis beside it, once). Reads only the headers of the .cseis (the
        samples stay on disk): checks that the traces start at the same
        time (ano dia hora min seg, or time_samp1) and adds the layer
        with the receivers of the file (one per file), plotted from the
        right-click menu of LAYER ORDER. The file
        becomes the current one of Plotar ruido (and of the other noise
        dialogs: Tipo de ruido 'Dados gravados'). """
        kind = kind if kind in DATA_KINDS else 'obn'
        kd = DATA_KINDS[kind]
        title = 'Load Data %s' % kd['name']
        ddir = self._dataDir(kind)
        last = self.noiseSettings.get('data_file_' + kind) or ''
        start = last if os.path.isfile(last) else (
            ddir if os.path.isdir(ddir) else (self.output_dir or self.input_dir))
        paths, _ = QFileDialog.getOpenFileNames(
            self, 'Dado gravado %s (pasta %s/%s) -- varios arquivos: Ctrl ou Shift + clique'
            % (kd['name'], DATA_DIR, kd['sub']),
            start, kd['filter'], options=QFileDialog.DontUseNativeDialog)
        if not paths:
            return
        h5s = [p for p in paths if p.lower().endswith(('.h5', '.hdf5'))]
        cses = [p for p in paths if p.lower().endswith('.cseis')]
        if len(paths) > 1 and len(h5s) < len(paths) and len(cses) < len(paths):
            QMessageBox.warning(self, title, "Varios arquivos: escolha so .h5 (juntados "
                                "num arquivo) ou so .cseis (cada um carregado), sem misturar.")
            return
        picked = paths[0]
        items = []
        if h5s:
            path, h5meta = self._h5Data(h5s, title)
            if path is None:
                return
            items = [(path, h5meta)]
        elif cses:
            # each .cseis: in records (BRUTO) -> its per-cable files (joined
            # once); any other .cseis as it is. One that fails is skipped.
            for c in cses:
                path, h5meta = self._recordsData(c, title)
                if path is None:
                    continue
                if isinstance(path, (list, tuple)):  # one .cseis per cable
                    items += list(zip(path, h5meta))
                else:
                    items.append((path, h5meta))
            if not items:
                return
        else:
            items = [(picked, None)]
        single = len(items) == 1
        msgs, ok = [], True
        for path, h5meta in items:
            res = self._loadDataFile(kind, title, path, picked, h5meta, single)
            if res is None:
                return
            msgs.append("<br><br>".join(res[0]))
            ok = ok and res[1]
        # Plotar ruido (and the other noise dialogs) start on this file(s)
        files = '; '.join(p for p, _ in items)
        cfg = self.noiseSettings
        cfg.update({'data_file': files, 'last_file': files, 'file_kind': 'data',
                    'data_file_' + kind: picked})
        self._noiseCatCache = None
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setIcon(QMessageBox.Information if ok else QMessageBox.Warning)
        box.setTextFormat(Qt.RichText)
        box.setText("<hr>".join(msgs))
        box.addButton(QMessageBox.Close)
        box.exec_()

    def _loadDataFile(self, kind, title, path, picked, h5meta, single):
        """ Load Data of one .cseis (path; picked = the file chosen, h5meta =
        .json of a conversion or None): checks, receivers layer (+ the
        Mortos layer of a conversion) -> (report lines, aligned) or None
        after a message. """
        kd = DATA_KINDS[kind]
        try:
            tr, fs, h = noise.readCseis(path, mmap=True)
        except Exception as e:
            QMessageBox.warning(self, title, "Nao foi possivel ler %s:\n%s"
                                % (os.path.basename(path), e))
            return None
        n, ns = tr.shape
        if n == 0:
            QMessageBox.warning(self, title, "%s nao tem tracos."
                                % os.path.basename(path))
            return None
        ids, x, y, z = noise.traceIds(h, path, n)
        x, y, z = self._fillFromReceivers(ids, x, y, z)
        lines, obns = noise.lineObn(ids)
        near_id, near_d, near_z = self._nearestReceivers(x, y)
        fill = np.isnan(z) & (near_d <= DATA_NEAR_M)
        z[fill] = near_z[fill]
        al = noise.timeAlignment(h, fs)
        trcno = (np.asarray(h['trcno'], dtype=int) if 'trcno' in h
                 else np.arange(1, n + 1))

        def when(t):
            dt = datetime.datetime(1970, 1, 1) + datetime.timedelta(seconds=float(t))
            return dt.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

        # the map layer: one point per trace with coordinates
        ok = np.flatnonzero(~(np.isnan(x) | np.isnan(y)))
        name = os.path.basename(picked if single else path)
        # one layer per file: the same file again replaces its layer
        lkey = 'data_%s_%s' % (kind, os.path.abspath(path))
        if len(ok):
            lay = self._memLayer('Point', [
                ('id', QVariant.String), ('linha', QVariant.Int),
                ('receptor', QVariant.Int), ('traco', QVariant.Int),
                ('profundidade', QVariant.Double), ('inicio', QVariant.String),
                ('atraso_s', QVariant.Double), ('receptor_camada', QVariant.String),
                ('dist_camada_m', QVariant.Double)])
            feats = []
            for i in ok:
                f = QgsFeature(lay.fields())
                f.setGeometry(QgsGeometry.fromPointXY(
                    QgsPointXY(float(x[i]), float(y[i]))))
                f.setAttributes([
                    str(ids[i]), int(lines[i]), int(obns[i]), int(trcno[i]),
                    None if np.isnan(z[i]) else float(z[i]),
                    when(al['t0'][i]) if al['t0'] is not None else None,
                    float(al['dt0'][i]) if al['dt0'] is not None else None,
                    near_id[i] if near_d[i] <= DATA_NEAR_M else None,
                    float(near_d[i]) if near_d[i] <= DATA_NEAR_M else None])
                feats.append(f)
            lay.dataProvider().addFeatures(feats)
            lay.updateExtents()
            lns = sorted(set(lines[ok].tolist()))
            ltxt = ('linha %d' % lns[0] if len(lns) == 1
                    else '%d linhas' % len(lns))
            self._addGeneratedLayer(
                lkey, 'Dado %s %s -- %s, %d receptores'
                % (kd['name'], name, ltxt, len(ok)), lay, path, 'point',
                style=dict(color=QColor('#0050c8' if kind == 'obn' else '#c85000'),
                           size=3.5, shape='square'), data=True)
            self._deadLayer(kind, path, name, h5meta)
            self._fullZoomSoon()

        # Plotar ruido (and the other noise dialogs) start on this file

        # report
        dur = ns / fs
        msg = ["<b>%s</b>: %d tracos, %d amostras a %g Hz (%.0f s = %.2f h)."
               % (name, n, ns, fs, dur, dur / 3600.0)]
        if h5meta is not None:
            msg += self._h5Report(h5meta, path, when)
        if al['aligned'] is None:
            msg.append("<font color='#b00000'><b>Tempo nao verificado</b>: %s.</font>"
                       % al['source'])
        elif al['aligned']:
            msg.append("<font color='#007a3d'><b>Tracos alinhados</b></font>: "
                       "todos comecam em %s (cabecalhos %s)."
                       % (when(al['t0'].min()), al['source']))
        else:
            late = np.argsort(-al['dt0'])
            late = [i for i in late if al['dt0'][i] > 0.5 / fs]
            rows = "".join(
                "<tr><td>%d</td><td>%s</td><td>%s</td><td align='right'>%+.3f s"
                "</td></tr>" % (trcno[i], ids[i], when(al['t0'][i]), al['dt0'][i])
                for i in late[:15])
            msg.append("<font color='#b00000'><b>Tracos NAO alinhados</b></font> "
                       "(cabecalhos %s): inicio mais cedo %s; %d traco(s) "
                       "comecam depois, ate %.3f s (meia amostra = %.3g s). "
                       "A correlacao entre eles fica deslocada desses atrasos."
                       % (al['source'], when(al['t0'].min()), len(late),
                          al['spread'], 0.5 / fs))
            msg.append("<table cellspacing=6><tr><th>traco</th><th>id</th>"
                       "<th>inicio</th><th>atraso</th></tr>%s</table>%s"
                       % (rows, "..." if len(late) > 15 else ""))
        nox = n - len(ok)
        if nox:
            msg.append("<font color='#b00000'>%d traco(s) sem coordenadas: o arquivo "
                       "nao tem rec_x/rec_y e o receptor (linha + node) nao foi "
                       "achado nas camadas OBN/PRM receivers.</font>" % nox)
        if len(ok):
            nn = int((near_d[ok] <= DATA_NEAR_M).sum())
            if nn:
                msg.append("%d de %d receptor(es) achados nas camadas OBN/PRM "
                           "receivers a menos de %g m (Info: receptor_camada, "
                           "dist_camada_m; profundidade de la quando o arquivo "
                           "nao tem)." % (nn, len(ok), DATA_NEAR_M))
            msg.append("Camada <b>%s</b> no mapa (Info: id, linha, receptor, traco, "
                       "inicio, atraso). Para plotar: botao direito nela, no "
                       "Layer Order." % self.dynDefs[lkey]['title'])
        return msg, bool(al['aligned'])

    def _deadLayer(self, kind, path, name, meta):
        """ Layer 'Mortos' of a .cseis made from records: the receivers that
        recorded nothing (left out of the .cseis, in the .json dead_*) --
        grey crosses, not plotted. Removes an old one when there are none. """
        lkey = 'dead_%s_%s' % (kind, os.path.abspath(path))
        ids = (meta or {}).get('dead_ids') or []
        if not ids:
            if lkey in self.layers:
                self._unloadLayer(lkey)
                if lkey in self.layerOrder:
                    self.layerOrder.remove(lkey)
            return
        lines, obns = noise.lineObn(ids)
        lay = self._memLayer('Point', [
            ('id', QVariant.String), ('linha', QVariant.Int),
            ('receptor', QVariant.Int), ('profundidade', QVariant.Double),
            ('estado', QVariant.String)])
        feats = []
        for i, sid in enumerate(ids):
            x, y = meta['dead_x'][i], meta['dead_y'][i]
            if not (x or y):
                continue
            f = QgsFeature(lay.fields())
            f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(float(x), float(y))))
            z = meta.get('dead_z', [None] * len(ids))[i]
            f.setAttributes([str(sid), int(lines[i]), int(obns[i]),
                             None if z is None else float(z), 'morto'])
            feats.append(f)
        if not feats:
            return
        lay.dataProvider().addFeatures(feats)
        lay.updateExtents()
        self._addGeneratedLayer(
            lkey, 'Mortos %s %s -- %d receptores sem sinal'
            % (DATA_KINDS[kind]['name'], name, len(feats)), lay, path, 'point',
            style=dict(color=QColor('#808080'), size=3.5, shape='cross'))

    @staticmethod
    def _h5Report(meta, cseis, when):
        """ Lines of the Load Data report about a PRM HDF5 recording: the
        .cseis it became, records, first-record alignment, missing time and
        dead receivers (from the .json of the conversion). """
        ids = meta.get('ids') or []
        first = np.asarray(meta.get('first') or [], dtype=float)
        nrec = np.asarray(meta.get('nrec') or [], dtype=int)
        gap = np.asarray(meta.get('gap_s') or [], dtype=float)
        dead = np.asarray(meta.get('dead') or [], dtype=bool)
        out = ["%s <b>%s</b> (componente %s) juntado em <b>%s</b>: <b>um traco "
               "continuo por receptor</b>, feito dos registros de %g s (%s por "
               "receptor)."
               % (meta.get('source_kind', 'HDF5'),
                  os.path.basename(meta.get('source_h5', ''))
                  if len(meta.get('source_h5s') or ()) < 2 else
                  '%d arquivos' % len(meta['source_h5s']),
                  meta.get('component', '?'), os.path.basename(cseis),
                  meta.get('rec_s', 0),
                  ('%d' % nrec[0]) if len(nrec) and np.ptp(nrec) == 0 else
                  ('%d a %d' % (nrec.min(), nrec.max()) if len(nrec) else '?'))]
        if meta.get('warn'):
            out.append("<font color='#b00000'><b>ATENCAO</b>: %s</font>" % meta['warn'])
        diff = meta.get('clock_diff_s')
        if len(first) and diff:
            out.append("<font color='#b00000'><b>Dois horarios no arquivo</b>: "
                       "/metadata esta na hora de %s (usada) e /header/time na de %s (%+g h). "
                       "Confirme qual e UTC antes de comparar com outros dados."
                       "</font>" % (when(first.min()), when(first.min() + diff),
                                    diff / 3600.0))
        if len(first):
            late = first - first.min()
            if late.max() > 0:
                k = np.flatnonzero(late > 0)
                out.append("<font color='#b00000'>%d receptor(es) com o 1o registro "
                           "depois de %s (ate %+.0f s), ex.: %s. No .cseis eles "
                           "ficam no tempo certo, com zeros antes.</font>"
                           % (len(k), when(first.min()), late.max(),
                              ', '.join(ids[i] for i in k[:6] if i < len(ids))))
        if len(gap) and gap.max() > 0:
            k = np.flatnonzero(gap > 0)
            out.append("<font color='#b00000'>%d receptor(es) com registros "
                       "faltando (ate %.0f s, preenchidos com zeros), ex.: %s."
                       "</font>" % (len(k), gap.max(),
                                    ', '.join(ids[i] for i in k[:6] if i < len(ids))))
        elif len(gap):
            out.append("Registros continuos em todos os receptores (sem buracos).")
        dids = meta.get('dead_ids') or []
        if dids:
            out.append("<font color='#b00000'><b>%d receptor(es) mortos</b> (sinal "
                       "constante), fora do .cseis e na camada <i>Mortos</i> "
                       "(cruz cinza): %s%s. Vivos: %d.</font>"
                       % (len(dids), ', '.join(dids[:10]),
                          ' ...' if len(dids) > 10 else '', len(ids)))
        if dead.any():
            k = np.flatnonzero(dead)
            out.append("<font color='#b00000'>%d receptor(es) mortos (sinal "
                       "constante): %s%s.</font>"
                       % (len(k), ', '.join(ids[i] for i in k[:10] if i < len(ids)),
                          ' ...' if len(k) > 10 else ''))
        rms = np.asarray(meta.get('rms') or [], dtype=float)
        live = rms[(rms > 0) & ~dead[:len(rms)]] if len(dead) == len(rms) else rms[rms > 0]
        if len(live):
            med = float(np.median(live))
            for sel, what in ((rms > DATA_RMS_FACTOR * med, 'mais FORTES'),
                              ((rms > 0) & (rms < med / DATA_RMS_FACTOR), 'mais FRACOS')):
                k = np.flatnonzero(sel)
                if not len(k):
                    continue
                lines = sorted(set(ids[i][:4] for i in k if i < len(ids)))
                out.append("<font color='#b00000'>%d receptor(es) %d x %s que a "
                           "mediana (RMS mediano %.3g): %s%s -- linha(s) %s. "
                           "Ganho/sensor diferente? Normalize antes de "
                           "correlacionar.</font>"
                           % (len(k), DATA_RMS_FACTOR, what, med,
                              ', '.join('%s (%.0fx)' % (ids[i], rms[i] / med)
                                        for i in k[:8] if i < len(ids)),
                              ' ...' if len(k) > 8 else '', ', '.join(lines)))
        return out

    def _loadNoiseData(self, text, mmap=False):
        """ noise.loadNoise + receiver X/Y/depth missing in the file taken
        from the receivers layers (same id: line + node) -- first the one
        the noise was modelled at (meta 'receivers'), then OBN, then PRM. """
        paths = self._noisePaths(text)
        if len(paths) > 1 and any(p.lower().endswith('.npz') for p in paths):
            raise ValueError("so um .npz por vez (varios arquivos: so .cseis)")
        data = noise.loadNoise(paths, mmap)
        if not data['meta'].get('kind') and paths and all(
                p.lower().endswith('.cseis') and not os.path.isfile(os.path.splitext(p)[0] + '.json')
                for p in paths):
            data['meta']['kind'] = 'data'   # no .json: recorded data (modelled noise has one)
        x, y, z = self._fillFromReceivers(data['ids'], data['x'], data['y'],
                                          data['z'], data['meta'])
        bad = np.isnan(x) | np.isnan(y)
        if bad.any():
            raise ValueError(
                "%d traco(s) sem coordenadas (ex.: %s) -- o arquivo nao tem rec_x/"
                "rec_y e o node nao foi achado nas camadas OBN/PRM receivers (carregue-a)."
                % (int(bad.sum()), data['ids'][int(np.flatnonzero(bad)[0])]))
        z[np.isnan(z)] = 0.0
        data.update(x=x, y=y, z=z)
        return data

    def _fillFromReceivers(self, ids, x, y, z, meta=None):
        """ Copies of x, y, z (depth) with the NaNs taken from the loaded
        receivers layers (same line + node): first the file, then the type
        the noise was modelled at (`meta`), then OBN, then PRM; within a
        type the last loaded first. """
        x, y, z = (np.array(v, dtype=float) for v in (x, y, z))
        miss = np.isnan(x) | np.isnan(y) | np.isnan(z)
        meta = meta or {}
        order = sorted(self._noiseReceiverKeys(), key=lambda k: (
            self.dynDefs[k]['file'] != meta.get('receivers_file'),
            self._receiverType(k) != meta.get('receivers')))
        lines, obns = noise.lineObn(ids)
        for key in order:
            if not miss.any():
                break
            rids, rx, ry, rz = self._receiverArrays(key)
            ln2, ob2 = noise.lineObn(rids)
            where = {(a, b): i for i, (a, b) in enumerate(zip(ln2, ob2))}
            for i in np.flatnonzero(miss):
                j = where.get((lines[i], obns[i]))
                if j is None:
                    continue
                if np.isnan(x[i]) or np.isnan(y[i]):
                    x[i], y[i] = rx[j], ry[j]
                if np.isnan(z[i]):
                    z[i] = rz[j]
            miss = np.isnan(x) | np.isnan(y) | np.isnan(z)
        return x, y, z

    def _receiverArrays(self, key):
        """ (ids, x, y, depth) of the receivers of layer `key` (OBN or PRM
        receivers) with a valid depth; a receiver without id gets
        '0000P<nnnn>' (line 0, node = its position). """
        ids, xs, ys, zs = [], [], [], []
        for n, f in enumerate(self.layers[key].getFeatures(), 1):
            g = f.geometry()
            try:
                z = abs(float(f['depth']))
            except (TypeError, ValueError, KeyError):
                continue
            if g is None or g.isEmpty() or math.isnan(z):
                continue
            pt = g.asPoint()
            rid = f['id']
            ids.append(str(rid) if rid not in (None, '') and str(rid) != 'NULL'
                       else '0000P%04d' % n)
            xs.append(pt.x())
            ys.append(pt.y())
            zs.append(z)
        return ids, xs, ys, zs

    def _noiseReceiverKeys(self):
        """ Loaded receivers layers: OBN, then PRM, the last loaded of each
        type first. """
        return [k for kind in NOISE_RECEIVERS for k in self._asciiKeys(kind)]

    def _chosenReceivers(self, keys):
        """ The layer of `keys` used last in the noise dialogs: same file,
        else same type, else the first. """
        cfg = self.noiseSettings
        return min(keys, key=lambda k: (
            self.dynDefs[k]['file'] != cfg.get('receivers_file'),
            self._receiverType(k) != cfg.get('receivers')))

    def _needReceivers(self, title):
        if self._noiseReceiverKeys():
            return True
        QMessageBox.warning(self, title,
            "Carregue antes a camada OBN receivers ou PRM receivers "
            "(Import layers > New ascii layers).")
        return False

    def pickNoiseSource(self):
        """Modelagem de Ruido > clicar no mapa: next click = source X/Y."""
        if not self._needReceivers('Gerar ruido'):
            return
        self._prevMapTool = self.map_canvas.mapTool()
        self.map_canvas.setMapTool(self.tool_noisepick)
        self.statusbar.showMessage(
            "Clique no mapa a posicao da fonte de ruido (Esc cancela)", 15000)

    def pickMicroseismLine(self):
        """ Gerar microssismo > 'Mapa...': the next click picks the
        receiver line (Ctrl+click adds/removes it); then the dialog reopens. """
        if not self._needReceivers('Gerar microssismo'):
            return
        if self.map_canvas.mapTool() is not self.tool_mslinepick:
            self._prevMapTool = self.map_canvas.mapTool()
        self.map_canvas.setMapTool(self.tool_mslinepick)
        self.statusbar.showMessage(
            "Microssismo: clique um receptor da linha (Ctrl+clique soma a "
            "linha as ja escolhidas)", 20000)

    def _showMicroseismLines(self, key, lines, path=''):
        """ Layer 'ms_lines': one polyline per receiver line chosen for the
        microseism (receivers of layer `key` joined in node order). It is
        on this feature that Plotar VSG picks the virtual source. Empty
        `lines` removes it. """
        if not lines:
            if 'ms_lines' in self.layers:
                self._unloadLayer('ms_lines')
                self.refreshCanvas()
            return
        if key not in self.layers:
            return
        ids, xs, ys, _ = self._receiverArrays(key)
        if not ids:
            return
        lin, obn = noise.lineObn(ids)
        xs, ys = np.asarray(xs), np.asarray(ys)
        lay = self._memLayer('LineString', [
            ('linha', QVariant.Int), ('receptores', QVariant.Int),
            ('comprimento_m', QVariant.Double)])
        feats, got = [], []
        for L in lines:
            sel = np.flatnonzero(lin == L)
            if len(sel) < 2:
                continue
            sel = sel[np.argsort(obn[sel])]
            pts = [QgsPointXY(float(xs[i]), float(ys[i])) for i in sel]
            f = QgsFeature(lay.fields())
            g = QgsGeometry.fromPolylineXY(pts)
            f.setGeometry(g)
            f.setAttributes([int(L), int(len(sel)), round(g.length(), 1)])
            feats.append(f)
            got.append(int(L))
        if not feats:
            return
        lay.dataProvider().addFeatures(feats)
        lay.updateExtents()
        rec = 'PRM' if self._receiverType(key) == 'prm_receivers' else 'OBN'
        self._addGeneratedLayer(
            'ms_lines', 'Linha(s) do microssismo -- %s (%s)'
            % (", ".join(map(str, got)), rec), lay, path or '', 'line',
            style=dict(color=QColor('#ff7f00'), width=1.2))
        self.refreshCanvas()

    def _msLinePicked(self, point, button=None):
        self.map_canvas.setMapTool(self._prevMapTool or self.tool_pan_tool)
        cfg = self.noiseSettings
        keys = self._noiseReceiverKeys()
        if not keys:
            return
        key = self._chosenReceivers(keys)
        ids, xs, ys, _ = self._receiverArrays(key)
        if ids:
            d = np.hypot(np.asarray(xs) - point.x(), np.asarray(ys) - point.y())
            i = int(np.argmin(d))
            tol = 30 * self.map_canvas.mapUnitsPerPixel()
            if d[i] > tol:
                self.statusbar.showMessage(
                    "Nenhum receptor de %s perto do clique (mais proximo a "
                    "%.0f m)" % (self._title(key), d[i]), 10000)
            else:
                line = int(noise.lineObn([ids[i]])[0][0])
                try:
                    cur = self._parseLines(cfg.get('ms_lines') or '')
                except ValueError:
                    cur = []
                if QApplication.keyboardModifiers() & Qt.ControlModifier:
                    cur = sorted(set(cur) ^ {line})
                else:
                    cur = [line]
                cfg['ms_lines'] = ", ".join(str(k) for k in cur)
                self._saveParams()
                self._showMicroseismLines(key, cur)
        self.generateMicroseism()

    def _noisePicked(self, point, button=None):
        self.map_canvas.setMapTool(self._prevMapTool or self.tool_pan_tool)
        self.generateNoise((point.x(), point.y()))

    def generateNoise(self, xy=None):
        """ Modelagem de Ruido > Gerar ruido: dialog with the source
        (position in the water column, kind of noise) and the recording
        (duration, sampling, sound speed, SNR, ghost); the traces of every
        OBN are written to <Work Directory>/NOISE/*.cseis (+ .json with the
        parameters) and the source is
        shown on the map. """
        title = 'Gerar ruido'
        if not self._needReceivers(title):
            return
        cfg = self.noiseSettings
        keys = self._noiseReceiverKeys()
        rcv = {}                      # current receivers: key, ids, x, y, z

        def set_receivers(key):
            ids_, rx_, ry_, rz_ = self._receiverArrays(key)
            rcv.update(key=key, ids=ids_, rx=rx_, ry=ry_, rz=rz_)
        set_receivers(self._chosenReceivers(keys))
        if len(keys) == 1 and len(rcv['ids']) < 3:
            QMessageBox.warning(self, title, "Menos de 3 receptores com "
                                "profundidade em %s." % self._title(rcv['key']))
            return
        rx, ry = rcv['rx'], rcv['ry']
        if xy is None:
            xy = (cfg['x'], cfg['y']) if cfg['x'] is not None else (
                sum(rx) / len(rx), sum(ry) / len(ry))

        dlg = QDialog(self)
        dlg.setWindowTitle("Modelagem de ruido -- fonte na lamina d'agua")
        form = QFormLayout(dlg)
        rcv_combo = QComboBox()
        for k in keys:
            rcv_combo.addItem('%s  (%s)' % (
                self._title(k), LAYER_DEFS[self._receiverType(k)]['title']), k)
        rcv_combo.setCurrentIndex(max(0, rcv_combo.findData(rcv['key'])))
        rcv_combo.setToolTip("Posicoes (X, Y, profundidade) onde o ruido e "
                             "registrado")
        form.addRow("Receptores:", rcv_combo)

        def spin(val, lo, hi, dec, suffix):
            sb = QDoubleSpinBox()
            sb.setRange(lo, hi)
            sb.setDecimals(dec)
            sb.setSuffix(suffix)
            sb.setValue(val)
            return sb
        kind = QComboBox()
        for k, label in noise.NOISE_TYPES.items():
            kind.addItem(label, k)
        kind.setCurrentIndex(max(0, kind.findData(cfg['kind'])))
        form.addRow("Tipo de ruido:", kind)
        sx = spin(xy[0], -1e8, 1e8, 1, " m")
        sy = spin(xy[1], -1e8, 1e8, 1, " m")
        sz = spin(cfg['depth'], 0.0, 12000.0, 1, " m")
        water = QLabel()

        def show_water(*_):
            rx, ry, rz, ids = rcv['rx'], rcv['ry'], rcv['rz'], rcv['ids']
            if not ids:
                water.setText("<i>nenhum receptor com profundidade</i>")
                return
            k = min(range(len(rx)), key=lambda i: (rx[i] - sx.value()) ** 2
                    + (ry[i] - sy.value()) ** 2)
            dist = math.hypot(rx[k] - sx.value(), ry[k] - sy.value())
            water.setText("<i>Receptor mais proximo (%s, a %.0f m): lamina "
                          "d'agua %.1f m</i>" % (ids[k], dist, rz[k]))
        for w in (sx, sy):
            w.valueChanged.connect(show_water)
        show_water()
        form.addRow("Fonte X:", sx)
        form.addRow("Fonte Y:", sy)
        form.addRow("Profundidade da fonte:", sz)
        form.addRow("", water)
        f0 = spin(cfg['f0'], 0.1, 500.0, 2, " Hz")
        f0.setToolTip("Broca/gerador: fundamental dos tons; navio: taxa de pa")
        form.addRow("Frequencia fundamental:", f0)
        fmin = spin(cfg['fmin'], 0.1, 1000.0, 1, " Hz")
        fmax = spin(cfg['fmax'], 0.5, 2000.0, 1, " Hz")
        band = QHBoxLayout()
        band.addWidget(fmin)
        band.addWidget(QLabel("a"))
        band.addWidget(fmax)
        form.addRow("Banda:", band)
        dur = spin(cfg['duration'], 1.0, 36000.0, 0, " s")
        form.addRow("Duracao:", dur)
        fs = spin(cfg['fs'], 10.0, 4000.0, 0, " Hz")
        form.addRow("Amostragem:", fs)
        c = spin(cfg['c'], 1300.0, 1700.0, 0, " m/s")
        form.addRow("Velocidade do som:", c)
        snr = spin(cfg['snr'], -40.0, 60.0, 1, " dB")
        snr.setToolTip("Relacao sinal/ruido local (independente em cada OBN)")
        form.addRow("SNR em cada OBN:", snr)
        ghost = QCheckBox("Reflexao na superficie (ghost, R = -1)")
        ghost.setChecked(bool(cfg['ghost']))
        form.addRow("", ghost)
        size_lbl = QLabel()

        def show_size(*_):
            n = len(rcv['ids'])
            mb = n * dur.value() * fs.value() * 4 / 1e6
            size_lbl.setText("<i>%d receptores x %.0f amostras = %.0f MB em "
                             "memoria</i>" % (n, dur.value() * fs.value(), mb))
        dur.valueChanged.connect(show_size)
        fs.valueChanged.connect(show_size)
        show_size()

        def on_receivers(_):
            set_receivers(rcv_combo.currentData())
            show_water()
            show_size()
        rcv_combo.currentIndexChanged.connect(on_receivers)
        form.addRow("", size_lbl)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dlg)
        buttons.button(QDialogButtonBox.Ok).setText("Gerar")
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)
        if dlg.exec_() != QDialog.Accepted:
            return
        ids, rx, ry, rz = rcv['ids'], rcv['rx'], rcv['ry'], rcv['rz']
        if len(ids) < 3:
            QMessageBox.warning(self, title, "Menos de 3 receptores com "
                                "profundidade em %s." % self._title(rcv['key']))
            return
        if fmax.value() <= fmin.value() or fmax.value() >= fs.value() / 2:
            QMessageBox.warning(self, title,
                "Banda invalida: precisa fmin < fmax < amostragem/2 (%.0f Hz)."
                % (fs.value() / 2))
            return
        cfg.update(kind=kind.currentData(), x=sx.value(), y=sy.value(),
                   depth=sz.value(), f0=f0.value(), fmin=fmin.value(),
                   fmax=fmax.value(), duration=dur.value(), fs=fs.value(),
                   c=c.value(), snr=snr.value(), ghost=ghost.isChecked(),
                   receivers=self._receiverType(rcv['key']),
                   receivers_file=self.dynDefs[rcv['key']]['file'])
        self._saveParams()
        if len(ids) * dur.value() * fs.value() * 4 > 2e9:
            QMessageBox.warning(self, title, "Grande demais (> 2 GB): reduza a "
                                "duracao ou a amostragem.")
            return
        base = self._noiseDir()
        if base is None:
            return
        out_dir = os.path.join(base, FONTE_DIR)
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, title, "Nao foi possivel criar %s:\n%s"
                                % (out_dir, e))
            return

        progress = QProgressDialog("Propagando o ruido ate os receptores (%s)..."
                                   % self._title(rcv['key']), "Cancelar",
                                   0, len(ids), self)
        progress.setWindowTitle(title)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()
        QApplication.processEvents()

        def on_progress(i, n):
            if i % 10 == 0 or i == n:
                progress.setValue(i)
                QApplication.processEvents()
            return not progress.wasCanceled()

        src = (cfg['x'], cfg['y'], cfg['depth'])
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            traces = noise.simulate(rx, ry, rz, src, cfg['kind'], cfg['duration'],
                                    cfg['fs'], cfg['c'], cfg['fmin'], cfg['fmax'],
                                    cfg['f0'], cfg['snr'], cfg['ghost'],
                                    progress=on_progress)
            if traces is None:
                return
            stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            tag = 'prm_' if self._receiverType(rcv['key']) == 'prm_receivers' else ''
            path = os.path.join(out_dir, 'ruido_%s%s_%s.cseis'
                                % (tag, cfg['kind'], stamp))
            meta = dict(cfg, source=list(src), created=stamp)
            noise.saveCseis(path, traces, ids, rx, ry, rz, cfg['fs'], meta)
        finally:
            progress.close()
            QApplication.restoreOverrideCursor()
        cfg['last_file'] = path
        self._saveParams()
        self._showNoiseSource(src, path, cfg['kind'])
        self.refreshCanvas()
        QMessageBox.information(self, title, "\n".join([
            "Ruido gerado: %s" % noise.NOISE_TYPES[cfg['kind']],
            "Fonte: X %.1f  Y %.1f  profundidade %.1f m" % src,
            "%d receptores (%s) x %.0f s a %.0f Hz (%d amostras)"
            % (len(ids), self._title(rcv['key']), cfg['duration'],
               cfg['fs'], traces.shape[1]),
            "Arquivo: %s" % path,
            "",
            "Calcule a direcao em Computation > Direcao do ruido."]))

    def generateMicroseism(self):
        """ Modelagem de Ruido > Gerar microssismo: ambient noise from the
        sea surface (noise.simulateMicroseism) -- swell microseism + local
        sea, guided acoustic modes of the water layer, Scholte (direct, with
        its exp(-gamma h) coupling, and optionally converted from the modes)
        and optional near-vertical reverberation -- recorded at the OBN/PRM
        receivers, written to <Work Directory>/NOISE/MICROSSISMO. """
        title = 'Gerar microssismo'
        if not self._needReceivers(title):
            return
        cfg = self.noiseSettings
        P = 'ms_'
        keys = self._noiseReceiverKeys()
        rcv = {}

        lines_edit = QLineEdit(cfg.get(P + 'lines') or '')

        def set_receivers(key):
            ids_, rx_, ry_, rz_ = self._receiverArrays(key)
            rcv.update(key=key, all=(ids_, rx_, ry_, rz_),
                       all_lines=noise.lineObn(ids_)[0] if len(ids_) else
                       np.zeros(0, int))
            select_lines()

        def select_lines():
            """ Only the receiver lines typed in 'Linhas' (empty = all). """
            ids_, rx_, ry_, rz_ = rcv['all']
            try:
                want = self._parseLines(lines_edit.text())
                rcv['lines_err'] = None
            except ValueError as e:
                want, rcv['lines_err'] = [], str(e)
            if want:
                m = np.isin(rcv['all_lines'], want)
                ids_ = [i for i, k in zip(ids_, m) if k]
                rx_, ry_, rz_ = (np.asarray(a)[m] for a in (rx_, ry_, rz_))
            rcv.update(ids=ids_, rx=rx_, ry=ry_, rz=rz_, lines=want)
        set_receivers(self._chosenReceivers(keys))

        dlg = QDialog(self)
        dlg.setWindowTitle("Modelagem de ruido -- microssismo (swell, mar local, "
                           "modos guiados e Scholte)")
        outer = QVBoxLayout(dlg)
        cols = QHBoxLayout()
        outer.addLayout(cols)
        left, right = QFormLayout(), QFormLayout()
        cols.addLayout(left)
        cols.addSpacing(16)
        cols.addLayout(right)

        def spin(key, lo, hi, dec, suffix, special=None, tip=None):
            sb = QDoubleSpinBox()
            sb.setRange(lo, hi)
            sb.setDecimals(dec)
            sb.setSuffix(suffix)
            if special:
                sb.setSpecialValueText(special)
            v = cfg.get(P + key)
            sb.setValue(noise.MICRO_DEFAULTS.get(key) or 0.0 if v is None else v)
            if tip:
                sb.setToolTip(tip)
            return sb

        def header(form, text):
            form.addRow(QLabel("<b>%s</b>" % text))

        rcv_combo = QComboBox()
        for k in keys:
            rcv_combo.addItem('%s  (%s)' % (
                self._title(k), LAYER_DEFS[self._receiverType(k)]['title']), k)
        rcv_combo.setCurrentIndex(max(0, rcv_combo.findData(rcv['key'])))
        left.addRow("Receptores:", rcv_combo)
        lines_edit.setPlaceholderText("todas  (ex.: 1281  ou  1281, 1301  ou  1281-1301)")
        lines_edit.setToolTip(
            "Modela so estas linhas de receptores (vazio = todas). Com menos "
            "receptores cabe um registro bem mais longo (ex. 1281 com 30-60 "
            "min), que e o que da resolucao a D(f, c).")
        PICK_LINE = 2                   # dlg.done() code of 'Mapa...'
        pick_btn = QPushButton("Mapa...")
        pick_btn.setToolTip(
            "Fecha o dialogo (os valores ficam guardados): clique no mapa um "
            "receptor da linha e o dialogo volta com ela. Ctrl+clique soma a "
            "linha as ja escritas (ou tira, se ja estiver).")
        pick_btn.clicked.connect(lambda: dlg.done(PICK_LINE))
        lrow = QHBoxLayout()
        lrow.addWidget(lines_edit, 1)
        lrow.addWidget(pick_btn)
        left.addRow("Linhas:", lrow)

        header(left, "Swell (microssismo)")
        hs1 = spin('hs1', 0.0, 30.0, 2, " m", tip="Altura significativa do swell 1")
        az1 = spin('az1', 0.0, 360.0, 1, " graus",
                   tip="Direcao de onde vem o swell 1 (N = 0, horario)")
        hs2 = spin('hs2', 0.0, 30.0, 2, " m", tip="Altura significativa do swell 2")
        angle = spin('angle', 0.0, 180.0, 1, " graus",
                     tip="Angulo entre as direcoes dos dois swells = π − δ "
                         "(δ = desvio da oposicao): 180 = opostos")
        tp = spin('tp', 2.0, 30.0, 1, " s",
                  tip="Periodo de pico do swell; microssismo em fs = 2f = 2/T")
        spread = spin('spread', 1.0, 180.0, 1, " graus",
                      tip="Espalhamento direcional de cada lobulo de energia")
        iso = spin('iso', 0.0, 1.0, 2, "",
                   tip="Fracao isotropica do campo (1 = ruido difuso ideal)")
        primary = spin('primary', 0.0, 10.0, 2, "",
                       tip="Peso do microssismo primario (em 1/Tp)")
        left.addRow("Hs swell 1:", hs1)
        left.addRow("Direcao swell 1 (de onde vem):", az1)
        left.addRow("Hs swell 2:", hs2)
        left.addRow("Angulo entre os swells (π − δ):", angle)
        left.addRow("T (periodo de pico do swell):", tp)
        left.addRow("Espalhamento direcional:", spread)
        left.addRow("Fracao isotropica:", iso)
        left.addRow("Peso microssismo primario:", primary)

        header(left, "Mar local (vento, ondas curtas)")
        local_db = spin('local_db', -100.0, 40.0, 1, " dB", "desligado",
                        tip="Nivel em relacao ao pico do swell (amplitude). "
                            "Mantem a banda dos modos guiados (0,5-3 Hz) "
                            "energetica mesmo em dia calmo. -100 = desligado")
        local_fmin = spin('local_fmin', 0.01, 50.0, 2, " Hz")
        local_fmax = spin('local_fmax', 0.02, 100.0, 2, " Hz")
        lband = QHBoxLayout()
        lband.addWidget(local_fmin)
        lband.addWidget(QLabel("a"))
        lband.addWidget(local_fmax)
        local_p = spin('local_p', 0.0, 5.0, 2, "",
                       tip="Inclinacao: amplitude ~ f^-p (0 = plano)")
        left.addRow("Nivel do mar local:", local_db)
        left.addRow("Banda do mar local:", lband)
        left.addRow("Inclinacao (f^-p):", local_p)

        header(left, "Registro")
        dur = spin('duration', 10.0, 36000.0, 0, " s")
        fs = spin('fs', 1.0, 1000.0, 1, " Hz")
        fmin = spin('fmin', 0.001, 100.0, 3, " Hz")
        fmax = spin('fmax', 0.01, 500.0, 3, " Hz")
        band = QHBoxLayout()
        band.addWidget(fmin)
        band.addWidget(QLabel("a"))
        band.addWidget(fmax)
        snr = spin('snr', -40.0, 80.0, 1, " dB",
                   tip="Ruido local independente em cada receptor")
        left.addRow("Duracao:", dur)
        left.addRow("Amostragem:", fs)
        left.addRow("Banda:", band)
        left.addRow("SNR em cada receptor:", snr)

        header(right, "Lamina d'agua -- modos acusticos guiados")
        c_w = spin('c_w', 1300.0, 1700.0, 0, " m/s")
        rho_w = spin('rho_w', 900.0, 1100.0, 0, " kg/m3")
        depth = spin('depth', 0.0, 12000.0, 1, " m", "mediana dos receptores")
        n_modes = QSpinBox()
        n_modes.setRange(0, noise.MAX_MODES)
        n_modes.setSpecialValueText("automatico (cortes < fmax)")
        n_modes.setValue(int(cfg.get(P + 'n_modes') or 0))
        w_water = spin('w_water', 0.0, 10.0, 2, "",
                       tip="Peso dos modos guiados (0 = sem)")
        right.addRow("αw (velocidade da agua):", c_w)
        right.addRow("ρ (densidade da agua):", rho_w)
        right.addRow("h (lamina d'agua):", depth)
        right.addRow("Modos guiados n:", n_modes)
        right.addRow("Peso dos modos:", w_water)

        header(right, "Fundo oceanico")
        vp_b = spin('vp_b', 1300.0, 6000.0, 0, " m/s",
                    tip="Vp efetivo do fundo (alpha_b): corte e velocidade "
                        "maxima dos modos (Mero: 2070-2210 m/s)")
        rho_b = spin('rho_b', 1000.0, 3500.0, 0, " kg/m3")
        right.addRow("αb (Vp efetivo do fundo):", vp_b)
        right.addRow("ρb (densidade do fundo):", rho_b)

        header(right, "Onda Scholte")
        sch_model = QComboBox()
        sch_model.addItem("Tabela f:c (picks)", 'table')
        sch_model.addItem("Modelo Vs(z) = Vs0 + g z", 'vs')
        sch_model.setCurrentIndex(max(0, sch_model.findData(cfg.get(P + 'sch_model'))))
        sch_table = QLineEdit(cfg.get(P + 'sch_table') or noise.SCHOLTE_TABLE_MERO)
        sch_table.setToolTip("Pares frequencia:velocidade de fase (Hz:m/s), "
                             "interpolados em log f. Padrao: linha 1281 de Mero")
        reset_tab = QPushButton("Mero")
        reset_tab.setToolTip("Volta a tabela da linha 1281 de Mero")
        reset_tab.clicked.connect(
            lambda: sch_table.setText(noise.SCHOLTE_TABLE_MERO))
        trow = QHBoxLayout()
        trow.addWidget(sch_table, 1)
        trow.addWidget(reset_tab)
        vs0 = spin('vs0', 20.0, 3500.0, 0, " m/s", tip="Vs no fundo do mar")
        vs_grad = spin('vs_grad', 0.0, 50.0, 2, " 1/s",
                       tip="Gradiente de Vs com a profundidade (m/s por m)")
        vs_max = spin('vs_max', 20.0, 4000.0, 0, " m/s",
                      tip="Vs maxima em profundidade")
        w_scholte = spin('w_scholte', 0.0, 10.0, 2, "",
                         tip="Peso da Scholte excitada diretamente (0 = sem)")
        coupling = QCheckBox("Acoplamento direto Edir,Sch ∝ e^(−2γh)")
        coupling.setChecked(bool(cfg.get(P + 'sch_coupling', True)))
        coupling.setToolTip("A Scholte e evanescente na agua: a fonte na "
                            "superficie so a excita perto do pico do microssismo")
        right.addRow("Dispersao cSch(fs):", sch_model)
        right.addRow("Tabela fs:cSch:", trow)
        right.addRow("Vs no fundo:", vs0)
        right.addRow("Gradiente de Vs:", vs_grad)
        right.addRow("Vs maxima:", vs_max)
        right.addRow("Peso da Scholte direta:", w_scholte)
        right.addRow("", coupling)
        conv_level = spin('conv_level', 0.0, 10.0, 2, "", "desligada",
                          tip="Scholte gerada pela conversao dos modos guiados "
                              "numa heterogeneidade lateral (acima do 1o corte)")
        conv_az = spin('conv_az', 0.0, 360.0, 1, " graus",
                       tip="De onde chega a Scholte convertida (Mero linha "
                           "1281: ESE = 112,5)")
        conv_spread = spin('conv_spread', 1.0, 180.0, 1, " graus")
        right.addRow("Scholte por conversao:", conv_level)
        right.addRow("  chega de:", conv_az)
        right.addRow("  espalhamento:", conv_spread)

        header(right, "Reverberacao vertical (opcional)")
        w_vert = spin('w_vert', 0.0, 10.0, 2, "", "desligada",
                      tip="Parte quase vertical (pre-critica) da fonte, "
                          "ressoando entre superficie e fundo em cada no")
        vert_c = spin('vert_c', 1500.0, 50000.0, 0, " m/s",
                      tip="Velocidade aparente horizontal (ondas ingremes)")
        right.addRow("Peso:", w_vert)
        right.addRow("Velocidade aparente:", vert_c)

        def update_sch(*_):
            tab = sch_model.currentData() == 'table'
            sch_table.setEnabled(tab)
            reset_tab.setEnabled(tab)
            for w in (vs0, vs_grad, vs_max):
                w.setEnabled(not tab)
            for w in (conv_az, conv_spread):
                w.setEnabled(conv_level.value() > 0)
            vert_c.setEnabled(w_vert.value() > 0)
            for w in (local_fmin, local_fmax, local_p):
                w.setEnabled(local_db.value() > -99)
        sch_model.currentIndexChanged.connect(update_sch)
        for w in (conv_level, w_vert, local_db):
            w.valueChanged.connect(update_sch)
        update_sch()

        info = QLabel()
        info.setWordWrap(True)
        outer.addWidget(info)

        def water_depth():
            if depth.value() > 0:
                return depth.value()
            return float(np.median(rcv['rz'])) if len(rcv['rz']) else 0.0

        def scholte_c(fq):
            try:
                return float(noise.scholteDispersion(
                    [fq], sch_model.currentData(), sch_table.text(), vs0.value(),
                    vs_grad.value(), vs_max.value())[0])
            except ValueError:
                return None

        def show_info(*_):
            H = water_depth()
            f2 = 2.0 / tp.value()
            txt = ["Microssismo em <b>f<sub>s</sub> = 2/T = %.3f Hz</b>" % f2]
            cut = noise.modeCutoffs(H, c_w.value(), vp_b.value(),
                                    n_modes.value(), fmax.value())
            if vp_b.value() <= c_w.value():
                txt.append("<font color='#c00000'>&alpha;<sub>b</sub> &lt;= &alpha;<sub>w</sub>: sem "
                           "modos guiados</font>")
            elif cut:
                txt.append("h = %.0f m: %d modo(s) guiado(s), cortes f<sub>n</sub> = %s Hz" % (
                    H, len(cut), ", ".join("%.2f" % x for x in cut[:8])
                    + (" ..." if len(cut) > 8 else "")))
            else:
                txt.append("h = %.0f m: nenhum corte f<sub>n</sub> abaixo de fmax" % H)
            cs = scholte_c(f2)
            if cs is None:
                txt.append("<font color='#c00000'>tabela da Scholte invalida "
                           "(use f:c, f:c, ...)</font>")
            else:
                e = float(noise.scholteCoupling(f2, cs, H, c_w.value()) ** 2)
                txt.append("Scholte em f<sub>s</sub>: c<sub>Sch</sub> = %.0f m/s "
                           "(&lambda; %.0f m); E<sub>dir,Sch</sub> = "
                           "e<sup>-2&gamma;h</sup> = %.0e" % (cs, cs / f2, e))
            if w_vert.value() > 0 and H > 0:
                rb = noise.bottomReflection(c_w.value(), rho_w.value(),
                                            vp_b.value(), rho_b.value())
                txt.append("reverberacao vertical: R<sub>b</sub> = %.2f, picos a "
                           "cada %.3f Hz, multiplas a cada %.2f s"
                           % (rb, c_w.value() / (2 * H), 2 * H / c_w.value()))
            n = len(rcv['ids'])
            mb = n * dur.value() * fs.value() * 4 / 1e6
            if rcv.get('lines_err'):
                txt.append("<font color='#c00000'>Linhas: %s</font>" % rcv['lines_err'])
            elif rcv['lines']:
                found = sorted(set(rcv['all_lines'].tolist()) & set(rcv['lines']))
                miss = sorted(set(rcv['lines']) - set(found))
                txt.append("Linhas %s" % (", ".join(map(str, found)) or '-') +
                           (" -- <font color='#c00000'>nao existem: %s</font>"
                            % ", ".join(map(str, miss[:10])) if miss else ""))
            txt.append("%d receptores x %.0f amostras = %.0f MB%s"
                       % (n, dur.value() * fs.value(), mb,
                          " -- <font color='#c00000'>grande demais (&gt; 2 GB)</font>"
                          if mb > 2000 else ""))
            info.setText("<i>" + "<br>".join(txt) + "</i>")
        for w in (tp, depth, c_w, vp_b, rho_w, rho_b, vs0, vs_grad, vs_max,
                  dur, fs, fmax, w_vert):
            w.valueChanged.connect(show_info)
        n_modes.valueChanged.connect(show_info)
        sch_model.currentIndexChanged.connect(show_info)
        sch_table.textChanged.connect(show_info)

        def on_receivers(_):
            set_receivers(rcv_combo.currentData())
            show_info()
        rcv_combo.currentIndexChanged.connect(on_receivers)

        def on_lines(_=None):
            select_lines()
            show_info()
        lines_edit.textChanged.connect(on_lines)
        show_info()

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel |
                                   QDialogButtonBox.RestoreDefaults, dlg)
        buttons.button(QDialogButtonBox.Ok).setText("Gerar")
        buttons.button(QDialogButtonBox.RestoreDefaults).setText("Padroes (Mero)")
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)

        def restore():
            D = noise.MICRO_DEFAULTS
            for key, w in (('hs1', hs1), ('az1', az1), ('hs2', hs2),
                           ('angle', angle), ('tp', tp), ('spread', spread),
                           ('iso', iso), ('primary', primary),
                           ('local_db', local_db), ('local_fmin', local_fmin),
                           ('local_fmax', local_fmax), ('local_p', local_p),
                           ('duration', dur), ('fs', fs), ('fmin', fmin),
                           ('fmax', fmax), ('snr', snr), ('c_w', c_w),
                           ('rho_w', rho_w), ('depth', depth),
                           ('w_water', w_water), ('vp_b', vp_b),
                           ('rho_b', rho_b), ('vs0', vs0), ('vs_grad', vs_grad),
                           ('vs_max', vs_max), ('w_scholte', w_scholte),
                           ('conv_level', conv_level), ('conv_az', conv_az),
                           ('conv_spread', conv_spread), ('w_vert', w_vert),
                           ('vert_c', vert_c)):
                w.setValue(D[key] or 0.0)
            n_modes.setValue(int(D['n_modes']))
            sch_model.setCurrentIndex(sch_model.findData(D['sch_model']))
            sch_table.setText(D['sch_table'])
            coupling.setChecked(bool(D['sch_coupling']))
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(restore)
        outer.addWidget(buttons)
        res = dlg.exec_()
        if res not in (QDialog.Accepted, PICK_LINE):
            return
        vals = dict(duration=dur.value(), fs=fs.value(), fmin=fmin.value(),
                    fmax=fmax.value(), hs1=hs1.value(), tp=tp.value(),
                    az1=az1.value(), angle=angle.value(), hs2=hs2.value(),
                    spread=spread.value(), iso=iso.value(),
                    primary=primary.value(), local_db=local_db.value(),
                    local_fmin=local_fmin.value(), local_fmax=local_fmax.value(),
                    local_p=local_p.value(), c_w=c_w.value(),
                    rho_w=rho_w.value(), depth=depth.value() or None,
                    vp_b=vp_b.value(), rho_b=rho_b.value(),
                    n_modes=n_modes.value(), w_water=w_water.value(),
                    sch_model=sch_model.currentData(), sch_table=sch_table.text(),
                    vs0=vs0.value(), vs_grad=vs_grad.value(),
                    vs_max=vs_max.value(), w_scholte=w_scholte.value(),
                    sch_coupling=coupling.isChecked(),
                    conv_level=conv_level.value(), conv_az=conv_az.value(),
                    conv_spread=conv_spread.value(), w_vert=w_vert.value(),
                    vert_c=vert_c.value(), snr=snr.value())
        cfg.update({P + k: v for k, v in vals.items()})
        cfg[P + 'version'] = noise.MICRO_VERSION
        cfg['receivers'] = self._receiverType(rcv['key'])
        cfg['receivers_file'] = self.dynDefs[rcv['key']]['file']
        cfg[P + 'lines'] = lines_edit.text().strip()
        self._saveParams()
        if res == PICK_LINE:            # back here after the click
            self.pickMicroseismLine()
            return
        ids, rx, ry, rz = rcv['ids'], rcv['rx'], rcv['ry'], rcv['rz']
        if rcv.get('lines_err'):
            QMessageBox.warning(self, title, "Linhas: %s" % rcv['lines_err'])
            return
        if len(ids) < 3:
            QMessageBox.warning(self, title, "Menos de 3 receptores com "
                                "profundidade em %s%s." % (
                                    self._title(rcv['key']),
                                    " nas linhas %s" % lines_edit.text()
                                    if rcv['lines'] else ""))
            return
        if fmax.value() <= fmin.value() or fmax.value() >= fs.value() / 2:
            QMessageBox.warning(self, title,
                "Banda invalida: precisa fmin < fmax < amostragem/2 (%.2f Hz)."
                % (fs.value() / 2))
            return
        if sch_model.currentData() == 'table':
            try:
                noise.parseScholteTable(sch_table.text())
            except ValueError as e:
                QMessageBox.warning(self, title, str(e))
                return
        if len(ids) * dur.value() * fs.value() * 4 > 2e9:
            QMessageBox.warning(self, title, "Grande demais (> 2 GB): reduza a "
                                "duracao ou a amostragem.")
            return
        base = self._noiseDir()
        if base is None:
            return
        out_dir = os.path.join(base, MICRO_DIR)
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, title, "Nao foi possivel criar %s:\n%s"
                                % (out_dir, e))
            return

        progress = QProgressDialog("Microssismo: somando as ondas planas nos "
                                   "receptores...", "Cancelar", 0, len(ids), self)
        progress.setWindowTitle(title)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()
        QApplication.processEvents()

        def on_progress(i, n):
            progress.setValue(i)
            QApplication.processEvents()
            return not progress.wasCanceled()

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            res = noise.simulateMicroseism(rx, ry, rz, progress=on_progress,
                                           n_az=int(cfg.get(P + 'n_az') or 72),
                                           **vals)
            if res is None:
                return
            traces, minfo = res
            stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            tag = 'prm_' if self._receiverType(rcv['key']) == 'prm_receivers' else ''
            if rcv['lines']:
                got = sorted(set(noise.lineObn(ids)[0].tolist()))
                tag += ('L%04d_' % got[0] if len(got) == 1 else
                        'L%04d-%04d_' % (got[0], got[-1]))
            path = os.path.join(out_dir, 'microssismo_%s%s.cseis' % (tag, stamp))
            meta = dict(vals, kind='microseism', c=vals['c_w'],
                        receivers=cfg['receivers'],
                        receivers_file=cfg['receivers_file'], created=stamp,
                        lines=sorted(set(noise.lineObn(ids)[0].tolist()))
                        if rcv['lines'] else None,
                        model_version=noise.MICRO_VERSION,
                        water_depth=minfo['depth'], mode_cutoffs=minfo['cutoffs'],
                        bottom_reflection=minfo['R_b'],
                        scholte_coupling_peak=minfo['coupling_peak'],
                        c_at_peak=minfo['c_at_peak'], wave_types=minfo['types'])
            noise.saveCseis(path, traces, ids, rx, ry, rz, vals['fs'], meta)
        except ValueError as e:
            QMessageBox.warning(self, title, str(e))
            return
        finally:
            progress.close()
            QApplication.restoreOverrideCursor()
        self._showMicroseismLines(rcv['key'], meta['lines'] or [], path)
        cfg['last_file'] = path
        self._saveParams()
        lines = [
            "Microssismo gerado (%s)." % ", ".join(minfo['types']),
            "Swell 1: Hs %.1f m de %.0f graus; swell 2: Hs %.1f m a %.0f graus "
            "do 1; Tp %.1f s -> pico em %.3f Hz"
            % (vals['hs1'], vals['az1'], vals['hs2'], vals['angle'], vals['tp'],
               minfo['f_peak']),
            "Mar local: %s" % ("desligado" if vals['local_db'] <= -99 else
                               "%.0f dB, %.2f-%.2f Hz, f^-%.1f"
                               % (vals['local_db'], vals['local_fmin'],
                                  vals['local_fmax'], vals['local_p'])),
            "Lamina d'agua: %.0f m; %d modo(s) guiado(s), cortes %s Hz"
            % (minfo['depth'], minfo['n_modes'],
               ", ".join("%.2f" % x for x in minfo['cutoffs'][:8]) or '-'),
            "Scholte no pico: acoplamento direto (energia) %.0e"
            % minfo['coupling_peak']]
        if minfo['c_at_peak']:
            lines.append("Velocidade de fase no pico: " + ", ".join(
                "%s %.0f m/s" % kv for kv in minfo['c_at_peak'].items()))
        lines += ["%d receptores (%s) x %.0f s a %.1f Hz"
                  % (len(ids), self._title(rcv['key']),
                     vals['duration'], vals['fs']),
                  "Arquivo: %s" % path]
        QMessageBox.information(self, title, "\n".join(lines))

    def _showNoiseLine(self, data, line, path, rec='OBN', master=None,
                       sources=None):
        """ Map layers of the receiver line chosen in Plotar ruido / VSG:
        'noise_line' = the receivers of `line` (None: removed), and
        'noise_line_master' = the master receiver (Plotar ruido, star) or
        the virtual sources (VSG, `sources` indices). """
        for key in ('noise_line', 'noise_line_master'):
            if key in self.layers:
                self._unloadLayer(key)
        if data is None or line is None:
            self.refreshCanvas()
            return
        lines, obns = noise.lineObn(data['ids'])
        sel = np.flatnonzero(lines == line)
        sel = sel[np.argsort(obns[sel])]
        fields = [('id', QVariant.String), ('linha', QVariant.Int),
                  ('receptor', QVariant.Int), ('profundidade', QVariant.Double)]

        def layer_of(idx):
            lay = self._memLayer('Point', fields)
            feats = []
            for i in idx:
                f = QgsFeature(lay.fields())
                f.setGeometry(QgsGeometry.fromPointXY(
                    QgsPointXY(float(data['x'][i]), float(data['y'][i]))))
                f.setAttributes([str(data['ids'][i]), int(lines[i]),
                                 int(obns[i]), float(data['z'][i])])
                feats.append(f)
            lay.dataProvider().addFeatures(feats)
            lay.updateExtents()
            return lay
        self._addGeneratedLayer(
            'noise_line', 'Linha %d -- %d %ss' % (line, len(sel), rec),
            layer_of(sel), path, 'point',
            style=dict(color=QColor('#e6007e'), size=3.0, shape='circle'))
        if master is not None:
            self._addGeneratedLayer(
                'noise_line_master', '%s mestre %d (linha %d)'
                % (rec, obns[master], line), layer_of([master]), path, 'point',
                style=dict(color=QColor('#ffd400'), size=6.0, shape='star'))
        elif sources:
            self._addGeneratedLayer(
                'noise_line_master', 'Fontes virtuais -- linha %d (%d)'
                % (line, len(sources)), layer_of(sources), path, 'point',
                style=dict(color=QColor('#007a3d'), size=4.5, shape='star'))
        self.refreshCanvas()

    def _memLayer(self, geom, fields):
        layer = QgsVectorLayer("%s?crs=%s" % (geom, self.projectCRS), 'mem', 'memory')
        layer.dataProvider().addAttributes(
            [QgsField(n, t) for n, t in fields])
        layer.updateFields()
        return layer

    def _showNoiseSource(self, src, path, kind, key='noise_source',
                         title='Fonte de ruido (modelada)', color='#d00000'):
        layer = self._memLayer('Point', [('tipo', QVariant.String),
                                         ('profundidade', QVariant.Double)])
        f = QgsFeature(layer.fields())
        f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(src[0], src[1])))
        f.setAttributes([kind, float(src[2]) if len(src) > 2 else None])
        layer.dataProvider().addFeatures([f])
        layer.updateExtents()
        self._addGeneratedLayer(key, title, layer, path, 'point',
                                style=dict(color=QColor(color), size=5.0,
                                           shape='star'))

    def computeNoiseDirection(self):
        """ Computation > Direcao do ruido: cross-correlation of every OBN
        with its nearest neighbours (whitened, stacked over segments),
        asymmetry causal/acausal -> one arrow per OBN pointing to the
        noise, overall azimuth and, from the correlation peak lags, the
        source position when it is close enough. """
        title = 'Direcao do ruido'
        cfg = self.noiseSettings
        dlg = QDialog(self)
        dlg.setWindowTitle("Direcao do ruido -- assimetria da correlacao")
        form = QFormLayout(dlg)
        file_edit = QLineEdit(cfg.get('last_file') or '')
        browse = QPushButton("...")
        row = QHBoxLayout()
        row.addWidget(file_edit, 1)
        row.addWidget(browse)

        browse.clicked.connect(lambda: self._pickNoiseFiles(dlg, file_edit))
        self._noiseFileChooser(form, file_edit, browse)

        def spin(val, lo, hi, dec, suffix, special=None):
            sb = QDoubleSpinBox()
            sb.setRange(lo, hi)
            sb.setDecimals(dec)
            sb.setSuffix(suffix)
            if special:
                sb.setSpecialValueText(special)
            sb.setValue(val)
            return sb
        fmin = spin(cfg['dir_fmin'] or 0.0, 0.0, 1000.0, 3, " Hz", "do arquivo")
        fmax = spin(cfg['dir_fmax'] or 0.0, 0.0, 2000.0, 3, " Hz", "do arquivo")
        band = QHBoxLayout()
        band.addWidget(fmin)
        band.addWidget(QLabel("a"))
        band.addWidget(fmax)
        form.addRow("Banda:", band)
        c = spin(cfg['dir_c'] or 0.0, 0.0, NOISE_C_RANGE[1], 0, " m/s", "do arquivo")
        form.addRow("Velocidade do som:", c)
        seg = spin(cfg['seg_len'], 1.0, 3600.0, 0, " s")
        seg.setToolTip("Janelas correlacionadas separadamente e empilhadas")
        form.addRow("Janela de correlacao:", seg)
        whiten = QCheckBox("Branqueamento espectral")
        whiten.setChecked(bool(cfg['whiten']))
        form.addRow("", whiten)
        k = QSpinBox()
        k.setRange(2, 50)
        k.setValue(int(cfg['k']))
        k.setToolTip("N vizinhos mais proximos + o mais proximo em cada um de N\n"
                     "setores de direcao (360/N graus) -- assim os pares cruzam\n"
                     "para as linhas vizinhas")
        form.addRow("Vizinhos por receptor:", k)
        dmax = spin(cfg['dmax'] or 0.0, 0.0, 1e6, 0, " m",
                    "automatica (alcanca a linha vizinha)")
        form.addRow("Distancia maxima do par:", dmax)
        sdepth = spin(cfg['dir_src_depth'], 0.0, 12000.0, 1, " m")
        sdepth.setToolTip("Usada so na estimativa da posicao (pelos atrasos)")
        form.addRow("Profundidade suposta da fonte:", sdepth)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dlg)
        buttons.button(QDialogButtonBox.Ok).setText("Calcular")
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)
        dlg.resize(560, dlg.sizeHint().height())
        if dlg.exec_() != QDialog.Accepted:
            return
        if not self._noiseCOk(self, title, c.value()):
            return
        path = file_edit.text().strip()
        cfg.update(last_file=path, dir_fmin=fmin.value() or None,
                   dir_fmax=fmax.value() or None, dir_c=c.value() or None,
                   seg_len=seg.value(), whiten=whiten.isChecked(), k=k.value(),
                   dmax=dmax.value() or None, dir_src_depth=sdepth.value())
        self._saveParams()
        try:
            data = self._loadNoiseData(path)
        except Exception as e:
            QMessageBox.warning(self, title, "Nao foi possivel ler %s:\n%s"
                                % (path, e))
            return
        meta = data['meta']
        lo, hi = self._noiseBand(meta, data['fs'], cfg['dir_fmin'],
                                 cfg['dir_fmax'])
        vel = cfg['dir_c'] or meta.get('c', 1500.0)

        progress = QProgressDialog("Correlacionando os pares de OBNs...",
                                   "Cancelar", 0, 100, self)
        progress.setWindowTitle(title)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()
        QApplication.processEvents()

        def on_progress(i, n):
            progress.setValue(int(100 * i / max(n, 1)))
            QApplication.processEvents()
            return not progress.wasCanceled()

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            res = noise.direction(data['traces'], data['x'], data['y'], data['z'],
                                  data['fs'], vel, lo, hi, cfg['seg_len'],
                                  cfg['whiten'], cfg['k'], cfg['dmax'],
                                  cfg['dir_src_depth'], progress=on_progress)
        except Exception as e:
            res = e
        finally:
            progress.close()
            QApplication.restoreOverrideCursor()
        if res is None:
            return
        if isinstance(res, Exception):
            QMessageBox.warning(self, title, "Falha no calculo:\n%s" % res)
            return
        self._showNoiseDirection(data, res, path)
        self.refreshCanvas()

        lines = ["Arquivo: %s" % self._noiseFilesLabel(path),
                 "%d receptores, %d pares (ate %.0f m), %d janela(s) de %.0f s, "
                 "banda %.1f-%.1f Hz, c = %.0f m/s"
                 % (len(data['ids']), len(res['pairs']), res['dmax'],
                    res['n_seg'], cfg['seg_len'], lo, hi, vel),
                 "",
                 "AZIMUTE DO RUIDO (do centro da malha): %.1f graus  "
                 "(coerencia %.2f)" % (res['azimuth'], res['azimuth_conf'])]
        if res['location'] is not None:
            lines.append("Posicao estimada (atrasos da correlacao): "
                         "X %.1f  Y %.1f  (residuo %.1f ms)"
                         % (res['location'] + (res['misfit'] * 1000,)))
        else:
            lines.append("Posicao: nao estimada (fonte longe da malha ou ajuste "
                         "ruim, residuo %.1f ms) -- vale so o azimute."
                         % (res['misfit'] * 1000))
        src = meta.get('source')
        if src:
            true_az = noise.azimuthFrom(res['centroid'], src)
            err = (res['azimuth'] - true_az + 180) % 360 - 180
            lines += ["", "Fonte modelada: X %.1f  Y %.1f  prof. %.1f m (%s)"
                      % (src[0], src[1], src[2],
                         noise.NOISE_TYPES.get(meta.get('kind'), meta.get('kind'))),
                      "Azimute verdadeiro: %.1f graus -- erro %+.1f graus"
                      % (true_az, err)]
            if res['location'] is not None:
                lines.append("Erro de posicao: %.1f m" % math.hypot(
                    res['location'][0] - src[0], res['location'][1] - src[1]))
        QMessageBox.information(self, title, "\n".join(lines))

    @staticmethod
    def _noiseCOk(parent, title, value):
        """ Sound speed of a noise dialog: 0 (= from the file) or within
        NOISE_C_RANGE; anything else (e.g. 2 m/s) makes the travel times
        meaningless -> warning, False. """
        lo, hi = NOISE_C_RANGE
        if value == 0 or lo <= value <= hi:
            return True
        QMessageBox.warning(parent, title,
            "Velocidade %.0f m/s fora da faixa aceita (%.0f-%.0f m/s).\n"
            "Com ela os tempos de percurso nao fazem sentido (mapa/setas "
            "aleatorios). Use ~1500 m/s (agua), a velocidade da onda "
            "(ex.: Scholte) ou zere o campo (\"do arquivo\")."
            % (value, lo, hi))
        return False

    def computeNoiseBeamforming(self):
        """ Computation > Beamforming do ruido: focused (near-field)
        Bartlett power over a grid around the receivers, for a source at the
        given depth (noise.beamSpectra + noise.beamform) -> raster
        NOISE/BeamForming/beamforming_<date>.gpkg + the highest peaks. Before computing,
        warns about spatial aliasing (receiver spacing vs lambda/2) and the
        estimated time. """
        title = 'Beamforming do ruido'
        cfg = self.noiseSettings
        dlg = QDialog(self)
        dlg.setWindowTitle("Beamforming do ruido -- mapa de potencia")
        form = QFormLayout(dlg)
        file_edit = QLineEdit(cfg.get('last_file') or '')
        browse = QPushButton("...")
        row = QHBoxLayout()
        row.addWidget(file_edit, 1)
        row.addWidget(browse)
        browse.clicked.connect(lambda: self._pickNoiseFiles(dlg, file_edit))
        self._noiseFileChooser(form, file_edit, browse)

        def spin(val, lo, hi, dec, suffix, special=None):
            sb = QDoubleSpinBox()
            sb.setRange(lo, hi)
            sb.setDecimals(dec)
            sb.setSuffix(suffix)
            if special:
                sb.setSpecialValueText(special)
            sb.setValue(val)
            return sb
        fmin = spin(cfg['dir_fmin'] or 0.0, 0.0, 1000.0, 3, " Hz", "do arquivo")
        fmax = spin(cfg['dir_fmax'] or 0.0, 0.0, 2000.0, 3, " Hz", "do arquivo")
        band = QHBoxLayout()
        band.addWidget(fmin)
        band.addWidget(QLabel("a"))
        band.addWidget(fmax)
        form.addRow("Banda:", band)
        c = spin(cfg['dir_c'] or 0.0, 0.0, NOISE_C_RANGE[1], 0, " m/s", "do arquivo")
        form.addRow("Velocidade do som:", c)
        seg = spin(cfg['seg_len'], 1.0, 3600.0, 0, " s")
        seg.setToolTip("Janelas analisadas separadamente e somadas (resolucao "
                       "em frequencia = 1/janela)")
        form.addRow("Janela:", seg)
        mode = QComboBox()
        mode.addItem("Picos mais fortes da banda (tons: broca, navio)", 'strong')
        mode.addItem("Espalhadas uniformemente na banda (banda larga)", 'uniform')
        mode.setCurrentIndex(max(0, mode.findData(cfg['beam_mode'])))
        form.addRow("Frequencias:", mode)
        nfreq = QSpinBox()
        nfreq.setRange(1, 256)
        nfreq.setValue(int(cfg['beam_nfreq']))
        nfreq.setToolTip("O tempo de calculo cresce na proporcao")
        form.addRow("Numero de frequencias:", nfreq)
        phase = QCheckBox("So a fase (cada receptor pesa igual)")
        phase.setChecked(bool(cfg['beam_phase']))
        form.addRow("", phase)
        sdepth = spin(cfg['dir_src_depth'], 0.0, 12000.0, 1, " m")
        form.addRow("Profundidade suposta da fonte:", sdepth)
        margin = spin(cfg['beam_margin'] or 0.0, 0.0, 1e6, 0, " m",
                      "automatica (25% da malha)")
        form.addRow("Margem alem dos receptores:", margin)
        cell = spin(cfg['beam_cell'] or 0.0, 0.0, 1e5, 1, " m",
                    "automatica (~150 celulas no lado maior)")
        form.addRow("Celula da grade:", cell)
        note = QLabel(
            "<i>Aliasing: receptores mais distantes que &lambda;/2 = c/(2f) "
            "geram maximos falsos. Antes de calcular o programa mostra as "
            "frequencias de aliasing da malha e o tempo estimado.</i>")
        note.setWordWrap(True)
        form.addRow(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dlg)
        buttons.button(QDialogButtonBox.Ok).setText("Continuar")
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)
        dlg.resize(600, dlg.sizeHint().height())
        if dlg.exec_() != QDialog.Accepted:
            return
        if not self._noiseCOk(self, title, c.value()):
            return
        path = file_edit.text().strip()
        cfg.update(last_file=path, dir_fmin=fmin.value() or None,
                   dir_fmax=fmax.value() or None, dir_c=c.value() or None,
                   seg_len=seg.value(), beam_mode=mode.currentData(),
                   beam_nfreq=nfreq.value(), beam_phase=phase.isChecked(),
                   dir_src_depth=sdepth.value(),
                   beam_margin=margin.value() or None,
                   beam_cell=cell.value() or None)
        self._saveParams()
        try:
            data = self._loadNoiseData(path)
        except Exception as e:
            QMessageBox.warning(self, title, "Nao foi possivel ler %s:\n%s"
                                % (path, e))
            return
        lo, hi, vel = self._noiseCorrParams(data)
        x, y, z = data['x'], data['y'], data['z']
        n, nt = data['traces'].shape
        fs = data['fs']
        if hi <= lo or hi >= fs / 2:
            QMessageBox.warning(self, title, "Banda invalida: %.1f-%.1f Hz "
                                "(amostragem %.0f Hz)." % (lo, hi, fs))
            return

        # grid
        span = max(float(x.max() - x.min()), float(y.max() - y.min()), 1.0)
        pad = cfg['beam_margin'] if cfg['beam_margin'] is not None else 0.25 * span
        x0, x1 = float(x.min()) - pad, float(x.max()) + pad
        y0, y1 = float(y.min()) - pad, float(y.max()) + pad
        step = cfg['beam_cell'] or max(x1 - x0, y1 - y0) / 150.0
        xs = np.arange(x0, x1 + step / 2, step)
        ys = np.arange(y0, y1 + step / 2, step)
        G = len(xs) * len(ys)
        if G > NOISE_BEAM_MAX_CELLS:
            QMessageBox.warning(self, title,
                "Grade grande demais: %d x %d = %d celulas (maximo %d).\n"
                "Aumente a celula ou reduza a margem."
                % (len(xs), len(ys), G, NOISE_BEAM_MAX_CELLS))
            return

        # aliasing + time: tell before computing
        d1, fa1, d2, fa2 = noise.aliasFrequencies(x, y, vel)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            rate = noise.beamRate()
        finally:
            QApplication.restoreOverrideCursor()
        n_seg = max(nt // max(int(cfg['seg_len'] * fs), 16), 1)
        F = cfg['beam_nfreq']
        secs = G * n * F / rate * (0.5 + n_seg / 12.0)
        lam = vel / hi
        alias = ["ALIASING ESPACIAL (precisa espacamento < lambda/2 = c/(2f)):",
                 "  na linha / entre vizinhos: %.0f m -> sem aliasing ate %.1f Hz"
                 % (d1, fa1)]
        if d2 is not None:
            alias.append("  entre linhas: %.0f m -> sem aliasing ate %.1f Hz"
                         % (d2, fa2))
        worst = fa2 if fa2 is not None else fa1
        if hi > worst:
            alias += ["  Banda %.1f-%.1f Hz (lambda minimo %.0f m): ACIMA do limite "
                      "-- espere maximos falsos" % (lo, hi, lam),
                      "  (faixas/lobulos repetidos, em geral paralelos as linhas).",
                      "  Fonte dentro da malha e varias frequencias atenuam os "
                      "falsos; confira com as setas da Direcao do ruido."]
        else:
            alias.append("  Banda %.1f-%.1f Hz: dentro do limite." % (lo, hi))

        def fmt_time(t):
            return ("%.0f s" % t) if t < 120 else ("%.1f min" % (t / 60.0))
        msg = "\n".join(alias + [
            "",
            "TEMPO DE CALCULO ESTIMADO: %s" % fmt_time(secs),
            "  %d receptores x %d frequencias x grade %d x %d (celula %.0f m)"
            % (n, F, len(xs), len(ys), step),
            "  (proporcional a receptores x frequencias x celulas; para reduzir:"
            " celula maior, menos frequencias ou margem menor)",
            "",
            "Calcular?"])
        if QMessageBox.question(self, title, msg, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.Yes) != QMessageBox.Yes:
            return

        base = self._noiseDir()
        if base is None:
            return
        out_dir = os.path.join(base, BEAM_DIR)
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, title, "Nao foi possivel criar %s:\n%s"
                                % (out_dir, e))
            return
        progress = QProgressDialog("Espectros dos receptores...", "Cancelar",
                                   0, 1000, self)
        progress.setWindowTitle(title)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()
        QApplication.processEvents()

        def prog(a, b):
            def f(i, n_):
                progress.setValue(int(a + (b - a) * i / max(n_, 1)))
                QApplication.processEvents()
                return not progress.wasCanceled()
            return f

        import time as _time
        t0 = _time.time()
        raster = None
        res = None
        QApplication.setOverrideCursor(Qt.WaitCursor)
        tmp = tempfile.mkdtemp(prefix='prm_beam_')
        key = 'noise_beam'
        prev = None
        try:
            sp = noise.beamSpectra(data['traces'], fs, lo, hi, cfg['seg_len'],
                                   F, cfg['beam_mode'], cfg['beam_phase'],
                                   progress=prog(0, 100))
            if sp is None:
                return
            freqs, U = sp
            progress.setLabelText("Beamforming: %d frequencias, %d celulas..."
                                  % (len(freqs), G))
            P = noise.beamform(x, y, z, freqs, U, xs, ys, vel,
                               cfg['dir_src_depth'], progress=prog(100, 990))
            if P is None:
                return
            peaks = noise.beamPeaks(P, xs, ys, 3)
            pmax = max(float(P.max()), 1e-12)
            Pdb = np.maximum(10.0 * np.log10(np.maximum(P, 1e-12) / pmax),
                             NOISE_BEAM_DB_FLOOR)
            progress.setLabelText("Gravando raster...")
            QApplication.processEvents()
            stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            raster_path = os.path.join(out_dir, 'beamforming_%s.gpkg' % stamp)
            if key in self.layers:
                prev = (self.styles.get(key), self.layerOrder.index(key),
                        self._isVisible(key))
                self._unloadLayer(key)
            bin_path = os.path.join(tmp, 'beam.bin')
            seafloor.writeEnviGrid(bin_path, Pdb.tolist(), xs.tolist(), ys.tolist(),
                                   float(step),
                                   crs_wkt=QgsCoordinateReferenceSystem(
                                       self.projectCRS).toWkt())
            tmp_layer = QgsRasterLayer(bin_path, 'tmp', 'gdal')
            if tmp_layer.isValid() and seafloor.writeRasterLayerAsGpkg(
                    tmp_layer, raster_path, 'beamforming'):
                raster = QgsRasterLayer(raster_path, 'raster', 'gdal')
                if not raster.isValid():
                    raster = None
            del tmp_layer
            res = (freqs, P, peaks, raster_path)
        except Exception as e:
            QMessageBox.warning(self, title, "Falha no calculo:\n%s" % e)
            return
        finally:
            progress.close()
            QApplication.restoreOverrideCursor()
            shutil.rmtree(tmp, ignore_errors=True)
        freqs, P, peaks, raster_path = res
        if raster is None:
            QMessageBox.warning(self, title,
                "Nao foi possivel gravar o raster:\n%s" % raster_path)
            return
        self._addGeneratedLayer(key, 'Beamforming do ruido (dB do pico)', raster,
                                raster_path, 'raster', prev, top=False,
                                beam=True, zrange=(NOISE_BEAM_DB_FLOOR, 0.0),
                                cell=step)
        layer = self._memLayer('Point', [('ordem', QVariant.Int),
                                         ('potencia', QVariant.Double),
                                         ('relativa', QVariant.Double)])
        feats = []
        for r, (px, py, v) in enumerate(peaks, 1):
            f = QgsFeature(layer.fields())
            f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(px, py)))
            f.setAttributes([r, round(v, 4), round(v / pmax, 3)])
            feats.append(f)
        layer.dataProvider().addFeatures(feats)
        layer.updateExtents()
        self._addGeneratedLayer('noise_beam_peaks',
                                'Fonte de ruido (beamforming, picos)', layer,
                                raster_path, 'point',
                                style=dict(color=QColor('#ff6f00'), size=4.5,
                                           shape='star'))
        src = data['meta'].get('source')
        if src:
            self._showNoiseSource(src, path, data['meta'].get('kind', ''))
        self.refreshCanvas()

        lines = ["Arquivo: %s" % self._noiseFilesLabel(path),
                 "%d receptores, %d janela(s) de %.0f s, c = %.0f m/s, fonte a "
                 "%.0f m de profundidade" % (n, U.shape[2], cfg['seg_len'], vel,
                                             cfg['dir_src_depth']),
                 "Frequencias (%d): %s%s" % (
                     len(freqs), ", ".join("%.2f" % f_ for f_ in freqs[:12]),
                     " ..." if len(freqs) > 12 else ""),
                 "Grade %d x %d, celula %.0f m -- %s"
                 % (len(xs), len(ys), step, fmt_time(_time.time() - t0)),
                 "", "PICOS (potencia 0..1; 1 = todos os receptores em fase):"]
        for r, (px, py, v) in enumerate(peaks, 1):
            lines.append("  %d) X %.1f  Y %.1f   P = %.3f  (%.1f dB)"
                         % (r, px, py, v, 10 * math.log10(
                             max(v, 1e-12) / max(peaks[0][2], 1e-12))))
        if len(peaks) > 1 and peaks[1][2] > 0:
            ratio = peaks[0][2] / peaks[1][2]
            lines.append("  pico 1 / pico 2 = %.1f %s" % (
                ratio, "(pico bem definido)" if ratio >= 2 else
                "(AMBIGUO: aliasing ou mais de uma fonte -- confira)"))
        if hi > worst:
            lines += ["", "Atencao: banda acima do limite de aliasing (%.1f Hz)."
                      % worst]
        if src:
            lines += ["", "Fonte modelada: X %.1f  Y %.1f -- erro do pico 1: %.1f m"
                      % (src[0], src[1], math.hypot(peaks[0][0] - src[0],
                                                    peaks[0][1] - src[1]))]
        lines.append("Raster: %s (potencia em dB relativa ao pico 1, %.0f a 0 dB)"
                     % (raster_path, NOISE_BEAM_DB_FLOOR))
        QMessageBox.information(self, title, "\n".join(lines))

    def _showNoiseDirection(self, data, res, path):
        """Layers: one arrow per OBN, the overall azimuth from the array
        centre, the estimated source (and the modelled one, if any)."""
        x, y = data['x'], data['y']
        span = max(float(x.max() - x.min()), float(y.max() - y.min()), 1.0)
        step = noise.medianSpacing(x, y)
        arrows = self._memLayer('LineString', [
            ('id', QVariant.String), ('azimute', QVariant.Double),
            ('coerencia', QVariant.Double)])
        feats = []
        for i, (v, q) in enumerate(zip(res['node_vec'], res['node_conf'])):
            nv = math.hypot(v[0], v[1])
            if nv == 0:
                continue
            L = step * (0.3 + 0.7 * float(q))
            p0 = QgsPointXY(float(x[i]), float(y[i]))
            p1 = QgsPointXY(p0.x() + L * v[0] / nv, p0.y() + L * v[1] / nv)
            f = QgsFeature(arrows.fields())
            f.setGeometry(QgsGeometry.fromPolylineXY([p0, p1]))
            f.setAttributes([str(data['ids'][i]),
                             round(math.degrees(math.atan2(v[0], v[1])) % 360, 1),
                             round(float(q), 3)])
            feats.append(f)
        arrows.dataProvider().addFeatures(feats)
        arrows.updateExtents()
        self._addGeneratedLayer('noise_arrows', 'Direcao do ruido (por OBN)',
                                arrows, path, 'line', arrows=True,
                                style=dict(color=QColor('#c2185b'), width=0.5))

        cx, cy = res['centroid']
        az = math.radians(res['azimuth'])
        L = span * 0.75
        line = self._memLayer('LineString', [('azimute', QVariant.Double),
                                             ('coerencia', QVariant.Double)])
        f = QgsFeature(line.fields())
        f.setGeometry(QgsGeometry.fromPolylineXY([
            QgsPointXY(cx, cy),
            QgsPointXY(cx + L * math.sin(az), cy + L * math.cos(az))]))
        f.setAttributes([round(res['azimuth'], 1), round(res['azimuth_conf'], 3)])
        line.dataProvider().addFeatures([f])
        line.updateExtents()
        self._addGeneratedLayer('noise_azimuth', 'Azimute do ruido (malha)',
                                line, path, 'line', arrows=True,
                                style=dict(color=QColor('#6a1b9a'), width=1.2))

        if res['location'] is not None:
            self._showNoiseSource(res['location'], path, 'estimada',
                                  key='noise_estimate',
                                  title='Fonte de ruido (estimada)',
                                  color='#00a0d0')
        elif 'noise_estimate' in self.layers:
            self._unloadLayer('noise_estimate')
        src = data['meta'].get('source')
        if src:
            self._showNoiseSource(src, path, data['meta'].get('kind', ''))

    # ------------------------------------------------------------------
    # Modelagem de Ruido > Plotar ruido (toolbar): SeaView
    # ------------------------------------------------------------------
    def _seaviewExecutable(self, ask=False):
        """ seaview.sh (OpenSeaSeis): the saved one (Preferences > Caminho
        do seaview.sh...), else found on PATH, else asked once and saved
        -- same as nodesqc. ask=True always opens the file dialog. """
        cur = self.noiseSettings.get('seaview') or ''
        if not ask:
            if cur and os.path.isfile(cur):
                return cur
            for name in ('seaview.sh', 'seaview'):
                found = shutil.which(name)
                if found:
                    return found
        start = cur if cur and os.path.exists(cur) else os.path.expanduser('~')
        path, _ = QFileDialog.getOpenFileName(
            self, 'Onde esta o seaview.sh (OpenSeaSeis)?', start,
            'seaview (seaview.sh seaview);;Todos os arquivos (*)',
            options=QFileDialog.DontUseNativeDialog)
        if not path:
            return None
        self.noiseSettings['seaview'] = path
        self._saveParams()
        return path

    def launchSeaView(self):
        """Toolbar 'SV': start SeaView with no file, as a separate process."""
        exe = self._seaviewExecutable()
        if not exe:
            return False
        if os.access(exe, os.X_OK):
            program, args = exe, []
        else:
            program, args = '/bin/bash', [exe]
        wd = self.output_dir if getattr(self, 'output_dir', None) and \
            os.path.isdir(self.output_dir) else os.path.expanduser('~')
        ok = QProcess.startDetached(program, args, wd)
        if isinstance(ok, tuple):
            ok = ok[0]
        if ok:
            self.statusbar.showMessage("SeaView aberto (%s)" % exe, 10000)
            return True
        QMessageBox.warning(self, 'SeaView',
            "Nao foi possivel iniciar o SeaView:\n%s\n\nConfira o caminho em "
            "Preferences > Caminho do seaview.sh..." % program)
        return False

    def _openSeaView(self, path):
        """Open a .cseis in SeaView as a separate process (app stays free)."""
        exe = self._seaviewExecutable()
        if not exe:
            QMessageBox.information(self, 'SeaView',
                "Arquivo gravado (SeaView nao encontrado):\n%s" % path)
            return False
        if os.access(exe, os.X_OK):
            program, args = exe, [path]
        else:
            program, args = '/bin/bash', [exe, path]
        ok = QProcess.startDetached(program, args, os.path.dirname(path))
        if isinstance(ok, tuple):
            ok = ok[0]
        if ok:
            self.statusbar.showMessage("SeaView: %s" % path, 10000)
            return True
        QMessageBox.warning(self, 'SeaView',
            "Nao foi possivel iniciar o SeaView:\n%s %s\n\nConfira o caminho em "
            "Preferences > Caminho do seaview.sh...\n\nO arquivo foi gravado em:\n%s"
            % (program, " ".join(args), path))
        return False

    def plotNoise(self, data_file=None, sel_key=None, start_select=False,
                  use_sel=False, fixed_line=None):
        """ Toolbar/Modelagem de Ruido > Plotar ruido: the traces
        of one receiver line (or all) of the noise/data file(s) -> .cseis in
        NOISE/PLOT -> SeaView, optionally band-pass filtered. No
        correlation here: that is the VSG (interferometria).
        data_file: LAYER ORDER > Plotar dado -- that file, nothing to choose;
        its map layer (sel_key, found from the file when None) also offers
        the nodes selected on the map (start_select: the selection tool
        starts at once; use_sel: the selection is the initial choice). """
        title = 'Plotar dado' if data_file else 'Plotar ruido'
        if fixed_line is not None:
            title = 'Plotar ruido -- linha %d' % fixed_line
        cfg = self.noiseSettings
        if data_file and sel_key is None:
            sel_key = next((k for k, d in self.dynDefs.items()
                            if d.get('data') and d.get('file') == data_file), None)
        if not data_file:
            sel_key = None
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        form = QFormLayout(dlg)
        file_edit = QLineEdit(data_file or cfg.get('last_file') or '')
        browse = QPushButton("...")
        if data_file:
            form.addRow("Dado:", QLabel(self._noiseFilesLabel(data_file)))
        else:
            row = QHBoxLayout()
            row.addWidget(file_edit, 1)
            row.addWidget(browse)
            self._noiseFileChooser(form, file_edit, browse)
        line_box = QComboBox()
        sel_btn = QPushButton("Selecionar no mapa")
        sel_btn.setToolTip("Escolher os nodes no mapa: arrastar = retangulo "
                           "(troca a selecao), Ctrl+arrastar soma, Shift+arrastar "
                           "tira, clique num node liga/desliga")
        if fixed_line is not None:          # line chosen on the map (arrow tool)
            line_box.setParent(dlg)
            line_box.hide()
            sel_btn.setParent(dlg)
            sel_btn.hide()
        elif sel_key:
            lrow = QHBoxLayout()
            lrow.addWidget(line_box, 1)
            lrow.addWidget(sel_btn)
            form.addRow("Linha / nodes:", lrow)
            sel_btn.clicked.connect(lambda: self.startDataSelect(sel_key))
        else:
            form.addRow("Linha:", line_box)
        info = QLabel("")
        info.setWordWrap(True)
        form.addRow("", info)

        def sel_text():
            return "Nodes selecionados no mapa (%d)" % len(
                self._dataSel.get(sel_key) or ())

        def spin(val, hi):
            sb = QDoubleSpinBox()
            sb.setRange(0.0, hi)
            sb.setDecimals(3)
            sb.setSuffix(" Hz")
            sb.setSpecialValueText("sem filtro")
            sb.setValue(val)
            return sb
        fmin = spin(cfg.get('plot_fmin') or 0.0, 1000.0)
        fmax = spin(cfg.get('plot_fmax') or 0.0, 2000.0)
        band = QHBoxLayout()
        band.addWidget(fmin)
        band.addWidget(QLabel("a"))
        band.addWidget(fmax)
        form.addRow("Filtro passa-banda:", band)
        form.addRow("", QLabel("Os dois em zero = sem filtro."))
        detrend = QCheckBox("Remover media e tendencia linear de cada traco (DC)")
        detrend.setChecked(bool(cfg.get('plot_detrend', True)))
        detrend.setToolTip("Hidrofones com nivel DC (ex.: PRM .h5, media ~-4.8 e "
                           "desvio ~0.8) aparecem como faixas cheias no SeaView "
                           "sem isto. Desligado e sem filtro = tracos exatamente "
                           "como estao no arquivo.")
        form.addRow("", detrend)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Close, dlg)
        buttons.button(QDialogButtonBox.Ok).setText("Plotar")
        buttons.accepted.connect(lambda: do_plot())
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)

        state = dict(path=None, data=None, lines=None, rec='OBN')

        def load():
            path = file_edit.text().strip()
            if path == state['path']:
                return state['data'] is not None
            state.update(path=path, data=None)
            line_box.blockSignals(True)
            line_box.clear()
            line_box.blockSignals(False)
            if not self._noisePaths(path) or not all(
                    os.path.isfile(p) for p in self._noisePaths(path)):
                info.setText("Escolha o arquivo (.cseis de ruido modelado, de "
                             "DATA ou .npz antigo).")
                return False
            try:
                data = self._loadNoiseData(path, mmap=True)
            except Exception as e:
                info.setText("Nao foi possivel ler o arquivo: %s" % e)
                return False
            lines, _ = noise.lineObn(data['ids'])
            state.update(data=data, lines=lines,
                         rec='PRM' if data['meta'].get('receivers') == 'prm_receivers'
                         else 'OBN')
            line_box.blockSignals(True)
            if sel_key:
                line_box.addItem(sel_text(), 'sel')
            line_box.addItem("Todas (um arquivo, ordenado por linha)", None)
            for ln in sorted(set(lines.tolist())):
                line_box.addItem("Linha %d (%d %ss)" % (ln, int((lines == ln).sum()),
                                                        state['rec']), ln)
            want = cfg.get('plot_line') if fixed_line is None else fixed_line
            if sel_key and (use_sel or start_select):
                want = 'sel'
            i = line_box.findData(want) if want is not None else -1
            first = 2 if sel_key else 1
            line_box.setCurrentIndex(i if i >= 0 else min(first, line_box.count() - 1))
            line_box.blockSignals(False)
            show_line()
            n, nt = data['traces'].shape
            txt = "%d receptores, %.0f s a %g Hz (Nyquist %.3g Hz)" % (
                n, nt / data['fs'], data['fs'], data['fs'] / 2.0)
            meta = data['meta']
            if meta.get('fmin') is not None and meta.get('fmax') is not None:
                txt += "; banda do arquivo %.3g-%.3g Hz" % (meta['fmin'], meta['fmax'])
            info.setText(txt)
            return True

        def show_line(*_):
            if state['data'] is not None:
                ln = line_box.currentData()
                self._showNoiseLine(state['data'], None if ln == 'sel' else ln,
                                    state['path'], state['rec'])

        def sel_changed(key):
            # the selection on the map changed: count, and choose it
            if key != sel_key:
                return
            try:
                i = line_box.findData('sel')
                if i < 0:
                    return
                line_box.setItemText(i, sel_text())
                if self._dataSel.get(sel_key) and line_box.currentIndex() != i:
                    line_box.setCurrentIndex(i)
            except RuntimeError:            # dialog already deleted
                if sel_changed in self._dataSelListeners:
                    self._dataSelListeners.remove(sel_changed)

        def pick():
            if self._pickNoiseFiles(dlg, file_edit):
                load()
        browse.clicked.connect(pick)
        file_edit.editingFinished.connect(load)
        line_box.currentIndexChanged.connect(show_line)

        def do_plot():
            if not load():
                QMessageBox.warning(dlg, title, info.text() or "Arquivo invalido.")
                return
            fs = state['data']['fs']
            nyq = fs / 2.0
            lo, hi = fmin.value(), fmax.value()
            if lo or hi:
                lo, hi = self._noiseBand({}, fs, lo, hi)
                if not 0 < lo < hi <= nyq:
                    QMessageBox.warning(dlg, title,
                        "Filtro %.3f-%.3f Hz invalido para este arquivo: precisa "
                        "0 < fmin < fmax <= %.3g Hz (metade da amostragem de %g Hz). "
                        "Zere os dois para plotar sem filtro."
                        % (lo, hi, nyq, fs))
                    return
            ln = line_box.currentData()
            only = None
            if ln == 'sel':
                only = set(self._dataSel.get(sel_key) or ())
                if not only:
                    QMessageBox.warning(dlg, title,
                        "Nenhum node selecionado: clique em <b>Selecionar no "
                        "mapa</b> e arraste um retangulo sobre os nodes (ou "
                        "clique neles).")
                    return
                ln = None
            else:
                cfg['plot_line'] = ln
            cfg.update(last_file=state['path'],
                       plot_fmin=fmin.value() or None, plot_fmax=fmax.value() or None,
                       plot_detrend=detrend.isChecked())
            self._saveParams()
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                out = self._noiseTracesCseis(state['data'], state['path'], ln,
                                             (lo, hi) if (lo or hi) else None,
                                             detrend.isChecked(), only=only)
            except Exception as e:
                QApplication.restoreOverrideCursor()
                QMessageBox.warning(dlg, title, "Falha:\n%s" % e)
                return
            QApplication.restoreOverrideCursor()
            self._openSeaView(out)

        load()
        dlg.resize(620, dlg.sizeHint().height())
        # non-modal: the map stays usable meanwhile
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        old = getattr(self, '_plotNoiseDlg', None)
        if old is not None:
            try:
                old.close()
            except RuntimeError:
                pass
        self._plotNoiseDlg = dlg
        if sel_key:
            self._dataSelListeners.append(sel_changed)

            def closed(*_):
                if sel_changed in self._dataSelListeners:
                    self._dataSelListeners.remove(sel_changed)
                self.stopDataSelect()
            dlg.finished.connect(closed)
            if start_select:
                self.startDataSelect(sel_key)
        dlg.show()
        return dlg

    # -------------------------------------- Selecionar linha (arrow tool)
    def _dataLayerFiles(self, key):
        return [q for q in self._noisePaths(self.dynDefs.get(key, {}).get('file') or '')
                if os.path.isfile(q)]

    def setSelMode(self, mode, activate=True):
        """ Arrow tool mode: 'line' (a click = the line of the node; Ctrl
        adds/removes lines), 'rect' / 'circle' (drag = area; Ctrl adds,
        Shift removes). An area selection only serves the Supergather. """
        mode = mode if mode in dict(SEL_MODES) else 'line'
        if getattr(self.tool_linesel, 'mode', None) != mode:
            self._clearLineSel()
        self.tool_linesel.mode = mode
        for m, a in self.selModeActs.items():
            a.setChecked(m == mode)
        name = {'line': 'linha', 'rect': 'retangulo', 'circle': 'circulo',
                'spiral': 'espiral de Fibonacci'}[mode]
        self.actionLineSel.setText('Selecionar (%s)' % name)
        self.actionLineSel.setToolTip(
            'Selecionar por %s -- %s; botao direito no mapa: menu; no icone: modo'
            % (name, 'clique num receptor (Ctrl soma linhas)' if mode == 'line'
               else 'clique no OBN central' if mode == 'spiral'
               else 'arraste a area (Ctrl soma, Shift tira)'))
        if activate:
            self.map_canvas.setMapTool(self.tool_linesel)
            self._syncToolChecks()

    def _lineSelClicked(self, point, button, mods=0):
        """ Arrow tool click: left = (line mode) select the line of the
        nearest data node, Ctrl toggles it in the selection; right = menu
        (in line mode a click on another line selects it first). """
        mode = self.tool_linesel.mode
        hit = self._nearestDataNode(point)
        ctrl = bool(int(mods) & int(Qt.ControlModifier))
        if button == Qt.RightButton:
            if mode == 'line' and hit is not None and not (
                    self._lineSel and self._lineSel['key'] == hit[0]
                    and hit[1] in self._lineSel['lines']):
                self._selectLine(*hit)
            self._lineSelMenu()
            return
        if mode == 'spiral':
            hf = self._nearestDataFeature(point)
            if hf is None:
                self.statusbar.showMessage("Clique num OBN do dado carregado (centro da "
                                           "espiral)", 6000)
                return
            self._spiralDialog(*hf)
            return
        if mode != 'line':
            if hit is None and not ctrl:
                self._clearLineSel()
            return
        if hit is None:
            if not ctrl:
                self._clearLineSel()
                self.statusbar.showMessage("Nenhum receptor de dado perto do clique "
                                           "(carregue com Load Data)", 6000)
            return
        if ctrl and self._lineSel and self._lineSel['key'] == hit[0]:
            lines = set(self._lineSel['lines']) ^ {hit[1]}
            if not lines:
                self._clearLineSel()
                return
            self._selectLines(hit[0], lines)
        else:
            self._selectLine(*hit)

    def _areaSelected(self, geom, mods):
        """ Arrow tool rect/circle: the data nodes inside -> selection
        (Ctrl adds, Shift removes). """
        mods = int(mods)
        keys = [k for k, d in self.dynDefs.items() if d.get('data') and k in self.layers
                and 'linha' in self.layers[k].fields().names()]
        if self._lineSel and self._lineSel['key'] in keys:      # keep the same layer
            keys.remove(self._lineSel['key'])
            keys.insert(0, self._lineSel['key'])
        root = QgsProject.instance().layerTreeRoot()
        eng = QgsGeometry(geom)
        for key in keys:
            lay = self.layers[key]
            node = root.findLayer(lay.id())
            if node is not None and not node.isVisible():
                continue
            req = QgsFeatureRequest().setFilterRect(geom.boundingBox())
            fids = {f.id() for f in lay.getFeatures(req) if eng.contains(f.geometry())}
            if not fids and not (self._lineSel and self._lineSel['key'] == key):
                continue
            cur = set(self._lineSel['fids']) if self._lineSel and \
                self._lineSel['key'] == key else set()
            if mods & int(Qt.ShiftModifier):
                cur -= fids
            elif mods & int(Qt.ControlModifier):
                cur |= fids
            else:
                cur = fids
            if not cur:
                self._clearLineSel()
            else:
                self._setSelection(key, cur, 'area')
            return
        if not (mods & (int(Qt.ControlModifier) | int(Qt.ShiftModifier))):
            self._clearLineSel()
        self.statusbar.showMessage("Nenhum receptor de dado na area", 6000)

    def _nearestDataNode(self, point):
        """ (layer key, line) of the data node nearest to point, or None. """
        tol = 10 * self.map_canvas.mapUnitsPerPixel()
        best, bd = None, None
        root = QgsProject.instance().layerTreeRoot()
        for key, d in self.dynDefs.items():
            lay = self.layers.get(key)
            if not d.get('data') or lay is None or 'linha' not in lay.fields().names():
                continue
            node = root.findLayer(lay.id())
            if node is not None and not node.isVisible():
                continue
            rect = QgsRectangle(point.x() - tol, point.y() - tol,
                                point.x() + tol, point.y() + tol)
            for f in lay.getFeatures(QgsFeatureRequest().setFilterRect(rect)):
                q = f.geometry().asPoint()
                dd = math.hypot(q.x() - point.x(), q.y() - point.y())
                if dd <= tol and (bd is None or dd < bd):
                    best, bd = (key, int(f['linha'])), dd
        return best

    def _selectLine(self, key, line):
        self._selectLines(key, {line})

    def _selectLines(self, key, lines):
        lay = self.layers[key]
        fids = {f.id() for f in lay.getFeatures() if f['linha'] in lines}
        self._setSelection(key, fids, 'line')

    def _setSelection(self, key, fids, mode):
        """ The selected nodes (feature ids of data layer `key`): drawn
        (layer selection, yellow), described in the box at the bottom-right
        and kept for the right-click menu. """
        lay = self.layers[key]
        names = lay.fields().names()
        nf = 'node' if 'node' in names else ('receptor' if 'receptor' in names else None)
        feats = list(lay.getFeatures(QgsFeatureRequest().setFilterFids(list(fids))))
        lines = sorted({int(f['linha']) for f in feats})
        bases = {str(f['arquivo']) for f in feats if 'arquivo' in names and f['arquivo']}
        files = self._dataLayerFiles(key)
        lfiles = [q for q in files if os.path.basename(q) in bases] if bases else files
        for k2, l2 in self.layers.items():          # one selection at a time
            if k2 != key and self.dynDefs.get(k2, {}).get('data'):
                l2.removeSelection()
        lay.selectByIds(list(fids))
        rec = 'PRMs' if self.dynDefs[key].get('title', '').startswith('Dado PRM') else 'OBNs'
        nodes = [(int(f['linha']), int(f[nf]) if nf else 0) for f in feats]
        self._lineSel = dict(key=key, mode=mode, lines=lines, fids=set(fids), spiral=None,
                             nodes=sorted(nodes), line=lines[0] if len(lines) == 1 else None,
                             files=lfiles or files, all_files=files, n=len(feats), rec=rec)
        self._showLineInfo(lay, list(fids))
        if mode == 'line' and len(lines) == 1:
            msg = "Linha %d selecionada (%d %s). Botao direito: Plotar ruido / VSG / " \
                  "Supergather." % (lines[0], len(feats), rec)
        else:
            msg = "%d %s selecionados em %d linha(s). Botao direito: Supergather." % (
                len(feats), rec, len(lines))
        self.statusbar.showMessage(msg, 15000)
        self.refreshCanvas()

    def _showLineInfo(self, lay, ids):
        """ Box at the bottom-right of the map: the selection. """
        sel = self._lineSel
        names = lay.fields().names()
        nf = 'node' if 'node' in names else ('receptor' if 'receptor' in names else None)
        feats = list(lay.getFeatures(QgsFeatureRequest().setFilterFids(ids)))
        wf = next((n for n in ('lamina_dagua', 'profundidade') if n in names), None)
        z = [abs(float(f[wf])) for f in feats if wf and f[wf] not in (None, '') and f[wf] == f[wf]]
        if sel['mode'] == 'line' and len(sel['lines']) == 1:
            pairs = sorted([((int(f[nf]) if nf and f[nf] is not None else 0),
                             f.geometry().asPoint()) for f in feats], key=lambda t: t[0])
            nodes = [n for n, _ in pairs] if nf else []
            pts = [q for _, q in pairs]
            rows = ["<b style='font-size:13pt'>Linha %d</b>" % sel['line'],
                    "%d %s%s" % (sel['n'], sel['rec'],
                                 " (node %d a %d)" % (nodes[0], nodes[-1]) if nodes else "")]
            if len(pts) > 1:
                a, b = pts[0], pts[-1]
                ln = math.hypot(b.x() - a.x(), b.y() - a.y())
                az = math.degrees(math.atan2(b.x() - a.x(), b.y() - a.y())) % 360.0
                sp = [math.hypot(pts[i + 1].x() - pts[i].x(), pts[i + 1].y() - pts[i].y())
                      for i in range(len(pts) - 1)]
                rows.append("Comprimento %.1f km, azimute %.0f&deg;, espacamento %.0f m"
                            % (ln / 1000.0, az, float(np.median(sp))))
            if z:
                rows.append("Lamina d'agua %.0f a %.0f m" % (min(z), max(z)))
            for q in sel['files'][:2]:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        tr, fs, _h = noise.readCseis(q, mmap=True, headers=False)
                    rows.append("%s: %.2f h a %g Hz" % (os.path.basename(q),
                                                         tr.shape[1] / fs / 3600.0, fs))
                except Exception:
                    rows.append(os.path.basename(q))
            rows.append("<span style='color:#606060'>Botao direito: Plotar ruido / VSG / "
                        "Supergather</span>")
        else:
            how = {'line': 'linhas', 'rect': 'retangulo', 'circle': 'circulo',
                   'spiral': 'espiral'}[
                'line' if sel['mode'] == 'line' else self.tool_linesel.mode]
            per = {}
            for ln, _n in sel['nodes']:
                per[ln] = per.get(ln, 0) + 1
            xs = [f.geometry().asPoint().x() for f in feats]
            ys = [f.geometry().asPoint().y() for f in feats]
            rows = ["<b style='font-size:13pt'>Selecao por %s</b>" % how,
                    "%d %s em %d linha(s)" % (sel['n'], sel['rec'], len(per)),
                    ", ".join("L%d: %d" % kv for kv in sorted(per.items())[:8])
                    + (" ..." if len(per) > 8 else "")]
            if len(xs) > 1:
                rows.append("Area %.1f x %.1f km" % ((max(xs) - min(xs)) / 1000.0,
                                                    (max(ys) - min(ys)) / 1000.0))
            if sel.get('spiral'):
                rows[0] = "<b style='font-size:13pt'>%s</b>" % sel['spiral']
            if len(xs) > 1:
                xa, ya = np.array(xs), np.array(ys)
                ia, ib = np.triu_indices(len(xa), 1)
                dd = np.hypot(xa[ib] - xa[ia], ya[ib] - ya[ia])
                az = np.degrees(np.arctan2(xa[ib] - xa[ia], ya[ib] - ya[ia])) % 180.0
                cov = len(set((az // 10).astype(int).tolist())) / 18.0
                rows.append("%d pares: distancias %.1f a %.1f km (mediana %.1f); "
                            "azimutes em %d%% das classes de 10&deg;"
                            % (len(dd), dd.min() / 1000.0, dd.max() / 1000.0,
                               np.median(dd) / 1000.0, round(100 * cov)))
            if z:
                rows.append("Lamina d'agua %.0f a %.0f m" % (min(z), max(z)))
            rows.append("<span style='color:#606060'>Botao direito: Supergather"
                        "%s</span>" % ("" if sel['mode'] == 'line' else
                                       " (Plotar ruido e VSG: selecao por linha)"))
        self.lineInfo.setText("<br>".join(rows))
        self.lineInfo.adjustSize()
        self.lineInfo.show()
        self.lineInfo.raise_()
        self._positionLineInfo()

    def _clearLineSel(self):
        if self._lineSel and self._lineSel['key'] in self.layers:
            self.layers[self._lineSel['key']].removeSelection()
        self._lineSel = None
        self.lineInfo.hide()
        self.refreshCanvas()

    def _nearestDataFeature(self, point):
        """ (layer key, feature) of the data node nearest to point (10 px). """
        tol = 10 * self.map_canvas.mapUnitsPerPixel()
        best, bd = None, None
        root = QgsProject.instance().layerTreeRoot()
        rect = QgsRectangle(point.x() - tol, point.y() - tol, point.x() + tol, point.y() + tol)
        for key, d in self.dynDefs.items():
            lay = self.layers.get(key)
            if not d.get('data') or lay is None or 'linha' not in lay.fields().names():
                continue
            node = root.findLayer(lay.id())
            if node is not None and not node.isVisible():
                continue
            for f in lay.getFeatures(QgsFeatureRequest().setFilterRect(rect)):
                q = f.geometry().asPoint()
                dd = math.hypot(q.x() - point.x(), q.y() - point.y())
                if dd <= tol and (bd is None or dd < bd):
                    best, bd = (key, f), dd
        return best

    @staticmethod
    def spiralPoints(kind, n, rmax, r0, az0, ccw=False):
        """ Ideal points (dx, dy) of a Fibonacci spiral around (0, 0), the
        centre first. kind 'caracol': golden spiral r = r0 phi^(2 theta/pi)
        (x phi per quarter turn) with the n-1 other points equally spaced
        in log r from r0 to rmax (pair distances ~log-uniform); 'girassol':
        Vogel r_k = rmax sqrt(k/(n-1)), theta_k = k * 137.5 deg (uniform
        area, azimuths well spread). Angles: azimuth from north, clockwise
        (ccw=True turns the other way). Also returns the curve (caracol). """
        sg = -1.0 if ccw else 1.0
        pts, curve = [(0.0, 0.0)], []
        m = max(n - 1, 1)
        if kind == 'girassol':
            for k in range(1, n):
                r = rmax * math.sqrt(k / float(m))
                a = math.radians(az0 + sg * k * GOLDEN_ANGLE)
                pts.append((r * math.sin(a), r * math.cos(a)))
            return pts, curve
        r0 = max(min(r0, rmax), 1e-6)
        tmax = (math.pi / 2.0) * math.log(rmax / r0) / math.log(GOLDEN)
        for k in range(m):
            r = r0 * (rmax / r0) ** (k / float(max(m - 1, 1)))
            t = (math.pi / 2.0) * math.log(r / r0) / math.log(GOLDEN)
            a = math.radians(az0) + sg * t
            pts.append((r * math.sin(a), r * math.cos(a)))
        for j in range(201):
            t = tmax * j / 200.0
            r = r0 * GOLDEN ** (2.0 * t / math.pi)
            a = math.radians(az0) + sg * t
            curve.append((r * math.sin(a), r * math.cos(a)))
        return pts, curve

    def _spiralDialog(self, key, feat):
        """ Spiral selection around the OBN `feat` of data layer `key`:
        parameters with a live preview (ideal curve/points on the map and
        the OBNs taken = nearest one to each ideal point, no repeats, at
        most 0.75 x the node spacing away). OK keeps the selection. """
        lay = self.layers[key]
        c = feat.geometry().asPoint()
        names = lay.fields().names()
        nf = 'node' if 'node' in names else ('receptor' if 'receptor' in names else None)
        allf = [(f.id(), f.geometry().asPoint()) for f in lay.getFeatures()]
        fid_arr = np.array([a for a, _ in allf], dtype=np.int64)
        X = np.array([q.x() for _, q in allf])
        Y = np.array([q.y() for _, q in allf])
        from scipy.spatial import cKDTree
        tree = cKDTree(np.column_stack([X, Y]))
        dnn = tree.query(np.column_stack([X, Y]), k=2)[0][:, 1]
        spacing = float(np.median(dnn)) if len(dnn) else 500.0
        cfg = dict(kind='caracol', n=30, rmax=10000.0, r0=0.0, az0=0.0, ccw=False)
        cfg.update(self.noiseSettings.get('spiral') or {})
        prev_sel = self._lineSel
        dlg = QDialog(self)
        dlg.setWindowTitle("Espiral de Fibonacci -- centro L%d %s%s" % (
            int(feat['linha']), 'R' if nf else '', int(feat[nf]) if nf else ''))
        form = QFormLayout(dlg)
        kind = QComboBox()
        kind.addItem("Caracol (espiral aurea, 1 braco: distancias em escala log)", 'caracol')
        kind.addItem("Girassol (angulo aureo 137,5 graus: area e azimutes uniformes)", 'girassol')
        kind.setCurrentIndex(max(0, kind.findData(cfg['kind'])))
        form.addRow("Tipo:", kind)
        nbox = QSpinBox()
        nbox.setRange(3, 2000)
        nbox.setValue(int(cfg['n']))
        form.addRow("OBNs (com o central):", nbox)

        def dspin(v, lo, hi, suf):
            b = QDoubleSpinBox()
            b.setRange(lo, hi)
            b.setDecimals(0)
            b.setSuffix(suf)
            b.setValue(v)
            return b
        rmax = dspin(cfg['rmax'], spacing, 1e6, " m")
        form.addRow("Raio maximo:", rmax)
        r0 = dspin(cfg['r0'] or spacing, 1.0, 1e6, " m")
        r0.setToolTip("Raio do primeiro ponto do caracol (padrao = espacamento dos OBNs, "
                      "%.0f m); o raio cresce phi = 1,618 a cada quarto de volta" % spacing)
        form.addRow("r0 (caracol):", r0)
        az = dspin(cfg['az0'], -360.0, 360.0, " graus")
        az.setToolTip("Azimute do inicio do braco (a partir do norte, horario)")
        form.addRow("Azimute inicial:", az)
        ccw = QCheckBox("Girar no sentido anti-horario")
        ccw.setChecked(bool(cfg['ccw']))
        form.addRow("", ccw)
        info = QLabel("")
        info.setWordWrap(True)
        form.addRow("", info)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dlg)
        bb.button(QDialogButtonBox.Ok).setText("Selecionar")
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        form.addRow(bb)
        band = QgsRubberBand(self.map_canvas, QgsWkbTypes.LineGeometry)
        band.setColor(QColor(200, 0, 160, 200))
        band.setWidth(2)
        dots = QgsRubberBand(self.map_canvas, QgsWkbTypes.PointGeometry)
        dots.setColor(QColor(200, 0, 160, 220))
        dots.setIcon(QgsRubberBand.ICON_X)
        dots.setIconSize(9)
        state = {}

        def update(*_):
            r0.setEnabled(kind.currentData() == 'caracol')
            pts, curve = self.spiralPoints(kind.currentData(), nbox.value(), rmax.value(),
                                           r0.value(), az.value(), ccw.isChecked())
            band.reset(QgsWkbTypes.LineGeometry)
            if curve:
                band.setToGeometry(QgsGeometry.fromPolylineXY(
                    [QgsPointXY(c.x() + dx, c.y() + dy) for dx, dy in curve]), None)
            dots.reset(QgsWkbTypes.PointGeometry)
            for dx, dy in pts:
                dots.addPoint(QgsPointXY(c.x() + dx, c.y() + dy), False)
            dots.updatePosition()
            dots.update()
            tol = 0.75 * spacing
            used, taken, miss = set(), [], 0
            for dx, dy in pts:
                ks = tree.query_ball_point((c.x() + dx, c.y() + dy), tol)
                ks = sorted(ks, key=lambda k: (X[k] - c.x() - dx) ** 2 + (Y[k] - c.y() - dy) ** 2)
                k = next((k for k in ks if k not in used), None)
                if k is None:
                    miss += 1
                    continue
                used.add(k)
                taken.append(int(fid_arr[k]))
            state['fids'] = taken
            if len(taken) >= 1:
                self._setSelection(key, set(taken), 'area')
                self._lineSel['spiral'] = "Espiral %s -- %d OBNs" % (kind.currentData(),
                                                                      len(taken))
                self._showLineInfo(lay, taken)
            info.setText("<i>%d pontos teoricos -> %d OBNs (%d sem OBN a menos de %.0f m "
                         "ou repetidos). Espacamento dos OBNs %.0f m.</i>"
                         % (len(pts), len(taken), miss, tol, spacing))
        for w in (nbox, rmax, r0, az):
            w.valueChanged.connect(update)
        kind.currentIndexChanged.connect(update)
        ccw.toggled.connect(update)
        update()
        ok = dlg.exec_() == QDialog.Accepted
        band.reset(QgsWkbTypes.LineGeometry)
        dots.reset(QgsWkbTypes.PointGeometry)
        self.map_canvas.scene().removeItem(band)
        self.map_canvas.scene().removeItem(dots)
        if not ok:
            if prev_sel and prev_sel['key'] in self.layers:
                self._setSelection(prev_sel['key'], prev_sel['fids'], prev_sel['mode'])
                self._lineSel['spiral'] = prev_sel.get('spiral')
            else:
                self._clearLineSel()
            return
        self.noiseSettings['spiral'] = dict(kind=kind.currentData(), n=nbox.value(),
                                            rmax=rmax.value(), r0=r0.value(),
                                            az0=az.value(), ccw=ccw.isChecked())
        self._lineSel['spiral'] = "Espiral %s (L%d, %d OBNs, raio %.1f km)" % (
            kind.currentData(), int(feat['linha']), len(state.get('fids') or []),
            rmax.value() / 1000.0)
        self._showLineInfo(lay, list(self._lineSel['fids']))

    def _lineSelMenu(self):
        menu = QMenu(self)
        sel = self._lineSel
        mode = self.tool_linesel.mode
        if sel is None:
            a = menu.addAction("Clique num receptor para escolher a linha" if mode == 'line'
                               else "Arraste a area no mapa para selecionar os nodes")
            a.setEnabled(False)
        else:
            one = sel['mode'] == 'line' and len(sel['lines']) == 1
            head = ("Linha %d (%d %s)" % (sel['line'], sel['n'], sel['rec']) if one else
                    "%d %s em %d linha(s)" % (sel['n'], sel['rec'], len(sel['lines'])))
            a = menu.addAction(head)
            a.setEnabled(False)
            menu.addSeparator()
            why = ("" if one else "  (so com selecao por linha)" if sel['mode'] != 'line'
                   else "  (uma linha so)")
            a = menu.addAction("Plotar ruido (SeaView)..." + why)
            a.setEnabled(one)
            a.triggered.connect(lambda: self.plotNoise(
                data_file='; '.join(sel['files']), sel_key='', fixed_line=sel['line']))
            a = menu.addAction("Calcular VSGs (fontes virtuais na linha)..." + why)
            a.setEnabled(one)
            a.triggered.connect(lambda: self.computeVSG(
                data_file='; '.join(sel['all_files']), fixed_line=sel['line']))
            a = menu.addAction("Supergather dos nodes selecionados (correlacao dos pares)...")
            a.setEnabled(sel['n'] >= 2)
            a.triggered.connect(self._selSupergather)
            menu.addSeparator()
            menu.addAction("Limpar selecao").triggered.connect(self._clearLineSel)
        menu.addSeparator()
        sub = menu.addMenu("Modo de selecao")
        for m, label in SEL_MODES:
            a = sub.addAction(label)
            a.setCheckable(True)
            a.setChecked(m == mode)
            a.triggered.connect(lambda _=False, m=m: self.setSelMode(m))
        menu.exec_(QCursor.pos())

    def _selSupergather(self):
        """ The selected nodes -> a subarray of the SW Inversion (folder of
        the data layer, file TOMO/subarranjos.txt) -> Correlacao dos pares
        e supergather. """
        sel = self._lineSel
        title = 'Supergather'
        if sel is None:
            return
        folders = {os.path.dirname(q) for q in sel['all_files']}
        if len(folders) != 1:
            QMessageBox.warning(self, title, "Os arquivos do dado estao em mais de uma "
                                "pasta: use SW Inversion > Subarranjos.")
            return
        folder = folders.pop()
        self.tomoSubarrays()
        win = self._tomoWin
        if win is None:
            return
        def same(d):
            return os.path.abspath(d.strip() or '.') == os.path.abspath(folder)

        def open_for_folder():
            """ TOMO/subarranjos.txt of this folder (a file there made for
            another folder is left alone: subarranjos_<folder>.txt). Dated
            folder (LINHAS/<ANO-DIA-HORA-MIN-SEG>): its arranjos, one folder
            each in SUPERGATHER. """
            if tomo.isDated(folder):
                win.dirty = False               # the question was asked above
                win.folder.setText(folder)
                return win.readFolder(quiet=True)
            os.makedirs(tomo.tomoDir(folder), exist_ok=True)
            for nm in ('subarranjos.txt',
                       'subarranjos_%s.txt' % os.path.basename(os.path.normpath(folder))):
                f = os.path.join(tomo.tomoDir(folder), nm)
                if os.path.isfile(f):
                    win.openFile(f)
                    if same(win.folder.text()):
                        return True
                else:
                    win.subs, win.file, win.cur = [], f, -1
                    win.folder.setText(folder)
                    win.readFolder(quiet=True)
                    win._fillCombo(-1)
                    return True
            return False
        if not same(win.folder.text()) or not (win.file or win.dated()):
            if win.dirty and QMessageBox.question(
                    self, title, "Os subarranjos abertos (%s) foram alterados. Salvar antes?"
                    % (win.file or win.folder.text())) == QMessageBox.Yes and not win.save():
                return
            if not open_for_folder():
                QMessageBox.warning(self, title, "Nao foi possivel abrir os subarranjos de %s."
                                    % folder)
                return
        keys, rep = tomo.canonicalKeys([k for k in sel['nodes'] if k in win.nodes], win.nodes)
        if rep:
            QMessageBox.information(self, title, "%s.\n\nO subarranjo usa um node por posicao "
                                    "(%d nodes)." % (tomo.canonicalText(rep, 8), len(keys)))
        if len(keys) < 2:
            QMessageBox.warning(self, title, "Os nodes selecionados nao estao na pasta %s "
                                "(%d achados)." % (folder, len(keys)))
            return
        if sel['mode'] == 'line':
            base = 'L' + '_'.join(str(n) for n in sel['lines'][:4]) + \
                ('_mais' if len(sel['lines']) > 4 else '')
        else:
            base = {'rect': 'Ret', 'circle': 'Circ', 'spiral': 'Esp'}.get(
                self.tool_linesel.mode, 'Sel')
        names = {s_['name'] for s_ in win.subs}
        name, k = base, 2
        if sel['mode'] != 'line' or name in names:
            name = "%s%d" % (base, 1) if sel['mode'] != 'line' else name
            while name in names:
                name = "%s%d" % (base, k) if sel['mode'] != 'line' else "%s_%d" % (base, k)
                k += 1
        while True:
            name, ok = QInputDialog.getText(self, title, "Nome do subarranjo (%d nodes, %d "
                                            "linha(s)):" % (len(keys), len(sel['lines'])),
                                            QLineEdit.Normal, name)
            name = name.strip()
            if not ok or not name:
                return
            same_name = [s_ for s_ in win.subs if s_['name'] == name]
            if win.dated() and not same_name:
                if not tomo_gui._validName(name):
                    QMessageBox.warning(self, title, "Nome invalido para pasta: %s" % name)
                    continue
                if os.path.exists(os.path.join(win.tomoDirOf(), name)):
                    QMessageBox.warning(self, title, "Ja existe a pasta %s (sem subarranjo.txt): "
                                        "escolha outro nome ou apague-a no Gerenciar."
                                        % os.path.join(win.tomoDirOf(), name))
                    continue
            if not same_name:
                break
            res = win.resultOf(name)
            txt = 'Ja existe o subarranjo "%s" (%d nodes).' % (name, len(same_name[0]['keys']))
            if res and res['exists'] and res['mine']:
                txt += ' Os resultados dele em %s (%s) serao apagados.' % (
                    res['path'], tomo_gui._human(res['size']))
            b = QMessageBox.question(self, title, txt + '\n\nSubstituir? (Nao = escolher outro '
                                     'nome)', QMessageBox.Yes | QMessageBox.No |
                                     QMessageBox.Cancel, QMessageBox.No)
            if b == QMessageBox.Cancel:
                return
            if b == QMessageBox.Yes:
                if win.dropSubs(same_name):
                    return
                break
        win.subs.append(dict(name=name,
                             color=tomo.SUB_COLORS[len(win.subs) % len(tomo.SUB_COLORS)],
                             keys=sorted(keys)))
        win._setDirty()
        win._fillCombo(len(win.subs) - 1)
        if not win.save():
            return
        if win.dated():
            tomo_gui.XcorrDialog(self, tomo.arranjoFile(folder, name), 0).exec_()
        else:
            tomo_gui.XcorrDialog(self, win.file, win.cur).exec_()

    # -------------------------------------- Plotar dado: nodes on the map
    def startDataSelect(self, key):
        """ Selection tool on the map for the nodes of the data layer
        `key` (LAYER ORDER > Selecionar nodes / Plotar dado > Selecionar no
        mapa): drag = rectangle (replaces), Ctrl+drag adds, Shift+drag
        removes, click on a node toggles it. Stays on until another map
        tool is chosen or the Plotar dado dialog closes. """
        if key not in self.layers:
            QMessageBox.warning(self, 'Selecionar nodes',
                                "A camada do dado nao esta carregada.")
            return
        self._dataSelKey = key
        if self.map_canvas.mapTool() is not self.tool_datasel:
            self._prevMapTool = self.map_canvas.mapTool()
        self.map_canvas.setMapTool(self.tool_datasel)
        self.statusbar.showMessage(
            "Selecionar nodes: arraste um retangulo (troca a selecao), "
            "Ctrl+arrastar soma, Shift+arrastar tira, clique num node liga/"
            "desliga. Depois: Plotar.", 30000)

    def stopDataSelect(self):
        if self.map_canvas.mapTool() is self.tool_datasel:
            self.map_canvas.setMapTool(self._prevMapTool or self.tool_pan_tool)

    def _dataSelArea(self, rect, ctrl):
        """ RectSelectTool released: the nodes of the data layer inside
        `rect` (a click = the node nearest to it, toggled). """
        key = self._dataSelKey
        lay = self.layers.get(key)
        if lay is None:
            self.stopDataSelect()
            return
        cur = set(self._dataSel.get(key) or ())
        tol = 10 * self.map_canvas.mapUnitsPerPixel()
        if rect.width() <= tol and rect.height() <= tol:      # a click
            c = rect.center()
            best, bd = None, None
            for f in lay.getFeatures():
                p = f.geometry().asPoint()
                d = math.hypot(p.x() - c.x(), p.y() - c.y())
                if d <= tol and (bd is None or d < bd):
                    best, bd = f, d
            if best is None:
                self.statusbar.showMessage("Nenhum node perto do clique", 5000)
                return
            cur ^= {str(best['id'])}
        else:
            ids = {str(f['id']) for f in lay.getFeatures()
                   if rect.contains(f.geometry().asPoint())}
            if QApplication.keyboardModifiers() & Qt.ShiftModifier:
                cur -= ids
            elif ctrl:
                cur |= ids
            else:
                cur = ids
        self._setDataSel(key, cur)

    def _setDataSel(self, key, ids):
        """ The nodes (ids) of data layer `key` chosen to plot: kept,
        drawn (layer 'data_sel') and passed to the open Plotar dado. """
        self._dataSel[key] = set(ids)
        self._showDataSel(key)
        for cb in list(self._dataSelListeners):
            cb(key)
        self.statusbar.showMessage(
            "%d node(s) selecionado(s) para plotar" % len(ids), 8000)

    def _showDataSel(self, key):
        ids = self._dataSel.get(key) or set()
        src = self.layers.get(key)
        if src is None or not ids:
            if 'data_sel' in self.layers:
                self._unloadLayer('data_sel')
            self.refreshCanvas()
            return
        lay = self._memLayer('Point', [('id', QVariant.String),
                                       ('linha', QVariant.Int),
                                       ('receptor', QVariant.Int)])
        feats = []
        for f in src.getFeatures():
            if str(f['id']) in ids:
                g = QgsFeature(lay.fields())
                g.setGeometry(f.geometry())
                g.setAttributes([str(f['id']), f['linha'], f['receptor']])
                feats.append(g)
        lay.dataProvider().addFeatures(feats)
        lay.updateExtents()
        title, color = self._dataSelLabel.get(key, ('Nodes selecionados para plotar',
                                                    '#00c853'))
        self._addGeneratedLayer(
            'data_sel', '%s -- %d' % (title, len(feats)),
            lay, self.dynDefs.get(key, {}).get('file', ''), 'point',
            style=dict(color=QColor(color), size=5.0, shape='circle'))
        if key in self._dataSelLabel:            # colour of the current subarray
            self.styles['data_sel']['color'] = QColor(color)
            self._applyStyle('data_sel')
        self.refreshCanvas()

    # ------------------------------------------------------------------
    # SW Inversion (steps 1-2 here; pick, QC, section and maps in SeaView)
    # ------------------------------------------------------------------
    def tomoSubarrays(self):
        """ SW Inversion > Subarranjos: the subarray window (one at a time). """
        if self._tomoWin is not None:
            try:
                self._tomoWin.show()
                self._tomoWin.raise_()
                return
            except RuntimeError:                 # closed (deleted)
                self._tomoWin = None
        self._tomoWin = tomo_gui.SubarrayWindow(self)
        self._tomoWin.destroyed.connect(lambda *_: setattr(self, '_tomoWin', None))
        self._tomoWin.show()

    def tomoOpenSupergather(self):
        """ Toolbar S / SW Inversion > Abrir supergather -> SeaView. """
        path = self._chooseSupergather('Supergather')
        if path:
            self._openSeaView(path)

    def _chooseSupergather(self, title):
        """ The subarrays already correlated (TOMO/<sub>/supergather.cseis,
        newest first, with nodes/pares/janela of parametros.txt) or another
        file -> path, or None. """
        cfg = self.noiseSettings.get('tomo', {})
        roots = []
        dated = bool(cfg.get('folder')) and tomo.isDated(cfg['folder'])
        if cfg.get('folder'):
            roots.append(tomo.tomoDir(cfg['folder']))
        if cfg.get('file') and not dated:
            roots.append(os.path.dirname(os.path.abspath(cfg['file'])))
        # only the subarrays of the open subarray file: orphan folders (subarray
        # deleted) and folders of other subarray files stay out of the list.
        # Dated folder: the arranjos of SUPERGATHER (a folder with subarranjo.txt)
        names, sfile = None, (None if dated else cfg.get('file'))
        if sfile and os.path.isfile(sfile):
            try:
                names = {s_['name'] for s_ in tomo.loadSubarrays(sfile)[1]}
            except (OSError, ValueError):
                names = None

        def current(c):
            if dated:
                return os.path.isfile(os.path.join(c, tomo.SUB_FILE))
            if names is None:
                return True
            par = {}
            try:
                with open(os.path.join(c, 'parametros.txt'), encoding='utf-8') as fh:
                    for ln in fh:
                        k, _, v = ln.rstrip('\n').partition('\t')
                        par.setdefault(k, v)
            except OSError:
                return False
            return (os.path.basename(c) in names and par.get('subarranjo') == os.path.basename(c)
                    and os.path.abspath(par.get('arquivo_subarranjos') or '-') ==
                    os.path.abspath(sfile))
        found = {}
        for r in roots:
            for c in (os.path.join(r, d) for d in (os.listdir(r) if os.path.isdir(r) else [])):
                f = os.path.join(c, 'supergather.cseis')
                if os.path.isfile(f) and current(c):
                    found[os.path.abspath(f)] = os.path.getmtime(f)
        files = sorted(found, key=found.get, reverse=True)
        other = 'Outro arquivo...'
        labels = []
        for f in files:
            par = {}
            try:
                with open(os.path.join(os.path.dirname(f), 'parametros.txt'),
                          encoding='utf-8') as fh:
                    for ln in fh:
                        k, _, v = ln.rstrip('\n').partition('\t')
                        par.setdefault(k, v)
            except OSError:
                pass
            labels.append("%s  --  %s  --  %s nodes, %s pares, janela %s s, %s-%s Hz" % (
                os.path.basename(os.path.dirname(f)),
                time.strftime('%d/%m %H:%M', time.localtime(found[f])),
                par.get('nodes', '?'), par.get('pares', '?'), par.get('janela_s', '?'),
                par.get('fmin_hz', '?'), par.get('fmax_hz', '?')))
        path = None
        if labels:
            item, ok = QInputDialog.getItem(
                self, title, "Subarranjos correlacionados (%s):"
                % os.path.dirname(os.path.dirname(files[0])), labels + [other], 0, False)
            if not ok:
                return None
            if item != other:
                path = files[labels.index(item)]
        if path is None:
            start = (os.path.dirname(os.path.dirname(files[0])) if files else
                     roots[0] if roots else self._dataDir('prm'))
            path, _ = QFileDialog.getOpenFileName(
                self, title, start, 'SeaSeis (*.cseis);;Todos os arquivos (*)',
                options=QFileDialog.DontUseNativeDialog)
            if not path:
                return None
        return path

    def tomoXcorr(self):
        """ SW Inversion > Correlacao dos pares e supergather. """
        cfg = self.noiseSettings.get('tomo', {})
        tomo_gui.XcorrDialog(self, cfg.get('file')).exec_()

    def tomoPickCurve(self, path=None):
        """ SW Inversion > Curva de dispersao de referencia: supergather ->
        D(f, c) -> picks (inversion_gui.PickWindow, one window per subarray
        folder). path: a supergather of the folder (else chosen). """
        path = path or self._chooseSupergather(inversion_gui.TITLE_PICK)
        if not path:
            return
        key = os.path.dirname(os.path.abspath(path))
        wins = getattr(self, '_pickWins', {})
        self._pickWins = wins
        w = wins.get(key)
        if w is not None:
            try:
                w.show()
                w.raise_()
                w.activateWindow()
                return
            except RuntimeError:
                pass
        hw, _ = self._tomoWaterDepth(path)
        try:
            w = inversion_gui.PickWindow(self, path, hw)
        except Exception as e:                       # noqa: BLE001
            QMessageBox.warning(self, inversion_gui.TITLE_PICK,
                                "Nao consegui abrir %s:\n%s" % (path, e))
            return
        wins[key] = w
        w.destroyed.connect(lambda *_, k=key: wins.pop(k, None))
        w.show()

    def tomoInversion(self, path=None):
        """ SW Inversion > Inversao 1D da curva de referencia: the curve of
        a subarray folder -> Vs(z) (inversion_gui.InversionWindow, one window
        per folder). path: a supergather of the folder (else chosen); an open
        window reloads the curve. """
        path = path or self._chooseSupergather(inversion_gui.TITLE)
        if not path:
            return
        key = os.path.dirname(os.path.abspath(path))
        wins = getattr(self, '_invWins', {})
        self._invWins = wins
        w = wins.get(key)
        if w is not None:
            try:
                w.reloadCurve(quiet=True, newer=True)
                w.show()
                w.raise_()
                w.activateWindow()
                return
            except RuntimeError:
                pass
        hw, info = self._tomoWaterDepth(path)
        try:
            w = inversion_gui.InversionWindow(self, path, hw)
        except Exception as e:                       # noqa: BLE001
            QMessageBox.warning(self, inversion_gui.TITLE,
                                "Nao consegui abrir %s:\n%s" % (path, e))
            return
        w.setWaterInfo(info)
        wins[key] = w
        w.destroyed.connect(lambda *_, k=key: wins.pop(k, None))
        w.show()

    def tomoPairPicks(self, path=None):
        """ SW Inversion > Inversao de Vs > 1 - Bessel > Picks por par: J0
        zero crossings of every pair of a subarray folder
        (pairpick_gui.PairPickWindow, one window per folder). """
        path = path or self._chooseSupergather(pairpick_gui.TITLE)
        if not path:
            return
        key = os.path.dirname(os.path.abspath(path))
        if not os.path.isfile(os.path.join(key, 'pares.cseis')):
            QMessageBox.warning(self, pairpick_gui.TITLE,
                                "Sem pares.cseis em %s: rode a Correlacao dos pares." % key)
            return
        wins = getattr(self, '_pairWins', {})
        self._pairWins = wins
        w = wins.get(key)
        if w is not None:
            try:
                w.show()
                w.raise_()
                w.activateWindow()
                return
            except RuntimeError:
                pass
        try:
            w = pairpick_gui.PairPickWindow(self, key)
        except Exception as e:                       # noqa: BLE001
            QMessageBox.warning(self, pairpick_gui.TITLE,
                                "Nao consegui abrir %s:\n%s" % (key, e))
            return
        wins[key] = w
        w.destroyed.connect(lambda *_, k=key: wins.pop(k, None))
        w.show()

    def tomoFtan(self, path=None):
        """ SW Inversion > Inversao de Vs > 2 - FTAN > Picks de velocidade de
        grupo por par (ftan_gui.FtanWindow, one window per subarray folder). """
        path = path or self._chooseSupergather(ftan_gui.TITLE)
        if not path:
            return
        key = os.path.dirname(os.path.abspath(path))
        if not os.path.isfile(os.path.join(key, 'pares.cseis')):
            QMessageBox.warning(self, ftan_gui.TITLE,
                                "Sem pares.cseis em %s: rode a Correlacao dos pares." % key)
            return
        wins = getattr(self, '_ftanWins', {})
        self._ftanWins = wins
        w = wins.get(key)
        if w is not None:
            try:
                w.show()
                w.raise_()
                w.activateWindow()
                return
            except RuntimeError:
                pass
        try:
            w = ftan_gui.FtanWindow(self, key)
        except Exception as e:                       # noqa: BLE001
            QMessageBox.warning(self, ftan_gui.TITLE,
                                "Nao consegui abrir %s:\n%s" % (key, e))
            return
        wins[key] = w
        w.destroyed.connect(lambda *_, k=key: wins.pop(k, None))
        w.show()

    def tomoMaps(self, path=None):
        """ SW Inversion > Inversao de Vs > 1 - Bessel > Mapas c(x, y, f) e
        Vs 3D (tomo3d_gui.TomoWindow, one window per subarray folder). """
        path = path or self._chooseSupergather(tomo3d_gui.TITLE)
        if not path:
            return
        key = os.path.dirname(os.path.abspath(path))
        if not any(os.path.isfile(os.path.join(key, n)) for n in tomo3d.DISP_FILES):
            QMessageBox.warning(self, tomo3d_gui.TITLE,
                                "Sem dispersao_pares.txt em %s: faca os Picks por par." % key)
            return
        wins = getattr(self, '_tomoWins', {})
        self._tomoWins = wins
        w = wins.get(key)
        if w is not None:
            try:
                w.show()
                w.raise_()
                w.activateWindow()
                return
            except RuntimeError:
                pass
        try:
            w = tomo3d_gui.TomoWindow(self, key)
        except Exception as e:                       # noqa: BLE001
            QMessageBox.warning(self, tomo3d_gui.TITLE,
                                "Nao consegui abrir %s:\n%s" % (key, e))
            return
        wins[key] = w
        w.destroyed.connect(lambda *_, k=key: wins.pop(k, None))
        w.show()

    def showTomoCells(self, key, title, rings, fields, rows, field, classes, stops,
                      caption, source):
        """ Tomography window (tomo3d_gui) > Mostrar no mapa: a temporary
        polygon layer `key` (replaced if there), one polygon per grid cell
        (`rings` of (x, y) in the project CRS), attributes `fields`
        [(name, type)] / `rows`, coloured by `field` in `classes`
        [(lo, hi, (r, g, b))]; `stops` [(value, (r, g, b))] and `caption` make
        its colour bar in the legend. Returns the number of cells. """
        qtype = {int: QVariant.Int, float: QVariant.Double, str: QVariant.String}
        layer = self._memLayer('Polygon', [(n, qtype[t]) for n, t in fields])
        feats = []
        for ring, row in zip(rings, rows):
            f = QgsFeature(layer.fields())
            f.setGeometry(QgsGeometry.fromPolygonXY(
                [[QgsPointXY(float(x), float(y)) for x, y in ring]]))
            f.setAttributes(list(row))
            feats.append(f)
        layer.dataProvider().addFeatures(feats)
        layer.updateExtents()
        self._addGeneratedLayer(key, title, layer, source, 'polygon', tomo=True,
                                field=field, classes=classes, stops=stops,
                                caption=caption,
                                style=dict(opacity=0.75, width=0.1, fill=True))
        self._setVisible(key, True)           # asked for: shown even if hidden before
        ext = layer.extent()
        if not self.map_canvas.extent().intersects(ext):
            ext.scale(1.2)
            self.map_canvas.setExtent(ext)
        self.refreshCanvas()
        self.statusbar.showMessage('%s: %d celulas' % (title, len(feats)), 5000)
        return len(feats)

    def tomoFKFilter(self):
        """ SW Inversion > Filtro f-k do supergather (fk_gui.FKWindow, one
        window per supergather). """
        path = self._chooseSupergather(fk_gui.TITLE)
        if not path:
            return
        wins = getattr(self, '_fkWins', {})
        self._fkWins = wins
        w = wins.get(path)
        if w is not None:
            try:
                w.show()
                w.raise_()
                return
            except RuntimeError:
                pass
        hw, info = self._tomoWaterDepth(path)
        try:
            w = fk_gui.FKWindow(self, path, hw)
        except Exception as e:                       # noqa: BLE001
            QMessageBox.warning(self, fk_gui.TITLE, "Nao consegui abrir %s:\n%s" % (path, e))
            return
        w.e_hw.setToolTip(w.e_hw.toolTip() + '\n' + info)
        wins[path] = w
        w.destroyed.connect(lambda *_, p=path: wins.pop(p, None))
        w.show()

    def _tomoWaterDepth(self, sg_path):
        """ Median water depth at the nodes of the subarray of a supergather:
        nearest point (<= 1 km) of the OBN / PRM receivers layer with a depth
        field. (depth or None, text for the window). """
        xy = inversion_gui.subarrayXY(os.path.join(os.path.dirname(sg_path),
                                                   'parametros.txt'))
        if xy is None:
            return None, 'lamina: sem as coordenadas dos nodes (confira o valor)'
        best = None
        for src in self._noiseReceiverKeys():
            _, px, py, pz = self._receiverArrays(src)
            if not px:
                continue
            P = np.column_stack([px, py, pz])
            z = []
            for x, y in zip(*xy):
                d2 = (P[:, 0] - x) ** 2 + (P[:, 1] - y) ** 2
                k = int(np.argmin(d2))
                if d2[k] <= 1e6:
                    z.append(abs(P[k, 2]))
            if z and (best is None or len(z) > best[2]):
                best = (float(np.median(z)), float(np.ptp(z)), len(z), self._title(src))
        if best is None:
            return None, ('lamina: camada de receptores com profundidade nao carregada '
                          '(confira o valor)')
        return round(best[0]), ('lamina = mediana de %d nodes (%s): %.0f m, variacao %.0f m'
                                % (best[2], best[3], best[0], best[1]))

    def computeVSG(self, data_file=None, fixed_line=None):
        """ Toolbar VSG / Modelagem de Ruido > VSGs por interferometria:
        every chosen receiver is a virtual source; its correlation with the
        receivers of its line (or within a radius) is its common receiver
        gather. Segment spectra computed once (noise.bandSpectra), then one
        noise.crossCorrelations per virtual source. One .cseis per line of
        virtual sources in <Work Directory>/NOISE/VSG/<noise file>/ (traces
        ordered by virtual source, then receiver line/number). """
        title = 'VSGs por interferometria'
        cfg = self.noiseSettings
        self._vsgShowComputed()             # lines already computed, on the map
        dlg = QDialog(self)
        dlg.setWindowTitle("VSGs por interferometria (correlacao cruzada)" +
                           ("" if fixed_line is None else " -- linha %d" % fixed_line))
        form = QFormLayout(dlg)
        file_edit = QLineEdit(data_file or cfg.get('last_file') or '')
        browse = QPushButton("...")
        row = QHBoxLayout()
        row.addWidget(file_edit, 1)
        row.addWidget(browse)
        if data_file:                       # from the map (arrow tool): nothing to choose
            dd = {os.path.dirname(q) for q in self._noisePaths(data_file)}
            form.addRow("Dado:", QLabel(
                "pasta %s" % '/'.join(os.path.normpath(dd.pop()).split(os.sep)[-3:])
                if len(dd) == 1 else self._noiseFilesLabel(data_file)))
        else:
            self._noiseFileChooser(form, file_edit, browse, whole_folder=True)
        info = QLabel("")
        info.setWordWrap(True)
        form.addRow("", info)

        def spin(val, lo, hi, dec, suffix, special=None):
            sb = QDoubleSpinBox()
            sb.setRange(lo, hi)
            sb.setDecimals(dec)
            sb.setSuffix(suffix)
            if special:
                sb.setSpecialValueText(special)
            sb.setValue(val)
            return sb

        src_box = QComboBox()
        src_box.addItem("Receptores de uma linha", 'line')
        src_box.addItem("Receptores de todas as linhas", 'all')
        src_box.setCurrentIndex(max(0, src_box.findData(cfg['vsg_masters'])))
        form.addRow("Fontes virtuais:", src_box)
        line_box = QComboBox()
        form.addRow("Linha:", line_box)
        step = QSpinBox()
        step.setRange(1, 1000)
        step.setValue(int(cfg['vsg_step']))
        step.setToolTip("1 = todos os receptores viram fonte virtual; N = um "
                        "a cada N (ao longo da linha)")
        form.addRow("Fonte virtual a cada:", step)
        rcv_box = QComboBox()
        rcv_box.addItem("Receptores da mesma linha", 'line')
        rcv_box.addItem("Todos os receptores dentro do raio", 'radius')
        rcv_box.setCurrentIndex(max(0, rcv_box.findData(cfg['vsg_rcv'])))
        form.addRow("Receptores do VSG:", rcv_box)
        radius = spin(cfg['vsg_radius'], 1.0, 1e6, 0, " m")
        form.addRow("Raio:", radius)

        fmin = spin(cfg['dir_fmin'] or 0.0, 0.0, 1000.0, 3, " Hz", "do arquivo")
        fmax = spin(cfg['dir_fmax'] or 0.0, 0.0, 2000.0, 3, " Hz", "do arquivo")
        band = QHBoxLayout()
        band.addWidget(fmin)
        band.addWidget(QLabel("a"))
        band.addWidget(fmax)
        form.addRow("Banda:", band)
        c = spin(cfg['dir_c'] or 0.0, 0.0, NOISE_C_RANGE[1], 0, " m/s", "do arquivo")
        c.setToolTip("Velocidade mais lenta esperada: define o atraso maximo "
                     "automatico (distancia/c + 0.5 s)")
        form.addRow("Velocidade:", c)
        seg = spin(cfg['seg_len'], 1.0, 3600.0, 0, " s")
        form.addRow("Janela de correlacao:", seg)
        whiten = QCheckBox("Branqueamento espectral")
        whiten.setChecked(bool(cfg['whiten']))
        form.addRow("", whiten)
        maxlag = spin(cfg.get('vsg_maxlag') or 0.0, 0.0, 600.0, 2, " s",
                      "automatico (distancia/c + 0.5 s)")
        form.addRow("Atraso maximo:", maxlag)
        sym = QCheckBox("Simetrizar (media do lado causal e nao causal, "
                        "atraso >= 0)")
        sym.setChecked(bool(cfg['vsg_sym']))
        form.addRow("", sym)
        est = QLabel("")
        est.setWordWrap(True)
        form.addRow("", est)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dlg)
        buttons.button(QDialogButtonBox.Ok).setText("Calcular")
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)

        state = dict(path=None, data=None, lines=None, obns=None)

        def load():
            path = file_edit.text().strip()
            if path == state['path']:
                return state['data'] is not None
            state.update(path=path, data=None)
            line_box.clear()
            if not self._noisePaths(path) or not all(
                    os.path.isfile(p) for p in self._noisePaths(path)):
                info.setText("Escolha o arquivo de ruido (.cseis).")
                return False
            try:
                data = self._loadNoiseData(path, mmap=True)   # traces read when used
            except Exception as e:
                info.setText("Nao foi possivel ler o arquivo: %s" % e)
                return False
            lines, obns = noise.lineObn(data['ids'])
            state.update(data=data, lines=lines, obns=obns)
            rec = 'PRMs' if data['meta'].get('receivers') == 'prm_receivers' else 'OBNs'
            for ln in sorted(set(lines.tolist())):
                line_box.addItem("Linha %d (%d %s)" % (ln, int((lines == ln).sum()),
                                                       rec), ln)
            i = line_box.findData(cfg.get('vsg_line') if fixed_line is None else fixed_line)
            line_box.setCurrentIndex(i if i >= 0 else 0)
            meta = data['meta']
            n, nt = data['traces'].shape
            txt = "%d receptores, %.0f s a %.0f Hz" % (n, nt / data['fs'], data['fs'])
            if meta.get('fmin') is not None and meta.get('fmax') is not None:
                txt += "; banda do arquivo %.3g-%.3g Hz" % (meta['fmin'], meta['fmax'])
            info.setText(txt)
            update()
            return True

        def resolved():
            meta = state['data']['meta']
            # microseism and recorded data (passive OBN/PRM): the slowest wave
            # is the Scholte (~470-650 m/s at 0.1-1 Hz), so the automatic lag
            # uses 500 m/s (1500 m/s would cut it at the long offsets)
            c0 = VSG_MICRO_C if meta.get('kind') in ('microseism', 'data') else \
                meta.get('c', 1500.0)
            return self._noiseBand(meta, state['data']['fs'], fmin.value(),
                                   fmax.value()) + (c.value() or c0,)

        def plan():
            """ [(master line, [master idx], {master: receiver idx})], max
            distance, number of traces. """
            data, lines, obns = state['data'], state['lines'], state['obns']
            x, y = data['x'], data['y']
            if src_box.currentData() == 'line' and line_box.currentData() is not None:
                mlines = [line_box.currentData()]
            else:
                mlines = sorted(set(lines.tolist()))
            out, dmax, ntr = [], 0.0, 0
            tree = None
            if rcv_box.currentData() == 'radius':
                from scipy.spatial import cKDTree
                tree = cKDTree(np.column_stack([x, y]))
            for ln in mlines:
                sel = np.flatnonzero(lines == ln)
                sel = sel[np.argsort(obns[sel])][::step.value()]
                recv = {}
                for m in sel:
                    if tree is None:
                        r = np.flatnonzero(lines == ln)
                    else:
                        r = np.array(tree.query_ball_point((x[m], y[m]),
                                                           radius.value()), dtype=int)
                    r = r[np.lexsort((obns[r], lines[r]))]
                    recv[int(m)] = r
                    if len(r):
                        dmax = max(dmax, float(np.hypot(x[r] - x[m], y[r] - y[m]).max()))
                    ntr += len(r)
                out.append((ln, [int(m) for m in sel], recv))
            return out, dmax, ntr

        def lag_of(dmax):
            if maxlag.value() > 0:
                return maxlag.value()
            return min(dmax / resolved()[2] + 0.5, 300.0)

        def update(*_):
            radius.setEnabled(rcv_box.currentData() == 'radius')
            line_box.setEnabled(src_box.currentData() == 'line')
            if state['data'] is None:
                est.setText("")
                return
            groups, dmax, ntr = plan()
            if src_box.currentData() == 'line' and groups:
                rec = ('PRM' if state['data']['meta'].get('receivers')
                       == 'prm_receivers' else 'OBN')
                self._showNoiseLine(state['data'], groups[0][0], state['path'],
                                    rec, sources=groups[0][1])
            else:
                self._showNoiseLine(None, None, None)
            T = lag_of(dmax)
            fs = state['data']['fs']
            ns = int(round(T * fs)) * (1 if sym.isChecked() else 2) + 1
            gb = ntr * (ns * 4 + 120) / 1e9
            nsrc = sum(len(g[1]) for g in groups)
            est.setText("<i>%d fontes virtuais, %d tracos, atraso maximo %.1f s "
                        "(%d amostras) = %.2f GB em %d arquivo(s)</i>"
                        % (nsrc, ntr, T, ns, gb, len(groups)))
        if fixed_line is not None:          # line chosen on the map: sources on it
            src_box.setCurrentIndex(max(0, src_box.findData('line')))
            for w in (src_box, line_box):
                w.setVisible(False)
                lab = form.labelForField(w)
                if lab is not None:
                    lab.setVisible(False)
        for w in (src_box, rcv_box, line_box):
            w.currentIndexChanged.connect(update)
        for w in (radius, c, maxlag):
            w.valueChanged.connect(update)
        step.valueChanged.connect(update)
        sym.toggled.connect(update)

        def pick():
            if self._pickNoiseFiles(dlg, file_edit):
                load()
        browse.clicked.connect(pick)
        file_edit.editingFinished.connect(load)
        load()
        update()
        dlg.resize(640, dlg.sizeHint().height())
        if dlg.exec_() != QDialog.Accepted:
            return
        if not load():
            QMessageBox.warning(self, title, info.text() or "Arquivo invalido.")
            return
        if not self._noiseCOk(self, title, c.value()):
            return
        data = state['data']
        lo, hi, vel = resolved()
        if not 0 < lo < hi < data['fs'] / 2.0:
            QMessageBox.warning(self, title,
                "Banda %.3f-%.3f Hz invalida: precisa 0 < fmin < fmax < %.2f Hz "
                "(metade da amostragem). Zere os campos para usar a banda do "
                "arquivo." % (lo, hi, data['fs'] / 2.0))
            return
        cfg.update(last_file=state['path'], vsg_masters=src_box.currentData(),
                   vsg_line=line_box.currentData(), vsg_step=step.value(),
                   vsg_rcv=rcv_box.currentData(), vsg_radius=radius.value(),
                   vsg_sym=sym.isChecked(), vsg_maxlag=maxlag.value() or None,
                   dir_fmin=fmin.value() or None, dir_fmax=fmax.value() or None,
                   dir_c=c.value() or None, seg_len=seg.value(),
                   whiten=whiten.isChecked())
        self._saveParams()
        groups, dmax, ntr = plan()
        T = lag_of(dmax)
        fs = data['fs']
        ns = int(round(T * fs)) * (1 if sym.isChecked() else 2) + 1
        biggest = max(sum(len(r) for r in g[2].values()) for g in groups) * ns * 4
        if biggest > VSG_MAX_FILE:
            QMessageBox.warning(self, title,
                "Um arquivo passaria de %.1f GB (%.1f GB): use uma fonte virtual "
                "a cada N receptores, um raio menor ou um atraso maximo menor."
                % (VSG_MAX_FILE / 1e9, biggest / 1e9))
            return
        total = ntr * ns * 4
        if total > 1e9 and QMessageBox.question(self, title,
                "Serao gravados %.1f GB de VSGs. Continuar?" % (total / 1e9),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        base = self._noiseDir()
        if base is None:
            return
        # the files really used (whole folder loaded: only those with the
        # virtual sources and receivers of the plan) name the VSG set
        used_text = state['path']
        paths = self._noisePaths(state['path'])
        trs = data['traces']
        if isinstance(trs, noise.RowStack) and len(paths) == len(trs.maps):
            used = set()
            for _ln, ms, recv in groups:
                used.update(ms)
                for r in recv.values():
                    used.update(int(v) for v in r)
            u = np.array(sorted(used), dtype=np.int64)
            keep = [paths[k] for k in range(len(paths))
                    if np.any((u >= trs.off[k]) & (u < trs.off[k + 1]))]
            if keep:
                used_text = '; '.join(keep)
        vroot = self._vsgRootFor((self._noisePaths(used_text) or [''])[0])
        out_dir = os.path.join(vroot, self._plotBase(used_text))
        self.noiseSettings['vsg_root_last'] = vroot
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as e:
            QMessageBox.warning(self, title, "Nao foi possivel criar %s:\n%s"
                                % (out_dir, e))
            return

        need = sorted(set(m for g in groups for m in g[1]) |
                      set(int(i) for g in groups for r in g[2].values() for i in r))
        pos = {i: k for k, i in enumerate(need)}
        nsrc = sum(len(g[1]) for g in groups)
        progress = QProgressDialog("Espectros dos receptores...", "Cancelar",
                                   0, len(need) + nsrc, self)
        progress.setWindowTitle(title)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.show()
        QApplication.processEvents()

        def on_spec(i, n):
            progress.setValue(i)
            QApplication.processEvents()
            return not progress.wasCanceled()

        lines, obns = state['lines'], state['obns']
        x, y, z, ids = data['x'], data['y'], data['z'], data['ids']
        defs = noise.CSEIS_HEADERS + vsg_plot.VSG_EXTRA_HEADERS
        written = []
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            res = noise.bandSpectra(data['traces'][need], fs, lo, hi, seg.value(),
                                    whiten.isChecked(), progress=on_spec)
            if res is None:
                return
            spec, bins, nfft = res
            if int(round(T * fs)) > nfft // 2 - 1:
                T = (nfft // 2 - 1) / fs           # limited by the window
            done = len(need)
            for ln, masters, recv in groups:
                progress.setLabelText("VSGs da linha %d..." % ln)
                traces, heads = [], []
                for m in masters:
                    r = recv[m]
                    if not len(r):
                        continue
                    lags, cc = noise.crossCorrelations(
                        spec, bins, nfft, fs, pos[m], [pos[int(i)] for i in r],
                        T, sym.isChecked())
                    dist = np.hypot(x[r] - x[m], y[r] - y[m])
                    az = np.degrees(np.arctan2(x[r] - x[m], y[r] - y[m])) % 360
                    for k, i in enumerate(r):
                        if rcv_box.currentData() == 'line':
                            off = (-1 if obns[i] < obns[m] else 1) * dist[k]
                        else:
                            off = dist[k]
                        heads.append(dict(
                            ffid=obns[m], linenum=lines[i], chan=1,
                            rcv=obns[i], obn_id=noise._idNumber(ids[i]),
                            source=obns[m], sou_line=lines[m], offset=off,
                            vsg=self._vsgId(ids[m], lines[m], obns[m]),
                            rec_x=x[i], rec_y=y[i], rec_wdep=z[i], rec_elev=-z[i],
                            sou_x=x[m], sou_y=y[m], sou_z=z[m], sou_elev=-z[m],
                            delay_time=lags[0] * 1000.0, azim=az[k]))
                    traces.append(cc.astype(np.float32))
                    done += 1
                    progress.setValue(done)
                    QApplication.processEvents()
                    if progress.wasCanceled():
                        return
                if traces:
                    out = os.path.join(out_dir, 'VSG_L%04d%s.cseis'
                                       % (ln, '_sim' if sym.isChecked() else ''))
                    noise.writeCseis(out, np.vstack(traces), fs, heads, defs)
                    written.append(out)
            with open(os.path.join(out_dir, 'vsg_params.json'), 'w') as fh:
                json.dump(dict(noise_file=used_text, fmin=lo, fmax=hi, c=vel,
                               seg_len=seg.value(), whiten=whiten.isChecked(),
                               maxlag=T, symmetric=sym.isChecked(),
                               masters=src_box.currentData(), step=step.value(),
                               receivers=rcv_box.currentData(),
                               radius=radius.value(), files=written), fh, indent=1)
        except ValueError as e:
            QMessageBox.warning(self, title, str(e))
            return
        finally:
            progress.close()
            QApplication.restoreOverrideCursor()
        if not written:
            QMessageBox.warning(self, title, "Nenhum VSG calculado.")
            return
        self._vsgShowComputed()             # the new line joins the map at once
        msg = ("%d fonte(s) virtual(is), %d arquivo(s) em:\n%s\n\n"
               "Banda %.3f-%.3f Hz, atraso maximo %.1f s%s.\n"
               "Cabecalhos: ffid/source = receptor da fonte virtual, sou_line = "
               "sua linha, rcv = receptor, chan = 1, offset, azim, delay_time."
               % (nsrc, len(written), out_dir, lo, hi, T,
                  ", simetrizado" if sym.isChecked() else ""))
        if QMessageBox.question(self, title, msg + "\n\nAbrir o primeiro no SeaView?",
                                QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.Yes) == QMessageBox.Yes:
            self._openSeaView(written[0])

    # ------------------------------------------------------------ Plotar VSG
    @staticmethod
    def _vsgId(sid, line, obn):
        """VSG header: the reference receiver id (line*10000 + receiver)."""
        n = noise._idNumber(sid)
        return n if n else int(line) * 10000 + int(obn)

    def plotVSG(self, choose=False):
        """ Plotar VSG (see _plotVSG); the pressed button follows the map tool. """
        try:
            self._plotVSG(choose)
        finally:
            self._syncToolChecks()

    def _vsgRootDefault(self):
        """ Directory of VSGs used by the VSG buttons (as Plotar VSG). """
        base = self._noiseDir()
        if base is None:
            return None
        cfg = self.noiseSettings
        roots = [r for r in self._vsgRoots() if vsg_plot.vsgSets(r)]
        default = roots[0] if roots else os.path.join(base, VSG_DIR)
        return cfg.get('vsg_root_chosen') \
            if os.path.isdir(cfg.get('vsg_root_chosen') or '') else default

    def _vsgLoadIndex(self, root, title, quiet=False):
        """ VSG sets of `root` -> index (cached) + layer of the virtual
        sources on the map; None (with a message unless quiet) if none. """
        def warn(msg):
            if not quiet:
                QMessageBox.warning(self, title, msg)
        if glob.glob(os.path.join(root, 'VSG_L*.cseis')):        # one set
            sets = [vs for vs in vsg_plot.vsgSets(os.path.dirname(root))
                    if os.path.abspath(vs['dir']) == os.path.abspath(root)]
        else:
            sets = vsg_plot.vsgSets(root)
        if not sets:
            warn( "Nenhum VSG em %s: calcule antes com o "
                                "botao VSG (ou escolha outro diretorio com o botao "
                                "direito no icone)." % root)
            return
        chosen, dup = vsg_plot.mergeSets(sets, root)
        if dup:
            self.statusbar.showMessage("Linhas repetidas (vale o conjunto mais recente): "
                                       + "; ".join("L%s: %s (fora: %s)" % d for d in dup[:4]),
                                       15000)
        index = self._vsgIndex
        if index is None or os.path.abspath(index.dir) != os.path.abspath(root) \
                or getattr(index, '_files', None) != chosen['files']:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                index = vsg_plot.VSGIndex(chosen)
                index._files = list(chosen['files'])
            except (OSError, ValueError) as e:
                warn( "Nao foi possivel ler os VSGs:\n%s" % e)
                return
            finally:
                QApplication.restoreOverrideCursor()
            if not index.sources:
                warn( "Nenhuma fonte virtual em %s." % root)
                return
            if self._vsgWin is not None:
                try:
                    self._vsgWin.setIndex(index)
                except RuntimeError:               # window already deleted
                    self._vsgWin = None
        self._vsgIndex = index
        self._vsgSourcesLayer(index)
        return index

    def _vsgShowComputed(self):
        """ Toolbar VSG (green): the virtual sources already computed go to
        the map at once, as in Plotar VSG (no tool, no message). """
        root = self._vsgRootDefault()
        if root and os.path.isdir(root):
            try:
                self._vsgLoadIndex(root, 'VSG', quiet=True)
            except Exception:
                pass

    def _plotVSG(self, choose=False):
        """ Toolbar Plotar VSG: the lines of virtual sources of the VSG
        directory (default NOISE/VSG: every set in it, one line per noise
        file; a repeated line comes from the newest set) go to the map;
        click a line, then the reference receiver on it: its VSG is plotted
        (window with D(f, c), or straight to SeaView: vsgPlotMode). Right
        click on the map goes back to choosing the line. choose=True (right
        click on the button > Escolher diretorio): directory and mode first. """
        title = 'Plotar VSG'
        base = self._noiseDir()
        if base is None:
            return
        cfg = self.noiseSettings
        roots = [r for r in self._vsgRoots() if vsg_plot.vsgSets(r)]
        default = roots[0] if roots else os.path.join(base, VSG_DIR)
        root = cfg.get('vsg_root_chosen') \
            if os.path.isdir(cfg.get('vsg_root_chosen') or '') else default
        if choose:
            dlg = QDialog(self)
            dlg.setWindowTitle("Plotar VSG -- diretorio e modo")
            form = QFormLayout(dlg)
            edit = QLineEdit(root)
            edit.setMinimumWidth(520)
            pick = QPushButton("Escolher...")

            def browse():
                d = QFileDialog.getExistingDirectory(
                    dlg, "Diretorio de VSGs (DATA/VSG, NOISE/VSG ou um conjunto)", edit.text() or default,
                    QFileDialog.DontUseNativeDialog)
                if d:
                    edit.setText(d)
            pick.clicked.connect(browse)
            row = QHBoxLayout()
            row.addWidget(edit, 1)
            row.addWidget(pick)
            form.addRow("Diretorio:", row)
            mode_combo = QComboBox()
            mode_combo.addItem("Janela do SEISPAS (VSG + D(f, c))", 'window')
            mode_combo.addItem("SeaView direto", 'seaview')
            mode_combo.setCurrentIndex(1 if self.vsgPlotMode() == 'seaview' else 0)
            form.addRow("Ao clicar a referencia:", mode_combo)
            form.addRow(QLabel("<i>Um diretorio VSG junta todos os conjuntos (uma linha por "
                               "arquivo de ruido); um conjunto so tambem serve.<br>"
                               "Depois: clique a linha no mapa e em seguida o receptor "
                               "de referencia.</i>"))
            bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            bb.accepted.connect(dlg.accept)
            bb.rejected.connect(dlg.reject)
            form.addRow(bb)
            if dlg.exec_() != QDialog.Accepted:
                return
            root = edit.text().strip() or default
            # a folder typed/picked here stays; back to the default = automatic
            cfg['vsg_root_chosen'] = '' if os.path.abspath(root) == os.path.abspath(default) else root
            self.setVSGPlotMode(mode_combo.currentData())
        index = self._vsgLoadIndex(root, title)
        if index is None:
            return
        if self.map_canvas.mapTool() is not self.tool_vsgpick:
            self._prevMapTool = self.map_canvas.mapTool()
        self.map_canvas.setMapTool(self.tool_vsgpick)
        nl = len(set(s['line'] for s in index.sources))
        self.statusbar.showMessage(
            "Plotar VSG (%s): clique o OBN de referencia (estrela verde) -- %d linha(s), "
            "%d fontes virtuais; cada clique plota outro VSG"
            % ('SeaView' if self.vsgPlotMode() == 'seaview' else 'janela', nl,
               len(index.sources)), 30000)

    def nakamuraHV(self):
        """ Computation > Nakamura H/V (OBN 4C), toolbar H/V: choose one or
        more .cseis with the 4 components of one or more OBNs (SENSOR 11
        hidrofone, 12 Z, 13 crossline, 14 inline; or chan 1-4), show the OBNs
        on the map and open nakamura.NakamuraWindow (one OBN at a time or
        Calcular todos; PNG/CSV to <Work Directory>/NOISE/NAKAMURA). """
        title = 'Nakamura H/V'
        cfg = self.noiseSettings
        last = cfg.get('hv_file') or ''
        start = last if os.path.isfile(last) else self._dataDir('obn')
        if not os.path.isdir(os.path.dirname(start) if os.path.isfile(start) else start):
            start = self.output_dir or self.input_dir or APP_DIR
        paths, _ = QFileDialog.getOpenFileNames(
            self, 'Dado 4C (hidrofone, Z, crossline, inline) -- um ou mais .cseis',
            start, 'SeaSeis (*.cseis);;Todos (*)',
            options=QFileDialog.DontUseNativeDialog)
        if not paths:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            recs, errs = nakamura.readMany(paths)
        finally:
            QApplication.restoreOverrideCursor()
        if errs:
            QMessageBox.warning(self, title, "Nao foi possivel ler:\n" + "\n".join(
                '%s: %s' % (os.path.basename(p), e) for p, e in errs))
        if not recs:
            return
        warn = [r for r in recs if r.get('warn')]
        if warn:
            QMessageBox.warning(self, title, "Arquivo(s) incompleto(s); usados so "
                                "os tracos inteiros:\n" + "\n".join(
                                    sorted(set(r['warn'] for r in warn))))
        cfg['hv_file'] = paths[0]
        base = self._noiseDir()
        if base is None:
            return
        label = os.path.basename(paths[0]) + (
            ' (+%d)' % (len(paths) - 1) if len(paths) > 1 else '')
        self._hvLayer(recs, paths[0], label=label)
        ext = self.map_canvas.extent()
        pts = [QgsPointXY(r['x'], r['y']) for r in recs]
        if not all(ext.contains(pt) for pt in pts):     # bring the OBNs into view
            if len(pts) == 1:
                self.map_canvas.setCenter(pts[0])
            else:
                box = QgsRectangle(min(p.x() for p in pts), min(p.y() for p in pts),
                                   max(p.x() for p in pts), max(p.y() for p in pts))
                box.scale(1.3)
                if box.width() < ext.width() and box.height() < ext.height():
                    self.map_canvas.setCenter(box.center())
                else:
                    self.map_canvas.setExtent(box)
            self.refreshCanvas()
        if self._hvWin is not None:
            try:
                self._hvWin.close()
            except RuntimeError:
                pass
        self._hvWin = nakamura.NakamuraWindow(
            self, recs, os.path.join(base, 'NAKAMURA'),
            params=cfg.get('hv_params'), on_result=self._hvResult)
        self._hvWin.destroyed.connect(self._hvClosed)
        self._hvWin.show()
        self._hvWin.recompute()

    def _hvClosed(self, *_):
        self._hvWin = None

    def spectrogram(self):
        """ Computation > Espectrograma, toolbar: choose one .cseis (in
        records, e.g. a SEG-Y export not joined, or continuous) and open
        spectro.SpectrogramWindow on its channels (receiver x sensor, the
        hydrophone first); PNG to <Work Directory>/NOISE/ESPECTROGRAMA. """
        title = 'Espectrograma'
        cfg = self.noiseSettings
        last = cfg.get('spec_file') or ''
        start = last if os.path.isfile(last) else self._dataDir()
        if not os.path.isdir(os.path.dirname(start) if os.path.isfile(start) else start):
            start = self.output_dir or self.input_dir or APP_DIR
        path, _ = QFileDialog.getOpenFileName(
            self, 'Espectrograma -- um .cseis (em registros ou continuo)',
            start, 'SeaSeis (*.cseis);;Todos (*)',
            options=QFileDialog.DontUseNativeDialog)
        if not path:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            chans = spectro.readChannels(path)
        except (OSError, ValueError) as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, title, "Nao foi possivel ler %s:\n%s"
                                % (os.path.basename(path), e))
            return
        QApplication.restoreOverrideCursor()
        cfg['spec_file'] = path
        base = self._noiseDir()
        if base is None:
            return
        if self._specWin is not None:
            try:
                self._specWin.close()
            except RuntimeError:
                pass

        def keep(p):
            cfg['spec_params'] = p
        self._specWin = spectro.SpectrogramWindow(
            self, chans, os.path.join(base, 'ESPECTROGRAMA'),
            params=cfg.get('spec_params'), on_params=keep)
        self._specWin.destroyed.connect(self._specClosed)
        self._specWin.show()

    def _specClosed(self, *_):
        self._specWin = None

    def findQuakes(self, path=None):
        """ Computation > Terremotos no dado, toolbar, Layer Order of a data
        layer (`path`): quake.QuakeWindow on the channels of one .cseis.
        Catalogs and PNG in <Work Directory>/NOISE/SISMOS. """
        cfg = self.noiseSettings
        if path is None:
            last = next((q for q in (cfg.get('quake_file'), cfg.get('spec_file'))
                         if q and os.path.isfile(q)), None)
            start = last or self._dataDir()
            if not os.path.exists(start):
                start = self.output_dir or self.input_dir or APP_DIR
            path, _ = QFileDialog.getOpenFileName(
                self, 'Terremotos -- um .cseis (em registros ou continuo)',
                start, 'SeaSeis (*.cseis);;Todos (*)',
                options=QFileDialog.DontUseNativeDialog)
            if not path:
                return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            chans = spectro.readChannels(path)
        except (OSError, ValueError) as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, quake.TITLE, "Nao foi possivel ler %s:\n%s"
                                % (os.path.basename(path), e))
            return
        QApplication.restoreOverrideCursor()
        cfg['quake_file'] = path
        base = self._noiseDir()
        if base is None:
            return
        if self._quakeWin is not None:
            try:
                if not self._quakeWin.close():
                    return                      # still searching
            except RuntimeError:
                pass
        tr = QgsCoordinateTransform(QgsCoordinateReferenceSystem(self.projectCRS),
                                    QgsCoordinateReferenceSystem('EPSG:4326'), self.project)

        def lonlat(x, y):
            try:
                q = tr.transform(QgsPointXY(x, y))
            except QgsCsException:
                return 999.0, 999.0
            return q.x(), q.y()

        def keep(p):
            cfg['quake_params'] = p
        win = self._quakeWin = quake.QuakeWindow(
            self, chans, os.path.join(base, 'SISMOS'), lonlat,
            params=cfg.get('quake_params'), on_params=keep)

        def closed(*_):
            if self._quakeWin is win:
                self._quakeWin = None
        win.destroyed.connect(closed)
        win.show()

    def _quakesOfLayer(self, key):
        """Layer Order > Achar terremotos: one of the files of the layer."""
        files = [q for q in self._dataLayerFiles(key) if q.lower().endswith('.cseis')]
        if not files:
            self.findQuakes()
            return
        if len(files) > 1:
            names = [os.path.basename(q) for q in files]
            name, ok = QInputDialog.getItem(self, quake.TITLE, 'Arquivo da camada:',
                                            names, 0, False)
            if not ok:
                return
            files = [files[names.index(name)]]
        self.findQuakes(files[0])

    def _hvLayer(self, recs, path, results=None, label=None):
        """Map layer of the 4C OBNs of the file(s) (f0, A0 once computed)."""
        results = results or {}
        lay = self._memLayer('Point', [('id', QVariant.String),
                                       ('linha', QVariant.Int),
                                       ('node', QVariant.Int),
                                       ('lamina', QVariant.Double),
                                       ('f0', QVariant.Double),
                                       ('A0', QVariant.Double)])
        feats = []
        for r in recs:
            f = QgsFeature(lay.fields())
            f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(r['x'], r['y'])))
            f0, a0 = results.get(r['id'], (None, None))
            f.setAttributes([r['id'], r['line'], r['node'], r['wdep'], f0, a0])
            feats.append(f)
        lay.dataProvider().addFeatures(feats)
        lay.updateExtents()
        self._hvRecs, self._hvPath = recs, path
        self._hvLabel = label or getattr(self, '_hvLabel', None) or os.path.basename(path)
        self._hvResults = dict(results)
        self._addGeneratedLayer(
            'hv_obn', 'OBN 4C (Nakamura) -- %s' % self._hvLabel, lay,
            path, 'point', style=dict(color=QColor('#6a1b9a'), size=4.0,
                                      shape='diamond'))
        self.refreshCanvas()

    def _hvResult(self, rec, res):
        """After each H/V: keep the parameters and put f0/A0 on the layer."""
        self.noiseSettings['hv_params'] = res['params']   # view kept up to date
        if getattr(self, '_hvRecs', None) is None:
            return
        self._hvResults[rec['id']] = (round(res['f0'], 4), round(res['A0'], 3))
        self._hvLayer(self._hvRecs, self._hvPath, self._hvResults)
        self.statusbar.showMessage('Nakamura OBN %s: f0 = %.3f Hz, A0 = %.2f'
                                   % (rec['id'], res['f0'], res['A0']), 15000)

    def _vsgSourcesLayer(self, index):
        """ 'vsg_sources': every virtual source (OBN) of the VSG directory,
        all lines; clicking one plots its VSG (its line is implied). """
        fields = [('vsg', QVariant.String), ('linha', QVariant.Int),
                  ('receptor', QVariant.Int), ('profundidade', QVariant.Double)]
        lay = self._memLayer('Point', fields)
        feats = []
        for s in index.sources:
            f = QgsFeature(lay.fields())
            f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(s['x'], s['y'])))
            f.setAttributes([str(s['id']), s['line'], s['obn'], s['z']])
            feats.append(f)
        lay.dataProvider().addFeatures(feats)
        lay.updateExtents()
        for key in ('vsg_receivers', 'vsg_master', 'vsg_lines', 'vsg_line_sel'):
            if key in self.layers:
                self._unloadLayer(key)
        nl = len(set(s['line'] for s in index.sources))
        self._addGeneratedLayer(
            'vsg_sources', 'Fontes virtuais (VSG) -- %s (%d linha(s))'
            % (os.path.basename(index.dir), nl), lay, index.dir,
            'point', style=dict(color=QColor('#007a3d'), size=3.5, shape='star'))
        self.refreshCanvas()

    def _vsgSelected(self, i):
        """Map layers of the VSG shown: reference receiver and receivers."""
        index = self._vsgIndex
        if index is None:
            return
        s = index.sources[i]
        h = index.files[s['file']][3]
        rows = s['rows']
        fields = [('id', QVariant.String), ('linha', QVariant.Int),
                  ('receptor', QVariant.Int), ('offset', QVariant.Double)]
        lay = self._memLayer('Point', fields)
        feats = []
        for r in rows:
            f = QgsFeature(lay.fields())
            f.setGeometry(QgsGeometry.fromPointXY(
                QgsPointXY(float(h['rec_x'][r]), float(h['rec_y'][r]))))
            f.setAttributes([str(int(h['obn_id'][r])), int(h['linenum'][r]),
                             int(h['rcv'][r]), float(h['offset'][r])])
            feats.append(f)
        lay.dataProvider().addFeatures(feats)
        lay.updateExtents()
        self._addGeneratedLayer(
            'vsg_receivers', 'Receptores do VSG L%d R%d (%d)'
            % (s['line'], s['obn'], len(rows)), lay, index.dir, 'point',
            style=dict(color=QColor('#e6007e'), size=2.6, shape='circle'))
        lay = self._memLayer('Point', [('vsg', QVariant.String),
                                       ('linha', QVariant.Int),
                                       ('receptor', QVariant.Int)])
        f = QgsFeature(lay.fields())
        f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(s['x'], s['y'])))
        f.setAttributes([str(s['id']), s['line'], s['obn']])
        lay.dataProvider().addFeatures([f])
        lay.updateExtents()
        self._addGeneratedLayer(
            'vsg_master', 'Fonte virtual A = L%d R%d' % (s['line'], s['obn']),
            lay, index.dir, 'point',
            style=dict(color=QColor('#ffd400'), size=6.0, shape='star'))
        self.refreshCanvas()

    def _syncToolChecks(self):
        """ The pressed toolbar tool = the map tool in use (Pan, Zoom In,
        Info, Connect, Plotar VSG); none pressed for the other click tools. """
        tool = self.map_canvas.mapTool()
        acts = {self.tool_pan_tool: 'actionPan', self.tool_zoomin: 'actionZoomin',
                self.tool_info: 'actionInfo', self.tool_connect: 'connect_action',
                self.tool_vsgpick: 'actionPlotVSG', self.tool_linesel: 'actionLineSel'}
        act = getattr(self, acts.get(tool, ''), None)
        if act is not None:
            act.setChecked(True)
        else:
            cur = self.toolGroup.checkedAction()
            if cur is not None:
                self.toolGroup.setExclusive(False)
                cur.setChecked(False)
                self.toolGroup.setExclusive(True)

    def vsgPlotMode(self):
        m = self.noiseSettings.get('vsg_plot_mode', 'window')
        return m if m in ('window', 'seaview') else 'window'

    def setVSGPlotMode(self, mode):
        """Plotar VSG: 'window' (SEISPAS window, VSG + D(f, c)) or 'seaview'
        (each clicked VSG written to NOISE/PLOT and opened in SeaView)."""
        self.noiseSettings['vsg_plot_mode'] = mode
        for m, a in self.vsgModeActs.items():
            a.setChecked(m == mode)
        self.actionPlotVSG.setText('Plotar VSG (%s)' % (
            'SeaView' if mode == 'seaview' else 'janela + D(f, c)'))
        if mode == 'seaview' and self._vsgWin is not None:
            try:
                self._vsgWin.close()
            except RuntimeError:
                self._vsgWin = None

    def _vsgModeRefresh(self):
        """Check marks of the Plotar VSG mode menu = mode of the project."""
        mode = self.vsgPlotMode() if hasattr(self, 'noiseSettings') else 'window'
        for m, a in self.vsgModeActs.items():
            a.setChecked(m == mode)

    def _vsgShow(self, i):
        """The VSG of virtual source i: in the window, or straight to SeaView."""
        if self.vsgPlotMode() == 'seaview':
            self._vsgSelected(i)
            try:
                out = vsg_plot.writeVSG(self._vsgIndex, i, self._plotDir())
            except (OSError, ValueError) as e:
                QMessageBox.warning(self, 'Plotar VSG', str(e))
                return
            s = self._vsgIndex.sources[i]
            self.statusbar.showMessage("VSG L%d R%d -> SeaView (%s)" % (
                s['line'], s['obn'], os.path.basename(out)), 10000)
            self._openSeaView(out)
            return
        if self._vsgWin is None:
            self._vsgWin = vsg_plot.VSGWindow(
                self, self._vsgIndex, on_select=self._vsgSelected,
                plot_dir=self._plotDir(), seaview=self._openSeaView)
            self._vsgWin.destroyed.connect(self._vsgClosed)
        win = self._vsgWin
        win.show()
        win.raise_()
        win.select(i)

    def _vsgPicked(self, point, button=None):
        """ Plotar VSG click: the nearest virtual source (any line) -> its VSG. """
        index = self._vsgIndex
        if index is None:
            self.map_canvas.setMapTool(self._prevMapTool or self.tool_pan_tool)
            return
        if button == Qt.RightButton:
            return
        i, d = index.nearest(point.x(), point.y())
        tol = max(10 * self.map_canvas.mapUnitsPerPixel(), 0.5 * index.spacing)
        if d > tol:
            ln = self._lineAtPoint(point)
            if ln is not None and ln not in {s_['line'] for s_ in index.sources}:
                self._mapToast("Linha %d ainda sem VSGs calculados<br><span style="
                               "'font-size:9pt'>Calcule com o botao VSG (verde) ou, "
                               "com a seta, botao direito &gt; Calcular VSGs</span>" % ln)
                return
            self.statusbar.showMessage(
                "Nenhuma fonte virtual perto do clique (a mais proxima: L%d R%d a %.0f m)"
                % (index.sources[i]['line'], index.sources[i]['obn'], d), 8000)
            return
        self._vsgShow(i)

    def _lineAtPoint(self, point):
        """ Line of the receiver clicked: a Load Data node or an OBN/PRM
        receiver within 10 pixels; None if none. """
        hit = self._nearestDataNode(point)
        if hit is not None:
            return hit[1]
        tol = 10 * self.map_canvas.mapUnitsPerPixel()
        ids, dist, _z = self._nearestReceivers(np.array([point.x()]), np.array([point.y()]))
        if ids[0] and dist[0] <= tol:
            try:
                return int(noise.lineObn([ids[0]])[0][0])
            except Exception:
                return None
        return None

    def _mapToast(self, html, ms=3500):
        """ Brief message in the middle-top of the map; disappears alone. """
        lab = getattr(self, '_toast', None)
        if lab is None:
            lab = self._toast = QLabel(self.map_canvas)
            lab.setTextFormat(Qt.RichText)
            lab.setAlignment(Qt.AlignCenter)
            lab.setStyleSheet(
                "QLabel { background: rgba(40,40,40,215); color: white; "
                "border-radius: 6px; padding: 8px 14px; font-size: 11pt; }")
            self._toastTimer = QTimer(self)
            self._toastTimer.setSingleShot(True)
            self._toastTimer.timeout.connect(lab.hide)
        lab.setText(html)
        lab.adjustSize()
        lab.move(max((self.map_canvas.width() - lab.width()) // 2, 0), 18)
        lab.show()
        lab.raise_()
        self._toastTimer.start(ms)

    def _vsgClosed(self, *_):
        # the VSG tool stays on: the next click picks another reference
        self._vsgWin = None

    def _noiseCorrParams(self, data):
        meta = data['meta']
        cfg = self.noiseSettings
        return self._noiseBand(meta, data['fs'], cfg['dir_fmin'],
                               cfg['dir_fmax']) + (cfg['dir_c'] or meta.get('c', 1500.0),)

    @staticmethod
    def _noiseBand(meta, fs, lo=None, hi=None):
        """ (fmin, fmax) [Hz]: the values typed (lo/hi, 0/None = automatic),
        else the band of the file's .json, else automatic for the sampling:
        5-80 Hz when it fits, otherwise up to 90% of Nyquist with fmin =
        fmax/100 (e.g. 10 Hz recorded data -> 0.045-4.5 Hz). """
        nyq = fs / 2.0
        hi = hi or meta.get('fmax') or min(80.0, 0.9 * nyq)
        lo = lo or meta.get('fmin') or (5.0 if 5.0 < hi / 2.0 else hi / 100.0)
        return lo, hi

    def _plotDir(self):
        """<Work Directory>/NOISE/PLOT: the .cseis written for SeaView."""
        base = self._noiseDir()
        if base is None:
            raise ValueError("nao foi possivel criar a pasta %s" % NOISE_DIR)
        d = os.path.join(base, 'PLOT')
        os.makedirs(d, exist_ok=True)
        return d

    def _plotBase(self, path):
        paths = self._noisePaths(path)
        base = os.path.splitext(os.path.basename(paths[0]))[0]
        return base if len(paths) == 1 else base + '_e_outros'

    def _noiseTracesCseis(self, data, path, line=None, band=None, detrend=False,
                          only=None):
        """Traces of one line (None = all, sorted by line/OBN) -> .cseis for
        SeaView: ffid/linenum = line, rcv = OBN, chan = 1 (one component:
        SeaView's Interferometria pairs traces by chan), rec_x/rec_y/rec_wdep
        = OBN, sou_x/sou_y/sou_z = modelled source (depth), offset =
        horizontal source-OBN distance. only: set of node ids (the nodes
        selected on the map) instead of the line."""
        lines, obns = noise.lineObn(data['ids'])
        if only is not None:
            sel = np.flatnonzero([str(s) in only for s in data['ids']])
            if not len(sel):
                raise ValueError("nenhum dos nodes selecionados esta no arquivo")
        else:
            sel = (np.arange(len(lines)) if line is None
                   else np.flatnonzero(lines == line))
        sel = sel[np.lexsort((obns[sel], lines[sel]))]
        src = data['meta'].get('source')
        t0 = data['meta'].get('t0') if data['meta'].get('source_h5') else None
        start = {} if t0 is None else noise.timeHeads(t0)
        x, y, z = data['x'], data['y'], data['z']
        heads = []
        for i in sel:
            h = dict(start, ffid=lines[i], linenum=lines[i], chan=1, rcv=obns[i],
                     obn_id=noise._idNumber(data['ids'][i]), rec_x=x[i], rec_y=y[i],
                     rec_wdep=z[i], rec_elev=-z[i])
            if src:
                h.update(sou_x=src[0], sou_y=src[1], sou_z=src[2], sou_elev=-src[2],
                         offset=math.hypot(x[i] - src[0], y[i] - src[1]))
            heads.append(h)
        out = os.path.join(self._plotDir(), '%s_%s.cseis' % (
            self._plotBase(path), 'sel%d' % len(sel) if only is not None
            else 'todas' if line is None else 'L%04d' % line))
        tr = data['traces'][sel]
        if detrend:                         # mean + linear trend of each trace
            tr = noise.detrend(tr)
        if band:                                        # (fmin, fmax): filter
            tr = np.vstack([noise._bandpass(t, data['fs'], band[0], band[1])
                            for t in tr]).astype(np.float32)
        noise.writeCseis(out, tr, data['fs'], heads, noise.CSEIS_HEADERS +
                         (noise.TIME_HEADERS if start else []))
        return out

    def _addGeneratedLayer(self, key, title, layer, path, geom, prev=None,
                           top=True, style=None, **extra):
        """ Add a computed layer under its fixed `key`. `prev` = (style,
        layer-order position, visible) of the layer it replaces, kept; a
        new one goes on top (or at the bottom with top=False). `extra`
        goes into its dynDefs entry (bathy source, zrange, ...); `style`
        overrides the default style of a brand-new layer. """
        if prev is None and key in self.layers:      # replacing it here
            prev = (self.styles.get(key),
                    self.layerOrder.index(key) if key in self.layerOrder else None,
                    self._isVisible(key))
            self._unloadLayer(key)
        old_style, pos, visible = prev or (None, None, True)
        old_style = self._pendingStyle.pop(key, None) or old_style
        self.dynDefs[key] = dict(title=title, geom=geom, source=path,
                                 file=path, generated=True, **extra)
        self.styles[key] = old_style or dict(dict(
            color=QColor(BATHY_CONTOUR_COLOR), size=2.0, opacity=1.0,
            shape='circle', width=0.4, fill=False), **(style or {}))
        layer.setName(title)
        layer.setCustomProperty('prm_file', path)
        self.project.addMapLayer(layer, False)
        self.layers[key] = layer
        if key in self.layerOrder:
            self.layerOrder.remove(key)
        if pos is None:
            pos = 0 if top else len(self.layerOrder)
        self.layerOrder.insert(min(pos, len(self.layerOrder)), key)
        self._setVisible(key, visible)
        if geom == 'raster':
            self._applyRasterRenderer(key)
        else:
            self._applyStyle(key)

    # ------------------------------------------------------------------
    # LAYER ORDER panel
    # ------------------------------------------------------------------
    @staticmethod
    def _shapeSymbol(shape, color, size):
        props = {'name': shape, 'color': color, 'size': str(size)}
        if shape in LINE_ONLY_SHAPES:
            props.update({'outline_color': color, 'outline_width': '0.5'})
        return QgsMarkerSymbol.createSimple(props)

    def _layerSymbol(self, key):
        """Symbol for layer `key` from its style: a marker for points, a
        line for lines, outline (+ optional translucent fill) for polygons."""
        st = self.styles[key]
        color = st['color'].name()
        kind = self._geomKind(key)
        if kind == 'line':
            sym = QgsLineSymbol.createSimple({'color': color,
                                              'width': str(st.get('width', 0.5))})
            if self._def(key).get('arrows'):       # arrow head at the end
                head = QgsSimpleMarkerSymbolLayer(
                    Qgis.MarkerShape.ArrowHeadFilled,
                    2.0 + 3.0 * float(st.get('width', 0.5)))
                head.setColor(st['color'])
                head.setStrokeColor(st['color'])
                ml = QgsMarkerLineSymbolLayer()
                ml.setPlacements(Qgis.MarkerLinePlacement.LastVertex)
                ml.setSubSymbol(QgsMarkerSymbol([head]))
                sym.appendSymbolLayer(ml)
            return sym
        if kind == 'polygon':
            fill = QColor(st['color'])
            fill.setAlpha(90)
            return QgsFillSymbol.createSimple({
                'color': '%d,%d,%d,%d' % fill.getRgb(),
                'style': 'solid' if st.get('fill') else 'no',
                'outline_color': color,
                'outline_width': str(st.get('width', 0.5))})
        return self._shapeSymbol(st['shape'], color, st['size'])

    # -- per-layer lookups that work for fixed (LAYER_DEFS) and GPKG layers
    def _def(self, key):
        return LAYER_DEFS.get(key) or self.dynDefs[key]

    def _title(self, key):
        return self._def(key)['title']

    def _geomKind(self, key):
        return self._def(key).get('geom', 'point')

    def _isVisible(self, key):
        return self.layerVisible.get(key, False)

    def _setVisible(self, key, visible):
        self.layerVisible[key] = bool(visible)

    def _symbolPixmap(self, key, size=16):
        """Preview of the layer's current marker (with its opacity)."""
        st = self.styles[key]
        if self._geomKind(key) == 'raster' or self._def(key).get('tomo'):
            return self._rampPixmap(self._def(key)['stops'], size, size,
                                    st['opacity'])
        src = QgsSymbolLayerUtils.symbolPreviewPixmap(self._layerSymbol(key),
                                                      QSize(size, size))
        pm = QPixmap(src.size())
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setOpacity(st['opacity'])
        p.drawPixmap(0, 0, src)
        p.end()
        return pm

    @staticmethod
    def _rampPixmap(stops, w, h, opacity=1.0, horizontal=False):
        """Color ramp (shallow at the top / left) for raster layers."""
        pm = QPixmap(w, h)
        pm.fill(Qt.transparent)
        zmin, zmax = stops[0][0], stops[-1][0]
        grad = QLinearGradient(0, 0, w if horizontal else 0, 0 if horizontal else h)
        for lv, rgb in stops:
            t = 0.0 if zmax <= zmin else (lv - zmin) / (zmax - zmin)
            grad.setColorAt(t, QColor(*rgb))
        p = QPainter(pm)
        p.setOpacity(opacity)
        p.fillRect(0, 0, w, h, grad)
        p.setOpacity(1.0)
        p.setPen(QColor(90, 90, 90))
        p.drawRect(0, 0, w - 1, h - 1)
        p.end()
        return pm

    def _countText(self, key):
        """'(n)' features, or the value range for a raster layer."""
        d = self._def(key)
        if d.get('tomo'):
            return "(%d celulas)" % self.layers[key].featureCount()
        if self._geomKind(key) == 'raster':
            if d.get('beam'):
                return "(%.0f a %.0f dB)" % (d['stops'][0][0], d['stops'][-1][0])
            return "(%.1f - %.1f m)" % (d['stops'][0][0], d['stops'][-1][0])
        return "(%d)" % self.layers[key].featureCount()

    def _updateLayerOrderPanel(self):
        lst = self.layerOrderList
        lst.blockSignals(True)
        try:
            lst.clear()
            for key in self.layerOrder:
                layer = self.layers.get(key)
                if layer is None:
                    continue
                title = self._title(key)
                item = QListWidgetItem(QIcon(self._symbolPixmap(key)),
                                       "%s  %s" % (title, self._countText(key)))
                item.setData(Qt.UserRole, key)
                item.setToolTip("%s -- %s\nDuplo clique / botao direito: "
                                "estilo, renomear, remover"
                                % (title, layer.customProperty('prm_file', '')
                                   or layer.source().split('?')[0]))
                item.setFlags((item.flags() | Qt.ItemIsUserCheckable
                               | Qt.ItemIsDragEnabled) & ~Qt.ItemIsDropEnabled)
                item.setCheckState(Qt.Checked if self._isVisible(key)
                                   else Qt.Unchecked)
                lst.addItem(item)
        finally:
            lst.blockSignals(False)
        self.actLayerOrder.setChecked(self.layerOrderVisible)
        show = self.layerOrderVisible and lst.count() > 0
        self.layerOrderPanel.setVisible(show)
        if show:
            self.layerOrderPanel.raise_()
            self._sizeLayerOrderPanel()
            self._placePanel(self.layerOrderPanel, 'layer_order',
                             lambda w: QPoint(10, 10))

    def _sizeLayerOrderPanel(self):
        panel, lst = self.layerOrderPanel, self.layerOrderList
        user = self.panelGeom.get('layer_order_size')
        if user:
            panel.resize(int(user[0]), int(user[1]))
            return
        fm = QFontMetrics(lst.font())
        text_w = max((fm.width(lst.item(i).text()) for i in range(lst.count())),
                     default=0)
        lst.setFixedHeight(min(270, lst.count() * (fm.height() + 10) + 10))
        panel.adjustSize()
        lst.setMinimumHeight(40)
        lst.setMaximumHeight(16777215)
        panel.resize(max(200, text_w + 90), panel.height())

    def _onLayerOrderItemChanged(self, item):
        key = item.data(Qt.UserRole)
        if key not in self.layers:
            return
        self._setVisible(key, item.checkState() == Qt.Checked)
        # rebuilding the list from inside its own signal is unsafe -- defer
        QTimer.singleShot(0, self.refreshCanvas)
        self._saveParams()

    def _onLayerOrderRowsMoved(self, *args):
        lst = self.layerOrderList
        order = [lst.item(i).data(Qt.UserRole) for i in range(lst.count())]
        self.layerOrder = order + [k for k in self.layerOrder if k not in order]
        QTimer.singleShot(0, self.refreshCanvas)
        self._saveParams()

    def _editLayer(self, key):
        """Double click in LAYER ORDER: the bathymetry dialogs for the
        bathymetry layers, Layer Preferences for the others."""
        d = self.dynDefs.get(key, {})
        if d.get('bathy') and d['geom'] == 'raster':
            self.editRasterColors(d['bathy'])
        elif d.get('bathy'):
            self.editContours(d['bathy'])
        else:
            self.editLayerStyle(key)

    def _layerOrderContextMenu(self, pos):
        lst = self.layerOrderList
        item = lst.itemAt(pos)
        key = item.data(Qt.UserRole) if item is not None else None
        menu = QMenu(self)
        if key:
            if self.dynDefs.get(key, {}).get('data'):
                path = self.dynDefs[key]['file']
                menu.addAction('Plotar dado (SeaView)...').triggered.connect(
                    lambda _=False: self.plotNoise(path))
                menu.addAction('Selecionar nodes no mapa para plotar...'
                               ).triggered.connect(
                    lambda _=False: self.plotNoise(path, sel_key=key,
                                                   start_select=True))
                nsel = len(self._dataSel.get(key) or ())
                if nsel:
                    menu.addAction('Plotar nodes selecionados (%d)...' % nsel
                                   ).triggered.connect(
                        lambda _=False: self.plotNoise(path, sel_key=key,
                                                       use_sel=True))
                    menu.addAction('Limpar selecao de nodes').triggered.connect(
                        lambda _=False: self._setDataSel(key, set()))
                menu.addAction('Achar terremotos no dado...').triggered.connect(
                    lambda _=False: self._quakesOfLayer(key))
                menu.addSeparator()
            if not self.dynDefs.get(key, {}).get('bathy'):
                menu.addAction('Layer Preferences (simbolo, cor, tamanho, opacidade)...'
                           ).triggered.connect(lambda _=False: self.editLayerStyle(key))
            bsrc = self.dynDefs.get(key, {}).get('bathy')
            if bsrc and self._geomKind(key) == 'raster':
                menu.addAction('Escala de cores / intervalos (raster)...'
                               ).triggered.connect(
                    lambda _=False: self.editRasterColors(bsrc))
                menu.addAction('Curvas de nivel: intervalo e cores...'
                               ).triggered.connect(
                    lambda _=False: self.editContours(bsrc))
                menu.addAction('Recalcular batimetria').triggered.connect(
                    lambda _=False: self.computeBathymetry(bsrc))
            elif bsrc:
                menu.addAction('Curvas de nivel: intervalo e cores...'
                               ).triggered.connect(
                    lambda _=False: self.editContours(bsrc))
                menu.addAction('Escala de cores / intervalos (raster)...'
                               ).triggered.connect(
                    lambda _=False: self.editRasterColors(bsrc))
            if key in self.dynDefs and not bsrc:
                menu.addAction('Renomear camada...').triggered.connect(
                    lambda _=False: self.renameLayer(key))
            menu.addAction('Zoom na camada').triggered.connect(
                lambda _=False: self.zoomToLayer(key))
            menu.addSeparator()
            menu.addAction('Remover camada').triggered.connect(
                lambda _=False: self.removeLayer(key))
        else:
            menu.addAction('Ajustar tamanho aos nomes').triggered.connect(
                lambda _=False: self._layerOrderAutoSize())
        menu.addAction('Descarregar Todas').triggered.connect(
            lambda _=False: self.unloadAllLayers())
        menu.exec_(lst.viewport().mapToGlobal(pos))

    def _layerOrderResized(self, size):
        self.panelGeom['layer_order_size'] = [size.width(), size.height()]
        self._saveParams()

    def _layerOrderAutoSize(self):
        self.panelGeom.pop('layer_order_size', None)
        self._updateLayerOrderPanel()
        self._saveParams()

    def setLayerOrderVisible(self, visible):
        self.layerOrderVisible = bool(visible)
        self._updateLayerOrderPanel()
        self._saveParams()

    # ------------------------------------------------------------------
    # Legend
    # ------------------------------------------------------------------
    def _legendTicks(self, key):
        """ (values, labels, caption) of the color bar of a raster layer in
        the legend: every 5 dB for the beamforming map (0 dB = peak), min /
        middle / max (m) for a bathymetry raster. """
        d = self._def(key)
        lo, hi = d['stops'][0][0], d['stops'][-1][0]
        if d.get('tomo'):
            vals = [lo, (lo + hi) / 2.0, hi]
            fmt = "%.0f" if max(abs(lo), abs(hi)) >= 100 else "%.1f"
            return vals, [fmt % v for v in vals], d.get('caption', '')
        if d.get('beam'):
            vals = [v for v in range(int(math.ceil(lo / 5.0)) * 5, int(hi) + 1, 5)]
            return (vals, ["%d" % v for v in vals],
                    "dB do pico (0 = fonte mais provavel; -3 = metade)")
        vals = [lo, (lo + hi) / 2.0, hi]
        return vals, ["%.0f" % v for v in vals], "m"

    def _buildLegendPixmap(self, keys):
        font = self.font()
        title_font = self.font()
        title_font.setBold(True)
        small = self.font()
        small.setPointSizeF(max(self.font().pointSizeF() * 0.85, 6.0))
        fm, tfm, sfm = QFontMetrics(font), QFontMetrics(title_font), QFontMetrics(small)
        icon, pad, gap = 16, 8, 6
        bar_w, bar_h = 200, 12
        row_h = max(icon, fm.height()) + 4
        rows = ["%s  %s" % (self._title(k), self._countText(k)) for k in keys]
        bars = {k: self._legendTicks(k) for k in keys
                if (self._geomKind(k) == 'raster' or self._def(k).get('tomo'))
                and self._def(k).get('stops')}
        bar_block = bar_h + 2 + sfm.height() * 2 + 6     # bar, ticks, caption
        title = "LEGENDA"
        w = max([tfm.width(title) + 24] +
                [icon + gap + fm.width(r) for r in rows] +
                [icon + gap + max(bar_w, sfm.width(t[2])) + sfm.width("-00") // 2
                 for t in bars.values()]) + 2 * pad
        h = (pad + tfm.height() + 4 + row_h * len(rows) + bar_block * len(bars)
             + pad)
        pm = QPixmap(w, h)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(150, 150, 150), 1))
        p.setBrush(QColor(255, 255, 255, 225))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 5, 5)
        p.setPen(QColor(40, 40, 40))
        p.setFont(title_font)
        y = pad
        p.drawText(pad, y + tfm.ascent(), title)
        y += tfm.height() + 4
        p.setFont(font)
        for key, text in zip(keys, rows):
            p.drawPixmap(pad, y + (row_h - icon) // 2, self._symbolPixmap(key, icon))
            p.drawText(pad + icon + gap, y + (row_h + fm.ascent() - fm.descent()) // 2,
                       text)
            y += row_h
            if key in bars:
                vals, labels, caption = bars[key]
                stops = self._def(key)['stops']
                lo, hi = stops[0][0], stops[-1][0]
                x0 = pad + icon + gap
                p.drawPixmap(x0, y, self._rampPixmap(
                    stops, bar_w, bar_h, self.styles[key]['opacity'],
                    horizontal=True))
                p.setFont(small)
                p.setPen(QColor(40, 40, 40))
                for v, lab in zip(vals, labels):
                    t = 0.0 if hi <= lo else (v - lo) / (hi - lo)
                    xt = x0 + int(round(t * (bar_w - 1)))
                    p.drawLine(xt, y + bar_h, xt, y + bar_h + 3)
                    p.drawText(xt - sfm.width(lab) // 2,
                               y + bar_h + 3 + sfm.ascent(), lab)
                p.drawText(x0, y + bar_h + 3 + sfm.height() + sfm.ascent(), caption)
                p.setFont(font)
                y += bar_block
        p.end()
        return pm

    def _updateLegend(self):
        self.actLegend.setChecked(self.legendVisible)
        keys = self._visibleKeys()
        if not self.legendVisible or not keys:
            self.legend.hide()
            return
        pm = self._buildLegendPixmap(keys)
        self.legend.setPixmap(pm)
        self.legend.resize(pm.size())
        self.legend.show()
        self.legend.raise_()
        self._placePanel(self.legend, 'legend',
                         lambda w: QPoint(self.map_canvas.width() - w.width() - 10, 10))

    def setLegendVisible(self, visible):
        self.legendVisible = bool(visible)
        self._updateLegend()
        self._saveParams()

    def _resetLegendPosition(self):
        self.panelGeom.pop('legend', None)
        self._updateLegend()
        self._saveParams()

    # ------------------------------------------------------------------
    # Panel placement (shared by LAYER ORDER and the legend)
    # ------------------------------------------------------------------
    def _placePanel(self, widget, key, default_pos):
        pos = self.panelGeom.get(key)
        pos = QPoint(int(pos[0]), int(pos[1])) if pos else default_pos(widget)
        widget.move(clamp_to_parent(widget, pos))

    def _panelMoved(self, key, pos):
        self.panelGeom[key] = [pos.x(), pos.y()]
        self._saveParams()

    def resetPanels(self):
        self.panelGeom = {}
        self.layerOrderVisible = self.legendVisible = True
        self.refreshCanvas()
        self._saveParams()

    def _positionLineInfo(self):
        if self.lineInfo.isVisible():
            m = 10
            self.lineInfo.move(max(self.map_canvas.width() - self.lineInfo.width() - m, 0),
                               max(self.map_canvas.height() - self.lineInfo.height() - m, 0))

    def _positionLogo(self):
        if self.logoLabel is not None:
            margin = 10
            self.logoLabel.move(margin, max(self.map_canvas.height()
                                            - self.logoLabel.height() - margin, 0))

    def eventFilter(self, obj, event):
        if obj is self.map_canvas and event.type() == QEvent.Resize:
            self._positionLogo()
            self._positionLineInfo()
            if self.layerOrderPanel.isVisible():
                self._placePanel(self.layerOrderPanel, 'layer_order',
                                 lambda w: QPoint(10, 10))
            if self.legend.isVisible():
                self._placePanel(self.legend, 'legend',
                                 lambda w: QPoint(self.map_canvas.width() - w.width() - 10, 10))
        return QMainWindow.eventFilter(self, obj, event)

    # ------------------------------------------------------------------
    # Map tools
    # ------------------------------------------------------------------
    def zoomExtent(self):
        self.map_canvas.zoomToFullExtent()
        self.map_canvas.refresh()

    def _fullZoomSoon(self):
        """ After loading/importing layers: Full Zoom + refresh now and
        again once the event loop runs (dialogs, canvas resize). """
        self.refreshCanvas()
        self.zoomExtent()
        QTimer.singleShot(150, self.zoomExtent)

    def zoomOut(self):
        self.map_canvas.zoomOut()

    def _toolbarContextMenu(self, pos):
        act = self.toolbar.actionAt(pos)
        if act is self.connect_action:
            self.connectModeMenu.exec_(self.toolbar.mapToGlobal(pos))
        elif act is self.actionReceivers:
            self.receiversMenu.exec_(self.toolbar.mapToGlobal(pos))
        elif act is self.actionLineSel:
            self.selModeMenu.exec_(self.toolbar.mapToGlobal(pos))
        elif act is self.actionPlotVSG:
            self.vsgModeMenu.exec_(self.toolbar.mapToGlobal(pos))

    def createPopupMenu(self):
        """No QMainWindow right-click popup ("Map Tools" toolbar toggle) on
        the menu bar or toolbar."""
        return None

    def setConnectMode(self, mode, activate=True):
        """Connect: 'distance' (distance/azimuth) or 'area' (polygon)."""
        self.tool_connect.setMode(mode)
        for m, a in self.connectModeActs.items():
            a.setChecked(m == mode)
        if mode == 'area':
            tip = ('Medir AREA: clique os vertices; direito/duplo clique fecha o '
                   'poligono, Esc apaga. Setinha/botao direito no icone troca o modo.')
            self.connect_action.setText('Connect (area)')
        else:
            tip = ('Medir DISTANCIA/azimute: clique os pontos; direito termina, Esc '
                   'apaga, Ctrl desliga o ima. Setinha/botao direito no icone troca o modo.')
            self.connect_action.setText('Connect (distancia)')
        self.connect_action.setStatusTip(tip)
        self.connect_action.setToolTip(tip)
        if activate:
            self.connect_action.setChecked(True)
            self.map_canvas.setMapTool(self.tool_connect)
            self.statusbar.showMessage(tip, 6000)

    def showXY(self, p):
        """ SLOT. Show coordinates, rounded to 1 decimal place """
        self.lblXY.setText("%.1f | %.1f" % (p.x(), p.y()))

    def showScale(self, scale):
        """ SLOT. Show scale """
        self.lblScale.setText("Scale 1:%d" % round(scale))

    def toggleStatusbar(self, state):
        self.viewStatusbar = bool(state)
        self.statusbar.setVisible(self.viewStatusbar)
        self._saveParams()

    # ------------------------------------------------------------------
    # Preferences
    # ------------------------------------------------------------------
    def setWorkDir(self):
        """ File > Work Directory...: one folder used both as where the
        "Open file" dialogs start (input_dir) and for outputs (output_dir).
        Kept as two keys in the params/project .json for compatibility. """
        d = QFileDialog.getExistingDirectory(self, "Work Directory",
                                             self.output_dir or self.input_dir)
        if not d:
            return
        self.input_dir = d
        self.output_dir = d
        self._saveParams()
        path = self._workDirProjectPath()
        if path and path != self.currentProjectPath and QMessageBox.question(
                self, "Work Directory",
                "Esta pasta tem um projeto (%s).\nAbrir esse projeto agora?"
                % PROJECT_FILENAME,
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes) == QMessageBox.Yes:
            self._openProject(path)

    def setProjectCRS(self):
        dlg = QgsProjectionSelectionDialog(self)
        dlg.setCrs(QgsCoordinateReferenceSystem(self.projectCRS))
        if not dlg.exec_():
            return
        new_crs = dlg.crs()
        if not new_crs.isValid():
            QMessageBox.warning(self, "Project CRS",
                                "CRS invalido, mantendo o anterior.")
            return
        self.projectCRS = new_crs.authid()
        self._applyCRS()
        self._saveParams()
        QMessageBox.information(self, "Project CRS",
            "CRS do projeto definido para: %s\n\n"
            "Vale para os proximos arquivos .txt carregados; camadas ja "
            "carregadas mantem o CRS com que foram lidas." % self.projectCRS)

    def _applyCRS(self):
        """ Push self.projectCRS onto the QGIS project, the map canvas
        (layers in other CRSs are reprojected on the fly) and the status
        bar readout. """
        crs = QgsCoordinateReferenceSystem(self.projectCRS)
        if crs.isValid():
            self.project.setCrs(crs)
            self.map_canvas.setDestinationCrs(crs)
        self.lblCRS.setText(self.projectCRS)

    def colorDialog(self):
        col = QColorDialog.getColor(self.canvasColor, self)
        if col.isValid():
            self.canvasColor = col
            self.map_canvas.setCanvasColor(col)
            self._saveParams()

    def editLayerStyle(self, key):
        """ Layer Preferences for one layer: symbol, color, marker size
        and opacity in a single dialog. Changes are previewed live on the map
        and legend; Cancel puts the previous style back. """
        if key not in self.styles:
            return
        st = self.styles[key]
        original = dict(st)

        dlg = QDialog(self)
        dlg.setWindowTitle("Layer Preferences -- %s" % self._title(key))
        form = QFormLayout(dlg)
        kind = self._geomKind(key)

        color_btn = QPushButton()
        color_btn.setMinimumWidth(80)

        def paint_btn():
            color_btn.setStyleSheet("background-color: %s;" % st['color'].name())

        def pick_color():
            c = QColorDialog.getColor(st['color'], dlg)
            if c.isValid():
                st['color'] = c
                paint_btn()
                fill_shapes()      # icons follow the new color
                preview()
        paint_btn()
        color_btn.clicked.connect(pick_color)

        shape_box = QComboBox()
        shape_box.setIconSize(QSize(16, 16))

        def fill_shapes():
            shape_box.blockSignals(True)
            shape_box.clear()
            for name, label in MARKER_SHAPES:
                icon = QgsSymbolLayerUtils.symbolPreviewIcon(
                    self._shapeSymbol(name, st['color'].name(), 3), QSize(16, 16))
                shape_box.addItem(icon, label, name)
            shape_box.setCurrentIndex(max(0, shape_box.findData(st['shape'])))
            shape_box.blockSignals(False)
        fill_shapes()
        if kind == 'point':
            form.addRow("Simbolo:", shape_box)
        if kind != 'raster':
            form.addRow("Cor:", color_btn)

        size = QDoubleSpinBox()
        size.setRange(0.5, 20.0)
        size.setSingleStep(0.5)
        size.setDecimals(1)
        size.setSuffix(" mm")
        size.setValue(float(st['size']))
        width = QDoubleSpinBox()
        width.setRange(0.1, 10.0)
        width.setSingleStep(0.1)
        width.setDecimals(1)
        width.setSuffix(" mm")
        width.setValue(float(st.get('width', 0.5)))
        fill_chk = QCheckBox("Preenchido (cor translucida)")
        fill_chk.setChecked(bool(st.get('fill')))
        if kind == 'point':
            form.addRow("Tamanho:", size)
        elif kind != 'raster':
            form.addRow("Largura da linha:", width)
        if kind == 'polygon':
            form.addRow("Preenchimento:", fill_chk)

        opac_row = QHBoxLayout()
        opac = QSlider(Qt.Horizontal)
        opac.setRange(0, 100)
        opac.setValue(int(round(float(st['opacity']) * 100)))
        opac_lbl = QLabel()
        opac_lbl.setMinimumWidth(40)
        opac_row.addWidget(opac, 1)
        opac_row.addWidget(opac_lbl)
        form.addRow("Opacidade:", opac_row)

        def preview(*_):
            st['shape'] = shape_box.currentData() or st['shape']
            st['size'] = size.value()
            if kind != 'point':
                st['width'] = width.value()
                st['fill'] = fill_chk.isChecked()
            st['opacity'] = opac.value() / 100.0
            opac_lbl.setText("%d%%" % opac.value())
            self._applyStyle(key)
            self._updateLayerOrderPanel()
            self._updateLegend()
        size.valueChanged.connect(preview)
        shape_box.currentIndexChanged.connect(preview)
        width.valueChanged.connect(preview)
        fill_chk.toggled.connect(preview)
        opac.valueChanged.connect(preview)
        opac_lbl.setText("%d%%" % opac.value())

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dlg)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)

        if dlg.exec_() != QDialog.Accepted:
            st.update(original)
        self._rememberGpkg(key)
        self._applyStyle(key)
        self._updateLayerOrderPanel()
        self._updateLegend()
        self._saveParams()

    # ------------------------------------------------------------------
    # Help
    # ------------------------------------------------------------------
    def _showHtmlDialog(self, title, html, width=650, height=500):
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.resize(width, height)
        layout = QVBoxLayout(dlg)
        text = QTextEdit(dlg)
        text.setReadOnly(True)
        text.setHtml(html)
        layout.addWidget(text)
        close_btn = QPushButton("Close", dlg)
        close_btn.clicked.connect(dlg.close)
        layout.addWidget(close_btn)
        dlg.exec_()

    def showHelp(self):
        # wide enough for the figures (e.g. the microseism one, 940 px)
        self._showHtmlDialog("Manual", HELP_HTML, 1000, 750)

    def showAbout(self):
        QMessageBox.about(self, "About",
            "%s %s\n\n"
            "Map viewer for PRM/OBN receivers and GPKG layers, "
            "derived from the OBN Design app." % (APP_NAME, APP_VERSION))

    # ------------------------------------------------------------------
    # Settings / project files.
    # The same dict (_buildParamsDict) is written to the app's own
    # params file (next to seispasMenu.py, restored at every start) and to
    # the project .json files of File > Save Project (As) / Open Project.
    # Keys: input_dir, output_dir, project_crs, canvas_color,
    # view_statusbar and, per layer, <key>_color / <key>_size /
    # <key>_opacity / view_<key>_layer. Layers themselves are NOT saved --
    # reload them from the Import layers menu after opening a project.
    # ------------------------------------------------------------------
    def _paramsFilePath(self):
        return os.path.join(APP_DIR, PARAMS_FILENAME)

    def _buildParamsDict(self):
        params = {
            'input_dir': self.input_dir,
            'output_dir': self.output_dir,
            'project_crs': self.projectCRS,
            'canvas_color': self.canvasColor.name(),
            'view_statusbar': self.viewStatusbar,
            'layer_order': list(self.layerOrder),
            'layer_order_visible': self.layerOrderVisible,
            'legend_visible': self.legendVisible,
            'panel_geometry': dict(self.panelGeom),
            'gpkg_styles': dict(self.gpkgStyles),
            'bathy_settings': {s: dict(v) for s, v in self.bathySettings.items()},
            'noise_settings': dict(self.noiseSettings),
        }
        for key in LAYER_DEFS:
            st = self.styles[key]
            params[key + '_color'] = st['color'].name()
            params[key + '_size'] = st['size']
            params[key + '_opacity'] = st['opacity']
            params[key + '_shape'] = st['shape']
            params['view_%s_layer' % key] = self._isVisible(key)
        return params

    def _applyParams(self, params):
        """ Set the in-memory state from a params dict; anything missing
        or invalid keeps its current value. Doesn't touch the widgets --
        call _syncUIFromState() afterwards once the UI exists. """
        if not isinstance(params, dict):
            return

        def _dir(key, default):
            val = params.get(key)
            return val if isinstance(val, str) and os.path.isdir(val) else default

        def _color(key, default):
            c = QColor(params.get(key) or '')
            return c if c.isValid() else default

        def _number(key, default):
            val = params.get(key)
            return val if isinstance(val, (int, float)) else default

        self.input_dir = _dir('input_dir', self.input_dir)
        self.output_dir = _dir('output_dir', self.output_dir)
        crs = params.get('project_crs')
        if isinstance(crs, str) and QgsCoordinateReferenceSystem(crs).isValid():
            self.projectCRS = crs
        self.canvasColor = _color('canvas_color', self.canvasColor)
        self.viewStatusbar = bool(params.get('view_statusbar', self.viewStatusbar))
        order = params.get('layer_order')
        if isinstance(order, list):
            order = [k for k in order if k in LAYER_DEFS]
            # the layers on the map keep their place (opening a project)
            self.layerOrder = ([k for k in self.layerOrder if k in self.dynDefs]
                               + order + [k for k in LAYER_DEFS if k not in order])
        self.layerOrderVisible = bool(params.get('layer_order_visible',
                                                 self.layerOrderVisible))
        self.legendVisible = bool(params.get('legend_visible', self.legendVisible))
        geom = params.get('panel_geometry')
        if isinstance(geom, dict):
            self.panelGeom = {k: v for k, v in geom.items()
                              if isinstance(v, list) and len(v) == 2
                              and all(isinstance(n, (int, float)) for n in v)}
        bs = params.get('bathy_settings')
        if isinstance(bs, dict):
            for src, vals in bs.items():
                if isinstance(vals, dict):
                    self.bathySettings[src] = dict(BATHY_DEFAULTS, **{
                        k: v for k, v in vals.items() if k in BATHY_DEFAULTS})
        ns = params.get('noise_settings')
        if isinstance(ns, dict) and ns.get('ms_version') != noise.MICRO_VERSION:
            # microseism model changed: its saved settings -> new defaults
            ns = {k: v for k, v in ns.items() if not k.startswith('ms_')}
        if isinstance(ns, dict):
            self.noiseSettings = dict(NOISE_DEFAULTS, **{
                k: v for k, v in ns.items() if k in NOISE_DEFAULTS})
            t = self.noiseSettings.get('tomo')
            self.noiseSettings['tomo'] = dict(t) if isinstance(t, dict) else {}
            dc = self.noiseSettings.get('dir_c')
            if dc and not (NOISE_C_RANGE[0] <= dc <= NOISE_C_RANGE[1]):
                self.noiseSettings['dir_c'] = None     # e.g. a 2 m/s typo
        gs = params.get('gpkg_styles')
        if isinstance(gs, dict):
            self.gpkgStyles = {k: v for k, v in gs.items() if isinstance(v, dict)}
        for key in LAYER_DEFS:
            st = self.styles[key]
            st['color'] = _color(key + '_color', st['color'])
            st['size'] = _number(key + '_size', st['size'])
            st['opacity'] = _number(key + '_opacity', st['opacity'])
            shape = params.get(key + '_shape')
            if shape in dict(MARKER_SHAPES):
                st['shape'] = shape

    def _syncUIFromState(self):
        """ Push the in-memory state onto the widgets (statusbar, canvas
        color, CRS, layer styles) and redraw -- used at startup and by
        File > Open/New Project. """
        self.viewStatAct.setChecked(self.viewStatusbar)
        self.statusbar.setVisible(self.viewStatusbar)
        self.map_canvas.setCanvasColor(self.canvasColor)
        self._applyCRS()
        for key in self.layers:
            self._applyStyle(key)
        self.refreshCanvas()

    def _loadParams(self):
        try:
            with open(self._paramsFilePath(), 'r') as f:
                self._applyParams(json.load(f))
        except (OSError, ValueError):
            pass

    def _writeJson(self, path, params):
        with open(path, 'w') as f:
            json.dump(params, f, indent=2)

    def _saveParams(self):
        """ Persist the settings to the app's params file and, if a
        project is open, to that project's .json too -- so a change made
        while a project is open isn't left only in the app's defaults. """
        params = self._buildParamsDict()
        try:
            self._writeJson(self._paramsFilePath(), params)
        except OSError as e:
            self.statusbar.showMessage('Could not save settings: %s' % e, 5000)
        if self.currentProjectPath:
            try:
                self._writeJson(self.currentProjectPath, params)
            except OSError as e:
                QMessageBox.warning(self, "Project",
                    "A opcao foi alterada para esta sessao, mas nao foi "
                    "possivel atualizar o projeto aberto (%s): %s"
                    % (self.currentProjectPath, e))

    def newProject(self):
        reply = QMessageBox.question(self, "New Project",
            "Start a new project?\n\nEvery layer currently on the map will "
            "be unloaded, and all settings (folder, CRS, Preferences, View) "
            "will go back to their defaults. Anything not already written "
            "to a project file (Save Project) will be lost. Files on disk "
            "are not touched.",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply != QMessageBox.Yes:
            return
        for key in list(self.layers):
            self._unloadLayer(key)
        self.currentProjectPath = None
        self._applyParams(self._factoryDefaultParams)
        self._syncUIFromState()
        self._saveParams()
        self._updateTitle()
        QMessageBox.information(self, "New Project",
            "New project started -- settings reset to their defaults. Use "
            "File > Work Directory... to choose where to read/write this "
            "project's files.")

    def saveProject(self):
        """ File > Save Project: write straight to the open project file;
        with no project open yet, behaves like Save Project As. """
        if not self.currentProjectPath:
            self.saveProjectAs()
            return
        try:
            self._writeJson(self.currentProjectPath, self._buildParamsDict())
        except OSError as e:
            QMessageBox.warning(self, "Save Project",
                "Could not save project (%s): %s" % (self.currentProjectPath, e))
            return
        self.statusbar.showMessage("Project saved: %s"
                                   % self.currentProjectPath, 4000)

    def saveProjectAs(self):
        default_dir = self.output_dir or self.input_dir or APP_DIR
        path, _ = QFileDialog.getSaveFileName(self, "Save Project As",
            os.path.join(default_dir, PROJECT_FILENAME), "JSON (*.json)",
            options=QFileDialog.DontUseNativeDialog)
        if not path:
            return
        if not path.lower().endswith('.json'):
            path += '.json'
        try:
            self._writeJson(path, self._buildParamsDict())
        except OSError as e:
            QMessageBox.warning(self, "Save Project",
                                "Could not save project (%s): %s" % (path, e))
            return
        self.currentProjectPath = path
        self._updateTitle()
        QMessageBox.information(self, "Save Project",
                                "Project saved to:\n%s" % path)

    def openProjectFile(self):
        """ File > Open Project: apply the settings saved in a project
        .json. Layers are not stored there -- reload them from Layers. """
        default_dir = self.output_dir or self.input_dir or APP_DIR
        path, _ = QFileDialog.getOpenFileName(self, "Open Project",
            default_dir, "JSON (*.json)",
            options=QFileDialog.DontUseNativeDialog)
        if path:
            self._openProject(path)

    def _workDirProjectPath(self):
        """Path of PROJECT_FILENAME in the Work Directory, if it exists."""
        path = os.path.join(self.input_dir, PROJECT_FILENAME)
        return path if os.path.isfile(path) else None

    def _openProject(self, path, quiet=False):
        """ Apply a project .json and make it the open project (later
        changes are saved back to it). quiet=True (startup): report in the
        status bar instead of a dialog. """
        try:
            with open(path, 'r') as f:
                params = json.load(f)
            if not isinstance(params, dict):
                raise ValueError("not a project file")
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Open Project",
                                "Could not read project (%s): %s" % (path, e))
            return False
        self._applyParams(params)
        self.currentProjectPath = path
        self._syncUIFromState()
        self._saveParams()
        self._updateTitle()
        if quiet:
            self.statusbar.showMessage("Project opened from Work Directory: %s"
                                       % path, 8000)
        else:
            QMessageBox.information(self, "Open Project",
                                    "Project loaded from:\n%s" % path)
        return True

    def showProjectInfo(self):
        """ File > Show Project Info: read-only dump of the current
        settings and loaded layers. """
        p = self._buildParamsDict()
        lines = ["<h3>Project file</h3>"]
        if self.currentProjectPath:
            lines.append("<p><b>%s</b></p>" % self.currentProjectPath)
        else:
            lines.append("<p>(none -- using the app's own default settings)</p>")
        lines.append("<h3>Folder / CRS</h3>")
        lines.append("<p>Work directory: %s<br>Project CRS: %s<br>"
                     "Canvas color: %s</p>"
                     % (p['input_dir'], p['project_crs'], p['canvas_color']))
        lines.append("<h3>Layers</h3><p>")
        rows = []
        for key, d in LAYER_DEFS.items():
            rows.append("<b>%s</b> (padrao das novas camadas): %s %s, size %.1f, "
                        "opacity %.2f"
                        % (d['title'], dict(MARKER_SHAPES)[p[key + '_shape']],
                           p[key + '_color'], p[key + '_size'],
                           p[key + '_opacity']))
        for key, d in self.dynDefs.items():
            st, layer = self.styles[key], self.layers[key]
            rows.append("<b>%s</b> (%s, %s): %s, %s -- %s, %s, %s"
                        % (d['title'], LAYER_DEFS[d['ascii']]['title']
                           if d.get('ascii') else 'gerada' if d.get('generated')
                           else 'GPKG', d['geom'], os.path.basename(d['file']),
                           st['color'].name(), self._countText(key),
                           layer.crs().authid(),
                           "visible" if self._isVisible(key) else "hidden"))
        lines.append("<br>".join(rows) + "</p>")
        lines.append("<p>Layer order (topo primeiro): %s</p>" % " &gt; ".join(
            self._title(k) for k in self.layerOrder if k in self.layers))
        self._showHtmlDialog("Project Info", "".join(lines), 600, 400)

    def _updateTitle(self):
        title = "%s %s" % (APP_NAME, APP_VERSION)
        if self.currentProjectPath:
            title += " -- %s" % os.path.basename(self.currentProjectPath)
        self.setWindowTitle(title)

    def closeEvent(self, event):
        self._saveParams()
        event.accept()
