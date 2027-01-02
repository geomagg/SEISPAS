# SEISPAS 1.0

(Antes chamado *PRM analysis*.)

Visualizador de mapa em **PyQt5 + PyQGIS**, derivado do app "OBN Design"
(mapMenu.py original) e do nodesqc: **PRM receivers** e **OBN receivers**
(ascii) e quantas camadas GPKG forem necessarias, com Layer Order, legenda,
snapshots e projetos.

## O que tem aqui

| Arquivo | Descricao |
|---|---|
| `seispas` | Script de entrada (`#!/usr/bin/python3`) -- inicializa o QGIS e chama `Map.py` |
| `Map.py` | Cria a `QgsApplication`, instancia `MainWindow` e roda o loop do Qt |
| `seispasMenu.py` | Janela principal -- canvas do mapa, menus, toolbar, carregamento das camadas |
| `snapshots.py` | Snapshots do mapa (PNG em `SNAPSHOTS/`) e o visualizador: ver, reordenar, comparar, renomear, apagar |
| `seafloor.py` | Calculo da batimetria (portado do Fundo do Mar do nodesqc): interpolacao IDW, curvas de nivel por marching squares, gravacao do raster, paletas e escalas de cores |
| `noise.py` | Modelagem de ruido (fonte na lamina d'agua gravada nos OBN receivers ou PRM receivers: broca, navio, banda larga, tonal); microssismo (swell + mar local; modos acusticos guiados, Scholte direta com acoplamento e^-gamma*h, Scholte por conversao e reverberacao vertical opcionais; padroes calibrados em Mero; `NOISE/MICROSSISMO/*.cseis`); direcao do ruido pela assimetria da correlacao cruzada entre pares de OBNs; tracos salvos em `NOISE/FONTE/*.cseis` (formato SeaSeis, + `.json` com os parametros) na Work Directory; beamforming focado (mapa de potencia em dB, `NOISE/BeamForming/beamforming_*.gpkg`, com aviso de aliasing e tempo estimado); leitura/gravacao de `.cseis`, correlacao de um OBN com os outros e plots no SeaView (`NOISE/PLOT`) |
| `fmar.png` / `curves.png` / `gather.png` | Icones (do nodesqc) dos botoes Batimetria, Curvas de nivel e Plotar ruido |
| `map_panels.py` | Caixas flutuantes sobre o mapa (Layer Order e Legenda): mover, esticar, fechar |
| `vsg_plot.py` | Plotar VSG: indice dos VSGs de `NOISE/VSG/<arquivo>` por fonte virtual (cabecalho `vsg`), janela com o VSG (densidade/wiggle) e a imagem de dispersao D(f, c) por phase-shift stacking, com cortes f_n, alpha_w, c_Sch e aliasing sobrepostos |
| `nakamura.py` | Nakamura H/V de um OBN 4C (botao **H/V** e Computation > Nakamura H/V): le o `.cseis` 4C (SENSOR 11 hidrofone, 12 Z, 13 crossline, 14 inline; sem SENSOR, chan 1-4), janelas dentro de cada traco (descarta a borda), rejeicao de transientes, Welch + Konno-Ohmachi, H/V (media geometrica +- sigma), P/Z, espectros, f0/A0 com criterios SESAME; PNG/CSV em `NOISE/NAKAMURA` |
| `spectro.py` | Espectrograma de um canal ao longo de todo o tempo (botao **Espectrograma** e Computation > Espectrograma, `Ctrl+E`): `.cseis` em registros (SEG-Y nao concatenado) ou continuo; espectro de cada janela nos tempos verdadeiros das amostras (DFT nao uniforme), buracos e registros zerados no lugar; PNG em `NOISE/ESPECTROGRAMA` |
| `quake.py` | Terremotos no dado (botao **Terremotos**, Computation, `Ctrl+Shift+E`, botao direito na camada de dados): catalogo publico do USGS nas datas do `.cseis` (`.csv` guardado em `NOISE/SISMOS`), tempos P/S em IASP91, P em 0,5-2 Hz e ondas de superficie em 0,04-0,1 Hz contra o ruido anterior (`visto` / `possivel`), figura com mapa; PNG em `NOISE/SISMOS` |
| `tomo.py` / `tomo_gui.py` | SW Inversion: subarranjos de OBNs, correlacao dos pares (`LINHAS/<data>/SUPERGATHER/<arranjo>/pares.cseis`, `supergather.cseis`; pastas antigas: `TOMO/<subarranjo>/`) e gerenciamento dos subarranjos |
| `fk_gui.py` | Filtro f-k do supergather (guiada x Scholte) e comparacao das f-c |
| `inversion_gui.py` / `scholte.py` | Pick da curva de referencia no D(f, c) e inversao 1D de Vs (modo fundamental de Scholte: equacao secular, Levenberg-Marquardt em ln Vs); `inversao_vs.csv` no formato do SeaView |
| `pairpick.py` / `pairpick_gui.py` | Picks por par: zeros de J0 do espectro cruzado com filtro casado na referencia; `dispersao_pares.txt`, `picks_pares.txt`, `assimetria_pares.txt` |
| `tomo3d.py` / `tomo3d_gui.py` | Mapas c(x, y, f) por tomografia de raios retos, Vs 1D por celula e `vs_3d.sgy`, `vs_rel_3d.sgy`, `vs_sens_3d.sgy` no formato do SeaView |
| `ftan.py` / `ftan_gui.py` | FTAN: velocidade de grupo de cada par pelo pico da envoltoria (filtros gaussianos, frequencia instantanea), comparacao com o Bessel; `picks_grupo_pares.txt`, `grupo_pares.txt` |
| `map_tool.py` | Ferramentas de mapa reutilizaveis: `ConnectTool` (distancia/azimute), `infoTool` (identificar feicao), `RectSelectTool`/`CircleSelectTool`/`PointPickTool`/`MoveSelectionTool` (prontas para quando o projeto precisar de selecao/edicao de pontos -- nao usadas no template ainda) |
| `icons.py` / `icons.qrc` | Recursos Qt compilados (icones do menu/toolbar) -- `icons.qrc` e a fonte, `icons.py` e o resultado de `pyrcc5 icons.qrc -o icons.py` |
| `coppe.png` | Logo COPPE/UFRJ desenhado no canto inferior esquerdo do mapa (compilado no `icons.py`; aparece tambem nos snapshots) |
| `*.png` | Icones-fonte usados no `icons.qrc` (guardados para o caso de precisar recompilar `icons.py`) |
| `nodes.txt` | Exemplo no formato `ID X Y PROFUNDIDADE` (OBN receivers) |
| `obstacles.txt` | Exemplo antigo (`x y name`), nao usado mais pelo menu |
| `seispas.spec` | Spec do PyInstaller, para empacotar como executavel standalone |

## Como rodar

Requer PyQt5 e PyQGIS instalados (mesmo ambiente do app OBN Design original).

```bash
./seispas  # ou simplesmente `seispas`, com o alias do ~/.bashrc
# ou
python3 -c "from qgis.core import QgsApplication; from Map import Map; app = QgsApplication([], True); Map(app); app.exitQgis()"
```

## Camadas

Carregadas pelo menu **Load layers** (mesma organizacao do nodesqc):

- **Input GPKG layers...** (Ctrl+S): quantas camadas quiser, de GeoPackage,
  shapefile ou qualquer formato que o OGR leia (pontos, linhas ou
  poligonos; da para escolher varios arquivos de uma vez, e cada tabela
  de um .gpkg vira uma camada). Para cada camada o programa **pede um
  nome (apelido)**, sugerindo o nome do arquivo (e da tabela). A camada
  entra no topo do Layer Order; carregar de novo nao substitui as
  anteriores. Botao direito no Layer Order > **Renomear camada...** muda o
  apelido depois. Nome e estilo ficam lembrados (`gpkg_styles` nas
  configuracoes/projeto) para a proxima vez que o mesmo arquivo/tabela
  for carregado.
- **New ascii layers**: **PRM receivers** e **OBN receivers** -- texto
  delimitado por espacos/tabs. Quantos arquivos quiser de cada tipo: cada um
  vira uma camada com o **nome** dado pelo usuario e as anteriores ficam no
  mapa (ler de novo o mesmo arquivo atualiza a camada dele). Nome e estilo
  ficam lembrados por arquivo, como nos GPKG.

Formatos dos .txt:

- **PRM receivers** e **OBN receivers** (**sem cabecalho**), mesmo
  formato de 9 colunas: `ID X Y PROFUNDIDADE ANO DIA HORA MIN SEG`, com
  DIA = dia juliano. No ID, os digitos 1-4 sao o numero da linha e os
  digitos 6-9 o numero do node (ex.: `000100002` -> linha 1, node 2).
  Vira uma camada em memoria com os campos
  `id x y depth ano dia_juliano hora min seg line obn` e mais um
  `data_hora` calculado (ex.: `2026 118 16 0 0` -> `2026-04-28 16:00:00`),
  visivel no **Info**.
- Formatos antigos continuam aceitos (linha a linha): `ID X Y PROFUNDIDADE`
  (sem data) e `X Y Z ANO DIA HORA MIN SEG` (coord.txt antigo, sem ID);
  os campos que faltam ficam vazios. Os layouts ficam em
  `txt_layouts`/`txt_split`/`txt_datetime` no `LAYER_DEFS`.
Qualquer coluna extra alem de X/Y e detectada automaticamente e fica
disponivel como atributo (visivel com a ferramenta **Info** da toolbar).

PRM receivers sao desenhados como quadrados verdes e OBN receivers como
losangos laranja (simbolo/cor/tamanho/opacidade ajustaveis no Layer Order;
o padrao das novas camadas em **Preferences > Layer Preferences**). Nodes/obstaculos em GPKG entram
pelo **Input GPKG layers**.

## Layer Order e Legenda (mesmo esquema do nodesqc)

- **LAYER ORDER** -- caixa sobre o mapa (canto superior esquerdo). Arraste
  pelo titulo para mover e pelo canto inferior direito para esticar. O
  checkbox liga/desliga a camada; arrastar as linhas muda a ordem de
  desenho (a de cima fica por cima). Duplo clique ou botao direito >
  **Layer Preferences**: simbolo (circulo, quadrado, losango, triangulo,
  estrela, cruz, xis...), cor, tamanho e opacidade, com previa ao vivo
  (Cancel desfaz). Botao direito tambem tem **Zoom na camada**, **Remover
  camada** (tira do mapa, nao apaga o arquivo) e **Descarregar Todas**.
- **Legenda** -- caixa sobre o mapa (canto superior direito) com simbolo,
  nome e numero de pontos das camadas visiveis, na ordem do Layer Order.
  Arraste para mover; duplo clique volta ao canto.
- O x fecha cada caixa; reabra em **View > Layer Order panel** / **View >
  Legend**. **View > Reset panel positions** devolve as duas aos cantos.
- Ordem, posicoes, tamanho e visibilidade das caixas sao salvos junto com
  as demais configuracoes (e no projeto, se houver um aberto).
- O codigo dos paineis fica em `map_panels.py`.

## Connect: distancia e area (mesmo esquema do nodesqc)

O botao **Connect** (Ctrl+6) tem dois modos, escolhidos na setinha ao lado
do icone ou com o botao direito sobre ele:

- **Medir distancia / azimute** -- clique os pontos; a distancia e o
  azimute do trecho aparecem ao vivo ao lado do cursor, com o total
  acumulado quando ha varios pontos.
- **Medir area de poligono** -- clique os vertices; area (m2 / ha / km2) e
  perimetro aparecem ao vivo, com o poligono desenhado.

Botao direito ou duplo clique termina/fecha (a medida fica no mapa ate o
proximo clique); **Esc** apaga; **Backspace** desfaz o ultimo ponto. O
cursor gruda (ima) em pontos de camadas visiveis a menos de 12 px -- segure
**Ctrl** para desligar. Os resultados tambem vao para a barra de status.
A ferramenta e a `MeasureTool` em `map_tool.py`.

## Snapshots (mesmo esquema do nodesqc)

Dois botoes no fim da barra de ferramentas:

- **Snapshot** (camera, Ctrl+7) -- salva o mapa exatamente como esta na
  tela (com LAYER ORDER e legenda) em PNG na pasta `SNAPSHOTS` da Work
  Directory. O nome vem do arquivo da camada visivel no topo (ex.:
  `coord.png`, `coord_2.png`...).
- **Snapshots** (rolo, Ctrl+8; tambem em **Load layers > Snapshots (Ver /
  Comparar / Renomear / Apagar)...**) -- lista com previa; arraste para
  reordenar; selecione 2 ou mais para **Comparar** (alternar com
  espaco/setas/1-9, ou **Grade** com G); **Renomear** (ou duplo clique);
  **Apagar** (ou tecla Delete); abrir no visualizador do sistema ou abrir a
  pasta.

## Nakamura H/V (OBN 4C)

Botao **H/V** da barra (ou Computation > Nakamura H/V (OBN 4C)...):
escolha um ou mais `.cseis` (Ctrl/Shift no dialogo) com as 4 componentes
de um ou mais OBNs. Os OBNs aparecem no mapa (losango roxo, com `f0` e `A0`
na tabela depois do calculo) e abre a janela, um OBN por vez no combo
(ordenado por linha e node; o combo mostra f0/A0 de quem ja foi calculado).

- **Calcular todos:** H/V de todos os OBNs da lista com os parametros
  atuais (barra de progresso, Parar); f0/A0 vao para o mapa. Os resultados
  ficam guardados enquanto os parametros de calculo nao mudam: trocar de
  OBN no combo nao recalcula.
- **Sobrepor OBNs** (Grafico): H/V medio dos outros OBNs calculados sobre o
  OBN atual.
- **Salvar resumo (todos):** `NOISE/NAKAMURA/HV_resumo_<data>.csv` (id,
  linha, node, x, y, lamina, f0, A0, spreads, janelas, SESAME) e
  `HV_curvas_<data>.csv` (H/V medio de cada OBN numa grade comum).
- **Arquivo incompleto** (ultimo traco cortado, gravacao interrompida): sao
  usados so os tracos inteiros, com aviso; o combo marca `[incompleto]`.

- **Componentes:** cabecalho `SENSOR` (11 hidrofone, 12 geofone vertical,
  13 crossline, 14 inline) ou, sem ele, `chan` 1-4 na mesma ordem.
- **Juntar tracos contiguos** (padrao): registros que encaixam no tempo
  (inicio seguinte = inicio + duracao, sem buraco) viram um traco longo,
  lido janela a janela (muitas horas cabem na memoria). Assim a janela pode
  ser maior que um registro: use 120-200 s para o f0 e abaixo de 0,3 Hz
  (janela de 30 s vaza energia em 0,1 Hz). Registros com buraco ou
  reamostrados traco a traco (duracao != passo) nao sao juntados.
- **Janelas** dentro de cada trecho continuo, descartando 0,25 s em cada
  ponta (efeito de borda de reamostragem traco a traco). Nao precisa
  reamostrar antes: use o dado em 2 ms.
- Rejeicao de janelas com RMS de Z/H acima de k x mediana (transientes).
- Welch (Hann) + suavizacao Konno-Ohmachi (b = 40, kernel truncado em
  |b log10(f/fc)| <= 2 pi: as caudas vazariam a energia alta do geofone
  para as baixas frequencias); H = soma vetorial
  sqrt(C²+I²) (padrao), media quadratica sqrt((C²+I²)/2) ou geometrica
  sqrt(C·I) (SESAME); H/V por janela,
  media geometrica e +-1 sigma; f0 = pico da media na faixa de busca.
- **P/Z** = hidrofone / Z, sem calibracao: so diagnostico, desligado por
  padrao (o hidrofone nao entra no H/V).
- Linhas pontilhadas: ressonancias verticais da lamina (2n-1)c/4H e cortes
  dos modos guiados (Vp do fundo editavel) -- para nao confundir com f0.
- Criterios SESAME (f0 > 10/lw, nc > 200, sigma_A < 2, A0 > 2) na janela.
- **Grafico** (linha acima do plot): frequencia linear ou logaritmica,
  faixa de visualizacao (de/ate), tamanho da fonte e quais paineis mostrar
  (espectros, H/V, P/Z, curvas por janela, ressonancias/cortes); fica salvo.
- **Salvar PNG / CSV:** `NOISE/NAKAMURA/HV_<id>_<anodia>_<hhmm>.*`.

## Espectrograma (todo o tempo)

Botao **Espectrograma** da barra (ao lado do H/V), Computation >
Espectrograma (todo o tempo)... ou `Ctrl+E`: escolha um `.cseis` e abre a
janela com o espectrograma de um canal (receptor x sensor; o hidrofone
primeiro) sobre todo o intervalo de tempo do arquivo.

- **Entrada:** `.cseis` **em registros** (export SEG-Y nao concatenado:
  varios tracos por receptor, cada um com o seu tempo nos cabecalhos, ex.:
  registros de 10 s reamostrados para 64 ms) ou **continuo** (um traco por
  receptor, `DATA/LINHAS`). Canal pelo `SENSOR` (11 hidrofone, 12-14
  geofones, 95 calibracao) e pelo receptor (`obnd`, `obn_id`, `cable/obn`
  ou x/y).
- **Registros:** ordenados pelo tempo; periodo P = passo mediano entre os
  inicios; registro constante = **zerado** (cinza no grafico); registros
  com inicio seguinte = inicio + P sao consecutivos. Janela de L = janela/P
  registros inteiros, so onde os L tem sinal e sao consecutivos; colunas
  numa grade de tempo unica, entao os buracos ficam no lugar (branco).
- **Sem emendar nem interpolar:** o espectro de cada janela e a transformada
  de Fourier nos tempos verdadeiros das amostras (DFT nao uniforme, pesos de
  Voronoi), depois de tirar media e tendencia linear, janela de Hann; PSD
  unilateral em dB rel. 1 un²/Hz (sem calibracao), f = k/T ate Nyquist.
  Com amostragem uniforme (duracao do registro = periodo, ou dado continuo)
  e a FFT comum. Motivo: 10 s a 64 ms sao 157 amostras para 156,25
  intervalos; emendar comprime o tempo 0,48 % (todas as frequencias 0,48 %
  acima, degrau a cada 10 s) e interpolar linearmente perde ate ~6 dB perto
  de Nyquist. Conferido num sintetico (tons de 0,185, 3,3 e 7,1 Hz): mesma
  frequencia e nivel do espectro verdadeiro. Limite: perto de Nyquist o
  piso pode ler 1-4 dB alto quando a banda baixa esta ~45 dB acima dele.
- **Parametros:** janela (padrao 120 s: resolucao ~1,5/T = 0,0125 Hz;
  infragravidade < 0,03 Hz pede 600 s ou mais), passo (60 s) e f max
  (0 = Nyquist). Eixo f log/linear, faixa de f, escala de dB automatica
  (percentis 2 e 99,5) ou fixa, cores, **So com sinal** (tempo so no trecho
  calculado). Ficam salvos.
- **Painel ao lado:** mediana e faixa 10-90 % das janelas; **clique numa
  coluna** e o espectro dela aparece em vermelho.
- **Linhas da lamina:** ressonancias verticais f_n = (2n-1) c_w / 4H
  (superficie livre, fundo rigido; H = lamina do cabecalho) e cortes dos
  modos guiados (Vp do fundo editavel), as 6 primeiras de cada.
- **Salvar PNG:** `NOISE/ESPECTROGRAMA/ESPECTROGRAMA_<arquivo>_<receptor>_<sensor>_<anodia>_<hhmm>.png`.

No fundo do mar o pico do H/V acompanha o vale do Z (elipticidade da onda
de interface perto da ressonancia do sedimento); f0 ~ Vs/(4 h_sed) e so
ordem de grandeza.

## SW Inversion (menu)

O botao **Tomografia** da barra abre o SeaView (OpenSeaSeis); o menu **SW
Inversion** faz a mesma cadeia dentro do SEISPAS, com os arquivos no formato
do SeaView (os dois apps leem os arquivos um do outro).

Organizacao das pastas (estrutura nova):

```
DATA/LINHAS/
  <ANO-DIA-HORA-MIN-SEG>/        inicio do dado, dia juliano (ex.: 2019-045-12-00-00)
    L1361.cseis ...              as linhas (um traco continuo por node)
    SUPERGATHER/
      S1/                        cada arranjo guarda a sua inversao:
        subarranjo.txt           os nodes do arranjo
        pares.cseis, supergather.cseis, parametros.txt, filtrados,
        curva_referencia.txt, inversao_vs.csv, picks, mapas, SEG-Y
      C1/ ...
```

Ao ler uma pasta de linhas fora dessa estrutura (ex.: `DATA/LINHAS` com os
`.cseis` direto), a janela de Subarranjos oferece copiar as linhas para
`LINHAS/<ANO-DIA-HORA-MIN-SEG>/`: a data vem dos cabecalhos (`time_samp1` ou
ano dia hora min seg) ou, sem tempo nos cabecalhos, e digitada. Os originais
ficam (no btrfs a copia e por reflink, sem ocupar espaco). O Load Data PRM
tambem grava as linhas juntadas em `LINHAS/<ANO-DIA-HORA-MIN-SEG>/` quando os
cabecalhos tem o tempo. Pastas antigas (nao datadas) continuam funcionando
como antes, com os resultados em `TOMO/<subarranjo>/` e o arquivo
`subarranjos.txt`.

1. Subarranjos de OBNs (espiral de Fibonacci ou manual; Gerenciar subarranjos).
   Na pasta datada cada arranjo e uma pasta `SUPERGATHER/<nome>/`: Salvar
   grava o `subarranjo.txt` dela, Apagar apaga a pasta inteira (nodes e toda a
   inversao), Abrir importa os subarranjos de um arquivo antigo e Salvar
   como exporta todos num arquivo so (formato do SeaView). Renomear so antes
   da correlacao (depois os arquivos guardam o caminho).
   Pasta antiga: apagar um subarranjo apaga tambem a pasta `TOMO/<nome>` dele (so se o
   `parametros.txt` aponta este subarranjo e este arquivo, e nenhum outro
   subarranjo tem o mesmo nome); nomes repetidos nao sao aceitos.
   Linha com as mesmas coordenadas de outra (arquivo copiado): marcada como
   copia; nos subarranjos fica um node por posicao, o da linha original.
2. Correlacao dos pares e supergather.
3. Filtro f-k do supergather: acima da linha f = c k, modos guiados; abaixo,
   Scholte. O botao verde Salvar filtrados (nas janelas f-k, sismogramas e
   Comparar f-c) grava o que os passos 4 e 5 leem; ao fechar sem salvar a
   janela pergunta, e a Curva de referencia avisa se os filtrados sao mais
   velhos que o supergather.
4. Curva de referencia: picks do modo fundamental no D(f, c), com mutagem
   opcional (`curva_referencia.txt`).
5. Inversao 1D da curva de referencia (`inversao_vs.csv`).
**Inversao de Vs**, com tres metodos (submenus):

**1 - Bessel** (velocidade de fase):

6. Picks por par: zeros de J0 (Ekstrom 2009) com filtro casado na
   referencia; limites de r/lambda, tolerancia, espacamento e SNR
   (`dispersao_pares.txt`). Roseta da assimetria causal/acausal: fracao da
   energia que chega de cada direcao (`assimetria_pares.txt`).
7. **Mapas c(x, y, f) e Vs 3D:**
   - Raios retos, modelo suave por frequencia.
   - L (>= lambda/4) e amplitude escolhidos por validacao cruzada deixando
     *nodes* de fora (regra de um erro padrao). Frequencia cujo mapa nao preve
     os pares de fora fica plana e nao entra no Vs.
   - Modelo medio = `inversao_vs.csv` reajustado a mediana dos pares.
   - Vs 1D em cada celula (anomalia dos mapas sobre a curva do modelo medio;
     suavizacao e amortecimento da mudanca), em processos paralelos.
   - **Salvar SEGY** grava `mapas_velocidade_fase.txt`, `vs_celulas.txt` e os SEG-Y
     (profundidade; inline/crossline; UTM das celulas).
   - **Mostrar no mapa:** o mapa c(f) ou a fatia de Vs vira camada de celulas
     (UTM, girada com a grade) no mapa do SEISPAS, com barra de cor na legenda.

**2 - FTAN** (velocidade de grupo):

8. Picks de velocidade de grupo por par: a correlacao simetrica passa por 41
   filtros gaussianos estreitos; o pico da envoltoria da o tempo de grupo
   r/U, na frequencia instantanea. Janela t_ref +-30 % em torno do U da
   referencia (os modos guiados ficam fora). Criterio de geometria: atraso do
   grupo >= 3 periodos (com U ~ 0,46 c na Scholte, r/lambda ~ 1,4). Compara,
   nos mesmos pares, com a velocidade de fase do Bessel (correlacao das
   anomalias). Grava `picks_grupo_pares.txt` e `grupo_pares.txt` (layout do
   `dispersao_pares.txt`). Proximo passo: mapas U(x, y, f) e Vs por celula.

**3 - Minigather** (supergathers locais): em breve.

Cada janela tem um botao **Ajuda** com a fisica e os limites do metodo.

## Persistencia

Um pequeno arquivo `template_params.json` (criado ao lado de `seispasMenu.py`
na primeira vez que algo e alterado) guarda a Work Directory, o CRS, os
estilos das camadas, a ordem do Layer Order e a posicao/visibilidade das
caixas -- para que a janela reabra do jeito que foi deixada. Cada camada e
ligada/desligada no checkbox do **Layer Order** (o menu View so cuida da
barra de status e das caixas). E seguro
apagar esse arquivo a qualquer momento; o app volta aos padroes.

Pelo menu **File** da para guardar essas mesmas configuracoes (pasta de
trabalho, CRS, cores/tamanhos, View) num arquivo `.json` de projeto:
**New Project** (Ctrl+N), **Save Project** (Ctrl+Shift+S), **Save Project
As...**, **Open Project...** e **Show Project Info...** -- mesmo esquema do
nodesqc. Enquanto um projeto esta aberto, cada alteracao tambem e gravada
no `.json` dele. Se a **Work Directory** tiver um `prm_project.json`, ele e aberto
automaticamente quando o PRM inicia (e, ao trocar de Work Directory para
uma pasta que tenha um, o app pergunta se deve abri-lo); salve com esse
nome (sugerido pelo Save Project As) para isso funcionar. As configuracoes
gerais do app continuam em `template_params.json`, na pasta do programa --
e e por ele que o PRM sabe qual e a Work Directory ao iniciar.
As camadas em si nao vao para o projeto: depois de abrir,
recarregue-as pelo menu **Load layers**. **Work Directory...** e **Set Project
CRS...** (CRS do mapa e das coordenadas dos `.txt`, padrao EPSG:31983)
tambem ficam no File.

## Como estender

As camadas sao definidas por dados: cada entrada do dicionario `LAYER_DEFS`
em `seispasMenu.py` ganha automaticamente seus itens em **Load layers > New ascii
layers** (campo `formats`), **View** e
**Preferences** (cor/tamanho), alem da
persistencia em `template_params.json`. Para adicionar uma nova camada de
pontos (por exemplo, "shots"), basta uma linha:

```python
'shots': dict(title='Shots', icon=':/icons/shot.png', shape='cross',
              color='#00aa00', size=2, opacity=1.0,
              formats=('gpkg', 'txt'), group='shots'),
```

A ordem das entradas e a ordem de desenho (a primeira fica por cima).
Camadas de poligono/linha ou com comportamento especial ainda precisam de
codigo proprio -- use `loadLayer()` / `_applyStyle()` como ponto de partida.

Funcionalidades do app original **nao** trazidas para ca (adicione de volta
apenas o que o novo projeto realmente precisar, reaproveitando o codigo do
`mapMenu.py` original como referencia): Design > Generate Nodes/Shots,
Computations (Fold Map, Azimuth Map, Fold Rose, Survey Report), CMP cache,
Edit (Select/Delete/Move pontos), camadas de poligono (pol2/polshot/halo),
raster de batimetria, logo overlay.
