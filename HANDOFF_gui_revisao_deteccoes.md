# GUI de revisão de detecções de copas — documento de handoff

Documento autocontido para o Claude Code no VS Code. Quem lê isto não tem acesso
ao notebook original nem ao histórico da conversa que gerou estas decisões. Todo
o código de referência do notebook está transcrito aqui na íntegra.

> **Antes de começar:** inspecione a estrutura do projeto existente. Este
> documento descreve *o que* precisa existir e *por quê*, não impõe nomes de
> arquivo. Adapte à organização que já está no repositório — reutilize os
> módulos, os padrões de threading e a camada de configuração que já existirem
> em vez de criar paralelos.

---

## 1. Contexto

### 1.1 O projeto

Trabalho de conclusão de curso em sensoriamento remoto florestal. Detecção e
classificação de espécies de copas de árvores em ortomosaicos de drone de
Floresta Ombrófila Mista e Densa, no sul do Brasil.

Existe um notebook Colab de uma colega que gerou o dataset e treinou modelos
YOLO (v8m, v11m, v12m) para detecção de copas com espécie. Os pesos treinados
existem. Existe também um conjunto de shapefiles com copas anotadas à mão — o
**ground truth**.

Existe uma aplicação PySide6 já em desenvolvimento que carrega um ortomosaico e
roda o pipeline de detecção.

### 1.2 O que esta entrega faz

Cinco coisas, e nada além delas:

1. Garantir que o pré-processamento de imagem na aplicação seja **idêntico** ao
   do notebook.
2. Permitir que o usuário selecione um shapefile de ground truth e exibi-lo
   **num plot separado, ao lado** do plot das predições — nunca sobreposto.
3. Rodar apenas detecção e classificação, como no notebook.
4. Oferecer, para cada predição, um dropdown com todas as espécies, para que o
   usuário corrija a classe quando necessário.
5. Exportar shapefiles novos com as predições revisadas, **sem tocar nos
   arquivos de ground truth**.

### 1.3 O que esta entrega NÃO faz

**Nada de SAM. Nada de segmentação. Nada de polígonos de contorno.** As
geometrias exportadas são retângulos derivados das bounding boxes. Se em algum
momento a implementação parecer precisar de máscaras, contornos ou do pacote
`segment-anything`, isso está fora de escopo — pare e pergunte.

Também fora de escopo: banco de dados de sessão, relatórios CSV, métricas de
IoU, desduplicação entre tiles, treinamento de qualquer modelo.

### 1.4 As classes

Seis classes, nesta ordem exata. O índice na lista **é** o id da classe, e
precisa bater com os pesos do YOLO já treinado.

```python
CLASSES = {
    0: "SemFolhas",
    1: "Araucaria",
    2: "Palmeira",
    3: "Vassourao",
    4: "Jacatirao",
    5: "Licurana",
}
```

O dataset original tinha uma sétima classe, Cedro, no índice 3. O notebook a
remove e desloca as classes acima em −1 (`4→3`, `5→4`, `6→5`). Esse remapeamento
aparece no código transcrito abaixo e **precisa ser replicado exatamente** ao ler
o ground truth, ou os índices deixam de corresponder aos das predições.

---

## 2. Código de referência do notebook

Esta é a transcrição literal das partes relevantes do notebook. Use como fonte
da verdade para conferir o que já existe na aplicação.

### 2.1 Constantes

```python
TILE_SIZE = 1024
OVERLAP = 256
BANDAS_RGB = [1, 2, 3]

# Limites de tamanho YOLO (normalizado)
MIN_W, MIN_H = 0.02, 0.02
MAX_W, MAX_H = 0.45, 0.45

# Copas cortadas (área mínima preservada)
CORTE_MINIMO = 0.25
```

### 2.2 Normalização — copiar sem alterar

```python
def normalizar_tile(img):
    """Normalização percentual (1.5–99.2) banda a banda."""
    img = img.astype(np.float32)

    if np.max(img) <= 0 or np.mean(img > 0) < 0.1:
        return img.astype(np.uint8), False

    img_norm = img / np.max(img)

    for i in range(img_norm.shape[0]):
        banda = img_norm[i]
        validos = banda[banda > 0]

        if validos.size == 0:
            continue

        lo, hi = np.percentile(validos, (1.5, 99.2))
        banda = np.clip((banda - lo) / (hi - lo + 1e-6), 0, 1)
        img_norm[i] = banda

    rgb = np.moveaxis(img_norm, 0, -1)
    return (rgb * 255).astype(np.uint8), False
```

### 2.3 Leitura do shapefile com remapeamento de classes

```python
def carregar_shapefile(shp_path, crs_alvo):
    """Lê shapefile, garante CRS correto e retorna colunas [cls, geometry]."""
    gdf = gpd.read_file(shp_path)

    # Ajusta CRS
    if gdf.crs != crs_alvo:
        gdf = gdf.to_crs(crs_alvo)

    # Detecta coluna de classe
    col_classe = next(
        (c for c in gdf.columns if c.lower() in
         ["classe", "class", "species", "especie", "label", "tipo"]),
        None
    )

    # Extrai apenas número da classe
    gdf[col_classe] = (
        gdf[col_classe].astype(str)
        .str.extract(r"(\d+)")
        .astype(float)
        .fillna(-1)
        .astype(int)
    )

    # Remove Cedro (classe 3)
    gdf = gdf[gdf[col_classe] != 3]

    # Reorganiza classes (4→3, 5→4…)
    gdf.loc[gdf[col_classe] > 3, col_classe] -= 1

    gdf["cls"] = gdf[col_classe].astype(int)

    return gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty][["cls", "geometry"]]
```

### 2.4 Conversão de coordenadas

```python
def bbox_pixel_from_geom(geom, transform):
    """Converte geometria para bounding box em coordenadas de pixel."""
    minx, miny, maxx, maxy = geom.bounds
    r0, c0 = rowcol(transform, minx, maxy)
    r1, c1 = rowcol(transform, maxx, miny)
    return c0, r0, c1, r1
```

Note que `transform` aqui é o do **ortomosaico inteiro**, não o de uma janela.
O notebook trabalha em coordenadas de pixel do ortomosaico e só depois subtrai a
origem do tile. Manter essa convenção — ver seção 4.5.

### 2.5 Loop de janelamento

```python
with rasterio.open(tif_path) as ds:
    gdf = carregar_shapefile(shp_path, ds.crs)
    transform = ds.transform
    H, W = ds.height, ds.width
    passo = TILE_SIZE - OVERLAP

    for y in range(0, H, passo):
        for x in range(0, W, passo):

            if y + TILE_SIZE > H or x + TILE_SIZE > W:
                continue

            tile = ds.read(BANDAS_RGB, window=Window(x, y, TILE_SIZE, TILE_SIZE))
            img_norm, _ = normalizar_tile(tile)

            if np.mean(img_norm) < 5:  # tile escuro
                continue

            # Polígono do tile em coordenadas geográficas
            x_ul, y_ul = rasterio.transform.xy(transform, y, x)
            x_lr, y_lr = rasterio.transform.xy(transform, y + TILE_SIZE, x + TILE_SIZE)
            tile_poly = box(x_ul, y_lr, x_lr, y_ul)

            cand = gdf[gdf.geometry.centroid.within(tile_poly)]
            if cand.empty:
                continue
            # ...
```

Nome do tile no notebook: `f"{orto_nome}_y{y}_x{x}"`.

### 2.6 Pareamento ortomosaico ↔ shapefile

```python
ortos = sorted(DIR_ORTOS.glob("orto_multi_*.tif"))
shp_match = list(DIR_SHP.glob(f"**/{orto_nome.replace('orto_multi_','')}ok/*.shp"))
```

Ou seja: `orto_multi_FOM01.tif` corresponde a uma pasta `FOM01ok` contendo o
`.shp`. Nesta entrega o usuário seleciona o shapefile manualmente, mas essa
convenção pode ser usada para **sugerir** um caminho padrão no diálogo.

### 2.7 Hiperparâmetros de inferência

O treino usou `imgsz=1024`, batch 8, AdamW. Para inferência, o que importa é
`imgsz=1024` — deve bater com `TILE_SIZE`.

---

## 3. Requisito 1 — Conferir o pré-processamento

**Objetivo:** garantir que a aplicação produz exatamente os mesmos pixels que o
notebook produziria para o mesmo tile.

Isto importa porque o YOLO foi treinado nessa radiometria específica. Qualquer
divergência degrada a detecção de forma silenciosa — não dá erro, só piora o
resultado.

### O que fazer

1. Localizar no projeto onde o ortomosaico é lido e tilado.
2. Comparar linha a linha com as seções 2.1, 2.2 e 2.5 acima.
3. Corrigir qualquer divergência para o comportamento do notebook.

### Divergências prováveis, e o que é certo

| Item | Comportamento correto (notebook) |
|---|---|
| Bandas lidas | `[1, 2, 3]` — apenas RGB, mesmo que o `.tif` tenha mais bandas |
| Tamanho do tile | 1024 |
| Passo | `1024 − 256 = 768` |
| Tiles parciais na borda | **Pulados**: `if y + TILE_SIZE > H or x + TILE_SIZE > W: continue` |
| Tiles escuros | Pulados quando `np.mean(img_norm) < 5` |
| Normalização | Percentil 1,5–99,2 por banda, **após** dividir pelo máximo global do tile |
| Ordem dos eixos | `rasterio` devolve `CxHxW`; a saída é `HxWx3` via `np.moveaxis(img_norm, 0, -1)` |
| Tipo de saída | `uint8`, escala 0–255 |

Atenção ao detalhe da normalização: ela divide pelo máximo do tile **antes** de
calcular os percentis, e os percentis são computados só sobre pixels maiores que
zero. Uma reimplementação "equivalente" que pule esse passo produz valores
diferentes.

### Critério de aceite

Escrever um teste que leia um tile conhecido pelo caminho da aplicação e pelo
código transcrito na seção 2.2, e comparar com
`np.array_equal(a, b)`. Deve dar `True`, não "parecido".

---

## 4. Requisito 2 — Exibir o ground truth

**Objetivo:** o usuário escolhe um shapefile e vê as copas anotadas ao lado das
predições do modelo.

### 4.1 Seleção de arquivo — pedir apenas o `.shp`

Shapefile é um formato multi-arquivo, mas o GDAL/OGR resolve os irmãos sozinho a
partir do caminho do `.shp`, desde que estejam no mesmo diretório com o mesmo
basename. **Não** criar um diálogo de seleção múltipla.

Filtro do `QFileDialog`: `"Shapefile (*.shp);;GeoPackage (*.gpkg)"`.

### 4.2 Validar os irmãos silenciosamente

Após a seleção, conferir por conta própria e só incomodar o usuário quando algo
realmente faltar:

| Extensão | Tratamento |
|---|---|
| `.shp` `.shx` `.dbf` | Obrigatórios. Faltando qualquer um, abortar com mensagem clara nomeando o que falta. |
| `.prj` | Crítico. Sem ele o CRS é desconhecido. Abrir um diálogo pedindo o EPSG — **nunca assumir**. |
| `.cpg` | Opcional. Se faltar, exibir aviso não bloqueante: o ArcGIS pode ter gravado em Latin-1 e nomes acentuados podem vir corrompidos. |
| `.sbn` `.sbx` | Índices proprietários da ESRI. O GDAL ignora. **Não validar, não mencionar.** |

Derivar os caminhos com `Path(p).with_suffix(ext)`.

### 4.3 Ler e reprojetar

Usar a função da seção 2.3, com uma correção obrigatória e uma alteração
deliberada:

**Correção:** o notebook quebra se `col_classe` for `None` (nenhuma coluna
reconhecida). Tratar esse caso — listar as colunas disponíveis num diálogo e
deixar o usuário escolher qual é a de espécie.

**Alteração deliberada:** o notebook faz `.astype(int)` numa coluna que pode ter
`NaN`. Manter o `.fillna(-1)` antes do cast, como no original, e depois avisar se
muitas linhas caírem em `-1` — isso indica que a coluna não contém números e o
regex `(\d+)` não extraiu nada.

Reprojetar **sempre os vetores para o CRS do raster**, nunca o contrário.
Reamostrar o raster degradaria os pixels que alimentam o modelo.

### 4.4 Selecionar o ground truth do tile visível

O notebook usa `gdf.geometry.centroid.within(tile_poly)`, porque para gerar
dataset de treino faz sentido atribuir cada copa a um único tile.

**Para exibição, usar `intersects` em vez de `within`.** Uma copa a cavalo entre
dois tiles tem centroide em apenas um deles; com `within`, ela desapareceria da
tela no outro tile, e o usuário concluiria que faltou anotação onde não faltou.

Documentar essa diferença num comentário no código, para que ninguém a
"corrija" de volta depois.

Construir o `tile_poly` exatamente como na seção 2.5.

### 4.5 Convenção de coordenadas — ponto crítico

Adotar **uma única convenção** em todo o projeto: coordenadas de pixel do
**ortomosaico inteiro**, como no notebook. O tile é apenas uma janela de leitura.

Conversões:

```python
# pixel do tile -> pixel do ortomosaico
col_full = tile_x + col_local
row_full = tile_y + row_local

# pixel do ortomosaico -> coordenada do mundo
x_geo, y_geo = rasterio.transform.xy(ds.transform, row_full, col_full, offset="ul")

# coordenada do mundo -> pixel do ortomosaico
row_full, col_full = rasterio.transform.rowcol(ds.transform, x_geo, y_geo)
```

Note o `offset="ul"`. O padrão de `rasterio.transform.xy` é `"center"`, que
devolve o centro do pixel. Para cantos de bounding box isso introduz meio pixel
de deslocamento — pequeno, mas suficiente para desalinhar visivelmente em zoom
alto e para deslocar as geometrias exportadas.

Não misturar essa convenção com transforms de janela. Uma convenção só, aplicada
em todo lugar.

### 4.6 Exibição — dois plots separados, nunca sobrepostos

**Requisito explícito:** o ground truth aparece num plot próprio, ao lado do
plot das predições. As duas coisas **nunca** são desenhadas no mesmo eixo.

Não implementar sobreposição em camada única com checkbox de visibilidade. Não
oferecer um modo "combinado". Se a aplicação hoje tem um visualizador único,
ele precisa ser dividido em dois.

O motivo é que o propósito aqui é comparação visual: com os polígonos
sobrepostos, o usuário não consegue julgar se o modelo encontrou uma copa que a
anotação não tem, ou se apenas desenhou por cima de um polígono existente. Lado
a lado, a diferença salta.

#### Layout

Dois painéis de largura igual, lado a lado:

| | Esquerda | Direita |
|---|---|---|
| Título | Ground truth | Predições |
| Conteúdo | Mesmo recorte da imagem + polígonos anotados | Mesmo recorte da imagem + caixas preditas |
| Rótulo por feição | Espécie anotada | `pred_id` + espécie |

O **mesmo recorte da imagem de fundo** aparece nos dois painéis. É o que permite
comparar posição por posição.

#### Sincronia obrigatória

Zoom e pan precisam estar travados entre os dois painéis. Se o usuário der zoom
num, o outro acompanha na mesma extensão. Sem isso a comparação lado a lado não
funciona — o olho perde a correspondência assim que as escalas divergem.

Se estiver usando Matplotlib embarcado em Qt, `plt.subplots(1, 2, sharex=True,
sharey=True)` já resolve. Se for uma implementação própria com `QGraphicsView`,
conectar os sinais de scroll e conectar as transformações de view.

#### Convenções visuais

Cor por espécie, a mesma paleta nos dois painéis — é o que permite comparar
classe além de posição. Preenchimento transparente, contorno visível.

Como os painéis são separados, não é necessário diferenciar por estilo de
traço; mas manter o ground truth em contorno tracejado e as predições em
contorno sólido ajuda quando o usuário exporta uma captura de tela para o
texto do TCC.

#### Painel vazio

Quando não houver ground truth naquele trecho, o painel da esquerda mostra a
imagem normalmente com a mensagem "sem anotação nesta área" sobreposta — não um
painel em branco nem um erro.

Anotação esparsa é esperada neste projeto, e o usuário precisa distinguir "não
há anotação aqui" de "a ferramenta falhou ao carregar".

Vale exibir também a contagem em cada título: "Ground truth (7)" e "Predições
(11)". É a comparação mais barata de todas e responde à pergunta mais frequente
sem que o usuário precise contar na tela.

### Critério de aceite

1. Selecionar um `.shp` válido e ver os polígonos alinhados às copas na imagem.
   Contorno deslocado indica erro de convenção de coordenadas — voltar a 4.5.
2. Renomear temporariamente o `.dbf` e confirmar que a aplicação acusa a falta
   com mensagem clara em vez de dar traceback.
3. Confirmar que nenhuma copa da classe Cedro aparece.
4. Comparar a contagem de copas exibidas num tile com a contagem visual no QGIS.
5. Dar zoom num painel e confirmar que o outro acompanha na mesma extensão.
6. Confirmar que não existe nenhum modo em que ground truth e predições
   apareçam no mesmo eixo.

---

## 5. Requisito 3 — Apenas detecção e classificação

**Objetivo:** rodar o mesmo pipeline do notebook, sem acrescentar nada.

### O que rodar

O YOLO treinado, com `imgsz=1024` para casar com `TILE_SIZE`. Se o projeto usa
também a ResNet de classificação de recortes, mantê-la — mas como **segunda
opinião exibida ao usuário**, num campo separado, nunca sobrescrevendo a classe
do detector.

### Os filtros de tamanho não se aplicam aqui

`MIN_W`, `MIN_H`, `MAX_W`, `MAX_H` e `CORTE_MINIMO` existem no notebook para
**gerar dataset de treino**, descartando caixas degeneradas ou muito cortadas.

Na aplicação eles não devem ser aplicados nem às predições nem ao ground truth
exibido. Filtrar o ground truth esconderia anotações reais do usuário; filtrar as
predições esconderia detecções que ele precisa julgar.

### Recorte pelo tile

Clampar as caixas preditas aos limites do tile — o YOLO ocasionalmente devolve
coordenadas um ou dois pixels fora. Caixas que fiquem degeneradas após o clamp
(largura ou altura zero) são descartadas.

### Critério de aceite

Rodar sobre um tile e conferir que o número de detecções e as classes batem com
o que o mesmo modelo produz chamado diretamente pela CLI do Ultralytics no mesmo
PNG.

---

## 6. Requisito 4 — Dropdown de espécie por predição

**Objetivo:** o usuário corrige a classe de qualquer predição.

### Comportamento

Cada predição tem um `QComboBox` com as seis espécies. Ao mudar o valor, a
predição em memória é atualizada na hora e a simbologia no mapa acompanha, para
que o usuário veja o efeito.

O identificador da predição deve estar visível ao lado do dropdown — ver 6.2.

### 6.1 Valor inicial do dropdown

Duas opções, e a escolha tem consequência:

**Pré-selecionado com a predição do modelo.** Mais rápido, mas induz viés de
automação: o usuário confirma o que está na tela sem reexaminar, especialmente
quando cansado, e o efeito é mais forte justamente nas classes que o modelo
confunde.

**Iniciando em "— selecione —"**, com a predição exibida como texto ao lado.
Mais lento, mas cada classe registrada é uma decisão real.

Implementar **pré-selecionado**, já que é o que foi pedido, mas gravar um campo
booleano `tocado` indicando se o usuário interagiu com o controle. Isso custa
quase nada e permite depois distinguir "confirmado pelo usuário" de "aceito por
omissão", o que é uma informação relevante para o texto do TCC.

### 6.2 Identificador da predição

Cada predição recebe um `pred_id` no formato `P00001`, atribuído no momento em
que o pipeline roda e **congelado** a partir daí.

Não usar índice de lista, nem o FID do shapefile. O FID é posicional: deletar uma
feição ou reexportar o arquivo renumera tudo, e qualquer referência anterior
passa a apontar para o objeto errado sem aviso.

Guardar também `orto`, `tile_id` (formato `y2048_x3072`) e `det_idx` como campos
separados, para rastreabilidade.

### 6.3 Múltiplas predições por tile

É o caso normal, não a exceção. Um tile de 1024 px em dossel fechado pode ter
dezenas de copas. A interface precisa listar **todas** — uma linha ou um card por
predição, não uma por tile.

Se a lista ficar longa, adicionar filtros por classe, por confiança e por
"ainda não tocado".

### 6.4 Espécies disponíveis

As seis da seção 1.4. Considerar acrescentar `Nao_identificavel` como sétima
opção: em RGB algumas copas genuinamente não dão para distinguir, e forçar uma
escolha injeta ruído. Se acrescentada, ela **não** é uma classe de treino — é
uma marcação para excluir depois.

### Critério de aceite

1. Mudar a espécie de uma predição e confirmar que a cor no mapa muda.
2. Mudar, navegar para outro tile, voltar, e confirmar que a mudança persistiu.
3. Confirmar que num tile com muitas detecções todas aparecem na lista.

---

## 7. Requisito 5 — Exportar shapefiles novos

**Objetivo:** gravar as predições revisadas em arquivos novos, sem alterar nada
do ground truth.

### 7.1 Não tocar no ground truth

Regra dura: os arquivos selecionados pelo usuário como ground truth são abertos
**somente para leitura**. Nunca gravar no diretório deles, nunca escrever com o
mesmo basename, nunca oferecer "salvar" que aponte para lá.

Garantir isto explicitamente no código: comparar o caminho de destino com o
caminho de origem (via `Path.resolve()`, para pegar links simbólicos e caminhos
relativos equivalentes) e abortar se coincidirem, mesmo que o usuário insista no
diálogo.

O diretório de saída padrão deve ser diferente do de entrada. Sugestão de nome
de arquivo: `<orto>_predicoes_<AAAAMMDD_HHMM>.shp`, com timestamp para que
exportações sucessivas não se sobrescrevam.

### 7.2 Geometria exportada

Retângulos, derivados das bounding boxes convertidas para coordenadas do mundo
pela convenção de 4.5. Sem segmentação — ver 1.3.

Um polígono de 5 vértices (4 cantos, fechando no primeiro) por predição.

### 7.3 Campos — limite de 10 caracteres

O DBF do shapefile trunca nomes de campo acima de 10 caracteres, silenciosamente.
Nomes propostos, todos dentro do limite:

| Campo | Tipo | Conteúdo |
|---|---|---|
| `pred_id` | texto | `P00001` |
| `orto` | texto | stem do ortomosaico |
| `tile_id` | texto | `y2048_x3072` |
| `det_idx` | inteiro | índice da detecção no tile |
| `esp_pred` | texto | espécie segundo o modelo |
| `esp_final` | texto | espécie após a edição do usuário |
| `cls_final` | inteiro | id numérico correspondente a `esp_final` |
| `conf_det` | real | confiança da detecção |
| `esp_cls` | texto | espécie segundo a ResNet, se usada |
| `conf_cls` | real | confiança da ResNet, se usada |
| `tocado` | inteiro | 1 se o usuário interagiu com o dropdown |
| `data_exp` | texto | timestamp ISO da exportação |

Adicionar uma verificação antes de gravar: se qualquer nome de coluna passar de
10 caracteres, levantar exceção em vez de deixar o GDAL truncar.

### 7.4 Escrita correta — os detalhes que costumam falhar

**CRS.** Definir explicitamente o CRS do GeoDataFrame como o do raster antes de
gravar. Sem isso o `.prj` sai ausente ou errado, e quem abrir o arquivo no
ArcGIS vê os polígonos no lugar errado ou não vê nada.

**Encoding.** Gravar com `encoding="utf-8"` e escrever o `.cpg` explicitamente:

```python
gdf.to_file(destino, driver="ESRI Shapefile", encoding="utf-8")
Path(destino).with_suffix(".cpg").write_text("UTF-8", encoding="ascii")
```

Sem o `.cpg`, o ArcGIS pode assumir Latin-1 e "Araucária" aparece corrompida.

**Campo de texto.** O DBF limita texto a 254 caracteres. Nenhum campo aqui
deveria chegar perto, mas se um campo de observação for acrescentado depois,
truncar antes de gravar.

**Validade geométrica.** Retângulos derivados de bbox são válidos por
construção, mas conferir `gdf.geometry.is_valid.all()` antes de gravar custa uma
linha e evita surpresa.

**Escrita atômica.** Gravar num diretório temporário e mover para o destino só ao
final. Um shapefile parcialmente escrito — `.shp` presente e `.dbf` ausente, por
exemplo — é pior que nenhum arquivo, porque parece válido no explorador de
arquivos.

### 7.5 Oferecer GeoPackage também

O shapefile foi pedido e deve ser o padrão. Mas vale oferecer `.gpkg` como opção
no diálogo: arquivo único, sem limite de 10 caracteres em nome de campo, sem
limite de 254 em texto, sem ambiguidade de encoding. O ArcGIS Pro e o QGIS leem e
editam nativamente.

Uma linha no diálogo, e resolve problemas futuros.

### Critério de aceite

1. Exportar, abrir o resultado no QGIS e confirmar que os retângulos coincidem
   com as caixas vistas na aplicação.
2. Confirmar que os arquivos de ground truth têm o mesmo timestamp de
   modificação de antes da exportação — nada foi tocado.
3. Abrir o `.dbf` e confirmar que nenhum nome de campo foi truncado e que
   acentos aparecem corretos.
4. Confirmar que `.shp`, `.shx`, `.dbf`, `.prj` e `.cpg` foram todos gerados.
5. Tentar exportar para o mesmo caminho do ground truth e confirmar que a
   aplicação recusa.

---

## 8. Ordem de implementação

```
etapa 1  conferir pré-processamento          (independente)
etapa 2  seleção e validação do shapefile    (independente)
etapa 3  leitura + remapeamento do GT        (depende de 2)
etapa 4  convenção de coordenadas            (depende de 1)
etapa 5  exibição lado a lado                (depende de 3 e 4)
etapa 6  lista de predições + dropdown       (depende de 5)
etapa 7  exportação                          (depende de 4 e 6)
```

A etapa 4 é a de maior risco e a que trava tudo depois dela. Vale fazê-la logo e
validar com um `assert` explícito antes de seguir: pegar uma copa do ground
truth, converter mundo → pixel → mundo, e confirmar que volta ao ponto de
partida dentro de meio pixel.

As etapas 1 e 2 são independentes entre si e podem ser feitas em qualquer ordem.

---

## 9. Pontos em aberto

Coisas que dependem de informação que não está neste documento. Verificar no
código existente ou perguntar antes de decidir.

### 9.1 Estrutura do projeto existente

Não se sabe como a aplicação PySide6 organiza módulos, threads e configuração.
Este documento descreve comportamento, não arquitetura. **Inspecionar antes de
criar arquivos novos** e reutilizar o que já existir.

Em particular: como o processamento longo é executado sem travar a UI. Seguir o
padrão já adotado (QThread, QRunnable, `concurrent.futures`) em vez de
introduzir outro.

### 9.2 Número de bandas dos ortomosaicos

Os arquivos se chamam `orto_multi_*.tif`, o que sugere multiespectral. O notebook
usa apenas as bandas 1, 2 e 3.

Rodar `rasterio.open(orto).count` e `.descriptions` e reportar o resultado. Se
houver mais de três bandas, **continuar usando apenas 1, 2 e 3** — o modelo foi
treinado assim. Bandas extras são assunto para outro momento.

### 9.3 Nome real da coluna de espécie

A lista de candidatos do notebook é `["classe", "class", "species", "especie",
"label", "tipo"]`. Não foi verificada contra os arquivos reais, e nomes de campo
em shapefile são truncados em 10 caracteres.

Na primeira execução, imprimir `gdf.columns.tolist()` e conferir. Implementar o
diálogo de escolha manual descrito em 4.3 cobre o caso de nenhuma bater.

### 9.4 Formato dos valores de classe

Assume-se que a coluna contém um número extraível por `(\d+)` — `"1_araucaria"`,
`"1"`, etc. Se algum shapefile guardar apenas o nome da espécie sem número, o
regex devolve `NaN` e tudo cai em `-1`.

Conferir `gdf["cls"].value_counts()` após o carregamento. Se `-1` dominar,
implementar um caminho alternativo que mapeie nome → índice diretamente.

### 9.5 CRS dos dados

Provável SIRGAS 2000 / UTM 22S (EPSG:31982) para a região, mas não confirmado.
Raster e vetor podem divergir; a reprojeção automática cobre isso, mas se o
`.prj` estiver ausente é preciso saber o que informar.

Imprimir `ds.crs` e `gdf.crs` na primeira execução.

### 9.6 Um shapefile ou vários

O notebook parea um shapefile por ortomosaico. Não se sabe se o usuário vai
querer carregar vários ao mesmo tempo, nem se há mais de um `.shp` por pasta.

Nesta entrega, um por vez é suficiente. Deixar a estrutura de dados preparada
para uma lista, sem construir a UI de múltipla seleção ainda.

### 9.7 Pesos do YOLO a usar

Existem três modelos treinados (v8m, v11m, v12m). Não se sabe qual é o melhor
nem qual a aplicação já carrega.

Deixar o caminho dos pesos configurável em vez de fixo no código.

---

## 10. Resumo

| Requisito | Ponto crítico |
|---|---|
| Pré-processamento | `normalizar_tile` copiada literalmente; bandas `[1,2,3]`; tiles parciais e escuros pulados |
| Ground truth | Plot **separado** ao lado das predições, com zoom sincronizado; pedir só o `.shp`; `intersects` em vez de `within`; remover Cedro e remapear |
| Detecção | Sem SAM, sem segmentação; filtros de tamanho do notebook **não** se aplicam |
| Dropdown | `pred_id` congelado, nunca FID; campo `tocado`; todas as predições do tile listadas |
| Exportação | Ground truth read-only; CRS explícito; `.cpg` escrito; nomes de campo ≤ 10 chars |

**As três armadilhas mais prováveis:**

1. Misturar convenções de coordenadas (pixel do tile vs pixel do ortomosaico vs
   mundo). Sintoma: polígonos deslocados ou no canto do raster.
2. Reimplementar a normalização de forma "equivalente". Sintoma: nenhum erro,
   apenas detecção pior sem explicação.
3. Gravar sem definir o CRS ou sem o `.cpg`. Sintoma: arquivo abre no lugar
   errado, ou acentos corrompidos, e só se descobre quando outra pessoa abre.
