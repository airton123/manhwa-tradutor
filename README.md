# Manhwa Tradutor

MVP para Google Colab com GPU. Converte uma imagem ou ZIP em CBZ para leitura vertical, com tradução para português brasileiro. O notebook inicia em coreano e a CLI em inglês. **Versão experimental, sem testes de execução.** O [PRD](PRD.md) descreve também recursos planejados.

## Rodar no Colab

1. [Abra o notebook diretamente no Colab](https://colab.research.google.com/github/airton123/manhwa-tradutor/blob/main/Colab.ipynb).
2. Na seção Segredos, conceda acesso a `OPENROUTER_API_KEY`. Nos modos `ideogram` e `auto`, selecione uma GPU com suporte a BF16 e memória para o Ideogram 4.6 NF4 e libere `HF_TOKEN` para obter os pesos.
3. Execute 1A para preparar o pacote venv da versão ativa do Python e 1B para instalar ou atualizar. Na célula 2, escolha o método de inpaint antes de iniciar os serviços. Configure os seletores da célula 3. Envie uma imagem para a célula 4 e confira o resultado antes de traduzir o capítulo na célula 5.
4. Baixe o CBZ e os dados de revisão antes de encerrar a sessão. Os arquivos em /content são temporários. Pare os serviços na célula 6.

A primeira execução baixa modelos. A revisão ortográfica sempre envia o texto do OCR ao Gemma pelo OpenRouter. A tradução só usa o OpenRouter quando ele está selecionado. Essas chamadas podem gerar custos. O modo debug exibe as falas no terminal.

## Escolher o tradutor

Na célula **1B**, escolha `tradutor` antes de instalar. Para mudar de modelo, repita 1B, 2 e 3 entre trabalhos. O seletor afeta somente a tradução. O modelo local não substitui a revisão do OCR.

| Opção | Execução |
|---|---|
| `openrouter` | Padrão. Usa o Gemma pelo OpenRouter. |
| `hy-mt3` | [Tencent Hy-MT3-7B](https://huggingface.co/tencent/Hy-MT3-7B) no Colab, NF4 de 4 bits. |
| `hy-mt3-16bit` | Mesmo modelo em BF16 ou FP16, com verificação de pelo menos 17 GiB livres na GPU. |

Para ambos os modos locais, libere `HF_TOKEN` e mantenha `OPENROUTER_API_KEY` para a revisão ortográfica. Reserve cerca de 15 GB em disco para os pesos. O ambiente `.venv-hymt` usa Transformers 5 separado do detector. Uma falha local não redireciona a tradução ao OpenRouter.

Na célula **2**, `precarregar_tradutor` vem marcado. Com HY-MT3, a célula baixa os pesos e carrega o modelo na GPU. A saída mostra a GPU, a memória alocada e o tempo de carga. A prévia e a tradução reutilizam a instância ou a recarregam se já foi liberada. Com OpenCV, o tradutor pré-carregado permanece na GPU entre capítulos. Com inpaint automático ou Ideogram, a API libera o HY-MT3 após a tradução e adia o Ideogram até precisar dele. Se faltar VRAM durante a detecção ou o OCR, desmarque a opção e execute novamente a célula 2 para carregar o tradutor somente no primeiro lote. O OpenRouter ignora essa opção.

Na célula **3**, ajuste `lote_traducao` entre 1 e 100. O padrão é 20 falas em ordem de leitura, incluindo falas de páginas consecutivas. O HY-MT3 recebe um único pedido por bloco com marcadores numerados. Acima de 4.096 tokens de entrada, o programa divide o bloco em partes menores. Respostas sem marcadores válidos seguem para nova tentativa em lotes menores. Não há memória automática entre blocos. O histórico de cada fala registra o tradutor utilizado.

```bash
bash install.sh auto hy-mt3
manhwa services start
manhwa doctor --translator hy-mt3 --inpaint opencv
manhwa warmup --translator hy-mt3
manhwa translate capitulo.zip --from ko --to pt-BR --translator hy-mt3 --translation-batch-size 20 --inpaint opencv
```

Na CLI, também é possível passar `--preload-translator` ao comando `translate` para carregar o modelo antes da detecção. O pré-carregamento do HY-MT3 libera o Ideogram caso já esteja na GPU.

Para aproveitar o OCR existente, selecione o tradutor na célula 1B, execute a inicialização e use 5A a 5C. A opção **retomar** mantém traduções já salvas. **Retraduzir capítulo** substitui também correções manuais. Pela CLI, use `manhwa resume jobs/123 --from-stage translate --translator hy-mt3 --translation-batch-size 20`.

## Instalação manual no ambiente do Colab

O clone é público e dispensa autenticação no GitHub. Configure as chaves dos serviços nas variáveis de ambiente antes de iniciá-los.

```bash
git clone https://github.com/airton123/manhwa-tradutor.git
cd manhwa-tradutor
bash install.sh
manhwa services start
manhwa services status
manhwa doctor --input /content/capitulo.zip
manhwa warmup
manhwa translate /content/capitulo.zip --detector hybrid --upscale lanczos --debug
manhwa translate /content/pagina.png --from en --to pt-BR --width 1440 --output /content/pagina.cbz
manhwa services stop
```

Para atualizar, pare os serviços, execute `manhwa update`, repita `bash install.sh` e inicie os serviços. No notebook, basta parar e repetir as células desde a instalação. As modificações locais podem impedir o avanço direto do Git.

## GPU para YOLO e RT-DETR

Na célula 2, escolha `detector_device` independentemente do OCR. Na célula 3, escolha `hybrid`, `yolo` ou `rtdetr`. No modo híbrido, o dispositivo selecionado vale para os dois modelos.

| Dispositivo | Comportamento |
|---|---|
| `auto` (padrão) | Tenta CUDA. Se o processo de GPU falhar, repete a faixa na CPU e continua nela até o fim da análise. |
| `gpu` | Exige CUDA e informa o erro se a GPU não estiver disponível ou não comportar os modelos. |
| `cpu` | Executa os detectores na CPU. |

O diagnóstico confere a disponibilidade do PyTorch no dispositivo. O teste visual e `logs/detector.txt` mostram o dispositivo de inferência de cada modelo. O capítulo registra a escolha em `detector_device` e os dispositivos usados por faixa em `paginas[].deteccoes`. O processo dos modelos é encerrado ao concluir a análise ou em caso de erro, mantendo a API ativa. Para reduzir o uso simultâneo de VRAM, desmarque `precarregar_ideogram` na célula 2. O Real-ESRGAN segue na CPU.

```bash
manhwa doctor --detector-device auto --ocr-device auto
manhwa translate capitulo.zip --from ko --detector hybrid --detector-device gpu --ocr-device auto --debug
manhwa resume jobs/123 --detector-device cpu
```

Na retomada, mudar o dispositivo afeta apenas as páginas ainda não analisadas.

## OCR em GPU e lotes

Selecione o dispositivo na célula 1B antes de instalar. O padrão `auto` tenta usar CUDA e, se necessário, repete o lote na CPU e mantém a CPU até terminar a análise. Use `gpu` para exigir GPU e receber um erro em vez de trocar para CPU. Com `cpu`, o instalador pula o pacote de GPU. Selecione o tamanho dos lotes na célula 3. Comece com 8 e reduza para 4 ou 1 se faltar memória.

O comando `doctor` faz uma alocação pequena no Paddle e mostra o dispositivo disponível. A célula 4 e os logs da tradução mostram o dispositivo efetivo, a quantidade de recortes e o tempo total do lote. O tempo do lote aparece em cada recorte e não deve ser somado repetidamente. A primeira chamada inclui a carga dos modelos. A API agrupa até 32 recortes da mesma página e preserva o ID de cada fala.

O Paddle de GPU usa um ambiente isolado em `.venv-ocr-gpu`. O instalador escolhe o canal do [PaddlePaddle para Linux](https://www.paddlepaddle.org.cn/documentation/docs/en/install/pip/linux-pip.html) conforme a versão CUDA indicada por `nvidia-smi`. O processo de OCR é encerrado ao concluir a análise, antes do inpaint. A API continua disponível.

Para evitar que o Ideogram e o OCR ocupem a GPU juntos, desmarque `precarregar_ideogram` na célula 2. Repita essa célula entre capítulos ou depois do teste visual para liberar o Ideogram carregado na execução anterior. Na CLI, inicie os serviços sem executar `warmup` para adiar a carga. A opção de OCR em `resume` só afeta páginas ainda não analisadas.

```bash
bash install.sh auto
manhwa services start
manhwa doctor --ocr-device auto --inpaint auto
manhwa translate capitulo.zip --from ko --ocr-device auto --ocr-batch-size 8 --inpaint auto --debug
manhwa resume jobs/123 --ocr-device cpu --ocr-batch-size 4
```

## Escolher como apagar o texto

O notebook seleciona `auto-lama` inicialmente. Para mudar de modo, execute a célula 2 novamente entre trabalhos. O notebook reinicia os serviços quando a escolha muda.

| Modo | Funcionamento |
|---|---|
| `auto-lama` | Preenche fundos uniformes com a cor local e usa LaMa na GPU nas demais regiões. |
| `lama` | Usa LaMa na GPU em cada recorte sem cache. |
| `ideogram` (padrão da CLI) | Usa o Ideogram em todas as regiões sem cache. |
| `auto` | Analisa uma faixa de seis pixels ao redor da máscara e as cores internas. Se o fundo parece uniforme e a tinta se destaca, preenche a máscara com a cor mediana local. Se detectar textura, variações de cor, linhas cruzando a máscara ou tiver pouca evidência, usa o Ideogram. |
| `opencv` | Usa o mesmo preenchimento sólido quando possível e OpenCV Telea nos outros casos. Não carrega o Ideogram. Pode borrar ilustrações e texturas. |

A seleção é uma estimativa por região. Desenhos monocromáticos podem se confundir com letras. Confira a célula 4, que indica `solid`, `lama`, `opencv` ou `ideogram` e o tempo de cada limpeza.

Os dois modos LaMa usam o [modelo público da OpenCV](https://huggingface.co/opencv/inpainting_lama) sem carregar Ideogram. A célula 2 baixa os pesos na primeira execução, verifica a integridade e mantém a sessão na GPU. O aquecimento exige convoluções em CUDA. Confira `cuda:0` e `CUDAExecutionProvider` na saída e as operações auxiliares em CPU em `logs/inpaint.txt`. Cada recorte entra no modelo em 512 × 512 e volta ao tamanho original. Apenas os pixels da máscara são substituídos. Com OpenRouter e LaMa, o inpaint dispensa HF_TOKEN.

```bash
manhwa warmup --inpaint auto-lama
manhwa translate capitulo.zip --inpaint auto-lama --debug
manhwa render jobs/123 --page 15 --inpaint lama
```

A CLI aceita `--inpaint` em `doctor`, `warmup`, `translate`, `resume`, `retry` e `render`. Na retomada, omitir a opção preserva o modo do capítulo. Para aplicar um modo a páginas já concluídas, use `render`. Os livros anteriores ficam intactos.

## Seletores e teste visual

O modo `hybrid` combina os contornos de `midgramr/speech-bubble-seg-manhwa-v2` com as caixas do RT-DETR. O modo `yolo` procura balões e envia seus recortes ao OCR quando faltarem caixas de texto. Para textos fora dos balões, use `hybrid` ou `rtdetr`. Apenas os detectores locais fornecem coordenadas. Se a página estiver em coreano, selecione `ko` na origem antes de testar.

Escolha a origem com `--from` (en, ko, ja, zh, es, fr, de, pt) e o destino com `--to` (pt-BR, en, es, fr, de, it). No notebook, ko → pt-BR. Na CLI, en → pt-BR. A troca de idioma de OCR pode exigir baixar novos pesos.

O padrão `--upscale lanczos` ajusta a largura para 1440 px. Com `--upscale realesrgan`, páginas menores que a largura desejada passam primeiro pelo [Real-ESRGAN x2plus](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.1) em blocos na CPU. Essa opção pode ser lenta. O ajuste final preserva a proporção. Independentemente do modo, a API prepara cada recorte para os limites do Ideogram, retira as margens temporárias e restaura o tamanho original antes de aplicar a máscara.

O teste visual usa uma imagem real e o mesmo Core da CLI. Mostra os contornos por faixa, linhas do OCR, revisão ortográfica, tradução, máscara, fundo limpo e resultado. As chamadas ao OpenRouter podem gerar custos. Se faltar texto legível ou a fala não couber, o teste indica as operações não executadas. A prévia e os JSON ficam no diretório temporário indicado na saída. Para testar outra amostra, repita apenas a célula 4. O Ideogram permanece na memória até parar o serviço ou encerrar a sessão.

## Arquivos e revisão

Os diálogos usam Komika Text Regular. A diagramação reserva uma margem de leitura usando 80% do maior tamanho que cabe na região, entre 12 e 56 px. A prévia e o CBZ usam o mesmo cálculo.

- `jobs/<id>/` guarda as páginas normalizadas, JSON de balões, textos, entrada e saída da tradução, capítulo com coordenadas e revisão. Use `--work-dir` com um caminho novo para salvar em armazenamento persistente.
- O Gemma corrige erros de leitura antes da tradução. Se restar uma dúvida, a fala segue com as correções parciais ou com o OCR original. O arquivo `avisos.json` registra esses casos sem impedir a entrega do CBZ.
- `output/` recebe o livro por padrão. Se o OCR vier vazio ou faltar tradução, espaço ou máscara, confira `revisao.json` e o arquivo `.preview.cbz`. Código de saída 3 indica revisão pendente.
- `.services/` guarda os identificadores dos processos. Depois de mudar chaves ou atualizar as APIs, pare e reinicie os serviços.

### Logs das APIs

Ao iniciar os serviços, a CLI cria `logs/` na raiz do projeto. Cada reinício acrescenta registros ao arquivo da API. No Colab, os arquivos duram até o encerramento do ambiente. Os logs podem conter falas e traduções. Revise o conteúdo antes de compartilhá-los.

| Arquivo | Conteúdo |
|---|---|
| `logs/detector.txt` | Dispositivo por detector, troca para CPU, detecção e upscale, contagem de balões e textos |
| `logs/ocr.txt` | Dispositivo, IDs, leituras, confiança e troca para CPU |
| `logs/inpaint.txt` | Carregamento, método de limpeza e dimensões do modelo quando disponíveis |
| `logs/llm.txt` | Revisões, traduções, tentativas, código HTTP, provedor e uso quando informados |

Todas as chamadas ao OpenRouter incluem `provider.ignore = ["inworld"]`, inclusive nas novas tentativas. Para consultar as últimas 50 linhas no Colab, execute `!tail -n 50 /content/manhwa-tradutor/logs/llm.txt`.

## Retomar e corrigir um capítulo

No Colab, use as células opcionais 5A a 5C. Se estiver com o notebook antigo aberto, atualize apenas o código na pasta do clone com `!git pull --ff-only` e use a CLI. Não reinicie a sessão se os arquivos estiverem apenas em `/content`.

```bash
manhwa jobs
manhwa jobs jobs/123 --page 15
manhwa retry jobs/123 --region p0015-t3 --text "Espere por mim!"
manhwa retry jobs/123 --region p0015-t3
manhwa retry jobs/123 --page 15
manhwa resume jobs/123
manhwa resume jobs/123 --from-stage translate
manhwa render jobs/123
manhwa render jobs/123 --translations correcoes.json
```

Os exemplos são alternativas. Substitua `jobs/123` pela pasta real. As páginas começam em 1. Cada operação cria um CBZ com nome exclusivo na pasta do trabalho ou no caminho novo indicado por `--output`. O CBZ anterior fica intacto. Os JSON e PNG de trabalho são atualizados no local. O histórico guarda cópias de `capitulo.json` e `traducao.saida.json` anteriores à operação.

- **Correção manual.** Passe a frase pronta com `--text` para dispensar o Gemma. Para várias falas, use `render --translations correcoes.json` com um objeto como `{"p0015-t3":"Espere por mim!"}`. Também é possível editar `traducao` em `capitulo.json` e usar `render` com `--region` ou `--page`.
- **Nova tradução.** Sem `--text`, `retry` traduz apenas a fala ou página selecionada. `resume --from-stage translate` refaz todas as traduções e pode substituir correções manuais. Chamadas ao OpenRouter podem gerar custos.
- **Retomada.** Use `resume` sem opções após uma interrupção. A análise salva cada página completa e a tradução salva os itens válidos de cada lote de até 20 falas. Se a resposta vier incompleta, o programa repete apenas as falas inválidas em grupos de até cinco e, por fim, uma por vez. Falhas persistentes ficam em `revisao.json` e geram uma prévia. Uma nova retomada tenta essas falas novamente. Uma etapa interrompida pode repetir o lote ou página em andamento. Se a análise ainda estiver incompleta, mantenha a entrada original ou indique sua nova localização com `--input`. O programa confere o conteúdo antes de continuar. Preserve a pasta inteira em armazenamento persistente para sobreviver ao encerramento do Colab.
- **Renderização.** `render` recompõe o livro a partir das traduções atuais. Os novos trabalhos guardam os recortes limpos em `fundos/` e as páginas sem traduções em `p0001-clean.png` e equivalentes. O cache dos recortes é reutilizado quando imagem, máscara e método coincidem. Se faltar um fundo, o método selecionado o recria. Em capítulos antigos já analisados, prefira selecionar apenas as falas com problemas. Regiões sobrepostas são redesenhadas juntas. Um trabalho antigo interrompido antes de concluir a análise não possui informações suficientes para retomá-la automaticamente.

## Componentes

| Porta local | Módulo | Operação |
|---|---|---|
| 8101 | detection, vision, upscale | YOLO, RT-DETR-v2 e Real-ESRGAN opcional |
| 8102 | ocr_service, ocr_worker | PaddleOCR em GPU ou CPU, com lotes por página |
| 8103 | paint | Ideogram 4.6 NF4, OpenCV Telea ou seleção automática |
| 8104 | llm, hymt | Revisão pelo Gemma no OpenRouter. Tradução pelo Gemma ou HY-MT3 local. |

As APIs escutam em 127.0.0.1. Os contratos de entrada do MVP usam PNG em base64. O Core ordena as páginas, redimensiona com Lanczos, processa faixas sobrepostas e cruza traduções por ID.

## Limites atuais

O diagnóstico rápido verifica processos, presença da chave, GPU, fonte e caminho da entrada. A célula 4 exercita a inferência. A compatibilidade das dependências e a qualidade da limpeza precisam ser verificadas no Colab. As máscaras usam polígonos de linhas do OCR, que podem incluir fundo. Confira a arte antes de distribuir o resultado. O Gemma local continua planejado.
