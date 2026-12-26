# Manhwa Translator

**Documento de requisitos do produto · v0.2 · 26/12/2026**  
Projeto **Manhwa Tradutor** · Plataforma inicial **Google Colab com GPU** · Estado **Especificação para desenvolvimento**

## 1. Resultado esperado

O leitor fornece uma imagem ou um ZIP de páginas, executa um comando e recebe um CBZ em português brasileiro, pronto para leitura vertical. As páginas têm largura uniforme e preservam as proporções da arte. O leitor pode conferir o que o OCR leu, o que o verificador corrigiu e onde cada tradução foi aplicada.

O primeiro lançamento cobre a execução individual no Colab, com quatro APIs no próprio ambiente. O Core controla a sequência, salva o progresso e gera o livro. Detector, OCR e Ideogram rodam no Colab. A quarta API encaminha as duas verificações e a tradução ao **OpenRouter** com o modelo `google/gemma-4-26b-a4b-it`. A execução local do Gemma fica para uma versão futura.

**Prioridade de qualidade.** Uma fala duvidosa deve ficar identificada para revisão. O sistema nunca apaga texto sem ter uma tradução correspondente, uma região de edição segura e espaço para renderizá-la. Os originais ficam intactos.

## 2. Experiência pela linha de comando

Interface proposta para a primeira versão. No notebook, executar os comandos de shell com o prefixo `!`.

```bash
manhwa services start
manhwa doctor --full --input capitulo.zip
manhwa translate capitulo.zip --debug
manhwa translate pagina.png --from en --to pt-BR --width 1440 --output teste.cbz
manhwa resume jobs/capitulo-001 --debug
manhwa services stop
manhwa update
```

| Comando ou opção | Comportamento obrigatório |
|---|---|
| `services start / status / stop` | Gerenciar processos locais, listar portas, versão, modelo e estado de carga. Repetir start não duplica processos. |
| `doctor` | Executar checklist rápido. Com `--full`, processar uma amostra de teste pelas quatro APIs e abrir o CBZ gerado. |
| `translate` | Executar checklist rápido, validar a entrada e iniciar o trabalho. Uma imagem gera um CBZ de uma página. |
| `--from`, `--to` | Padrão `en` → `pt-BR`. Exibir pares disponíveis em `manhwa languages`. Recusar par sem suporte instalado antes de editar imagens. |
| `--width` | Largura final em pixels. Proposta inicial de 1440, ajustável após testes de legibilidade e memória. |
| `--output`, `--work-dir` | Padrões `output/<nome>.pt-BR.cbz` e `jobs/<id>/`. Aceitar diretório persistente montado no Colab. Não sobrescrever saída sem opção explícita. |
| `resume` | Continuar do último estágio válido. Aceitar correções no JSON revisado, invalidando apenas resultados dependentes. |
| `update` | Atualizar o código pelo GitHub com proteção para alterações locais e trabalhos ativos. |

Códigos de saída propostos — `0` concluído, `1` falha de execução, `2` entrada ou ambiente inválido, `3` revisão pendente. Com pendências, gerar prévia identificada como `.preview.cbz` e relatório por página. Reservar o nome final para o capítulo aprovado.

## 3. Arquitetura e responsabilidades

```text
CLI → Core → diretório do trabalho → renderização → controle de qualidade → CBZ
        ├── 127.0.0.1:8101   Detector
        ├── 127.0.0.1:8102   OCR
        ├── 127.0.0.1:8103   Ideogram 4.6
        └── 127.0.0.1:8104   API de LLM → OpenRouter → google/gemma-4-26b-a4b-it
```

Proposta de implementação em Python com FastAPI. As portas são configuráveis. Cada serviço tem processo e dependências próprios. Apenas o Core escreve o estado definitivo do trabalho. Os serviços não chamam uns aos outros.

| API local | Operação POST | Entrada | Resposta mínima |
|---|---|---|---|
| Detector | `/v1/detect` | Página normalizada ou faixa com origem global | Balões, máscaras, caixas de texto, classe e confiança |
| OCR | `/v1/recognize` | Recortes identificados, idioma e deslocamentos | Texto bruto, linhas, polígonos e confiança por ID |
| Inpaint | `/v1/inpaint` | Recorte com contexto, máscara de letras, parâmetros e semente | Recorte limpo, dimensões e referência ao arquivo |
| LLM | `/v1/verify-detection` | Imagem completa, faixas em alta resolução e detecções numeradas | Omissões com posição proposta, duplicatas, associações incorretas e dúvidas |
| LLM | `/v1/verify-ocr` | Recorte original, contexto visual, idioma e leitura bruta | Veredito, transcrição sugerida no idioma original e motivo |
| LLM | `/v1/translate` | JSON ordenado do capítulo, par de idiomas e glossário | Lista de IDs com traduções e observações |

**Contrato comum.** HTTP com JSON UTF-8, `schema_version`, `job_id`, `request_id`, etapa e referências relativas ao diretório do trabalho. Rejeitar caminhos externos. Responder com versão do modelo, duração em ms e resultado ou erro estruturado com código, mensagem e indicação de nova tentativa. Disponibilizar `GET /health` para processo e `GET /ready` para capacidade de inferência. Distinguir modelo descarregado de serviço indisponível.

### 3.1 Gemma via OpenRouter na primeira versão

A API de LLM na porta 8104 concentra a integração com o [Gemma 4 26B A4B IT no OpenRouter](https://openrouter.ai/google/gemma-4-26b-a4b-it). O Core usa as mesmas três rotas da tabela em todas as versões.

- **Configuração.** Usar `LLM_PROVIDER=openrouter` e `LLM_MODEL=google/gemma-4-26b-a4b-it`. Ler `OPENROUTER_API_KEY` dos segredos do Colab e disponibilizá-la apenas ao processo de LLM. Nunca gravar a chave em arquivos do trabalho, logs ou notebook.
- **Dados enviados.** Antes do processamento, informar no terminal que a verificação de detecção envia imagens de página e marcações ao OpenRouter e ao provedor de inferência. A conferência do OCR envia recortes, contexto visual necessário e leituras. A tradução envia somente o JSON textual com IDs, contexto e glossário. Não enviar o ZIP, caminhos locais ou credenciais do ambiente.
- **Falhas e custos.** Validar o JSON retornado em cada operação. Em caso de chave inválida, saldo insuficiente ou modelo indisponível, salvar progresso e informar a causa. Para limite temporário ou falha de rede, realizar até duas novas tentativas com espera progressiva. Não trocar de modelo automaticamente. Registrar modelo, latência, tentativas, tokens e custo quando informado, por operação e por capítulo.
- **Migração futura.** Implementar `LLM_PROVIDER=local` atrás das mesmas rotas e contratos JSON. Validar equivalência com as mesmas amostras de imagem e texto. Nesse modo, dispensar a chave do OpenRouter e testar que nenhuma inferência sai da sessão.

### 3.2 Memória dos modelos locais

Na primeira versão, o Gemma não ocupa VRAM no Colab. O Core agrupa páginas por etapa, carrega um modelo pesado por vez e confirma liberação de VRAM antes do próximo. Prever operações locais de carga e descarga. Se necessário, encerrar e reiniciar o processo do modelo. Em falta de memória, reduzir lote e repetir uma vez. Se persistir, salvar progresso e informar o recurso insuficiente.

## 4. Fluxo do capítulo

### 4.1 Importar e ajustar para leitura vertical

1. Aceitar PNG, JPEG, WebP ou ZIP dessas imagens. Validar assinatura e decodificação. Rejeitar caminhos inseguros e arquivos acima dos limites configurados de expansão e pixels. Ignorar metadados de sistema. Informar páginas corrompidas sem descartá-las silenciosamente.
2. Ordenar naturalmente pelo caminho relativo, de modo que 2 venha antes de 10. Registrar sequência, dimensões, orientação corrigida e hash de cada original.
3. Fixar uma largura W para todo o capítulo. Para cada página de dimensões w × h, usar altura `round(h × W / w)`. Ampliar as menores com upscale e reduzir as maiores com antialiasing. Proposta inicial de filtro Lanczos, com super-resolução opcional sujeita a comparação visual. Não esticar, cortar ou inserir margens entre páginas.
4. Usar a página normalizada como referência para todas as coordenadas. Dividir páginas altas em faixas sobrepostas para inferência. Converter resultados ao referencial global e unir detecções repetidas. Para uma fala que atravessa a emenda, reprocessar um recorte que contenha a fala inteira. Preservar os limites originais de cada página no CBZ.

### 4.2 Detectar e conferir cobertura

O detector segmenta o contorno de cada balão e localiza separadamente texto interno e texto livre. Aceitar balões vazios, vários textos no mesmo balão e narração fora de balões. Ordenar de cima para baixo e usar a direção do idioma de origem para desempatar elementos na mesma linha.

O Gemma recebe a arte sem marcações e uma cópia anotada. Para procurar omissões, examina também áreas sem detecção. O Core valida limites e repete a detecção nas regiões sugeridas. Unir duplicatas sem perder o histórico. Encaminhar regiões não confirmadas à revisão. Uma página sem falas também passa por essa conferência.

### 4.3 Reconhecer e verificar o texto

Executar OCR nos recortes com margem. Guardar o texto bruto antes de qualquer correção. O Gemma compara cada leitura com a imagem, preservando pontuação, nomes e idioma. Classificar como `confirmed`, `corrected` ou `uncertain`. Em caso de divergência, registrar a leitura proposta e a justificativa. Para baixa legibilidade, tentar outra escala ou contraste e repetir a verificação. Persistindo a dúvida, guardar a hipótese separada e pedir revisão sem inventar uma fala definitiva.

### 4.4 Traduzir com contexto

Gerar um JSON de tradução separado, com comentários, IDs e ordem de leitura. Enviar o capítulo inteiro ao Gemma quando couber no contexto. Caso contrário, dividir por cenas ou páginas com contexto anterior somente para leitura e glossário acumulado. Manter tom, nomes, tratamento entre personagens e continuidade das falas. Usar português brasileiro natural, com acentuação e sem explicações dentro dos diálogos.

O Core exige exatamente uma tradução não vazia por ID solicitado. Recusar IDs desconhecidos, repetidos ou ausentes. Repetir apenas os itens inválidos e encaminhar falhas persistentes à revisão. Incorporar as traduções ao JSON com coordenadas por ID, mesmo se a resposta vier fora de ordem. O tradutor não altera a geometria.

### 4.5 Limpar, diagramar e exportar

1. Simular a composição da tradução antes de apagar letras. Medir glifos, quebras e entrelinhas dentro do contorno útil. Reduzir a fonte até o mínimo configurado. Se não couber, solicitar uma versão mais curta e verificar novamente. Preservar o original se o problema continuar.
2. Recortar cada região com margem de contexto. Gerar a máscara a partir dos polígonos das letras e linhas, incluindo contornos do texto. Proteger bordas do balão e desenho. Agrupar máscaras sobrepostas para evitar apagar o mesmo trecho duas vezes.
3. Solicitar ao Ideogram 4.6 a reconstrução do fundo sem letras. Validar tamanho e alinhamento. Reintegrar somente pixels da máscara aprovada. Conferir resíduos do original no recorte limpo antes de inserir português. Erros de reconstrução vão para revisão.
4. Reler o JSON enriquecido, desenhar o texto com fonte que cubra PT-BR, centralização em balões e contraste adequado ao fundo. Para texto livre, preservar alinhamento e orientação quando reconhecidos. Sinalizar efeitos gráficos inseguros para revisão.
5. Empacotar apenas imagens finais PNG em ZIP com extensão CBZ, de `0001.png` em diante. Reabrir o arquivo, verificar integridade, contagem, ordem, largura e decodificação. Publicar por renomeação atômica. Manter logs e JSON fora do livro.

## 5. Dados e rastreabilidade

Cada trabalho contém `manifest.json`, páginas normalizadas, recortes, máscaras, `baloes.json`, `textos.json`, `traducao.entrada.json`, `traducao.saida.json`, `capitulo.json`, imagens finais, `events.jsonl` e `revisao.json`. Usar campos `comentarios` para manter JSON válido. Salvar cada etapa de forma atômica. Registrar hashes da entrada, configuração, modelos e versão do código para decidir o que reutilizar.

Exemplo reduzido de `capitulo.json`. Os arquivos de balões e textos guardam as respectivas listas com o mesmo identificador de página. As caixas usam pixels da página normalizada, origem superior esquerda e limites direito e inferior exclusivos.

```json
{
  "schema_version": "1.0",
  "job_id": "capitulo-001",
  "origem": "en",
  "destino": "pt-BR",
  "paginas": [{
    "id": "p001",
    "original_px": [720, 1600],
    "normalizada_px": [1440, 3200],
    "baloes": [{
      "id": "p001-b01",
      "bbox": [100, 200, 560, 480],
      "mascara": "masks/p001-b01.png",
      "comentarios": ["Contorno confirmado na verificação visual."]
    }],
    "textos": [{
      "id": "p001-t01",
      "balao_id": "p001-b01",
      "classe": "text_bubble",
      "ordem": 1,
      "bbox": [180, 290, 475, 365],
      "poligono": [[180,290],[475,290],[475,365],[180,365]],
      "mascara_letras": "masks/p001-t01.png",
      "ocr": {"bruto": "Walt!", "confianca": 0.78},
      "verificacao": {"estado": "corrected", "texto": "Wait!"},
      "traducao": "Espere!",
      "comentarios": ["O terceiro caractere é um i."]
    }]
  }]
}
```

Exemplo de intercâmbio com o tradutor para a fala acima.

```json
{
  "origem": "en", "destino": "pt-BR",
  "itens": [{"id": "p001-t01", "ordem": 1, "texto": "Wait!", "comentarios": ["Fala curta de urgência."]}]
}
```

```json
{"itens": [{"id": "p001-t01", "traducao": "Espere!"}]}
```

Texto livre usa `balao_id: null`. Balão vazio permanece cadastrado sem fala fictícia. Ao editar somente a tradução, reaproveitar fundo limpo válido e refazer diagramação e exportação. Ao mudar a largura, invalidar toda a geometria derivada.

## 6. Colab e reaproveitamento do material fornecido

A primeira entrega técnica deve ser uma prova de viabilidade em uma sessão limpa. A análise abaixo é estática. O inventário de pacotes não identifica a GPU disponível na próxima sessão nem comprova a execução dos modelos.

| Referência | Evidência encontrada | Decisão e teste exigido |
|---|---|---|
| `apt-list-gpu.txt` | Pacotes Noble, Python de sistema 3.12.3, configuração CUDA 13.0, cuDNN 9.14 para CUDA 13 e libGL | Registrar Python efetivo do notebook, driver, GPU, VRAM, bibliotecas carregadas e versões de pacotes Python. Testar inferência real em cada ambiente. |
| `manhwa_seg.ipynb`, células 1–4, índice inicial 0 | YOLO `midgramr/speech-bubble-seg-manhwa-v2`, imgsz 640, confiança 0,75, IoU 0,7 e máscaras detalhadas | Usar como ponto de partida para contornos. Avaliar perdas em balões pequenos e páginas longas antes de fixar limiares. |
| Mesmo notebook, células 20–25, e `server/kindle/bubble_detector.py` | Detector `ogkalu/comic-text-and-bubble-detector` em ONNX INT8 no notebook e RT-DETR-v2 no legado | Comparar as duas execuções em páginas iguais. Associar texto interno ao contorno YOLO por sobreposição. Medir cobertura de texto livre e registrar se ONNX usou CPU ou GPU. |
| `manhwa_ocr_api.ipynb` e `server/webtoon/ocr.py` | PaddleOCR, PaddlePaddle GPU 3.3.0 via cu118, instalação de PyTorch cu118, rota Flask `/translate` e utilitários de realce no legado | Isolar o OCR. Não repetir a remoção global do PyTorch do notebook. Testar uma combinação de pacotes compatível com o runtime real. Extrair reconhecimento sem tradução, Gemini ou túnel Cloudflared. |
| `manhwa_seg.ipynb`, células 8–14 | Ideogram 4.6 com `ideogram-ai/Ideogram-4.6-dev-nf4`, CUDA, bfloat16 e exemplo de imagem de referência | Verificar suporte de hardware, acesso aos pesos e edição localizada. O exemplo de referência sozinho não comprova inpaint com máscara. |
| Gemma 4 via OpenRouter | Modelo multimodal `google/gemma-4-26b-a4b-it` | Testar as duas verificações visuais e a tradução textual por API. Medir latência e consumo por etapa. |
| `server/kindle/text_renderer.py`, `server/webtoon/processor.py` e `server/translate_cbz.py` | Referências locais para renderização, agrupamento e tratamento de capítulos | Reaproveitar rotinas após testes de coordenadas, Unicode e ordem das páginas. Manter o projeto antigo independente. |

**Condição para aprovar o Ideogram.** Verificar primeiro se a versão instalada aceita máscara diretamente. Se aceitar só imagem de referência, experimentar a geração do recorte limpo com composição local limitada pela máscara. Aprovar essa abordagem somente se a arte ficar alinhada, as letras sumirem e o exterior da máscara permanecer idêntico. Se falhar, registrar bloqueio de integração. Não trocar o modelo silenciosamente.

**Reprodução.** Entregar notebook de inicialização que clone o projeto, instale versões fixadas por serviço, configure diretório persistente opcional e execute o diagnóstico. Usar segredos do Colab para acesso a pesos privados. Manter pesos, capítulos, tokens, logs e saídas fora do Git. Após reinício da sessão, reconstruir os serviços e retomar pelo manifesto salvo em armazenamento persistente.

## 7. Checklist e diagnóstico no terminal

O comando `manhwa doctor` apresenta cada item como `OK`, `AVISO` ou `FALHA`, junto com o valor encontrado, o esperado e uma ação de correção. Uma falha obrigatória impede o início do capítulo.

- [ ] Entrada legível, páginas decodificáveis, ordem prevista, espaço livre e permissão de escrita.
- [ ] Python, ambientes isolados, dependências, driver, GPU, VRAM e precisão de cálculo suportada.
- [ ] Portas locais, saúde das quatro APIs, versão de contrato, pesos locais acessíveis e par de idiomas disponível.
- [ ] Fonte com acentos de português, máscaras válidas e geração de ZIP funcional.
- [ ] Conferir presença da chave, conectividade e modelo configurado. No diagnóstico completo, avisar sobre possível cobrança e testar as três operações do OpenRouter com dados de exemplo.
- [ ] Em modo completo, carregar cada modelo local na sequência real e medir tempo e pico de memória.
- [ ] Em modo completo, usar amostra conhecida com uma detecção omitida e um erro de OCR proposital. Confirmar recuperação, tradução, limpeza, renderização e leitura do CBZ.

Por padrão, o terminal mostra progresso, página, etapa e tempo. Com `--debug`, mostrar também IDs, caixas, confiança, OCR original, decisões dos verificadores, tradução, tentativas e erros. Registrar eventos em JSONL e resumo por etapa, separando carga, inferência, espera e tempo total de relógio. Omitir credenciais e conteúdo binário. Os textos no modo debug devem permanecer locais.

Exemplo ilustrativo, sem medições reais.

```text
DEBUG job=capitulo-001 page=p001 stage=detect bubbles=1 texts=1 ms=320
DEBUG page=p001 stage=verify_detection missing=0 duplicates=0 ms=1450
DEBUG id=p001-t01 stage=ocr raw="Walt!" confidence=0.78 ms=95
DEBUG id=p001-t01 stage=verify_ocr status=corrected text="Wait!" ms=870
DEBUG id=p001-t01 stage=translate target=pt-BR text="Espere!" ms=530
DEBUG id=p001-t01 stage=inpaint outside_mask_changed_px=0 ms=4800
DEBUG id=p001-t01 stage=render overflow=false ms=18
INFO  job=capitulo-001 stage=export pages=1 pending=0 output=teste.cbz ms=62
INFO  job=capitulo-001 status=done elapsed_ms=9240
```

## 8. Atualização pelo GitHub

Manter o código em repositório próprio. O notebook deve permitir atualizar uma cópia já clonada com `git pull --ff-only`. O futuro `manhwa update` automatiza o processo abaixo.

1. Conferir remoto, branch, alterações locais e trabalhos em execução. Interromper em caso de divergência, alterações pendentes ou trabalho ativo.
2. Consultar o remoto e exibir revisão instalada e disponível. Registrar a revisão anterior para recuperação.
3. Atualizar somente por avanço direto. Recriar ambientes afetados se mudarem os arquivos de dependências. Preservar configurações pessoais, modelos e trabalhos.
4. Reiniciar serviços e executar `doctor --full`. Se falhar, informar a revisão anterior e oferecer retorno à versão validada sem apagar arquivos do usuário.

## 9. Critérios de aceite da primeira versão

| Cenário de teste | Resultado exigido |
|---|---|
| ZIP com 1.png, 10.png e 2.png de larguras diferentes | CBZ com três páginas na ordem 1, 2, 10, todas com largura W e erro de arredondamento da altura inferior a um pixel. |
| Imagem única sem fala | CBZ válido com uma página normalizada, sem alterações de conteúdo ou chamadas desnecessárias de limpeza. |
| Balão cortado pelo limite de duas faixas | Uma única fala completa, sem duplicação ou deslocamento na composição. |
| Balão vazio, duas falas no mesmo balão e narração livre | Relações corretas no JSON e nenhuma tradução inventada para o balão vazio. |
| Detector omite uma fala e OCR troca uma letra | Verificador recupera ou sinaliza a omissão. Leitura original e proposta permanecem auditáveis. Uma dúvida não resolvida impede a publicação final. |
| Chave ausente ou falha do OpenRouter | Diagnóstico sem exposição da chave. Preservar o progresso e permitir retomada sem exigir pesos locais do Gemma. |
| Gemma devolve itens embaralhados, repetidos ou ausentes | Ordem não afeta coordenadas. Itens inválidos bloqueiam a edição das regiões afetadas. |
| Fundo ilustrado e fala longa com “ação”, “você” e “amanhã” | Zero pixels modificados fora da máscara na limpeza, acentos completos e nenhum glifo cortado na renderização. |
| API indisponível, GPU insuficiente ou sessão interrompida | Diagnóstico identifica a etapa. Retomada a partir de arquivos persistidos não duplica páginas nem refaz etapas válidas. |
| Atualização com alterações locais | Atualização interrompida sem perda de arquivos. Em cópia limpa, revisão e resultado do diagnóstico ficam registrados. |

Para homologar, montar um conjunto anotado com balões claros, escuros, irregulares, texto livre e páginas longas. Comparar precisão e cobertura antes e depois do verificador, taxa de erro de caracteres antes e depois da correção, falas pendentes, tempo por página e pico de VRAM. Revisar manualmente naturalidade do PT-BR e preservação da arte. Definir metas de desempenho por GPU após a primeira medição.

## 10. Ordem de implementação

1. **Viabilidade no Colab.** Validar os pesos locais, testar visão do Gemma via OpenRouter, edição do Ideogram e convivência dos ambientes. Entregar matriz de versões e consumo medido.
2. **Primeira página completa.** Integrar Core, quatro APIs, JSON, diagnóstico e renderização. Produzir um CBZ de uma página e conferir visualmente.
3. **Capítulo completo.** Implementar ZIP, normalização, faixas, tradução contextual, revisão e retomada. Executar os cenários de aceite.
4. **Distribuição.** Publicar notebook de instalação, comandos de atualização e testes para uma segunda sessão limpa do Colab.

Ficam fora da primeira versão uma interface web, coleta automática de capítulos e treinamento de modelos. A revisão inicial ocorre pelos arquivos JSON e pelo comando de retomada.
