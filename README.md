# Manhwa Tradutor

MVP para Google Colab com GPU. Converte uma imagem ou ZIP em CBZ para leitura vertical, com tradução de inglês para português brasileiro por padrão. **Versão experimental, sem testes de execução.** O [PRD](PRD.md) descreve também recursos planejados.

## Rodar no Colab

1. [Abra o notebook diretamente no Colab](https://colab.research.google.com/github/airton123/manhwa-tradutor/blob/main/Colab.ipynb).
2. Selecione uma GPU com suporte a BF16 e memória para o Ideogram 4.6 NF4. Na seção Segredos, conceda ao notebook acesso a `OPENROUTER_API_KEY` e `HF_TOKEN` (acesso aos pesos do Ideogram).
3. Execute as células de instalação e inicialização. Envie a entrada à pasta /content pelo painel de arquivos e ajuste o caminho na célula de tradução.
4. Baixe o CBZ e os dados de revisão antes de encerrar a sessão. Os arquivos em /content são temporários. Pare os serviços na última célula.

A primeira execução baixa modelos. A verificação envia imagens e recortes ao OpenRouter, e a tradução envia os textos. Essas chamadas podem gerar custos. O modo debug exibe as falas no terminal.

## Instalação manual no ambiente do Colab

O clone é público e dispensa autenticação no GitHub. Configure as chaves dos serviços nas variáveis de ambiente antes de iniciá-los.

```bash
git clone https://github.com/airton123/manhwa-tradutor.git
cd manhwa-tradutor
bash install.sh
manhwa services start
manhwa services status
manhwa doctor --input /content/capitulo.zip
manhwa translate /content/capitulo.zip --debug
manhwa translate /content/pagina.png --from en --to pt-BR --width 1440 --output /content/pagina.cbz
manhwa services stop
```

Para atualizar, pare os serviços, execute `manhwa update`, repita `bash install.sh` e inicie os serviços. No notebook, basta parar e repetir as células desde a instalação. As modificações locais podem impedir o avanço direto do Git.

## Arquivos e revisão

- `jobs/<id>/` guarda as páginas normalizadas, JSON de balões, textos, entrada e saída da tradução, capítulo com coordenadas e revisão. Use `--work-dir` com um caminho novo para salvar em armazenamento persistente.
- `output/` recebe o livro por padrão. Se houver dúvidas de OCR ou falas sem espaço ou máscara, confira `revisao.json` e o arquivo `.preview.cbz`. Código de saída 3 indica revisão pendente.
- `.services/` guarda logs de cada processo. Depois de mudar chaves, pare e reinicie os serviços.

## Componentes

| Porta local | Módulo | Operação |
|---|---|---|
| 8101 | vision | RT-DETR-v2 para balões e textos |
| 8102 | vision | PaddleOCR em CPU |
| 8103 | paint | Ideogram 4.6 NF4 com referência e composição por máscara |
| 8104 | llm | OpenRouter, `google/gemma-4-26b-a4b-it`, para verificação visual, revisão do OCR e tradução |

As APIs escutam em 127.0.0.1. Os contratos de entrada do MVP usam PNG em base64. O Core ordena as páginas, redimensiona com Lanczos, processa faixas sobrepostas e cruza traduções por ID.

## Limites atuais

O diagnóstico rápido verifica processos, presença da chave, GPU, fonte e caminho da entrada. Não valida saldo, inferência ou memória disponível. A compatibilidade das dependências e a qualidade da limpeza precisam ser verificadas no Colab. As máscaras usam polígonos de linhas do OCR, que podem incluir fundo. Confira a arte antes de distribuir o resultado. A tradução usa lotes de até 100 falas. A retomada automática, o diagnóstico completo, a segmentação YOLO complementar e o Gemma local continuam planejados.
