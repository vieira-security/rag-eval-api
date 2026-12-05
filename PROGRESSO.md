# Progresso

> Regra: este arquivo é atualizado em **todo** PR.

## Feito

### PR 1: esqueleto do projeto (mergeado)
- Projeto Python 3.11+ com `pyproject.toml`, gerenciado com **uv** (`uv.lock` versionado), e pacote em `src/rag_eval/`.
- App FastAPI com `GET /health` que retorna `{"status": "ok"}`.
- Testes com pytest (`TestClient`) e lint/formatação com ruff.
- CI no GitHub Actions (`.github/workflows/ci.yml`): lint e testes em push e pull request, com Python 3.11 e 3.12 (no PR 6: 3.11 a 3.14).
- README em português e `.env.example`, sem nenhum segredo no código.
- Observação: `opentelemetry-api` está travado em `<1.46` por uma incompatibilidade upstream com o FastAPI 0.165. Remover a trava quando houver correção.

### PR 2: ingestão de documentos e chunking (mergeado)
- `src/rag_eval/ingest.py`: `load_documents(pasta)` carrega recursivamente arquivos `.md` e `.txt` (outras extensões são ignoradas) e devolve `Document(id, source_path, text)`. O `id` é o caminho relativo à pasta, com `/`, e a lista vem ordenada.
- `src/rag_eval/chunking.py`: `chunk_document` / `chunk_documents` dividem o texto em `Chunk(id, document_id, index, start, end, text)`, com tamanho máximo e sobreposição configuráveis em caracteres (padrão: 800 e 150). O corte prefere fim de parágrafo, depois de linha, de frase e, por último, espaço entre palavras.
- Invariante garantida por testes: `document.text[chunk.start:chunk.end] == chunk.text`. É a base das citações.
- `id` do chunk estável: hash do documento, da posição e do texto, igual entre execuções.
- `data/sample/`: 3 documentos curtos e fictícios (livraria "Ponto Final"), base da avaliação futura.
- Comando `uv run python -m rag_eval.ingest data/sample` imprime documentos e chunks gerados.
- Testes cobrindo carregamento, extensões ignoradas, tamanho máximo, sobreposição, posições, documento vazio, ids estáveis e um teste de propriedades com textos aleatórios (semente fixa).
- Só biblioteca padrão; nenhuma dependência nova.
- README: `uv sync --locked`, verificação com `curl`, comando de ingestão e aviso de que PDF fica para depois.

### PR 3: embeddings e recuperação com vector store local (mergeado)
- `src/rag_eval/embeddings.py`: interface `Embedder` (`Protocol` com `model_name` e `embed(textos) -> matriz float32`) e `FastEmbedEmbedder`, local, sem torch e sem chave de API, com o modelo `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (multilíngue com português, 384 dimensões, ~220 MB). Carregamento preguiçoso: importar o pacote não carrega o ONNX Runtime.
- `src/rag_eval/vector_store.py`: `VectorStore` em memória com numpy. Vetores normalizados, similaridade de cosseno por produto escalar, busca exata top-k com desempate estável. Salva/carrega em `.index/vectors.npz` + `.index/chunks.json` (modelo, versão do formato e metadados dos chunks). `.index/` está no `.gitignore`.
- `src/rag_eval/retrieval.py`: `build_index` com **cache por id de chunk** (só chunks novos ou alterados passam pelo modelo; cache descartado se o modelo mudar) e `Retriever.search(pergunta, k)`, que devolve `SearchResult(chunk_id, document_id, start, end, score, text)`, pronto para citação.
- CLIs: `uv run python -m rag_eval.index data/sample` e `uv run python -m rag_eval.search "pergunta"` (com `-k` e `--index-dir`). Erros (pasta inexistente, arquivo fora de UTF-8, índice ausente, índice de outro modelo) aparecem como mensagem, sem traceback.
- Testes com um embedder falso e determinístico (bag of words com hashing), sem baixar modelo: ordenação por similaridade, top-k, salvar/carregar dá o mesmo resultado, cache, índice vazio, metadados de citação e CLIs. Testes com o modelo real marcados com `@pytest.mark.slow` e fora do CI (`uv run pytest -m slow`).
- Correções do PR 2: o teste da CLI de ingestão confere a saída exata documentada no README, e um arquivo fora de UTF-8 gera `DocumentEncodingError` com mensagem amigável na CLI.
- Dependências novas: `fastembed` e `numpy`. Nenhum segredo no código.
- Validado com o modelo real fora do sandbox: `index` calcula 7 embeddings e, na 2ª rodada, reaproveita os 7 do cache; `uv run pytest -m slow` passa. A saída real do `rag_eval.search` ("A que horas a loja abre no domingo?") está colada no README.
- Testes `slow` conferem, além do documento, o fato-chave no texto do 1º resultado ("12h" para o horário de domingo, "reembolso" para devolução), e que o chunk com "30 dias corridos" aparece no top 3.
- Limitações registradas no README, para o PR 5 medir:
  - o modelo lê no máximo 128 tokens, e 5 dos 7 chunks de exemplo passam disso (com `chunk_size=800`); um `chunk_size` em torno de 500 caberia melhor;
  - para "Em quantos dias posso trocar um livro?", o documento certo vem em 1º, mas o chunk com "30 dias corridos" fica em 2º; a métrica de recuperação precisa olhar o top-k (ex.: recall@3), não só o 1º resultado.
  - (PR 4) citação válida não garante suporte: na mesma pergunta, o `llama3.2:3b` respondeu "30 dias corridos" citando `[931:1451]`, trecho que não contém o fato; é preciso medir se o trecho citado sustenta a resposta, não só se o número existe.

### PR 4: geração com citações e endpoint `/ask` (mergeado)
- `src/rag_eval/llm.py`: interface `LLM` (`Protocol` com `model_name` e `generate(prompt) -> str`) e erro `LLMUnavailableError` com mensagem amigável. Implementação padrão `OllamaLLM` (httpx, `POST /api/generate`, sem streaming, temperatura 0) e opcional `OpenAICompatibleLLM` (`/chat/completions`, chave opcional). `llm_from_env()` escolhe pelo ambiente (`LLM_PROVIDER`, `OLLAMA_*`, `OPENAI_*`, `LLM_TIMEOUT_SECONDS`).
- Modelo padrão: `llama3.2:3b` (~2 GB, português com suporte oficial, licença que permite uso comercial); `qwen2.5:3b` documentado como alternativa. Justificativa no README.
- `src/rag_eval/generation.py`: prompt em português com as fontes numeradas `[1]..[k]`, que manda usar só as fontes, citar como `[n]` e responder exatamente "Não sei com base nos documentos fornecidos." quando faltar a resposta. `extract_citations` mapeia `[n]` (também `[1, 2]`) para o chunk (documento, `start`, `end`, trecho, score); números sem fonte vão para `invalid_citations`. Resposta "não sei" sai com `unknown=true` e sem citações; índice vazio responde "não sei" sem chamar o LLM.
- `POST /ask` (`{question, top_k?}` → `{answer, citations[{n, document_id, start, end, snippet, score, chunk_id}], invalid_citations, unknown, model, top_k}`). Índice ausente e LLM fora do ar viram 503 com mensagem que diz como resolver, sem traceback. LLM e retriever entram por `Depends` e são trocados nos testes com `app.dependency_overrides`. O índice é recarregado se for regerado com a API no ar.
- Testes sem rede: LLM falso e embedder falso (prompt numerado, extração, citação inválida, "não sei", índice vazio, `/ask` feliz, índice ausente, LLM fora do ar, validação) e cliente Ollama/OpenAI com `httpx.MockTransport` (payload, offline, timeout, modelo ausente, respostas inválidas). Teste real com Ollama marcado `@pytest.mark.ollama`, fora do CI (`uv run pytest -m ollama`).
- `httpx` passou de dependência de desenvolvimento para dependência da aplicação. `.env.example` com placeholders. Nenhum segredo no código.
- Falha ao baixar/carregar o modelo de embeddings durante o `/ask` também vira 503 com mensagem amigável (o que falhou e como resolver); o erro técnico vai só para o log do servidor. `Retriever.search` envolve falhas do embedder em `EmbeddingError`. Teste com um embedder falso que levanta erro.
- Validado com Ollama real (`llama3.2:3b`) fora do sandbox: CI verde, `pytest -m slow` e `pytest -m ollama` passam, `/ask` e a resposta "não sei" funcionando. A resposta real do `curl` para "A que horas a loja abre no domingo?" está no README (~6 s em CPU), e um teste confere que o exemplo segue o formato da API e que `snippet == documento[start:end]`.
- README: aviso de que o `curl | sh` do Ollama no Linux pede sudo, com a página oficial de download como alternativa.
- Limitação registrada para o PR 5 medir: em "Em quantos dias posso trocar um livro?", o modelo respondeu certo (30 dias corridos), mas citou o chunk `politica-de-trocas.md [931:1451]`, que não contém o fato (ele está em `[0:625]`). `invalid_citations` só confere se o número existe, não se o trecho sustenta a frase.

### PR 5: dataset de avaliação e métricas (mergeado)
- `data/eval/questions.jsonl`: 15 perguntas em português sobre `data/sample/`. 11 dentro do escopo (3 a 5 por documento), cada uma com `id`, `question`, `expected_document` e `key_fact` (substring que precisa estar no chunk certo e na resposta, ex.: "30 dias corridos", "12h"); 4 fora do escopo (Pix, endereço, livros usados, preço do frete) com `expected_answer: "não sei"`.
- `src/rag_eval/eval_dataset.py`: leitura do JSONL com validação (campos exatos, textos não vazios, ids únicos, linha do erro na mensagem) e `validate_against_documents`. Teste garante que cada trecho-chave existe, e uma única vez, no documento indicado; a CLI também confere antes de rodar.
- `src/rag_eval/metrics.py` (funções puras): `first_relevant_rank` (chunk relevante = documento esperado **e** trecho-chave), `recall_at_k`, `mean_reciprocal_rank`, `answer_contains_fact`, `citation_supports_answer` (algum trecho citado contém o trecho-chave; mede a limitação do PR 4) e `rate`. Comparação de texto sem maiúsculas, acentos e espaços repetidos (`normalize_text`, agora público em `generation.py`).
- `src/rag_eval/evaluate.py`: `uv run python -m rag_eval.evaluate` com `--top-k`, `--chunk-size`, `--overlap`, `--no-llm`, `--output`, `--dataset`, `--docs` e `--index-dir`. Imprime tabela (métricas + linha por pergunta) e salva `reports/eval.json` (configuração, métricas agregadas e, por pergunta, rank, top-k chunks com `has_key_fact`, resposta, citações e resultado de cada métrica). `reports/` no `.gitignore`.
  - Métricas: recall@1, recall@3 e MRR (sobre o ranking completo, independente do `--top-k`); resposta contém o trecho-chave, citação sustenta a resposta, "não sei" certo (fora do escopo), "não sei" indevido (no escopo) e taxa de citação inválida. A geração usa o mesmo `answer_question` do `/ask`.
  - O índice é sempre gerado numa pasta temporária com o `--chunk-size`/`--overlap` pedidos; o `.index/` só é lido como cache e nunca é alterado (testado comparando os bytes).
  - LLM fora do ar, modelo de embeddings indisponível e dataset inconsistente viram mensagem sem traceback (o do LLM sugere `--no-llm`).
- Testes sem rede (embedder falso, LLM falso e um "LLM oráculo" que responde o trecho-chave citando a fonte que o contém): recall@k e MRR com casos conhecidos, citação que sustenta vs. não sustenta (o caso `[931:1451]` do PR 4), "não sei" certo vs. indevido, `--no-llm`, `--top-k`, `--chunk-size` sem mexer no `.index/`, formato do relatório e erros. Testes reais em `tests/test_eval_integration.py`, marcados `slow` (só recuperação) e `ollama` (ponta a ponta, também com o modelo real de embeddings), fora do CI.
- README: seção "Avaliação" (o que cada métrica mede e por que importa, como rodar), resultados reais com interpretação e "Limitações conhecidas" atualizadas com os números medidos. A CLI confere que cada trecho-chave existe no documento; a unicidade é garantida pelo teste do dataset.
- Validado fora do sandbox: CI verde (131 testes), `pytest -m slow` (5 passed), `pytest -m ollama` (3 passed) e `.index/` intacto depois do `--chunk-size`.
- Resultados reais (`top_k=3`, embedder `paraphrase-multilingual-MiniLM-L12-v2`, CPU; citação inválida 0% (0/15) nas três):

  | Configuração | recall@1 | recall@3 | MRR | resposta contém o fato | citação sustenta | "não sei" certo | "não sei" indevido |
  |---|---|---|---|---|---|---|---|
  | `chunk_size=800`, `overlap=150`, `llama3.2:3b` | 54.5% (6/11) | 100% (11/11) | 0.758 | 100% (11/11) | 63.6% (7/11) | 100% (4/4) | 0% (0/11) |
  | `chunk_size=500`, `overlap=100`, `llama3.2:3b` | 81.8% (9/11) | 90.9% (10/11) | 0.886 | 90.9% (10/11) | 81.8% (9/11) | 100% (4/4) | 0% (0/11) |
  | `chunk_size=800`, `overlap=150`, `qwen2.5:3b` | 54.5% (6/11) | 100% (11/11) | 0.758 | 63.6% (7/11) | 36.4% (4/11) | 100% (4/4) | 0% (0/11) |

  - Chunk 800: o trecho certo sempre entra no top-3, mas só vem em 1º em 54,5%. O `llama3.2:3b` acerta o fato em 11/11, mas a citação sustenta só 7/11 (costuma citar o 1º chunk; caso "30 dias corridos").
  - Chunk 500/100: recall@1 e citação que sustenta sobem para 81,8% e o caso dos 30 dias se resolve; em troca, "quando os pontos expiram" cai para o 4º lugar, sai do top-3 e a resposta erra (recall@3 e fato caem para 90,9%).
  - `qwen2.5:3b` não foi melhor na geração (fato 63,6%, citação 36,4%), em parte por respostas curtas demais para a comparação estrita ("20" ≠ "20 pessoas").
  - Decisão: manter o padrão 800/150 com `llama3.2:3b` por enquanto. Testar overlap e `top_k=5` depois.
- Nenhuma dependência nova (`uv.lock` inalterado). Nenhum segredo no código.

### PR 6: avaliação de recuperação no CI (mergeado)
- Novo workflow `.github/workflows/eval.yml` ("Avaliação"), em push e pull request, só em Python 3.14: `uv sync --locked` e `uv run python -m rag_eval.evaluate --no-llm --chunk-size 800 --overlap 150 --top-k 3 --min-recall-at-3 0.9 --min-mrr 0.6` com o modelo **real** de embeddings.
  - Cache do modelo com `actions/cache`: `FASTEMBED_CACHE_PATH` aponta para `.cache/fastembed` (já no `.gitignore`) e a chave é fixa, `fastembed-<nome do modelo>-v1`. O download (~220 MB) só acontece na 1ª execução ou se o modelo mudar.
  - `reports/eval.json` publicado como artefato `eval-report` com `if: always()`, também quando o job falha.
- Piso mínimo implementado em Python, no próprio `rag_eval.evaluate`: flags `--min-recall-at-3` e `--min-mrr` (número de 0 a 1, piso inclusivo) e função pura `check_floors(report, ...)`. Abaixo do piso: relatório salvo mesmo assim, mensagem em stderr com a métrica, o valor, o piso e as perguntas fora do top 3, e **código de saída 3** (1 continua sendo erro de execução). Sem as flags, nada muda.
- Piso escolhido a partir dos números reais do PR 5 (800/150: recall@3 = 100%, MRR = 0.758) com folga: recall@3 >= 0.9 e MRR >= 0.6. Com 11 perguntas, uma pergunta fora do top 3 (90,9%) ainda passa; duas (81,8%) reprovam. A configuração 500/100 (recall@3 90,9%, MRR 0.886) também passaria.
- Matriz do job de lint/testes: Python 3.11, 3.12, 3.13 e 3.14, com `fail-fast: false`. Nenhuma versão quebrou por dependência: `onnxruntime` 1.32.0 (do `uv.lock`) tem wheels para cp311 a cp314; `uv sync --locked` e `pytest` passaram localmente em 3.11, 3.13 e 3.14. README indica 3.14 como versão padrão recomendada.
- Geração com LLM e testes `slow`/`ollama` continuam fora do CI.
- Testes sem rede (embedder falso): `check_floors` passa acima e exatamente no piso, reprova cada métrica com a mensagem exata (listando as perguntas fora do top 3) e só confere o piso pedido; CLI passa com os pisos no valor medido, reprova com código 3, mensagem e relatório salvo, e recusa piso inválido (`1.5`, `-0.1`, texto).
- README: subseção "Avaliação no CI" (o que roda, o piso e por quê, como baixar o `eval.json`), badge do workflow "Avaliação" e versões de Python.
- Validação com o modelo real: o download do Hugging Face é bloqueado no sandbox de desenvolvimento, então a conferência foi feita pelo próprio job "Avaliação" no PR: recall@1 54,5% (6/11), recall@3 100% (11/11), MRR 0.758 (os mesmos números do PR 5), "OK: pisos mínimos atendidos", artefato `eval-report` publicado e cache do modelo salvo. Os 4 jobs de lint/testes (3.11 a 3.14) passaram.
- Nenhuma dependência nova (`uv.lock` inalterado). Nenhum segredo no código.

### PR 7: README final com demo (em revisão)
- README reorganizado para quem chega pela primeira vez (ex.: recrutador): o caminho feliz vem na frente e os detalhes técnicos continuam mais abaixo, ligados a partir do topo.
  - Topo: título e os dois badges (`ci.yml` e `eval.yml`), seguidos de "o que é e por que importa" em poucas linhas: citações verificáveis (documento + `start`/`end`), qualidade medida (recall@k, MRR, fidelidade da resposta e da citação) e avaliação no CI que barra regressão (recall@3 >= 0,9 e MRR >= 0,6). Saiu a linha "Status: em construção".
  - "Como usar em 5 passos": um bloco só com instalar, indexar, subir a API, perguntar e avaliar, com links para as seções de detalhe (Ollama, flags, erros, outro LLM).
  - "Demo" (antes "🚧 Em breve"): o exemplo real de `POST /ask` com `llama3.2:3b` ("A que horas a loja abre no domingo?", cita `[1]`, `horario-e-contato.txt` 0–648), movido para cá; a tabela de avaliação com os números reais do PR 5 (sem nova rodada do LLM); e uma prova visual.
  - Prova visual: `docs/eval-ci.png` (~280 KB), o texto do log real do job "Avaliação" na `main` (run do merge `cbb2bf6`) renderizado como terminal com Playwright, sem editar números (recall@1 54,5%, recall@3 100%, MRR 0.758, "OK: pisos mínimos atendidos"). A mesma saída está em texto num bloco `console` logo abaixo. Não é um print de tela de uma sessão nem um GIF: o modelo de embeddings não baixa no sandbox de desenvolvimento, então a fonte é o log do CI.
  - "Arquitetura planejada" virou "Arquitetura", com o diagrama ASCII do que existe (ingestão → chunking → embeddings locais → vector store → `/ask` → geração com citações; dataset → `rag_eval.evaluate` → CI com piso).
  - Limpeza: a tabela de resultados aparece uma vez (na Demo; a seção "Resultados" mantém comandos e interpretação), e frases que ainda falavam do PR 5 no futuro foram atualizadas. Erros do `/ask`, decisões, limitações, como rodar a avaliação com/sem LLM e a subseção "Avaliação no CI" (piso, porquê, artefato `eval.json`) foram mantidos.
- Os testes que leem o README (saída do `ingest`, do `index` e o JSON do `/ask`) continuam passando sem mudança.
- Só documentação: nenhuma mudança de código, métricas, pisos, workflows ou dependências (`uv.lock` inalterado). Nenhum segredo.

## Roadmap

| PR | Escopo | Status |
|---|---|---|
| 1 | Esqueleto: FastAPI, `/health`, testes, lint, CI | ✅ mergeado |
| 2 | Ingestão de documentos e chunking (com metadados de origem) | ✅ mergeado |
| 3 | Embeddings e recuperação com vector store local | ✅ mergeado |
| 4 | Geração com citações e endpoint `/ask` com LLM plugável, sem chave paga obrigatória (ex.: Ollama) | ✅ mergeado |
| 5 | Dataset de avaliação e métricas (recuperação e qualidade da resposta) | ✅ mergeado |
| 6 | Avaliação rodando no CI (recuperação, com piso mínimo) | ✅ mergeado |
| 7 | README final com demo | 🔍 em revisão |

## Próximo passo

O roadmap de 7 PRs termina no PR 7. Pendências conhecidas, sem PR planejado:
- Suporte a PDF na ingestão (hoje só `.md` e `.txt`).
- Testar outros `overlap` e `top_k=5` com a avaliação (agora com piso no CI) antes de mudar o padrão 800/150 com `top_k=3`.
