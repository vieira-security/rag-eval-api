# Progresso

> Regra: este arquivo é atualizado em **todo** PR.

## Feito

### PR 1: esqueleto do projeto (mergeado)
- Projeto Python 3.11+ com `pyproject.toml`, gerenciado com **uv** (`uv.lock` versionado), e pacote em `src/rag_eval/`.
- App FastAPI com `GET /health` que retorna `{"status": "ok"}`.
- Testes com pytest (`TestClient`) e lint/formatação com ruff.
- CI no GitHub Actions (`.github/workflows/ci.yml`): lint e testes em push e pull request, com Python 3.11 e 3.12.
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

### PR 3: embeddings e recuperação com vector store local (em revisão)
- `src/rag_eval/embeddings.py`: interface `Embedder` (`Protocol` com `model_name` e `embed(textos) -> matriz float32`) e `FastEmbedEmbedder`, local, sem torch e sem chave de API, com o modelo `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (multilíngue com português, 384 dimensões, ~220 MB). Carregamento preguiçoso: importar o pacote não carrega o ONNX Runtime.
- `src/rag_eval/vector_store.py`: `VectorStore` em memória com numpy. Vetores normalizados, similaridade de cosseno por produto escalar, busca exata top-k com desempate estável. Salva/carrega em `.index/vectors.npz` + `.index/chunks.json` (modelo, versão do formato e metadados dos chunks). `.index/` está no `.gitignore`.
- `src/rag_eval/retrieval.py`: `build_index` com **cache por id de chunk** (só chunks novos ou alterados passam pelo modelo; cache descartado se o modelo mudar) e `Retriever.search(pergunta, k)`, que devolve `SearchResult(chunk_id, document_id, start, end, score, text)`, pronto para citação.
- CLIs: `uv run python -m rag_eval.index data/sample` e `uv run python -m rag_eval.search "pergunta"` (com `-k` e `--index-dir`). Erros (pasta inexistente, arquivo fora de UTF-8, índice ausente, índice de outro modelo) aparecem como mensagem, sem traceback.
- Testes com um embedder falso e determinístico (bag of words com hashing), sem baixar modelo: ordenação por similaridade, top-k, salvar/carregar dá o mesmo resultado, cache, índice vazio, metadados de citação e CLIs. Testes com o modelo real marcados com `@pytest.mark.slow` e fora do CI (`uv run pytest -m slow`).
- Correções do PR 2: o teste da CLI de ingestão confere a saída exata documentada no README, e um arquivo fora de UTF-8 gera `DocumentEncodingError` com mensagem amigável na CLI.
- Dependências novas: `fastembed` e `numpy`. Nenhum segredo no código.
- Pendente: o exemplo de saída real do `rag_eval.search` no README (o modelo não pôde ser baixado no ambiente em que o PR foi escrito; o formato está documentado) e rodar `uv run pytest -m slow` com o modelo real.

## Roadmap

| PR | Escopo | Status |
|---|---|---|
| 1 | Esqueleto: FastAPI, `/health`, testes, lint, CI | ✅ mergeado |
| 2 | Ingestão de documentos e chunking (com metadados de origem) | ✅ mergeado |
| 3 | Embeddings e recuperação com vector store local | 🔍 em revisão |
| 4 | Geração com citações e endpoint `/ask` com LLM plugável, sem chave paga obrigatória (ex.: Ollama) | ⏭️ próximo |
| 5 | Dataset de avaliação e métricas (recuperação e qualidade da resposta) | ⏳ |
| 6 | Avaliação rodando no CI | ⏳ |
| 7 | README final com demo | ⏳ |

Pendente para depois: suporte a PDF na ingestão.

## Próximo passo

**PR 4: geração com citações e endpoint `/ask`.** Uma interface de LLM plugável com implementação padrão via **Ollama** (local, sem chave paga obrigatória). O `/ask` recebe a pergunta, usa o `Retriever` do PR 3 para buscar os top-k trechos, monta o prompt pedindo que o modelo responda só com base neles e devolve a resposta com as citações (documento e posições `start`/`end` de cada trecho usado). Testes com um LLM falso, sem depender do Ollama no CI.
