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

### PR 2: ingestão de documentos e chunking (em revisão)
- `src/rag_eval/ingest.py`: `load_documents(pasta)` carrega recursivamente arquivos `.md` e `.txt` (outras extensões são ignoradas) e devolve `Document(id, source_path, text)`. O `id` é o caminho relativo à pasta, com `/`, e a lista vem ordenada.
- `src/rag_eval/chunking.py`: `chunk_document` / `chunk_documents` dividem o texto em `Chunk(id, document_id, index, start, end, text)`, com tamanho máximo e sobreposição configuráveis em caracteres (padrão: 800 e 150). O corte prefere fim de parágrafo, depois de linha, de frase e, por último, espaço entre palavras.
- Invariante garantida por testes: `document.text[chunk.start:chunk.end] == chunk.text`. É a base das citações.
- `id` do chunk estável: hash do documento, da posição e do texto, igual entre execuções.
- `data/sample/`: 3 documentos curtos e fictícios (livraria "Ponto Final"), base da avaliação futura.
- Comando `uv run python -m rag_eval.ingest data/sample` imprime documentos e chunks gerados.
- Testes cobrindo carregamento, extensões ignoradas, tamanho máximo, sobreposição, posições, documento vazio, ids estáveis e um teste de propriedades com textos aleatórios (semente fixa).
- Só biblioteca padrão; nenhuma dependência nova.
- README: `uv sync --locked`, verificação com `curl`, comando de ingestão e aviso de que PDF fica para depois.

## Roadmap

| PR | Escopo | Status |
|---|---|---|
| 1 | Esqueleto: FastAPI, `/health`, testes, lint, CI | ✅ mergeado |
| 2 | Ingestão de documentos e chunking (com metadados de origem) | 🔍 em revisão |
| 3 | Embeddings e recuperação com vector store local | ⏭️ próximo |
| 4 | Geração com citações e endpoint `/ask` com LLM plugável, sem chave paga obrigatória (ex.: Ollama) | ⏳ |
| 5 | Dataset de avaliação e métricas (recuperação e qualidade da resposta) | ⏳ |
| 6 | Avaliação rodando no CI | ⏳ |
| 7 | README final com demo | ⏳ |

Pendente para depois: suporte a PDF na ingestão.

## Próximo passo

**PR 3: embeddings e recuperação com vector store local.** Gerar embeddings dos chunks com um modelo local (sem chave paga), guardar em um vector store local e implementar a busca top-k para uma pergunta. O `id` estável dos chunks permite reaproveitar embeddings já calculados. Inclui testes da recuperação sobre `data/sample/`.
