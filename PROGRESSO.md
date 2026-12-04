# Progresso

> Regra: este arquivo é atualizado em **todo** PR.

## Feito

### PR 1: esqueleto do projeto
- Projeto Python 3.11+ com `pyproject.toml`, gerenciado com **uv** (`uv.lock` versionado), e pacote em `src/rag_eval/`.
- App FastAPI com `GET /health` que retorna `{"status": "ok"}`.
- Testes com pytest (`TestClient`) e lint/formatação com ruff.
- CI no GitHub Actions (`.github/workflows/ci.yml`): lint e testes em push e pull request, com Python 3.11 e 3.12.
- README em português e `.env.example`, sem nenhum segredo no código.
- Observação: `opentelemetry-api` está travado em `<1.46` por uma incompatibilidade upstream com o FastAPI 0.165. Remover a trava quando houver correção.

## Roadmap

| PR | Escopo | Status |
|---|---|---|
| 1 | Esqueleto: FastAPI, `/health`, testes, lint, CI | ✅ feito |
| 2 | Ingestão de documentos e chunking (com metadados de origem) | ⏭️ próximo |
| 3 | Embeddings e recuperação com vector store local | ⏳ |
| 4 | Geração com citações e endpoint `/ask` com LLM plugável, sem chave paga obrigatória (ex.: Ollama) | ⏳ |
| 5 | Dataset de avaliação e métricas (recuperação e qualidade da resposta) | ⏳ |
| 6 | Avaliação rodando no CI | ⏳ |
| 7 | README final com demo | ⏳ |

## Próximo passo

**PR 2: ingestão e chunking.** Carregar documentos `.md` e `.txt` de uma pasta, dividir o texto em chunks com tamanho e sobreposição configuráveis, e guardar em cada chunk o documento de origem e a posição, que serão a base das citações. Inclui testes unitários do chunking.
