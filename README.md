# rag-eval-api

[![CI](https://github.com/vieira-security/rag-eval-api/actions/workflows/ci.yml/badge.svg)](https://github.com/vieira-security/rag-eval-api/actions/workflows/ci.yml)

API de **RAG (Retrieval-Augmented Generation)** que responde perguntas sobre documentos **com citações das fontes**, acompanhada de uma **suíte de avaliação automática** que mede a qualidade das respostas.

> Status: em construção, em PRs pequenos. Veja o andamento em [PROGRESSO.md](PROGRESSO.md).

## Por que importa

Colocar um LLM para "conversar com documentos" é fácil. O difícil, e o que as empresas pedem, é:

- **Confiabilidade:** cada resposta cita o trecho de onde veio, então dá para verificar.
- **Medição:** uma suíte de avaliação mostra se a resposta está correta, fiel ao contexto e bem fundamentada, e se a recuperação trouxe os trechos certos.
- **Engenharia de verdade:** API tipada, testes, lint e CI; a avaliação roda no pipeline e barra regressões de qualidade.

## Arquitetura planejada

```
Documentos ──► Ingestão ──► Chunking ──► Embeddings ──► Vector store local
                                                             │
Pergunta ──► /ask ──► Recuperação (top-k) ◄──────────────────┘
                          │
                          ▼
              Geração com citações (LLM plugável, ex.: Ollama)
                          │
                          ▼
               Resposta + fontes citadas
                          │
                          ▼
      Avaliação: dataset de perguntas + métricas (no CI)
```

| Etapa | O que faz |
|---|---|
| Ingestão | Lê os documentos `.md` e `.txt` (PDF fica para depois) e extrai o texto com metadados |
| Chunking | Divide o texto em trechos com sobreposição, guardando a origem de cada um |
| Embeddings | Converte os trechos em vetores com um modelo local |
| Recuperação | Busca os trechos mais relevantes para a pergunta em um vector store local |
| Geração com citações | O LLM responde usando só os trechos recuperados e cita cada fonte |
| Avaliação | Dataset de perguntas e respostas de referência, com métricas de recuperação e de resposta |

O LLM será **plugável** e o projeto não exigirá nenhuma chave paga: dá para rodar 100% local com Ollama.

## Como rodar localmente

Pré-requisitos: Python 3.11+ e [uv](https://docs.astral.sh/uv/), o gerenciador de pacotes usado no projeto.

```bash
git clone https://github.com/vieira-security/rag-eval-api.git
cd rag-eval-api
uv sync --locked
uv run uvicorn rag_eval.main:app --reload
```

Em outro terminal, verifique se a API está no ar:

```bash
curl http://localhost:8000/health
```

A resposta esperada é `{"status":"ok"}`. A documentação interativa fica em <http://localhost:8000/docs>.

<details>
<summary>Sem uv (pip)</summary>

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e . pytest httpx ruff
uvicorn rag_eval.main:app --reload
```
</details>

## Ingestão e chunking

Carrega os documentos de uma pasta, divide em chunks e mostra um resumo:

```bash
uv run python -m rag_eval.ingest data/sample
```

Saída esperada:

```
  horario-e-contato.txt: 832 caracteres, 2 chunks
  politica-de-trocas.md: 1452 caracteres, 3 chunks
  programa-de-fidelidade.md: 1108 caracteres, 2 chunks
3 documentos, 7 chunks (chunk_size=800, overlap=150)
```

O tamanho do chunk e a sobreposição (em caracteres) podem ser ajustados com `--chunk-size` e `--overlap`.

- Formatos suportados por enquanto: **apenas `.md` e `.txt`**. Outros arquivos da pasta são ignorados. Suporte a PDF fica para um PR futuro.
- Cada chunk guarda o documento de origem e as posições inicial e final no texto original, que serão usadas nas citações.
- Os documentos em [`data/sample/`](data/sample/) são de uma livraria fictícia e servirão de base para a avaliação.

## Testes e lint

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

O CI (GitHub Actions) roda esses mesmos comandos a cada push e pull request.

## Configuração

Nenhuma chave ou segredo fica no código. As variáveis de ambiente estão documentadas em [`.env.example`](.env.example); copie esse arquivo para `.env` quando for necessário.

## Demo

🚧 **Em breve:** exemplo de pergunta, resposta com citações e relatório de avaliação.

## Estrutura

```
src/rag_eval/        # pacote da aplicação
  main.py            #   API FastAPI
  ingest.py          #   carregamento de documentos (.md, .txt)
  chunking.py        #   divisão em chunks com posições no texto original
data/sample/         # documentos de exemplo (fictícios)
tests/               # testes (pytest)
.github/workflows/   # CI
PROGRESSO.md         # o que já foi feito e o roadmap
```

## Licença

[MIT](LICENSE)
