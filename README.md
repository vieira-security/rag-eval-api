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
| Embeddings | Converte os trechos em vetores com um modelo local (fastembed/ONNX, sem chave de API) |
| Recuperação | Busca os trechos mais relevantes para a pergunta em um vector store local (numpy) |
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
- Arquivos `.md`/`.txt` precisam estar em **UTF-8**. Se algum não estiver, o comando para com uma mensagem indicando o arquivo (sem traceback).

## Indexação e busca

Gera os embeddings dos chunks e salva o índice em `.index/` (pasta ignorada pelo git):

```bash
uv run python -m rag_eval.index data/sample
```

Saída esperada:

```
3 documentos, 7 chunks (chunk_size=800, overlap=150)
Modelo: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
Embeddings: 7 calculados, 0 reaproveitados do cache
Índice salvo em .index/
```

Na primeira execução o modelo (~220 MB) é baixado do Hugging Face e fica em cache no disco; não precisa de chave de API. Rodando de novo sem mudar os documentos, a linha vira `0 calculados, 7 reaproveitados do cache`: só os chunks novos ou alterados passam pelo modelo.

Depois, busque os trechos mais relevantes para uma pergunta:

```bash
uv run python -m rag_eval.search "A que horas a loja abre no domingo?"
```

Saída real com os documentos de `data/sample/`:

```
Top 3 de 7 chunks para: A que horas a loja abre no domingo?

1. score 0.6915 | horario-e-contato.txt [0:648] | chunk cbff77828e29b4b3
   Horário de funcionamento e canais de contato da Livraria Ponto Final A Livraria Ponto Final é uma livraria fictícia, usada apenas como exemplo neste projeto. A…
2. score 0.5691 | horario-e-contato.txt [501:831] | chunk 1dd616be8c104952
   feitos no site até as 14h de um dia útil são enviados no mesmo dia. O prazo de entrega depende do CEP e é informado antes da finalização da compra. O clube de…
3. score 0.2972 | politica-de-trocas.md [482:1080] | chunk 14c87bbd9a01a1e9
   se o lacre estiver intacto. Para jogos de tabuleiro, o prazo é de 15 dias e todas as peças precisam estar na caixa. ## Devolução com reembolso Compras feitas p…
```

Cada resultado mostra o score (similaridade de cosseno), o documento de origem, as posições `[start:end]` do trecho no texto original (usadas nas citações) e o id do chunk, seguidos do começo do trecho. O trecho com o horário de domingo ("das 12h às 18h") vem em 1º.

Opções: `-k` (quantidade de resultados, padrão 3) e `--index-dir` (padrão `.index`), nos dois comandos; `--chunk-size` e `--overlap` no `index`.

### Decisões

- **Interface `Embedder`** (`Protocol` com `model_name` e `embed(textos) -> matriz`): o resto do código não depende do fastembed. Os testes usam um embedder falso e determinístico, e trocar de modelo ou de provedor é uma classe nova.
- **Modelo padrão: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`** via [fastembed](https://github.com/qdrant/fastembed) (ONNX Runtime, sem torch). Entre os modelos suportados pelo fastembed, é o menor treinado com português (~50 idiomas, 384 dimensões, ~220 MB). As alternativas multilíngues são de 4 a 10 vezes maiores (`paraphrase-multilingual-mpnet-base-v2`, `multilingual-e5-large`, `jina-embeddings-v3`, `embeddinggemma-300m`) ou são embeddings estáticos de qualidade menor (`potion-multilingual-128M`). As limitações estão logo abaixo.
- **Vector store com numpy, sem Chroma/FAISS:** com poucos documentos, a busca exata (um produto matriz-vetor sobre vetores normalizados) leva milissegundos, não tem aproximação e é fácil de explicar e testar. O índice são dois arquivos legíveis: `vectors.npz` (matriz float32) e `chunks.json` (modelo usado e metadados de cada chunk). Trocaria por FAISS/hnswlib ao passar de ~100 mil chunks (quando a força bruta começa a pesar na latência) e por Chroma/Qdrant/pgvector se precisar de atualização concorrente, filtros por metadados ou de servir o índice para vários processos.
- **Cache por id de chunk:** o id é um hash do documento, da posição e do texto, então id igual significa trecho igual. Ao reindexar, vetores de ids já presentes no índice anterior são reaproveitados; chunks removidos saem do índice. O cache é descartado se o modelo mudar, e a busca recusa um índice gerado com outro modelo.

### Limitações conhecidas

Pontos que a avaliação do PR 5 deve medir antes de mudar qualquer parâmetro:

- **Limite de 128 tokens do modelo:** o texto além disso é ignorado no embedding. Com `chunk_size=800`, 5 dos 7 chunks de `data/sample/` passam desse limite, então o fim deles não influencia a busca. Um `chunk_size` em torno de 500 caberia melhor.
- **O documento certo nem sempre vem com o trecho certo em 1º:** para "Em quantos dias posso trocar um livro?", o modelo real acha o documento certo (`politica-de-trocas.md`), mas o chunk com "30 dias corridos" fica em 2º lugar. Por isso a métrica de recuperação precisa olhar o top-k (ex.: recall@3), não só o 1º resultado.

## Testes e lint

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

O CI (GitHub Actions) roda esses mesmos comandos a cada push e pull request. Os testes padrão usam um embedder falso e **não baixam modelo nenhum**, então o CI continua rápido.

Há também testes de integração com o modelo real, marcados com `@pytest.mark.slow` e fora da execução padrão. Para rodá-los (baixa o modelo na primeira vez):

```bash
uv run pytest -m slow
```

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
  embeddings.py      #   interface Embedder e implementação com fastembed
  vector_store.py    #   vector store em memória (numpy), salvo em .npz + .json
  retrieval.py       #   indexação com cache e busca top-k com metadados de citação
  index.py           #   CLI: python -m rag_eval.index
  search.py          #   CLI: python -m rag_eval.search
data/sample/         # documentos de exemplo (fictícios)
tests/               # testes (pytest)
.github/workflows/   # CI
PROGRESSO.md         # o que já foi feito e o roadmap
```

## Licença

[MIT](LICENSE)
