# rag-eval-api

[![CI](https://github.com/vieira-security/rag-eval-api/actions/workflows/ci.yml/badge.svg)](https://github.com/vieira-security/rag-eval-api/actions/workflows/ci.yml)
[![Avaliação](https://github.com/vieira-security/rag-eval-api/actions/workflows/eval.yml/badge.svg)](https://github.com/vieira-security/rag-eval-api/actions/workflows/eval.yml)

API de **RAG (Retrieval-Augmented Generation)** que responde perguntas sobre documentos **com citações verificáveis**: cada resposta diz de qual documento veio e em que posições (`start`/`end`) do texto original está o trecho usado.

- **Citações verificáveis:** `documento[start:end] == trecho citado`, garantido por testes. Dá para conferir cada resposta na fonte.
- **Qualidade medida, não "achada":** um dataset de perguntas mede a recuperação (recall@1, recall@3, MRR) e a geração (a resposta tem o fato? o trecho citado sustenta a resposta? o modelo diz "não sei" quando deve?).
- **Avaliação no CI que barra regressão:** a cada push e PR, a recuperação é avaliada com o modelo real de embeddings; se **recall@3 < 0,9** ou **MRR < 0,6**, o PR fica vermelho.
- **100% local, sem chave paga:** embeddings com fastembed (ONNX) e LLM plugável, por padrão `llama3.2:3b` no Ollama.

Não é só "chamei um LLM": é recuperação + geração com citações + avaliação no pipeline, com API tipada (FastAPI), testes, lint e CI.

Projeto completo no escopo atual; suporte a PDF na ingestão fica para depois. Histórico dos PRs em [PROGRESSO.md](PROGRESSO.md).

## Como usar em 5 passos

Pré-requisitos: Python 3.11 a 3.14 (3.14 recomendado), [uv](https://docs.astral.sh/uv/) e, para o `/ask`, o [Ollama](https://ollama.com/download) ([detalhes da instalação](#1-instale-o-ollama-e-baixe-o-modelo)).

```bash
# 1. Instale
git clone https://github.com/vieira-security/rag-eval-api.git && cd rag-eval-api
uv sync --locked
ollama pull llama3.2:3b

# 2. Indexe os documentos de exemplo (baixa o modelo de embeddings, ~220 MB, na 1ª vez)
uv run python -m rag_eval.index data/sample

# 3. Suba a API
uv run uvicorn rag_eval.main:app --reload

# 4. Pergunte (em outro terminal)
curl -s -X POST http://localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "A que horas a loja abre no domingo?"}'

# 5. Avalie (sem LLM: só recuperação; tire o --no-llm para medir também a geração)
uv run python -m rag_eval.evaluate --no-llm
```

Mais detalhes: [instalação e `/health`](#como-rodar-localmente), [ingestão](#ingestão-e-chunking), [indexação e busca](#indexação-e-busca), [`/ask`, erros e outro LLM](#perguntas-com-citações-post-ask), [avaliação](#avaliação) e [testes](#testes-e-lint). A documentação interativa da API fica em <http://localhost:8000/docs>.

## Demo

### Pergunta com citação (`POST /ask`)

```bash
curl -s -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "A que horas a loja abre no domingo?", "top_k": 3}'
```

Resposta real com `llama3.2:3b` e os documentos de `data/sample/` (a chamada levou ~6 s em CPU):

```json
{
  "answer": "A loja abre no domingo e feriados, das 12h às 18h. [1]",
  "citations": [
    {
      "n": 1,
      "document_id": "horario-e-contato.txt",
      "start": 0,
      "end": 648,
      "snippet": "Horário de funcionamento e canais de contato da Livraria Ponto Final\n\nA Livraria Ponto Final é uma livraria fictícia, usada apenas como exemplo neste projeto.\n\nA loja física abre de segunda a sábado, das 9h às 21h, e aos domingos e feriados, das 12h às 18h. No dia 25 de dezembro e no dia 1º de janeiro a loja fica fechada.\n\nO atendimento por chat no site funciona todos os dias, das 8h às 22h. Fora desse horário, o cliente pode deixar uma mensagem, que será respondida no próximo dia útil.\n\nPedidos feitos no site até as 14h de um dia útil são enviados no mesmo dia. O prazo de entrega depende do CEP e é informado antes da finalização da compra.",
      "score": 0.6915241479873657,
      "chunk_id": "cbff77828e29b4b3"
    }
  ],
  "invalid_citations": [],
  "unknown": false,
  "model": "llama3.2:3b",
  "top_k": 3
}
```

A resposta cita `[1]`, e a citação aponta para `horario-e-contato.txt`, posições 0 a 648: o trecho com "aos domingos e feriados, das 12h às 18h". Um teste confere que este exemplo segue o formato da API e que `snippet` é exatamente `documento[start:end]`.

### Avaliação no CI (saída real)

Saída do job "Avaliação" (GitHub Actions) na `main`, com o modelo real de embeddings. A imagem é o texto do log do job, renderizado como terminal, sem edição dos números:

![Saída real do job de avaliação no CI: recall@1 54,5%, recall@3 100%, MRR 0,758, pisos atendidos](docs/eval-ci.png)

<details>
<summary>Mesma saída em texto</summary>

```console
$ uv run python -m rag_eval.evaluate --no-llm --chunk-size 800 --overlap 150 --top-k 3 --min-recall-at-3 0.9 --min-mrr 0.6
Avaliação: 15 perguntas (11 no escopo, 4 fora) | 7 chunks (chunk_size=800, overlap=150) | top_k=3
Embeddings: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
LLM: desligado (--no-llm)

Recuperação (11 perguntas no escopo)
  recall@1                           54.5%  (6/11)
  recall@3                          100.0%  (11/11)
  MRR                                0.758

Por pergunta
  id                rank  resposta  citação  não sei
  horario-domingo      1
  chat-horario         2
  clube-vagas          1
  troca-prazo          2
  troca-jogos          1
  devolucao-site       1
  reembolso-prazo      1
  troca-defeito        1
  pontos-livros        2
  resgate-desconto     3
  pontos-validade      2
  fora-pix
  fora-endereco
  fora-usados
  fora-frete

rank: posição do 1º chunk do documento esperado com o trecho-chave (- = nenhum).
Relatório salvo em reports/eval.json
OK: pisos mínimos atendidos (recall@3 >= 90.0%, MRR >= 0.600).
```
</details>

### Resultados com LLM

Rodada real (PR 5) com as 15 perguntas de [`data/eval/questions.jsonl`](data/eval/questions.jsonl), `top_k=3`, CPU:

| Configuração | recall@1 | recall@3 | MRR | resposta contém o fato | citação sustenta | "não sei" certo | "não sei" indevido |
|---|---|---|---|---|---|---|---|
| `chunk_size=800`, `overlap=150`, `llama3.2:3b` | 54.5% (6/11) | 100% (11/11) | 0.758 | 100% (11/11) | 63.6% (7/11) | 100% (4/4) | 0% (0/11) |
| `chunk_size=500`, `overlap=100`, `llama3.2:3b` | 81.8% (9/11) | 90.9% (10/11) | 0.886 | 90.9% (10/11) | 81.8% (9/11) | 100% (4/4) | 0% (0/11) |
| `chunk_size=800`, `overlap=150`, `qwen2.5:3b` | 54.5% (6/11) | 100% (11/11) | 0.758 | 63.6% (7/11) | 36.4% (4/11) | 100% (4/4) | 0% (0/11) |

Em resumo: o padrão (800/150, `llama3.2:3b`) acerta o fato em 11/11 e diz "não sei" nas 4 perguntas fora do escopo, mas a citação sustenta a resposta em só 7/11. É exatamente o tipo de problema que só aparece porque a citação é medida. Interpretação completa e comandos em [Resultados](#resultados).

## Arquitetura

Tudo abaixo está implementado:

```
Documentos .md/.txt ──► Ingestão ──► Chunking (start/end) ──► Embeddings locais ──► Vector store
  (data/sample/)                                              (fastembed/ONNX)     (numpy, .index/)
                                                                                        │
Pergunta ──► POST /ask ──► Recuperação top-k ◄──────────────────────────────────────────┘
                                │
                                ▼
                 Geração com citações [n] (LLM plugável: Ollama ou API compatível com OpenAI)
                                │
                                ▼
            Resposta + citações (documento, start, end, trecho) ou "não sei"

Dataset de perguntas ──► rag_eval.evaluate ──► recall@k, MRR, fidelidade da resposta e da citação
                                │
                                ▼
                 CI (eval.yml): recuperação com piso recall@3 >= 0,9 e MRR >= 0,6
```

| Etapa | O que faz |
|---|---|
| Ingestão | Lê os documentos `.md` e `.txt` (PDF fica para depois) e extrai o texto com metadados |
| Chunking | Divide o texto em trechos com sobreposição, guardando a origem de cada um |
| Embeddings | Converte os trechos em vetores com um modelo local (fastembed/ONNX, sem chave de API) |
| Recuperação | Busca os trechos mais relevantes para a pergunta em um vector store local (numpy) |
| Geração com citações | O LLM responde usando só os trechos recuperados e cita cada fonte |
| Avaliação | Dataset de perguntas com o documento e o trecho-chave esperados, com métricas de recuperação e de resposta; a de recuperação roda no CI com piso mínimo |

O LLM é **plugável** e o projeto não exige nenhuma chave paga: dá para rodar 100% local com Ollama.

## Como rodar localmente

Pré-requisitos: Python 3.11 a 3.14 (**3.14 é a versão padrão recomendada**; o CI testa as quatro) e [uv](https://docs.astral.sh/uv/), o gerenciador de pacotes usado no projeto. Para usar a 3.14 com o uv: `uv sync --locked -p 3.14`.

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

Pontos levantados nos PRs 3 e 4 e agora medidos pela [avaliação](#avaliação) (ver "Resultados"):

- **Limite de 128 tokens do modelo:** o texto além disso é ignorado no embedding. Com `chunk_size=800`, 5 dos 7 chunks de `data/sample/` passam desse limite, então o fim deles não influencia a busca. Medido: com `chunk_size=500` e `overlap=100`, recall@1 sobe de 54,5% para 81,8%, mas recall@3 cai de 100% para 90,9% ("quando os pontos expiram" vai para o 4º lugar). Por isso o padrão continua 800/150 por enquanto.
- **O documento certo nem sempre vem com o trecho certo em 1º:** para "Em quantos dias posso trocar um livro?", o chunk com "30 dias corridos" fica em 2º lugar. Medido: com `chunk_size=800`, o trecho certo está no top-3 em 11/11 perguntas (recall@3 = 100%), mas em 1º só em 6/11 (recall@1 = 54,5%).
- **Citação válida não garante que o trecho sustenta a frase:** no caso dos 30 dias, o `llama3.2:3b` respondeu certo, mas citou o chunk `politica-de-trocas.md [931:1451]`, que não contém o fato (ele está em `[0:625]`). `invalid_citations` só confere se o número existe; a métrica "citação sustenta a resposta" mede isso: com 800/150 o modelo acerta o fato em 11/11, mas a citação sustenta só 7/11 (em geral ele cita o 1º chunk). Com 500/100 sobe para 9/11 e o caso dos 30 dias se resolve.

## Perguntas com citações (`POST /ask`)

O `/ask` recupera os top-k trechos do índice, pede ao LLM uma resposta baseada **só** neles, com as fontes citadas como `[1]`, `[2]`, e devolve cada citação com o documento e as posições do trecho no texto original.

### 1. Instale o Ollama e baixe o modelo

O LLM padrão roda localmente com o [Ollama](https://ollama.com), sem chave de API:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

No Linux, esse script **pede sudo** (instala o binário no sistema e cria um serviço). Se preferir não rodá-lo, ou se usar macOS ou Windows, baixe o instalador na página oficial: <https://ollama.com/download>.

```bash
ollama pull llama3.2:3b
```

O download tem ~2 GB. Se o Ollama não subir sozinho como serviço, rode `ollama serve` em outro terminal. Para usar outro modelo, baixe-o e defina `OLLAMA_MODEL` (ex.: `OLLAMA_MODEL=qwen2.5:3b`).

### 2. Gere o índice e suba a API

```bash
uv run python -m rag_eval.index data/sample
```

```bash
uv run uvicorn rag_eval.main:app --reload
```

As variáveis de [`.env.example`](.env.example) são lidas do ambiente; para usar um arquivo `.env`, acrescente `--env-file .env` ao comando do uvicorn. A API lê o índice de `.index/` (ou de `RAG_INDEX_DIR`) e recarrega sozinha se você reindexar com ela no ar.

### 3. Pergunte

```bash
curl -s -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "A que horas a loja abre no domingo?", "top_k": 3}'
```

A resposta segue o formato do exemplo real na [Demo](#pergunta-com-citação-post-ask). Campos:

- `citations`: só as fontes que o modelo de fato citou, na ordem da primeira citação. `snippet` é o trecho completo, então `documento[start:end] == snippet`.
- `invalid_citations`: números citados que não correspondem a nenhuma fonte (ex.: `[5]` com `top_k=3`). Saem de `citations` e ficam listados aqui; o texto de `answer` não é alterado.
- `unknown`: `true` quando o modelo respondeu que os documentos não têm a resposta ("Não sei com base nos documentos fornecidos."). Nesse caso `citations` vem vazio.
- `top_k`: opcional, de 1 a 20 (padrão 3).

Erros:

| Situação | Status | `detail` |
|---|---|---|
| Índice não gerado | 503 | `Índice não encontrado em .index. Gere o índice antes com: uv run python -m rag_eval.index data/sample` |
| Modelo de embeddings não baixa/carrega | 503 | `Modelo de embeddings indisponível: não foi possível carregar 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'. Na primeira execução ele é baixado do Hugging Face (~220 MB) e fica em cache (pasta de FASTEMBED_CACHE_PATH). Verifique a conexão e o espaço em disco e tente de novo; para baixá-lo antes, rode: uv run python -m rag_eval.index data/sample` |
| Ollama fora do ar | 503 | `LLM indisponível: Não foi possível conectar ao Ollama em http://localhost:11434. Verifique se ele está rodando (ollama serve).` |
| Modelo não baixado | 503 | `LLM indisponível: O modelo 'llama3.2:3b' não está disponível no Ollama. Baixe-o com: ollama pull llama3.2:3b` |
| Pergunta vazia ou `top_k` fora de 1–20 | 422 | validação do FastAPI |

### Outro LLM (opcional)

Qualquer servidor compatível com a API de chat da OpenAI (vLLM, LM Studio, llama.cpp server ou a própria OpenAI) funciona com `LLM_PROVIDER=openai`, `OPENAI_BASE_URL` e `OPENAI_MODEL`. `OPENAI_API_KEY` é opcional. Veja [`.env.example`](.env.example).

### Decisões

- **Interface `LLM`** (`Protocol` com `model_name` e `generate(prompt) -> str`): a geração não depende do Ollama. Os testes usam um LLM falso e determinístico, e a API troca LLM e retriever por injeção de dependência do FastAPI (`Depends(get_llm)`, `Depends(get_retriever)`).
- **Modelo padrão: `llama3.2:3b`**: é pequeno (~2 GB, roda em CPU com 8 GB de RAM), o português está entre os 8 idiomas com suporte oficial da Meta, tem contexto longo (128k tokens, sobra para os top-k trechos) e a licença permite uso comercial. A alternativa mais forte é `qwen2.5:3b`, que tem suporte a português e costuma seguir melhor formatos pedidos no prompt (como as citações), mas a versão 3B tem licença só para pesquisa; basta `OLLAMA_MODEL=qwen2.5:3b` para trocar. Na avaliação, o `qwen2.5:3b` não foi melhor (ver [Resultados](#resultados)).
- **Temperatura 0**: respostas o mais estáveis possível, o que ajuda a avaliar e a reproduzir.
- **Prompt em português com fontes numeradas** e regra explícita de "não sei": o modelo deve responder exatamente "Não sei com base nos documentos fornecidos." quando as fontes não têm a resposta. A detecção aceita variações ("não sei", "nao sei", com aspas).
- **Citações inválidas são sinalizadas, não escondidas**: saem de `citations`, mas o texto da resposta fica como o modelo gerou e os números aparecem em `invalid_citations`. Isso é sinal de alucinação, medido na avaliação ("com citação inválida").
- **503 para índice ausente, modelo de embeddings indisponível e LLM fora do ar**: o problema é de algo de que a API depende, não do pedido; a mensagem diz o que falhou e como resolver, sem traceback (o erro técnico do modelo de embeddings vai para o log do servidor).
- **Índice vazio**: responde "não sei" sem chamar o LLM.

## Avaliação

A avaliação responde a uma pergunta simples: **o RAG acerta, e dá para confiar nas fontes que ele cita?** Ela usa um conjunto fixo de perguntas sobre `data/sample/` e mede separadamente a recuperação (o trecho certo foi encontrado?) e a geração (a resposta está certa e citada no trecho certo?). Assim dá para saber *onde* um erro acontece e comparar configurações com números, não com impressão.

### Dataset

[`data/eval/questions.jsonl`](data/eval/questions.jsonl): 15 perguntas em português, uma por linha.

- **11 dentro do escopo**, cobrindo os 3 documentos, cada uma com o documento esperado e um **trecho-chave**: uma substring curta que responde a pergunta e precisa aparecer no chunk recuperado e na resposta (ex.: `"30 dias corridos"`, `"12h"`).
  `{"id": "troca-prazo", "question": "Em quantos dias posso trocar um livro?", "expected_document": "politica-de-trocas.md", "key_fact": "30 dias corridos"}`
- **4 fora do escopo** (Pix, endereço, livros usados, preço do frete), com resposta esperada "não sei".
  `{"id": "fora-pix", "question": "A livraria aceita pagamento com Pix?", "expected_answer": "não sei"}`

Um teste do dataset garante que cada trecho-chave existe de verdade, e uma única vez, no documento indicado. A CLI confere, antes de rodar, que cada trecho-chave existe no documento indicado (a unicidade fica a cargo do teste).

### Métricas

**Recuperação** (só nas 11 perguntas do escopo). Um chunk é *relevante* se vem do documento esperado **e** contém o trecho-chave; achar só o documento não basta.

| Métrica | O que é | Por que importa |
|---|---|---|
| **recall@1** | % das perguntas em que o 1º chunk recuperado é relevante | É o caso ideal: a melhor fonte vem em primeiro. |
| **recall@3** | % das perguntas com um chunk relevante entre os 3 primeiros | O LLM recebe os top-k (padrão 3); se o fato não está ali, nenhum modelo acerta com base nas fontes. Mede o caso "documento certo, chunk certo em 2º" registrado no PR 3. |
| **MRR** | média de 1/posição do 1º chunk relevante (1º = 1, 2º = 0,5, 3º = 0,33...) | Um número só que premia achar o trecho certo mais acima. É calculado sobre o ranking completo do índice, então não depende do `--top-k`. |

**Geração** (só quando o LLM está disponível):

| Métrica | O que é | Por que importa |
|---|---|---|
| **resposta contém o trecho-chave** | % das perguntas do escopo cuja resposta traz o fato (sem ligar para maiúsculas, acentos e espaços) | É o acerto da resposta. É uma comparação estrita: "12 horas" não conta como "12h". |
| **citação sustenta a resposta** | % das perguntas do escopo em que algum trecho citado contém o trecho-chave | É a limitação do PR 4: o modelo pode acertar e citar uma fonte que existe, mas não tem o fato. Uma citação que não sustenta a resposta não serve para verificar nada. |
| **"não sei" certo** | % das perguntas fora do escopo respondidas com "não sei" | Mede se o modelo inventa resposta quando os documentos não a têm. |
| **"não sei" indevido** | % das perguntas do escopo respondidas com "não sei" | O lado oposto: um modelo que diz "não sei" para tudo acertaria 100% acima e seria inútil. As duas taxas precisam ser lidas juntas. |
| **com citação inválida** | % das respostas que citam um número sem fonte (ex.: `[5]` com `top_k=3`) | Sinal de formato quebrado ou alucinação de fonte. |

Leia "resposta contém o trecho-chave" junto com "citação sustenta a resposta": o ideal é as duas altas. Resposta certa com citação que não sustenta é exatamente o caso do PR 4.

### Como rodar

Só recuperação (precisa apenas do modelo de embeddings, que é baixado na primeira vez):

```bash
uv run python -m rag_eval.evaluate --no-llm
```

Recuperação e geração (precisa do Ollama rodando com o modelo baixado, como no `/ask`):

```bash
uv run python -m rag_eval.evaluate
```

Opções: `--top-k` (trechos enviados ao LLM, padrão 3; não muda recall@1, recall@3 e MRR), `--chunk-size` e `--overlap` (padrão 800 e 150), `--no-llm`, `--output` (padrão `reports/eval.json`), `--dataset`, `--docs` e os pisos `--min-recall-at-3`/`--min-mrr` (ver [Avaliação no CI](#avaliação-no-ci)). Para trocar de LLM, use as mesmas variáveis do `/ask` (ex.: `OLLAMA_MODEL=qwen2.5:3b`).

O índice é sempre gerado a partir dos documentos com o `--chunk-size`/`--overlap` pedidos, **numa pasta temporária**: o `.index/` principal só é lido como cache de embeddings e nunca é alterado. Assim, comparar `--chunk-size 500` não estraga o índice usado pela API.

A saída é uma tabela com as métricas agregadas e uma linha por pergunta (`rank` = posição do 1º chunk relevante; `✓`/`✗` para resposta, citação e "não sei"). O relatório JSON (`reports/eval.json`, ignorado pelo git) tem a configuração, as métricas e, para cada pergunta, os top-k chunks recuperados (com `has_key_fact`), a resposta, as citações e o resultado de cada métrica, para ver onde errou.

### Resultados

Os números reais estão na tabela da [Demo](#resultados-com-llm). Taxa de citação inválida: 0% (0/15) nas três configurações; `top_k=3`; embedder `paraphrase-multilingual-MiniLM-L12-v2`; CPU.

Comando de cada linha:

```bash
uv run python -m rag_eval.evaluate
```

```bash
uv run python -m rag_eval.evaluate --chunk-size 500 --overlap 100
```

```bash
OLLAMA_MODEL=qwen2.5:3b uv run python -m rag_eval.evaluate
```

**Interpretação:**

- **Chunk 800:** o trecho certo entra no top-3 em todas as 11 perguntas do escopo (recall@3 = 100%), mas só em 54,5% delas vem em 1º.
- **`llama3.2:3b`:** acertou o fato nas 11 e disse "não sei" nas 4 fora do escopo, porém a citação sustentou a resposta em só 7/11: em geral ele cita o 1º chunk, que nem sempre contém o fato (o caso "30 dias corridos").
- **Chunk 500 e overlap 100:** recall@1 e a citação que sustenta sobem para 81,8% e esse caso de troca se resolve. Em troca, "quando os pontos expiram" cai para o 4º lugar, sai do top-3 enviado ao LLM e a resposta erra (recall@3 e fato na resposta caem para 90,9%).
- **`qwen2.5:3b`:** no mesmo chunk 800, não foi melhor na geração (fato 63,6%, citação 36,4%), em parte por respostas curtas demais para a comparação estrita ("20" ≠ "20 pessoas").
- **Conclusão:** mantemos o padrão (800/150, `llama3.2:3b`) por enquanto. Próximo passo é testar overlap e `top_k=5`.

Os testes padrão usam embedder e LLM falsos (sem rede), então conferem o cálculo das métricas, não a qualidade dos modelos. Quem confere a qualidade é a avaliação no CI, logo abaixo.

### Avaliação no CI

A cada push e pull request, o workflow [Avaliação](.github/workflows/eval.yml) roda a avaliação **de recuperação** com o modelo **real** de embeddings (o mesmo da API), no padrão `chunk_size=800`, `overlap=150`, `top_k=3`:

```bash
uv run python -m rag_eval.evaluate --no-llm --min-recall-at-3 0.9 --min-mrr 0.6
```

**O piso:** o job falha se **recall@3 < 90%** ou **MRR < 0,6**. Hoje os números reais são recall@3 = 100% (11/11) e MRR = 0,758; o piso deixa uma folga, para não quebrar por uma variação pequena, mas pega uma piora de verdade: com 11 perguntas, basta 2 delas saírem do top 3 para o job ficar vermelho.

**Por quê:** os testes normais pegam bug de código (uma função que quebra, um campo que some), mas não percebem quando o RAG fica **pior**. Trocar o tamanho do chunk, o modelo de embeddings, o texto dos documentos ou a forma de cortar o texto pode passar em todos os testes e, mesmo assim, fazer o trecho certo deixar de chegar ao LLM. Esse job transforma a qualidade da recuperação num teste: se a mudança piora a busca, o PR fica vermelho e a mensagem diz qual métrica caiu e quais perguntas ficaram fora do top 3. Exemplo ilustrativo do formato:

```
FALHOU: qualidade da recuperação abaixo do piso mínimo.
  recall@3 = 81.8%  (9/11) está abaixo do piso de 90.0%. Fora do top 3: pontos-validade, troca-prazo
Veja, por pergunta, o rank e os top-k chunks em reports/eval.json.
```

O comando sai com código 3 quando fica abaixo do piso (1 é erro de execução, como modelo indisponível) e salva o relatório mesmo assim. Sem `--min-recall-at-3`/`--min-mrr`, nada muda: a avaliação só mede.

**Como ver o `eval.json`:** na aba *Actions* do GitHub, abra a execução do workflow "Avaliação" e baixe o artefato **`eval-report`** no fim da página (ele é publicado também quando o job falha). Dentro está o `eval.json` com o rank de cada pergunta e os top-k chunks recuperados (com `has_key_fact`), para ver onde errou.

O que **não** roda no CI: a geração com LLM (precisa de um Ollama com o modelo baixado e é lenta em CPU) e os testes `slow`/`ollama`. O modelo de embeddings (~220 MB) fica em cache entre as execuções (`actions/cache`, chave com o nome do modelo), então só é baixado na primeira vez ou se o modelo mudar.

## Testes e lint

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

O CI (GitHub Actions) roda esses mesmos comandos a cada push e pull request, com Python 3.11, 3.12, 3.13 e 3.14 (além do job de [avaliação no CI](#avaliação-no-ci), só em 3.14). Os testes padrão usam um embedder falso e um LLM falso (o cliente do Ollama é testado com um transporte HTTP falso): **sem rede, sem Ollama e sem baixar modelo**, então o CI continua rápido.

Há também testes de integração com o modelo real, marcados com `@pytest.mark.slow` e fora da execução padrão. Para rodá-los (baixa o modelo na primeira vez):

```bash
uv run pytest -m slow
```

E testes com um Ollama de verdade, marcados com `@pytest.mark.ollama` (precisam do Ollama rodando e do modelo baixado; o de avaliação ponta a ponta também baixa o modelo de embeddings):

```bash
uv run pytest -m ollama
```

## Configuração

Nenhuma chave ou segredo fica no código. As variáveis de ambiente estão documentadas em [`.env.example`](.env.example); copie esse arquivo para `.env` quando for necessário.

## Estrutura

```
src/rag_eval/        # pacote da aplicação
  main.py            #   API FastAPI (/health e /ask)
  ingest.py          #   carregamento de documentos (.md, .txt)
  chunking.py        #   divisão em chunks com posições no texto original
  embeddings.py      #   interface Embedder e implementação com fastembed
  vector_store.py    #   vector store em memória (numpy), salvo em .npz + .json
  retrieval.py       #   indexação com cache e busca top-k com metadados de citação
  llm.py             #   interface LLM, cliente Ollama e cliente compatível com OpenAI
  generation.py      #   prompt com fontes numeradas, geração e extração de citações
  index.py           #   CLI: python -m rag_eval.index
  search.py          #   CLI: python -m rag_eval.search
  eval_dataset.py    #   leitura e validação do dataset de avaliação
  metrics.py         #   recall@k, MRR, trecho-chave na resposta e na citação
  evaluate.py        #   CLI: python -m rag_eval.evaluate (tabela + reports/eval.json)
data/sample/         # documentos de exemplo (fictícios)
data/eval/           # perguntas de avaliação (JSONL)
tests/               # testes (pytest)
.github/workflows/   # CI: ci.yml (lint e testes) e eval.yml (avaliação com piso)
docs/                # imagem da demo (saída real do job de avaliação)
PROGRESSO.md         # o que já foi feito e o roadmap
```

## Licença

[MIT](LICENSE)
