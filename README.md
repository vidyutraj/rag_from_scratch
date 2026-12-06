# RAG From Scratch

**Ask questions about your own notes. Get answers grounded in them, with the source cited.**
No LangChain, no vector DB: every piece written by hand.

<p align="center">
  <img src="assets/vector-space.svg" alt="Toy 2-D vector space: a question vector points toward three cricket chunks, which rank highest by cosine similarity" width="680">
</p>

> **meaning → geometry → nearest neighbor.** Text that means similar things lands as nearby arrows. Finding relevant notes becomes measuring angles.

---

## The pipeline

```mermaid
flowchart LR
  subgraph IDX["Indexing · once, when docs change"]
    direction LR
    D["docs/*.txt"] -->|chunk.py| C["18 chunks<br/>text + source"]
    C -->|embed.py| E["18 × 1,536-d<br/>vectors"]
    E --> J[("saved_embeddings.json")]
  end
  subgraph QRY["Query · every question"]
    direction LR
    Q["question"] -->|embed| QV["question<br/>vector"]
    QV -->|"cosine vs all 18"| T["top 3<br/>chunks"]
    T -->|"+ rules + question"| P["prompt"]
    P -->|LLM| A["answer<br/>+ (source)"]
  end
  J -.-> T
```

Click a step to expand it:

<details>
<summary><b>1 · Chunk</b> &nbsp;<code>chunk.py</code> &nbsp;docs → 18 × {text, source}</summary>

<br>

| In | Out |
|---|---|
| 5 `.txt` files | 18 dicts: `{"text": title + "\n" + paragraph, "source": "cricket.txt"}` |

Split on blank lines, one paragraph per chunk, and put the file's title on top of every chunk.

| ➕ | ➖ |
|---|---|
| Each chunk is about one idea *and* knows its topic | Shared title pulls same-file chunks closer together |

</details>

<details>
<summary><b>2 · Embed</b> &nbsp;<code>embed.py</code> &nbsp;chunks → 1,536-d vectors</summary>

<br>

| In | Out |
|---|---|
| 18 texts, **one batched API call** | `chunk["embedding"]` = 1,536 floats |

Model: `text-embedding-3-small`.

| ➕ | ➖ |
|---|---|
| Strong vectors, nothing to download | Needs a key and internet, costs a little, notes leave the machine |

</details>

<details>
<summary><b>3 · Store</b> &nbsp;<code>saved_embeddings.json</code> &nbsp;index once, query many</summary>

<br>

Indexing is the slow, paid part, so it runs once. Each question loads the saved file and only embeds the question.

| ➕ | ➖ |
|---|---|
| Zero infrastructure; 18 vectors scan in microseconds | Whole-file rewrites, no ANN index for scale |

</details>

<details>
<summary><b>4 · Retrieve</b> &nbsp;<code>query.py</code> &nbsp;cosine vs every chunk → top 3</summary>

<br>

```
cos θ = (a · b) / (|a| · |b|)        1 = same direction · 0 = unrelated · −1 = opposite
```

The question is embedded with the **same model** (different models live in different spaces). It's scored against all 18 chunks, and the top 3 are kept.

| ➕ | ➖ |
|---|---|
| k = 3: one ranking miss doesn't lose the answer | Fixed k always returns 3, even when nothing is relevant |

</details>

<details>
<summary><b>5 · Augment + Generate</b> &nbsp;<code>query.py</code> &nbsp;rules + notes + question → LLM</summary>

<br>

```
┌ RULES ─────────────────────────────────────────────────────┐
│ Answer ONLY from the notes. Cite (source: file.txt).       │
│ If the notes don't contain it → "I don't know based on     │
│ your notes."  No outside knowledge. No guessing.           │
├ NOTES ─────────────────────────────────────────────────────┤
│ (source: cricket.txt)  Cricket ↵ <paragraph>               │
│ (source: cricket.txt)  Cricket ↵ <paragraph>               │
│ (source: cricket.txt)  Cricket ↵ <paragraph>               │
├ QUESTION ──────────────────────────────────────────────────┤
│ What sport do I play?                                      │
└────────────────────────────────────────────────────────────┘
```

Each chunk is labeled with its source *inside* the prompt, because the model can only cite a file it can see.

</details>

---

## Grounding test

| Question | In my notes? | Answer |
|---|:---:|---|
| What sport do I play? | ✅ | `You play cricket. (source: cricket.txt)` |
| Who won the 2011 Cricket World Cup? | ❌ | `I don't know based on your notes.` |

The second question still retrieved 3 cricket chunks (top-k always returns *something*). The model knows the answer from training, but the rules held.

---

## Chunk size: why paragraphs + title

| Strategy | What goes wrong | |
|---|---|:---:|
| Whole file | One fixed-length vector averages every idea; details blur | ❌ too big |
| Sentences | *"Most weekends go to matches and practice"* never says "cricket," so its vector doesn't know its topic | ❌ too small |
| Paragraphs | The title becomes its own 1-word chunk | ⚠️ close |
| **Paragraphs + title** | One idea per chunk, and it knows what it's about | ✅ chosen |

---

## Built by hand vs. called as a service

| Hand-written | Service |
|---|---|
| Paragraph chunker + title prepending | `text-embedding-3-small` |
| Cosine similarity (plain Python) | OpenAI chat model (Responses API) |
| Brute-force nearest-neighbor ranking | |
| Prompt assembly + grounding rules | |
| Index / query split | |

---

## Run it

```bash
python3 -m venv venv && source venv/bin/activate
pip install openai python-dotenv
echo 'OPENAI_API_KEY=sk-...' > .env      # gitignored
# put your notes in docs/*.txt (title line, blank line, paragraphs)
python embed.py                          # index: re-run when docs change
python query.py                          # ask: question set in query.py for now
```

```
chunk.py               docs/*.txt → [{text, source}]
embed.py               chunks → vectors → saved_embeddings.json
query.py               question → top 3 → prompt → answer
learnings.txt          every decision and tradeoff, in my words
to-do.txt              what's next
docs/  .env  saved_embeddings.json   gitignored
```

---

## Roadmap

- [x] End-to-end pipeline: chunk → embed → retrieve → augment → generate
- [x] Grounding: refuses to answer from outside knowledge
- [ ] **Auto re-embedding**: hash each chunk, re-embed only what changed
- [ ] **Vector DB** instead of JSON, and learn what its ANN index changes
- [ ] **Rules in the `instructions` parameter**, so a question can't override them
- [ ] **Ask questions at runtime** instead of hardcoding them
- [ ] Reranking: retrieve wide, rerank narrow
- [ ] Compare against LangChain's `RecursiveCharacterTextSplitter`
