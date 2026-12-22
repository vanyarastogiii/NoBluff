# NoBluff in simple words

**NoBluff answers questions about scikit-learn, but only from the official material, and shows you where it found each answer. If it doesn't know, it says "I don't know". It never bluffs.**

## Why it exists

AI tools like ChatGPT answer from memory. Usually that works, but sometimes they confidently make things up:

```python
RandomForestClassifier(learning_rate=0.1)   # random forests have no learning_rate -> your code crashes
```

That's the AI **bluffing** (the technical word is *hallucinating*). Memory also goes stale: in scikit-learn 1.10, `LogisticRegression` deprecated `C` and dropped `penalty`, so an AI trained on older answers gives advice that no longer works.

## The idea: an open-book exam

- **ChatGPT** is a student in a **closed-book exam**: it answers from memory and sometimes guesses.
- **NoBluff** is a student in an **open-book exam who must point to the page for every answer**, and a teacher checks any code it writes before you see it.

## NoBluff's books

1. **The docs:** the official manual
2. **The source code:** the actual code of scikit-learn, the ground truth
3. **GitHub issues:** problems people reported and how maintainers answered

## How it answers, step by step

**Example:** "Why does `train_test_split` give a different split every time?"

1. **Cut the books into small cards** (*chunking*, done once). Code is cut one function or class per card, docs one section per card.
2. **Build two indexes** (done once):
   - a **meaning index** (*embeddings*): finds cards about the same idea even with different words
   - a **word index** (*BM25*): like the index at the back of a textbook, finds exact names like `StratifiedKFold`

   NoBluff uses both (*hybrid search*), because each catches what the other misses.
3. **Pick the best cards** (*re-ranking*). The searches return about 30 cards; a careful reader (a *cross-encoder*) reads each one with the question and keeps the best 5.
4. **Decide whether it can answer** (*the gate*). If even the best card is a poor match, NoBluff says "I don't know" without asking the AI at all.
5. **Write the answer** (*the LLM*). The AI gets only those 5 cards, with strict rules: use only these, say which card each fact came from, and say NOT_FOUND if the answer isn't there.
6. **Check the code** (*the checker*). Every function and setting in the answer's code is checked against the real installed scikit-learn. If something doesn't exist, NoBluff fixes the answer or warns you.

**Answer:** "The split is random unless you set `random_state`; pass an integer like `random_state=42` to get the same split every time [1]." The [1] links to the exact docs page.

## How we prove it works

An exam with answers we already know:
- **real questions** from Stack Overflow with accepted answers
- **hand-written questions**, including **trick questions** about functions that don't exist

Then we compare **the AI alone vs NoBluff**: Did it find the right source? Was the answer correct? Did it push back on the tricks? How often did it make up a function?

## Words you'll hear

| Word | Simple meaning |
|---|---|
| RAG | Find relevant text first, then let the AI answer from it (open-book exam) |
| LLM | The AI that writes the answer (Llama, Gemini, GPT...) |
| Chunk | One small card cut from a document |
| Embedding | A list of numbers capturing a text's meaning; similar texts get similar numbers |
| Vector database (ChromaDB) | Stores those numbers so similar ones are found fast |
| BM25 | Classic keyword search, good for exact names |
| Hybrid search | Meaning search + keyword search together |
| Reciprocal rank fusion | A simple way to merge two ranked lists: things ranked high in both win |
| Re-ranker | A slower, more careful model that re-orders the top results |
| Citation | The [1], [2] links showing where each fact came from |
| Hallucination | When the AI makes something up |
| Evaluation | Testing with questions whose answers you already know |
