\# 🔍 LLM-Based Document Search System



A semantic document retrieval system built using transformer-based embeddings and vector search. This project enables efficient search over unstructured text and PDF documents using modern NLP techniques.



\---



\## 🚀 Overview



This system indexes documents into a vector space using sentence embeddings and retrieves the most relevant content based on semantic similarity rather than keyword matching.



It supports:



\* Text and PDF document ingestion

\* Semantic search using transformer models

\* Vector-based retrieval

\* Evaluation using IR metrics (MRR, Hit@K)



\---



\## 🧠 Key Features



\* 🔹 Transformer-based embeddings (`all-MiniLM-L6-v2`)

\* 🔹 Chunking with overlap for better context retention

\* 🔹 Vector store using NumPy

\* 🔹 Semantic similarity search (cosine similarity)

\* 🔹 Evaluation metrics:



&#x20; \* MRR (Mean Reciprocal Rank)

&#x20; \* Hit@1

&#x20; \* Hit@K

\* 🔹 Fallback to TF-IDF + SVD if transformers unavailable

\* 🔹 Works on both `.txt` and `.pdf` documents



\---



\## 📁 Project Structure



```

doc-search/

│

├── index.py              # Indexing pipeline

├── search.py             # Query interface

├── evaluate.py           # Evaluation script

├── requirements.txt

│

├── data/

│   ├── sample\_docs/      # Sample text data

│   └── real\_docs/        # Real-world PDFs

│

├── outputs/

│   ├── store/            # Sample dataset index

│   ├── store\_real/       # Real dataset index

│   └── evaluation\_results\_real.json

│

└── src/

&#x20;   ├── embedder.py

&#x20;   ├── preprocessor.py

&#x20;   ├── search\_engine.py

&#x20;   └── vector\_store.py

```



\---



\## ⚙️ Installation



\### 1. Create environment (recommended)



```bash

conda create -n docsearch python=3.10 -y

conda activate docsearch

```



\### 2. Install dependencies



```bash

pip install -r requirements.txt

pip install scikit-learn sentence-transformers pymupdf

```



\---



\## 🔑 (Optional) Hugging Face Login



```bash

pip install huggingface\_hub

huggingface-cli login

```



> Improves model download speed and avoids rate limits



\---



\## 🏗️ Step 1 — Index Documents



\### Sample dataset



```bash

python index.py

```



\### Real dataset (PDFs)



```bash

python index.py --data\_dir "data/real\_docs" --store\_dir "outputs/store\_real"

```



\---



\## 🔎 Step 2 — Run Search



```bash

python search.py --store\_dir "outputs/store\_real" --query "beamforming and signal enhancement"

```



\---



\## 📊 Step 3 — Evaluate Performance



```bash

python evaluate.py --store\_dir "outputs/store\_real"

```



\### Metrics



\* \*\*MRR\*\* → Measures ranking quality

\* \*\*Hit@1\*\* → Accuracy at top result

\* \*\*Hit@K\*\* → Recall within top-K



\---



\## 📈 Sample Results



| Metric | Score    |

| ------ | -------- |

| MRR    | \~0.8–1.0 |

| Hit@1  | \~0.7–1.0 |

| Hit@5  | \~0.9–1.0 |



> Results vary based on dataset complexity



\---



\## 🧪 Methodology



1\. \*\*Preprocessing\*\*



&#x20;  \* Text cleaning

&#x20;  \* Chunking (300 words, 50 overlap)



2\. \*\*Embedding\*\*



&#x20;  \* SentenceTransformer (`MiniLM`)

&#x20;  \* 384-dimensional vectors



3\. \*\*Indexing\*\*



&#x20;  \* Stored as NumPy arrays

&#x20;  \* Metadata stored separately



4\. \*\*Search\*\*



&#x20;  \* Query embedding

&#x20;  \* Cosine similarity ranking



5\. \*\*Evaluation\*\*



&#x20;  \* Ground-truth queries

&#x20;  \* Ranking metrics



\---



\## 🛠️ Tech Stack



\* Python

\* Sentence Transformers

\* NumPy

\* Scikit-learn

\* PyMuPDF (PDF parsing)



\---



\## ⚠️ Limitations



\* No reranking (single-stage retrieval)

\* Small-scale vector store (in-memory)

\* No ANN indexing (FAISS not used yet)



\---



\## 🚀 Future Improvements



\* FAISS / ANN indexing for scalability

\* Cross-encoder reranking

\* Hybrid search (BM25 + dense)

\* Web interface (Streamlit)

\* Multi-modal document support



\---



\## 💡 Use Cases



\* Research paper search

\* Technical document retrieval

\* Knowledge base systems

\* Enterprise document search



\---



\## 👩‍💻 Author



Gayathri

B.Tech ECE — Signal Processing \& AI



\---



\## ⭐ If you found this useful



Give this repo a star ⭐



