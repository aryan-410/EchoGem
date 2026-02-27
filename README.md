# EchoGem: Intelligent Transcript Processing & Context-Aware Retrieval System

Python · MIT License · CLI Tool · Vector Retrieval · AI-Powered Processing

EchoGem is a modular Python package designed for intelligent transcript processing, semantic chunking, and context-aware retrieval using modern LLM pipelines.

It provides an efficient system for:
- Smart transcript chunking
- Weighted semantic retrieval
- Usage-aware caching
- Prompt → Answer memory tracking
- Interactive graph-based visualization
- CLI-based interaction

---

## 📖 Project Overview

Large transcripts and long-form content are difficult to process efficiently with language models due to:

- Context window limitations
- Redundant token usage
- High API costs
- Fragmented retrieval strategies
- Lack of reuse of previously processed knowledge

EchoGem addresses these challenges by introducing structured chunking, weighted retrieval, entropy-based ranking, and memory caching mechanisms.

---

## 🚀 Core Components

### 1️⃣ Intelligent Chunking (`chunker.py`)
- Segments transcripts using semantic boundaries
- Supports fallback splitting
- Extracts keywords and metadata

### 2️⃣ Weighted Vector Retrieval (`vector_store.py`)
- Combines semantic similarity scoring
- Incorporates entropy (information density)
- Recency-based prioritization
- Candidate overfetching & normalization

### 3️⃣ Usage & Memory Systems
- `usage_cache.py` → Tracks chunk usage metadata
- `prompt_answer_store.py` → Stores prompt→answer mappings
- Enables context reuse & cost optimization

### 4️⃣ Graph Visualizer (`graphe.py`)
- Interactive visualization of:
  - Chunk nodes
  - Prompt→Answer nodes
  - Similarity relationships
- Multiple layout modes

### 5️⃣ Processor & CLI
- `processor.py` → High-level API
- `cli.py` → Command-line interface
- Supports transcript processing, querying, and graph viewing

---

## 🎯 Key Features

- Semantic chunking for long transcripts
- Entropy-aware ranking system
- Recency-sensitive scoring
- Memory-based answer reuse
- CLI for quick interaction
- Modular, extensible architecture

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/EchoGem.git
cd EchoGem