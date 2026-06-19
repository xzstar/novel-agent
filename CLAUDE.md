# CLAUDE.md

This file provides guidance to Claude Code when working with code in this repository.

## Project Overview

This is **novel-agent** - a sophisticated AI-powered novel writing system built on LangChain and LangGraph. It uses a three-layer memory system + temporal knowledge graph + dual RAG architecture to maintain consistency across long-form fiction writing.

Written for the Chinese xianxia/xuanhuan (fantasy cultivation) genre, but extensible to others.

## Architecture

### Core Pipeline (LangGraph Orchestration)

```
main.py → WritingWorkflow
    ├── generate_outline   # 生成全书大纲
    ├── plan_chapter       # 单章细纲规划
    ├── write_chapter      # 正文生成（双RAG + 三层记忆）
    ├── check_consistency  # 一致性检查
    ├── update_knowledge   # 更新知识库/图谱/记忆
    └── save_chapter       # 持久化
```

### Key Components

| Layer | Module | Purpose |
|-------|--------|---------|
| **三层记忆** | `src/memory/` | Short-term (最近对话), Mid-term (章节摘要), Long-term (向量库存设定/角色/伏笔) |
| **双 RAG** | `src/rag/` | VectorRAG (语义关联检索), TemporalGraphRAG (时序关系检索) |
| **时序图谱** | `src/graph/` | TemporalKnowledgeGraph - 追踪实体关系随时间演变 |
| **知识库** | `src/knowledge/` | PlotKnowledgeBase (剧情内容), ExternalKnowledgeBase (外部参考资料) |
| **写作 Agent** | `src/agent/` | OutlinePlanner, ChapterPlanner, NovelWriter, ConsistencyChecker |
| **LLM 客户端** | `src/llm/` | ARKClient (火山引擎 ARK, OpenAI兼容) |

### Key Design Features

1. **Temporal Consistency**: The `TemporalKnowledgeGraph` tracks entity relationships with timestamps. This distinguishes "enemies in chapter 3" from "allies in chapter 20" - something vanilla vector RAG cannot do.

2. **Three-Tier Memory**: Short-term (conversation context) → Mid-term (chapter summaries, key events) → Long-term (embeddings of characters, worldbuilding, foreshadowing).

3. **Dual RAG Retrieval**: Each writing pass gets context from both semantic similarity (VectorRAG) and temporal relationship (TemporalGraphRAG).

4. **Self-Correction Loop**: `ConsistencyChecker` validates output and triggers re-writes for high-severity contradictions.

## Development Commands

### Setup

```bash
# Create and activate venv
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure API key
cp .env.example .env
# Edit .env: set ARK_API_KEY
```

### Configuration

Edit `config.yaml` for:
- LLM model/endpoint (`ark-code-latest` for Doubao Pro)
- Memory window sizes
- Embedding model (default: `BAAI/bge-small-zh-v1.1`)
- Chapters per volume, words per chapter
- Output path

### Run

```bash
# Full novel (outline + all chapters)
python main.py --title "幽明照海录" --genre "玄幻" --style "古典仙侠"

# Outline only
python main.py --title "幽明照海录" --outline-only

# Single chapter test
python main.py --title "幽明照海录" --test-chapter --volume 1 --chapter 1

# Resume from specific position
python main.py --title "幽明照海录" --resume --volume 1 --chapter 10
```

### Available Writing Styles

- `古典仙侠` (Default): Classical Chinese style, poetic, formal dialogue
- `热血玄幻`: Fast-paced, action-focused, intense battle scenes
- `轻松修仙`: Humorous, lighthearted, modern references allowed

## File Structure

```
novel-agent/
├── main.py              # CLI entry point
├── config.yaml          # Main configuration
├── requirements.txt     # Python dependencies
├── .env.example         # API key template
├── src/
│   ├── agent/           # Writing agents + LangGraph workflow
│   ├── memory/          # Three-tier memory system
│   ├── graph/           # Temporal knowledge graph (TG-RAG)
│   ├── rag/             # RAG retrieval implementations
│   ├── knowledge/       # Knowledge bases (plot/external)
│   ├── llm/             # ARK LLM client wrapper
│   └── utils/           # Text processing utilities
├── data/
│   ├── world_settings/  # Worldbuilding documents
│   ├── vector_stores/   # FAISS indexes (auto-created)
│   └── temporal_graph/  # Graph persistence (auto-created)
└── output/              # Generated chapters (auto-created)
```

## Key Files to Modify

| File | Purpose | When to Edit |
|------|---------|--------------|
| `config.yaml` | Global settings | Changing model, memory params, etc. |
| `src/agent/writer.py` | Writing prompt templates | Adjusting style, adding new writing modes |
| `src/llm/ark_client.py` | LLM interface | Adding new model providers |
| `src/memory/memory_manager.py` | Memory orchestration | Tuning context composition |

## Common Development Tasks

### Add a New Writing Style

Edit `WRITING_STYLES` dict in `src/agent/writer.py`:
```python
"your_style": {
    "style": "Description of writing tone",
    "vocabulary": "keyword1, keyword2, ...",
    "dialogue": "dialogue style description",
},
```

### Extend the Temporal Graph Schema

Edit `TemporalRelation` and `add_entity` in `src/graph/temporal_graph.py` to track new entity types or relationship attributes.

### Modify the Writing Workflow

Edit `_build_graph()` in `src/agent/workflow.py` - add/remove nodes or edges in the LangGraph state machine.

## Data Persistence

All state is automatically persisted to disk:
- `data/vector_stores/` - FAISS indexes for long-term memory
- `data/temporal_graph/` - JSON graph data
- `data/mid_term_summaries.json` - Chapter summaries
- `output/` - Generated markdown chapters

## Dependencies

Core tech stack:
- `langchain` + `langgraph` - Agent orchestration
- `langchain-openai` - LLM integration
- `faiss-cpu` - Vector similarity search
- `networkx` - Temporal knowledge graph
- `sentence-transformers` - Chinese text embeddings
- `pyyaml`, `python-dotenv` - Config
