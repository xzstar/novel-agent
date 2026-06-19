"""
写作工作流 - LangGraph 编排

完整流程：大纲规划 → 章节细纲 → 正文生成 → 一致性检查 → 知识库更新

这是整个系统的核心编排层，协调所有模块协同工作。
"""

import glob
import json
import logging
import os
import time
from typing import Optional, TypedDict, Annotated

from langgraph.graph import StateGraph, END

from .outline_planner import OutlinePlanner
from .chapter_planner import ChapterPlanner
from .writer import NovelWriter
from .consistency_checker import ConsistencyChecker
from ..memory.memory_manager import MemoryManager
from ..knowledge.plot_knowledge import PlotKnowledgeBase
from ..knowledge.external_knowledge import ExternalKnowledgeBase
from ..rag.vector_rag import VectorRAG
from ..rag.temporal_graph_rag import TemporalGraphRAG
from ..graph.temporal_graph import TemporalKnowledgeGraph
from ..graph.entity_extractor import EntityExtractor
from ..llm.ark_client import ARKClient
from ..utils.embedding_factory import create_embeddings

logger = logging.getLogger(__name__)


# ========== 状态定义 ==========

class WritingState(TypedDict, total=False):
    """写作工作流状态"""
    # 基础信息
    title: str
    genre: str
    world_setting: str
    style: str

    # 大纲
    outline: dict
    current_volume: int
    current_chapter: int

    # 章节细纲
    chapter_plan: dict

    # 正文
    chapter_content: str

    # 检查结果
    consistency_result: dict

    # 重试计数
    fix_attempts: int  # 一致性修复重试次数

    # 状态标记
    phase: str  # "outline" / "plan" / "write" / "check" / "update" / "done"
    error: str


# ========== 工作流节点 ==========

class WritingWorkflow:
    """
    写作工作流

    用 LangGraph 编排完整的写作流程。
    每个节点是一个独立的状态转换步骤。
    """

    def __init__(self, config: dict):
        self.config = config

        # 初始化所有组件
        self.llm_client = ARKClient(config.get("llm", {}))

        # 创建共享 Embedding 实例
        embedding_config = config.get("embedding", {"type": "huggingface"})
        llm_config = config.get("llm", {})
        self._embeddings = create_embeddings(embedding_config, llm_config)

        # 记忆系统
        self.memory_manager = MemoryManager(
            short_term_config=config.get("memory", {}).get("short_term", {}),
            mid_term_config=config.get("memory", {}).get("mid_term", {}),
            long_term_config=config.get("memory", {}).get("long_term", {}),
            llm_client=self.llm_client,
            embeddings=self._embeddings,
        )

        # 知识库（共享 embeddings）
        self.plot_kb = PlotKnowledgeBase(
            config.get("knowledge", {}).get("plot", {}),
            embeddings=self._embeddings,
        )
        self.external_kb = ExternalKnowledgeBase(
            config.get("knowledge", {}).get("external", {}),
            embeddings=self._embeddings,
        )

        # RAG
        self.vector_rag = VectorRAG(
            plot_kb=self.plot_kb,
            external_kb=self.external_kb,
        )

        # 时序图谱
        self.temporal_graph = TemporalKnowledgeGraph(
            config.get("temporal_graph", {})
        )
        self.entity_extractor = EntityExtractor(llm_client=self.llm_client)

        self.temporal_graph_rag = TemporalGraphRAG(
            temporal_graph=self.temporal_graph,
            llm_client=self.llm_client,
        )

        # Agent 组件
        self.outline_planner = OutlinePlanner(
            llm_client=self.llm_client,
            config=config.get("workflow", {}),
        )
        self.chapter_planner = ChapterPlanner(llm_client=self.llm_client)
        self.writer = NovelWriter(
            llm_client=self.llm_client,
            vector_rag=self.vector_rag,
            temporal_graph_rag=self.temporal_graph_rag,
            memory_manager=self.memory_manager,
            style=config.get("workflow", {}).get("style", "古典仙侠"),
            words_per_chapter=config.get("workflow", {}).get(
                "outline", {}
            ).get("words_per_chapter", 3000),
        )
        self.consistency_checker = ConsistencyChecker(
            llm_client=self.llm_client,
            memory_manager=self.memory_manager,
            temporal_graph=self.temporal_graph,
        )

        # 输出
        self.output_path = config.get("output", {}).get("path", "./output")

        # 构建工作流图
        self._graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """构建 LangGraph 工作流"""
        workflow = StateGraph(WritingState)

        # 添加节点
        workflow.add_node("generate_outline", self._node_generate_outline)
        workflow.add_node("plan_chapter", self._node_plan_chapter)
        workflow.add_node("write_chapter", self._node_write_chapter)
        workflow.add_node("check_consistency", self._node_check_consistency)
        workflow.add_node("update_knowledge", self._node_update_knowledge)
        workflow.add_node("save_chapter", self._node_save_chapter)

        # 定义边
        workflow.set_entry_point("generate_outline")
        workflow.add_edge("generate_outline", "plan_chapter")
        workflow.add_edge("plan_chapter", "write_chapter")
        workflow.add_edge("write_chapter", "check_consistency")

        # 条件边：一致性检查后决定是否需要修复
        workflow.add_conditional_edges(
            "check_consistency",
            self._should_fix,
            {
                "fix": "write_chapter",  # 重新写
                "pass": "update_knowledge",
            },
        )

        workflow.add_edge("update_knowledge", "save_chapter")
        workflow.add_edge("save_chapter", END)

        return workflow.compile()

    # ========== 节点实现 ==========

    def _node_generate_outline(self, state: WritingState) -> dict:
        """节点：生成大纲"""
        logger.info(f"[工作流] 生成大纲: {state.get('title', '未命名')}")

        outline = self.outline_planner.generate_volume_outline(
            title=state.get("title", "未命名小说"),
            genre=state.get("genre", "玄幻"),
            world_setting=state.get("world_setting", ""),
            total_volumes=self.config.get("workflow", {}).get(
                "outline", {}
            ).get("total_volumes", 5),
        )

        return {"outline": outline, "phase": "outline"}

    def _node_plan_chapter(self, state: WritingState) -> dict:
        """节点：生成章节细纲"""
        volume = state.get("current_volume", 1)
        chapter = state.get("current_chapter", 1)
        outline = state.get("outline", {})

        logger.info(f"[工作流] 规划章节: 卷{volume} 第{chapter}章")

        # 找到当前卷的大纲
        volume_outline = None
        for v in outline.get("volumes", []):
            if v.get("volume") == volume:
                volume_outline = v
                break

        if not volume_outline:
            volume_outline = {
                "volume": volume,
                "title": f"第{volume}卷",
                "outline": "待规划",
            }

        # 获取前文摘要
        previous_summary = self.memory_manager.mid_term.get_all_summaries_text()

        # 获取上一章内容（用于衔接）
        prev_chapter_text = ""
        if chapter > 1:
            prev_chapter_text = self.plot_kb.get_chapter_text(volume, chapter - 1) or ""

        # 生成单章细纲（更精细）
        chapter_plan = self.chapter_planner.plan_single_chapter(
            volume_outline=volume_outline,
            chapter_index=chapter,
            previous_chapter_text=prev_chapter_text[-500:],
            previous_chapters_summary=previous_summary[-1000:],
        )

        return {"chapter_plan": chapter_plan, "phase": "plan"}

    def _node_write_chapter(self, state: WritingState) -> dict:
        """节点：生成正文"""
        volume = state.get("current_volume", 1)
        chapter = state.get("current_chapter", 1)
        chapter_plan = state.get("chapter_plan", {})

        logger.info(f"[工作流] 生成正文: 卷{volume} 第{chapter}章")

        content = self.writer.write_chapter(
            chapter_plan=chapter_plan,
            volume=volume,
            chapter=chapter,
            world_setting=state.get("world_setting", ""),
        )

        return {"chapter_content": content, "phase": "write", "fix_attempts": state.get("fix_attempts", 0) + 1}

    def _node_check_consistency(self, state: WritingState) -> dict:
        """节点：一致性检查"""
        volume = state.get("current_volume", 1)
        chapter = state.get("current_chapter", 1)
        content = state.get("chapter_content", "")
        chapter_plan = state.get("chapter_plan", {})

        logger.info(f"[工作流] 一致性检查: 卷{volume} 第{chapter}章")

        result = self.consistency_checker.check_chapter(
            content=content,
            volume=volume,
            chapter=chapter,
            chapter_plan=chapter_plan,
        )

        # 如果有问题且配置了自动修复
        if not result.get("is_consistent", True) and result.get("issues"):
            high_issues = [
                i for i in result["issues"] if i.get("severity") == "high"
            ]
            if high_issues:
                fixed_content = self.consistency_checker.auto_fix(
                    content, result["issues"]
                )
                # auto_fix 已修复内容，标记为通过，避免无限循环
                return {
                    "chapter_content": fixed_content,
                    "consistency_result": {"is_consistent": True, "fixed_issues": len(high_issues)},
                    "phase": "check",
                }

        return {"consistency_result": result, "phase": "check"}

    def _node_update_knowledge(self, state: WritingState) -> dict:
        """节点：更新知识库和记忆"""
        volume = state.get("current_volume", 1)
        chapter = state.get("current_chapter", 1)
        content = state.get("chapter_content", "")
        chapter_plan = state.get("chapter_plan", {})

        logger.info(f"[工作流] 更新知识库: 卷{volume} 第{chapter}章")

        title = chapter_plan.get("title", f"第{chapter}章")

        # 1. 更新记忆系统
        self.memory_manager.on_chapter_end(volume, chapter, title, content)

        # 2. 更新剧情内容库
        self.plot_kb.add_chapter(volume, chapter, title, content)

        # 3. 提取实体关系，更新时序图谱
        extraction = self.entity_extractor.extract_from_chapter(
            volume=volume,
            chapter=chapter,
            title=title,
            content=content,
        )
        self.temporal_graph.update_from_chapter(
            volume=volume,
            chapter=chapter,
            entities=extraction.get("entities", []),
            relations=extraction.get("relations", []),
            chapter_summary=self.memory_manager.mid_term.get_recent_summaries(1)[0].summary
            if self.memory_manager.mid_term.get_recent_summaries(1)
            else "",
        )

        # 4. 持久化
        self.plot_kb.save()
        self.temporal_graph.save()

        return {"phase": "update"}

    def _node_save_chapter(self, state: WritingState) -> dict:
        """节点：保存章节文件"""
        volume = state.get("current_volume", 1)
        chapter = state.get("current_chapter", 1)
        content = state.get("chapter_content", "")
        chapter_plan = state.get("chapter_plan", {})
        title = chapter_plan.get("title", f"第{chapter}章")

        logger.info(f"[工作流] 保存章节: 卷{volume} 第{chapter}章「{title}」")

        # 保存到文件
        volume_dir = os.path.join(self.output_path, f"第{volume}卷")
        os.makedirs(volume_dir, exist_ok=True)

        filename = f"第{chapter:03d}章_{title}.md"
        filepath = os.path.join(volume_dir, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# 第{chapter}章 {title}\n\n")
            f.write(content)

        return {"phase": "done"}

    # ========== 条件判断 ==========

    def _should_fix(self, state: WritingState) -> str:
        """判断是否需要修复一致性问题（最多重试 3 次）"""
        attempts = state.get("fix_attempts", 0)
        if attempts >= 3:
            logger.warning(f"一致性修复已达最大重试次数({attempts})，强制通过")
            return "pass"

        result = state.get("consistency_result", {})
        if not result.get("is_consistent", True):
            high_issues = [
                i for i in result.get("issues", [])
                if i.get("severity") == "high"
            ]
            if high_issues:
                logger.warning(f"发现 {len(high_issues)} 个高严重性问题(第{attempts+1}次重试)，需要修复")
                return "fix"
        return "pass"

    # ========== 公共接口 ==========

    def initialize(self) -> None:
        """初始化所有组件"""
        self.memory_manager.initialize()
        self.vector_rag.initialize()
        self.temporal_graph.load()

        # 加载已有的中期记忆
        self.memory_manager.mid_term.load()
        self.plot_kb.initialize()

        logger.info("写作工作流初始化完成")

    def run_full_novel(
        self,
        title: str,
        genre: str = "玄幻",
        world_setting: str = "",
        style: str = "古典仙侠",
        resume_volume: int = 1,
        resume_chapter: int = 1,
    ) -> dict:
        """
        运行完整写作流程：生成大纲 + 写全部章节

        Args:
            title: 小说标题
            genre: 题材类型
            world_setting: 世界观设定
            style: 写作风格
            resume_volume: 恢复起始卷号
            resume_chapter: 恢复起始章号
        """
        self.initialize()

        start_time = time.time()

        # Step 1: 生成或加载大纲
        outline_path = os.path.join(self.output_path, "outline.json")
        if resume_volume > 1 or resume_chapter > 1:
            # 恢复模式：加载已有大纲
            if os.path.exists(outline_path):
                with open(outline_path, "r", encoding="utf-8") as f:
                    outline = json.load(f)
                logger.info(f"加载已有大纲: {outline_path}")
            else:
                outline = self.outline_planner.generate_volume_outline(
                    title=title,
                    genre=genre,
                    world_setting=world_setting,
                )
        else:
            outline = self.outline_planner.generate_volume_outline(
                title=title,
                genre=genre,
                world_setting=world_setting,
            )

        # 保存大纲
        outline_path = os.path.join(self.output_path, "outline.json")
        os.makedirs(self.output_path, exist_ok=True)
        with open(outline_path, "w", encoding="utf-8") as f:
            json.dump(outline, f, ensure_ascii=False, indent=2)

        # Step 2: 逐卷逐章写作
        total_chapters = 0
        total_words = 0

        for volume_info in outline.get("volumes", []):
            volume = volume_info.get("volume", 1)
            chapters_per_volume = self.config.get("workflow", {}).get(
                "outline", {}
            ).get("chapters_per_volume", 30)

            for chapter in range(1, chapters_per_volume + 1):
                # 恢复模式：跳过已写章节
                if (volume < resume_volume) or (volume == resume_volume and chapter < resume_chapter):
                    # 尝试加载已存在的章节文件来统计字数
                    volume_dir = os.path.join(self.output_path, f"第{volume}卷")
                    filename = f"第{chapter:03d}章_*.md"
                    matches = glob.glob(os.path.join(volume_dir, filename))
                    if matches:
                        with open(matches[0], "r", encoding="utf-8") as f:
                            existing = f.read()
                            words = len(existing)
                            total_chapters += 1
                            total_words += words
                    continue

                try:
                    # 运行单章工作流
                    result = self.run_single_chapter(
                        outline=outline,
                        volume=volume,
                        chapter=chapter,
                        world_setting=world_setting,
                        style=style,
                    )

                    content = result.get("chapter_content", "")
                    total_chapters += 1
                    total_words += len(content)

                    elapsed = time.time() - start_time
                    logger.info(
                        f"进度: {total_chapters} 章 / "
                        f"{total_words} 字 / "
                        f"耗时 {elapsed/60:.1f} 分钟 / "
                        f"速度 {total_words/(elapsed/3600):.0f} 字/小时"
                    )

                except Exception as e:
                    logger.error(
                        f"卷{volume}第{chapter}章写作失败: {e}"
                    )
                    continue

        # 汇总统计
        elapsed = time.time() - start_time
        stats = {
            "title": title,
            "total_chapters": total_chapters,
            "total_words": total_words,
            "elapsed_minutes": elapsed / 60,
            "speed_words_per_hour": total_words / (elapsed / 3600) if elapsed > 0 else 0,
        }

        # 保存统计
        stats_path = os.path.join(self.output_path, "stats.json")
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        logger.info(
            f"写作完成: {total_chapters} 章, {total_words} 字, "
            f"耗时 {elapsed/60:.1f} 分钟"
        )

        return stats

    def run_single_chapter(
        self,
        outline: dict,
        volume: int,
        chapter: int,
        world_setting: str = "",
        style: str = "古典仙侠",
    ) -> dict:
        """
        运行单章写作流程

        Returns:
            写作结果状态
        """
        initial_state = WritingState(
            title=outline.get("title", ""),
            genre=outline.get("genre", "玄幻"),
            world_setting=world_setting,
            style=style,
            outline=outline,
            current_volume=volume,
            current_chapter=chapter,
            chapter_plan={},
            chapter_content="",
            consistency_result={},
            phase="start",
            error="",
        )

        result = self._graph.invoke(initial_state)
        return result

    def run_outline_only(
        self,
        title: str,
        genre: str = "玄幻",
        world_setting: str = "",
    ) -> dict:
        """只生成大纲，不写正文"""
        return self.outline_planner.generate_volume_outline(
            title=title,
            genre=genre,
            world_setting=world_setting,
        )
