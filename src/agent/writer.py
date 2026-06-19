"""
正文生成器

基于章节细纲 + 检索上下文，生成小说正文。
核心是精心设计的写作 Prompt + 双 RAG 检索结果的融合。
"""

import json
import logging
import re
import time
from typing import Optional

logger = logging.getLogger(__name__)


# 写作风格模板
WRITING_STYLES = {
    "古典仙侠": {
        "style": "文笔古雅，善用四字格和对仗，景物描写偏古典诗词意境",
        "vocabulary": "灵气、道韵、天机、造化、玄机、洞天、福地、灵脉",
        "dialogue": "对话偏文言，角色间以道号/尊号相称",
    },
    "热血玄幻": {
        "style": "节奏紧凑，战斗描写激昂热血，情感表达直接",
        "vocabulary": "战意、杀机、破灭、逆天、镇压、碾压、横扫",
        "dialogue": "对话直白有力，反派常有嚣张台词",
    },
    "轻松修仙": {
        "style": "日常轻松，幽默风趣，偶尔正经",
        "vocabulary": "吐槽、整活、摸鱼、摆烂、养老",
        "dialogue": "对话现代感强，有梗，偶尔打破第四面墙",
    },
}


class NovelWriter:
    """正文生成器"""

    def __init__(
        self,
        llm_client=None,
        vector_rag=None,
        temporal_graph_rag=None,
        memory_manager=None,
        style: str = "古典仙侠",
        words_per_chapter: int = 3000,
    ):
        self.llm_client = llm_client
        self.vector_rag = vector_rag
        self.temporal_graph_rag = temporal_graph_rag
        self.memory_manager = memory_manager
        self.style = style
        self.words_per_chapter = words_per_chapter

    def write_chapter(
        self,
        chapter_plan: dict,
        volume: int,
        chapter: int,
        world_setting: str = "",
    ) -> str:
        """
        生成一章正文

        Args:
            chapter_plan: 章节细纲
            volume: 卷号
            chapter: 章号
            world_setting: 世界观设定

        Returns:
            章节正文
        """
        # 1. 构建检索上下文
        retrieval_context = self._build_retrieval_context(
            chapter_plan, volume, chapter
        )

        # 2. 构建写作 Prompt
        system_prompt, user_prompt = self._build_writing_prompt(
            chapter_plan=chapter_plan,
            volume=volume,
            chapter=chapter,
            world_setting=world_setting,
            retrieval_context=retrieval_context,
        )

        # 3. 生成正文
        try:
            content = self._generate_with_length_control(
                system_prompt, user_prompt
            )

            # 4. 后处理
            content = self._post_process(content, chapter_plan)

            logger.info(
                f"章节生成完成: 卷{volume}第{chapter}章「{chapter_plan.get('title', '')}」，"
                f"字数 {len(content)}"
            )
            return content

        except Exception as e:
            logger.error(f"章节生成失败: {e}")
            raise

    def _build_retrieval_context(
        self,
        chapter_plan: dict,
        volume: int,
        chapter: int,
    ) -> str:
        """构建双 RAG + 记忆的检索上下文"""
        context_parts = []

        # Vector RAG：语义关联检索
        if self.vector_rag:
            chapter_outline = json.dumps(chapter_plan, ensure_ascii=False)[:500]
            recent_summary = ""
            if self.memory_manager:
                summaries = self.memory_manager.mid_term.get_recent_summaries(3)
                recent_summary = "; ".join(s.summary for s in summaries)

            vector_context = self.vector_rag.retrieve_for_writing(
                chapter_outline=chapter_outline,
                recent_summary=recent_summary,
                volume=volume,
            )
            if vector_context:
                context_parts.append(vector_context)

        # Temporal Graph RAG：时序关联检索
        if self.temporal_graph_rag:
            key_characters = []
            for scene in chapter_plan.get("scenes", []):
                key_characters.extend(scene.get("characters", []))
            key_characters = list(set(key_characters))

            temporal_context = self.temporal_graph_rag.retrieve_for_writing(
                chapter_outline=chapter_plan.get("conflict", ""),
                volume=volume,
                chapter=chapter,
                key_characters=key_characters,
            )
            if temporal_context:
                context_parts.append(temporal_context)

        # 记忆系统：当前写作上下文
        if self.memory_manager:
            memory_context = self.memory_manager.on_chapter_start(volume, chapter)
            if memory_context:
                context_parts.append(memory_context)

        return "\n\n".join(context_parts) if context_parts else ""

    def _build_writing_prompt(
        self,
        chapter_plan: dict,
        volume: int,
        chapter: int,
        world_setting: str,
        retrieval_context: str,
    ) -> tuple[str, str]:
        """构建写作 Prompt"""
        style_config = WRITING_STYLES.get(self.style, WRITING_STYLES["古典仙侠"])

        system_prompt = f"""你是一位顶尖的{self.style}小说作家。请严格按照章节细纲写正文。

## 写作风格
- 风格：{style_config['style']}
- 词汇偏好：{style_config['vocabulary']}
- 对话风格：{style_config['dialogue']}

## 写作要求
1. 严格按照章节细纲的情节推进，不可偏离
2. 每章 {self.words_per_chapter} 字左右
3. 场景转换要自然，用环境描写过渡
4. 对话要体现角色性格差异，避免千篇一律
5. 战斗场景要有画面感，避免"一招秒杀"式描写
6. 情感表达要有层次，不要直接告诉读者角色感受
7. 章末必须留有钩子（悬念/转折），吸引继续阅读
8. 伏笔要自然融入，不要刻意标注

## 严禁事项
- 严禁使用现代网络用语（除非角色设定允许）
- 严禁出现逻辑矛盾（与检索到的历史设定冲突）
- 严禁大段内心独白，用行动和对话展现角色
- 严禁重复使用相同的描写模式"""

        # 构建检索上下文部分
        context_section = ""
        if retrieval_context:
            context_section = f"""
## 参考资料（来自历史剧情和设定库，请严格遵循已有设定）
{retrieval_context}
"""

        user_prompt = f"""请写第{volume}卷 第{chapter}章。

## 章节细纲
{json.dumps(chapter_plan, ensure_ascii=False, indent=2)}
{context_section}
## 世界观设定
{world_setting[:1000] if world_setting else '参考检索结果中的设定'}

请开始写作，直接输出正文，不要输出章节标题（系统会自动添加）。"""

        return system_prompt, user_prompt

    def _generate_with_length_control(
        self,
        system_prompt: str,
        user_prompt: str,
        max_retries: int = 2,
    ) -> str:
        """
        带长度控制的生成

        如果首次生成过短，自动续写补足。
        """
        content = self.llm_client.chat_with_retry(
            system_prompt, user_prompt, max_retries=3
        )

        # 长度检查
        retry_count = 0
        while len(content) < self.words_per_chapter * 0.7 and retry_count < max_retries:
            # 需要续写
            continuation_prompt = f"""上面的章节内容还不够长，请从最后一段接着写，继续推进剧情直到本章完成。
注意保持语气和节奏一致，不要重复已写内容。
当前字数约 {len(content)}，目标 {self.words_per_chapter} 字。"""

            continuation = self.llm_client.chat_with_context(
                system_prompt=system_prompt,
                user_prompt=continuation_prompt,
                history=[
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": content},
                ],
            )
            content += "\n" + continuation
            retry_count += 1
            logger.info(f"续写第 {retry_count} 次，当前字数: {len(content)}")

        return content

    def _post_process(self, content: str, chapter_plan: dict) -> str:
        """
        后处理：清理格式、修正常见问题
        """
        # 移除可能的 markdown 格式标记
        content = re.sub(r"^#+\s*", "", content, flags=re.MULTILINE)

        # 移除重复的空行
        content = re.sub(r"\n{3,}", "\n\n", content)

        # 如果内容以章节标题开头，移除（系统会自动添加）
        title = chapter_plan.get("title", "")
        if title and content.startswith(title):
            content = content[len(title):].strip()

        # 移除开头的 "第X章" 标记
        content = re.sub(r"^第\d+[章节]\s*", "", content)

        return content.strip()
