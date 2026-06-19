"""
玄幻小说写作 Agent - 主入口

用法:
    # 完整写作（生成大纲 + 全部章节）
    python main.py --title "幽明照海录" --genre "玄幻" --style "古典仙侠"

    # 只生成大纲
    python main.py --title "幽明照海录" --outline-only

    # 从指定卷/章继续写作
    python main.py --title "幽明照海录" --resume --volume 1 --chapter 10

    # 测试单章
    python main.py --title "幽明照海录" --test-chapter
"""

import argparse
import json
import logging
import os
import sys

# ⚠️ 必须在所有其他 import 之前加载 .env
# 因为 huggingface_hub 等库在 import 时就会读取 HF_ENDPOINT 等环境变量
from dotenv import load_dotenv
load_dotenv()

import yaml

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.agent.workflow import WritingWorkflow

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict:
    """加载配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="玄幻小说写作 Agent")
    parser.add_argument("--title", type=str, required=True, help="小说标题")
    parser.add_argument("--genre", type=str, default="玄幻", help="题材类型")
    parser.add_argument("--style", type=str, default="古典仙侠", help="写作风格")
    parser.add_argument("--world-setting", type=str, default="", help="世界观设定文件路径")
    parser.add_argument("--config", type=str, default="config.yaml", help="配置文件路径")
    parser.add_argument("--outline-only", action="store_true", help="只生成大纲")
    parser.add_argument("--resume", action="store_true", help="从已有进度继续")
    parser.add_argument("--volume", type=int, default=1, help="起始卷号")
    parser.add_argument("--chapter", type=int, default=1, help="起始章号")
    parser.add_argument("--test-chapter", action="store_true", help="测试单章生成")

    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)

    # 加载世界观设定
    world_setting = ""
    if args.world_setting and os.path.exists(args.world_setting):
        with open(args.world_setting, "r", encoding="utf-8") as f:
            world_setting = f.read()
    elif os.path.exists("./data/world_settings/default.md"):
        with open("./data/world_settings/default.md", "r", encoding="utf-8") as f:
            world_setting = f.read()

    # 设置写作风格
    if "workflow" not in config:
        config["workflow"] = {}
    config["workflow"]["style"] = args.style

    # 创建工作流
    workflow = WritingWorkflow(config)

    if args.outline_only:
        # 只生成大纲
        logger.info(f"生成大纲: {args.title}")
        outline = workflow.run_outline_only(
            title=args.title,
            genre=args.genre,
            world_setting=world_setting,
        )
        import json
        print(json.dumps(outline, ensure_ascii=False, indent=2))

    elif args.test_chapter:
        # 测试单章
        logger.info(f"测试单章: {args.title}")
        workflow.initialize()

        # 先生成大纲
        outline = workflow.run_outline_only(
            title=args.title,
            genre=args.genre,
            world_setting=world_setting,
        )

        result = workflow.run_single_chapter(
            outline=outline,
            volume=args.volume,
            chapter=args.chapter,
            world_setting=world_setting,
            style=args.style,
        )

        content = result.get("chapter_content", "")
        chapter_plan = result.get("chapter_plan", {})
        title = chapter_plan.get("title", f"第{args.chapter}章")

        # 保存大纲
        output_path = workflow.output_path
        os.makedirs(output_path, exist_ok=True)

        outline_path = os.path.join(output_path, "outline.json")
        with open(outline_path, "w", encoding="utf-8") as f:
            json.dump(outline, f, ensure_ascii=False, indent=2)
        logger.info(f"大纲已保存: {outline_path}")

        # 保存章节
        volume_dir = os.path.join(output_path, f"第{args.volume}卷")
        os.makedirs(volume_dir, exist_ok=True)

        filename = f"第{args.chapter:03d}章_{title}.md"
        filepath = os.path.join(volume_dir, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# 第{args.chapter}章 {title}\n\n")
            f.write(content)
        logger.info(f"章节已保存: {filepath}")

        print(f"\n{'='*60}")
        print(f"卷{args.volume} 第{args.chapter}章「{title}」")
        print(f"字数: {len(content)}")
        print(f"文件: {filepath}")
        print(f"{'='*60}\n")
        print(content[:2000])
        if len(content) > 2000:
            print(f"\n... (省略 {len(content) - 2000} 字)")

    else:
        # 完整写作（或恢复写作）
        if args.resume:
            logger.info(f"恢复写作: {args.title} (从卷{args.volume}第{args.chapter}章开始)")
        else:
            logger.info(f"开始写作: {args.title}")
        stats = workflow.run_full_novel(
            title=args.title,
            genre=args.genre,
            world_setting=world_setting,
            style=args.style,
            resume_volume=args.volume if args.resume else 1,
            resume_chapter=args.chapter if args.resume else 1,
        )
        print(f"\n写作完成!")
        print(f"  总章数: {stats.get('total_chapters', 0)}")
        print(f"  总字数: {stats.get('total_words', 0)}")
        print(f"  耗时: {stats.get('elapsed_minutes', 0):.1f} 分钟")
        print(f"  速度: {stats.get('speed_words_per_hour', 0):.0f} 字/小时")


if __name__ == "__main__":
    main()
