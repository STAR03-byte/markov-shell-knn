"""
轻量级实验自动记录模块（零外部依赖）。
每次正式实验结束后，自动记录：
1. 机器可读流水账: results/run_history.jsonl (受 .gitignore 管理或按需留存)
2. 人类可读 Markdown 日志: docs/auto_run_log.md (随 Git 追踪，自动附带 Commit ID)
"""

from datetime import datetime
import json
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Sequence


def _get_git_status(repo_root: Path) -> str:
    """获取当前 Git 短哈希与工作区脏状态，便于论文数据回溯。"""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return f"{commit}{'-dirty' if dirty else ''}"
    except Exception:
        return "unknown"


def _format_md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join(":---:" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def log_experiment_run(
    repo_root: Path,
    title: str,
    script_name: str,
    config: Dict[str, Any],
    tables: List[Dict[str, Any]],
    note: str = "",
) -> Path:
    """
    将一次完整实验的配置与结果表格自动追加到 docs/auto_run_log.md 与 results/run_history.jsonl。

    tables 格式示例:
    [
        {
            "subtitle": "Iris — Table 2 协议",
            "headers": ["Missing", "SNI_CA(%)", "kNNI_CA(%)"],
            "rows": [["5%", "93.8250", "95.9000"], ...]
        }
    ]
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    git_rev = _get_git_status(repo_root)

    # 1. 追加机器可读 JSONL（方便后续画折线图直接读取）
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = results_dir / "run_history.jsonl"
    record = {
        "timestamp": timestamp,
        "git_rev": git_rev,
        "title": title,
        "script": script_name,
        "config": config,
        "tables": tables,
        "note": note,
    }
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # 2. 追加人类可读 Markdown 流水账
    docs_dir = repo_root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    md_path = docs_dir / "auto_run_log.md"
    if not md_path.exists():
        md_path.write_text(
            "# 实验自动运行日志（Auto Run Log）\n\n"
            "> 本文件由 `src/sni/experiment_logger.py` 自动追加生成，请勿手动修改历史条目；\n"
            "> 精炼后的阶段性结论与推导请维护在 `docs/experiment_notes.md`。\n\n",
            encoding="utf-8",
        )

    config_str = ", ".join(f"`{k}={v}`" for k, v in config.items())
    block = [
        f"## [{timestamp}] {title}",
        f"- **脚本**：`{script_name}` | **Git**：`{git_rev}`",
        f"- **配置**：{config_str}",
    ]
    if note:
        block.append(f"- **备注**：{note}")
    block.append("")

    for tbl in tables:
        block.append(f"### {tbl['subtitle']}")
        block.append(_format_md_table(tbl["headers"], tbl["rows"]))
        block.append("")

    block.append("---\n")
    with md_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(block))

    return md_path