# -*- coding: utf-8 -*-
# 《人工智能工具应用实践》期末大作业 · 题目E · 一键复现入口
# 作者：作者信息见提交材料
# 用法：python run_all.py
# 顺序：清洗 → v1 建模（第一、二步）→ v2 变更（第三步）→ 导出页面数据 → 作图 → AI 纠错量化 → 生成页面 → 结果指纹
import hashlib
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
S = ROOT / "02_分析" / "计算脚本"
STEPS = [
    ("数据清洗", ROOT / "01_数据" / "清洗脚本" / "clean.py"),
    ("v1 建模与验证", S / "model_v1.py"),
    ("v2 变更响应", S / "change_v2.py"),
    ("导出页面数据", S / "export_app.py"),
    ("生成图表", S / "make_figures.py"),
    ("AI 纠错影响量化", S / "ai_check.py"),
    ("生成记分卡页面", ROOT / "03_应用" / "build_app.py"),
]


def main():
    t0 = time.time()
    for name, path in STEPS:
        if not path.exists():
            sys.exit(f"[缺失] {name}：找不到 {path.relative_to(ROOT)}")
        print(f"[运行] {name} …", flush=True)
        r = subprocess.run([sys.executable, str(path)], cwd=path.parent, capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:], r.stderr[-3000:])
            sys.exit(f"[失败] {name}")
    # 结果指纹：固定随机种子下，重跑后这些文件的哈希应完全一致
    files = sorted((ROOT / "02_分析" / "中间结果").rglob("*.csv")) + sorted((ROOT / "02_分析" / "中间结果").rglob("*.json"))
    lines = [f"{hashlib.sha256(f.read_bytes()).hexdigest()[:16]}  {f.relative_to(ROOT)}" for f in files]
    (ROOT / "02_分析" / "结果指纹.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[完成] 共 {time.time() - t0:.0f} 秒；结果指纹写入 02_分析/结果指纹.txt（{len(lines)} 个文件）")


if __name__ == "__main__":
    main()
