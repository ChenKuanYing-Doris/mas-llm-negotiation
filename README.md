# 多方 LLM 談判：情報分享策略

長庚大學 AI 系「多代理人系統」（蘇豐文老師）期末專題，第 3 組：陳冠穎、張紋菱、葉毅慧。

以 LLM-Stakeholders 談判遊戲（Abdelnabi et al., NeurIPS 2024）為基礎，研究：

- **RQ1**：修改哪些設定，能讓溝通成為成交的必要條件？
- **RQ2**：需要溝通時，情報分享程度對成交率與得分有什麼影響？

專案說明與工作規則見 [CLAUDE.md](CLAUDE.md)。

## 目錄

- `experiment/`：實驗程式（張紋菱撰寫，陳冠穎補 Windows 相容、平行執行與分析修正）。用法見 [experiment/README_OURS.md](experiment/README_OURS.md)
- `experiment/logs_ours/openai/`：正式實驗結果，gpt-4o-mini（`gpt-4o-mini-2024-07-18`），21 組條件 × 10 seed = 210 局，2026-12-16 跑完，花費 2.77 美元。每局一份原始紀錄（`seed*.json`），LLM 標記在 `seed*.claims`，彙整表為 `summary_rules.json`、`summary_llm_judge.json`，執行輸出在 `logs_ours/full_run.txt`
- `experiment/logs_ours/openai_v2/`：第二版（L2B），100 局 1.69 美元，另外多代理人和單一 agent（6 次）各加跑 seed 11–30，0.43 美元
- **`docs/progress_2026-12-17.md`：目前進度、結果和討論重點的摘要（先看這份）**
- `experiment/games_ours/`：每個條件、每個 seed 實際使用的分數表
- `docs/midterm/`：期中提案簡報與課程要求
- `docs/chat_logs/`：先前的討論紀錄（可能有過時內容，以 CLAUDE.md 為準）
- `CHANGES_OURS.md`：對原始程式碼的修改紀錄

## 程式碼來源

以 [FACT29](https://github.com/joshrosie/FACT29)（MIT）為基礎，其 fork 自 [LLM-Deliberation](https://github.com/S-Abdelnabi/LLM-Deliberation)（MIT）。原授權聲明保留在 `experiment/LICENSE`。

## 執行（Windows）

    cd experiment
    python -m venv .venv
    .venv\Scripts\python -m pip install numpy openai pytest
    .venv\Scripts\python -m pytest tests

## API key

在 `experiment/` 裡複製 `.env.example` 為 `.env` 再填入 key。`.env` 已列入 `.gitignore`，不會被 commit。
