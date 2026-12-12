# 多方 LLM 談判：情報分享策略

長庚大學 AI 系「多代理人系統」（蘇豐文老師）期末專題，第 3 組：陳冠穎、張紋菱、葉毅慧。

以 LLM-Stakeholders 談判遊戲（Abdelnabi et al., NeurIPS 2024）為基礎，研究：

- **RQ1**：修改哪些設定，能讓溝通成為成交的必要條件？
- **RQ2**：需要溝通時，情報分享程度對成交率與得分有什麼影響？

專案說明與工作規則見 [CLAUDE.md](CLAUDE.md)。

## 目錄

- `docs/midterm/`：期中提案簡報與課程要求
- `docs/chat_logs/`：先前的討論紀錄（可能有過時內容，以 CLAUDE.md 為準）
- `CHANGES_OURS.md`：對原始程式碼的修改紀錄

## 程式碼來源

預計以 [FACT29](https://github.com/joshrosie/FACT29)（MIT）為基礎，其 fork 自 [LLM-Deliberation](https://github.com/S-Abdelnabi/LLM-Deliberation)（MIT）。匯入後會保留原授權聲明。

## API key

複製 `.env.example` 為 `.env` 再填入 key。`.env` 已列入 `.gitignore`，不會被 commit。
