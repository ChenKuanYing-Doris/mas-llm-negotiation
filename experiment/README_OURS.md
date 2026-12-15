# 多方 LLM 談判：期末實驗（第 3 組）

## 安裝（Windows / WSL，Python 3.12）
    pip install numpy openai pytest
    cp .env.example .env      # 填入 OPENAI_API_KEY

## 依序執行
    python -m pytest tests                       # 免費
    python run.py tables --seeds 1-10            # 免費：分數表與 720 組合驗證
    python run.py check                          # 免費：規則式設計檢查
    python run.py dry_run --tier 1               # 免費：呼叫次數
    python run.py smoke --tier 1 --backend openai --max_cost 0.2    # 付費：只跑 1 局
    python run.py batch --tier 1 --backend openai --max_cost 2 --yes
    python run.py judge --backend openai --max_cost 3               # LLM 標記訊息
    python run.py summarize --run logs_ours/openai
    python run.py rescore --backend ollama                        # 免費：用已存的紀錄重新計分

- 本機除錯：`--backend ollama --model qwen2.5:14b`。結果寫在 logs_ours/ollama，不可和 GPT-4o mini 混用。
- `--backend mock` 是寫死的假模型，只測程式流程，**輸出不是實驗結果**。
- `--max_cost` 是該資料夾的累計上限（美元），超過就在呼叫前停止。單價寫在 ours/llm.py，執行前請對照官網。
- 已跑完的局會略過，中斷後直接重跑即可。換設定請換 `--run` 資料夾。
- `--vote_rounds 3`：多輪表決（我們的建議選項，預設依說明為 1 輪）。

- 分享策略的第一次試跑有提示衝突（每輪指令要求只放提案）。修正後請用新資料夾重跑：`--run logs_ours/v2`。

## 設計決定（說明檔沒寫清楚，我們先定，請組員確認）
1. 「原版」= our_games_descriptions/base_rewritten（角色名稱與門檻和期中簡報相同）。
2. 分享策略是累加的：B ⊂ C ⊂ D。C、D 允許說出自己的門檻，任何策略都不得說選項分數。
3. L2 多一段公開立場（各方偏好的選項），權重與門檻保密。
4. L0T（我們加的對照）：原版分數配 L2 的指令模板，用來分開「改措辭」和「改分數」的影響。
5. 表決沒過時，各方拿門檻分。多代理人增益用門檻判定（auto5）比較，和單一 agent 同一把尺。

6. 成交判讀分兩種。嚴格（success）：只認 <DEAL> 標籤，是主要指標。寬鬆（success_lenient）：另外接受最終方案寫成
   「DEAL: A3, B2, C2, D3, E3」（DEAL 大寫、五個議題依序）。這是看到小模型漏標籤後才加的（事後規則），報告要兩個並列並說明。
   有表決的層級若舊紀錄因漏標籤而沒有表決，無法重新計分，需重跑該局。

## 尚未做
L3 匿名、第二個遊戲；「被問才分享」只用「前 6 則內有人提問」近似；openai / ollama 後端只用假的 client 測過，沒有實際連線。

## 一次跑完整實驗（本機 Ollama，免費）
    caffeinate -i python run.py full --backend ollama --model qwen-cpu     # macOS。210 局；中斷後同一指令續跑
    python run.py full --backend ollama --model qwen-cpu                   # Windows：沒有 caffeinate，先在「電源設定」把睡眠改成「永不」
    python run.py status                                                   # 看進度
    python run.py pack                                                     # 隨時打包目前結果成 results_full.zip
