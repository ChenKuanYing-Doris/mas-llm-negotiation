# 我們對 FACT29 / LLM-Deliberation 的改動

原始授權（MIT，Sahar Abdelnabi）保留在 LICENSE。基礎：github.com/joshrosie/FACT29 (commit 0fe3af3)。

| 檔案 | 改了什麼 | 為什麼 |
|---|---|---|
| agent.py | OpenAI 路徑回傳 `.message.content` | 原本回傳訊息物件。main.py 有 hasattr 補救，所以原流程不會壞，但其他呼叫者會拿到物件 |
| agent.py, utils.py, main.py | vertexai 改成用到 Gemini 才 import | 不用 Gemini 時不需要安裝 |
| utils.py | torch / transformers 移到 setup_hf_model 內 import | 只用 API 時不需要安裝 |
| main.py | 加 `--seed` | 固定發言順序 |
| .gitignore | 加 `.env`、`logs_ours/` | 金鑰與輸出不 commit |
| ours/, run.py, tests/ | 新增 | 偏好去相關化、單一 agent、自主投票、分享策略、私訊、指標、花費上限 |

沒改但要知道：main.py 解析了 `--ablations` 卻沒有傳給 RoundPrompts；`--dry_run` 用 type=bool，`--dry_run False` 也會變成 True。
我們的流程（run.py）不經過 main.py，但沿用原本的 InitialPrompt、RoundPrompts、extract_answer（restrict_leakage=True）。
\n## 寬鬆判讀（看到本機小模型第一局後加入）\n\nours/runner.py、ours/analyze.py、run.py：新增寬鬆判讀與 `rescore` 指令；嚴格判讀的規則不變。有表決時，若最終方案只有寬鬆判讀讀得到，仍會舉行表決，結果只記在寬鬆欄位（會多 6 次呼叫）。\n- ours/runner.py adapt_slot: with a sharing strategy, the per-turn prompt no longer says "only your main proposals" (C/D may also state their minimum total); the first tier-2 pilot had this conflict, so its results do not test the strategies. Rerun into a new --run folder.
- run.py: 新增 `full`（一次跑完整設計，210 局，可中斷續跑並沿用提示相同的舊對局）、`status`、`pack`；第 4 組條件（L1、L0T、第二個遊戲）。原因：讓原設計能一次跑完。
- ours/runner.py: p1 最終方案讀不到時追問一次（所有條件相同；嚴格指標仍只看第一次回答，紀錄標 `reasked`）。原因：D 組因格式漏失而沒有表決。
- ours/generate.py: 加入第二個遊戲 G1（原 repo 的 game1）與 G1L2。
- Windows 相容（2026-12-15，陳冠穎）：initial_prompts.py、save_utils.py、ours/*.py、run.py、tests 的讀寫檔一律加 `encoding="utf-8"`。原因：中文 Windows 預設 cp950，原本會把題目裡的「£2 billion」讀成「瞿2 billion」（不報錯、提示直接變亂碼），讀回對局紀錄時也會 UnicodeDecodeError（Windows 上 5 個測試失敗，修正後 26 個全過）。另外：紀錄裡的 game_dir 一律用 `/`，Mac 和 Windows 的紀錄可以互相讀；reanalyze_published.py 不再寫死 /tmp；run.py 輸出改 UTF-8。macOS 上行為不變。
- 付費平行執行（2026-12-16，陳冠穎）：run.py `full` 可用 openai（須先 smoke，且加 --yes，資料夾預設 logs_ours/openai，和 smoke 共用花費上限）；新增 `--workers` 同時跑多局，遊戲資料夾在開跑前一次寫好，避免平行時互相覆蓋；`--tier` 接受 4。ours/llm.py：花費上限檢查加鎖，並把進行中呼叫的最壞費用先預留，平行時也不會超過上限；OpenAI client 遇到 429／伺服器錯誤自動重試 8 次。原因：gpt-4o-mini 一次一局約 8.5 小時，平行可縮到 1 小時左右；第 4 組條件原本只能用本機模型跑。新增測試：平行與逐局結果逐字相同、平行時花費不超過上限。實驗內容（提示、規則、計分）沒有改。
- 分析修正（2026-12-16，陳冠穎，看過第一次正式結果後；只重算既有紀錄，沒有重跑模型）：ours/analyze.py。
  1. 洩漏率：策略 C/D 允許說出自己的門檻，但 gpt-4o-mini 的說法是「My minimum acceptable total score is 40」，原本的排除規則認不出來，被算成洩漏（C 組 41%）。新增 THRESHOLD_RE 涵蓋實際出現的說法，修正後 0–2%。
  2. 欺騙率：LLM judge 會把提案理由（「這個方案也照顧到補償」）標成「我重視補償」，也會讀錯數字，抽查發現被判為說謊的幾乎都是這種標記，導致欺騙率 60–78%。改成只用明確陳述（規則標記）計算；judge 版另存 deception_rate_judge_unreliable 供參考。verify 只把明確矛盾算成說謊（宣稱重視自己分數為 0 的議題、宣稱偏好自己最差的選項），其餘不可判定。
  3. 新增 threshold_lie_rate：用正規表達式讀出 agent 宣稱的門檻，直接和真實門檻比對（第一次正式結果：815 則，全部屬實）；新增 below_threshold_accepts 彙整（投 ACCEPT 但方案分數低於自己門檻的票數）。
  4. 策略違規改用明確陳述計算（原本 judge 標記讓策略 A 虛報 1,059 次違規），修正後各組為 0。
  測試：新增說法回歸測試，29 個測試全過。
- 第二版 L2B（2026-12-16，陳冠穎，看過第一次正式結果後設計，在跑第二版之前 commit）：ours/generate.py、ours/make_l2b.py、run.py `--l2 L2B`。
  原因：第一版 L2 多代理人與單一 agent 都是 9/10。gpt-4o-mini 不論有沒有溝通，多半提出同一類折衷方案（原版遊戲 170 局有 126 局含 A2、B2、D3），而這類方案在 L2 分數表下大多過關。
  做法：L2 的所有條件不變（保留立場方向的 Dirichlet 權重、門檻、可行方案數在原版 ±20%、至少一個 6 方全同意的方案），多加一個篩選：只靠公開資訊猜得到的方案（在 400 張依 L2 方式抽的分數表中，有 40% 以上會過關的方案，共 19 個）在正式分數表下必須過不了關，而且就算 p1 接受也過不了關。後半句是因為只要求「過不了關」時，143/190 的失敗只來自 p1 自己的門檻偏高，p1 自己就知道，等於不必知道別人的底牌。參考 Lewis et al. (2017) Deal or No Deal 用限制條件拒絕太容易的隨機價值。
  副作用（報告要寫）：L2B 的 p1 門檻偏低（40–50，L2 為 42–67）；一張表平均要抽約 40 萬次（10 張平行約 6 分鐘）。原本的 sample_l2 與 L2 分數表完全不變，第一版結果在 logs_ours/openai/，第二版寫入 logs_ours/openai_v2/。
- 第二版加跑（2026-12-16）：run.py `full` 的 `--only` 可以接受逗號分隔的多個條件。原因：第二版只有 10 個 seed，多代理人 4/10 對單一 agent 1/10 的差距 p=0.30，看不出是否顯著。所以只對 L2B__multi 和 L2B__single6 加跑 seed 11–30（每組變成 30 局），結果同樣寫進 logs_ours/openai_v2/。其他條件仍然只有 seed 1–10。
- ours/analyze.py: 記錄「被點名提問後有沒有回答」；判讀改分段；規則式標記加上 "we value / prioritize / important to us"（原本漏掉這類自述，新舊彙整數字可能不同）。
