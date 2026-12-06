# SEEM4760 HDP-HMM：匯報 Q&A 速查

供 20 分鐘匯報後的 15 分鐘答問使用。英文段落可直接口頭說；中文段落幫助理解。數字均來自本 repo 的已保存結果。版本：2026-12-06。

## 最重要的一題：你們的代碼如何實現？

### 30–45 秒英文答案

We implemented the analysis in Python, mainly with NumPy and pandas. First, we checked the 168-row CSV and constructed monthly excess log returns. For the fixed-state baselines, we wrote a Gaussian HMM and estimated its parameters with the Baum–Welch expectation-maximization algorithm, using several random initializations. For the HDP-HMM, we used a ten-state weak-limit approximation: global state weights have a Dirichlet prior, each transition row shares those weights, and kappa adds a self-transition preference. A blocked Gibbs sampler alternates between sampling the whole hidden-state path with forward-filtering backward-sampling and updating the transition and Gaussian-emission parameters. Finally, we selected settings on the earlier validation period and evaluated sequential one-step predictive densities on later months.

### 中文理解：六個步驟

1. `src/prepare_data.py` 讀 168 行 CSV，檢查列數、序號和缺值；按「2000-01 至 2013-12 每月一列」的**待確認假設**加月標籤；計算 `S&P 500 log return - log(1 + LIBOR monthly rate)`。LIBOR 月利率單位仍須從 Assignment 2 核實。
2. `src/gaussian_hmm.py` 自行實作 K=2/3/4 的單變數 Gaussian HMM：每個狀態有均值、方差，另有初始狀態和轉移矩陣。forward–backward 求狀態機率；Baum–Welch EM 交替估計狀態機率和模型參數。多個起點以**訓練資料似然**選擇，沒有用測試分數選初值。
3. `src/sticky_hdp_hmm.py` 自行實作有限 *weak-limit* 近似：預備 `Kmax=10` 個候選狀態，但每次後驗抽樣可只占用其中一部分。全域權重 `β ~ Dirichlet(γ/Kmax, …)`；狀態 j 的轉移列 `π_j ~ Dirichlet(αβ + κe_j)`；狀態內回報用 Gaussian，均值和方差採 normal-inverse-gamma 先驗。
4. blocked Gibbs 每輪先用 **FFBS**（forward-filtering backward-sampling）抽取**整條**隱藏狀態路徑，再按轉移次數、輔助 table counts 更新 β 與各列轉移機率，按每類的觀測回報更新 Gaussian 參數。暖身後保存多次抽樣，因此占用狀態數是一個分布，而非固定答案。
5. `src/extended_validation.py` 用前 120 月擬合、接著 24 月在每個家族內選 K 或 κ，按選中設定在前 144 月重新擬合，對最後 24 月依序做**下一個月的預測密度**評分。看到每個月結果後可更新當前狀態機率及後驗抽樣權重；**模型參數沒有用最後 24 月重新訓練**。
6. `tests/validate_inference.py` 用很短的 K=2 玩具序列逐一路徑枚舉，核對 forward likelihood 與 FFBS 抽樣；另有模擬三狀態資料、多鏈診斷、先驗與 κ 敏感度，以及 90%／95% 預測區間和寬度檢查。

**一句白話：**「先把數據整理好，再讓固定 K 模型和可推斷占用狀態數的模型學習歷史；每次只用已發生月份去預測下一個月，最後比較哪個模型給真實回報較合理的機率分布。」

### 教授若追問「用了甚麼現成套件？」

英文：The model algorithms are implemented in our own Python modules rather than delegated to an HMM package. NumPy handles numerical arrays and random draws, pandas handles the CSV and tables, and ReportLab only produces the PDF handoff. This is a finite approximation to the HDP-HMM, not a claim that the computer explicitly stores infinitely many states.

中文：不要說「我們直接調用 hmmlearn 的 HDP-HMM」。程式確實自行寫了 forward–backward、EM、FFBS、Gibbs 更新；但也不要說「我們真正計算了無限個狀態」。

## 模型和狀態

### Q1. 為何用 HDP-HMM，而不是固定 K HMM？

**English:** A fixed-state HMM requires us to choose K before fitting. The HDP-HMM puts prior probability on a shared collection of possible states and lets the occupied count vary across posterior draws. We still compare it with K=2, 3, and 4 HMMs to see whether that flexibility helps the data and the forecasts.

中文：HDP 的價值是把「狀態數不確定」納入模型；它是否提升預測，仍須用樣本外分數檢查，不能先假定一定比較好。

### Q2. Kmax=10，怎能說是「無限狀態」模型？

**English:** The mathematical HDP-HMM allows a countably infinite state space. Our code uses a ten-candidate weak-limit approximation for computation. The fitted paths did not occupy all ten slots, and we also checked Kmax values of 6 and 15. The reported results therefore describe this finite approximation.

中文：十個是程式預備位置的上限，不是「市場一定有十類」。教授若要求嚴格性，坦承有限近似與真正無限模型有距離。

### Q3. α、γ、κ 各控制甚麼？

**English:** Gamma controls how dispersed the global state weights are. Alpha controls how strongly each transition row follows those shared weights. Kappa adds prior weight to remaining in the same state. They are prior parameters, not measured economic quantities.

中文：γ 調「共同清單」有多分散；α 調各狀態的「下一站選擇」多受共同清單影響；κ 調「留在原位」的額外傾向。數值提高不保證每份資料的占用數都單調變化。

### Q4. 你們是不是找到了三個牛市／熊市／平穩狀態？

**English:** We did not provide bull or bear labels to the model. In one representative draw of the selected HDP-HMM, the groups contain 9 weak months, 105 typical months, and 30 stronger months. Other posterior draws can allocate months differently; the occupied count is prior-sensitive. We interpret these as fitted return patterns, not three objectively established economic regimes.

中文：圖中的三類只是**一個代表性抽樣**。模擬三狀態資料「找回三類」是方法檢查，不能移作真實市場的證明。

### Q5. 驗證選 κ=0，為何仍談 sticky HDP-HMM？

**English:** We tested the HDP-HMM family with kappa equal to 0, 10, and 30. Validation selected zero, meaning no *extra* sticky bias was favored in that period. The model can still self-transition. The kappa-ten exploratory run illustrates the sticky mechanism, but the final selected forecast model has kappa zero.

中文：務必分清：第 9–11、24 頁展示 κ=10 探索設定；第 14–23 頁最後比較選的是 κ=0。不能說本資料「證明 sticky 最好」。

## 預測比較與證據強度

### Q6. Test log predictive density 是「準確率」嗎？滿分多少？

**English:** No. For each month, we evaluate the forecast density at the realized return and take its logarithm. We sum these log scores over the same evaluation months. There is no fixed maximum or percentage interpretation; higher is better only when the outcome, unit, and evaluation period are the same.

中文：49.168 不是 49.168% 準確率。連續變數的密度會隨單位變，所有模型都用小數報酬尺度評分；總分只在相同 24 個月間比較。

### Q7. HDP-HMM 到底比 K=2 HMM 好嗎？

**English:** Over the final 24 months, the HDP-HMM scored 49.168 versus 48.005 for the two-state HMM, and it scored higher in 13 of the 24 individual months. The average monthly lead was 0.0484, but a paired block-bootstrap 95% interval ran from −0.0541 to +0.1418. We observed a modest lead, without strong evidence of a stable advantage.

中文：若只報總分，容易誇大。一定要一起報 13/24 和差異區間含零。

### Q8. 95% 區間含零，是否證明兩模型一樣好？

**English:** No. It means this short comparison does not clearly distinguish their expected predictive performance. It does not establish that the models are equivalent. The three-month block bootstrap is an approximate uncertainty check, especially with only 24 evaluation months.

中文：不要說「無差異已被證明」，只能說「不足以確認誰穩定較好」。

### Q9. 為何驗證期單一 Gaussian 最好，最後還比較 HDP？

**English:** The project question is whether modeling uncertain states is useful. We chose the best setting *within* the fixed-HMM and HDP-HMM families, and kept the single Gaussian as a simple reference. We do not claim that the HDP-HMM was the overall validation winner; the single Gaussian had the highest validation score, 37.842.

中文：這個選模流程是家族內選代表，並非「所有模型驗證期贏家進決賽」。如實說明可避免 selection bias 質疑。

### Q10. 90% 和 95% 區間都覆蓋 24/24，預測是不是完美？

**English:** No. Coverage must be read together with width. The 90% intervals averaged 14.45 percentage points wide, and the 95% intervals averaged 18.02. The broader 95% ranges covered no extra months in this short sample. Full coverage here is compatible with forecasts that are too broad.

中文：這是**下一個月回報的預測區間**，不是均值參數的信賴區間。24 個月太短，100% 涵蓋不足以判定長期校準。

### Q11. 最後 24 個月是真正「未見過」的測試集嗎？

**English:** Within the chronological 120/24/24 procedure, we selected K and kappa using 2010–2011 and did not use 2012–2013 for that selection. However, earlier exploratory runs had inspected part of those later months. We therefore present the last period as a retrospective chronological comparison, not a completely untouched external test.

中文：這是重要限制，別用 `untouched_test_monthly_scores.csv` 的檔名去聲稱真正 untouched。更有力的確認需要事先保留的新時間段。

## 模型檢查、資料與限制

### Q12. 如何知道自己寫的推斷程式沒有明顯錯？

**English:** We cross-checked the forward likelihood against exact enumeration on a very short two-state sequence; the difference was about 10^−15. Ten thousand FFBS draws also approximated the exact state marginals, with maximum error around 0.0068. We additionally used simulated three-state data and longer chains. These checks support the implementation, but do not prove the market model itself is true.

中文：**程式正確性檢查**與**真實世界模型是否合適**是兩件事。多鏈 R-hat 約 1.001 只針對占用數等摘要，不能保證所有參數收斂。

### Q13. 7/7 posterior predictive checks 通過，是否證明模型正確？

**English:** No. The seven training-data summaries fell within the model's simulated 90% ranges, so those particular summaries did not show an obvious mismatch. The ranges can be broad, and this check used the exploratory kappa-ten model. It does not replace out-of-sample forecast evaluation.

中文：第 24 頁和最後比較用的是不同設定，報告時要明說。

### Q14. 為何用 Gaussian？金融報酬不是有厚尾嗎？

**English:** Gaussian state emissions make the baseline and HDP-HMM comparison interpretable, but they can miss heavy tails and extreme events. A Student-t emission or time-varying transitions would be sensible extensions. We did not implement those extensions, so we report this as a limitation.

中文：勿說我們已經做過 Student-t 穩健性檢查。平方報酬的相關性說明波動可能隨時間變，Gaussian HMM 是一個簡化。

### Q15. 原始資料的日期及 LIBOR 單位確定嗎？

**English:** The CSV numbers observations rather than providing exact dates. We use the stated 2000–2013 coverage and treat the 168 rows as consecutive months. We provisionally interpret the LIBOR column as a monthly decimal rate. The original Assignment 2 definition should be checked; a different rate convention would require recalculating excess returns and refitting the models.

中文：要坦承原始 CSV 本身未給日期及利率換算說明。不要把工作假設講成已被原始資料證實。

### Q16. 你們有用模型作交易策略或預測牛熊轉折嗎？

**English:** No. We evaluate probabilistic forecasts of monthly excess returns and describe latent return patterns. A profitable trading strategy would require a separate decision rule, transaction costs, risk controls, and a properly prospective test.

中文：此專題回答統計建模和預測評分問題，沒有測試投資收益。

## 最後一分鐘的答問策略

- 先**直接回答教授問題**，再給一個數字或方法，最後說限制；不要從頭重講整個模型。
- 不確定時說清楚哪部分已實作、哪部分只是可能的延伸。例如 Student-t、真正全新測試期、LIBOR 原始換算都未完成。
- 特別留意兩組設定：**κ=10 的 134 月探索性結果**，以及**驗證選 κ=0 的 144 月訓練／24 月最後比較**。混用它們的狀態圖與預測分數容易被追問。
- 若教授問到程式碼，指出 `src/prepare_data.py`、`src/gaussian_hmm.py`、`src/sticky_hdp_hmm.py`、`src/extended_validation.py` 和 `tests/validate_inference.py`，分別對應數據、baseline、HDP、時間切分與推斷核對。

## 本 repo 的核對來源

- 實作：`src/prepare_data.py`、`src/gaussian_hmm.py`、`src/sticky_hdp_hmm.py`、`src/extended_validation.py`、`src/selected_model_intervals.py`。
- 結果：`results/validation/extended_validation_summary.json`、`selected_hdp_2012_2013_intervals_summary.json`、`exact_inference_crosscheck.json`；`results/hdp_hmm/long_chain_diagnostics.json`。
- 報告交接：`results/TEAM_HANDOFF_zh-TW.md`。方法文獻：Teh et al. (2006), *Hierarchical Dirichlet Processes*；Fox et al. (2011), *A sticky HDP-HMM with application to speaker diarization*。
