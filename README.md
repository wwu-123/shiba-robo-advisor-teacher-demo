# 柴柴理財小幫手｜老師專用私人展示網站

本專案使用 Streamlit Community Cloud 部署為私人網站，只邀請授權的老師與開發者查看。不是公開搜尋網站，也不提供陌生訪客自行註冊。

## 專案內容

- `app.py`：Streamlit 網站入口
- `robo_core.py`：ML、MPT、Black–Litterman、Walk-Forward 回測核心
- `chart_fonts.py`：繁體中文字型偵測，並在每張圖輸出前直接套用到標題、座標軸、刻度與圖例
- `shiba_assistant.webp`：柴柴小助手
- `data/`：固定 ETF 與無風險利率資料
- `PRIVATE_DEMO_MODE`：啟用老師專用私人展示模式；受邀使用者可在網站內一鍵保存並重跑模擬紀錄

## 私人部署流程

### A. 上傳到 GitHub 私有 Repository

1. 登入 GitHub，建立新的 Repository，例如 `shiba-robo-advisor-teacher-demo`。
2. Repository visibility 選 **Private**，不要選 Public。
3. 將本資料夾內所有檔案上傳到 Repository 根目錄。
4. 確認 `app.py`、`robo_core.py`、`chart_fonts.py`、`requirements.txt`、`data/`、`shiba_assistant.webp` 都在根目錄或指定位置。
5. 不要把原始 TEJ Excel、個人帳號、密碼或其他不必要檔案加入 Repository。

### B. 用 Streamlit Community Cloud 部署

1. 前往 https://share.streamlit.io/，使用 GitHub 帳號登入。
2. 連結 GitHub，並授權 Streamlit 讀取這個 Private Repository。
3. 按 **Create app** → **Yup, I have an app**。
4. 選擇剛建立的 Repository、`main` branch、`app.py`。
5. Python 版本建議選 3.12，再按 Deploy。
6. 部署完成後，開啟 App settings → **Sharing**。
7. 在 **Who can view this app** 選 **Only specific people can view this app**。
8. 在 viewers 欄位輸入老師用來登入的電子郵件，按 Invite／Save。
9. 將 Streamlit 網址寄給老師。老師須以受邀電子郵件對應的 Google 登入，或使用 Streamlit 寄送的一次性登入連結。

### C. 私人權限檢查

- GitHub Repository 必須維持 Private。
- Streamlit Sharing 必須維持 Only specific people can view this app。
- 只邀請老師必要的電子郵件，不要將老師加入 GitHub Repository 協作者，除非需要老師修改程式。
- 以未受邀的瀏覽器／無痕視窗測試，確認不能看見 App。
- 受邀老師只有檢視權限，不能邀請其他人。

## 使用者資料與可重現性

- 完成回測後按「保存這次結果」，就會加入網站的「之前保存的紀錄」清單；下次進入可選擇紀錄並按「套用設定並重新跑一次」，不必自行管理 JSON。
- 因為這是老師專用私人網站，保存紀錄會留在同一個私人網站的工作目錄，所有受邀使用者都可能看到這份清單。請只使用虛構或一般化的問卷資料，不要輸入任何可識別個人的資訊。
- Streamlit Community Cloud 不保證本機檔案永久保存；網站重新部署、重啟或容器重建時，`saved_runs` 可能被清除。重要結果請按「下載完整備份」保存 ZIP。
- 若雲端重啟後紀錄清單消失，可在「結果與設定」頁的備用區匯入先前保存的設定 JSON，再按重新跑一次。
- 不收集姓名、電話、身分證字號、銀行或券商帳號。請勿輸入敏感個資。

## 資料授權與使用定位

本網站僅供課程研究、老師示範與投資教育模擬，不連接券商、不會真實下單，也不保證獲利。雖然網站有登入限制，TEJ 資料仍會部署至雲端主機供網站運算；請依學校／TEJ 授權條款確認允許的雲端處理與教師展示範圍。私人連結不等於自動取得資料再發布授權。

## 已知限制

- Streamlit Community Cloud 帳號同時只允許一個 Private App。
- 受邀 Viewer 會取得 Streamlit 工作區相關 App Analytics 的可見權限；部署前請檢視同一工作區是否另有不希望 Viewer 看到分析資料的 App。
- 免費雲端資源適合課程展示，不保證高併發或長時間回測服務品質。
- 首次啟動或長時間未使用後，App 可能需要時間喚醒。

## 本機測試

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
