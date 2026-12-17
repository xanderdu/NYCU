# LAB5 Part 2 V7 影片動作分類交付包

**先給負責板端的同學用 fused 資料夾。** 它在已有的 YOLOv8n-Pose 與人物追蹤後執行兩個 31 幀時間卷積分類器，平均其動作機率。只需要跑一次 Pose。此版使用前後幀，適合 Part 2 影片，不能直接替換 Part 1 即時動作計次。

| 目錄 | 用途 | 既有測試集分類 | 含框 Final F1 |
|---|---|---:|---:|
| fused | 預設，整體驗證 F1 最高 | 88.85% | 69.80% |
| single | 較少運算，只跑第一個分類器，使用其單模型設定 | 88.08% | 68.83% |
| stable | 同一組雙模型，低信心但前後預測一致時保留 | 88.85% | 69.28% |

預設版的跌倒在測試集被過濾掉，踢球也無正確輸出。若要檢查跌倒，選用 stable 比對誤報。每次只使用一個目錄內的程式和全部權重。詳細結果見 [RESULTS.md](RESULTS.md)，原始證據在 evidence，test_csv 僅供檢查公開測試片輸出。重訓用另一包 LAB5_Part2_V7_Training。

本包不含影片讀取、Pose 偵測器、追蹤器、可見性判定、畫框存圖及全程計時。已在 Windows 以 C++ 回放驗證，ARMv7 版本只完成交叉編譯，尚未在實體 E9V3 檢驗速度、相容性或整體作業輸出。此包是模型模組，仍須整合到同學的程式。

## 1　先測骨架回放

解壓後進入 fused。若板子是 32 位 ARMv7 Cortex-A9、Linux hard-float 環境，可以試用靜態編譯的 replay_armv7。系統與工具鏈不同時，用同學原本的 C++ 交叉編譯器重編，保留其 CPU 與浮點設定。板端不需要 Python、PyTorch、ONNX Runtime、MViT 或 X-CLIP。

```sh
cd fused
chmod +x replay_armv7
./replay_armv7 example_pose.csv actual.csv
diff -u example_out.csv actual.csv
```

若要自行編譯，在有目標工具鏈的電腦執行下列命令，再將 replay_armv7 和範例複製到板端。若已在板上且有編譯器，可改用 g++。

```sh
arm-linux-gnueabihf-g++ -std=c++11 -O3 replay.cpp -o replay_armv7 -lm
```

Windows 命令提示字元先測可用 `replay.exe example_pose.csv actual.csv`。範例取自 V5 驗證片 kth_01_hand_waving 的 34 筆已追蹤骨架。應有 34 行 hand_waving 加表頭。classify_s 與 replay_s 只涵蓋這段回放相關工作，不含 Pose、原影片解碼與畫框存檔。Windows 回放使用 C runtime clock，Linux 使用單調時鐘。

## 2　接到同學的程式

實際整合只需把 所選資料夾內的全部 .hpp 和 .inc 放同個目錄。整段影片先取得每個人的骨架與 ID。可以直接交給下面的函式，免寫中間檔。同一個 ID 必須對應同一人，離場後避免重用。每支影片分開呼叫。

```cpp
#include "part2.hpp"
#include <vector>
#include <algorithm>
using namespace lab5p2;

std::vector<Detection> people; // 一支影片共用，結束後清空

// 由現有追蹤程式呼叫，每人每個實際偵測幀一筆。
void add_person(int frame, int id, int W, int H, const float box[4],
                float person_score, const float kp[17][3]) {
    Detection a{};
    a.frame=frame; a.track=id; a.width=W; a.height=H;
    a.confidence=person_score;
    std::copy(box,box+4,a.box);
    for (int j=0;j<17;j++) std::copy(kp[j],kp[j]+3,a.pose[j]);
    people.push_back(a);
}

bool finish_video() {
    int n=static_cast<int>(people.size());
    if (!n || infer(people.data(),n)!=0) return false;
    bool any=false;
    for (const auto& a:people) {
        int b[4];
        if (a.label==15 || !rect(a,b)) continue;
        any=true;
        // 依 a.frame 取得原始畫面，以 b 畫框並寫 labels[a.label]。
        // 同一幀的所有人都畫完才能存檔，無人時也要保留原始幀。
    }
    return any && write_csv("result.csv",people.data(),n);
}
```

- 輸入影片已是 7.5 FPS 時要逐幀處理，frame 從 1 起算。座標是整張 1920×1080 原圖像素，先還原 letterbox 和子畫面偏移。box 順序 x_min、y_min、x_max、y_max。先將框裁到對應子畫面，另外處理可見身體不足一半的情況。多區域追蹤須保證 ID 不衝突。
- COCO17 每點是 x、y、信心，缺點填 0。confidence 是整個人物偵測的分數。每個 ID、幀號組合只能有一行。若使用回放 CLI，中間檔每行依序為 frame、track、W、H、四個框座標、人物信心及 51 個關節數值，共 60 欄，逗號分隔，無表頭。
- infer 會依 ID 和影格排序，取同一人前後各 15 幀與中心，另讀前一幀算速度，再轉成 31×142 的輸入。缺格補零。每人的機率再以相鄰各 12 筆做平滑。輸出記錄按 frame、track 排序。回傳 1 是輸入不合格、2 是重複 ID 與幀號、3 是記憶體分配失敗。label=15 是背景或過濾結果，請跳過。此範例沒有實作跨人追蹤。
- 若同學想分開驗證，可先從板端存下少量原始骨架 CSV，分別交給 Windows 與 ARM 回放，核對逐幀類別。第三個選填輸出參數會寫入 frame、track、raw、label 的無表頭診斷檔。

## 3　板端計時與作業輸出

依老師 §2.2.6 與 §3.2.3–3.2.4，整段讀取、前處理、所有網路、追蹤、分類、畫框和存檔都計入 600 秒。以 60 秒 × 7.5 FPS = 450 幀估算，總預算約 1.33 秒／幀。建議用同學既有的 256 輸入先量時間，再與 V5 訓練對應的 320 比較。兩者都要實測多人、小人物、漏框和總耗時。先前 685 ms 為另一個即時程式的參考，不能直接套用。

優先把每幀的全部子畫面一起傳給 Pose 一次，時間允許再局部補查。若使用子畫面裁切，拼接位置不能寫死。先記錄人框與骨架，第二遍讀取原圖疊框存圖，避免在板上保留整支未壓縮影片。20 秒短片可先抓量級，最後須以 40–60 秒完整片實測。

- 程式起始即開始計時，所有檔案關閉後才停止，終端印出總秒數。輸出 result_frames/frame_001.jpg 等逐幀檔，亦可用 PNG。
- result.csv 第一列為 `frame_id,action_label,x_min,y_min,x_max,y_max`。整數像素，無額外 ID 或機率欄。CSV 和圖要對得上。圖與表皆需有效，沒有辨識結果時應排查原因。
- 以同一幀、同動作、IoU ≥ 0.5 做一對一配對。完整 Final F1 為 Micro 與真值出現類別 Macro 各半。課程要求板端限時、有效輸出和 F1 大於零，另依排名計分。沒有把分類 90% 定為及格條件。


## 4　固定設定和補測

fused 使用 0.85 的機率平滑係數，分類最高機率須達 0.55。人物分數至少 0.25，前後 7 幀內至少 3 筆有 6 個可用關節，中央 7 幀的關節位移須達 0.035。stable 另允許最高機率至少 0.25，且同一人相鄰 5 筆中至少 3 筆支持該動作。兩者都不會創造漏掉的人框。

另做了電腦版 Pose 補測。先按 256 處理一支短片，若不到一半影格有人至少 6 個有效關節，才以 608 重跑，只有有效影格變多才替換整支追蹤。這項前處理需要在 Pose 端另行實作，分類器不會自行呼叫。多人同框時全片有人的判準可能看不出個別小人物漏框，不能推定有相同收益。板端計時前先用固定輸入驗證整合。
