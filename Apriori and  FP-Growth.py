import pandas as pd
import time
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
import matplotlib.pyplot as plt
from matplotlib import rcParams
from collections import Counter

# 0. Matplotlib 中文字型設定（Windows）
# =================================================
rcParams["font.sans-serif"] = ["Microsoft JhengHei"]  # 微軟正黑體
rcParams["axes.unicode_minus"] = False  # 解決負號顯示問題

# 1. 讀取 Excel
# =================================================
FILE_PATH = r"C:\Users\mark1\OneDrive\Desktop\資料探勘\專案內容\第四次作業\程式\交易資料集(2).xlsx"
df = pd.read_excel(FILE_PATH)

# 2. 前處理
# =================================================
df = df[df["QUANTITY"] > 0]
df = df.drop_duplicates(subset=["INVOICE_NO", "ITEM_ID"])

cnt = df.groupby("INVOICE_NO")["ITEM_ID"].transform("nunique")
df = df[cnt >= 2]

freq = df["ITEM_ID"].value_counts()
df = df[df["ITEM_ID"].isin(freq[freq >= 5].index)]

df["ITEM_ID"] = df["ITEM_ID"].astype(str)

# 3. 建立交易籃
# =================================================
transactions = (
    df.groupby("INVOICE_NO")["ITEM_ID"]
    .apply(list)
    .tolist()
)

# 4. One-hot 編碼
# =================================================
te = TransactionEncoder()
df_tf = pd.DataFrame(
    te.fit_transform(transactions),
    columns=te.columns_
)

# 5. 冗餘規則剔除
# =================================================
def remove_redundant_rules(rules: pd.DataFrame) -> pd.DataFrame:
    rules = rules.copy()
    drop_idx = set()

    for i, r1 in rules.iterrows():
        X, Y, conf1 = r1["antecedents"], r1["consequents"], r1["confidence"]

        for j, r2 in rules.iterrows():
            if i == j:
                continue

            X2, Y2, conf2 = r2["antecedents"], r2["consequents"], r2["confidence"]

            if Y == Y2 and X2.issubset(X) and conf2 > conf1:
                drop_idx.add(i)
                break

    return rules.drop(index=drop_idx).reset_index(drop=True)

# 6. 固定門檻規則
# =================================================
BASE_SUPPORT = 0.003
BASE_CONFIDENCE = 0.3

print("===== 規則探勘（固定門檻） =====")

start = time.time()
freq_ap = apriori(df_tf, min_support=BASE_SUPPORT, use_colnames=True, low_memory=True)
rules_ap = association_rules(freq_ap, metric="confidence", min_threshold=BASE_CONFIDENCE)
rules_ap = remove_redundant_rules(rules_ap)
ap_time = time.time() - start

start = time.time()
freq_fp = fpgrowth(df_tf, min_support=BASE_SUPPORT, use_colnames=True)
rules_fp = association_rules(freq_fp, metric="confidence", min_threshold=BASE_CONFIDENCE)
rules_fp = remove_redundant_rules(rules_fp)
fp_time = time.time() - start

print(f"Apriori 規則數：{len(rules_ap)}（{ap_time:.6f}s）")
print(f"FP-Growth 規則數：{len(rules_fp)}（{fp_time:.6f}s）")

rules_ap.to_csv("apriori_rules.csv", index=False, encoding="utf-8-sig")
rules_fp.to_csv("fpgrowth_rules.csv", index=False, encoding="utf-8-sig")

# 7. 多組支持度 × 信心度
# =================================================
supports = [0.004, 0.005, 0.006]
confidences = [0.4, 0.5, 0.6]

records = []
rules_bank = {}

print("\n===== 各支持度 × 信心度 探勘時間比較 =====")

for s in supports:
    for c in confidences:

        start = time.time()
        freq_ap = apriori(df_tf, min_support=s, use_colnames=True, low_memory=True)
        rules_ap_tmp = association_rules(freq_ap, metric="confidence", min_threshold=c)
        rules_ap_tmp = remove_redundant_rules(rules_ap_tmp)
        t_ap = time.time() - start

        start = time.time()
        freq_fp = fpgrowth(df_tf, min_support=s, use_colnames=True)
        rules_fp_tmp = association_rules(freq_fp, metric="confidence", min_threshold=c)
        rules_fp_tmp = remove_redundant_rules(rules_fp_tmp)
        t_fp = time.time() - start

        print(f"[support={s}, confidence={c}]")
        print(f"  Apriori   → 規則數：{len(rules_ap_tmp)}，時間：{t_ap:.6f}s")
        print(f"  FP-Growth → 規則數：{len(rules_fp_tmp)}，時間：{t_fp:.6f}s")
        print("-" * 60)

        records.append([f"s={s},c={c}", t_ap, t_fp])
        rules_bank[(s, c)] = (rules_ap_tmp, rules_fp_tmp)

# 8. 探勘時間比較圖
# =================================================
df_plot = pd.DataFrame(records, columns=["Setting", "Apriori_Time", "FP_Growth_Time"])

plt.figure(figsize=(12, 6))
plt.plot(df_plot["Setting"], df_plot["Apriori_Time"], marker="o", label="Apriori")
plt.plot(df_plot["Setting"], df_plot["FP_Growth_Time"], marker="s", label="FP-Growth")
plt.title("Apriori vs FP-Growth 探勘時間比較")
plt.xlabel("Support × Confidence")
plt.ylabel("Time (seconds)")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()

# 9. 推薦系統
# =================================================
def recommend_single_item(item: str, rules: pd.DataFrame) -> list:
    rec = set()
    for _, r in rules.iterrows():
        if item in r["antecedents"]:
            rec |= set(r["consequents"])
    rec.discard(item)
    return list(rec)

user_item = input("請輸入測試商品 ITEM_ID：").strip()

if user_item not in df_tf.columns:
    print(f"商品 {user_item} 不在資料集中")
else:
    for s in supports:
        for c in confidences:
            rules_ap_sc, rules_fp_sc = rules_bank[(s, c)]
            print(f"\n[support={s}, confidence={c}]")
            print("Apriori 推薦：", recommend_single_item(user_item, rules_ap_sc))
            print("FP-Growth 推薦：", recommend_single_item(user_item, rules_fp_sc))

counter = Counter()

for s in supports:
    for c in confidences:
        rules_ap_sc, _ = rules_bank[(s, c)]
        for ant in rules_ap_sc["antecedents"]:
            for item in ant:
                counter[item] += 1

print("最容易有推薦的商品（前20名）:")
for k, v in counter.most_common(20):
    print(k, v)