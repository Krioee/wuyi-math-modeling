# -*- coding: utf-8 -*-
"""
question2re.py —— 问题2 修正版
================================
  用附件1 内做时间平移，学习"当天观看/点赞/评论 + 历史行为 -> 当天是否首次关注"：
    训练集：7.19 当天行为 + 7.11–7.18 历史 -> 预测 7.19 是否关注
    验证集：7.20 当天行为 + 7.11–7.19 历史 -> 预测 7.20 是否关注（伪未来）
  最终预测：7.22 当天行为(附件2) + 7.11–7.20 历史(附件1) -> 预测 7.22 新关注博主。
"""


"""
问题 2（预测日 7.22）
结合附件 1 的历史行为数据和附件 2（7.22 当天观看/点赞/评论数据），
建立数学模型，预测用户在 2024.7.22 产生的新关注行为，将指定用户新关注的博主 ID 填入表 2。
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings

import xgboost as xgb
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                             recall_score, f1_score)
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

VIEW, LIKE, COMMENT, FOLLOW = 1, 2, 3, 4
DATA_START = datetime(2024, 7, 11)
PREDICT_DATE = datetime(2024, 7, 22)   # 附件2 的日期

# 特征：当天互动 + 历史互动 + 新鲜度 + 全局量
FEATURES = [
    'Day_View', 'Day_Like', 'Day_Comment',     # 当天观看/点赞/评论
    'Day_Interest',                              # 当天兴趣分
    'Hist_View', 'Hist_Like', 'Hist_Comment',   # 历史观看/点赞/评论
    'Days_Since_Last',                           # 距上次互动天数（新鲜度）
    'User_Activity', 'Blogger_Popularity'        # 用户活跃度 / 博主热度
]

SPECIFIED_USERS = ['U7', 'U6749', 'U5769', 'U14990', 'U52010']


def load_data():
    df1 = pd.read_csv('附件1 (Attachment 1).csv',
                      parse_dates=['时间 (Time)'], encoding='utf-8-sig')
    df1.columns = ['UserID', 'InteractionType', 'BloggerID', 'Time']

    df2 = pd.read_csv('附件2 (Attachment 2).csv',
                      parse_dates=['时间 (Time)'], encoding='utf-8-sig')
    df2.columns = ['UserID', 'InteractionType', 'BloggerID', 'Time']
    return df1, df2


def make_dataset(hist_df, day_df, day):
    """
    时间平移构造样本：
      hist_df : day 之前的历史（附件1，含关注，用于排除已关注 + 历史特征）
      day_df  : day 当天行为（训练时=附件1；预测 7.22 时=附件2）
      day     : 目标日
    特征 = day 当天的观看/点赞/评论 + day 之前的历史行为；
    标签 = day 当天是否【首次】关注（预测时 day_df 无关注，标签全 0）。
    """
    day_end = day + timedelta(days=1)

    # 当天观看/点赞/评论
    day_inter = day_df[(day_df['Time'] >= day) & (day_df['Time'] < day_end)
                       & (day_df['InteractionType'].isin([VIEW, LIKE, COMMENT]))]

    # day 之前的历史
    hist = hist_df[hist_df['Time'] < day]
    hist_inter = hist[hist['InteractionType'].isin([VIEW, LIKE, COMMENT])]

    # 候选对：当天有过观看/点赞/评论 的 (用户, 博主)
    candidate = day_inter[['UserID', 'BloggerID']].drop_duplicates()

    # 排除：day 之前已关注过的对（已关注 => 不可能再"新增"关注）
    followed_before = hist[hist['InteractionType'] == FOLLOW][
        ['UserID', 'BloggerID']].drop_duplicates()
    candidate = candidate.merge(followed_before, on=['UserID', 'BloggerID'],
                                how='left', indicator=True)
    candidate = candidate[candidate['_merge'] == 'left_only'][['UserID', 'BloggerID']]

    # 当天特征
    day_feat = day_inter.groupby(['UserID', 'BloggerID']).agg(
        Day_View=('InteractionType', lambda x: (x == VIEW).sum()),
        Day_Like=('InteractionType', lambda x: (x == LIKE).sum()),
        Day_Comment=('InteractionType', lambda x: (x == COMMENT).sum()),
    ).reset_index()
    feats = day_feat.merge(candidate, on=['UserID', 'BloggerID'], how='inner')

    # 历史特征
    hist_feat = hist_inter.groupby(['UserID', 'BloggerID']).agg(
        Hist_View=('InteractionType', lambda x: (x == VIEW).sum()),
        Hist_Like=('InteractionType', lambda x: (x == LIKE).sum()),
        Hist_Comment=('InteractionType', lambda x: (x == COMMENT).sum()),
        Last_Interaction=('Time', 'max'),
    ).reset_index()
    feats = feats.merge(hist_feat, on=['UserID', 'BloggerID'], how='left')
    feats[['Hist_View', 'Hist_Like', 'Hist_Comment']] = \
        feats[['Hist_View', 'Hist_Like', 'Hist_Comment']].fillna(0)
    feats['Days_Since_Last'] = (day - feats['Last_Interaction']).dt.days
    feats['Days_Since_Last'] = feats['Days_Since_Last'].fillna(30)

    # 全局特征（历史窗口，不含当天，避免与当天特征重复）
    feats = feats.merge(hist_inter.groupby('UserID').size().rename('User_Activity'),
                        on='UserID', how='left')
    feats = feats.merge(hist_inter.groupby('BloggerID').size().rename('Blogger_Popularity'),
                        on='BloggerID', how='left')
    feats[['User_Activity', 'Blogger_Popularity']] = \
        feats[['User_Activity', 'Blogger_Popularity']].fillna(0)

    # 当天兴趣分
    feats['Day_Interest'] = (1 * feats['Day_View']
                             + 2 * feats['Day_Like']
                             + 3 * feats['Day_Comment'])

    # 标签：day 当天是否关注（预测时无关注数据，标签全 0）
    label_pairs = day_df[(day_df['Time'] >= day) & (day_df['Time'] < day_end)
                         & (day_df['InteractionType'] == FOLLOW)][
        ['UserID', 'BloggerID']].drop_duplicates()
    label_pairs['Label'] = 1
    feats = feats.merge(label_pairs, on=['UserID', 'BloggerID'], how='left')
    feats['Label'] = feats['Label'].fillna(0).astype(int)

    return feats


def train_model(X, y, num_round=300):
    """训练 XGBoost 二分类，用 scale_pos_weight 处理类别不平衡。"""
    dtrain = xgb.DMatrix(X[FEATURES], label=y, feature_names=FEATURES)
    pos = float(y.sum())
    neg = float(len(y) - pos)
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'learning_rate': 0.05,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'scale_pos_weight': neg / (pos + 1e-9),
        'seed': 42,
    }
    return xgb.train(params, dtrain, num_boost_round=num_round)


def evaluate(model, X, y, name):
    """留出集评估：默认阈值 + 最优阈值 + precision@k。"""
    proba = model.predict(xgb.DMatrix(X[FEATURES]))
    yv = y.values

    pred05 = (proba >= 0.5).astype(int)
    print(f"===== {name} =====")
    print(f"样本总数={len(y)}  正样本={int(y.sum())}  负样本={int(len(y) - y.sum())}")
    print(f"[阈值=0.5] 正确率={accuracy_score(y, pred05):.4f}  "
          f"AUC={roc_auc_score(y, proba):.4f}  "
          f"精确率={precision_score(y, pred05, zero_division=0):.4f}  "
          f"召回率={recall_score(y, pred05, zero_division=0):.4f}  "
          f"F1={f1_score(y, pred05, zero_division=0):.4f}")

    thresholds = np.quantile(proba, np.linspace(0, 1, 201))
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        p = (proba >= t).astype(int)
        if p.sum() == 0 or yv[p == 1].sum() == 0:
            continue
        f = f1_score(y, p, zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, t
    pred_best = (proba >= best_t).astype(int)
    print(f"[最优阈值={best_t:.4f}] 精确率={precision_score(y, pred_best, zero_division=0):.4f}  "
          f"召回率={recall_score(y, pred_best, zero_division=0):.4f}  F1={best_f1:.4f}")

    k = int(y.sum())
    topk = np.argsort(-proba)[:k]
    p_at_k = yv[topk].sum() / k if k > 0 else 0.0
    print(f"[precision@{k}] = {p_at_k:.4f}  (取得分最高的 {k} 个样本的命中率)")
    print("注：AUC 与 precision@k 是最该看的排序指标。\n")


def main():
    df1, df2 = load_data()

    # ---------- 1. 伪未来留出验证 ----------
    # 训练集：7.19 当天行为 + 7.11–7.18 历史 -> 预测 7.19 关注
    train_df = make_dataset(df1, df1, datetime(2024, 7, 19))
    # 验证集：7.20 当天行为 + 7.11–7.19 历史 -> 预测 7.20 关注（伪未来）
    val_df = make_dataset(df1, df1, datetime(2024, 7, 20))

    print(f"训练集样本数: {len(train_df)}  正样本: {int(train_df['Label'].sum())}")
    print(f"验证集样本数: {len(val_df)}  正样本: {int(val_df['Label'].sum())}\n")

    model_demo = train_model(train_df, train_df['Label'])
    print(">> 伪未来(7.20)留出验证结果：")
    evaluate(model_demo, val_df, val_df['Label'], "验证集 7.20 (伪未来)")

    # ---------- 2. 概率校准（Platt scaling） + 在验证集上定判定阈值 ----------
    val_proba = model_demo.predict(xgb.DMatrix(val_df[FEATURES]))
    cal = LogisticRegression()
    cal.fit(val_proba.reshape(-1, 1), val_df['Label'])

    # 把验证集分数校准成真实概率，再在这个尺度上找 F1 最优阈值（替代手拍的 0.05）
    val_cal = cal.predict_proba(val_proba.reshape(-1, 1))[:, 1]
    yv = val_df['Label'].values
    best_t_cal, best_f1_cal = 0.5, -1.0
    for t in np.quantile(val_cal, np.linspace(0, 1, 201)):
        p = (val_cal >= t).astype(int)
        if p.sum() == 0 or yv[p == 1].sum() == 0:
            continue
        f = f1_score(val_df['Label'], p, zero_division=0)
        if f > best_f1_cal:
            best_f1_cal, best_t_cal = f, t
    print(f"[校准后的 F1 最优判定阈值] = {best_t_cal:.4f}  (F1={best_f1_cal:.4f})")
    print("注：该阈值来自 demo 模型(训7.19)在验证集(7.20)上的校准概率，迁移用于最终模型。\n")

    # ---------- 3. 最终预测 7.22 ----------
    # 用最后一个可用标签日 7.20 重新训练
    final_train = make_dataset(df1, df1, datetime(2024, 7, 20))
    model_final = train_model(final_train, final_train['Label'])

    # 预测 7.22：当天行为来自附件2，历史来自附件1
    pred_df = make_dataset(df1, df2, PREDICT_DATE)
    raw_score = model_final.predict(xgb.DMatrix(pred_df[FEATURES]))
    pred_df['P_follow'] = cal.predict_proba(raw_score.reshape(-1, 1))[:, 1]

    # ---------- 4. 输出指定用户的新关注博主 ----------
    print("===== 问题2 最终结果：指定用户 7.22 新关注博主预测 =====")
    result_rows = []
    for user in SPECIFIED_USERS:
        ud = pred_df[pred_df['UserID'] == user].sort_values('P_follow', ascending=False)
        if ud.empty:
            result_rows.append({'用户ID': user, '预测新关注博主ID': '(无7.22互动)',
                                '关注概率': '', '判定': ''})
            continue

        followed = ud[ud['P_follow'] >= best_t_cal]
        if followed.empty:
            result_rows.append({'用户ID': user, '预测新关注博主ID': '(无预测关注)',
                                '关注概率': '', '判定': '不关注'})
            continue

        blogger_ids = ','.join(followed['BloggerID'].astype(str))
        proba_text = '; '.join(
            f"{row.BloggerID}:{row.P_follow:.4f}" for row in followed.itertuples(index=False)
        )
        result_rows.append({
            '用户ID': user,
            '预测新关注博主ID': blogger_ids,
            '关注概率': proba_text,
            '判定': '关注',
        })
    result_df = pd.DataFrame(result_rows)
    print(result_df.to_string(index=False))

    print("\n各用户 Top3 候选博主(供参考):")
    for user in SPECIFIED_USERS:
        ud = pred_df[pred_df['UserID'] == user].sort_values('P_follow', ascending=False).head(3)
        if ud.empty:
            print(f"\n{user}: 无 7.22 互动记录")
            continue
        print(f"\n{user}:")
        print(ud[['BloggerID', 'P_follow']].round(4).to_string(index=False))

    # 特征重要性（供参考）
    imp = pd.DataFrame({
        'feature': FEATURES,
        'gain': [model_final.get_score(importance_type='gain').get(f, 0) for f in FEATURES],
    }).sort_values('gain', ascending=False)
    print("\n===== 特征重要性 (gain) =====")
    print(imp.to_string(index=False))


if __name__ == '__main__':
    main()
