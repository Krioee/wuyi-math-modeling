# -*- coding: utf-8 -*-
"""
1. 标签改为「时间平移」构造：用 split_day 之前的观看/点赞/评论行为，
   预测 split_day 当天是否【首次】关注，而非"历史窗口内是否关注过"。
2. 新增「伪未来」留出验证：
   - 训练集：7.11–7.18 特征 → 预测 7.19 是否关注
   - 验证集：7.11–7.19 特征 → 预测 7.20 是否关注（7.20 训练时完全不可见）
   并输出 正确率 / AUC / 精确率 / 召回率 / F1。
3. 最终答案：用 7.11–7.19 特征、7.20 标签训练，预测 7.21 各博主的新增关注，
   取 Top5。
"""

"""
问题 1（预测日 7.21）
根据附件 1 提供的数据，建立数学模型，预测各博主在 2024.7.21 当天新增的关注数，
并在表 1 中填写当日新增关注数最多的 5 位博主 ID 及对应新增关注数。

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

# ---------------- 常量 ----------------
DATA_START = datetime(2024, 7, 11)    # 附件1 数据起始日
PREDICT_DATE = datetime(2024, 7, 21)  # 题目要求预测的日期

VIEW, LIKE, COMMENT, FOLLOW = 1, 2, 3, 4  # 互动类型

# 特征列（全部由观看/点赞/评论推导，不含关注次数，不含 ID）
FEATURES = [
    'View_Count', 'Like_Count', 'Comment_Count',   # 观看/点赞/评论计数
    'Interest_Score',                               # 兴趣加权分
    'Days_Since_Last', 'Time_Decay',                # 新鲜度 + 时间衰减
    'User_Activity', 'Blogger_Popularity'           # 用户活跃度 / 博主热度
]


def load_data():
    """读取附件1，重命名列。"""
    df = pd.read_csv('附件1 (Attachment 1).csv',
                     parse_dates=['时间 (Time)'],
                     encoding='utf-8-sig')
    df.columns = ['UserID', 'InteractionType', 'BloggerID', 'Time']
    return df


def make_dataset(df, split_day):
    """
    时间平移构造样本：
      特征窗口 = [DATA_START, split_day) 内的观看/点赞/评论；
      标签     = split_day 当天是否发生【首次】关注。
    返回特征表（保留 UserID/BloggerID 供后续聚合）。
    """
    label_end = split_day + timedelta(days=1)

    feat_df = df[(df['Time'] >= DATA_START) & (df['Time'] < split_day)]
    inter = feat_df[feat_df['InteractionType'].isin([VIEW, LIKE, COMMENT])]

    # 候选对：特征窗口内有过观看/点赞/评论的 (用户, 博主)
    # 排除：特征窗口内已关注过的对（已关注 => 不可能再"新增"关注）
    followed_before = feat_df[feat_df['InteractionType'] == FOLLOW][
        ['UserID', 'BloggerID']].drop_duplicates()
    candidate = inter[['UserID', 'BloggerID']].drop_duplicates()
    candidate = candidate.merge(followed_before, on=['UserID', 'BloggerID'],
                                how='left', indicator=True)
    candidate = candidate[candidate['_merge'] == 'left_only'][['UserID', 'BloggerID']]

    # 特征聚合（仅观看/点赞/评论）
    feats = inter.groupby(['UserID', 'BloggerID']).agg(
        View_Count=('InteractionType', lambda x: (x == VIEW).sum()),
        Like_Count=('InteractionType', lambda x: (x == LIKE).sum()),
        Comment_Count=('InteractionType', lambda x: (x == COMMENT).sum()),
        Last_Interaction=('Time', 'max'),
    ).reset_index()
    feats = feats.merge(candidate, on=['UserID', 'BloggerID'], how='inner')

    # 用户活跃度 / 博主热度（均不含关注）
    feats = feats.merge(inter.groupby('UserID').size().rename('User_Activity'),
                        on='UserID', how='left')
    feats = feats.merge(inter.groupby('BloggerID').size().rename('Blogger_Popularity'),
                        on='BloggerID', how='left')

    # 兴趣分 / 新鲜度 / 时间衰减
    feats['Interest_Score'] = (1 * feats['View_Count']
                               + 2 * feats['Like_Count']
                               + 3 * feats['Comment_Count'])
    feats['Days_Since_Last'] = (split_day - feats['Last_Interaction']).dt.days
    feats['Time_Decay'] = np.exp(-0.1 * feats['Days_Since_Last'])

    # 标签：split_day 当天是否发生关注
    label_pairs = df[(df['Time'] >= split_day) & (df['Time'] < label_end)
                     & (df['InteractionType'] == FOLLOW)][['UserID', 'BloggerID']].drop_duplicates()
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
    """在留出集上评估：默认阈值 0.5 + 最优阈值扫描 + precision@k。"""
    proba = model.predict(xgb.DMatrix(X[FEATURES]))
    yv = y.values

    # ---- 阈值 0.5 ----
    pred05 = (proba >= 0.5).astype(int)
    print(f"===== {name} =====")
    print(f"样本总数={len(y)}  正样本={int(y.sum())}  负样本={int(len(y) - y.sum())}")
    print(f"[阈值=0.5] 正确率={accuracy_score(y, pred05):.4f}  "
          f"AUC={roc_auc_score(y, proba):.4f}  "
          f"精确率={precision_score(y, pred05, zero_division=0):.4f}  "
          f"召回率={recall_score(y, pred05, zero_division=0):.4f}  "
          f"F1={f1_score(y, pred05, zero_division=0):.4f}")

    # ---- 阈值扫描：找 F1 最高的阈值 ----
    thresholds = np.quantile(proba, np.linspace(0, 1, 201))
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        p = (proba >= t).astype(int)
        if p.sum() == 0 or yv[p == 1].sum() == 0:  # 跳过"全判负"或"无命中"的退化阈值
            continue
        f = f1_score(y, p, zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, t
    pred_best = (proba >= best_t).astype(int)
    print(f"[最优阈值={best_t:.4f}] 精确率={precision_score(y, pred_best, zero_division=0):.4f}  "
          f"召回率={recall_score(y, pred_best, zero_division=0):.4f}  F1={best_f1:.4f}")

    # ---- precision@k：取得分最高的 k 个（k=真实正样本数），看命中率 ----
    k = int(y.sum())
    topk = np.argsort(-proba)[:k]
    p_at_k = yv[topk].sum() / k if k > 0 else 0.0
    print(f"[precision@{k}] = {p_at_k:.4f}  (取得分最高的 {k} 个样本的命中率)")

    print("注：AUC 与 precision@k 是最该看的排序指标。\n")


def main():
    df = load_data()

    # ---------- 1. 伪未来留出验证 ----------
    # 训练集：7.11–7.18 特征 -> 预测 7.19 是否关注
    train_df = make_dataset(df, datetime(2024, 7, 19))
    # 验证集：7.11–7.19 特征 -> 预测 7.20 是否关注（7.20 训练时完全不可见 = 伪未来）
    val_df = make_dataset(df, datetime(2024, 7, 20))

    print(f"训练集样本数: {len(train_df)}  正样本: {int(train_df['Label'].sum())}")
    print(f"验证集样本数: {len(val_df)}  正样本: {int(val_df['Label'].sum())}\n")

    model_demo = train_model(train_df, train_df['Label'])
    print(">> 伪未来(7.20)留出验证结果：")
    evaluate(model_demo, val_df, val_df['Label'], "验证集 7.20 (伪未来)")

    # ---------- 2. 概率校准（Platt scaling） ----------
    # 用 demo 模型在验证集(7.20)上的分数，拟合“分数 -> 真实关注概率”的校准器，
    # 解决 scale_pos_weight 导致的概率虚高问题。
    val_proba = model_demo.predict(xgb.DMatrix(val_df[FEATURES]))
    cal = LogisticRegression()
    cal.fit(val_proba.reshape(-1, 1), val_df['Label'])

    # ---------- 3. 最终预测 7.21 ----------
    # 用最后一个可用标签日 7.20 重新训练（特征 7.11–7.19，标签 7.20），
    # 让最终模型用到最近一天的信息。
    final_train = make_dataset(df, datetime(2024, 7, 20))
    model_final = train_model(final_train, final_train['Label'])

    # 预测 7.21（特征 7.11–7.20，7.21 无标签），分数经过校准
    pred_df = make_dataset(df, PREDICT_DATE)
    raw_score = model_final.predict(xgb.DMatrix(pred_df[FEATURES]))
    pred_df['P_follow'] = cal.predict_proba(raw_score.reshape(-1, 1))[:, 1]

    # 期望新增关注 = 每个博主下所有候选对的校准概率之和
    blogger_score = (pred_df.groupby('BloggerID')['P_follow']
                     .sum().sort_values(ascending=False))

    print("===== 问题1 最终结果：预测 7.21 新增关注最多的 Top5 博主 =====")
    top5 = blogger_score.head(5)
    out = pd.DataFrame({'博主ID': top5.index,
                        '预测新增关注数(期望)': top5.values.round(2)})
    print(out.to_string(index=False))
    print(f"\n全平台预测新增关注总数(期望) = {blogger_score.sum():.0f}  "
          f"(7.20 实际新增 {int(val_df['Label'].sum())}，两者量级应接近；"
          f"若仍相差数倍说明校准不足)")

    # 特征重要性（供参考）
    imp = pd.DataFrame({
        'feature': FEATURES,
        'gain': [model_final.get_score(importance_type='gain').get(f, 0) for f in FEATURES],
    }).sort_values('gain', ascending=False)
    print("\n===== 特征重要性 (gain) =====")
    print(imp.to_string(index=False))


if __name__ == '__main__':
    main()
