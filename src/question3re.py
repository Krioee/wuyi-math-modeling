# -*- coding: utf-8 -*-
"""
思路（沿用 Q1/Q2 的时间平移 + XGBoost + 校准）：
  Part A 在线预测：用户级二分类，"过去7天活动 -> 明天是否在线"。
      滚动时间平移：7.13–7.19 训练，7.20 伪未来验证，7.21 预测。
  Part B 博主推荐：用户-博主级二分类，"历史互动 -> 明天是否互动(点赞/评论/关注)"。
      时间平移：7.19 训练，7.20 验证，7.21 预测。
  最终：判为在线 且 交互概率 Top3 的博主作为推荐；判为不在线则留空。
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
PREDICT_DATE = datetime(2024, 7, 21)

SPECIFIED_USERS = ['U9', 'U22405', 'U16', 'U48420']

# Part A：在线预测特征（用户级，过去7天活动）
ONLINE_FEATURES = [
    'active_days',       # 过去7天活跃天数
    'total_actions',     # 过去7天总互动次数
    'recent_ratio',      # 近3天互动占比（趋势）
    'engage_diversity',  # 互动类型多样性（1-4）
    'focus_ratio',       # 关注行为占比
    'blogger_count',     # 互动博主数
]

# Part B：博主推荐特征（用户-博主级，历史互动）
REC_FEATURES = [
    'Hist_View', 'Hist_Like', 'Hist_Comment', 'Hist_Follow',
    'Interest_Score', 'Days_Since_Last', 'Time_Decay',
    'User_Activity', 'Blogger_Popularity',
]


def load_data():
    df = pd.read_csv('附件1 (Attachment 1).csv',
                     parse_dates=['时间 (Time)'], encoding='utf-8-sig')
    df.columns = ['UserID', 'InteractionType', 'BloggerID', 'Time']
    return df


#  Part A：在线预测 
def build_online_dataset(df, days):
    """对多个日期滚动构造：用户过去7天活动 -> 当天是否在线。"""
    frames = []
    for day in days:
        window_start = day - timedelta(days=7)
        past = df[(df['Time'] >= window_start) & (df['Time'] < day)]
        if past.empty:
            continue

        feats = past.groupby('UserID').agg(
            active_days=('Time', 'nunique'),
            total_actions=('InteractionType', 'count'),
            recent_ratio=('Time', lambda x:
                          (x >= (day - timedelta(days=3))).sum() / len(x)),
            engage_diversity=('InteractionType', 'nunique'),
            focus_ratio=('InteractionType', lambda x:
                         (x == FOLLOW).sum() / (len(x) + 1e-9)),
            blogger_count=('BloggerID', 'nunique'),
        ).reset_index()

        # 当天在线用户（有任何行为即在线）
        online_users = set(df[(df['Time'] >= day)
                              & (df['Time'] < day + timedelta(days=1))]['UserID'])
        feats['Label'] = feats['UserID'].isin(online_users).astype(int)
        frames.append(feats)
    return pd.concat(frames, ignore_index=True)


#  Part B：博主推荐 
def make_rec_dataset(df, day):
    """(用户, 博主) 对：历史互动 -> day 当天是否产生互动(点赞/评论/关注)。"""
    day_end = day + timedelta(days=1)
    hist = df[df['Time'] < day]
    hist_inter = hist[hist['InteractionType'].isin([VIEW, LIKE, COMMENT])]

    # 候选对：历史有过观看/点赞/评论的 (用户, 博主)
    candidate = hist_inter[['UserID', 'BloggerID']].drop_duplicates()

    feats = hist.groupby(['UserID', 'BloggerID']).agg(
        Hist_View=('InteractionType', lambda x: (x == VIEW).sum()),
        Hist_Like=('InteractionType', lambda x: (x == LIKE).sum()),
        Hist_Comment=('InteractionType', lambda x: (x == COMMENT).sum()),
        Hist_Follow=('InteractionType', lambda x: (x == FOLLOW).sum()),
        Last_Interaction=('Time', 'max'),
    ).reset_index()
    feats = feats.merge(candidate, on=['UserID', 'BloggerID'], how='inner')

    feats['Interest_Score'] = (1 * feats['Hist_View']
                               + 2 * feats['Hist_Like']
                               + 3 * feats['Hist_Comment'])
    feats['Days_Since_Last'] = (day - feats['Last_Interaction']).dt.days
    feats['Time_Decay'] = np.exp(-0.1 * feats['Days_Since_Last'])

    feats = feats.merge(hist_inter.groupby('UserID').size().rename('User_Activity'),
                        on='UserID', how='left')
    feats = feats.merge(hist_inter.groupby('BloggerID').size().rename('Blogger_Popularity'),
                        on='BloggerID', how='left')
    feats[['User_Activity', 'Blogger_Popularity']] = \
        feats[['User_Activity', 'Blogger_Popularity']].fillna(0)

    # 标签：day 当天是否产生互动（点赞/评论/关注，不含观看）
    label = df[(df['Time'] >= day) & (df['Time'] < day_end)
               & (df['InteractionType'].isin([LIKE, COMMENT, FOLLOW]))][
        ['UserID', 'BloggerID']].drop_duplicates()
    label['Label'] = 1
    feats = feats.merge(label, on=['UserID', 'BloggerID'], how='left')
    feats['Label'] = feats['Label'].fillna(0).astype(int)
    return feats


#  通用模型工具 
def train_xgb(X, y, feature_cols, num_round=300):
    dtrain = xgb.DMatrix(X[feature_cols], label=y, feature_names=feature_cols)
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


def evaluate(model, X, y, feature_cols, name):
    proba = model.predict(xgb.DMatrix(X[feature_cols]))
    pred05 = (proba >= 0.5).astype(int)
    print(f"===== {name} =====")
    print(f"样本总数={len(y)}  正样本={int(y.sum())}  负样本={int(len(y) - y.sum())}")
    print(f"[阈值=0.5] 正确率={accuracy_score(y, pred05):.4f}  "
          f"AUC={roc_auc_score(y, proba):.4f}  "
          f"精确率={precision_score(y, pred05, zero_division=0):.4f}  "
          f"召回率={recall_score(y, pred05, zero_division=0):.4f}  "
          f"F1={f1_score(y, pred05, zero_division=0):.4f}")
    k = int(y.sum())
    topk = np.argsort(-proba)[:k]
    p_at_k = y.values[topk].sum() / k if k > 0 else 0.0
    print(f"[precision@{k}] = {p_at_k:.4f}")
    print()
    return proba


def calibrate_and_threshold(raw_proba, y):
    """拟合 Platt 校准器，并在校准概率上找 F1 最优阈值。"""
    cal = LogisticRegression()
    cal.fit(raw_proba.reshape(-1, 1), y)
    cal_proba = cal.predict_proba(raw_proba.reshape(-1, 1))[:, 1]
    yv = y.values
    best_t, best_f1 = 0.5, -1.0
    for t in np.quantile(cal_proba, np.linspace(0, 1, 201)):
        p = (cal_proba >= t).astype(int)
        if p.sum() == 0 or yv[p == 1].sum() == 0:
            continue
        f = f1_score(y, p, zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, t
    return cal, best_t


def main():
    df = load_data()

    #  Part A：在线预测 
    print("=" * 60)
    print("Part A：在线预测（用户级）")
    print("=" * 60)
    train_days = [datetime(2024, 7, d) for d in range(13, 20)]  # 7.13–7.19
    online_train = build_online_dataset(df, train_days)
    online_val = build_online_dataset(df, [datetime(2024, 7, 20)])
    online_pred = build_online_dataset(df, [PREDICT_DATE])

    print(f"在线训练样本: {len(online_train)}  正样本: {int(online_train['Label'].sum())}")
    print(f"在线验证样本: {len(online_val)}  正样本: {int(online_val['Label'].sum())}\n")

    model_online = train_xgb(online_train, online_train['Label'], ONLINE_FEATURES)
    print(">> 在线预测 伪未来(7.20)验证：")
    val_raw = evaluate(model_online, online_val, online_val['Label'],
                       ONLINE_FEATURES, "在线 7.20 (伪未来)")

    cal_online, t_online = calibrate_and_threshold(val_raw, online_val['Label'])
    print(f"[在线判定阈值(校准后)] = {t_online:.4f}\n")

    # 预测 7.21 在线概率（校准后）
    online_pred = online_pred.copy()
    online_pred['P_online'] = model_online.predict(xgb.DMatrix(online_pred[ONLINE_FEATURES]))
    online_pred['P_online_cal'] = cal_online.predict_proba(
        online_pred['P_online'].values.reshape(-1, 1))[:, 1]

    #  Part B：博主推荐 
    print("=" * 60)
    print("Part B：博主推荐（用户-博主级）")
    print("=" * 60)
    rec_train = make_rec_dataset(df, datetime(2024, 7, 19))
    rec_val = make_rec_dataset(df, datetime(2024, 7, 20))
    rec_pred = make_rec_dataset(df, PREDICT_DATE)

    print(f"推荐训练样本: {len(rec_train)}  正样本: {int(rec_train['Label'].sum())}")
    print(f"推荐验证样本: {len(rec_val)}  正样本: {int(rec_val['Label'].sum())}\n")

    model_rec = train_xgb(rec_train, rec_train['Label'], REC_FEATURES)
    print(">> 推荐 伪未来(7.20)验证：")
    evaluate(model_rec, rec_val, rec_val['Label'], REC_FEATURES, "互动 7.20 (伪未来)")

    rec_pred = rec_pred.copy()
    # 注意：P_interact 是 XGBoost binary:logistic 的原始输出（0~1）。
    # 因 scale_pos_weight 抬高了少数类权重，此值整体虚高，【不能当作真实概率读】。
    # 它只是排序分：大小关系可信（用于选 Top3），绝对值不代表"明天会互动的概率"。
    # 若需要真实概率，须像 Part A 一样再做 Platt 校准（排名不变，仅量级回落）。
    rec_pred['P_interact'] = model_rec.predict(xgb.DMatrix(rec_pred[REC_FEATURES]))

    #  组合输出 
    print("=" * 60)
    print("问题3 最终结果：指定用户 7.21 在线与博主推荐")
    print("=" * 60)
    rows = []
    for user in SPECIFIED_USERS:
        ou = online_pred[online_pred['UserID'] == user]
        if ou.empty:
            rows.append({'用户ID': user, '在线概率': '', '判定': '不在线(无近期活动)',
                         '博主ID1': '', '博主ID2': '', '博主ID3': ''})
            continue
        p_online = float(ou['P_online_cal'].iloc[0])
        if p_online < t_online:
            rows.append({'用户ID': user, '在线概率': f"{p_online:.4f}", '判定': '不在线',
                         '博主ID1': '', '博主ID2': '', '博主ID3': ''})
            continue
        ru = rec_pred[rec_pred['UserID'] == user].sort_values('P_interact', ascending=False).head(3)
        top3 = ru['BloggerID'].tolist() if not ru.empty else []
        rows.append({'用户ID': user, '在线概率': f"{p_online:.4f}", '判定': '在线',
                     '博主ID1': top3[0] if len(top3) > 0 else '',
                     '博主ID2': top3[1] if len(top3) > 1 else '',
                     '博主ID3': top3[2] if len(top3) > 2 else ''})
    result_df = pd.DataFrame(rows)
    print(result_df.to_string(index=False))

    # 各在线用户 Top3（供参考）。下面一列 P_interact 是排序分，非真实概率。
    print("\n在线用户 Top3 推荐博主及交互排序分(非真实概率):")
    for user in SPECIFIED_USERS:
        if not any(r['用户ID'] == user and r['判定'] == '在线' for r in rows):
            continue
        ru = rec_pred[rec_pred['UserID'] == user].sort_values('P_interact', ascending=False).head(3)
        if ru.empty:
            continue
        print(f"\n{user}:")
        print(ru[['BloggerID', 'P_interact']].round(4).to_string(index=False))

    # 在线模型特征重要性
    imp = pd.DataFrame({
        'feature': ONLINE_FEATURES,
        'gain': [model_online.get_score(importance_type='gain').get(f, 0) for f in ONLINE_FEATURES],
    }).sort_values('gain', ascending=False)
    print("\n在线预测 特征重要性 (gain):")
    print(imp.to_string(index=False))


if __name__ == '__main__':
    main()
