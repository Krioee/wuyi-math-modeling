# -*- coding: utf-8 -*-
"""
question4re.py —— 问题4 修正版
================================
在 question4.py 基础上修正：

修正思路（在 Q3 两段式基础上加"时段"维度，沿用时间平移 + XGBoost + 校准）：
  Part A 在线预测：用户级二分类，"过去7天活动 -> 明天是否在线"。
      滚动时间平移：7.13–7.19 训练，7.20 伪未来验证，7.23 预测。
  Part B 博主推荐：用户-博主级二分类，"历史互动 -> 明天是否互动(点赞/评论/关注)"。
      时间平移：7.19 训练，7.20 验证，7.23 预测。
  Part C 时段预测：对每个 (用户, 博主) 对，用 day 之前所有互动的小时众数预测互动时段
      （"时间习惯"模型），并在 7.20 伪未来上验证时段命中率。
  最终：判为在线 且 交互概率 Top3 的博主 + 各自预测时段；判为不在线则留空。

注意：目标日 7.23 距附件1 结束(7.20)有 3 天空窗(7.21 无数据、7.22 仅附件2且本问只
结合附件1)，故最终预测是一次 3 天外推，比 Q1/Q3 的 1 天外推更不确定。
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
PREDICT_DATE = datetime(2024, 7, 23)

SPECIFIED_USERS = ['U10', 'U1951', 'U1833', 'U26447']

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


# ============ Part A：在线预测 ============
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

        online_users = set(df[(df['Time'] >= day)
                              & (df['Time'] < day + timedelta(days=1))]['UserID'])
        feats['Label'] = feats['UserID'].isin(online_users).astype(int)
        frames.append(feats)
    return pd.concat(frames, ignore_index=True)


# ============ Part B：博主推荐 ============
def make_rec_dataset(df, day):
    """(用户, 博主) 对：历史互动 -> day 当天是否产生互动(点赞/评论/关注)。"""
    day_end = day + timedelta(days=1)
    hist = df[df['Time'] < day]
    hist_inter = hist[hist['InteractionType'].isin([VIEW, LIKE, COMMENT])]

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


# ============ 通用模型工具 ============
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


# ============ Part C：时段预测 ============
def build_hour_map(df, day):
    """对每个 (用户, 博主) 对，用 day 之前所有互动的小时众数作为预测时段。"""
    hist = df[df['Time'] < day].copy()
    hist['Hour'] = hist['Time'].dt.hour
    cnt = hist.groupby(['UserID', 'BloggerID', 'Hour']).size().rename('cnt').reset_index()
    # 每个 (U,B) 取计数最多的小时；并列时 idxmax 取更早的小时
    pred = cnt.loc[cnt.groupby(['UserID', 'BloggerID'])['cnt'].idxmax()]
    return pred[['UserID', 'BloggerID', 'Hour']].rename(columns={'Hour': 'Pred_Hour'})


def evaluate_hour(df, day):
    """伪未来验证：day 当天有互动的对，预测时段与实际时段(众数)的命中率。"""
    day_end = day + timedelta(days=1)
    actual = df[(df['Time'] >= day) & (df['Time'] < day_end)].copy()
    if actual.empty:
        return None
    actual['Hour'] = actual['Time'].dt.hour
    ac = actual.groupby(['UserID', 'BloggerID', 'Hour']).size().rename('cnt').reset_index()
    ac = ac.loc[ac.groupby(['UserID', 'BloggerID'])['cnt'].idxmax()]
    ac = ac[['UserID', 'BloggerID', 'Hour']].rename(columns={'Hour': 'Actual_Hour'})

    pred = build_hour_map(df, day)
    m = ac.merge(pred, on=['UserID', 'BloggerID'], how='inner')
    if m.empty:
        return None
    hit = (m['Pred_Hour'] == m['Actual_Hour']).mean()
    return hit, len(m)


def main():
    df = load_data()

    # ============ Part A：在线预测 ============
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

    online_pred = online_pred.copy()
    online_pred['P_online'] = model_online.predict(xgb.DMatrix(online_pred[ONLINE_FEATURES]))
    online_pred['P_online_cal'] = cal_online.predict_proba(
        online_pred['P_online'].values.reshape(-1, 1))[:, 1]

    # ============ Part B：博主推荐 ============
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
    # P_interact 是排序分（非真实概率），仅用于选 Top3，见注释
    rec_pred['P_interact'] = model_rec.predict(xgb.DMatrix(rec_pred[REC_FEATURES]))

    # ============ Part C：时段预测 ============
    print("=" * 60)
    print("Part C：时段预测（时间习惯）")
    print("=" * 60)
    hour_hit = evaluate_hour(df, datetime(2024, 7, 20))
    if hour_hit:
        hit_rate, n = hour_hit
        print(f"[时段命中率 7.20] = {hit_rate:.4f}  "
              f"(样本 {n} 对；24 小时随机基线约 {1/24:.4f})")
    else:
        print("[时段命中率] 无样本，跳过")
    print()

    # 预测 7.23 各 (用户,博主) 的互动时段（用 7.11–7.20 全部历史）
    hour_map = build_hour_map(df, PREDICT_DATE)

    # ============ 组合输出 ============
    print("=" * 60)
    print("问题4 最终结果：指定用户 7.23 在线与博主推荐(含时段)")
    print("=" * 60)
    rows = []
    for user in SPECIFIED_USERS:
        ou = online_pred[online_pred['UserID'] == user]
        if ou.empty:
            rows.append({'用户ID': user, '在线概率': '', '判定': '不在线(无近期活动)',
                         '博主ID1': '', '时段1': '', '博主ID2': '', '时段2': '',
                         '博主ID3': '', '时段3': ''})
            continue
        p_online = float(ou['P_online_cal'].iloc[0])
        if p_online < t_online:
            rows.append({'用户ID': user, '在线概率': f"{p_online:.4f}", '判定': '不在线',
                         '博主ID1': '', '时段1': '', '博主ID2': '', '时段2': '',
                         '博主ID3': '', '时段3': ''})
            continue
        ru = rec_pred[rec_pred['UserID'] == user].sort_values('P_interact', ascending=False).head(3)
        ru = ru.merge(hour_map[['UserID', 'BloggerID', 'Pred_Hour']],
                      on=['UserID', 'BloggerID'], how='left')
        top3 = ru.to_dict('records')
        row = {'用户ID': user, '在线概率': f"{p_online:.4f}", '判定': '在线'}
        for i in range(3):
            if i < len(top3):
                b = top3[i]['BloggerID']
                h = top3[i].get('Pred_Hour')
                h = int(h) if pd.notna(h) else None
                row[f'博主ID{i + 1}'] = b
                row[f'时段{i + 1}'] = f"{h:02d}:00-{h + 1:02d}:00" if h is not None else ''
            else:
                row[f'博主ID{i + 1}'] = ''
                row[f'时段{i + 1}'] = ''
        rows.append(row)

    result_df = pd.DataFrame(rows)
    print(result_df.to_string(index=False))

    # 各在线用户 Top3 详情（供参考）
    print("\n在线用户 Top3 推荐博主及预测时段:")
    for user in SPECIFIED_USERS:
        if not any(r['用户ID'] == user and r['判定'] == '在线' for r in rows):
            continue
        ru = rec_pred[rec_pred['UserID'] == user].sort_values('P_interact', ascending=False).head(3)
        ru = ru.merge(hour_map[['UserID', 'BloggerID', 'Pred_Hour']],
                      on=['UserID', 'BloggerID'], how='left')
        ru['时段'] = ru['Pred_Hour'].apply(
            lambda h: f"{int(h):02d}:00-{int(h) + 1:02d}:00" if pd.notna(h) else '')
        print(f"\n{user}:")
        print(ru[['BloggerID', '时段', 'P_interact']].round(4).to_string(index=False))

    print("\n注：P_interact 为排序分(非真实概率)，仅用于选 Top3；时段为历史互动小时众数。")


if __name__ == '__main__':
    main()
