# 足球与机器学习 · 模型代码

B 站系列「足球与机器学习」里用到的数据处理和模型代码。

## 第 1 集：预期进球 xG

| 文件 | 内容 |
|---|---|
| `xg/fetch_shots.py` | 下载 StatsBomb 公开数据，整理成射门表（约 45,400 脚运动战射门） |
| `xg/context.py` | 射门瞬间的球员位置（freeze frame）：射门路线上挡着几个人、门将站位 |
| `xg/feature_effects.py` | 各特征的进球率：距离、角度、挡人、射门方式、逼抢（其他条件保持不变） |
| `xg/train.py` | 逻辑回归：手写梯度下降训练，并与 scikit-learn 的结果对照 |
| `xg/data.py` | 读取射门、计算距离和角度特征、训练好的模型 |
| `xg/analysis.py` | 模型评估（AUC、Brier 分数）与 PSxG 模型 |
| `xg/tapin.py` | 推空门那一脚 vs. 传球人自己起脚：功劳全给最后一脚的问题 |
| `xg/moves.py` | 传球与带球的移动记录（下一期预期威胁 xT 用） |

## 运行

```bash
uv sync
uv run python -m xg.fetch_shots      # 下载数据到 data/
uv run python -m xg.context          # 射门瞬间的球员位置
uv run python -m xg.train            # 训练 xG 模型
```

`xg.train` 的输出：

```
44,708 shots, 4,223 goals
gradient descent: loss 0.693 -> 0.268 (within 0.001 after 111 steps)
  w0 intercept             by hand -1.0913   sklearn -1.0913
  w1 distance (per yard)   by hand -0.1015   sklearn -0.1015
  w2 angle (per radian)    by hand +1.5713   sklearn +1.5713
  w3 header                by hand -1.2920   sklearn -1.2919
log loss 0.2676   AUC 0.772
```

## 数据

- [StatsBomb 公开数据](https://github.com/statsbomb/open-data)：射门、射门瞬间的球员位置、StatsBomb xG
- Opta xG / xGOT（[Stats Perform](https://www.statsperform.com/opta/)，经 [FotMob](https://www.fotmob.com) 查询）：25/26 赛季射手数据，不在仓库里

数据本身不在仓库中，运行 `xg.fetch_shots` 下载。
