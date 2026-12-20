# C3 坐标盲测与自动续查 / Coordinate-blind replay and follow-up

[预设方案 / Protocol](BLIND_PLAN.md) · [历史预测及图像哈希 / Predictions and hashes](fine_results.json)

## 中文

原定 14 个目录请求均返回 503。补充组采用此前因不足 18 帧被排除的 15 颗已知彗星，每颗只用前 12 个 C3 目录时刻。检测时不读取坐标，保存预测后按 12 帧位置误差中位数不超过 5 像素评分。此实验检验同窗检出能力。不是未来帧预测。

原时序中位模板和奇偶帧交叉模板，各自搭配整数或亚像素搜索，四组前 20 均为 0/15。亚像素阶段以双线性插值细化前 100 个局部峰，位置步长 0.5 像素、速度步长 0.75 像素/小时。网格速度上限 14 像素/小时，不能覆盖所有轨迹。

看过结果后改用多帧亮峰配对产生候选，前十检出 13/15，第一名 11/15。叠加交叉模板与亚像素直线重排后前十仍为 13/15，第一名降至 9/15。不能当作盲测成绩。仅 1813 和 1881 满足预设低对比度条件（目录位置邻域 3×3 峰值中位数小于 3），两例均漏检。保留配对原排序。

12 月 17 日两条轨迹各补查十帧，C2 有 2 次近邻支持，C3 有 9 次。C3 沿原路径再查 14 帧支持 12 次，但去星后局部路径排名从首段 1/81 降到 26/81。18 条可解析报告中未找到同刻近邻，清单可能不完整。没有确认发现。12 月 19 日的初筛见[独立记录](RUN_20261220.md)。

## English

All 14 initial catalog requests returned HTTP 503. The fallback set contains 15 known objects excluded from the prior 18-frame benchmark. Search used the first twelve C3 timestamps without coordinates. Success requires median in-window position error at most five pixels. All four combinations of median or alternating-frame templates with integer or subpixel stacking scored 0/15 in the top 20. Refinement uses bilinear samples at 0.5 px and 0.75 px/h increments around the 100 strongest grid peaks. The coarse grid caps speed at 14 px/h.

After inspection, paired peaks recovered 13/15 in the top ten. Reranking with the split template and subpixel linear fit reduced first-place matches from 11 to 9. This exploratory result needs fresh evaluation. Both low-contrast cases (1813 and 1881) were missed.

December 17 follow-up gave 2/10 C2 and 9/10 C3 peak supports. C3 added 12/14 but its star-subtracted local rank weakened from 1/81 to 26/81. No close timed match among 18 parsed reports establishes neither novelty nor identity. No claim was filed.

## 运行 / Run

Use private working files. Restore missing inputs from the exact FIELD snapshot using camera_scan.py and the earlier-window deep_stack.py run in DEEP.md. Never silently substitute other epochs. The original six-hour horizon has elapsed. Check newer windows separately with forward.py and keep private coordinates outside Git.

~~~sh
python -m unittest
python auto_follow.py /tmp/next /tmp/now2.json /tmp/deepB /tmp/private_follow.json
python residual_follow.py /tmp/private_follow.json
python blind.py /tmp/blindnew
python blind_grade.py /tmp/blindnew /tmp/scored-new
python rescue_stack.py /tmp/blindnew /tmp/scored-new /tmp/rescored-new
~~~

For the fallback run, call blind.predict(root, ID) for each key in fine_results.json with the NRL files cached under those IDs. Run blind_grade and rescue_stack using isolated directories. The two exploratory ranks appear in the exploratory array, original then refined.
