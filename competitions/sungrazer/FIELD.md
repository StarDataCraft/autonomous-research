# SOHO 星场与双相机复核 / Star field and dual-camera audit

[汇总与输入哈希 / Summary and input hashes](field_audit.json) · [NASA](https://soho.nascom.nasa.gov/data/REPROCESSING/Completed/) · [NRL](https://sungrazer.nrl.navy.mil/plain-text-reports)

## 中文

2026-12-17 UTC 快照包含 64 张 C2 与 63 张 C3，各新增三张，分别截至 09:36、09:30。C2 用七个重叠窗口各取十二帧拟合、四帧续查。70 条轨迹中一条获三帧近邻亮峰支持，末帧未获支持。C3 最新 28 帧无严格触发。结合上次 148 帧回放和这次的短窗口，在 C2 起点前三小时内结束、至少五帧的 60 条 C3 轨迹中，没有同时满足 8 像素及每小时 4 像素速度差的匹配。最近位置差 65.71 像素。轨迹有重叠，不能当作独立样本。

将 C2 十二帧拟合直线投回 C3，限此前五小时、距日心 105–380 像素，只有四帧可用。沿预测路径取 7×7 邻域截断峰值均值 2.57，在含 71 条同半径旋转对照的 72 条路径中排第十。投影受加速度与遮挡影响，无法确认同一目标。NRL 实时报表请求失败，缓存只解析到 15 条报告，最新报告编号日期为 12 月 16 日，查重未完成。未报送。下一步用 09:36 后独立 C2 观测验证，坐标只存本地。

星场模型对间隔九帧的亮点位移投票，14 组中位速度为每小时 (2.778, 0) 像素，速度向量距中位数的中位距离 0.051 像素/小时。上次降级的六条轨迹速度偏差 0.147–0.528 像素/小时，支持共同漂移解释。模型是全场平移近似，不能仅凭速度确定恒星身份。历史目录重测旧关联规则，同目标 40/44 通过，时间平移的错配 41/1892 也通过。历史测试允许两种偏移取优，本次使用太阳圆环定位，结果不能直接折算为本次置信度。

## English

The 17 December 2026 UTC snapshot has 64 C2 and 63 C3 images, three new per camera, ending at 09:36 and 09:30 respectively. Seven overlapping C2 windows fit twelve frames and reserve four. One of 70 tracks had support in three follow-up exposures and missed the last. No strict C3 trigger occurred in the latest 28 frames. Combining the prior 148-frame replay with this short run gave 60 overlapping C3 tracks with at least five forecasts ending within three hours before the C2 start. None met both 8 px and 4 px/h tolerances. Nearest separation was 65.71 px.

Linear back-projection over five hours at radii 105–380 px left four usable C3 images. Mean clipped 7×7 peak contrast was 2.57, ranking tenth among 72 paths including 71 equal-radius rotations. Acceleration and occultation limit this check. Identity is unresolved. The live NRL feed failed and the 15 parsed cached reports ended December 16. Novelty remains unchecked. No submission. Follow up privately on C2 frames after 09:36.

Fourteen nine-frame-lag displacement votes yielded median C3 motion (2.778, 0) px/h with median vector deviation 0.051 px/h. Six previously demoted tracks differed by 0.147–0.528 px/h, consistent with common drift. Translation alone cannot establish stellar identity. Historical catalog replay accepted 40/44 true pairs and 41/1892 time-shifted mismatches using the better of two offsets. The current overlay-based alignment differs, so these rates do not quantify this candidate's confidence.

## 本地复测 / Local replay

Use the listed JPEGs in D/c2 and D/c3. Supply historical NRL coordinate files in ARCHIVE and the prior private 148-frame stream cache in PRIOR. Keep raw outputs private. Run from this directory.

~~~sh
python -m unittest
python camera_scan.py "$D/c2" > c2-private.json
python projected.py "$D" c2-private.json
python -c 'import json;print(json.dumps(json.load(open("field_audit.json"))["stellar"]))' > field.json
mkdir -p "$D/latest"
for f in $(ls "$D"/c3/*.jpg | tail -28); do ln -s "$(realpath "$f")" "$D/latest/"; done
python stream.py "$D/latest" c3-private.json
python identity.py "$D" "$ARCHIVE" c2-private.json field.json "$PRIOR" c3-private.json
python check_feed.py c2-private.json "$NRL_HTML"
~~~
