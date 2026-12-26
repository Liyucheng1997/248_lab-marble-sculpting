#!/bin/bash
# 并行截图：tools/shots.sh 目录 "名=查询@帧" ...（每批 3 个进程，避免显存过载）
out=$1; shift
printf '%s\0' "$@" | xargs -0 -P 3 -I{} timeout 100 python tools/shot.py "$out" "{}" 2>&1 | grep -v -E "404|powerPreference"
