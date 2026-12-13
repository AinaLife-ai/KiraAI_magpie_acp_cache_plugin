#!/bin/sh
# 自检（与克隆目录名无关）
#
# 用法：
#   KIRAAI_ROOT=/path/to/KiraAI sh run_tests.sh      # 推荐：3.2.0 / 3.4.2 / 3.5.0 各跑一遍
#
# 没给 KIRAAI_ROOT 时会按仓库相对位置自动探测（放在 <KiraAI>/data/plugins/ 下时可用）。
set -e
cd "$(dirname "$0")"
[ -d data ] || mkdir -p data

fail=0
echo "── 主套件（22+1）──"
python3 tests/test_acp_cache.py || fail=1
echo "── 读侧（3.5.0 TokenUsage 端到端）──"
python3 tests/test_stream_usage_read_35.py || fail=1
[ "$fail" -eq 0 ] && echo "ALL PASSED" || echo "SOME FAILED"
exit $fail
