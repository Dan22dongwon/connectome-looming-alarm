#!/usr/bin/env bash
# D431 - Tailscale 내부 전용 영상 서버 시작 (자동 서비스 등록 없음)
set -euo pipefail
PORT="${1:-8765}"
IP="$(tailscale ip -4 | head -n1)"
[ -n "$IP" ] || { echo "Tailscale IPv4를 못 찾았다"; exit 1; }
PIDF="$HOME/.robot_videos_server.pid"
LOG="$HOME/.robot_videos_server.log"
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "이미 실행 중 (pid $(cat "$PIDF")): http://$IP:$PORT/"; exit 0
fi
nohup /usr/bin/python3 "$(dirname "$0")/robot_video_server.py" --host "$IP" --port "$PORT" \
  >>"$LOG" 2>&1 &
echo $! >"$PIDF"
sleep 1
kill -0 "$(cat "$PIDF")" 2>/dev/null || { echo "시작 실패:"; cat "$LOG"; exit 1; }
echo "실행 중 (pid $(cat "$PIDF")): http://$IP:$PORT/"
