#!/usr/bin/env bash
# D431 - 영상 서버 종료
PIDF="$HOME/.robot_videos_server.pid"
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  kill "$(cat "$PIDF")" && rm -f "$PIDF" && echo "종료했다"
else
  rm -f "$PIDF"; echo "실행 중이 아니다"
fi
