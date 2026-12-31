#!/usr/bin/env bash
# WIN-13.6(WP5): ソケット修正の前後 A/B で TTFT・トークン間隔を測る（AC#3、回帰なしの確認）。
# 先生の PowerShell で（gufo を閉じてから）:
#   & "C:\Program Files\Git\bin\bash.exe" -lc "cd ~/ghq/github.com/102782/libosmos && bash tools/win/wp5-ttft.sh"
# 前=port ソケット系を HEAD（修正前）へ戻して計測、後=現在の作業ツリーで計測。ログ build/wp5-ttft-{before,after}-*.log。
set -u
cd "$(dirname "$0")/../.."
. tools/win/env.sh
FILES="src/port/port_win.c src/port/port.h src/port/sys/socket.h"
STAMP=$(date +%Y%m%d-%H%M)
run() { # $1=ラベル
  echo "== [$1] build $(date +%H:%M:%S)"
  make WIN=1 api serve || { echo "build failed ($1)"; exit 1; }
  echo "== [$1] probe $(date +%H:%M:%S)"
  python3 tools/win/wp5-ttft.py 2>&1 | tee "build/wp5-ttft-$1-$STAMP.log"
}
git stash push -- $FILES || { echo "stash failed"; exit 1; }
run before
git stash pop || { echo "stash pop failed — files still stashed"; exit 1; }
run after
echo "== done build/wp5-ttft-{before,after}-$STAMP.log"
