# 共有ビルド環境: vcvars64 の INCLUDE/LIB/PATH を bash へ + TheRock の hipcc を PATH 先頭へ
# 使い方: . tools/win/env.sh && make WIN=1 ...
SCRATCH="${LOCALAPPDATA:-${USERPROFILE:-$HOME}/AppData/Local}/hermes/cache/scratch"  # set -u 対応: 両方無いシェルは HOME 扱い
SCRATCH="${SCRATCH//\\//}"
VCENV="$SCRATCH/vcvars.env"
[ -f "$VCENV" ] || powershell -NoProfile -Command "cmd /c \"$SCRATCH\\vcenv.bat\" | Out-File -Encoding ascii $(cygpath -w "$VCENV")"
while IFS='=' read -r k v; do
  if [ "$k" = PATH ] || [ "$k" = Path ]; then WINPATH=$v; continue; fi
  export "$k=$v"
done < <(grep -E '^[A-Za-z_][A-Za-z0-9_]*=' "$VCENV")
export PATH="/c/TheRock/build/bin:$(cygpath -p "$WINPATH"):$PATH"
export ROCM=C:/TheRock/build
