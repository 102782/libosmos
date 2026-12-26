# 共有ビルド環境: vcvars64 の INCLUDE/LIB/PATH を bash へ + TheRock の hipcc を PATH 先頭へ
# 使い方: . tools/win/env.sh && make WIN=1 ...
VCENV=/c/Users/rocke/AppData/Local/hermes/cache/scratch/vcvars.env
[ -f "$VCENV" ] || powershell -NoProfile -Command "cmd /c C:\Users\rocke\AppData\Local\hermes\cache\scratch\vcenv.bat | Out-File -Encoding ascii $VCENV"
while IFS='=' read -r k v; do
  if [ "$k" = PATH ] || [ "$k" = Path ]; then WINPATH=$v; continue; fi
  export "$k=$v"
done < <(grep -E '^[A-Za-z_][A-Za-z0-9_]*=' "$VCENV")
export PATH="/c/TheRock/build/bin:$(cygpath -p "$WINPATH"):$PATH"
export ROCM=C:/TheRock/build
