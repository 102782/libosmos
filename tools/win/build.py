# Windows (MSVC) build for libosmos — the flag set proven in WIN-4.1/.2 sweeps.
# Usage: python tools/win/build.py [api|tests]   (default: api)
# Env: VCToolsInstallDir / WindowsSdkDir / WindowsSdkVersion if vcvars-ish values differ from the defaults.
import glob, os, subprocess, sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(REPO)
MSVC = os.environ.get("VCToolsInstallDir",
                      r"C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/MSVC/14.50.35717").replace("\\", "/")
SDK = os.environ.get("WindowsSdkDir", r"C:/Program Files (x86)/Windows Kits/10").replace("\\", "/")
SDKV = os.environ.get("WindowsSdkVersion", "10.0.26100.0")
BIN, ODIR = MSVC + "/bin/Hostx64/x64", "build/msvc"
env = dict(os.environ,
           INCLUDE=";".join([MSVC + "/include"] + [SDK + "/Include/" + SDKV + s for s in ("/ucrt", "/um", "/shared")]),
           LIB=";".join([MSVC + "/lib/x64"] + [SDK + "/Lib/" + SDKV + s for s in ("/ucrt/x64", "/um/x64")]))
INCS = ["-Iinclude", "-Isrc/model", "-Isrc/mem", "-Isrc/port", "-Ikernels",
        "-Ithird_party/libevt/include", "-Ithird_party/stb", "-Itools/api", "-Isrc/text"]
FLAGS = ["-c", "-nologo", "-O2", "-fp:precise", "-std:c17", "-W3", "-utf-8", "-experimental:c11atomics", "-D_USE_MATH_DEFINES", "-FIport.h"]

def sh(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="cp932", errors="replace", env=env)
    return p.returncode, p.stdout + p.stderr

def compile_all(files):
    os.makedirs(ODIR, exist_ok=True)
    objs, fails = [], {}
    for f in files:
        obj = ODIR + "/" + f[:-2].replace("/", "_").replace("\\", "_") + ".obj"
        arch = ["-arch:AVX512"] if os.path.basename(f) in ("q8.c", "lane.c", "par.c") else []
        rc, out = sh([BIN + "/cl.exe"] + FLAGS + arch + INCS + ["-Fo" + obj, f])
        # WIN-13.2/WP1（L-8）: fails は dict なので .append() は失敗時に必ず AttributeError を投げて原因を隠した
        if rc == 0:
            objs.append(obj)
        else:
            fails[f] = out[:400]
    print("objs:", len(objs), "fails:", len(fails))
    for f, out in list(fails.items())[:3]:
        print("FAIL", f, "\n", out)
    return objs, fails

lib_files = [f for f in glob.glob("src/**/*.c", recursive=True)
             if "hip_" not in os.path.basename(f) and os.path.basename(f) != "cuda_slots.c"] \
            + [f for f in glob.glob("third_party/libevt/src/**/*.c", recursive=True)
               if os.path.basename(os.path.dirname(f)) != "scheduler" or os.path.basename(f) != "engine.c"]
               # shortcut: libevt scheduler/engine.c clashes with tools/api's engine_run/stop/destroy (LNK2005), WIN-5 relink

target = sys.argv[1] if len(sys.argv) > 1 else "api"
if target == "api":
    objs, fails = compile_all(lib_files + glob.glob("tools/api/*.c"))
    if not fails:
        os.makedirs("bin", exist_ok=True)
        out = "bin/osmos-api.exe"
        rc, txt = sh([BIN + "/link.exe", "/nologo", "/OUT:" + out] + objs + ["ws2_32.lib"])
        print("link", out, "rc", rc)
        if txt.strip():
            print(txt[:2500])
        for arg in ("--help", "--version"):
            r2 = subprocess.run([os.path.abspath(out), arg], capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=30)
            print("RUN", arg, "rc", r2.returncode, (r2.stdout + r2.stderr)[:200].replace("\n", " | "))
else:  # tests: every tests/*.c against the lib objects, then run each
    lib_objs, fails = compile_all(lib_files)
    os.makedirs("bin/msvc", exist_ok=True)
    passed = failed = 0
    for f in sorted(glob.glob("tests/*.c")):
        name = os.path.basename(f)[:-2]
        exe = "bin/msvc/" + name + ".exe"
        objs, f2 = compile_all([f])
        if f2 or objs != [ODIR + "/tests_" + name + ".obj"]:
            failed += 1
            print("BUILD-FAIL", name)
            continue
        rc, txt = sh([BIN + "/link.exe", "/nologo", "/OUT:" + exe, objs[0]] + lib_objs + ["ws2_32.lib"])
        if rc != 0:
            failed += 1
            print("LINK-FAIL", name, txt[:300].replace("\n", " | "))
            continue
        try:
            r2 = subprocess.run([os.path.abspath(exe)], capture_output=True, timeout=120)
            if r2.returncode == 0:
                passed += 1
            else:
                failed += 1
                print("RUN-FAIL", name, "rc", r2.returncode,
                      (r2.stdout + r2.stderr).decode("utf-8", "replace")[-200:])
        except subprocess.TimeoutExpired:
            failed += 1
            print("TIMEOUT", name)
    print("tests pass:", passed, "fail:", failed)
