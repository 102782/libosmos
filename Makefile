CC := gcc
# -MMD -MP: each object's headers recorded (build/*.d), so a changed header rebuilds what includes it
DEPFLAGS = -MMD -MP
CFLAGS = -Wall -Wextra -Werror -Iinclude -Isrc/model -Isrc/mem -O2 -g
LDLIBS := -lpthread -lm

AR := ar

SRC_DIR  := src
TEST_DIR := tests
OBJ_DIR  := build
BIN_DIR  := bin
LIB_DIR  := lib

# the Windows host build (WIN-4.3): make WIN=1 api - cl with the flag set the WIN-4.1/.2 sweeps proved
# (tools/win/build.py), its INCLUDE/LIB from vcvars in the environment. the GPU side (hipcc, HIP objects,
# the GPU's tests) stays the Linux build's until WIN-5.
# shortcut: DEPFLAGS' -MMD header tracking is gcc's, so a changed header misses a rebuild under WIN=1;
# add /deps handling if that bites.
WIN ?= 0
ifeq ($(WIN),1)
CC := cl
AR := lib
ARFLAGS := /NOLOGO
AR_OUT := /OUT:
DEPFLAGS :=
# WIN-13.2/WP1（変更4）: cl には -MMD 相当が無い。ヘッダが変わったら全ホストオブジェクトを再ビルドする
# （/sourceDependencies の変換仕組みは作らない。再ビルド時間が問題になった時点で検討）。
ifeq ($(WIN),1)
$(OBJS) $(EVT_OBJS) $(SERVE_OBJS) $(API_OBJS): $(shell find include src tools/api tools/serve -name '*.h')
endif
CFLAGS = -nologo -O2 -fp:precise -std:c17 -W3 -utf-8 -experimental:c11atomics -D_USE_MATH_DEFINES -FIport.h \
         -Iinclude -Isrc/model -Isrc/mem -Isrc/port -Ikernels
LDLIBS := ws2_32.lib
FPC :=      # cl never contracts across statements: the Linux build's -ffp-contract=off has no twin (WIN-5's parity tests check)
CPU_ARCH := -arch:AVX512
STB_CFLAGS := -Ithird_party/stb
OBJOUT := -Fo
EXELOUT := -Fe
HIP_EXELOUT := -o
EXE := .exe
LIB_LINK := $(LIB_DIR)/libosmos.a
# WIN-5.1: the HIP side compiles through hipcc.exe too (cl chokes on hip's vector_size headers - probe 2026-12-25);
# ROCM's default here is the full-SDK checkout - the pip shim's hipcc.exe exits 127 silently under sh (WIN-1).
ROCM ?= C:/TheRock/build
HIPCC_EXE := .exe
# archives passed directly: lld-link won't resolve -l to the .a names (WIN-3), and hsa_* imports come out of
# amdhip64.lib itself - there is no hsa-runtime64.lib here (WIN-2). -Xlinker is mandatory: with --offload-arch
# set, the clang driver feeds every bare input (any .a/.lib) into the gfx device-compile action and chokes on
# binary archives; ws2_32.lib covers the winsock imports of the engine objects linked into .hip tests (WIN-5.1)
GPU_LINK = -Xlinker $(HIP_LIB) -Xlinker $(LIBARCHIVE) -Xlinker $(ROCM)/lib/amdhip64.lib -Xlinker ws2_32.lib
# GNU ld's --wrap has no lld-link twin (imports resolve to amdhip64.lib's thunks): alias __real_* to those so the
# ALLOC_COUNT tests link; whether they count is WIN-5.2's call (exit 77 with a reason is allowed)
ALLOC_COUNT_WRAP := $(foreach s,hipMalloc hipFree hipHostMalloc hipHostFree hipHostRegister hipHostUnregister hsa_amd_memory_pool_allocate hsa_amd_memory_pool_free,-Xlinker /ALTERNATENAME:__real_$(s)=$(s))
WRAP_ENGINE := -Xlinker /ALTERNATENAME:engine_create=__wrap_engine_create
PTHREAD :=
# hipcc is clang on both sides: the .hip tests take -include port.h for the UCRT shims
GPU_TEST_CFLAGS := -O2 -std=gnu++17 -include port.h -Isrc/port -D_CRT_NONSTDC_NO_DEPRECATE -D_CRT_SECURE_NO_WARNINGS -D_USE_MATH_DEFINES
else
ARFLAGS := rcs
FPC := -ffp-contract=off
CPU_ARCH := -mavx2 -mfma -mf16c
STB_CFLAGS := -isystem third_party/stb -Wno-unused-function
OBJOUT := -o
EXELOUT := -o
HIP_EXELOUT := -o
EXE :=
LIB_LINK := -L$(LIB_DIR) -losmos
GPU_LINK = -L$(LIB_DIR) -losmos_hip -losmos -lhsa-runtime64
ALLOC_COUNT_WRAP := -Wl,--wrap=hipMalloc,--wrap=hipFree,--wrap=hipHostMalloc,--wrap=hipHostFree,--wrap=hipHostRegister,--wrap=hipHostUnregister,--wrap=hsa_amd_memory_pool_allocate,--wrap=hsa_amd_memory_pool_free
WRAP_ENGINE := -Wl,--wrap=engine_create
PTHREAD := -lpthread
GPU_TEST_CFLAGS := -O2 -std=gnu++17
endif

# the host library is pure C; hip_*.c (the HIP runtime's C API) go into a library of their own, so no host test or
# sanitizer run links HIP (and cuda_*.c into the CUDA build's: cuda.mk)
SRCS := $(shell find $(SRC_DIR) -name '*.c' ! -name 'hip_*.c' ! -name 'cuda_*.c')
# libevt (the operator's, C, MIT): the forward's reads and osmos-serve's loop - its sources built into libosmos.a with
# this library's flags, so every test and sanitizer run covers it too. the submodule third_party/libevt (git submodule
# update --init; LIBEVT=<dir> builds against another checkout)
LIBEVT ?= third_party/libevt
EVT_SRCS := $(shell find $(LIBEVT)/src -name '*.c')
EVT_OBJS := $(patsubst $(LIBEVT)/src/%.c,$(OBJ_DIR)/libevt/%.o,$(EVT_SRCS))
override CFLAGS += -I$(LIBEVT)/include
HIP_SRCS := $(shell find $(SRC_DIR) -name 'hip_*.c')
# the NPU (0.7.0, include/osmos/npu/npu.h): NPU=1 builds src/npu/npu_xrt.cpp (XRT, libxrt-dev) into the HIP
# library and links XRT into its binaries; else its stub (hip_npu_none.c), and no XRT anywhere
NPU ?= 0
ifeq ($(NPU),1)
HIP_SRCS := $(filter-out $(SRC_DIR)/npu/hip_npu_none.c,$(HIP_SRCS))
NPU_OBJS := $(OBJ_DIR)/npu/npu_xrt.o
NPU_LIBS := -lxrt_coreutil
endif
HIP_OBJS := $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(HIP_SRCS))
# the kernels (HIP C++, gfx1151 only) behind their C interfaces, into the HIP library; no contraction but the fmaf
# a kernel writes, so a sum's rounding is the source's and the same in every instantiation
KERNEL_DIR := kernels
KERNEL_SRCS := $(filter-out $(KERNEL_DIR)/mm_fp4.hip,$(wildcard $(KERNEL_DIR)/*.hip))
KERNEL_OBJS := $(patsubst $(KERNEL_DIR)/%.hip,$(OBJ_DIR)/kernels/%.o,$(KERNEL_SRCS))
KERNEL_HDRS := $(wildcard $(KERNEL_DIR)/*.h)
GPU_TESTS := $(patsubst $(TEST_DIR)/gpu/%.hip, $(BIN_DIR)/gpu/%, $(filter-out $(TEST_DIR)/gpu/test_mm_fp4_gpu.hip,$(wildcard $(TEST_DIR)/gpu/*.hip)))
BENCH := $(patsubst tools/bench/%.hip, $(BIN_DIR)/bench/%, $(wildcard tools/bench/*.hip))
ROCM ?= /opt/rocm
HIPCC := $(ROCM)/bin/hipcc$(HIPCC_EXE)
# the HIP binaries find ROCm's libraries where they were built against (a RUNPATH: LD_LIBRARY_PATH still wins) - a
# ROCm outside the system's library path (a vendored SDK, ROCM=...) runs as built, not only /opt/rocm's in ld.so.conf
# -no-pie: the objects are not -fPIC, and ROCm 10.x's clang (TheRock) links PIE by default (ld.lld: relocation
# R_X86_64_32 cannot be used against local symbol; recompile with -fPIC)
HIP_RUNPATH := $(if $(filter 1,$(WIN)),,-Wl,-rpath,$(ROCM)/lib -Wl,--enable-new-dtags -no-pie)
HIP_ARCH ?= gfx1151
OBJS := $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(SRCS))
TESTS := $(patsubst $(TEST_DIR)/%.c, $(BIN_DIR)/%, $(wildcard $(TEST_DIR)/*.c))

LIBARCHIVE := $(LIB_DIR)/libosmos.a
HIP_LIB := $(LIB_DIR)/libosmos_hip.a

all: $(LIBARCHIVE)

$(LIBARCHIVE): $(OBJS) $(EVT_OBJS) | $(LIB_DIR)
	$(AR) $(ARFLAGS) $(AR_OUT)$@ $(filter %.o,$^)

$(OBJ_DIR)/libevt/%.o: $(LIBEVT)/src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< $(OBJOUT)$@

# made afresh: ar adds and replaces members, never drops one - an NPU=1 build's npu_xrt.o beside the stub after
# NPU=0 (or the stub beside it) would be a duplicate symbol. NPU's value recorded: a change rebuilds the archive
$(HIP_LIB): $(HIP_OBJS) $(KERNEL_OBJS) $(NPU_OBJS) $(OBJ_DIR)/npu.$(NPU) | $(LIB_DIR)
	rm -f $@
	$(AR) $(ARFLAGS) $(AR_OUT)$@ $(filter %.o,$^)

$(OBJ_DIR)/npu.$(NPU):
	@mkdir -p $(OBJ_DIR)
	rm -f $(OBJ_DIR)/npu.0 $(OBJ_DIR)/npu.1
	touch $@

$(OBJ_DIR)/npu/npu_xrt.o: $(SRC_DIR)/npu/npu_xrt.cpp
	@mkdir -p $(dir $@)
	$(HIPCC) -O2 -Wall -Werror $(DEPFLAGS) -Iinclude -I$(SRC_DIR)/npu/include -c $< -o $@

# the CPU lane (src/cpu) and LSA reference (src/lsa/lsa.c): no contraction but the fmaf they write (as the kernels')
$(OBJ_DIR)/cpu/%.o: override CFLAGS += $(FPC) $(CPU_ARCH) -I$(KERNEL_DIR)
$(OBJ_DIR)/lsa/lsa.o: override CFLAGS += $(FPC)
# test_cpu_q8's and test_cpu_lane's replays of lane.h's contract: their products each rounded, as the kernels'
$(BIN_DIR)/test_cpu_q8: override CFLAGS += $(FPC) -I$(KERNEL_DIR)
$(BIN_DIR)/test_cpu_lane: override CFLAGS += $(FPC) -I$(KERNEL_DIR)
# the loop's CPU reference (src/recur/ref*.c): the bridge kernels' sums repeated bit for bit - no contraction but the
# fmaf it writes, the kernels' shared headers (recur_math.h, lane.h). RECUR_BREAK=1 builds the loop's kernels and its
# reference deliberately wrong (RECUR_BREAK_FOR_TEST): their parity tests must fail (into another OBJ_DIR/BIN_DIR/LIB_DIR)
ifeq ($(RECUR_BREAK),1)
RECUR_DEFS := -DRECUR_BREAK_FOR_TEST
endif
$(OBJ_DIR)/recur/%.o: override CFLAGS += $(FPC) -I$(KERNEL_DIR) $(RECUR_DEFS)
$(OBJ_DIR)/kernels/recur_%.o: KERNEL_DEFS := $(RECUR_DEFS)
# stb_image (third_party/stb, pinned: src/vision/image_stb.c) in its own object, its header a system one: its own code
# not held to this library's warnings
$(OBJ_DIR)/vision/image_stb.o: override CFLAGS += $(STB_CFLAGS)
# test_qtype: the lane contract's ids (lane.h)
$(BIN_DIR)/test_qtype: override CFLAGS += -I$(KERNEL_DIR)

# the host code that calls the HIP runtime (hip_*.c): its headers
ifeq ($(WIN),1)
# HIP objects build with hipcc (clang), not cl: cl cannot parse hip's vector_size headers (WIN-5.1 probe).
# -ffp-contract=off: clang contracts by default, cl never does - Linux's FPC discipline for recur/cpu holds here
$(HIP_OBJS): CC := $(HIPCC)
$(HIP_OBJS): OBJOUT := -o
$(HIP_OBJS): CFLAGS := -O2 -std=gnu17 -Wall -Wextra -Werror -ffp-contract=off -include port.h \
                       -D_CRT_NONSTDC_NO_DEPRECATE -D_CRT_SECURE_NO_WARNINGS \
                       -Iinclude -Isrc/model -Isrc/mem -Isrc/port -I$(LIBEVT)/include \
                       -I$(ROCM)/include -D__HIP_PLATFORM_AMD__ -Isrc/run -I$(KERNEL_DIR)
else
$(HIP_OBJS): CFLAGS += -I$(ROCM)/include -D__HIP_PLATFORM_AMD__ -Isrc/run -I$(KERNEL_DIR)
endif

$(OBJ_DIR)/kernels/%.o: $(KERNEL_DIR)/%.hip
	@mkdir -p $(dir $@)
	$(HIPCC) -O2 -std=c++17 -D_USE_MATH_DEFINES -D_CRT_SECURE_NO_WARNINGS -D_CRT_NONSTDC_NO_DEPRECATE -ffp-contract=off -Wall -Werror $(DEPFLAGS) $(KERNEL_DEFS) -Iinclude -I$(KERNEL_DIR) --offload-arch=$(HIP_ARCH) -c $< -o $@

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< $(OBJOUT)$@

# a test that counts the library's every allocation (tests/gpu/alloc_count.h): HIP's and HSA's allocators wrapped
# (the wrap flags: ALLOC_COUNT_WRAP, set per side above - WIN-5.1)
$(BIN_DIR)/gpu/test_engine_ledger_gpu: GPU_TEST_LINK := $(ALLOC_COUNT_WRAP)
$(BIN_DIR)/gpu/test_vision_gpu: GPU_TEST_LINK := $(ALLOC_COUNT_WRAP)

$(BIN_DIR)/gpu/%: $(TEST_DIR)/gpu/%.hip $(LIBARCHIVE) $(HIP_LIB)
	@mkdir -p $(dir $@)
	@mkdir -p $(OBJ_DIR)/tests/gpu
	$(HIPCC) $(GPU_TEST_CFLAGS) $(DEPFLAGS) -MF $(OBJ_DIR)/tests/gpu/$*.d -Iinclude -I$(KERNEL_DIR) --offload-arch=$(HIP_ARCH) $< $(GPU_LINK) $(NPU_LIBS) $(HIP_RUNPATH) $(GPU_TEST_LINK) $(HIP_EXELOUT)$@

# the bench tools (tools/bench/*.hip): built with the GPU's tests, so a change to what they call fails the build, not a
# bench run weeks later (0.7.1: nothing built them)
$(BIN_DIR)/bench/%: tools/bench/%.hip tools/bench/bench_common.h $(LIBARCHIVE) $(HIP_LIB)
	@mkdir -p $(dir $@)
	@mkdir -p $(OBJ_DIR)/tools/bench
	$(HIPCC) -O2 $(GPU_TEST_CFLAGS) $(DEPFLAGS) -MF $(OBJ_DIR)/tools/bench/$*.d -Iinclude -I$(KERNEL_DIR) --offload-arch=$(HIP_ARCH) $< $(GPU_LINK) $(NPU_LIBS) $(PTHREAD) $(HIP_RUNPATH) $(HIP_EXELOUT)$@

bench: $(BENCH)

# the server (tools/serve): the engine over stdin / stdout, maya's serve protocol; --parallel's loop libevt's (in
# libosmos.a, as above)
SERVE := $(BIN_DIR)/osmos-serve$(if $(filter 1,$(WIN)),$(EXE),)
SERVE_OBJS := $(patsubst tools/serve/%.c,$(OBJ_DIR)/tools/serve/%.o,$(wildcard tools/serve/*.c))
SERVE_HOST_OBJS := $(filter-out $(OBJ_DIR)/tools/serve/main.o $(OBJ_DIR)/tools/serve/vision.o,$(SERVE_OBJS))
$(OBJ_DIR)/tools/serve/%.o: tools/serve/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< $(OBJOUT)$@
$(SERVE): $(SERVE_OBJS) $(LIBARCHIVE) $(HIP_LIB)
	@mkdir -p $(dir $@)
	$(HIPCC) $(SERVE_OBJS) $(GPU_LINK) $(NPU_LIBS) $(PTHREAD) $(HIP_RUNPATH) $(HIP_EXELOUT)$@
serve: $(SERVE)

$(BIN_DIR)/test_serve_safety: $(TEST_DIR)/test_serve_safety.c $(SERVE_HOST_OBJS) $(LIBARCHIVE) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -Itools/serve $(if $(filter 1,$(WIN)),,-MF $(OBJ_DIR)/tests/test_serve_safety.d) $< $(SERVE_HOST_OBJS) $(LIB_LINK) $(LDLIBS) $(WRAP_ENGINE) $(EXELOUT)$@

# osmos-vision (tools/vision): the vision encoder alone, for parity and speed (src/vision)
VISION := $(BIN_DIR)/osmos-vision$(if $(filter 1,$(WIN)),$(EXE),)
$(OBJ_DIR)/tools/vision/%.o: tools/vision/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< $(OBJOUT)$@
$(VISION): $(OBJ_DIR)/tools/vision/main.o $(LIBARCHIVE) $(HIP_LIB)
	@mkdir -p $(dir $@)
	$(HIPCC) $< $(GPU_LINK) $(NPU_LIBS) $(PTHREAD) $(HIP_RUNPATH) $(HIP_EXELOUT)$@
vision: $(VISION)

# osmos-api (tools/api): the engine as an OpenAI-compatible server - osmos-serve its child; host C only
API := $(BIN_DIR)/osmos-api$(EXE)
API_OBJS := $(patsubst tools/api/%.c,$(OBJ_DIR)/tools/api/%.o,$(wildcard tools/api/*.c))
API_LIB_OBJS := $(filter-out $(OBJ_DIR)/tools/api/main.o,$(API_OBJS))
$(OBJ_DIR)/tools/api/%.o: tools/api/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEPFLAGS) -Isrc/text -c $< $(OBJOUT)$@
$(API): $(API_OBJS) $(LIBARCHIVE)
	@mkdir -p $(dir $@)
	$(CC) $(API_OBJS) $(LIB_LINK) $(LDLIBS) $(EXELOUT)$@
api: $(API)

# WIN probe engine (api smoke without a GPU): needs only the port layer, not libosmos
stub: $(OBJ_DIR)/stub_engine$(EXE)
$(OBJ_DIR)/stub_engine$(EXE): tools/win/stub_engine.c $(OBJ_DIR)/port/port_win.o
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Isrc -Isrc/port $< $(OBJ_DIR)/port/port_win.o $(LDLIBS) $(EXELOUT)$@

$(BIN_DIR)/test_api_safety: $(TEST_DIR)/test_api_safety.c $(API_LIB_OBJS) $(LIBARCHIVE) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -Itools/api -Isrc/text $(if $(filter 1,$(WIN)),,-MF $(OBJ_DIR)/tests/test_api_safety.d) $< $(API_LIB_OBJS) $(LIB_LINK) $(LDLIBS) $(EXELOUT)$@

# osmos-api against a fake engine (tests/api: the protocol's, scripted)
api-test: $(API)
	python3 tests/api/test_api.py

# requant_dspark (tools/requant): a drafter pack's experts requantized with ggml's quantizers (llama.cpp, MIT; its
# libggml-base built beside this checkout: cmake -S . -B build-ggml ... --target ggml-base)
GGML ?= ../llama.cpp
REQUANT := $(BIN_DIR)/requant_dspark
$(REQUANT): tools/requant/requant_dspark.c $(LIBARCHIVE) $(GGML)/build-ggml/ggml/src/libggml-base.a
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I$(GGML)/ggml/include $< $(LIBARCHIVE) $(GGML)/build-ggml/ggml/src/libggml-base.a -lstdc++ -lm -lpthread -o $@
REQUANT_INK2 := $(BIN_DIR)/requant_ink2
$(REQUANT_INK2): tools/requant/requant_ink2.c $(LIBARCHIVE) $(GGML)/build-ggml/ggml/src/libggml-base.a
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I$(GGML)/ggml/include $< $(LIBARCHIVE) $(GGML)/build-ggml/ggml/src/libggml-base.a -lstdc++ -lm -lpthread -o $@
REQUANT_INK2_MTP := $(BIN_DIR)/requant_ink2_mtp
$(REQUANT_INK2_MTP): tools/requant/requant_ink2_mtp.c $(GGML)/build-ggml/ggml/src/libggml-base.a
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I$(GGML)/ggml/include $< $(GGML)/build-ggml/ggml/src/libggml-base.a -lstdc++ -lm -lpthread -o $@
requant: $(REQUANT) $(REQUANT_INK2) $(REQUANT_INK2_MTP)

# the GPU's tests built, not run (CI: no gfx1151 there)
gpu-build: $(GPU_TESTS) $(BENCH) $(SERVE) $(VISION)

# the GPU's tests (a gfx1151 and the model): exit 77 is a skip
gpu-tests: $(GPU_TESTS)
	@for t in $(GPU_TESTS); do \
		echo "→ $$t"; \
		$$t; rc=$$?; [ $$rc -eq 0 ] || [ $$rc -eq 77 ] || exit 1; \
	done

$(BIN_DIR)/%: $(TEST_DIR)/%.c $(LIBARCHIVE) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) $(if $(filter 1,$(WIN)),,-MF $(OBJ_DIR)/tests/$*.d) $< $(LIB_LINK) $(LDLIBS) $(EXELOUT)$@

$(OBJ_DIR) $(BIN_DIR) $(LIB_DIR):
	mkdir -p $@

$(TESTS): | $(OBJ_DIR)/tests

$(OBJ_DIR)/tests:
	mkdir -p $@

# the CUDA build: its own targets (make cuda, make cuda-tests), the same sources
include cuda.mk

-include $(shell find $(OBJ_DIR) -name '*.d' 2>/dev/null)

clean:
	rm -rf $(OBJ_DIR) $(BIN_DIR) $(LIB_DIR)

tests: $(TESTS)
	@echo "running tests..."
	@for t in $(TESTS); do \
		echo "→ $$t"; \
		$$t || exit 1; \
	done

# no leaks, no faults: the same tests under AddressSanitizer + LeakSanitizer + UndefinedBehaviorSanitizer, then
# ThreadSanitizer
asan:
	$(MAKE) clean
	$(MAKE) CFLAGS="-Wall -Wextra -Werror -Iinclude -Isrc/model -Isrc/mem -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all" LDLIBS="-lpthread -lm -fsanitize=address,undefined" tests

tsan:
	$(MAKE) clean
	$(MAKE) CFLAGS="-Wall -Wextra -Werror -Iinclude -Isrc/model -Isrc/mem -O1 -g -fsanitize=thread" LDLIBS="-lpthread -lm -fsanitize=thread" tests

.PHONY: all clean tests asan tsan gpu-tests gpu-build serve requant api api-test vision
