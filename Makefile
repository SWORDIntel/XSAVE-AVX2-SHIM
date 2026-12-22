CC       ?= gcc
BUILD    := build

# CRITICAL INVARIANT:
# The shim & ptrace supervisor MUST be compiled for Ivy Bridge (-march=ivybridge -mno-avx2 ...)
# so the compiler never emits AVX2/FMA/BMI instructions inside the SIGILL handler itself!
SHIM_CFLAGS := -std=c11 -O2 -Wall -Wextra -Iinclude \
               -march=ivybridge -msse4.2 -mavx -mf16c -mxsave \
               -mno-avx2 -mno-fma -mno-bmi -mno-bmi2 -mno-lzcnt -mno-movbe

# The test suite is compiled explicitly for Haswell / x86-64-v3 (-mavx2 -mbmi -mbmi2 -mfma)
TEST_CFLAGS := -std=c11 -O2 -Wall -Wextra \
               -mavx2 -mbmi -mbmi2 -mfma -mmovbe

CORE_SRCS := src/vex_decoder.c src/avx2_sse42_exec.c

.PHONY: all clean check

all: $(BUILD)/libxsave_avx2.so $(BUILD)/xsave-v3-run $(BUILD)/test_avx2_dynamic $(BUILD)/test_avx2_static

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/libxsave_avx2.so: $(CORE_SRCS) src/preload_shim.c include/*.h | $(BUILD)
	$(CC) $(SHIM_CFLAGS) -fPIC -shared -o $@ $(CORE_SRCS) src/preload_shim.c -lm

$(BUILD)/xsave-v3-run: $(CORE_SRCS) src/v3_runner.c include/*.h | $(BUILD)
	$(CC) $(SHIM_CFLAGS) -o $@ $(CORE_SRCS) src/v3_runner.c -lm

$(BUILD)/test_avx2_dynamic: tests/test_avx2_suite.c | $(BUILD)
	$(CC) $(TEST_CFLAGS) -o $@ tests/test_avx2_suite.c -lm

$(BUILD)/test_avx2_static: tests/test_avx2_suite.c | $(BUILD)
	$(CC) $(TEST_CFLAGS) -static -o $@ tests/test_avx2_suite.c -lm

check: all
	@echo "--- [1/3] Tier 1: In-process LD_PRELOAD (XSAVE + SSE4.2 + ARCH_SET_CPUID) ---"
	XSAVE_AVX2_STATS=1 LD_PRELOAD="$(CURDIR)/$(BUILD)/libxsave_avx2.so" ./$(BUILD)/test_avx2_dynamic
	@echo "--- [2/3] Tier 2: Out-of-process ptrace NT_X86_XSTATE + SSE4.2 (Static / no-glibc ELF) ---"
	./$(BUILD)/xsave-v3-run --mode=ptrace --stats -- ./$(BUILD)/test_avx2_static --no-cpuid-check
	@echo "--- [3/3] Tier 3: JIT DBT mode (qemu-x86_64 -cpu Haswell on Static ELF) ---"
	./$(BUILD)/xsave-v3-run --mode=dbt -- ./$(BUILD)/test_avx2_static

clean:
	rm -rf $(BUILD)
