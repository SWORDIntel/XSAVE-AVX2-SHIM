#define _GNU_SOURCE
#include "avx2_sse42_exec.h"
#include "xsave_layout.h"

#include <asm/prctl.h>
#include <errno.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>

#ifndef ARCH_GET_CPUID
#define ARCH_GET_CPUID 0x1011
#endif
#ifndef ARCH_SET_CPUID
#define ARCH_SET_CPUID 0x1012
#endif
#ifndef ARCH_GET_FS
#define ARCH_GET_FS 0x1003
#endif
#ifndef ARCH_GET_GS
#define ARCH_GET_GS 0x1004
#endif

static struct sigaction g_prev_sigill;
static struct sigaction g_prev_sigsegv;
static bool g_cpuid_fault_active = false;
static bool g_print_stats = false;

static bool local_mem_read(void *opaque, uint64_t addr, void *dst, size_t len) {
    (void)opaque;
    if (addr < 0x1000ULL) return false;
    memcpy(dst, (const void *)(uintptr_t)addr, len);
    return true;
}

static bool local_mem_write(void *opaque, uint64_t addr, const void *src, size_t len) {
    (void)opaque;
    if (addr < 0x1000ULL) return false;
    memcpy((void *)(uintptr_t)addr, src, len);
    return true;
}

static void ucontext_to_v3(ucontext_t *uc, v3_cpu_state_t *st, uint8_t *fallback_xsave) {
    greg_t *g = uc->uc_mcontext.gregs;
    memset(st, 0, sizeof(*st));

    st->gpr[V3_REG_RAX] = (uint64_t)g[REG_RAX];
    st->gpr[V3_REG_RCX] = (uint64_t)g[REG_RCX];
    st->gpr[V3_REG_RDX] = (uint64_t)g[REG_RDX];
    st->gpr[V3_REG_RBX] = (uint64_t)g[REG_RBX];
    st->gpr[V3_REG_RSP] = (uint64_t)g[REG_RSP];
    st->gpr[V3_REG_RBP] = (uint64_t)g[REG_RBP];
    st->gpr[V3_REG_RSI] = (uint64_t)g[REG_RSI];
    st->gpr[V3_REG_RDI] = (uint64_t)g[REG_RDI];
    st->gpr[V3_REG_R8]  = (uint64_t)g[REG_R8];
    st->gpr[V3_REG_R9]  = (uint64_t)g[REG_R9];
    st->gpr[V3_REG_R10] = (uint64_t)g[REG_R10];
    st->gpr[V3_REG_R11] = (uint64_t)g[REG_R11];
    st->gpr[V3_REG_R12] = (uint64_t)g[REG_R12];
    st->gpr[V3_REG_R13] = (uint64_t)g[REG_R13];
    st->gpr[V3_REG_R14] = (uint64_t)g[REG_R14];
    st->gpr[V3_REG_R15] = (uint64_t)g[REG_R15];
    st->rip             = (uint64_t)g[REG_RIP];
    st->rflags          = (uint64_t)g[REG_EFL];

    unsigned long fs = 0, gs = 0;
    if (syscall(SYS_arch_prctl, ARCH_GET_FS, &fs) == 0) st->fs_base = (uint64_t)fs;
    if (syscall(SYS_arch_prctl, ARCH_GET_GS, &gs) == 0) st->gs_base = (uint64_t)gs;

    st->mem_read  = local_mem_read;
    st->mem_write = local_mem_write;

    if (uc->uc_mcontext.fpregs != NULL) {
        uint8_t *fp = (uint8_t *)uc->uc_mcontext.fpregs;
        uint32_t magic1 = 0, ext_size = 0;
        memcpy(&magic1, fp + XSAVE_OFFSET_SW_BYTES, 4);
        memcpy(&ext_size, fp + XSAVE_OFFSET_SW_BYTES + 4, 4);
        st->xsave_buf  = fp;
        st->xsave_size = (magic1 == LINUX_FP_XSTATE_MAGIC1 && ext_size >= XSAVE_MIN_AVX_SIZE)
                             ? (size_t)ext_size
                             : 512u;
    } else {
        st->xsave_buf  = fallback_xsave;
        st->xsave_size = XSAVE_MIN_AVX_SIZE;
    }
}

static void v3_to_ucontext(const v3_cpu_state_t *st, ucontext_t *uc) {
    greg_t *g = uc->uc_mcontext.gregs;
    g[REG_RAX] = (greg_t)st->gpr[V3_REG_RAX];
    g[REG_RCX] = (greg_t)st->gpr[V3_REG_RCX];
    g[REG_RDX] = (greg_t)st->gpr[V3_REG_RDX];
    g[REG_RBX] = (greg_t)st->gpr[V3_REG_RBX];
    g[REG_RSP] = (greg_t)st->gpr[V3_REG_RSP];
    g[REG_RBP] = (greg_t)st->gpr[V3_REG_RBP];
    g[REG_RSI] = (greg_t)st->gpr[V3_REG_RSI];
    g[REG_RDI] = (greg_t)st->gpr[V3_REG_RDI];
    g[REG_R8]  = (greg_t)st->gpr[V3_REG_R8];
    g[REG_R9]  = (greg_t)st->gpr[V3_REG_R9];
    g[REG_R10] = (greg_t)st->gpr[V3_REG_R10];
    g[REG_R11] = (greg_t)st->gpr[V3_REG_R11];
    g[REG_R12] = (greg_t)st->gpr[V3_REG_R12];
    g[REG_R13] = (greg_t)st->gpr[V3_REG_R13];
    g[REG_R14] = (greg_t)st->gpr[V3_REG_R14];
    g[REG_R15] = (greg_t)st->gpr[V3_REG_R15];
    g[REG_RIP] = (greg_t)st->rip;
    g[REG_EFL] = (greg_t)st->rflags;
}

static void chain_prev_handler(const struct sigaction *prev, int sig, siginfo_t *info, void *uap) {
    if (prev->sa_flags & SA_SIGINFO) {
        if (prev->sa_sigaction) {
            prev->sa_sigaction(sig, info, uap);
            return;
        }
    } else if (prev->sa_handler != SIG_DFL && prev->sa_handler != SIG_IGN && prev->sa_handler != NULL) {
        prev->sa_handler(sig);
        return;
    }
    signal(sig, SIG_DFL);
    raise(sig);
}

static void sigill_handler(int sig, siginfo_t *info, void *uap) {
    ucontext_t *uc = (ucontext_t *)uap;
    uint8_t fallback_xsave[XSAVE_MIN_AVX_SIZE];
    memset(fallback_xsave, 0, sizeof(fallback_xsave));

    v3_cpu_state_t st;
    ucontext_to_v3(uc, &st, fallback_xsave);

    if (v3_emu_step(&st)) {
        v3_to_ucontext(&st, uc);
        return;
    }

    chain_prev_handler(&g_prev_sigill, sig, info, uap);
}

static void sigsegv_cpuid_handler(int sig, siginfo_t *info, void *uap) {
    if (info && info->si_code == SI_KERNEL) {
        ucontext_t *uc = (ucontext_t *)uap;
        uint8_t fallback_xsave[XSAVE_MIN_AVX_SIZE];
        memset(fallback_xsave, 0, sizeof(fallback_xsave));

        v3_cpu_state_t st;
        ucontext_to_v3(uc, &st, fallback_xsave);

        /* Temporarily re-enable native CPUID inside the handler so __cpuid_count does not fault recursively */
        if (g_cpuid_fault_active) {
            syscall(SYS_arch_prctl, ARCH_SET_CPUID, 1);
        }
        bool handled = v3_emu_cpuid_if_at_rip(&st);
        if (g_cpuid_fault_active) {
            syscall(SYS_arch_prctl, ARCH_SET_CPUID, 0);
        }

        if (handled) {
            v3_to_ucontext(&st, uc);
            return;
        }
    }

    chain_prev_handler(&g_prev_sigsegv, sig, info, uap);
}

__attribute__((constructor(101)))
static void xsave_avx2_shim_init(void) {
    const char *stats_env = getenv("XSAVE_AVX2_STATS");
    g_print_stats = (stats_env && stats_env[0] && stats_env[0] != '0');

    struct sigaction sa_ill;
    memset(&sa_ill, 0, sizeof(sa_ill));
    sa_ill.sa_sigaction = sigill_handler;
    sa_ill.sa_flags     = SA_SIGINFO | SA_NODEFER;
    sigemptyset(&sa_ill.sa_mask);
    sigaction(SIGILL, &sa_ill, &g_prev_sigill);

    const char *no_cpuid = getenv("XSAVE_AVX2_NO_CPUID");
    if (!no_cpuid || no_cpuid[0] == '0') {
        struct sigaction sa_segv;
        memset(&sa_segv, 0, sizeof(sa_segv));
        sa_segv.sa_sigaction = sigsegv_cpuid_handler;
        sa_segv.sa_flags     = SA_SIGINFO | SA_NODEFER;
        sigemptyset(&sa_segv.sa_mask);
        sigaction(SIGSEGV, &sa_segv, &g_prev_sigsegv);

        if (syscall(SYS_arch_prctl, ARCH_SET_CPUID, 0) == 0) {
            g_cpuid_fault_active = true;
        }
    }
}

__attribute__((destructor))
static void xsave_avx2_shim_fini(void) {
    if (g_cpuid_fault_active) {
        syscall(SYS_arch_prctl, ARCH_SET_CPUID, 1);
        g_cpuid_fault_active = false;
    }
    if (g_print_stats) {
        v3_emu_print_stats("libxsave_avx2.so");
    }
}
