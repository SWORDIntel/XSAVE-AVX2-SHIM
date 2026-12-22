#define _GNU_SOURCE
#include "avx2_sse42_exec.h"
#include "xsave_layout.h"

#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <libgen.h>
#include <limits.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef NT_X86_XSTATE
#define NT_X86_XSTATE 0x202
#endif

typedef enum {
    RUN_AUTO = 0,
    RUN_PRELOAD,
    RUN_PTRACE,
    RUN_DBT
} runner_mode_t;

typedef struct {
    pid_t pid;
} tracee_ctx_t;

static bool ptrace_mem_read(void *opaque, uint64_t addr, void *dst, size_t len) {
    tracee_ctx_t *ctx = (tracee_ctx_t *)opaque;
    struct iovec local  = { .iov_base = dst, .iov_len = len };
    struct iovec remote = { .iov_base = (void *)(uintptr_t)addr, .iov_len = len };
    ssize_t n = process_vm_readv(ctx->pid, &local, 1, &remote, 1, 0);
    if (n == (ssize_t)len) {
        return true;
    }
    /* Fallback to word-by-word PTRACE_PEEKDATA across non-dumpable / restricted mappings */
    uint8_t *out = (uint8_t *)dst;
    size_t off = 0;
    while (off < len) {
        uint64_t aligned = (addr + off) & ~7ULL;
        size_t delta     = (size_t)((addr + off) - aligned);
        errno = 0;
        long word = ptrace(PTRACE_PEEKDATA, ctx->pid, (void *)(uintptr_t)aligned, NULL);
        if (word == -1 && errno != 0) {
            return false;
        }
        uint8_t bytes[8];
        memcpy(bytes, &word, 8);
        size_t chunk = 8u - delta;
        if (chunk > len - off) chunk = len - off;
        memcpy(out + off, bytes + delta, chunk);
        off += chunk;
    }
    return true;
}

static bool ptrace_mem_write(void *opaque, uint64_t addr, const void *src, size_t len) {
    tracee_ctx_t *ctx = (tracee_ctx_t *)opaque;
    struct iovec local  = { .iov_base = (void *)src, .iov_len = len };
    struct iovec remote = { .iov_base = (void *)(uintptr_t)addr, .iov_len = len };
    ssize_t n = process_vm_writev(ctx->pid, &local, 1, &remote, 1, 0);
    return n == (ssize_t)len;
}

/* Return true if ELF binary has PT_INTERP (dynamically linked); false if static / no-glibc (e.g. Rattle) */
static bool elf_has_pt_interp(const char *path) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;

    Elf64_Ehdr eh;
    if (read(fd, &eh, sizeof(eh)) != (ssize_t)sizeof(eh) ||
        memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 ||
        eh.e_ident[EI_CLASS] != ELFCLASS64) {
        close(fd);
        return true; /* Scripts / non-ELF: let dynamic loader path handle */
    }

    bool dynamic = false;
    for (uint16_t i = 0; i < eh.e_phnum; ++i) {
        Elf64_Phdr ph;
        off_t off = (off_t)eh.e_phoff + (off_t)i * (off_t)eh.e_phentsize;
        if (pread(fd, &ph, sizeof(ph), off) != (ssize_t)sizeof(ph)) break;
        if (ph.p_type == PT_INTERP) {
            dynamic = true;
            break;
        }
    }
    close(fd);
    return dynamic;
}

static bool handle_tracee_sigill(pid_t pid) {
    struct user_regs_struct regs;
    struct iovec iov_gpr = { .iov_base = &regs, .iov_len = sizeof(regs) };
    if (ptrace(PTRACE_GETREGSET, pid, (void *)NT_PRSTATUS, &iov_gpr) != 0) {
        return false;
    }

    uint8_t xsave[4096];
    memset(xsave, 0, sizeof(xsave));
    struct iovec iov_xs = { .iov_base = xsave, .iov_len = sizeof(xsave) };
    if (ptrace(PTRACE_GETREGSET, pid, (void *)NT_X86_XSTATE, &iov_xs) != 0) {
        return false;
    }

    tracee_ctx_t mctx = { .pid = pid };
    v3_cpu_state_t st;
    memset(&st, 0, sizeof(st));
    st.gpr[V3_REG_RAX] = regs.rax;
    st.gpr[V3_REG_RCX] = regs.rcx;
    st.gpr[V3_REG_RDX] = regs.rdx;
    st.gpr[V3_REG_RBX] = regs.rbx;
    st.gpr[V3_REG_RSP] = regs.rsp;
    st.gpr[V3_REG_RBP] = regs.rbp;
    st.gpr[V3_REG_RSI] = regs.rsi;
    st.gpr[V3_REG_RDI] = regs.rdi;
    st.gpr[V3_REG_R8]  = regs.r8;
    st.gpr[V3_REG_R9]  = regs.r9;
    st.gpr[V3_REG_R10] = regs.r10;
    st.gpr[V3_REG_R11] = regs.r11;
    st.gpr[V3_REG_R12] = regs.r12;
    st.gpr[V3_REG_R13] = regs.r13;
    st.gpr[V3_REG_R14] = regs.r14;
    st.gpr[V3_REG_R15] = regs.r15;
    st.rip             = regs.rip;
    st.rflags          = regs.eflags;
    st.fs_base         = regs.fs_base;
    st.gs_base         = regs.gs_base;
    st.xsave_buf       = xsave;
    st.xsave_size      = iov_xs.iov_len;
    st.mem_read        = ptrace_mem_read;
    st.mem_write       = ptrace_mem_write;
    st.mem_opaque      = &mctx;

    if (!v3_emu_step(&st)) {
        return false;
    }

    regs.rax    = st.gpr[V3_REG_RAX];
    regs.rcx    = st.gpr[V3_REG_RCX];
    regs.rdx    = st.gpr[V3_REG_RDX];
    regs.rbx    = st.gpr[V3_REG_RBX];
    regs.rsp    = st.gpr[V3_REG_RSP];
    regs.rbp    = st.gpr[V3_REG_RBP];
    regs.rsi    = st.gpr[V3_REG_RSI];
    regs.rdi    = st.gpr[V3_REG_RDI];
    regs.r8     = st.gpr[V3_REG_R8];
    regs.r9     = st.gpr[V3_REG_R9];
    regs.r10    = st.gpr[V3_REG_R10];
    regs.r11    = st.gpr[V3_REG_R11];
    regs.r12    = st.gpr[V3_REG_R12];
    regs.r13    = st.gpr[V3_REG_R13];
    regs.r14    = st.gpr[V3_REG_R14];
    regs.r15    = st.gpr[V3_REG_R15];
    regs.rip    = st.rip;
    regs.eflags = st.rflags;

    if (ptrace(PTRACE_SETREGSET, pid, (void *)NT_X86_XSTATE, &iov_xs) != 0) {
        return false;
    }
    if (ptrace(PTRACE_SETREGSET, pid, (void *)NT_PRSTATUS, &iov_gpr) != 0) {
        return false;
    }
    return true;
}

static int run_ptrace_mode(char **argv, bool print_stats) {
    pid_t child = fork();
    if (child < 0) {
        perror("fork");
        return 1;
    }
    if (child == 0) {
        if (ptrace(PTRACE_TRACEME, 0, NULL, NULL) != 0) {
            perror("PTRACE_TRACEME");
            _exit(127);
        }
        raise(SIGSTOP);
        execvp(argv[0], argv);
        perror("execvp");
        _exit(127);
    }

    int status = 0;
    if (waitpid(child, &status, 0) < 0) {
        perror("waitpid");
        return 1;
    }

    long opts = PTRACE_O_TRACESYSGOOD | PTRACE_O_TRACEFORK |
                PTRACE_O_TRACEVFORK | PTRACE_O_TRACECLONE | PTRACE_O_TRACEEXEC;
    ptrace(PTRACE_SETOPTIONS, child, 0, (void *)opts);
    ptrace(PTRACE_CONT, child, 0, 0);

    int exit_code = 0;
    while (1) {
        pid_t pid = waitpid(-1, &status, __WALL);
        if (pid < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (WIFEXITED(status)) {
            if (pid == child) exit_code = WEXITSTATUS(status);
            continue;
        }
        if (WIFSIGNALED(status)) {
            if (pid == child) exit_code = 128 + WTERMSIG(status);
            continue;
        }
        if (!WIFSTOPPED(status)) {
            continue;
        }

        int sig = WSTOPSIG(status);
        unsigned event = (unsigned)status >> 16;

        if (event != 0) {
            ptrace(PTRACE_CONT, pid, 0, 0);
            continue;
        }

        if (sig == SIGILL) {
            if (handle_tracee_sigill(pid)) {
                ptrace(PTRACE_CONT, pid, 0, 0);
                continue;
            }
        }

        int inject_sig = (sig == SIGTRAP) ? 0 : sig;
        ptrace(PTRACE_CONT, pid, 0, (void *)(uintptr_t)inject_sig);
    }

    if (print_stats) {
        v3_emu_print_stats("xsave-v3-run:ptrace");
    }
    return exit_code;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [--mode=auto|preload|ptrace|dbt] [--avx512] [--stats] [--] <program> [args...]\n",
            prog);
}

int main(int argc, char **argv) {
    runner_mode_t mode = RUN_AUTO;
    bool avx512 = false;
    bool stats  = false;

    int argi = 1;
    for (; argi < argc; ++argi) {
        const char *a = argv[argi];
        if (strcmp(a, "--") == 0) { argi++; break; }
        else if (strcmp(a, "--mode=auto") == 0) mode = RUN_AUTO;
        else if (strcmp(a, "--mode=preload") == 0) mode = RUN_PRELOAD;
        else if (strcmp(a, "--mode=ptrace") == 0) mode = RUN_PTRACE;
        else if (strcmp(a, "--mode=dbt") == 0) mode = RUN_DBT;
        else if (strcmp(a, "--fast") == 0) mode = RUN_DBT;
        else if (strcmp(a, "--avx512") == 0) avx512 = true;
        else if (strcmp(a, "--stats") == 0) stats = true;
        else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) { usage(argv[0]); return 0; }
        else if (a[0] == '-') { fprintf(stderr, "Unknown flag: %s\n", a); usage(argv[0]); return 2; }
        else break;
    }

    if (argi >= argc) {
        usage(argv[0]);
        return 2;
    }

    char **target_argv = &argv[argi];
    if (avx512 && mode == RUN_AUTO) {
        mode = RUN_DBT;
    }
    if (mode == RUN_AUTO) {
        const char *fast_env = getenv("XSAVE_V3_FAST");
        if (fast_env && fast_env[0] == '1') {
            mode = RUN_DBT;
        } else {
            mode = elf_has_pt_interp(target_argv[0]) ? RUN_PRELOAD : RUN_PTRACE;
        }
    }

    if (mode == RUN_PRELOAD) {
        char self_path[PATH_MAX];
        ssize_t n = readlink("/proc/self/exe", self_path, sizeof(self_path) - 1);
        if (n < 0) { perror("readlink"); return 1; }
        self_path[n] = '\0';
        char *dir = dirname(self_path);

        char so_path[PATH_MAX];
        snprintf(so_path, sizeof(so_path), "%s/libxsave_avx2.so", dir);

        const char *old_preload = getenv("LD_PRELOAD");
        char new_preload[PATH_MAX * 2];
        if (old_preload && old_preload[0]) {
            snprintf(new_preload, sizeof(new_preload), "%s:%s", so_path, old_preload);
        } else {
            snprintf(new_preload, sizeof(new_preload), "%s", so_path);
        }
        setenv("LD_PRELOAD", new_preload, 1);
        if (stats) setenv("XSAVE_AVX2_STATS", "1", 1);
        execvp(target_argv[0], target_argv);
        perror("execvp");
        return 127;
    }

    if (mode == RUN_PTRACE) {
        return run_ptrace_mode(target_argv, stats);
    }

    /* RUN_DBT: QEMU user-mode basic-block JIT -> native Ivy Bridge SSE4.2 + AVX1 */
    const char *qemu = (access("/usr/bin/qemu-x86_64", X_OK) == 0)
                           ? "/usr/bin/qemu-x86_64"
                           : "qemu-x86_64";
    const char *cpu_model = avx512 ? "Skylake-Server,-hle,-rtm" : "Haswell,-hle,-rtm";
    int target_argc = argc - argi;
    char **qargv = calloc((size_t)target_argc + 4u, sizeof(char *));
    if (!qargv) return 1;
    qargv[0] = (char *)qemu;
    qargv[1] = "-cpu";
    qargv[2] = (char *)cpu_model;
    for (int i = 0; i < target_argc; ++i) {
        qargv[3 + i] = target_argv[i];
    }
    qargv[3 + target_argc] = NULL;
    execvp(qemu, qargv);
    perror("execvp(qemu-x86_64)");
    return 127;
}
