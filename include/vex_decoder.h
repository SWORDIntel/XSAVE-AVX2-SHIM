#ifndef VEX_DECODER_H
#define VEX_DECODER_H

#include <stdint.h>
#include <stdbool.h>
#include "xsave_layout.h"

typedef enum {
    V3_ENC_LEGACY = 0,
    V3_ENC_VEX    = 1
} v3_encoding_t;

typedef enum {
    V3_MAP_0F   = 1,
    V3_MAP_0F38 = 2,
    V3_MAP_0F3A = 3
} v3_opcode_map_t;

typedef enum {
    V3_PP_NONE = 0,
    V3_PP_66   = 1,
    V3_PP_F3   = 2,
    V3_PP_F2   = 3
} v3_pp_t;

typedef struct {
    v3_encoding_t   enc;
    v3_opcode_map_t map;
    v3_pp_t         pp;
    uint8_t         opcode;
    uint8_t         length;     /* Total instruction byte length (1..15) */

    bool            rex_w;      /* VEX.W or REX.W */
    bool            vex_l;      /* false = 128-bit, true = 256-bit */
    uint8_t         reg;        /* ModR/M reg (0..15, inverted R applied) */
    uint8_t         rm;         /* ModR/M rm  (0..15, inverted B applied when reg-direct) */
    uint8_t         vvvv;       /* VEX.vvvv   (0..15, already bitwise-inverted) */
    uint8_t         mod;        /* ModR/M mod (0..3) */

    bool            is_mem;     /* mod != 3 */
    uint64_t        mem_addr;   /* Computed effective virtual address when is_mem == true */

    bool            has_imm8;
    uint8_t         imm8;
} v3_decoded_insn_t;

/*
 * Decode an AVX2 / FMA3 / BMI1 / BMI2 / ABM / MOVBE instruction at st->rip.
 * Set has_imm8 based on opcode map/byte automatically.
 */
bool v3_decode_insn(const v3_cpu_state_t *st, v3_decoded_insn_t *out);

#endif /* VEX_DECODER_H */
