#include "vex_decoder.h"
#include <string.h>

static bool opcode_has_imm8(v3_encoding_t enc, v3_opcode_map_t map, uint8_t op) {
    if (enc != V3_ENC_VEX) {
        return false;
    }
    if (map == V3_MAP_0F3A) {
        return true;
    }
    if (map == V3_MAP_0F) {
        switch (op) {
            case 0x70: /* vpshufd / vpshuflw / vpshufhw */
            case 0x71: /* vpsrlw / vpsraw / vpsllw imm8 */
            case 0x72: /* vpsrld / vpsrad / vpslld imm8 */
            case 0x73: /* vpsrlq / vpsrldq / vpsllq / vpslldq imm8 */
            case 0xC2: /* vcmpps / vcmppd */
            case 0xC4: /* vpinsrw */
            case 0xC5: /* vpextrw */
            case 0xC6: /* vshufps / vshufpd */
                return true;
            default:
                return false;
        }
    }
    return false;
}

bool v3_decode_insn(const v3_cpu_state_t *st, v3_decoded_insn_t *out) {
    uint8_t buf[15];
    memset(out, 0, sizeof(*out));

    /* Read up to 15 bytes (architectural x86 max instruction length), tolerating page-end */
    size_t avail = 15;
    while (avail > 0 && !st->mem_read(st->mem_opaque, st->rip, buf, avail)) {
        avail--;
    }
    if (avail < 3) {
        return false;
    }

    size_t pos = 0;
    uint64_t seg_base = 0;
    bool has_66 = false;
    bool has_f2 = false;
    bool has_f3 = false;
    uint8_t rex = 0;

    /* Parse optional legacy prefixes (segment, operand-size, REP, REX) */
    while (pos < avail) {
        uint8_t b = buf[pos];
        if (b == 0x64) { seg_base = st->fs_base; pos++; }
        else if (b == 0x65) { seg_base = st->gs_base; pos++; }
        else if (b == 0x66) { has_66 = true; pos++; }
        else if (b == 0xF2) { has_f2 = true; pos++; }
        else if (b == 0xF3) { has_f3 = true; pos++; }
        else if (b == 0x26 || b == 0x2E || b == 0x36 || b == 0x3E || b == 0x67) { pos++; }
        else if ((b & 0xF0) == 0x40) { rex = b; pos++; break; } /* REX immediately precedes opcode */
        else { break; }
    }

    if (pos >= avail) {
        return false;
    }

    uint8_t rex_r = 0, rex_x = 0, rex_b = 0;

    if (buf[pos] == 0xC5 && rex == 0 && !has_66 && !has_f2 && !has_f3) {
        /* 2-byte VEX: C5 [~R ~vvvv L pp] */
        if (pos + 3 > avail) return false;
        uint8_t b1 = buf[pos + 1];
        out->enc   = V3_ENC_VEX;
        out->map   = V3_MAP_0F;
        rex_r      = ((~b1) >> 7) & 1u;
        rex_x      = 0;
        rex_b      = 0;
        out->rex_w = false;
        out->vvvv  = ((~b1) >> 3) & 0xFu;
        out->vex_l = ((b1 >> 2) & 1u) != 0;
        out->pp    = (v3_pp_t)(b1 & 3u);
        pos += 2;
    } else if (buf[pos] == 0xC4 && rex == 0 && !has_66 && !has_f2 && !has_f3) {
        /* 3-byte VEX: C4 [~R ~X ~B mmmmm] [W ~vvvv L pp] */
        if (pos + 4 > avail) return false;
        uint8_t b1 = buf[pos + 1];
        uint8_t b2 = buf[pos + 2];
        uint8_t mm = b1 & 0x1Fu;
        if (mm < 1 || mm > 3) return false;
        out->enc   = V3_ENC_VEX;
        out->map   = (v3_opcode_map_t)mm;
        rex_r      = ((~b1) >> 7) & 1u;
        rex_x      = ((~b1) >> 6) & 1u;
        rex_b      = ((~b1) >> 5) & 1u;
        out->rex_w = ((b2 >> 7) & 1u) != 0;
        out->vvvv  = ((~b2) >> 3) & 0xFu;
        out->vex_l = ((b2 >> 2) & 1u) != 0;
        out->pp    = (v3_pp_t)(b2 & 3u);
        pos += 3;
    } else if (buf[pos] == 0x0F) {
        /* Legacy 0F / 0F 38 / 0F 3A (e.g. MOVBE: 0F 38 F0 / F1) */
        out->enc   = V3_ENC_LEGACY;
        out->rex_w = ((rex >> 3) & 1u) != 0;
        rex_r      = (rex >> 2) & 1u;
        rex_x      = (rex >> 1) & 1u;
        rex_b      = rex & 1u;
        if (has_f2) out->pp = V3_PP_F2;
        else if (has_f3) out->pp = V3_PP_F3;
        else if (has_66) out->pp = V3_PP_66;
        else out->pp = V3_PP_NONE;

        pos++;
        if (pos >= avail) return false;
        if (buf[pos] == 0x38) {
            out->map = V3_MAP_0F38;
            pos++;
        } else if (buf[pos] == 0x3A) {
            out->map = V3_MAP_0F3A;
            pos++;
        } else {
            out->map = V3_MAP_0F;
        }
    } else {
        return false;
    }

    if (pos + 2 > avail) {
        return false;
    }

    out->opcode = buf[pos++];
    uint8_t modrm = buf[pos++];
    uint8_t mod = (modrm >> 6) & 3u;
    uint8_t reg_low = (modrm >> 3) & 7u;
    uint8_t rm_low  = modrm & 7u;

    out->mod = mod;
    out->reg = reg_low | (rex_r << 3);

    bool rip_relative = false;
    int64_t disp = 0;
    uint64_t addr = seg_base;

    if (mod == 3u) {
        out->is_mem = false;
        out->rm = rm_low | (rex_b << 3);
    } else {
        out->is_mem = true;
        out->rm = rm_low;
        if (rm_low == 4u) {
            /* SIB byte */
            if (pos >= avail) return false;
            uint8_t sib = buf[pos++];
            uint8_t scale = 1u << ((sib >> 6) & 3u);
            uint8_t index = ((sib >> 3) & 7u) | (rex_x << 3);
            uint8_t base_low = sib & 7u;
            uint8_t base = base_low | (rex_b << 3);

            if (index != 4u) { /* index == 4 (RSP) means no index; R12 (12) is valid */
                addr += st->gpr[index] * (uint64_t)scale;
            }

            if (mod == 0u && base_low == 5u) {
                /* disp32 with no base */
                if (pos + 4 > avail) return false;
                int32_t d32;
                memcpy(&d32, &buf[pos], 4);
                pos += 4;
                disp = (int64_t)d32;
            } else {
                addr += st->gpr[base];
            }
        } else if (mod == 0u && rm_low == 5u) {
            /* RIP-relative: [RIP_next + disp32] */
            if (pos + 4 > avail) return false;
            int32_t d32;
            memcpy(&d32, &buf[pos], 4);
            pos += 4;
            disp = (int64_t)d32;
            rip_relative = true;
        } else {
            addr += st->gpr[rm_low | (rex_b << 3)];
        }

        if (mod == 1u) {
            if (pos + 1 > avail) return false;
            disp = (int64_t)(int8_t)buf[pos++];
        } else if (mod == 2u) {
            if (pos + 4 > avail) return false;
            int32_t d32;
            memcpy(&d32, &buf[pos], 4);
            pos += 4;
            disp = (int64_t)d32;
        }
    }

    if (opcode_has_imm8(out->enc, out->map, out->opcode)) {
        if (pos + 1 > avail) return false;
        out->has_imm8 = true;
        out->imm8 = buf[pos++];
    }

    if (pos > 15) {
        return false;
    }
    out->length = (uint8_t)pos;

    if (out->is_mem) {
        if (rip_relative) {
            out->mem_addr = seg_base + st->rip + (uint64_t)out->length + (uint64_t)disp;
        } else {
            out->mem_addr = addr + (uint64_t)disp;
        }
    }

    return true;
}
