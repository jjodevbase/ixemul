/*-
 * Copyright (c) 1990 The Regents of the University of California.
 * All rights reserved.
 *
 * This code is derived from software contributed to Berkeley by
 * the Systems Programming Group of the University of Utah Computer
 * Science Department.
 *
 * Redistribution and use in source and binary forms are permitted
 * provided that: (1) source distributions retain this entire copyright
 * notice and comment, and (2) distributions including binaries display
 * the following acknowledgement:  ``This product includes software
 * developed by the University of California, Berkeley and its contributors''
 * in the documentation or other materials provided with the distribution
 * and in all advertising materials mentioning features or use of this
 * software. Neither the name of the University nor the names of its
 * contributors may be used to endorse or promote products derived
 * from this software without specific prior written permission.
 * THIS SOFTWARE IS PROVIDED ``AS IS'' AND WITHOUT ANY EXPRESS OR
 * IMPLIED WARRANTIES, INCLUDING, WITHOUT LIMITATION, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE.
 */

/*
 * Revision 1.7  2026/12/29  ChatGPT modifications (JJ)
 *
 *   Replace counted alignment loops on 68020/68030 and 68040
 *   with direct byte and word copies, deducting the alignment
 *   count once. Preserve the existing modulo-4 alignment policy
 *   for copies of at least 16 bytes.
 *
 *   Simplify 68060 alignment by replacing the previous 16- and
 *   64-byte thresholds with a single 64-byte threshold for
 *   destination alignment, regardless of source alignment.
 *   Use direct byte and word copies and eliminate source
 *   alignment checks and counted alignment loops.
 *
 *   Optimize 68060 longword remainder handling using seven
 *   unrolled MOVE.L instructions and a PC-relative indexed jump.
 *   Skip the jump when no longwords remain.
 *
 * Revision 1.6  2026/12/26  Claude/ChatGPT modifications (JJ)
 *
 *   Simplify forward and backward alignment routing on 68060.
 *   Move the mixed-alignment length check inline and remove the
 *   out-of-line branch stubs. Preserve the 64-byte threshold,
 *   destination alignment strategy, and all copy loops.
 *
 * Revision 1.5  2026/12/24  ChatGPT modifications (JJ)
 *
 *   On 68060, also align the destination when address residues
 *   differ and the copy is at least 64 bytes. Reuse the existing
 *   forward and backward alignment loops. The source remains
 *   unaligned during the longword copy in this case.
 *
 * Revision 1.4  2026/12/23  ChatGPT modifications (JJ)
 *
 *   Use the common modulo-4 alignment strategy on 68060 as on
 *   68020/68030 and 68040 for forward and backward copies of at
 *   least 16 bytes.
 *
 *   Check destination alignment first in all three implementations.
 *   Enter the longword path directly when the destination is already
 *   aligned; otherwise check for matching source alignment.
 *   Skip the pre-pass when alignments differ.
 *
 *   Compute the number of alignment bytes once, deduct it from
 *   the remaining length and use a counted byte loop.
 *
 *   Reuse remainder byte loops for 1-3 byte copies and eliminate
 *   duplicate small-copy loops. Preserve the existing 16-byte
 *   (68020/68030 and 68040) and 32-byte (68060) unrolled loops,
 *   overlap-safe copying, and the 68000/68010 implementation.
 *
 *  The address alignment optimizations were inspired in part by
 *  the m68k memmove implementation in AmigaPorts newlib, which
 *  is derived from the public-domain libnix bcopy implementation.
 *
 * Revision 1.3  2026/10/20  ChatGPT modifications (JJ)
 *
 *   Optimized small-block handling in the 68020/68030, 68040 and 68060
 *   implementations by using the existing longword/remainder paths where
 *   appropriate while preserving the original alignment routing for larger
 *   68020/68030 and 68040 copies.
 *
 *   Added dedicated 68040 small-copy loop labels so the size check is not
 *   repeated for each byte in 1-3 byte forward and backward copies.
 *
 *   Removed redundant tstl instructions from all CPU-specific bcopy()
 *   implementations.  MOVE.L already sets the condition codes.
 *
 * Revision 1.2  2026/06/23  ChatGPT modifications (JJ)
 *
 *   Restored the original bcopy() len <= 0 no-op guard in all
 *   CPU-specific implementations.  This preserves the historical
 *   behavior for zero or negative counts while leaving the copy loops
 *   and CPU dispatch unchanged.
 *
 * Revision 1.1  2026/06/23  ChatGPT modifications (JJ)
 *
 *   Added compile-time selection of CPU-specific bcopy()
 *   implementations for 68000/68010, 68020/68030, 68040 and 68060.
 *
 *   Preserved the original alignment-safe 68000/68010 implementation.
 *   Added 68020/68030 and 68040 paths using four-longword unrolled
 *   copy loops, with an alignment pre-pass when the source and
 *   destination have matching alignment.
 *
 *   Added a 68060 path using eight-longword unrolled copy loops without
 *   an alignment pre-pass.
 *
 *   All implementations preserve overlap-safe forward and backward
 *   copying and use only caller-saved registers.
 */

/*
 * CPU-selected bcopy for ixemul.
 *
 * Selection is done at compile time from the CPU macros emitted by gcc
 * for the selected -m680xx option.
 *
 * 68000/010:
 *      original 68000-safe routine; avoids odd longword accesses.
 *
 * 68020/030:
 *      020+ routine; permits unaligned longword accesses, but aligns
 *      when src/dst share modulo-4 alignment; 4-longword unroll.
 *
 * 68040:
 *      040 routine; permits unaligned longword accesses, but aligns
 *      when src/dst share modulo-4 alignment; 4-longword unroll.
 *
 * 68060:
 *      060 routine; aligns the destination at 64 bytes and up,
 *      regardless of source alignment.
 *      8-longword unroll.
 *
 * All variants:
 *      - overlap-safe, like memmove
 *      - conservatively copy backward if src < dst
 *      - use only caller-saved registers: d0/d1/a0/a1
 */

#include "defs.h"

/*
 * CPU selection.
 *
 * Common gcc/m68k defines include forms such as:
 *      __mc68020__, mc68020
 *      __mc68030__, mc68030
 *      __mc68040__, mc68040
 *      __mc68060__, mc68060
 *
 * Order matters: test 68060 and 68040 before 68020/030.
 */

#if defined(__mc68060__) || defined(mc68060) || \
    defined(__m68060__)  || defined(m68060)
#define BCOPY_CPU_060 1

#elif defined(__mc68040__) || defined(mc68040) || \
      defined(__m68040__)  || defined(m68040)
#define BCOPY_CPU_040 1

#elif defined(__mc68030__) || defined(mc68030) || \
      defined(__m68030__)  || defined(m68030)  || \
      defined(__mc68020__) || defined(mc68020) || \
      defined(__m68020__)  || defined(m68020)
#define BCOPY_CPU_020 1

#else
#define BCOPY_CPU_000 1
#endif

/*
 * void bcopy(const void *src, void *dst, size_t len);
 *
 * stack layout:
 *   sp+4  = src
 *   sp+8  = dst
 *   sp+12 = len
 */

#if BCOPY_CPU_060

/*
 * 68060-optimized bcopy.
 *
 * Notes:
 *      - 68060-only
 *      - aligns the destination for copies of at least 64 bytes
 *      - uses direct byte/word copies for alignment, without source checks
 *      - uses 8-longword unrolled loops for large blocks
 *      - uses only caller-saved registers: d0/d1/a0/a1
 */

ENTRY(bcopy)
asm("
        movl    sp@(12),d1           /* length */
        jle     .done                /* len <= 0 -> nothing to do */

        movl    sp@(4),a0            /* src */
        movl    sp@(8),a1            /* dst */

        cmpl    a1,a0
        blo     .backward            /* copy backwards if src < dst */

/* ------------------------------------------------------------------ */
/* Forward copy                                                       */
/* ------------------------------------------------------------------ */

.forward:
        cmpl    #4,d1                /* 1-3 bytes: use byte loop */
        blo     .f_b_loop

        cmpl    #64,d1               /* align dst for len >= 64 */
        blo     .f_lw_entry

        movl    a1,d0                /* destination alignment */
        btst    #0,d0
        beq     .f_align_word
        movb    a0@+,a1@+
        subql   #1,d1

.f_align_word:
        movl    a1,d0
        btst    #1,d0
        beq     .f_lw_entry
        movw    a0@+,a1@+
        subql   #2,d1

.f_lw_entry:
        movl    d1,d0
        lsrl    #5,d0                /* 32-byte / 8-longword blocks */
        beq     .f_lw_rem

.f_lw_unroll:
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        subql   #1,d0
        bne     .f_lw_unroll

.f_lw_rem:
        /*
         * d1 holds the byte count after any pre-alignment.
         * Bits 2-4 give the remaining longwords after 32-byte blocks.
         * Each MOVE.L below is exactly two bytes. Jump backwards
         * from the tail label by two bytes per remaining longword.
         */
        movl    d1,d0
        andl    #28,d0
        beq     .f_tail
        lsrl    #1,d0
        negl    d0
        jmp     pc@(.f_tail,d0:w)

        movl    a0@+,a1@+
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        movl    a0@+,a1@+

.f_tail:
        andl    #3,d1                /* remaining bytes */
        beq     .done

.f_b_loop:
        movb    a0@+,a1@+
        subql   #1,d1
        bne     .f_b_loop
        rts

/* ------------------------------------------------------------------ */
/* Backward copy                                                      */
/* ------------------------------------------------------------------ */

.backward:
        addl    d1,a0                /* src end */
        addl    d1,a1                /* dst end */

        cmpl    #4,d1                /* 1-3 bytes: use byte loop */
        blo     .b_b_loop

        cmpl    #64,d1               /* align dst for len >= 64 */
        blo     .b_lw_entry

        movl    a1,d0                /* destination alignment */
        btst    #0,d0
        beq     .b_align_word
        movb    a0@-,a1@-
        subql   #1,d1

.b_align_word:
        movl    a1,d0
        btst    #1,d0
        beq     .b_lw_entry
        movw    a0@-,a1@-
        subql   #2,d1

.b_lw_entry:
        movl    d1,d0
        lsrl    #5,d0                /* 32-byte / 8-longword blocks */
        beq     .b_lw_rem

.b_lw_unroll:
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        subql   #1,d0
        bne     .b_lw_unroll

.b_lw_rem:
        /*
         * d1 holds the byte count after any pre-alignment.
         * Bits 2-4 give the remaining longwords after 32-byte blocks.
         * Each MOVE.L below is exactly two bytes. Jump backwards
         * from the tail label by two bytes per remaining longword.
         */
        movl    d1,d0
        andl    #28,d0
        beq     .b_tail
        lsrl    #1,d0
        negl    d0
        jmp     pc@(.b_tail,d0:w)

        movl    a0@-,a1@-
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        movl    a0@-,a1@-

.b_tail:
        andl    #3,d1
        beq     .done

.b_b_loop:
        movb    a0@-,a1@-
        subql   #1,d1
        bne     .b_b_loop

.done:
        rts
");

#elif BCOPY_CPU_040

/*
 * 68040-optimized bcopy.
 *
 * Notes:
 *      - 68040-only
 *      - permits unaligned longword accesses
 *      - aligns when src and dst share modulo-4 alignment
 *      - byte loop for small blocks
 *      - 4-longword unrolled loops for larger blocks
 *      - uses only caller-saved registers: d0/d1/a0/a1
 */

ENTRY(bcopy)
asm("
        movl    sp@(12),d1          /* d1 = len */
        jle     bcdone_bcopy_040    /* len <= 0 -> nothing to do */

        movl    sp@(4),a0           /* a0 = src */
        movl    sp@(8),a1           /* a1 = dst */

        cmpl    a1,a0
        blo     bcback_040          /* src < dst -> copy backwards */

/* ------------------------------------------------------------------ */
/* Forward copy: src >= dst                                           */
/* ------------------------------------------------------------------ */

bcforw_040:
        cmpl    #16,d1              /* small block */
        blo     bcf_small_040

        /* An aligned destination needs no pre-pass. */
        movl    a1,d0
        andb    #3,d0
        beq     bcf_lw_entry_040

        /* Low address bits must match to align both pointers. */
        subl    a0,d0
        andb    #3,d0
        bne     bcf_lw_entry_040

        movl    a1,d0
        negl    d0
        andl    #3,d0               /* (-dst) & 3: bytes to align */
        subl    d0,d1               /* deduct all alignment bytes once */

        lsrl    #1,d0               /* Z: 1 byte; C: odd count */
        beq     bcf_align_byte_040
        bcc     bcf_align_word_040
        movb    a0@+,a1@+           /* 3 bytes: byte, then word */
bcf_align_word_040:
        movw    a0@+,a1@+
        bra     bcf_lw_entry_040
bcf_align_byte_040:
        movb    a0@+,a1@+

bcf_lw_entry_040:
        movl    d1,d0
        lsrl    #4,d0               /* 16-byte / 4-longword blocks */
        beq     bcf_lw_rem_040

bcf_lw_unroll_040:
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        subql   #1,d0
        bne     bcf_lw_unroll_040

bcf_lw_rem_040:
        /*
         * d1 holds the remaining byte count after any pre-align bytes.
         * It is not decremented by the 16-byte block loop.
         * Remaining forward longwords after 16-byte / 4-longword blocks:
         *     (d1 >> 2) & 3
         * Tail bytes are later computed as d1 & 3.
         */
        movl    d1,d0
        lsrl    #2,d0               /* d0 = len / 4 */
        andl    #3,d0               /* remaining longwords */
        beq     bcf_tail_040

bcf_lw_loop_040:
        movl    a0@+,a1@+
        subql   #1,d0
        bne     bcf_lw_loop_040

bcf_tail_040:
        /*
         * d1 holds the remaining byte count after any pre-align bytes.
         * Tail bytes are:
         *     d1 & 3
         */

        andl    #3,d1               /* remaining bytes */
        beq     bcdone_bcopy_040

bcf_b_loop_040:
        movb    a0@+,a1@+           /* copy byte */
        subql   #1,d1
        bne     bcf_b_loop_040
        rts

bcf_small_040:
        cmpl    #4,d1               /* 1-3 bytes: use byte loop */
        bhs     bcf_lw_entry_040    /* 4-15 bytes: use longword/remainder path */
        bra     bcf_b_loop_040      /* reuse byte remainder loop */

/* ------------------------------------------------------------------ */
/* Backward copy: src < dst                                           */
/* ------------------------------------------------------------------ */

bcback_040:
        addl    d1,a0               /* a0 = src + len */
        addl    d1,a1               /* a1 = dst + len */

        cmpl    #16,d1              /* small block */
        blo     bcb_small_040

        /* An aligned destination needs no pre-pass. */
        movl    a1,d0
        andb    #3,d0
        beq     bcb_lw_entry_040

        /* Low address bits must match to align both pointers. */
        subl    a0,d0
        andb    #3,d0
        bne     bcb_lw_entry_040

        movl    a1,d0
        andl    #3,d0               /* dst_end & 3: bytes to align */
        subl    d0,d1               /* deduct all alignment bytes once */

        lsrl    #1,d0               /* Z: 1 byte; C: odd count */
        beq     bcb_align_byte_040
        bcc     bcb_align_word_040
        movb    a0@-,a1@-           /* 3 bytes: byte, then word */
bcb_align_word_040:
        movw    a0@-,a1@-
        bra     bcb_lw_entry_040
bcb_align_byte_040:
        movb    a0@-,a1@-

bcb_lw_entry_040:
        movl    d1,d0
        lsrl    #4,d0               /* 16-byte / 4-longword blocks */
        beq     bcb_lw_rem_040

bcb_lw_unroll_040:
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        subql   #1,d0
        bne     bcb_lw_unroll_040

bcb_lw_rem_040:
        /*
         * d1 holds the remaining byte count after any pre-align bytes.
         * It is not decremented by the 16-byte block loop.
         * Remaining backward longwords after 16-byte / 4-longword blocks:
         *     (d1 >> 2) & 3
         * Tail bytes are later computed as d1 & 3.
         */
        movl    d1,d0
        lsrl    #2,d0               /* d0 = len / 4 */
        andl    #3,d0               /* remaining longwords */
        beq     bcb_tail_040

bcb_lw_loop_040:
        movl    a0@-,a1@-
        subql   #1,d0
        bne     bcb_lw_loop_040

bcb_tail_040:
        /*
         * d1 holds the remaining byte count after any pre-align bytes.
         * Tail bytes are:
         *     d1 & 3
         */

        andl    #3,d1               /* remaining bytes */
        beq     bcdone_bcopy_040

bcb_b_loop_040:
        movb    a0@-,a1@-           /* copy byte backwards */
        subql   #1,d1
        bne     bcb_b_loop_040

bcdone_bcopy_040:
        rts

bcb_small_040:
        cmpl    #4,d1               /* 1-3 bytes: use byte loop */
        bhs     bcb_lw_entry_040    /* 4-15 bytes: use longword/remainder path */
        bra     bcb_b_loop_040      /* reuse byte remainder loop */
");

#elif BCOPY_CPU_020

/*
 * 68020/030-optimized bcopy.
 *
 * Notes:
 *      - 68020/030 baseline
 *      - also safe as generic 020+ fallback
 *      - permits unaligned longword accesses
 *      - aligns when src and dst share modulo-4 alignment
 *      - uses 4-longword unrolled loops
 *      - uses only caller-saved registers: d0/d1/a0/a1
 */

ENTRY(bcopy)
asm("
        movl    sp@(12),d1          /* d1 = len */
        jle     bcdone_bcopy_020    /* len <= 0 -> nothing to do */

        movl    sp@(4),a0           /* a0 = src */
        movl    sp@(8),a1           /* a1 = dst */

        cmpl    a1,a0
        blo     bcback_020          /* src < dst -> copy backwards */

/* ------------------------------------------------------------------ */
/* Forward copy: src >= dst                                           */
/* ------------------------------------------------------------------ */

bcforw_020:
        cmpl    #16,d1              /* small block? */
        blo     bcf_small_020       /* len < 16 -> small-block path */

        /* An aligned destination needs no pre-pass. */
        movl    a1,d0
        andb    #3,d0
        beq     bcf_lw_entry_020

        /* Low address bits must match to align both pointers. */
        subl    a0,d0
        andb    #3,d0
        bne     bcf_lw_entry_020

        movl    a1,d0
        negl    d0
        andl    #3,d0               /* (-dst) & 3: bytes to align */
        subl    d0,d1               /* deduct all alignment bytes once */

        lsrl    #1,d0               /* Z: 1 byte; C: odd count */
        beq     bcf_align_byte_020
        bcc     bcf_align_word_020
        movb    a0@+,a1@+           /* 3 bytes: byte, then word */
bcf_align_word_020:
        movw    a0@+,a1@+
        bra     bcf_lw_entry_020
bcf_align_byte_020:
        movb    a0@+,a1@+

bcf_lw_entry_020:
        movl    d1,d0
        lsrl    #4,d0               /* d0 = len / 16 (4-longword blocks) */
        beq     bcf_lw_rem_020

bcf_lw_unroll_020:
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        movl    a0@+,a1@+
        subql   #1,d0
        bne     bcf_lw_unroll_020

bcf_lw_rem_020:
        /*
         * d1 is the remaining byte count after any pre-align bytes.
         * It is not decremented by the 16-byte block loop.
         * Remaining forward longwords after 16-byte / 4-longword blocks:
         *     (d1 >> 2) & 3
         * Tail bytes are later computed as d1 & 3.
         */

        movl    d1,d0
        lsrl    #2,d0               /* d0 = len / 4 (longwords) */
        andl    #3,d0               /* remaining longwords (0..3) */
        beq     bcf_tail_020

bcf_lw_loop_020:
        movl    a0@+,a1@+
        subql   #1,d0
        bne     bcf_lw_loop_020

bcf_tail_020:
        andl    #3,d1               /* remaining bytes */
        beq     bcdone_bcopy_020

bcf_b_loop_020:
        movb    a0@+,a1@+           /* copy remaining bytes */
        subql   #1,d1
        bne     bcf_b_loop_020
        rts

bcf_small_020:
        cmpl    #4,d1               /* 1-3 bytes: use byte loop */
        bhs     bcf_lw_entry_020    /* 4-15 bytes: use longword/remainder path */
        bra     bcf_b_loop_020      /* reuse byte remainder loop */

/* ------------------------------------------------------------------ */
/* Backward copy: src < dst                                           */
/* ------------------------------------------------------------------ */

bcback_020:
        addl    d1,a0               /* a0 = src + len */
        addl    d1,a1               /* a1 = dst + len */

        cmpl    #16,d1              /* small block? */
        blo     bcb_small_020       /* len < 16 -> small-block path */

        /* An aligned destination needs no pre-pass. */
        movl    a1,d0
        andb    #3,d0
        beq     bcb_lw_entry_020

        /* Low address bits must match to align both pointers. */
        subl    a0,d0
        andb    #3,d0
        bne     bcb_lw_entry_020

        movl    a1,d0
        andl    #3,d0               /* dst_end & 3: bytes to align */
        subl    d0,d1               /* deduct all alignment bytes once */

        lsrl    #1,d0               /* Z: 1 byte; C: odd count */
        beq     bcb_align_byte_020
        bcc     bcb_align_word_020
        movb    a0@-,a1@-           /* 3 bytes: byte, then word */
bcb_align_word_020:
        movw    a0@-,a1@-
        bra     bcb_lw_entry_020
bcb_align_byte_020:
        movb    a0@-,a1@-

bcb_lw_entry_020:
        movl    d1,d0
        lsrl    #4,d0               /* d0 = len / 16 (4-longword blocks) */
        beq     bcb_lw_rem_020

bcb_lw_unroll_020:
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        movl    a0@-,a1@-
        subql   #1,d0
        bne     bcb_lw_unroll_020

bcb_lw_rem_020:
        /*
         * d1 is the remaining byte count after any pre-align bytes.
         * It is not decremented by the 16-byte block loop.
         * Remaining backward longwords after 16-byte / 4-longword blocks:
         *     (d1 >> 2) & 3
         * Tail bytes are later computed as d1 & 3.
         */

        movl    d1,d0
        lsrl    #2,d0               /* d0 = len / 4 */
        andl    #3,d0
        beq     bcb_tail_020

bcb_lw_loop_020:
        movl    a0@-,a1@-
        subql   #1,d0
        bne     bcb_lw_loop_020

bcb_tail_020:
        andl    #3,d1               /* remaining bytes */
        beq     bcdone_bcopy_020

bcb_b_loop_020:
        movb    a0@-,a1@-           /* copy remaining bytes backwards */
        subql   #1,d1
        bne     bcb_b_loop_020

bcdone_bcopy_020:
        rts

bcb_small_020:
        cmpl    #4,d1               /* 1-3 bytes: use byte loop */
        bhs     bcb_lw_entry_020    /* 4-15 bytes: use longword/remainder path */
        bra     bcb_b_loop_020      /* reuse byte remainder loop */
");

#else  /* BCOPY_CPU_000 */

/*
 * 68000/68010-safe bcopy.
 *
 * Notes:
 *      - preserves original 68000-safe behavior
 *      - avoids odd longword accesses
 *      - uses only caller-saved registers: d0/d1/a0/a1
 */

ENTRY(bcopy)
asm("
	movl	sp@(12),d1	/* check count */
	jle	bcdone_bcopy	/* count <= 0, don't do anything */
	movl	sp@(4),a0	/* src address */
	movl	sp@(8),a1	/* dest address */
	cmpl	a1,a0		/* src before dest? */
	blo	bcback		/* yes, must copy backwards */
	movl	a0,d0
	btst	#0,d0		/* src address odd? */
	jeq	bcfeven		/* no, skip alignment */
	movb	a0@+,a1@+	/* yes, copy a byte */
	subql	#1,d1		/* adjust count */
	jeq	bcdone_bcopy	/* count 0, all done  */
bcfeven:
	movl	a1,d0
	btst	#0,d0		/* dest address odd? */
	jne	bcfbloop	/* yes, no hope for alignment, copy bytes */
	movl	d1,d0		/* no, both even */
	lsrl	#2,d0		/* convert count to longword count */
	jeq	bcfbloop	/* count 0, skip longword loop */
bcflloop:
	movl	a0@+,a1@+	/* copy a longword */
	subql	#1,d0		/* adjust count */
	jne	bcflloop	/* still more, keep copying */
	andl	#3,d1		/* what remains */
	jeq	bcdone_bcopy	/* nothing, all done */
bcfbloop:
	movb	a0@+,a1@+	/* copy a byte */
	subql	#1,d1		/* adjust count */
	jne	bcfbloop	/* still more, keep going */
bcdone_bcopy:
	rts
bcback:
	addl	d1,a0		/* src pointer to end */
	addl	d1,a1		/* dest pointer to end */
	movl	a0,d0
	btst	#0,d0		/* src address odd? */
	jeq	bcbeven		/* no, skip alignment */
	movb	a0@-,a1@-	/* yes, copy a byte */
	subql	#1,d1		/* adjust count */
	jeq	bcdone_bcopy	/* count 0, all done  */
bcbeven:
	movl	a1,d0
	btst	#0,d0		/* dest address odd? */
	jne	bcbbloop	/* yes, no hope for alignment, copy bytes */
	movl	d1,d0		/* no, both even */
	lsrl	#2,d0		/* convert count to longword count */
	jeq	bcbbloop	/* count 0, skip longword loop */
bcblloop:
	movl	a0@-,a1@-	/* copy a longword */
	subql	#1,d0		/* adjust count */
	jne	bcblloop	/* still more, keep copying */
	andl	#3,d1		/* what remains */
	jeq	bcdone_bcopy	/* nothing, all done */
bcbbloop:
	movb	a0@-,a1@-	/* copy a byte */
	subql	#1,d1		/* adjust count */
	jne	bcbbloop	/* still more, keep going */
	rts
");

#endif
