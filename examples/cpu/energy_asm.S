// x86-64 System V: rdi = PCM16 samples, rsi = sample count, rdx = output.
.text
.globl energy_asm
.type energy_asm, @function
energy_asm:
    cmp $400, %rsi
    jb .Ltail
    vpcmpeqd %ymm4, %ymm4, %ymm4
    vpsrlq $32, %ymm4, %ymm4

    .p2align 5
.Lframe:
    vpxor %ymm0, %ymm0, %ymm0
    vpxor %ymm1, %ymm1, %ymm1
    .set .Loffset, 0
    .rept 25
        vmovdqu .Loffset(%rdi), %ymm2
        vpmaddwd %ymm2, %ymm2, %ymm2
        vpand %ymm4, %ymm2, %ymm3
        vpsrlq $32, %ymm2, %ymm2
        vpaddq %ymm3, %ymm0, %ymm0
        vpaddq %ymm2, %ymm1, %ymm1
        .set .Loffset, .Loffset + 32
    .endr

    vpaddq %ymm0, %ymm1, %ymm0
    vextracti128 $1, %ymm0, %xmm1
    vpaddq %xmm1, %xmm0, %xmm0
    vpsrldq $8, %xmm0, %xmm1
    vpaddq %xmm1, %xmm0, %xmm0
    vmovq %xmm0, (%rdx)
    add $320, %rdi
    sub $160, %rsi
    add $8, %rdx
    cmp $400, %rsi
    jae .Lframe
    vzeroupper
.Ltail:
    jmp energy_avx2@PLT
.size energy_asm, .-energy_asm
.section .note.GNU-stack,"",@progbits
