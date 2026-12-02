# STOKE Result: int5 `unpack5`

Date: 2026-06-07 KST

## Target

```c++
extern "C" int32_t unpack5(uint64_t word, uint32_t index) {
  uint32_t shift = (index & 7u) * 5u;
  uint32_t raw = (uint32_t)((word >> shift) & 31u);
  return (raw & 16u) ? (int32_t)(raw - 32u) : (int32_t)raw;
}
```

## Environment

- Docker image: `stoke-cifar-gym:search`
- STOKE binary: `/home/stoke/stoke/bin/stoke_search`
- Host: Mac mini arm64, Docker `--platform linux/amd64`

## What Worked

`stoke extract` worked and produced `bins/unpack5.s`.

Binary tracing testcase generation failed under Docker-on-Mac/qemu:

```text
E:Child ptraceme failed: Function not implemented
E:Resuming child failed: Function not implemented
FATAL ERROR: Unspecified pintool error 65280!
```

STOKE autogen testcase mode worked:

```bash
stoke testcase \
  --target bins/unpack5.s \
  --def_in "{ %rbp %rsp %rdi %rsi }" \
  --live_out "{ %rax }" \
  --register_mask "rsi=0x7" \
  --max_testcases 256 \
  --out test.tc \
  --live_dangerously
```

Full stochastic instruction search repeatedly found smaller correct candidates,
but crashed with `Illegal instruction` before writing the result. This is likely
the old x86 STOKE binary plus Docker amd64 emulation proposing/running an
unsupported instruction.

Constrained delete-only search completed:

```bash
stoke_search --config delete_only.conf
```

## Verified Rewrite

STOKE reported:

```text
Starting cost:       42
Lowest correct cost: 30
Search terminated successfully with a verified rewrite.
```

Original extracted body:

```asm
andl $0x7, %esi
leal (%rsi,%rsi,4), %ecx
shrq %cl, %rdi
movl %edi, %edx
andl $0x1f, %edx
andl $0x10, %edi
leal -0x20(%rdx), %eax
cmovel %edx, %eax
retq
```

Delete-only STOKE result:

```asm
leal (%rsi,%rsi,4), %ecx
shrq %cl, %rdi
movl %edi, %edx
andl $0x1f, %edx
andl $0x10, %edi
leal -0x20(%rdx), %eax
cmovel %edx, %eax
retq
```

It removed `andl $0x7, %esi`. This is correct only under the declared input
domain `rsi & 0x7`, matching the testcase mask. It is not a general replacement
for arbitrary `index`.

## Impact on CIFAR-KB Artifact

No impact yet. The published 68,089-byte CIFAR artifact is still Python/PyTorch
loader based. This STOKE run only proves the real STOKE backend can optimize a
tiny relevant x86 block when the problem is scoped tightly enough.
