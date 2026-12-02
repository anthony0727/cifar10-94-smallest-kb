# STOKE int5 unpack task

Tiny STOKE target for the CIFAR-KB artifact's signed 5-bit unpack path.

Function:

```c++
int32_t unpack5(uint64_t word, uint32_t index)
```

It returns the sign-extended 5-bit lane at `index & 7`.

This is not the full CIFAR model. It is a bounded real-STOKE probe for the
low-level code shape that would matter if the raw loader moved from Python to a
native kernel.
