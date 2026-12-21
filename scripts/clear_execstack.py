"""Clear the "executable stack" flag in ELF64 libraries, like `execstack -c`.

glibc 2.41 and later refuse to dlopen() a library that asks for an executable stack.
In TensorRT 8.6.1 that is libnvinfer_builder_resource.so, which is needed to build an engine.
"""
import struct
import sys

PT_GNU_STACK, PF_X = 0x6474E551, 1
for path in sys.argv[1:]:
    b = bytearray(open(path, "rb").read())
    if b[:4] != b"\x7fELF" or b[4] != 2:
        continue
    phoff = struct.unpack_from("<Q", b, 0x20)[0]
    size, count = struct.unpack_from("<HH", b, 0x36)
    for i in range(count):
        kind, flags = struct.unpack_from("<II", b, phoff + i * size)
        if kind == PT_GNU_STACK and flags & PF_X:
            struct.pack_into("<I", b, phoff + i * size + 4, flags & ~PF_X)
            open(path, "wb").write(b)
            print("cleared:", path)
