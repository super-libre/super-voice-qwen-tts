# The NVIDIA driver's kernel cache is off

CUDA builds of this backend set `CUDA_CACHE_DISABLE=1` for their own process
as it starts, unless its environment already sets the variable.

The NVIDIA driver keeps the machine code it assembles from PTX in a cache of
its own, `~/.nv/ComputeCache` unless `CUDA_CACHE_PATH` says otherwise.
CubeCL, which compiles this backend's kernels, has the driver assemble each
kernel once and keeps the machine code in its own kernel cache, in the
backend's cache directory. Every later load hands the driver CubeCL's copy,
so the driver's copy is never read back.

It still takes disk space: on an RTX 3090, the first load of a model in a
Super Voice backend wrote 316–593 MB to the driver's cache, on top of the
610–716 MB in CubeCL's. With the driver's cache off, nothing is written
there, and a load from a warm kernel cache takes as long as before.

Anything else that runs CubeCL's CUDA backend with its kernel cache on can
turn the driver's cache off the same way: set `CUDA_CACHE_DISABLE=1` before
CUDA initializes. To keep the driver's cache for this backend, start it with
`CUDA_CACHE_DISABLE=0`.
