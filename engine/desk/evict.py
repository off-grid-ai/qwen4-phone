#!/usr/bin/env python3
"""Evict files from the page cache (POSIX_FADV_DONTNEED) and report how much of each is still cached (mincore).
A file still mapped by a live process keeps its pages: the report shows it, so a capped run can't silently use page
cache charged to another cgroup.  usage: evict.py FILE..."""
import ctypes, os, sys
libc = ctypes.CDLL('libc.so.6', use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
PG = os.sysconf('SC_PAGE_SIZE'); CH = 1 << 30; PROT_READ, MAP_SHARED = 1, 1
tot = 0
for p in sys.argv[1:]:
    p = os.path.realpath(p); n = os.path.getsize(p)
    fd = os.open(p, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    res = 0
    for off in range(0, n, CH):
        ln = min(CH, n - off); a = libc.mmap(None, ln, PROT_READ, MAP_SHARED, fd, off)
        vec = ctypes.create_string_buffer((ln + PG - 1) // PG)
        libc.mincore(a, ln, vec); res += sum(b & 1 for b in vec.raw) * PG
        libc.munmap(a, ln)
    os.close(fd); tot += res
    print(f'cached after evict: {res / 1e9:6.2f} GB  {os.path.basename(p)}')
print(f'total still cached: {tot / 1e9:.2f} GB')
