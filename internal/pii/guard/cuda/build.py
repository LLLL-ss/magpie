"""Compile the local CUDA kernels with NVRTC. No CUDA SDK or runtime needed by Magpie."""
import ctypes as c, os,sys
from pathlib import Path
root=Path(__file__).resolve().parent
lib=Path(sys.argv[1]).resolve()
with os.add_dll_directory(str(lib.parent)):
    rt=c.CDLL(str(lib))
    prog=c.c_void_p()
    source=(root/'guard.cu').read_bytes()
    assert rt.nvrtcCreateProgram(c.byref(prog),source,b'guard.cu',0,None,None)==0
    options=[b'--gpu-architecture=sm_120',b'--fmad=false',b'--std=c++17']
    rc=rt.nvrtcCompileProgram(prog,len(options),(c.c_char_p*len(options))(*options))
    size=c.c_size_t()
    rt.nvrtcGetProgramLogSize(prog,c.byref(size))
    log=c.create_string_buffer(size.value)
    rt.nvrtcGetProgramLog(prog,log)
    print(log.value.decode())
    if rc: raise SystemExit(rc)
    assert rt.nvrtcGetCUBINSize(prog,c.byref(size))==0
    binary=c.create_string_buffer(size.value)
    assert rt.nvrtcGetCUBIN(prog,binary)==0
    (root/'guard.sm120').write_bytes(binary.raw)
    print('cubin',size.value)
    rt.nvrtcDestroyProgram(c.byref(prog))
