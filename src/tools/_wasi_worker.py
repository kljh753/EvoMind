"""Isolated worker entrypoint, launched by WasiPython with a clean environment and fixed code."""

import json
import sys
from pathlib import Path


TEST_PROGRAM = """
import importlib.util, sys, unittest
spec = importlib.util.spec_from_file_location('task_under_test',sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
suite = unittest.defaultTestLoader.loadTestsFromModule(module)
if not suite.countTestCases():
    sys.exit('No unittest cases found')
result = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(0 if result.wasSuccessful() and result.testsRun > len(result.skipped) else 1)
"""


def worker():
    sys.path.append(sys.argv[1])
    import wasmtime

    config = wasmtime.Config()
    config.consume_fuel = True
    config.cranelift_opt_level = "none"
    config.wasm_threads = False
    engine = wasmtime.Engine(config)
    root = Path.cwd()
    module = wasmtime.Module.from_file(engine,str(root/"runtime"/"python.wasm"))
    linker = wasmtime.Linker(engine)
    linker.define_wasi()
    wasi = wasmtime.WasiConfig()
    wasi.argv = ["python","-B","-s","-S","-X","utf8"] + (
        ["-c",TEST_PROGRAM,sys.argv[2]] if sys.argv[3]=="test" else [sys.argv[2]])
    wasi.env = [("PYTHONHOME","/python"),("PYTHONPATH","."),("PYTHONUTF8","1")]
    wasi.preopen_dir(str(root/"runtime"), "/python", fs_mutable=False)
    wasi.preopen_dir(str(root/"work"), ".", fs_mutable=False)
    stdout, stderr = bytearray(), bytearray()
    truncated = False

    def writer(destination):
        def write(data):
            nonlocal truncated
            room = max(0,12288-len(destination))
            destination.extend(data[:room])
            truncated |= len(data)>room
            return len(data)
        return write

    wasi.stdout_custom = writer(stdout)
    wasi.stderr_custom = writer(stderr)
    code, error = 0, None
    with wasmtime.Store(engine) as store:
        store.set_limits(memory_size=96*1024*1024,table_elements=100000,instances=1,memories=1)
        # Importing unittest and formatting a failing traceback both run inside the guest.
        fuel = 8_000_000_000 if sys.argv[3]=="test" else 1_500_000_000
        store.set_fuel(fuel)
        store.set_wasi(wasi)
        try:
            instance = linker.instantiate(store,module)
            instance.exports(store)["_start"](store)
        except wasmtime.ExitTrap as exit_trap:
            code = exit_trap.code
        except wasmtime.Trap as trap:
            code = None
            error = "sandbox_fuel" if trap.trap_code==wasmtime.TrapCode.OUT_OF_FUEL else "sandbox_trap"
        consumed = fuel - store.get_fuel()
    receipt = dict(exit_code=code, timed_out=False, truncated=truncated, fuel_used=consumed,
                   stdout=stdout.decode("utf8","replace"), stderr=stderr.decode("utf8","replace"))
    if error:
        receipt["error"] = error
    print(json.dumps(receipt,ensure_ascii=True),flush=True)


if __name__=="__main__":
    worker()
