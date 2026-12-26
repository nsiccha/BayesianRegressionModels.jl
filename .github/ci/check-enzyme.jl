# Load this in each test process before running any models. The JLL paths
# alone cannot rule out a second, stock library already in the process.
module CheckEnzyme

const started = time_ns()
atexit() do
    elapsed = (time_ns() - started) / 1e9
    println("TEST_PROCESS gc_seconds=", Base.gc_num().total_time / 1e9,
            " maxrss_bytes=", Sys.maxrss(), " elapsed_seconds=", elapsed)
end

using Enzyme, Libdl, SHA, TOML

dir = ENV["BRM_LIBENZYME"]
spec = TOML.parsefile(joinpath(ENV["BRM_ENZYME_TOOLS"], "bundle.toml"))
jll = Enzyme.Compiler.Enzyme_jll
Enzyme.dogfood_libenzyme().matches || error("Enzyme loaded a different native build")
for path in (jll.libEnzyme_path, jll.libEnzymeBCLoad_path)
    expected = joinpath(dir, basename(path))
    samefile(path, expected) || error("Unexpected Enzyme preference: $path")
    bytes2hex(open(sha256, path)) == spec["libraries"][basename(path)] || error("Wrong bytes: $path")
    # JLLWrappers can defer opening the bitcode helper until its first call.
    loaded = Libdl.dlpath(Libdl.dlopen(path))
    samefile(loaded, expected) || error("Wrong library loaded: $loaded")
    println("Verified loaded library ", loaded)
end
for path in Libdl.dllist()
    startswith(basename(path), "libEnzyme") || continue
    samefile(dirname(path), dir) || error("Another libEnzyme is loaded: $path")
end
end
