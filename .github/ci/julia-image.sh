#!/usr/bin/env bash
# JuliaLang/julia#52644 can change the name of a distribution during RK
# lowering. Rebuild only the system image, using Julia 1.10.12's sysimage.mk
# recipe and the two public backports of JuliaLang/julia#52092 and #53720.
set -euo pipefail
export JULIA_LOAD_PATH=@stdlib JULIA_NUM_THREADS=1
export JULIA_BINDIR
JULIA_BINDIR=$(julia --startup-file=no -e '@assert VERSION == v"1.10.12"; print(Sys.BINDIR)')
build=$(mktemp -d "$RUNNER_TEMP/julia-image.XXXXXXXX")
cp -R "$JULIA_BINDIR/../share/julia/base" "$build/base"
cd "$build/base"
file=compiler/ssair/inlining.jl
url=https://raw.githubusercontent.com/nsiccha/julia
# A short outage can outlast curl's first three retries (1 + 2 + 4 s).
download_source() {
    echo "Downloading $1"
    curl -fsSL --retry 6 --retry-max-time 90 --retry-connrefused \
        --connect-timeout 10 --max-time 30 "$1" -o "$2"
}
download_source "$url/c4ece96a50644e2e3b1504c113658bf2ed9322de/base/$file" before
download_source "$url/9027ed824e26fe5214ad3bf7568b7de5f30178aa/base/$file" after
diff -u before after > inlining.patch || test "$?" = 1
patch --batch --fuzz=0 "$file" < inlining.patch
download_source https://raw.githubusercontent.com/JuliaLang/julia/v1.10.12/contrib/generate_precompile.jl generate_precompile.jl
sha256sum -c <<'CHECKSUMS'
6a7bcd040c5b29a9e4546902d14bb94c5260d791e7f167caa47a7059808c60c0  compiler/ssair/inlining.jl
8b8b45f01763e36dd9083189fa40d0fcdba4a0f2bfe2e31361928befa40cb52c  generate_precompile.jl
CHECKSUMS

jl=(julia --startup-file=no -C "$JULIA_CPU_TARGET")
"${jl[@]}" -g0 -O0 --output-ji "$build/compiler.ji" compiler/compiler.jl
"${jl[@]}" -g1 -O0 -J "$build/compiler.ji" --output-ji "$build/sys.ji" sysimg.jl ./
"${jl[@]}" -O3 -J "$build/sys.ji" --output-o "$build/sys.a" generate_precompile.jl
lib="$JULIA_BINDIR/../lib"
g++ -shared -fPIC -o "$build/sys.so" -L"$lib/julia" -L"$lib" \
    -Wl,--whole-archive "$build/sys.a" -Wl,--no-whole-archive -ljulia-internal -ljulia

# Check dispatch on both kinds of tuple type before resolving any packages.
julia --startup-file=no -J "$build/sys.so" -e '
    struct Argument
        value::Type{<:Tuple}
    end
    select(::UnionAll) = :family
    select(::DataType) = :concrete
    check(x::Argument) = select(x.value)
    @assert check(Argument(Tuple{})) === :concrete
    @assert check(Argument(Tuple{<:Integer})) === :family
    println("Julia ", VERSION, " with the fix for JuliaLang/julia#52644")
'
echo "BRM_SYSIMAGE=$build/sys.so" >> "$GITHUB_ENV"
