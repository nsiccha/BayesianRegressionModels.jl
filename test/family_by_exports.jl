# family_by laws and geometry must remain graphs at the exporter boundary.
# Run with RK_JAX_PYTHON=<Python with JAX> BRM_JAX_REQUIRE=1.
include("rk_consumer_support.jl")
include("jax_module_driver.jl")
using ReactiveKernelsJAX, ReactiveKernelsCpp
import boost_jll

const FAMILY_BY_CXX = Sys.which("c++")
const FAMILY_BY_CPP_ENZYME = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
const FAMILY_BY_CLANG = get(ENV, "RK_CPP_CLANG", "clang++")
const FAMILY_BY_OPT = get(ENV, "RK_CPP_OPT", "opt")
# ReactiveKernels 0.2 differentiates `loggamma` through Boost's `digamma`, so
# the C++ of a graph that calls it (the NB2 density) includes Boost's headers.
const FAMILY_BY_BOOST = get(ENV, "RK_CPP_BOOST_INCLUDE",
    joinpath(boost_jll.artifact_dir, "include"))
const FamilyByNB2 = BRM.NegativeBinomial2
family_cpp_literal(x::Integer) = string(x)
family_cpp_literal(x::AbstractFloat) = isinf(x) ? (x > 0 ? "INFINITY" : "-INFINITY") : repr(x)

@stestset "family_by NB2 graph and direct constructor checks" begin
    model = @rkppl begin
        y .~ FamilyByNB2.(mu, phi)
    end
    function graph_density(mu, phi, y)
        bound = model(; mu, phi) | (; y)
        built = build_kernel(bound)
        Base.invokelatest(prepare_query(built, bound, :sampler), Float64[])
    end
    for y in ([0, 1, 3], [0.0, 1.0, 3.0], [0.5, -1.0])
        expected = sum(logpdf.(NegativeBinomial2(1.2, 2.0), y))
        @test graph_density(1.2, 2.0, y) ≈ expected
    end
    for bad in (0.0, -1.0, NaN, -Inf), (mu, phi) in ((bad, 1.0), (1.0, bad))
        @test_throws DomainError NegativeBinomial2(mu, phi)
        @test_throws ReactiveKernels.NumericalFailure graph_density(mu, phi, [0, 1])
        @test NegativeBinomial2(mu, phi; check_args=false) isa NegativeBinomial2
    end
    @test_throws ReactiveKernels.NumericalFailure graph_density(Inf, 1.0, [0, 1])
    @test_throws ReactiveKernels.NumericalFailure graph_density(1.0, Inf, [0, 1])
end

@stestset "NB2 rejects invalid proposals and recovers on the same sampler" begin
    # family_by uses BRM's distribution graph. A plain NB2 response can
    # instead use RKPPL's built-in law. At a or b = -1 we get 0/0.
    data = (; y=[1, 3], code=[1, 2])
    model = @brm data begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        mu = (1 + a) / (1 - a^2)
        phi = (1 + b) / sqrt(1 + b)
        y .~ family_by.(code, Poisson(1.0), NegativeBinomial2(mu, phi))
    end
    rk = RKBRMI(model)
    names = coordinate_names(rk.model.layout)
    point(a, b) = [n == :a ? a : b for n in names]
    @test Set(names) == Set((:a, :b))
    good = point(0.1, 0.3)
    problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse), u0=zeros(2))
    function oracle(u)
        a, b = u[coordinate(names, :a)], u[coordinate(names, :b)]
        shape = sqrt(1 + b)
        mean = 1 / (1 - a)
        sum(logpdf.(Normal(), u)) + logpdf(Poisson(1.0), data.y[1]) +
            logpdf(NegativeBinomial(shape, shape / (shape + mean)), data.y[2])
    end
    expected = check_consumer_point(problem, good, oracle)
    g = similar(good)
    @test isequal(sampler_value_and_gradient!(problem, g, good), expected)
    for bad in (point(-1.0, 0.0), point(1.0, 0.0), point(2.0, 0.0), point(0.0, -1.0))
        before = copy(bad)
        @test LogDensityProblems.logdensity(problem, bad) == -Inf
        value, gradient = sampler_value_and_gradient!(problem, g, bad)
        @test value == -Inf
        @test gradient === g && all(isnan, g)
        @test isequal(bad, before)
        @test LogDensityProblems.logdensity(problem, good) ≈ first(expected)
        @test isequal(sampler_value_and_gradient!(problem, g, good), expected)
    end

    # A domain error in the user's sqrt must still reach the caller.
    outside = point(0.0, -2.0)
    @test_throws DomainError LogDensityProblems.logdensity(problem, outside)
    @test_throws DomainError sampler_value_and_gradient!(problem, g, outside)
end

# entry_data's public ordering is the C header's ordering. These models have
# scalar/vector inputs and one scalar result; run all bindings in one binary.
function family_cpp_values(entry, backends, points; gradient=false)
    FAMILY_BY_CXX === nothing && error("family_by export checks require c++")
    body = IOBuffer()
    for (rk, us) in zip(backends, points), u in us
        println(body, "{")
        arguments = String[]
        for (i, value) in enumerate((u, values(entry_data(rk_bound_plan(rk)))...))
            name = "input_$i"
            if value isa AbstractVector
                type = eltype(value) <: Integer ? "int64_t" : "double"
                println(body, "std::vector<$type> $name = {", join(family_cpp_literal.(value), ","), "};")
                append!(arguments, ["$name.data()", "$name.size()"])
            else
                push!(arguments, family_cpp_literal(value))
            end
        end
        push!(arguments, "&result")
        if gradient
            println(body, "std::vector<double> derivative_buffer(", length(u), ", 0.0);")
            push!(arguments, "derivative_buffer.data()")
        end
        name = gradient ? "family_gradient_gradient" : "family_density"
        println(body, "double result = 0.0; int status = ", name, "(", join(arguments, ","), ");")
        println(body, "if (status) return status; std::cout << result;")
        gradient && println(body, "for (double derivative : derivative_buffer) std::cout << ' ' << derivative;")
        println(body, "std::cout << '\\n'; }")
    end
    mktempdir() do directory
        source, executable = joinpath(directory, "family.cpp"), joinpath(directory, "family")
        includes = isempty(FAMILY_BY_BOOST) ? `` : `-isystem $FAMILY_BY_BOOST`
        write(source, entry.source * "\n#include <iostream>\n#include <iomanip>\n#include <vector>\nint main() { std::cout << std::setprecision(17);\n" * String(take!(body)) * "return 0; }\n")
        if gradient
            primal, reverse = joinpath(directory, "primal.bc"), joinpath(directory, "reverse.bc")
            run(`$FAMILY_BY_CLANG -std=c++17 -O2 $includes -emit-llvm -c $source -o $primal`)
            run(`$FAMILY_BY_OPT -load-pass-plugin=$FAMILY_BY_CPP_ENZYME -passes=preserve-nvvm,enzyme $primal -o $reverse`)
            run(`$FAMILY_BY_CLANG -O2 $reverse -o $executable`)
        else
            run(`$FAMILY_BY_CXX -std=c++17 -O1 $includes $source -o $executable`)
        end
        rows = [parse.(Float64, split(line)) for line in split(chomp(read(`$executable`, String)), '\n')]
        gradient ? rows : only.(rows)
    end
end

function check_family_exports(model, datasets, oracle)
    println("family_by export check: bind and replay ", length(datasets), " datasets"); flush(stdout)
    backends = [check_rk_source_roundtrip(RKBRMI(model(data))) for data in datasets]
    points = [[zeros(rk.model.layout.total), fill(0.17, rk.model.layout.total)] for rk in backends]
    first_rk = first(backends)
    native = Float64[]
    gradients = Vector{Float64}[]
    println("family_by export check: native values and gradients"); flush(stdout)
    for (rk, data, us) in zip(backends, datasets, points)
        problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
        for u in us
            expected(v) = oracle(data, constrain(rk.model.layout, v)) + logjac(rk.model.layout, v)
            lp, g = check_consumer_point(problem, u, expected)
            push!(native, lp)
            push!(gradients, g)
        end
    end
    @testset "JAX" begin
        println("family_by export check: emit JAX"); flush(stdout)
        source = jax_source(first_rk.model, rk_bound_plan(first_rk))
        if brm_jax_require_python()
            println("family_by export check: execute JAX"); flush(stdout)
            result = brm_jax_run(source, [brm_jax_inputs(rk, source) for rk in backends], points)
            index = 0
            for (k, (rk, us)) in enumerate(zip(backends, points)), (j, u) in enumerate(us)
                index += 1
                p = result.datasets[k]["points"][j]
                for (name, preset) in (("log_density", :sampler), ("log_prior", :prior),
                        ("log_likelihood", :likelihood), ("log_jacobian", :log_jacobian))
                    expected = Base.invokelatest(prepare_query(rk.model, rk_bound_plan(rk), preset), u)
                    @test p[name]["eager"] ≈ expected atol=2e-10 rtol=2e-10
                    @test p[name]["jit"] ≈ expected atol=2e-10 rtol=2e-10
                    @test p[name]["jit_args"]["ok"]
                    if p[name]["jit_args"]["ok"]
                        @test p[name]["jit_args"]["value"] ≈ expected atol=2e-10 rtol=2e-10
                    end
                end
                @test p["grad"] ≈ gradients[index] atol=2e-8 rtol=2e-8
                @test p["grad_args"]["ok"]
                if p["grad_args"]["ok"]
                    @test p["grad_args"]["value"] ≈ gradients[index] atol=2e-8 rtol=2e-8
                end
                for (name, value) in pairs(constrain(rk.model.layout, u))
                    @test p["constrain_jit"][String(name)] ≈ value atol=2e-10 rtol=2e-10
                end
            end
        end
    end
    @testset "C++" begin
        println("family_by export check: emit and execute C++"); flush(stdout)
        entry = cpp_entry(first_rk.model, rk_bound_plan(first_rk); want=:sampler, name=:family_density)
        gradient = cpp_entry(first_rk.model, rk_bound_plan(first_rk);
            want=:sampler, name=:family_gradient, gradient=:unconstrained)
        @test occursin("family_gradient_gradient", cpp_header(gradient))
        @test family_cpp_values(entry, backends, points) ≈ native rtol=2e-10 atol=2e-10
        if isempty(FAMILY_BY_CPP_ENZYME)
            @test_skip "RK_CPP_ENZYME_PLUGIN enables compiled gradient execution"
        else
            rows = family_cpp_values(gradient, backends, points; gradient=true)
            @test length(rows) == length(native)
            for (row, value, derivative) in zip(rows, native, gradients)
                @test first(row) ≈ value rtol=2e-10 atol=2e-10
                @test row[2:end] ≈ derivative rtol=2e-8 atol=2e-8
            end
        end
    end
end

@stestset "family_by exports: restricted vector priors" begin
    model = @brm begin
        p[1:n] .~ restricted.(family_by.(code, LogNormal.(m,s), Gamma.(m,s), Normal.(m,s)),lo,hi)
        y .~ Normal.(p,1.0)
    end
    data = (;n=3,code=[1,2,3],m=[0.2,1.5,-1.0],s=[1.0,0.8,1.0],
        lo=[0.0,0.1,-Inf],hi=[Inf,3.0,0.5],y=[0.1,0.3,-0.2])
    changed = merge(data,(;code=[3,1,2],m=[-0.3,0.2,1.5],lo=[-Inf,0.1,0.0],hi=[Inf,Inf,2.0]))
    empty_data = (;n=0,code=Int[],m=Float64[],s=Float64[],lo=Float64[],hi=Float64[],y=Float64[])
    families = (LogNormal,Gamma,Normal)
    oracle(d,x) = sum((logpdf(families[d.code[j]](d.m[j],d.s[j]),x.p[j]) +
        logpdf(Normal(x.p[j],1.0),d.y[j]) for j in 1:d.n); init=0.0)
    check_family_exports(model,(data,changed,empty_data),oracle)
end

@stestset "family_by exports: normalized scalar priors" begin
    model = @brm begin
        q ~ truncated(family_by(code,Normal(m,s),Gamma(a,b)),lo,hi)
        y .~ Normal.(q,1.0)
    end
    data = (;code=1,m=0.2,s=0.8,a=2.0,b=1.0,lo=0.1,hi=3.0,y=[0.4])
    changed = merge(data,(;code=2,lo=0.2,hi=Inf,y=[1.0,2.0]))
    oracle(d,x) = logpdf(truncated(d.code == 1 ? Normal(d.m,d.s) : Gamma(d.a,d.b),d.lo,d.hi),x.q) +
        sum(logpdf.(Normal(x.q,1.0),d.y))
    check_family_exports(model,(data,changed),oracle)
end

@stestset "family_by exports: truncated responses" begin
    model = @brm begin
        mu ~ LogNormal(0.0,0.5)
        y .~ truncated.(family_by.(code,Normal(mu,1.0),Gamma(2.0,mu)),lo,hi)
    end
    data = (;code=[1,2,2],lo=0.0,hi=5.0,y=[0.3,1.2,4.1])
    changed = (;code=[2,1,2,1],lo=0.1,hi=8.0,y=[0.8,0.4,6.0,2.0])
    oracle(d,x) = logpdf(LogNormal(0.0,0.5),x.mu) +
        sum(logpdf(truncated(d.code[j] == 1 ? Normal(x.mu,1.0) : Gamma(2.0,x.mu),d.lo,d.hi),d.y[j])
            for j in eachindex(d.y))
    check_family_exports(model,(data,changed),oracle)
end

@stestset "family_by exports: weighted count responses" begin
    model = @brm begin
        mu ~ LogNormal(0.0,0.5)
        phi ~ LogNormal(0.0,0.5)
        y .~ weighted.(family_by.(code,Poisson(mu),NegativeBinomial2(mu,phi)),weights(w))
    end
    data = (;code=[1,2,1],w=[1.0,0.5,1.5],y=[0,2,1])
    changed = (;code=[2,1,2,1],w=[0.5,1.0,0.0,2.0],y=[3,0,1,4])
    empty_data = (;code=Int[],w=Float64[],y=Int[])
    oracle(d,x) = logpdf(LogNormal(0.0,0.5),x.mu) + logpdf(LogNormal(0.0,0.5),x.phi) +
        sum((d.w[j] * logpdf(d.code[j] == 1 ? Poisson(x.mu) : NegativeBinomial2(x.mu,x.phi),d.y[j])
            for j in eachindex(d.y)); init=0.0)
    check_family_exports(model,(data,changed,empty_data),oracle)
end
