# test/rk_jax_reproduce_driver.jl — verify `research/jax/reproduce.jl` parses
# whole, selects and hashes both driver paths in isolation without touching
# committed results, and shares `flat_names`/`constrained_scalars` with the
# JAX inference and model parity tests.
#
# Run: julia --startup-file=no --project=test test/rk_jax_reproduce_driver.jl
using Test, Random, SHA, JSON
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL

const REPO_ROOT = dirname(@__DIR__)
const REPRODUCE_PATH = joinpath(REPO_ROOT, "research", "jax", "reproduce.jl")
const SAMPLE_PY_PATH = joinpath(REPO_ROOT, "research", "jax", "sample_numpyro.py")

function has_parse_error(ex)
    ex isa Expr || return false
    ex.head in (:error, :incomplete) && return true
    any(has_parse_error, ex.args)
end

@testset "research/jax/reproduce.jl parses whole" begin
    source = read(REPRODUCE_PATH, String)
    parsed = Meta.parseall(source; filename=REPRODUCE_PATH)
    @test parsed isa Expr
    @test !has_parse_error(parsed)
end

module JAXReproduceSandbox
include(joinpath(@__DIR__, "..", "research", "jax", "reproduce.jl"))
end

@testset "fit_receipt selects and hashes both drivers in isolation" begin
    mktempdir() do tmp
        signature = "sig-test-0001"
        native_settings = (; chains=4, min_completed=3, n_draws=10, monitor_ess=true)
        jax_settings = (; chains=4, warmup=10, samples=10, target_accept=0.8)

        function read_tsv_dict(path)
            lines = readlines(path)
            @test first(lines) == "key\tvalue"
            Dict(split(line, '\t'; limit=2)[1] => split(line, '\t'; limit=2)[2]
                 for line in lines[2:end])
        end

        for (method, driver, expected_rel, settings, seed) in (
            ("native", REPRODUCE_PATH, joinpath("research", "jax", "reproduce.jl"),
                native_settings, [101, 102, 103, 104]),
            ("jax", SAMPLE_PY_PATH, joinpath("research", "jax", "sample_numpyro.py"),
                jax_settings, 7),
        )
            expected_version = bytes2hex(sha256(read(driver)))
            expected_key = bytes2hex(sha256(signature * JSON.json(settings) * string(seed) * expected_version))
            rec = JAXReproduceSandbox.fit_receipt(method, signature, settings, seed; results_dir=tmp)
            @test rec.key == expected_key
            receipt_path = joinpath(tmp, method, "receipt.tsv")
            @test isfile(receipt_path)
            fields = read_tsv_dict(receipt_path)
            @test fields["key"] == expected_key
            @test fields["harness"] == expected_rel
            @test fields["harness_version"] == expected_version
            @test fields["seed"] == string(seed)
            @test fields["settings"] == JSON.json(settings)

            # Refuses overwriting an existing receipt without BRM_DOCS_FIT_FORCE=1.
            withenv("BRM_DOCS_FIT_FORCE" => nothing) do
                @test_throws "A cached $method fit exists" JAXReproduceSandbox.fit_receipt(
                    method, signature, settings, seed; results_dir=tmp)
            end

            # Telemetry append keeps the original key and records completion.
            JAXReproduceSandbox.fit_receipt(method, signature, settings, seed;
                telemetry=(; seconds=1.25, divergent=0), results_dir=tmp)
            after = read_tsv_dict(receipt_path)
            @test after["key"] == expected_key
            @test after["seconds"] == "1.25"
            @test after["divergent"] == "0"
            @test haskey(after, "completed")
        end
    end
end

@testset "shared constrained_scalars preserves names, shapes and chains" begin
    synthetic = JAXReproduceSandbox.varying_slopes_data(; groups=4, rng=Xoshiro(11))
    rk = RKBRMI(JAXReproduceSandbox.varying_slopes_model(synthetic.data))
    layout = rk.model.layout
    d, N, C = layout.total, 3, 2
    draws = 0.25 .* randn(Xoshiro(19), d, N, C)
    snapshot = copy(draws)

    names, values = JAXReproduceSandbox.constrained_scalars(layout, draws)
    @test isequal(draws, snapshot)
    # Every quantity named by the results presentation is present with exact spelling.
    for (key, _, _) in JAXReproduceSandbox.POPULATION
        @test key in names
    end
    @test "b_mu__g_g.L[4]" in names
    # Scalar leaf has no `[1]` suffix; vector and matrix leaves keep linear `[i]`.
    @test "sigma" in names
    @test !("sigma[1]" in names)
    @test "pop_mu.beta_pop[1]" in names && "pop_mu.beta_pop[2]" in names
    @test length(names) == length(unique(names))

    # Every matrix has shape draws × chains and matches direct `constrain` elementwise.
    for c in 1:C, j in 1:N
        constrained = ReactiveKernelsPPL.constrain(layout, draws[:, j, c])
        @test values["sigma"][j, c] == constrained.sigma
        for i in eachindex(constrained.pop_mu.beta_pop)
            @test values["pop_mu.beta_pop[$i]"][j, c] == constrained.pop_mu.beta_pop[i]
        end
        for i in eachindex(constrained.b_mu__g_g.tau)
            @test values["b_mu__g_g.tau[$i]"][j, c] == constrained.b_mu__g_g.tau[i]
        end
        Lvec = vec(constrained.b_mu__g_g.L)
        for i in eachindex(Lvec)
            @test values["b_mu__g_g.L[$i]"][j, c] == Lvec[i]
        end
        zvec = vec(constrained.b_mu__g_g.z)
        for i in eachindex(zvec)
            @test values["b_mu__g_g.z[$i]"][j, c] == zvec[i]
        end
    end
    for n in names
        @test size(values[n]) == (N, C)
    end
end
