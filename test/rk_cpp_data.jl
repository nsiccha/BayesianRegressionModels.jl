# First-fit C++ data preparation on RKBRMI (`src/rk_cpp_data.jl`, `ext/rk_cpp_data.jl`).
# Verifies that `entry_data(rk; derived=false)`, `entry_kernel(rk; want=:data)`,
# `cpp_entry(rk; want=:data)`, and `cpp_source(rk; want=:data)` accept only the
# fields named in the `@brm` declaration and derive BRM's internal raw inputs
# together with RKPPL's `:data` outputs so non-Julia callers feed unchanged
# `:sampler` entries directly.

using Test, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels
using ReactiveKernelsCpp

const BRM = BayesianRegressionModels
const CPP_DATA_CXX = Sys.which("c++")

function _assert_prep_matches(prep::NamedTuple, decl::NamedTuple, rk2::RKBRMI)
    plan2 = rk_bound_plan(rk2)
    full2 = entry_data(plan2; derived=true)
    combined = merge(decl, prep)
    for k in keys(full2)
        @test haskey(combined, k)
        got = getproperty(combined, k)
        exp = getproperty(full2, k)
        if got isa AbstractArray{<:AbstractFloat} || got isa AbstractFloat
            @test isapprox(got, exp; rtol=1e-12, atol=1e-12)
        else
            @test isequal(got, exp)
        end
    end
end

@testset "RKBRMI first-fit data entry: group labels" begin
    grouped = @brm begin
        mu ~ 1 + (1 | zone)
        y .~ Normal.(mu, 1.0)
    end
    observations(zone) = (; y=zeros(length(zone)), zone)
    zones = ([30, -2, 7, -2, 30], [44, 44], [9, 3, 5, 1])
    rk = RKBRMI(grouped(observations(first(zones))))
    decl = entry_data(rk; derived=false)
    @test keys(decl) == (:y, :zone)
    prep = prepare(entry_kernel(rk; want=:data))
    entry = cpp_entry(rk; want=:data, name=:group_data)
    @test occursin("group_data", cpp_wasm_bindings([entry]).js)
    for zone in zones
        d = observations(zone)
        native = Base.invokelatest(prep, d)
        _assert_prep_matches(native, d, RKBRMI(grouped(d)))
        @test native.zone_fit_levels == sort(unique(zone))
        @test native.zone_fit_levels[native.zone_level] == zone
    end
    # Julia also accepts strings. A first-fit C++ entry needs a numeric port
    # for the original column, even though its derived codes are integers.
    strings = RKBRMI(grouped(observations(["west", "east", "west"])))
    @test entry_data(rk_bound_plan(strings); derived=true).zone_level == [2, 1, 2]
    @test_throws "numeric scalar or dense numeric array" cpp_entry(strings; want=:data)
    if CPP_DATA_CXX === nothing
        @test_skip "c++ compiler required for group code comparison"
    else
        # The same entry must discover the levels and code each new set of rows.
        host = raw"""
#include "group.h"
#include <cstdlib>
#include <iostream>
#include <vector>
int main(int argc, char **argv) {
    int64_t n = argc - 1;
    std::vector<int64_t> labels(n), levels(n), codes(n);
    std::vector<double> y(n);
    for (int i = 0; i < n; ++i) labels[i] = std::atoll(argv[i+1]);
    group_data_inputs in = {};
    in.rk_zone = {labels.data(), n};
    in.rk_y = {y.data(), n};
    group_data_outputs out = {};
    out.rk_zone_fit_levels = {levels.data(), n, 0};
    out.rk_zone_level = {codes.data(), n, 0};
    int status = group_data(&in, &out);
    if (status) return status;
    for (int64_t i = 0; i < out.rk_zone_fit_levels.length; ++i) std::cout << levels[i] << ' ';
    std::cout << '\n';
    for (int64_t i = 0; i < out.rk_zone_level.length; ++i) std::cout << codes[i] << ' ';
    std::cout << '\n';
}
"""
        mktempdir() do dir
            write(joinpath(dir, "group.h"), cpp_header(entry))
            write(joinpath(dir, "group.cpp"), entry.source)
            write(joinpath(dir, "host.cpp"), host)
            exe = joinpath(dir, "check_group")
            run(`$CPP_DATA_CXX -std=c++17 -O1 -fno-exceptions -DRK_CPP_MATVEC_LOOP -I$dir $(joinpath(dir, "group.cpp")) $(joinpath(dir, "host.cpp")) -o $exe`)
            for zone in zones
                native = Base.invokelatest(prep, observations(zone))
                levels, codes = readlines(`$exe $zone`)
                @test parse.(Int, split(levels)) == native.zone_fit_levels
                @test parse.(Int, split(codes)) == native.zone_level
            end
        end
    end
end

@testset "RKBRMI first-fit data entry: shared multi-membership levels" begin
    unweighted = @brm begin
        mu ~ 1 + (1 | mm(g1, g2))
        y .~ Normal.(mu, 1.0)
    end
    weighted_groups = @brm begin
        mu ~ 1 + (1 | mm(g1, g2; weights=(w1, w2)))
        y .~ Normal.(mu, 1.0)
    end
    d = (; g1=[30, 10, 30], g2=[10, 20, 20], y=zeros(3))
    weights = (; w1=[1.0, 2.0, 0.0], w2=[2.0, 3.0, 1.0])
    for (model, group, total) in (
            (unweighted(d), :b_mm__g1__g2_groups, fill(2.0, 3)),
            (weighted_groups(merge(d, weights)), :b_mm__g1__g2__w__w1__w2_groups,
                weights.w1 .+ weights.w2))
        rk = RKBRMI(model)
        decl = entry_data(rk; derived=false)
        native = Base.invokelatest(prepare(entry_kernel(rk; want=:data)), decl)
        _assert_prep_matches(native, decl, rk)
        header = cpp_header(cpp_entry(rk; want=:data, name=:member_data))
        for (suffix, expected) in ((:g1_level, [3, 1, 3]), (:g2_level, [1, 2, 2]),
                                   (:total, total))
            field = Symbol(group, :_, suffix)
            @test native[field] == expected
            @test occursin("rk_$field;", header)
        end
    end
end

@testset "RKBRMI first-fit data entry: toy HSGP + RW + vector parameter" begin
    toy = @brm begin
        b[1:n] .~ Normal.(0.0, 1.0)
        f ~ 0 + hsgp(x; k = m, c = 1.5, period = 6.0, cov = cov_by(code, :exp_quad, :periodic))
        sd(f, hsgp(x)) = 0.5
        length_scale(f, hsgp(x)) = 0.4
        w ~ 0 + rw(week)
        sd(w, rw(week)) = 0.3
        eta = f .+ w .+ sum(b)
        y .~ Normal.(eta, 1.0)
    end

    data1 = (; n = 2, m = 3, code = 2, x = collect(-1.0:0.5:1.0),
        week = [1, 1, 2, 2, 3], y = [1.0, 2.0, 3.0, 4.0, 5.0])
    data2 = (; n = 4, m = 2, code = 1, x = collect(-2.0:0.5:1.0),
        week = [10, 2, 10, 5, 2, 5, 10], y = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5])
    data3 = (; n = 0, m = 0, code = 1, x = [0.0, 1.0],
        week = [4, 4], y = [0.2, 0.8])

    rk1 = RKBRMI(toy(data1))
    plan1 = rk_bound_plan(rk1)

    decl1 = entry_data(rk1; derived=false)
    @test keys(decl1) == (:code, :m, :n, :week, :x, :y)
    @test decl1 == (; code = 2, m = 3, n = 2, week = data1.week, x = data1.x, y = data1.y)
    @test entry_data(rk1) == entry_data(plan1)
    @test entry_data(rk1; derived=false, replay=true) == entry_data(plan1; derived=false)

    prep_fn = prepare(entry_kernel(rk1; want=:data))
    sampler_fn = prepare(entry_kernel(rk1; want=:sampler))

    for (idx, d) in enumerate((data1, data2, data3))
        rk_i = idx == 1 ? rk1 : RKBRMI(toy(d))
        decl_i = entry_data(rk_i; derived=false)
        prep_i = Base.invokelatest(prep_fn, decl_i)
        @test prep_i isa NamedTuple
        _assert_prep_matches(prep_i, decl_i, rk_i)
        ncoord = length(coordinate_names(rk_i.model.layout))
        u = 0.1 .* collect(1:ncoord)
        lp_got = Base.invokelatest(sampler_fn, u, merge(decl_i, prep_i))
        lp_exp = Base.invokelatest(prepare_query(rk_i.model, rk_bound_plan(rk_i), :sampler), u)
        @test lp_got ≈ lp_exp rtol=1e-12 atol=1e-12
    end

    # Runtime validation checks in native Julia
    @test_throws ArgumentError Base.invokelatest(prep_fn, merge(decl1, (; n = -1)))
    @test_throws ArgumentError Base.invokelatest(prep_fn, merge(decl1, (; m = -1)))
    @test_throws ArgumentError Base.invokelatest(prep_fn, merge(decl1, (; code = 0)))
    @test_throws ArgumentError Base.invokelatest(prep_fn, merge(decl1, (; code = 3)))

    # C++ entries, headers, R and Wasm bindings
    data_entry = cpp_entry(rk1; want=:data, name=:toy_data)
    sampler_entry = cpp_entry(rk1; want=:sampler, name=:toy_sampler)
    @test cpp_source(rk1; want=:data, name=:toy_data) == data_entry.source

    hdr = cpp_header(data_entry)
    @test occursin("int64_t rk_code;", hdr)
    @test occursin("int64_t rk_m;", hdr)
    @test occursin("int64_t rk_n;", hdr)
    @test occursin("rk_week;", hdr)
    @test occursin("rk_x;", hdr)
    @test occursin("rk_y;", hdr)
    # None of BRM's internal names appear in toy_data_inputs
    inputs_block = match(r"typedef struct toy_data_inputs \{([^}]*)\}", hdr).captures[1]
    for internal in ("b_length", "f_boundary_fit", "f_kernel_fit", "f_kernels",
                     "f_modes_fit", "f_period_fit", "week_fit", "x_fit")
        @test !occursin(internal, inputs_block)
    end
    # The covariance code selects a periodic or nonperiodic basis at run time.
    # Data preparation builds both matrices for the sampler.
    outputs_block = match(r"typedef struct toy_data_outputs \{([^}]*)\}", hdr).captures[1]
    for out_name in ("rk_b_length", "rk_f_boundary_fit", "rk_f_kernel_fit", "rk_f_kernels",
                     "rk_f_modes_fit", "rk_f_period_fit", "rk_week_fit", "rk_x_fit",
                     "rk_f_modes", "rk_f_sine_basis", "rk_f_waves",
                     "rk_rw_w_week_rows", "rk_week_fit_levels")
        @test occursin(out_name, outputs_block)
    end

    # Replay opt-in stays bit-for-bit identical to RKPPL's entry
    replay_entry = cpp_entry(rk1; want=:data, replay=true, name=:toy_replay_data)
    rkppl_entry = cpp_entry(rk1.model, plan1; want=:data, name=:toy_replay_data)
    @test replay_entry.source == rkppl_entry.source
    @test_throws ArgumentError cpp_entry(rk1; want=:sampler, replay=true, name=:bad)
    @test_throws ArgumentError entry_kernel(rk1; want=:sampler, replay=true)
    @test_throws ArgumentError cpp_entry(rk1; want=:data, name=:bad, gradient=:unconstrained)
    @test_throws ArgumentError cpp_source(rk1; want=:data, name=:bad, gradient=:unconstrained)

    # R & Wasm bindings for the combined pair
    entries = [data_entry, sampler_entry]
    r_src = cpp_r_bindings(entries)
    wasm = cpp_wasm_bindings(entries)
    for ename in ("toy_data", "toy_sampler")
        @test occursin("rk_r_" * ename, r_src)
        @test occursin(ename, wasm.c)
        @test occursin(ename, wasm.js)
    end

    # Compiled C++17 end-to-end execution: call toy_data -> toy_sampler on data1 and data2
    if CPP_DATA_CXX === nothing
        @test_skip "c++ compiler required for compiled C++17 execution check"
    else
        rk2 = RKBRMI(toy(data2))
        u1 = 0.1 .* collect(1:length(coordinate_names(rk1.model.layout)))
        u2 = 0.1 .* collect(1:length(coordinate_names(rk2.model.layout)))
        lp1_exp = Base.invokelatest(prepare_query(rk1.model, plan1, :sampler), u1)
        lp2_exp = Base.invokelatest(prepare_query(rk2.model, rk_bound_plan(rk2), :sampler), u2)

        host_cpp = raw"""
#include "toy_data.h"
#include "toy_sampler.h"
#include <cassert>
#include <iostream>
#include <iomanip>
#include <vector>

// Prints `label,data status,sampler status,log density`; -1 for an entry not called.
static void run_case(const char* label, int64_t code, int64_t m, int64_t n,
                     const std::vector<int64_t>& week,
                     const std::vector<double>& x,
                     const std::vector<double>& y,
                     const std::vector<double>& u) {
    auto report = [&](int data, int sampler, double lp) {
        std::cout << label << "," << data << "," << sampler << "," << lp << std::endl;
    };
    toy_data_inputs din = {};
    din.rk_code = code;
    din.rk_m = m;
    din.rk_n = n;
    din.rk_week = {week.data(), (int64_t)week.size()};
    din.rk_x = {x.data(), (int64_t)x.size()};
    din.rk_y = {y.data(), (int64_t)y.size()};

    // Pass 1: query output sizes
    toy_data_outputs q = {};
    int st = toy_data(&din, &q);
    if (st != 0) return report(st, -1, 0.0);

    auto check_basis_shapes = [&](const toy_data_outputs& out) {
        const auto rows = static_cast<int64_t>(x.size());
        assert(out.rk_f_sine_basis.rows == rows && out.rk_f_sine_basis.cols == m);
        assert(out.rk_f_waves.rows == rows && out.rk_f_waves.cols == 2 * m);
    };
    check_basis_shapes(q);

    // Allocate caller buffers from query
    std::vector<double> b_boundary(q.rk_f_boundary_fit.length);
    std::vector<int64_t> b_kernel(q.rk_f_kernel_fit.length);
    std::vector<double> b_kernels(q.rk_f_kernels.rows * q.rk_f_kernels.cols);
    std::vector<int64_t> b_modes_fit(q.rk_f_modes_fit.length);
    std::vector<double> b_period(q.rk_f_period_fit.length);
    std::vector<int64_t> b_week_fit(q.rk_week_fit.length);
    std::vector<double> b_x_fit(q.rk_x_fit.length);
    std::vector<int64_t> b_f_modes(q.rk_f_modes.length);
    std::vector<double> b_sine_basis(q.rk_f_sine_basis.rows * q.rk_f_sine_basis.cols);
    std::vector<double> b_waves(q.rk_f_waves.rows * q.rk_f_waves.cols);
    std::vector<double> b_spec_scale(q.rk_f_spectral_scale.length);
    std::vector<double> b_spectrum(q.rk_f_spectrum.length);
    std::vector<toy_data_outputs_rk_rw_w_week_rows_element> b_rows_desc(q.rk_rw_w_week_rows.length);
    std::vector<int64_t> b_rows_vals(q.rk_rw_w_week_rows.values.length);
    std::vector<int64_t> b_rw_week(q.rk_rw_w_week_week.length);
    std::vector<int64_t> b_week_levels(q.rk_week_fit_levels.length);

    toy_data_outputs d = {};
    d.rk_f_boundary_fit = {b_boundary.data(), (int64_t)b_boundary.size(), 0};
    d.rk_f_kernel_fit = {b_kernel.data(), (int64_t)b_kernel.size(), 0};
    d.rk_f_kernels = {b_kernels.data(), (int64_t)b_kernels.size(), 0, 0};
    d.rk_f_modes_fit = {b_modes_fit.data(), (int64_t)b_modes_fit.size(), 0};
    d.rk_f_period_fit = {b_period.data(), (int64_t)b_period.size(), 0};
    d.rk_week_fit = {b_week_fit.data(), (int64_t)b_week_fit.size(), 0};
    d.rk_x_fit = {b_x_fit.data(), (int64_t)b_x_fit.size(), 0};
    d.rk_f_modes = {b_f_modes.data(), (int64_t)b_f_modes.size(), 0};
    d.rk_f_sine_basis = {b_sine_basis.data(), (int64_t)b_sine_basis.size(), 0, 0};
    d.rk_f_waves = {b_waves.data(), (int64_t)b_waves.size(), 0, 0};
    d.rk_f_spectral_scale = {b_spec_scale.data(), (int64_t)b_spec_scale.size(), 0};
    d.rk_f_spectrum = {b_spectrum.data(), (int64_t)b_spectrum.size(), 0};
    d.rk_rw_w_week_rows.data = b_rows_desc.data();
    d.rk_rw_w_week_rows.capacity = (int64_t)b_rows_desc.size();
    d.rk_rw_w_week_rows.values.data = b_rows_vals.data();
    d.rk_rw_w_week_rows.values.capacity = (int64_t)b_rows_vals.size();
    d.rk_rw_w_week_week = {b_rw_week.data(), (int64_t)b_rw_week.size(), 0};
    d.rk_week_fit_levels = {b_week_levels.data(), (int64_t)b_week_levels.size(), 0};

    // Pass 2: evaluate toy_data
    st = toy_data(&din, &d);
    if (st != 0) return report(st, -1, 0.0);

    check_basis_shapes(d);

    // Wire nested descriptors into toy_sampler_inputs
    std::vector<toy_sampler_inputs_rk_rw_w_week_rows_element> s_rows(d.rk_rw_w_week_rows.length);
    for (int64_t i = 0; i < d.rk_rw_w_week_rows.length; ++i) {
        s_rows[i].data = d.rk_rw_w_week_rows.data[i].data;
        s_rows[i].length = d.rk_rw_w_week_rows.data[i].length;
    }

    toy_sampler_inputs sin = {};
    sin.rk_unconstrained = {u.data(), (int64_t)u.size()};
    sin.rk_b_length = d.rk_b_length;
    sin.rk_f_boundary_fit = {b_boundary.data(), d.rk_f_boundary_fit.length};
    sin.rk_f_kernel_fit = {b_kernel.data(), d.rk_f_kernel_fit.length};
    sin.rk_f_kernels = {b_kernels.data(), d.rk_f_kernels.rows, d.rk_f_kernels.cols};
    sin.rk_f_modes_fit = {b_modes_fit.data(), d.rk_f_modes_fit.length};
    sin.rk_f_period_fit = {b_period.data(), d.rk_f_period_fit.length};
    sin.rk_n = n;
    sin.rk_week = {week.data(), (int64_t)week.size()};
    sin.rk_week_fit = {b_week_fit.data(), d.rk_week_fit.length};
    sin.rk_x = {x.data(), (int64_t)x.size()};
    sin.rk_x_fit = {b_x_fit.data(), d.rk_x_fit.length};
    sin.rk_y = {y.data(), (int64_t)y.size()};
    sin.rk_f_modes = {b_f_modes.data(), d.rk_f_modes.length};
    sin.rk_f_rho_iso = d.rk_f_rho_iso;
    sin.rk_f_sigma = d.rk_f_sigma;
    sin.rk_f_sine_basis = {b_sine_basis.data(), d.rk_f_sine_basis.rows, d.rk_f_sine_basis.cols};
    sin.rk_f_waves = {b_waves.data(), d.rk_f_waves.rows, d.rk_f_waves.cols};
    sin.rk_f_spectral_scale = {b_spec_scale.data(), d.rk_f_spectral_scale.length};
    sin.rk_f_spectrum = {b_spectrum.data(), d.rk_f_spectrum.length};
    sin.rk_f_weights = d.rk_f_weights;
    sin.rk_rw_w_week_n = d.rk_rw_w_week_n;
    sin.rk_rw_w_week_rows = {s_rows.data(), (int64_t)s_rows.size()};
    sin.rk_rw_w_week_week = {b_rw_week.data(), d.rk_rw_w_week_week.length};
    sin.rk_week_fit_levels = {b_week_levels.data(), d.rk_week_fit_levels.length};

    toy_sampler_outputs sout = {};
    st = toy_sampler(&sin, &sout);
    report(0, st, sout.rk_sampler);
}

int main() {
    std::cout << std::setprecision(17);
    run_case("first", 2, 3, 2, {1, 1, 2, 2, 3}, {-1.0, -0.5, 0.0, 0.5, 1.0},
             {1.0, 2.0, 3.0, 4.0, 5.0},
             {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0});
    run_case("second", 1, 2, 4, {10, 2, 10, 5, 2, 5, 10},
             {-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0},
             {0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5},
             {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8});
    run_case("unknown code", 99, 3, 2, {1, 1, 2, 2, 3}, {-1.0, -0.5, 0.0, 0.5, 1.0},
             {1.0, 2.0, 3.0, 4.0, 5.0}, {});
    run_case("negative extent", 2, 3, -1, {1, 1, 2, 2, 3}, {-1.0, -0.5, 0.0, 0.5, 1.0},
             {1.0, 2.0, 3.0, 4.0, 5.0}, {});
    return 0;
}
"""
        mktempdir() do dir
            write(joinpath(dir, "toy.cpp"), data_entry.source * "\n" * sampler_entry.source * "\n")
            write(joinpath(dir, "toy_data.h"), cpp_header(data_entry))
            write(joinpath(dir, "toy_sampler.h"), cpp_header(sampler_entry))
            write(joinpath(dir, "host.cpp"), host_cpp)
            exe = joinpath(dir, "check_toy")
            run(`$CPP_DATA_CXX -std=c++17 -O1 -fno-exceptions -DRK_CPP_MATVEC_LOOP -I$dir $(joinpath(dir, "toy.cpp")) $(joinpath(dir, "host.cpp")) -o $exe`)
            cases = Dict(map(eachline(`$exe`)) do line
                label, data, sampler, lp = split(line, ',')
                label => (; data=parse(Int, data), sampler=parse(Int, sampler), lp=parse(Float64, lp))
            end)
            @testset "$label data set" for (label, expected) in ("first" => lp1_exp, "second" => lp2_exp)
                @test cases[label].data == 0
                @test cases[label].sampler == 0
                @test cases[label].lp ≈ expected rtol=1e-12 atol=1e-12
            end
            # An invalid `cov_by` code and a negative extent fail in one of the entries.
            @testset "$label is refused" for label in ("unknown code", "negative extent")
                @test cases[label].data != 0 || cases[label].sampler > 0
            end
        end
    end
end

@testset "RKBRMI first-fit data entry: single-output and zero-output models" begin
    # 1. Single BRM-internal output (no RKPPL derived outputs)
    vec_model = @brm begin
        b[1:n] .~ Normal.(0.0, 1.0)
        y .~ Normal.(sum(b), 1.0)
    end
    d1 = (; n = 2, y = [1.0, 2.0, 3.0])
    d2 = (; n = 5, y = [0.5, 1.5, 2.5, 3.5])
    d0 = (; n = 0, y = [0.5, 1.5])
    rk1 = RKBRMI(vec_model(d1))
    @test entry_data(rk1; derived=false) == d1

    prep_fn = prepare(entry_kernel(rk1; want=:data))
    sampler_fn = prepare(entry_kernel(rk1; want=:sampler))
    for d in (d1, d2, d0)
        rk_i = RKBRMI(vec_model(d))
        prep = Base.invokelatest(prep_fn, d)
        @test prep == (; b_length = d.n)
        u = 0.2 .* collect(1:d.n)
        lp_got = Base.invokelatest(sampler_fn, u, merge(d, prep))
        lp_exp = Base.invokelatest(prepare_query(rk_i.model, rk_bound_plan(rk_i), :sampler), u)
        @test lp_got ≈ lp_exp rtol=1e-12 atol=1e-12
    end
    e_data = cpp_entry(rk1; want=:data, name=:vec_data)
    e_samp = cpp_entry(rk1; want=:sampler, name=:vec_sampler)
    @test occursin("rk_b_length", cpp_header(e_data))
    @test occursin("b_length", cpp_r_bindings([e_data, e_samp]))
    @test occursin("b_length", cpp_wasm_bindings([e_data, e_samp]).js)

    # 2. Single RKPPL-only derived output (Poisson log-normalizer, no BRM internal raw inputs)
    pois_scalar_model = @brm begin
        b ~ Normal(0.0, 1.0)
        y .~ Poisson.(exp.(b .* x))
    end
    pd1 = (; x = [0.1, 0.5, 1.0], y = [1, 2, 4])
    pd2 = (; x = [-0.5, 0.0, 0.5, 1.5], y = [0, 1, 3, 5])
    rk_p1 = RKBRMI(pois_scalar_model(pd1))
    @test keys(entry_data(rk_p1; derived=false)) == (:x, :y)
    p_prep = prepare(entry_kernel(rk_p1; want=:data))
    p_samp = prepare(entry_kernel(rk_p1; want=:sampler))
    rk_p2 = RKBRMI(pois_scalar_model(pd2))
    out_p2 = Base.invokelatest(p_prep, pd2)
    @test out_p2 isa NamedTuple
    _assert_prep_matches(out_p2, pd2, rk_p2)
    @test Base.invokelatest(p_samp, [0.3], merge(pd2, out_p2)) ≈
        Base.invokelatest(prepare_query(rk_p2.model, rk_bound_plan(rk_p2), :sampler), [0.3]) rtol=1e-12
    ep_data = cpp_entry(rk_p1; want=:data, name=:pois_data)
    @test occursin("_ppl_lnorm_y_resp", cpp_r_bindings(ep_data))
    @test occursin("_ppl_lnorm_y_resp", cpp_wasm_bindings(ep_data).js)

    # 2b. Linear predictor GLMs (`mu ~ 1 + x + z`) whose design matrix `X_mu` is derived
    glm_pois = @brm begin
        mu ~ 1 + x + z
        y .~ Poisson.(exp.(mu))
    end
    gd1 = (; x = [0.1, 0.5, 1.0], z = [-1.0, 0.0, 1.0], y = [1, 2, 4])
    gd2 = (; x = [-0.5, 0.0, 0.5, 1.5], z = [0.2, -0.3, 0.8, -0.1], y = [0, 1, 3, 5])
    rk_g1 = RKBRMI(glm_pois(gd1))
    rk_g2 = RKBRMI(glm_pois(gd2))
    @test keys(entry_data(rk_g1; derived=false)) == (:x, :y, :z)
    g_prep = prepare(entry_kernel(rk_g1; want=:data))
    g_samp = prepare(entry_kernel(rk_g1; want=:sampler))
    out_g2 = Base.invokelatest(g_prep, entry_data(rk_g2; derived=false))
    @test out_g2 isa NamedTuple
    _assert_prep_matches(out_g2, entry_data(rk_g2; derived=false), rk_g2)
    ug = [0.1, -0.2, 0.3]
    @test Base.invokelatest(g_samp, ug, merge(entry_data(rk_g2; derived=false), out_g2)) ≈
        Base.invokelatest(prepare_query(rk_g2.model, rk_bound_plan(rk_g2), :sampler), ug) rtol=1e-12
    eg_data = cpp_entry(rk_g1; want=:data, name=:glm_data)
    @test occursin("rk_X_mu", cpp_header(eg_data))
    @test !occursin("rk_X_mu", match(r"typedef struct glm_data_inputs \{([^}]*)\}", cpp_header(eg_data)).captures[1])

    glm_norm = @brm begin
        mu ~ 1 + x + z
        y .~ Normal.(mu, 1.0)
    end
    gn1 = (; x = [0.1, 0.5, 1.0], z = [-1.0, 0.0, 1.0], y = [1.0, 2.0, 4.0])
    gn2 = (; x = [-0.5, 0.0, 0.5, 1.5], z = [0.2, -0.3, 0.8, -0.1], y = [0.0, 1.0, 3.0, 5.0])
    rk_gn1 = RKBRMI(glm_norm(gn1))
    rk_gn2 = RKBRMI(glm_norm(gn2))
    @test keys(entry_data(rk_gn1; derived=false)) == (:x, :y, :z)
    gn_prep = prepare(entry_kernel(rk_gn1; want=:data))
    out_gn2 = Base.invokelatest(gn_prep, entry_data(rk_gn2; derived=false))
    _assert_prep_matches(out_gn2, entry_data(rk_gn2; derived=false), rk_gn2)
    egn_data = cpp_entry(rk_gn1; want=:data, name=:glm_norm_data)
    if CPP_DATA_CXX !== nothing
        mktempdir() do dir
            write(joinpath(dir, "glm.cpp"), egn_data.source * "\n")
            run(`$CPP_DATA_CXX -std=c++17 -O1 -fno-exceptions -DRK_CPP_MATVEC_LOOP -c $(joinpath(dir, "glm.cpp")) -o $(joinpath(dir, "glm.o"))`)
            @test filesize(joinpath(dir, "glm.o")) > 0
        end
    end

    # 3. Zero-output model: entry_data(rk; derived=false) works, want=:data refuses loudly
    plain_model = @brm begin
        a ~ Normal(0.0, 1.0)
        y .~ Normal.(a .+ x, 1.0)
    end
    rk_plain = RKBRMI(plain_model((; x = [1.0, 2.0], y = [1.5, 2.5])))
    @test entry_data(rk_plain; derived=false) == (; x = [1.0, 2.0], y = [1.5, 2.5])
    @test_throws ArgumentError cpp_entry(rk_plain; want=:data, name=:plain_data)
    @test_throws ArgumentError entry_kernel(rk_plain; want=:data)
end

@testset "RKBRMI first-fit data entry: broader BRM constructs" begin
    broad = @brm begin
        b[1:(n - 1)] .~ Normal.(0.0, 1.0)
        W[1:r, 1:c_dim] .~ Normal.(0.0, 1.0)
        f1 ~ 0 + hsgp(x; k = k_m, c = c_m, cov = :matern32)
        sd(f1, hsgp(x)) = 0.5
        length_scale(f1, hsgp(x)) = 0.4
        f2 ~ 0 + hsgp(x; k = k_d, domain = (lo, hi), anchor = a0)
        sd(f2, hsgp(x)) = 0.3
        length_scale(f2, hsgp(x)) = 0.5
        eta = f1 .+ f2 .+ sum(b) .+ sum(W)
        y .~ Normal.(eta, 1.0)
    end

    bd1 = (; n = 3, r = 2, c_dim = 3, k_m = 4, c_m = 1.6, k_d = 3,
        lo = -2.0, hi = 2.0, a0 = 0.0,
        x = collect(-1.0:0.5:1.0), y = [1.0, 2.0, 3.0, 4.0, 5.0])
    bd2 = (; n = 5, r = 3, c_dim = 2, k_m = 3, c_m = 2.0, k_d = 4,
        lo = -3.0, hi = 3.0, a0 = 0.5,
        x = collect(-1.5:0.5:1.0), y = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5])

    rk1 = RKBRMI(broad(bd1))
    rk2 = RKBRMI(broad(bd2))
    decl1 = entry_data(rk1; derived=false)
    @test keys(decl1) == (:a0, :c_dim, :c_m, :hi, :k_d, :k_m, :lo, :n, :r, :x, :y)

    prep_fn = prepare(entry_kernel(rk1; want=:data))
    prep2 = Base.invokelatest(prep_fn, entry_data(rk2; derived=false))
    _assert_prep_matches(prep2, entry_data(rk2; derived=false), rk2)

    # Validation checks on broader settings
    @test_throws ArgumentError Base.invokelatest(prep_fn, merge(decl1, (; c_m = 0.9)))
    @test_throws ArgumentError Base.invokelatest(prep_fn, merge(decl1, (; lo = 2.0, hi = 1.0)))
    @test_throws ArgumentError Base.invokelatest(prep_fn, merge(decl1, (; n = 0))) # n - 1 = -1

    # Float-valued computed extent (`length(axis) / 2`) checks exact integer at runtime
    half_ext = @brm begin
        z[1:(length(axis) / 2)] .~ Normal.(0.0, 1.0)
        y .~ Normal.(sum(z), 1.0)
    end
    rk_h1 = RKBRMI(half_ext((; axis = zeros(4), y = [1.0, 2.0])))
    @test keys(entry_data(rk_h1; derived=false)) == (:axis, :y)
    h_prep = prepare(entry_kernel(rk_h1; want=:data))
    # The entry prepares every input of the whole program: the extent, and the
    # copy of `axis` BRM states for what a declaration reads of a data array,
    # which here only the extent reads.
    @test Base.invokelatest(h_prep, (; axis = zeros(6), y = [1.0, 2.0])) ==
        (; prior_input_axis = zeros(6), z_length = 3, prior_axis = zeros(6))
    @test_throws ArgumentError Base.invokelatest(h_prep, (; axis = zeros(3), y = [1.0, 2.0]))
    @test occursin("rk_z_length", cpp_header(cpp_entry(rk_h1; want=:data, name=:half_data)))

    e_broad = cpp_entry(rk1; want=:data, name=:broad_data)
    hdr = cpp_header(e_broad)
    @test occursin("rk_b_length", hdr)
    @test occursin("rk_W_rows", hdr)
    @test occursin("rk_W_cols", hdr)
    @test occursin("rk_f1_spectrum", hdr)
    @test occursin("rk_f2_center_fit", hdr)
    @test occursin("rk_f2_width_fit", hdr)
    @test occursin("rk_f2_anchor_fit", hdr)
    if CPP_DATA_CXX !== nothing
        mktempdir() do dir
            write(joinpath(dir, "broad.cpp"), e_broad.source * "\n")
            run(`$CPP_DATA_CXX -std=c++17 -O1 -fno-exceptions -DRK_CPP_MATVEC_LOOP -c $(joinpath(dir, "broad.cpp")) -o $(joinpath(dir, "broad.o"))`)
            @test filesize(joinpath(dir, "broad.o")) > 0
        end
    end

    # Masked HSGP (`rows = mask`) derives `f_rows_fit` from Bool/0-1 declaration mask
    masked = @brm begin
        f ~ 0 + hsgp(x; k = k_m, c = 1.5, rows = mask)
        sd(f, hsgp(x)) = 0.5
        length_scale(f, hsgp(x)) = 0.4
        y .~ Normal.(f, 1.0)
    end
    md1 = (; k_m = 3, mask = [true, true, false, true, true],
        x = collect(-1.0:0.5:1.0), y = [1.0, 2.0, 3.0, 4.0, 5.0])
    md2 = (; k_m = 4, mask = [true, false, true, true, true, true],
        x = collect(-1.5:0.5:1.0), y = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
    rk_m1 = RKBRMI(masked(md1))
    rk_m2 = RKBRMI(masked(md2))
    @test keys(entry_data(rk_m1; derived=false)) == (:k_m, :mask, :x, :y)
    m_prep = prepare(entry_kernel(rk_m1; want=:data))
    _assert_prep_matches(Base.invokelatest(m_prep, entry_data(rk_m2; derived=false)),
        entry_data(rk_m2; derived=false), rk_m2)
end

@testset "RKBRMI first-fit data entry: tensor-product and space-by-period settings" begin
    fields = @brm begin
        mu ~ 1 + t2(x, z; k = tensor_k) +
            hsgp(east, north, month; periodic = :month, period = cycle,
                k = (k_east, k_north, k_month), domain = (east_range, (north_lo, north_hi)),
                at = place)
        y .~ Normal.(mu, 1.0)
    end
    design(n; settings...) = (; settings..., x = collect(range(-1.0, 1.0; length = n)),
        z = sin.(1:n), east = cos.(1:4), north = sin.(2 .* (1:4)), place = mod1.(1:n, 4),
        month = Float64.(mod1.(1:n, 12)), y = collect(range(0.0, 1.0; length = n)))
    fitted = RKBRMI(fields(design(12; tensor_k = [3, 4], cycle = 12.0, k_east = 2,
        k_north = 3, k_month = 2, east_range = [-2.0, 2.0], north_lo = -2.5, north_hi = 2.0)))
    other = RKBRMI(fields(design(15; tensor_k = [4, 3], cycle = 6.0, k_east = 3,
        k_north = 2, k_month = 3, east_range = [-3.0, 2.5], north_lo = -2.0, north_hi = 3.0)))
    prep = prepare(entry_kernel(fitted; want=:data))
    raw = entry_data(other; derived=false)
    @test issubset((:tensor_k, :cycle, :k_east, :k_north, :k_month, :east_range, :north_lo, :north_hi),
        keys(raw))
    # The first-fit entry of one fit derives another data set's settings.
    _assert_prep_matches(Base.invokelatest(prep, raw), raw, other)
    # refused: a tensor-product basis has at least three functions per axis, a smooth
    # at least one mode per axis, and a domain its lower end first.
    @test_throws ArgumentError Base.invokelatest(prep, merge(raw, (; tensor_k = [2, 3])))
    @test_throws ArgumentError Base.invokelatest(prep, merge(raw, (; k_east = 0)))
    @test_throws ArgumentError Base.invokelatest(prep, merge(raw, (; east_range = [3.0, -2.0])))
    @test_throws ArgumentError Base.invokelatest(prep, merge(raw, (; north_lo = 3.0, north_hi = -2.0)))
end

@testset "RKBRMI first-fit data entry: refusals and record name collision" begin
    # 1. Categorical/string factor levels fitted in Julia refuse loudly
    fac_model = @brm begin
        mu ~ 1 + grp
        y .~ Normal.(mu, 1.0)
    end
    rk_fac = RKBRMI(fac_model((; grp = ["a", "b", "a", "b"], y = [1.0, 2.0, 1.5, 2.5])))
    @test_throws ArgumentError entry_data(rk_fac; derived=false)
    @test_throws ArgumentError cpp_entry(rk_fac; want=:data, name=:fac_data)

    # 2. Data-free frozen replay refuses first-fit and points to replay=true
    simple = @brm begin
        f ~ 0 + hsgp(x; k = 3, c = 1.5)
        sd(f, hsgp(x)) = 0.5
        length_scale(f, hsgp(x)) = 0.4
        y .~ Normal.(f, 1.0)
    end
    rk_fit = RKBRMI(simple((; x = collect(-1.0:0.5:1.0), y = [1.0, 2.0, 3.0, 4.0, 5.0])))
    state = brm_fitted_state(rk_fit)
    rk_frozen = RKBRMI(simple((; x = [-0.5, 0.5], y = [1.0, 2.0])), state)
    @test_throws ArgumentError entry_data(rk_frozen; derived=false)
    @test_throws ArgumentError cpp_entry(rk_frozen; want=:data, name=:frozen_data)
    # So does a replay with its data: the entry would compute the preprocessing
    # from the new rows. A refit on them is a first fit.
    scaled = @brm begin
        mu ~ 1 + zscale(x)
        y .~ Normal.(mu, 1.0)
    end
    rk_scaled = RKBRMI(scaled((; x = [1.0, 2.0, 4.0], y = [0.1, 0.2, 0.3])))
    moved = (; x = [10.0, 11.0], y = [0.0, 0.0])
    rk_live = reprocess(rk_scaled, moved)
    @test_throws "replay=true" entry_data(rk_live; derived=false)
    @test_throws "replay=true" entry_kernel(rk_live; want=:data)
    @test entry_data(rk_live; derived=false, replay=true).x == moved.x
    rk_refit = reprocess(rk_scaled, moved; freeze_constants=false)
    @test entry_data(rk_refit; derived=false).x == moved.x

    # 3. Declaration column named `data` collides with default record=:data, works with record=:inputs
    named_data_model = @brm begin
        b[1:data] .~ Normal.(0.0, 1.0)
        y .~ Normal.(sum(b), 1.0)
    end
    rk_nd = RKBRMI(named_data_model((; data = 2, y = [1.0, 2.0])))
    @test_throws ArgumentError entry_kernel(rk_nd; want=:data)
    prep_nd = prepare(entry_kernel(rk_nd; want=:data, record=:inputs))
    @test Base.invokelatest(prep_nd, (; data = 3, y = [1.0, 2.0])) == (; b_length = 3)

    # 4. RKPPL default empty `gradient=()` / `gradient=nothing` and `have=()` / `have=nothing`
    ce_base = cpp_entry(rk_nd; want=:data, name=:nd_data)
    ce_grad_empty = cpp_entry(rk_nd; want=:data, name=:nd_data, gradient=())
    ce_grad_nothing = cpp_entry(rk_nd; want=:data, name=:nd_data, gradient=nothing)
    ce_both_empty = cpp_entry(rk_nd; want=:data, name=:nd_data, gradient=(), have=())
    @test cpp_header(ce_grad_empty) == cpp_header(ce_base)
    @test cpp_header(ce_grad_nothing) == cpp_header(ce_base)
    @test cpp_header(ce_both_empty) == cpp_header(ce_base)
    src_base = cpp_source(rk_nd; want=:data, name=:nd_data)
    @test cpp_source(rk_nd; want=:data, name=:nd_data, gradient=()) == src_base
    @test cpp_source(rk_nd; want=:data, name=:nd_data, gradient=nothing, have=nothing) == src_base
    @test cpp_source(rk_nd; want=:data, name=:nd_data, gradient=(), have=()) == src_base
    @test cpp_r_bindings(rk_nd; want=:data, name=:nd_data, gradient=()) ==
          cpp_r_bindings(rk_nd; want=:data, name=:nd_data)
    @test cpp_wasm_bindings(rk_nd; want=:data, name=:nd_data, gradient=(), have=()).js ==
          cpp_wasm_bindings(rk_nd; want=:data, name=:nd_data).js
    prep_nd_have = prepare(entry_kernel(rk_nd; want=:data, record=:inputs, have=()))
    @test Base.invokelatest(prep_nd_have, (; data = 4, y = [1.0, 2.0])) == (; b_length = 4)
    @test_throws ArgumentError cpp_entry(rk_nd; want=:data, name=:nd_data, gradient=:unconstrained)
    @test_throws ArgumentError cpp_source(rk_nd; want=:data, name=:nd_data, gradient=:unconstrained)
    @test_throws ArgumentError cpp_entry(rk_nd; want=:data, name=:nd_data, have=(:data,))
    @test_throws ArgumentError cpp_source(rk_nd; want=:data, name=:nd_data, have=(:data,))
    @test_throws ArgumentError entry_kernel(rk_nd; want=:data, record=:inputs, have=(:data,))
end
