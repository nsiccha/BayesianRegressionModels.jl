# Shared checks for `scale_centering = true` on BRM's adaptive-centering
# problems (snag adaptive-centeri-7c452666). WarmupHMC >= 0.3.43 samples a copy
# of the problem whose pairs with a callable log-scale can hold a
# `ScaleCentered` source, and BRM's `CandidateScoringPlan` scores that copy's
# candidates, `ScaleCentered` midpoints among them. Included by the test files
# of the cell families; load `Test` and `WarmupHMC` first.

# The eleven constants, and eleven midpoints over the log-scales a pool places
# them on.
const SCALE_CHECK_CANDIDATES = vcat(
    WarmupHMC.PartiallyCentered.(0.0:0.1:1.0),
    WarmupHMC.ScaleCentered.(collect(range(-4.0, 4.0; length=11))))

# Sources for `n` cells: midpoints and constants alternating.
scale_check_sources(n) = [isodd(p) ? WarmupHMC.ScaleCentered(-1.5 + 0.4 * p) :
                          WarmupHMC.PartiallyCentered(0.3) for p in 1:n]

# WarmupHMC's own `scale_centering = true` copy of `ir`, with `sources` installed.
function scale_centered_copy(ir, sources)
    widened = WarmupHMC._scale_centering_reparametrizer(ir)
    for (p, (idx, value)) in enumerate(widened.pairs)
        widened.pairs[p] = idx => WarmupHMC.Reparametrization(
            value.target, sources[p], value.args...)
    end
    widened
end

# The plan's frame of the copy, at a source-frame draw `(x, g)`, evaluates every
# source at its pair's own log-scale. Each `scored` cell reads its location and
# log-scale off coordinates no cell rewrites, and no partly centred cell reads
# it (else its invariant gradient collects that cell's gradient), so
# WarmupHMC's own per-pair score applies to it: the plan's score of every
# candidate equals that score. Then
# the plan is handed `ir`'s own pairs again, as WarmupHMC does when the call
# ends. Returns the frame.
function check_scale_centered_scores(plan, ir, x, g; scored=eachindex(ir.pairs),
                                     sources=scale_check_sources(length(ir.pairs)),
                                     rtol=1e-10)
    widened = scale_centered_copy(ir, sources)
    frame = plan.prepare(widened, x, g)
    @test !isempty(scored)
    for (p, (idx, value)) in enumerate(widened.pairs)
        ell = value.args[2](x)
        @test frame.source[p] ≈ WarmupHMC.centering_at(value.source, ell).c rtol=rtol
        p in scored || continue
        @test frame.scale[p] ≈ exp(ell) rtol=rtol
        loc = value.args[1](x)
        for candidate in SCALE_CHECK_CANDIDATES
            ours = plan.score(frame, p, idx, value, candidate)
            theirs = WarmupHMC.reparam(candidate, value.source, x[idx], g[idx], loc, ell)
            @test all(isapprox(a, b; rtol, atol=1e-12) for (a, b) in zip(ours, theirs))
        end
    end
    plan.synchronize!(ir)
    frame
end
