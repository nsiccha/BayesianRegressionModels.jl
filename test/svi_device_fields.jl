# Assemble a packed field contribution from the provider layout alone. The
# reference uses the native grouped plans and their full-size scratch. This
# consumer deliberately pads all three axes and contracts one term at a time.
function check_device_field(field, i, x, spatial, temporal, L)
    f = field.f
    C = f.nchannels
    plan = field.plans[i + 1]
    d = length(plan.states)
    m = f.max_items + 1
    n = length(plan.own) + length(plan.other)
    a = field.bucket(i; states=d + 1, parents=m, terms=n + 1)
    @test a.ids[a.state_mask] == plan.states
    @test !a.state_mask[end]
    if d > 0
        @test a.ids[end] == a.ids[1]
        @test a.owner[end] == a.owner[1]
        @test a.slot[:,end] == a.slot[:,1]
    else
        @test !any(a.active) && !any(a.state_mask)
    end
    @test all(in(1:(d+1)), a.parent) && all(in(1:(d+1)), a.state)
    @test sort(a.ids[a.state[a.owned]]) == sort(plan.own)
    @test sort(a.ids[a.state[a.active .& .!a.owned]]) == sort(plan.other)
    @test !a.active[end] && !a.owned[end] && !any(a.parent_mask[end, :])
    @test_throws DimensionMismatch field.bucket(i; terms=n-1)
    z = LowerTriangular(L) \ reshape(x, C, :)[:, a.ids]
    own = zero(z)
    other = zero(z)
    count_owned = count(a.owned)
    value = BRM._svi_field_normalizer(count_owned, C, sum(log, diag(L)))
    kappa, dk = BRM._svi_field_kappa(spatial)
    ds, dt = 0.0, 0.0
    for j in eachindex(a.active)
        s, mine, active = a.state[j], a.owned[j], a.active[j]
        p = a.pattern[j]
        h = field.geometry(p; parents=m)
        if active
            child = a.ids[s]
            neighbors = f.neighbor[f.neighbor_ptr[child]:(f.neighbor_ptr[child + 1]-1)]
            @test a.ids[a.parent[a.parent_mask[:, j], j]] == neighbors
            @test h.active[2:end] == a.parent_mask[:, j]
        end
        K, Ks, Kt = (zeros(m+1, m+1) for _ in 1:3)
        for u in 1:(m+1), v in 1:(m+1)
            use = active && h.active[u] && h.active[v]
            r = kappa * hypot(h.east[u] - h.east[v], h.north[u] - h.north[v])
            cor = BRM._brm_vecchia_matern(r)
            slope = r * BRM._brm_vecchia_matern_slope(r) / kappa
            time, dtime = BRM._svi_field_time(abs(h.lag[u] - h.lag[v]), temporal)
            K[u,v] = BRM._svi_field_correlation(cor, time, use, u == v)
            Ks[u,v], Kt[u,v] = BRM._svi_field_slope(1.0, cor, slope, time, dtime, use)
        end
        b, F, A, pivot = BRM._svi_field_pattern_solve(K[2:end,2:end], K[2:end,1])
        @test pivot == 1 && F > 0
        @test all(iszero, b[.!a.parent_mask[:, j]])
        v = zeros(m)
        q = 0.0
        g = mine ? own : other
        for c in 1:C
            r = z[c,s]
            for k in 1:m
                r = BRM._svi_field_residual(r, b[k], z[c,a.parent[k,j]], a.parent_mask[k,j])
            end
            square, score = BRM._svi_field_score(r, F, active, mine)
            q += square
            g[c,s] -= score
            for k in 1:m
                index = a.parent[k,j]
                dx, db = BRM._svi_field_parent(b[k], score, r, z[c,index], a.parent_mask[k,j], mine)
                g[c,index] += dx
                v[k] += db
            end
        end
        density, bar = BRM._svi_field_density(q, mine ? C : 0, F)
        value += density
        w = BRM._svi_field_weight_solve(A, v)
        for k in 1:m
            weight = BRM._svi_field_cross_bar(w[k], F, bar, b[k])
            ds += weight * Ks[1,k+1]
            dt += weight * Kt[1,k+1]
            for l in 1:m
                weight = BRM._svi_field_matrix_bar(w[k], F, bar, b[k], b[l])
                ds += weight * Ks[k+1,l+1]
                dt += weight * Kt[k+1,l+1]
            end
        end
    end
    grad = LowerTriangular(L)' \ own
    total = LowerTriangular(L)' \ (own + other)
    dL = tril(-grad * z') - Diagonal(count_owned ./ diag(L))
    work = BRM._BRMVecchiaLocalWork(f)
    part = BRM._brm_vecchia_local!(work, plan, f, x, spatial, temporal, L)
    @test value ≈ part.value atol=2e-10 rtol=2e-10
    @test ds * dk ≈ part.spatial_length atol=2e-10 rtol=2e-10
    @test dt ≈ part.temporal_length atol=2e-10 rtol=2e-10
    @test dL ≈ part.L atol=2e-10 rtol=2e-10
    @test grad[:,1:d] ≈ reshape(work.gown, C, :)[:,plan.states] atol=2e-10 rtol=2e-10
    @test total[:,1:d] ≈ reshape(work.gall, C, :)[:,plan.states] atol=2e-10 rtol=2e-10
end

@testset "compact read-pair buckets include global and empty owners" begin
    C = 2
    f = BRM._brm_vecchia_footprint([0.,1.,0.,1.,2.], [1.,2.,1.,2.,1.],
        [0.,0.,2.,2.,2.], C; neighbors=3)
    owners = [1,0,2,1,2]
    plans = BRM._brm_vecchia_local_plans(f, owners, 3)
    owner = repeat(owners; inner=C)
    slot = [count(==(o), owner[1:j]) for (j,o) in enumerate(owner)]
    L = [1.0 0.; 0.3 sqrt(0.91)]
    x = sin.(1.0:f.ncoordinates)
    for i in 0:3
        bucket(i; kwargs...) = BRM._brm_svi_field_bucket((; f, plans, owner, slot), i; kwargs...)
        geometry(p; kwargs...) = BRM._brm_svi_field_pattern(f, p; kwargs...)
        check_device_field((; f, plans, bucket, geometry), i, x, 2.7, 1.4, L)
    end
end
