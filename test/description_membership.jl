using Test, BayesianRegressionModels, Distributions
using StanBlocks
import Markdown
@testset "weighted pooled multi-membership axes" begin
    data=(;g1=["a","a","b"],g2=["b","c","c"],
        w1=[2.,1.,0.],w2=[1.,1.,3.],y=[.2,.5,.7])
    normalized=@brm data begin
        mu ~ 1+(1|mm(g1,g2;weights=(w1,w2)))
        y .~ Normal.(mu,1.0)
    end
    r=brm_description(SBBRMI(normalized;mod=@__MODULE__,total_groups=()))
    @test r.complete
    @test any(e->occursin("\\sum_m\\widetilde w_{jm}",e),r.equations)
    @test any(e->occursin("w_{jm}/\\sum_h w_{jh}",e),r.equations)
    block=only(filter(c->c.kind===:random_effect,r.components))
    @test block.keywords.n_groups==3
    @test block.keywords.group==(:g1,:g2)
    @test block.keywords.margins==((predictor=:mu,coefficient=:Intercept, level=nothing),)
    weights_prose=only(filter(p->occursin("Declared weight inputs:",p),r.prose))
    @test occursin(raw"$\left[",Markdown.latex(Markdown.parse(weights_prose)))
    raw=@brm data begin
        mu ~ 1+(1|mm(g1,g2;weights=(w1,w2),normalize=false))
        y .~ Normal.(mu,1.0)
    end
    rr=brm_description(SBBRMI(raw;mod=@__MODULE__,total_groups=()))
    @test rr.complete
    @test "\\widetilde w_{jm}=w_{jm}" in rr.equations
    # Omitted weights are equal: a normalized row's `M_j` present members
    # share it, and each member keeps 1/M without normalization (decision
    # 0wliplh: a `missing` label marks an absent member, weighted 0).
    equal=@brm data begin
        mu ~ 1+(1|mm(g1,g2))
        y .~ Normal.(mu,1.0)
    end
    equal_raw=@brm data begin
        mu ~ 1+(1|mm(g1,g2;normalize=false))
        y .~ Normal.(mu,1.0)
    end
    re=brm_description(SBBRMI(equal;mod=@__MODULE__,total_groups=()))
    @test re.complete
    @test "\\widetilde w_{jm}=1/M_j" in re.equations
    @test any(p->occursin("row-normalized weights",p),re.prose)
    @test any(p->occursin("M_j counts the memberships present in row j.",p),re.prose)
    rer=brm_description(SBBRMI(equal_raw;mod=@__MODULE__,total_groups=()))
    @test rer.complete
    @test "\\widetilde w_{jm}=1/2" in rer.equations
    @test any(p->occursin("unscaled weights",p),rer.prose)
    @test !any(p->occursin("M_j",p),rer.prose)
    for d in (r, rr, re, rer)
        @test any(p->occursin("A missing group label marks an absent membership, whose weight is zero.",p),d.prose)
    end
    # So do data whose members are absent.
    absent=(;g1=["a","a","b"],g2=Union{Missing,String}["b",missing,"c"],
        w1=[2.,1.,0.],w2=Union{Missing,Float64}[1.,missing,3.],y=[.2,.5,.7])
    absent_model=@brm absent begin
        mu ~ 1+(1|mm(g1,g2;weights=(w1,w2)))
        y .~ Normal.(mu,1.0)
    end
    ra=brm_description(SBBRMI(absent_model;mod=@__MODULE__,total_groups=()))
    @test ra.complete
    @test only(filter(c->c.kind===:random_effect,ra.components)).keywords.n_groups==3
end
