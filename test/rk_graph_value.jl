# Request one named value so the result is the value itself, including when
# that value is a tuple. The prepared query can be called immediately.
function graph_value(rk, want::Symbol, u=zeros(rk.model.layout.total))
    bound = rk_bound_data(rk)
    query = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, keys(bound)...), want, bound)
    query(u)
end
