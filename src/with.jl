# Functional update of immutable structs.

"""
    with(s; fields...)

A copy of the struct `s` with the given fields replaced.
"""
@generated function with_fields(s::S, nt::NamedTuple{F}) where {S, F}
    args = [f in F ? :(nt.$f) : :(getfield(s, $(QuoteNode(f)))) for f in fieldnames(S)]
    return :($S($(args...)))
end
@inline with(s; kw...) = with_fields(s, values(kw))
