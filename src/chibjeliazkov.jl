"""
    ChibJeliazkovEstimate

Chib and Jeliazkov's (2001) estimate of the log marginal likelihood from the basic marginal
likelihood identity `ln m(y) = ln f(y|θ*) + ln π(θ*) - ln π(θ*|y)`.

# Fields
- `logmarglik`: estimated log marginal likelihood.
- `nse`: numerical standard error of `logmarglik`.
- `loglik`, `logprior`: log-likelihood and log prior density at `θstar`.
- `logordinates`: estimated log reduced conditional ordinates `ln π(θᵣ*|y, θ₁*, …, θᵣ₋₁*)`,
  one per block. Their sum is the log posterior ordinate `ln π(θ*|y)`.
- `θstar`: the point `θ*` at which the identity is evaluated.
- `errorterms`: one term per draw. By the delta method, the Monte Carlo error of `logmarglik` is
  minus the error of their mean, so the NSE is the standard error of that mean. [`pairednse`](@ref)
  uses them to combine estimates from runs with common random numbers.
- `lags`: the spectral density estimate in the NSE: `nothing` for the autoregression, or the number
  of lags of a Newey-West estimate.
"""
struct ChibJeliazkovEstimate{T<:NamedTuple,O<:NamedTuple}
    logmarglik::Float64
    nse::Float64
    loglik::Float64
    logprior::Float64
    logordinates::O
    θstar::T
    errorterms::Vector{Float64}
    lags::Union{Nothing,Int}
end

Base.show(io::IO, e::ChibJeliazkovEstimate) = print(io,
    "ChibJeliazkovEstimate(log marginal likelihood = ", round(e.logmarglik; digits = 3),
    ", NSE = ", round(e.nse; sigdigits = 2), ")")

"""
    posteriormean(draws, logposterior)

Posterior mean of each parameter block. A choice for the `θstar` argument of
[`chibjeliazkov`](@ref).
"""
function posteriormean(draws, _)
    blocks = keys(first(draws))
    return NamedTuple{blocks}(map(block -> mean(draw[block] for draw in draws), blocks))
end

"""
    posteriormode(draws, logposterior)

The draw with the highest posterior density. A choice for the `θstar` argument of
[`chibjeliazkov`](@ref).
"""
posteriormode(draws, logposterior) = argmax(logposterior, draws)

"""
    chibjeliazkov([rng], model::MCMCModel, data, prior, init;
                  ndraws = 10_000, burnin = 1_000, lags = nothing, θstar = posteriormean)

Estimate the log marginal likelihood of `model` by the method of Chib and Jeliazkov (2001).

The posterior ordinate is decomposed as `π(θ*|y) = ∏ᵣ π(θᵣ*|y, θ₁*, …, θᵣ₋₁*)`. Reduced run `r`
holds the blocks `1, …, r-1` fixed at `θ*`. The factor for block `r` is estimated by

- the average full conditional density at `θᵣ*` over run `r`, if the block has a Gibbs step (Chib,
  1995).
- the average of `α(θᵣ, θᵣ*) q(θᵣ, θᵣ*)` over run `r`, divided by the average of `α(θᵣ*, θᵣ')`
  over run `r+1` with `θᵣ'` drawn from the proposal `q(θᵣ*, ·)`, if it has a Metropolis-Hastings
  step. The proposal `q`, also in `α`, is the `ordinate` of the [`MetropolisHastings`](@ref) step,
  which may differ from the proposal that the sampler uses.

Each run uses `ndraws` draws after `burnin`, so `ndraws` is both `M` and `J` in the paper.

`init` is a `NamedTuple` with starting values, as in [`mcmc`](@ref). The point `θstar` is either a
`NamedTuple` with a value for each block or a function `(draws, logposterior) -> θ*` applied to
the draws from an initial run of the full sampler, such as [`posteriormean`](@ref) or
[`posteriormode`](@ref).

The numerical standard error follows Section 2.4 of the paper: the delta method applied to the
variance of the averages, which needs the spectral density at frequency zero of the
autocorrelated draws. By default (`lags = nothing`) it comes from an autoregression with the order
chosen by AIC, as `spectrum0.ar` in the R package coda. An integer `lags` gives the Newey-West
estimate of the paper with that many lags instead; the paper uses 40.

Returns a [`ChibJeliazkovEstimate`](@ref).
"""
function chibjeliazkov(rng::AbstractRNG, model::MCMCModel, data, prior, init::NamedTuple;
        ndraws = 10_000, burnin = 1_000, lags::Union{Nothing,Integer} = nothing,
        θstar = posteriormean)
    if !(θstar isa NamedTuple)
        draws = mcmc(rng, model, data, prior, init; ndraws, burnin)
        θstar = evaluationpoint(θstar, draws, model, data, prior)
    end
    lognum, logden = ordinateterms(rng, model, data, prior, merge(init, θstar); ndraws, burnin)
    return marginallikelihood(model, data, prior, θstar, lognum, logden, lags)
end

"""
    chibjeliazkov([rng], model::MCMCModel, data, prior, draws::AbstractVector{<:NamedTuple};
                  lags = nothing, θstar = posteriormean)

Estimate the log marginal likelihood of `model` from existing posterior `draws`, for example from
another sampler or package. Each draw is a `NamedTuple` with the value of the block, as returned by
[`mcmc`](@ref).

This is only possible for models with one parameter block and no latent variables, since other models
need reduced runs. The `proposal` of the block is not used, only its `ordinate`. The denominator uses
as many draws from it as there are posterior draws. The draws should be in the order in which they
were simulated, since the numerical standard error depends on their autocorrelation.
"""
function chibjeliazkov(rng::AbstractRNG, model::MCMCModel, data, prior,
        draws::AbstractVector{<:NamedTuple}; lags::Union{Nothing,Integer} = nothing,
        θstar = posteriormean)
    if length(model.blocks) != 1 || !isempty(model.latents)
        throw(ArgumentError("existing draws can only be used with one parameter block and no latent variables"))
    end
    θstar = evaluationpoint(θstar, draws, model, data, prior)
    block = only(keys(model.blocks))
    step = ordinatestep(model.blocks[block])
    lognum = [lognumerator(step, block, draw, θstar, data, prior) for draw in draws]
    logden = [logdenominator(rng, step, block, θstar, data, prior) for _ in draws]
    return marginallikelihood(model, data, prior, θstar, stack([lognum]), stack([logden]), lags)
end

chibjeliazkov(model::MCMCModel, args...; kwargs...) =
    chibjeliazkov(default_rng(), model, args...; kwargs...)

evaluationpoint(θstar::NamedTuple, draws, model, data, prior) = θstar
evaluationpoint(point, draws, model, data, prior) =
    point(draws, θ -> model.loglik(θ, data) + model.logprior(θ, prior))

# The estimate from the terms in the numerators and denominators of the ordinates, which are
# matrices with one row per draw and one column per block.
function marginallikelihood(model, data, prior, θstar, lognum, logden, lags)
    lognumerators = logmean(lognum)
    logdenominators = logmean(logden)
    logordinates = lognumerators - logdenominators

    loglik = model.loglik(θstar, data)
    logprior = model.logprior(θstar, prior)
    # Delta method: the log of an average ĥ has derivative 1/ĥ, so the error of ∑ᵣ ln π̂ᵣ is that
    # of the mean of ∑ᵣ (numeratorᵣ/average numeratorᵣ - denominatorᵣ/average denominatorᵣ).
    errorterms = vec(sum(exp.(lognum .- lognumerators') - exp.(logden .- logdenominators'); dims = 2))

    blocks = keys(model.blocks)
    return ChibJeliazkovEstimate(loglik + logprior - sum(logordinates), meannse(errorterms, lags),
        loglik, logprior, NamedTuple{blocks}(logordinates), θstar[blocks], errorterms, lags)
end

# The log of the average of each column of exp.(logh).
logmean(logh) = vec(logsumexp(logh; dims = 1)) .- log(size(logh, 1))

# The log of the terms that are averaged in the numerator and the denominator of each ordinate,
# with one row per draw and one column per block. `start` is a state with the blocks at θ*.
function ordinateterms(rng, model, data, prior, start; ndraws, burnin)
    names = keys(model.blocks)
    B = length(names)
    steps = map(ordinatestep, model.blocks)
    lognum = zeros(ndraws, B)
    logden = zeros(ndraws, B)
    # Run r holds blocks 1, …, r-1 fixed at θ*. It gives the numerator for block r and the
    # denominator for block r-1. Run B+1 is only needed for the denominator of block B.
    runs = model.blocks[B] isa MetropolisHastings ? B + 1 : B
    for r in 1:runs
        free = model.blocks[names[r:end]]
        terms = mcmc(rng, free, model.latents, data, prior, start; ndraws, burnin) do state
            num = r <= B ? lognumerator(steps[r], names[r], state, start, data, prior) : 0.0
            den = r > 1 ? logdenominator(rng, steps[r-1], names[r-1], state, data, prior) : 0.0
            (; num, den)
        end
        r <= B && (lognum[:, r] = [t.num for t in terms])
        r > 1 && (logden[:, r-1] = [t.den for t in terms])
    end
    return lognum, logden
end

# The step whose acceptance probability and proposal density are used to estimate the ordinate.
ordinatestep(conditional) = conditional
ordinatestep(mh::MetropolisHastings) = MetropolisHastings(mh.ordinate; mh.logkernel)

# Gibbs step: the full conditional density at θᵣ*, which needs no denominator.
lognumerator(conditional, block, state, start, data, prior) =
    logpdf(conditional(state, data, prior), start[block])
logdenominator(rng, conditional, block, state, data, prior) = 0.0

# Metropolis-Hastings step: α(θᵣ, θᵣ*) q(θᵣ, θᵣ*), with θᵣ the current value in the run.
function lognumerator(mh::MetropolisHastings, block, state, start, data, prior)
    star = setblock(state, block, start[block])
    return logacceptance(mh, block, state, star, data, prior) +
        logproposal(mh, block, state, star, data, prior)
end

# α(θᵣ*, θᵣ') with θᵣ' ~ q(θᵣ*, ·). The block is fixed at θᵣ* in this run.
function logdenominator(rng, mh::MetropolisHastings, block, state, data, prior)
    proposed = setblock(state, block, rand(rng, mh.proposal(state, data, prior)))
    return logacceptance(mh, block, state, proposed, data, prior)
end

"""
    pairednse(coefficients, estimates::AbstractVector{<:ChibJeliazkovEstimate})

The numerical standard error of the linear combination `∑ₖ cₖ ln m̂ₖ` of estimates from runs with
common random numbers: every run started from the same random number state, so that draw `g` of one
run and draw `g` of another used the same random numbers. Their errors are then correlated, and the
NSEs of the estimates do not add in quadrature.

The combination is formed draw by draw, `∑ₖ cₖ uₖ⁽ᵍ⁾`, from the `errorterms` `uₖ` of the estimates, and
the NSE is the standard error of its mean, with the same spectral density estimate (`lags`) as in the
estimates' own NSEs. For one estimate and `coefficients = [1]`, it is the estimate's own `nse`.

The estimates need the same number of draws and the same `lags`. The NSE assumes that the paired
terms are correlated only at short lags. This fails if the runs fall out of step, for example because
a rejection sampler takes more random numbers in one of them.

# Examples
The log predictive density `ln m̂(y) − ln m̂(y_train)` from the same random number state:
```julia
full = chibjeliazkov(copy(rng), model, y, prior, init; θstar)
training = chibjeliazkov(copy(rng), model, y_train, prior, init; θstar)
pairednse([1, -1], [full, training])
```
"""
function pairednse(coefficients, estimates::AbstractVector{<:ChibJeliazkovEstimate})
    length(coefficients) == length(estimates) ||
        throw(ArgumentError("there must be one coefficient per estimate"))
    allequal(length(e.errorterms) for e in estimates) ||
        throw(ArgumentError("the estimates must have the same number of draws"))
    allequal(e.lags for e in estimates) ||
        throw(ArgumentError("the estimates must have the same lags"))
    combined = sum(c * e.errorterms for (c, e) in zip(coefficients, estimates))
    return meannse(combined, first(estimates).lags)
end
