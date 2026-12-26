"""
    MetropolisHastings(proposal; ordinate = proposal, logkernel = nothing)

A Metropolis-Hastings update of a block of the model.

- `proposal`: the proposal `q(θᵣ, θᵣ'|y, ·)`, as a function `(state, data, prior) -> distribution`.
  The returned object must support `rand` and a properly normalized `logpdf`. The current value
  of the block is in `state`: a random walk proposal is centered on it, and an independence
  proposal ignores it.
- `ordinate`: the proposal that [`chibjeliazkov`](@ref) uses to estimate the posterior ordinate of
  the block, a function of the same form. It does not affect the sampling. The default is to use
  the same proposal for both.
- `logkernel`: the log of the full conditional density of the block, up to a constant that does
  not depend on the block, as a function `(state, data, prior) -> Real`. Return `-Inf` outside
  the support. The default is the log-likelihood plus the log prior of the model, which is only
  correct for models without latent variables.
"""
struct MetropolisHastings{P,O,K}
    proposal::P
    ordinate::O
    logkernel::K
end

MetropolisHastings(proposal; ordinate = proposal, logkernel = nothing) =
    MetropolisHastings(proposal, ordinate, logkernel)

"""
    MCMCModel(; blocks, loglik, logprior, latents = (;))

A model whose posterior is simulated by MCMC over the parameter blocks `θ₁, …, θ_B` and, with
data augmentation, the latent variables `z`.

- `blocks`: `NamedTuple` with one update per parameter block, in the order `θ₁, …, θ_B`. An update
  is either
    - a full conditional posterior `(state, data, prior) -> distribution`, for a Gibbs step. The
      returned object must support `rand` and a properly normalized `logpdf`.
    - a [`MetropolisHastings`](@ref) step.
- `latents`: `NamedTuple` with the updates of the latent variables, of the same two kinds. The
  object returned by a full conditional only needs to support `rand`.
- `loglik`: the log-likelihood `(θ, data) -> Real`, with the latent variables integrated out.
- `logprior`: the log prior density `(θ, prior) -> Real`.

`state` is a `NamedTuple` with the current value of every block and latent variable, and `θ` one
with the parameter blocks only. Both log densities must include all normalizing constants.
"""
struct MCMCModel{B<:NamedTuple,L<:NamedTuple,F,P}
    blocks::B
    latents::L
    loglik::F
    logprior::P
end

function MCMCModel(; blocks, loglik, logprior, latents = (;))
    posteriorkernel(state, data, prior) =
        (θ = state[keys(blocks)]; loglik(θ, data) + logprior(θ, prior))
    needskernel(update) = update isa MetropolisHastings && isnothing(update.logkernel)
    if !isempty(latents) && any(needskernel, (blocks..., latents...))
        throw(ArgumentError("in a model with latent variables, every MetropolisHastings needs a logkernel"))
    end
    blocks = map(u -> needskernel(u) ? MetropolisHastings(u.proposal, u.ordinate, posteriorkernel) : u, blocks)
    return MCMCModel(blocks, latents, loglik, logprior)
end

# The state with a new value for one block.
setblock(state, block, value) = merge(state, NamedTuple{(block,)}((value,)))

# ln q(θᵣ, θᵣ'|y, ·), where the states `from` and `to` differ only in the block.
logproposal(mh::MetropolisHastings, block, from, to, data, prior) =
    logpdf(mh.proposal(from, data, prior), to[block])

# ln α(θᵣ, θᵣ'|y, ·), the log probability of accepting a move between the two states.
function logacceptance(mh::MetropolisHastings, block, from, to, data, prior)
    logkernel = mh.logkernel(to, data, prior)
    logkernel == -Inf && return -Inf    # outside the support
    logratio = logkernel - mh.logkernel(from, data, prior) +
        logproposal(mh, block, to, from, data, prior) - logproposal(mh, block, from, to, data, prior)
    return min(0.0, logratio)
end

# Gibbs step: draw the block from its full conditional.
step(rng, conditional, block, state, data, prior) =
    setblock(state, block, rand(rng, conditional(state, data, prior)))

# Metropolis-Hastings step.
function step(rng, mh::MetropolisHastings, block, state, data, prior)
    proposed = setblock(state, block, rand(rng, mh.proposal(state, data, prior)))
    return log(rand(rng)) < logacceptance(mh, block, state, proposed, data, prior) ? proposed : state
end

# One MCMC iteration: update each block in turn.
function sweep(rng, updates, state, data, prior)
    for (block, update) in pairs(updates)
        state = step(rng, update, block, state, data, prior)
    end
    return state
end

"""
    mcmc(f, rng, blocks, latents, data, prior, init; ndraws, burnin = 0)

MCMC sampling with the updates in `blocks` and `latents`, starting at the state `init`. Entries of
`init` without an update are held fixed, which is what makes the same sampler usable for the
reduced runs. Returns `f(state)` for each of the `ndraws` states after `burnin`.

The latent variables are updated once before the first iteration, and after the parameter blocks
in each iteration.
"""
function mcmc(f, rng::AbstractRNG, blocks::NamedTuple, latents::NamedTuple, data, prior,
        init::NamedTuple; ndraws, burnin = 0)
    updates = merge(blocks, latents)
    state = sweep(rng, latents, init, data, prior)
    for _ in 1:burnin
        state = sweep(rng, updates, state, data, prior)
    end
    return map(1:ndraws) do _
        state = sweep(rng, updates, state, data, prior)
        f(state)
    end
end

"""
    mcmc([rng], model::MCMCModel, data, prior, init; ndraws, burnin = 0)

Posterior draws of the parameter blocks of `model`. `init` is a `NamedTuple` with starting values
for the parameter blocks. It also needs starting values for the latent variables whose update
depends on their current value, such as a [`MetropolisHastings`](@ref) step.
"""
mcmc(rng::AbstractRNG, model::MCMCModel, data, prior, init::NamedTuple; kwargs...) =
    mcmc(state -> state[keys(model.blocks)], rng, model.blocks, model.latents, data, prior, init; kwargs...)

mcmc(model::MCMCModel, args...; kwargs...) = mcmc(default_rng(), model, args...; kwargs...)
