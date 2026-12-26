"""
    MargLikeMCMCOutput

Estimation of the marginal likelihood from the output of a Metropolis-Hastings sampler, by the
method of Chib, S. and Jeliazkov, I. (2001). Marginal Likelihood From the Metropolis-Hastings
Output. *Journal of the American Statistical Association*, 96(453), 270-281.

The package works for any number of parameter blocks, with or without latent data. Each block is
updated either by a Gibbs step, from a full conditional posterior with a known normalizing
constant, or by a Metropolis-Hastings step. Specify the model with [`MCMCModel`](@ref) and
[`MetropolisHastings`](@ref), simulate the posterior with [`mcmc`](@ref) and estimate the log
marginal likelihood with [`chibjeliazkov`](@ref).
"""
module MargLikeMCMCOutput

using Distributions: logpdf
using LinearAlgebra: dot
using LogExpFunctions: logsumexp
using Random: AbstractRNG, default_rng
using Statistics: mean

include("mcmc.jl")
export MCMCModel, MetropolisHastings, mcmc

include("nse.jl")
export inefficiency

include("chibjeliazkov.jl")
export chibjeliazkov, ChibJeliazkovEstimate, pairednse, posteriormean, posteriormode

end
