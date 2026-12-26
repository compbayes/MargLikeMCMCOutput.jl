# MargLikeMCMCOutput.jl

Estimation of the marginal likelihood from the output of a Metropolis-Hastings sampler, by the
method of

> Chib, S. and Jeliazkov, I. (2001). Marginal Likelihood From the Metropolis-Hastings Output.
> *Journal of the American Statistical Association*, 96(453), 270-281.

The package works for any number of parameter blocks, with or without latent data. Each block has
either a Gibbs step or a Metropolis-Hastings step. It extends
[MargLikeGibbsOutput.jl](https://github.com/compbayes/MargLikeGibbsOutput.jl), where every block
must have a Gibbs step.

## Example

```julia
using MargLikeMCMCOutput, Distributions

# yᵢ ~ N(μ, σ²) with μ ~ t₄ and σ² ~ IG(a₀, b₀)
μ_step = MetropolisHastings((state, y, prior) -> Normal(state.μ, 0.3))    # random walk proposal

σ²_conditional(state, y, prior) =                                         # Gibbs step
    InverseGamma(prior.a₀ + length(y) / 2, prior.b₀ + sum(abs2, y .- state.μ) / 2)

model = MCMCModel(
    blocks = (μ = μ_step, σ² = σ²_conditional),
    loglik = (θ, y) -> sum(logpdf.(Normal(θ.μ, sqrt(θ.σ²)), y)),
    logprior = (θ, prior) -> logpdf(TDist(4), θ.μ) + logpdf(InverseGamma(prior.a₀, prior.b₀), θ.σ²),
)

y = randn(50) .+ 1
prior = (a₀ = 3.0, b₀ = 2.0)
init = (μ = 0.0, σ² = 1.0)

estimate = chibjeliazkov(model, y, prior, init; ndraws = 10_000, burnin = 1_000)
estimate.logmarglik   # estimated log marginal likelihood
estimate.nse          # its numerical standard error
```

## Documentation

The documentation in `docs` describes the method and has one page for each example. The pages are
generated from the scripts in `examples`, which replicate Sections 3.1-3.3 of the paper:

- `logit.jl`: logit regression with a tailored and a random walk proposal (Table 1 of
  the paper).
- `cd4.jl`: Gaussian longitudinal model with three Gibbs blocks and with one Metropolis-Hastings
  block (Table 2).
- `epilepsy.jl`: Poisson regression with random effects (Section 3.3).

Build it with
```
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```
