# MargLikeMCMCOutput.jl

Estimation of the marginal likelihood from the output of a Metropolis-Hastings sampler, by the
method of

> Chib, S. and Jeliazkov, I. (2001). Marginal Likelihood From the Metropolis-Hastings Output.
> *Journal of the American Statistical Association*, 96(453), 270-281.

The package works for any number of parameter blocks ``\theta_1, \dots, \theta_B``, with or
without latent data. Each block has either a Gibbs step or a Metropolis-Hastings step, so the full
conditional posteriors do not need to have known normalizing constants. The [Method](@ref) page
describes the estimator. If all blocks have Gibbs steps, it is the estimator in Chib (1995), which
is also available in
[MargLikeGibbsOutput.jl](https://github.com/compbayes/MargLikeGibbsOutput.jl).

## Quick start

Consider the model ``y_i \sim N(\mu, \sigma^2)`` with independent priors
``\mu \sim t_4`` and ``\sigma^2 \sim IG(a_0, b_0)``. The full conditional of ``\sigma^2`` is an
inverse gamma distribution, but the one of ``\mu`` is not a known distribution.

A Gibbs step is given by the full conditional, as a function `(state, data, prior) -> distribution`.
Here `state` is a `NamedTuple` with the current value of every block, while `data` and `prior` are
the data and the prior hyperparameters in whatever form you like. A Metropolis-Hastings step is
given by its proposal, which is a function of the same form. This one is a random walk, since it is
centered on the current value of ``\mu``.

```@example quickstart
using MargLikeMCMCOutput, Distributions, Random

μ_step = MetropolisHastings((state, y, prior) -> Normal(state.μ, 0.3))

σ²_conditional(state, y, prior) =
    InverseGamma(prior.a₀ + length(y) / 2, prior.b₀ + sum(abs2, y .- state.μ) / 2)
nothing # hide
```

An [`MCMCModel`](@ref) collects the steps, in the order of the blocks, with the log-likelihood and
the log prior density. Both must include all normalizing constants.

```@example quickstart
model = MCMCModel(
    blocks = (μ = μ_step, σ² = σ²_conditional),
    loglik = (θ, y) -> sum(logpdf.(Normal(θ.μ, sqrt(θ.σ²)), y)),
    logprior = (θ, prior) -> logpdf(TDist(4), θ.μ) + logpdf(InverseGamma(prior.a₀, prior.b₀), θ.σ²),
)
nothing # hide
```

[`chibjeliazkov`](@ref) then estimates the log marginal likelihood from the data, the prior
hyperparameters and starting values for the blocks.

```@example quickstart
rng = Xoshiro(1)
y = randn(rng, 50) .+ 1
prior = (a₀ = 3.0, b₀ = 2.0)
init = (μ = 0.0, σ² = 1.0)

estimate = chibjeliazkov(rng, model, y, prior, init; ndraws = 10_000, burnin = 1_000)
```

The result is a [`ChibJeliazkovEstimate`](@ref) with the estimate, its numerical standard error
and the terms it is built from.

```@example quickstart
estimate.logmarglik, estimate.nse
```

The sampler is also available by itself through [`mcmc`](@ref), which returns the draws of the
parameter blocks, and [`inefficiency`](@ref) measures how well it mixes.

```@example quickstart
draws = mcmc(rng, model, y, prior, init; ndraws = 10_000, burnin = 1_000)
inefficiency([draw.μ for draw in draws])
```

## Metropolis-Hastings steps

The proposal can be any function of the state that returns an object with a `rand` and a properly
normalized `logpdf`. The acceptance probability also needs the full conditional density of the
block, up to a constant. By default it is the likelihood times the prior. A cheaper version, without
the factors that do not depend on the block, can be given as `logkernel`:

```julia
MetropolisHastings(proposal; logkernel = (state, data, prior) -> ...)
```

The `logkernel` is required in models with latent data, where it should be conditional on the latent
data. If the proposal can give values outside the support, the log density must be `-Inf` there.

### A separate proposal for the estimate

The proposal that is used to estimate the posterior ordinate can differ from the one that generates
the draws, and is then given as `ordinate`:

```julia
MetropolisHastings(randomwalk; ordinate = tailored)
```

Both are functions that you write. This is useful when the sampler has a poor proposal, or one that
is cheap to compute, since a proposal close to the full conditional gives a more precise estimate.

## Using existing draws

In a model with one block and no latent data, the draws can come from any sampler, for example from
another package. Give them in place of the starting values, as a vector with one `NamedTuple` per
draw:

```julia
model = MCMCModel(blocks = (β = MetropolisHastings(tailored),); loglik, logprior)
draws = [(β = β,) for β in eachcol(B)]        # B has one draw in each column
chibjeliazkov(model, data, prior, draws)
```

The draws must be for the same parameterization as `loglik` and `logprior`. Models with several blocks
or latent data need reduced runs, where some of the blocks are held fixed, so draws from the
posterior are not enough. [Logit regression](@ref) has an example of both options.

## Latent data

Models that are sampled with data augmentation give the updates of the latent variables in `latents`:

```julia
model = MCMCModel(
    blocks = (β = β_step,),
    latents = (z = z_conditional,),
    loglik = ...,
    logprior = ...,
)
```

Four things differ from the parameter blocks:

- The object returned by the full conditional of a latent variable only needs to support `rand`.
  It can be used for any update that leaves the full conditional invariant, such as a separate
  Metropolis-Hastings step for each observation; see [Poisson random effects model](@ref).
- The latent variables are updated after the parameter blocks in each iteration.
- The starting values only need to include a latent variable if its update depends on its current
  value.
- `loglik` is the likelihood with the latent variables integrated out. If it has to be estimated,
  use the posterior mean as `θstar`, so that it is only evaluated once. The numerical standard error
  does not include the error in the likelihood estimate.

## Choosing the point

The keyword `θstar` of [`chibjeliazkov`](@ref) sets the point ``\theta^*`` at which the marginal
likelihood identity is evaluated. The identity holds at any point, but the estimate is more precise
at a point of high posterior density.

| `θstar` | Point |
|:--|:--|
| [`posteriormean`](@ref) (default) | The posterior mean of each block. |
| [`posteriormode`](@ref) | The draw with the highest posterior density. Use this when the posterior mean may be a low density point or is not a valid parameter value. |
| a function `(draws, logposterior) -> θ*` | Any function of the draws from the full run. |
| a `NamedTuple` | A given value for each block. The initial run is then skipped. |

## Examples

The examples replicate Sections 3.1-3.3 of the paper.

| Example | Paper | Data and prior | Result |
|:--|:--|:--|:--|
| [Logit regression](@ref) | Table 1 | As in the paper; the prior is not given there | Agrees |
| [Longitudinal model](@ref) | Table 2 | As in the paper, but with two prior variances swapped | Agrees; with the prior as printed it is 0.55 lower |
| [Poisson random effects model](@ref) | Section 3.3 | As in the paper | Agrees |
