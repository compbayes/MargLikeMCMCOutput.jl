# # Logit regression
#
# This example replicates Section 3.1 of Chib and Jeliazkov (2001): a logit regression sampled in a
# single block, where a tailored independence proposal is compared to a random walk proposal.

using MargLikeMCMCOutput, DelimitedFiles, Distributions, LinearAlgebra, Random
using LogExpFunctions: log1pexp, logistic, logsumexp

# ## Data
#
# The data are the 200 observations from Mroz (1987) that are used in the paper, on the labor force
# participation of married women. The response is participation, and the covariates are non-wife
# income (in thousands of dollars), years of education, years of experience and its square (divided by
# 100), age, and the number of children younger than six and of children aged six or older.
#
# The paper does not give the prior mean and covariance matrix of ``\beta``. We use
# ``\beta \sim N(0, 25 I)``, which reproduces Table 1.

mroz = readdlm(joinpath(pkgdir(MargLikeMCMCOutput), "examples", "data", "mroz.csv"), ',', Float64; header = true)[1]
work, income, education, experience, age, youngkids, oldkids = eachcol(mroz)
data = (y = work, X = [ones(200) income education experience experience .^ 2 / 100 age youngkids oldkids])
prior = MvNormal(zeros(8), 25.0I)
nothing #hide

# ## Model
#
# The probability of participation is ``p_i = 1/(1 + e^{-x_i'\beta})``. There is a single block and
# no latent data, so the default `logkernel`, the log-likelihood plus the log prior, is what we need.

loglik(θ, data) = (η = data.X * θ.β; dot(data.y, η) - sum(log1pexp, η))
logprior(θ, prior) = logpdf(prior, θ.β)
logit(proposal) = MCMCModel(; blocks = (β = MetropolisHastings(proposal),), loglik, logprior)
nothing #hide

# ## Proposals
#
# The tailored proposal is a multivariate ``t`` distribution centered at the posterior mode ``m``,
# with the inverse ``V`` of the negative Hessian at the mode as scale matrix. Both come from
# Newton's method. The random walk proposal is centered at the current value and has scale matrix
# ``\tau V``. The paper does not give the degrees of freedom or ``\tau``. We use 15 and
# ``\tau = 2.38^2/8``.

function modeandscale(data, prior)
    β = zeros(size(data.X, 2))
    while true
        p = logistic.(data.X * β)
        V = inv(Symmetric(data.X' * (p .* (1 .- p) .* data.X) + invcov(prior)))
        Δ = V * (data.X' * (data.y - p) - invcov(prior) * (β - mean(prior)))
        β += Δ
        norm(Δ) < 1e-8 && return β, Matrix(V)
    end
end
m, V = modeandscale(data, prior)

tailored = logit((state, data, prior) -> MvTDist(15, m, V))
randomwalk = logit((state, data, prior) -> MvTDist(15, state.β, 2.38^2 / 8 * V))
nothing #hide

# ## Marginal likelihood
#
# The numbers to the right are from Table 1 in the paper, with numerical standard errors in
# parentheses. As in the paper, the numerical standard errors use 40 lags.

table1 = [
    5_000 => ((-144.756, 0.015), (-144.835, 0.201)),
    10_000 => ((-144.757, 0.011), (-144.884, 0.106)),
    20_000 => ((-144.751, 0.010), (-144.779, 0.103)),
]
show_estimate(m, nse) = string(round(m; digits = 3), " (", round(nse; digits = 3), ")")

rng = Xoshiro(2001)
init = (β = m,)
results = map(table1) do (ndraws, paper)
    estimates = map(model -> chibjeliazkov(rng, model, data, prior, init; ndraws, lags = 40), (tailored, randomwalk))
    for (proposal, e, p) in zip(("tailored   ", "random walk"), estimates, paper)
        println(proposal, "  M = J = ", rpad(ndraws, 6), "  ", show_estimate(e.logmarglik, e.nse),
            "   paper: ", show_estimate(p...))
    end
    estimates
end
nothing #hide

# The estimates agree with Table 1, and the numerical standard error is more than ten times larger for
# the random walk, as in the paper.
#
# ## Check by importance sampling
#
# The tailored proposal is close to the posterior, so the marginal likelihood can also be estimated
# accurately by importance sampling with it as importance density.

importance = MvTDist(15, m, V)
logweights = [(β = rand(rng, importance); loglik((; β), data) + logprior((; β), prior) - logpdf(importance, β))
              for _ in 1:200_000]
logsumexp(logweights) - log(length(logweights))

# ## Inefficiency factors
#
# The random walk is also the less efficient sampler for the parameters, as in Figure 1 of the
# paper. The inefficiency factors for the eight coefficients are

function factors(model)
    draws = mcmc(rng, model, data, prior, init; ndraws = 20_000, burnin = 1_000)
    return [round(inefficiency(x); digits = 1) for x in eachrow(stack(draw.β for draw in draws))]
end
(tailored = factors(tailored), randomwalk = factors(randomwalk))

# ## Different proposals for sampling and estimation
#
# The proposal that is used to estimate the posterior ordinate does not have to be the one that
# generated the draws. Here the posterior is sampled with the random walk, and the ordinate is
# estimated with the tailored proposal.

separate = MCMCModel(;
    blocks = (β = MetropolisHastings((state, data, prior) -> MvTDist(15, state.β, 2.38^2 / 8 * V);
        ordinate = (state, data, prior) -> MvTDist(15, m, V)),),
    loglik, logprior)
chibjeliazkov(rng, separate, data, prior, init; ndraws = 20_000, lags = 40)

# The numerical standard error is much smaller than when the random walk is used for both, but larger
# than when the tailored proposal is, since the draws are still those of the inefficient sampler.
#
# This model has one block and no latent data, so the estimate can also be computed from existing
# draws, which could come from any sampler:

draws = mcmc(rng, randomwalk, data, prior, init; ndraws = 20_000, burnin = 1_000)
chibjeliazkov(rng, tailored, data, prior, draws; lags = 40)
