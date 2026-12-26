# # Poisson random effects model
#
# This example replicates Section 3.3 of Chib and Jeliazkov (2001): a Poisson regression with
# random effects for repeated seizure counts. Neither ``\beta`` nor the random effects have
# tractable full conditionals, so both are updated by Metropolis-Hastings steps, and the
# likelihood itself has to be estimated.

using MargLikeMCMCOutput, Distributions, LinearAlgebra, Random, Statistics
using LogExpFunctions: logsumexp

# ## Data
#
# The number of epileptic seizures for 59 patients (Diggle, Liang and Zeger, 1995; Thall and Vail,
# 1990). The columns are the counts in a baseline period of eight weeks and in four subsequent
# periods of two weeks, and an indicator for treatment with the drug progabide. As in the paper,
# patient 49 is removed.

epilepsy = [
    11 5 3 3 3 0;  11 3 5 3 3 0;  6 2 4 0 5 0;  8 4 4 1 4 0
    66 7 18 9 21 0;  27 5 2 8 7 0;  12 6 4 0 2 0;  52 40 20 23 12 0
    23 5 6 6 5 0;  10 14 13 6 0 0;  52 26 12 6 22 0;  33 12 6 8 5 0
    18 4 4 6 2 0;  42 7 9 12 14 0;  87 16 24 10 9 0;  50 11 0 0 5 0
    18 0 0 3 3 0;  111 37 29 28 29 0;  18 3 5 2 5 0;  20 3 0 6 7 0
    12 3 4 3 4 0;  9 3 4 3 4 0;  17 2 3 3 5 0;  28 8 12 2 8 0
    55 18 24 76 25 0;  9 2 1 2 1 0;  10 3 1 4 2 0;  47 13 15 13 12 0
    76 11 14 9 8 1;  38 8 7 9 4 1;  19 0 4 3 0 1;  10 3 6 1 3 1
    19 2 6 7 4 1;  24 4 3 1 3 1;  31 22 17 19 16 1;  14 5 4 7 4 1
    11 2 4 0 4 1;  67 3 7 7 7 1;  41 4 18 2 5 1;  7 2 1 1 0 1
    22 0 2 4 0 1;  13 5 4 0 3 1;  46 11 14 25 15 1;  36 10 5 3 8 1
    38 19 7 6 7 1;  7 1 1 2 4 1;  36 6 10 8 8 1;  11 2 1 0 0 1
    151 102 65 72 63 1;  22 4 3 2 4 1;  42 8 6 5 7 1;  32 1 3 1 5 1
    56 18 11 28 13 1;  24 6 3 4 0 1;  16 3 5 4 3 1;  22 1 23 19 8 1
    25 2 3 0 1 1;  13 0 0 0 0 1;  12 1 4 3 2 1
][1:59 .!= 49, :]
data = (Y = Matrix(epilepsy[:, 1:5]'), treated = epilepsy[:, 6])
n = length(data.treated)

# ## Model
#
# The count for patient ``i`` in period ``t = 0, \dots, 4`` is Poisson with
#
# ```math
# \ln \lambda_{it} = \ln \tau_{it} + \beta_1 x_{it1} + \beta_2 x_{it1} x_{it2} + b_{i1} + b_{i2} x_{it2},
# \qquad b_i \sim N(\eta, D),
# ```
#
# where ``x_{it1}`` is the indicator for treatment, ``x_{it2}`` is zero for the baseline period and
# one otherwise, and ``\tau_{it}`` is the length of the period in weeks. With ``W`` the matrix with
# rows ``(1, x_{it2})``, the log intensities of patient ``i`` are
# ``\ln\tau + W(x_{i1}\beta + b_i)``. The priors are ``\beta \sim N(0, 100 I)``,
# ``\eta \sim N(0, 100 I)`` and ``D^{-1} \sim W(4, I)``.

offset = log.([8, 2, 2, 2, 2])
W = [1.0 0; 1 1; 1 1; 1 1; 1 1]
prior = (β = MvNormal(zeros(2), 100.0I), η = MvNormal(zeros(2), 100.0I), Dinv = Wishart(4, Matrix(1.0I(2))))

poisson_loglik(y, logλ) = sum(logpdf.(Poisson.(exp.(logλ)), y))
nothing #hide

# ## Tailored proposals
#
# The proposals for ``\beta`` and for each ``b_i`` are multivariate ``t`` distributions with 15
# degrees of freedom, centered at the mode of the full conditional and with the inverse of the
# negative Hessian as scale matrix. Both full conditionals are the posterior in a Poisson
# regression with a normal prior ``N(m, P^{-1})`` for the coefficients, so one function with
# Newton's method covers both.

function tailored(y, X, offset, m, P)
    β = X \ (log.(y .+ 0.5) - offset)
    while true
        λ = exp.(offset + X * β)
        V = inv(Symmetric(X' * (λ .* X) + P))
        Δ = V * (X' * (y - λ) - P * (β - m))
        β += Δ
        norm(Δ) < 1e-8 && return MvTDist(15, β, Matrix(V))
    end
end
nothing #hide

# The full conditional of ``\beta`` depends on the data for the treated patients only.

function β_proposal(state, data, prior)
    treated = findall(==(1), data.treated)
    y = vec(data.Y[:, treated])
    offsets = vec(offset .+ W * state.b[:, treated])
    return tailored(y, repeat(W, length(treated)), offsets, mean(prior.β), invcov(prior.β))
end

logλ(β, b, treated) = offset + W * (treated * β + b)

β_logkernel(state, data, prior) = logpdf(prior.β, state.β) +
    sum(poisson_loglik(data.Y[:, i], logλ(state.β, state.b[:, i], data.treated[i])) for i in 1:n)
nothing #hide

# The random effects ``b_1, \dots, b_n`` are independent given the parameters, and each is accepted
# or rejected on its own. The model takes any object with a `rand` as the update of a latent
# variable, so we write one that makes these ``n`` steps from the current state.

struct RandomEffectsStep{S,D}
    state::S
    data::D
end

b_logkernel(b, i, θ, data) = logpdf(MvNormalCanon(θ.Dinv * θ.η, θ.Dinv), b) +
    poisson_loglik(data.Y[:, i], logλ(θ.β, b, data.treated[i]))

b_proposal(i, θ, data) = tailored(data.Y[:, i], W, logλ(θ.β, zeros(2), data.treated[i]), θ.η, θ.Dinv)

function Base.rand(rng::AbstractRNG, step::RandomEffectsStep)
    (; state, data) = step
    return stack(1:n) do i
        q = b_proposal(i, state, data)
        current, proposed = state.b[:, i], rand(rng, q)
        logratio = b_logkernel(proposed, i, state, data) - b_logkernel(current, i, state, data) +
            logpdf(q, current) - logpdf(q, proposed)
        log(rand(rng)) < logratio ? proposed : current
    end
end
nothing #hide

# The full conditionals of ``\eta`` and ``D^{-1}`` are the usual conjugate ones.

function η_conditional(state, data, prior)
    M = inv(Symmetric(invcov(prior.η) + n * state.Dinv))
    return MvNormal(M * state.Dinv * vec(sum(state.b; dims = 2)), M)
end

function Dinv_conditional(state, data, prior)
    ρ₀, S₀ = params(prior.Dinv)
    e = state.b .- state.η
    return Wishart(ρ₀ + n, Matrix(Symmetric(inv(inv(S₀) + e * e'))))
end
nothing #hide

# ## Likelihood
#
# The likelihood has the random effects integrated out,
#
# ```math
# f(y \mid \beta, \eta, D) = \prod_{i=1}^{n} \int \phi(b_i \mid \eta, D)\, f(y_i \mid \beta, b_i)\, db_i,
# ```
#
# and each integral is estimated by importance sampling, with the tailored ``t`` distribution as
# importance density. The likelihood is only evaluated once, at ``\theta^*``, so we can afford many
# draws.

function importance_loglik(rng, θ, data; ndraws = 10_000)
    logintegrals = map(1:n) do i
        q = b_proposal(i, θ, data)
        logweights = [(b = rand(rng, q); b_logkernel(b, i, θ, data) - logpdf(q, b)) for _ in 1:ndraws]
        logsumexp(logweights) - log(ndraws)
    end
    return sum(logintegrals)
end
nothing #hide

# ## Marginal likelihood
#
# The posterior ordinate is decomposed as
#
# ```math
# \pi(D^{-1*}, \beta^*, \eta^* \mid y) = \pi(D^{-1*} \mid y)\, \pi(\beta^* \mid y, D^*)\,
#   \pi(\eta^* \mid y, D^*, \beta^*).
# ```

rng = Xoshiro(2001)
model = MCMCModel(
    blocks = (Dinv = Dinv_conditional,
        β = MetropolisHastings(β_proposal; logkernel = β_logkernel),
        η = η_conditional),
    latents = (b = (state, data, prior) -> RandomEffectsStep(state, data),),
    loglik = (θ, data) -> importance_loglik(rng, θ, data),
    logprior = (θ, prior) -> logpdf(prior.Dinv, θ.Dinv) + logpdf(prior.β, θ.β) + logpdf(prior.η, θ.η),
)
nothing #hide

# The update of the random effects depends on their current value, so they need starting values
# too.

init = (Dinv = Matrix(1.0I(2)), β = zeros(2), η = zeros(2), b = zeros(2, n))
estimate = chibjeliazkov(rng, model, data, prior, init; ndraws = 10_000, burnin = 1_000, lags = 40)

# The paper reports -915.23, with a numerical standard error of approximately 0.1. The numerical
# standard error here is for the posterior ordinate. The standard deviation of the importance
# sampling estimate of the log-likelihood is about 0.01, so it adds very little.
#
# The log ordinates of the three blocks and the point ``\theta^*``, the posterior mean, are

estimate.logordinates, estimate.θstar
