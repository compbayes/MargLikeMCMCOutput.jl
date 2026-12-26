# # Longitudinal model
#
# This example replicates Section 3.2 of Chib and Jeliazkov (2001): a Gaussian mixed-effects model
# for repeated CD4 counts. The same marginal likelihood is estimated in two ways. The first
# sampler has three Gibbs blocks and latent random effects, and the second a single
# Metropolis-Hastings block with the random effects and ``\beta`` integrated out.

using MargLikeMCMCOutput, DelimitedFiles, Distributions, ForwardDiff, LinearAlgebra, Optim, Random

# ## Data
#
# The data are from a clinical trial of the drugs didanosine (ddI) and zalcitabine (ddC) in 467
# patients with HIV (Goldman et al., 1996), as distributed in the R package JM. The response is
# the square root of the CD4 count, measured at up to five times: 0, 2, 6, 12 and 18 months after
# study entry. The columns in the file are the patient, the time, the response, an indicator for
# ddI and an indicator for AIDS at baseline.

cd4 = readdlm(joinpath(pkgdir(MargLikeMCMCOutput), "examples", "data", "cd4.csv"), ',', Float64; header = true)[1]
patients = [cd4[cd4[:, 1] .== i, :] for i in unique(cd4[:, 1])]
length(patients), size(cd4, 1)

# The model for the ``n_i`` measurements of patient ``i`` is
#
# ```math
# y_i = X_i \beta + W_i b_i + \varepsilon_i, \qquad \varepsilon_i \sim N(0, \sigma^2 I_{n_i}),
# \qquad b_i \sim N(0, D),
# ```
#
# where the rows of ``W_i`` are ``(1, t_{ij})`` and ``X_i = (W_i, d_i W_i, a_i W_i)``, with ``d_i``
# the indicator for ddI and ``a_i`` the one for AIDS.
#
# Patients with the same measurement times and indicators have the same ``X_i`` and ``W_i``. They
# are collected in a group, with one patient in each column of ``Y``.

design(patient) = patient[:, [2, 4, 5]]
data = map(unique(design.(patients))) do group
    times, d, a = eachcol(group)
    W = [ones(length(times)) times]
    (; W, X = [W d .* W a .* W], Y = stack(p[:, 3] for p in patients if design(p) == group))
end
length(data)

# ## Prior
#
# The prior is ``\beta \sim N(\beta_0, B_0)``, ``D^{-1} \sim W(\rho_0, R_0/\rho_0)`` and
# ``\sigma^2 \sim IG(\nu_0/2, \delta_0/2)``, with ``\beta_0 = (10, 0, 0, 0, -3, 0)'``,
# ``\rho_0 = 24``, ``R_0 = \text{diag}(0.25, 16)``, ``\nu_0 = 6`` and ``\delta_0 = 400``.
#
# !!! warning "The prior in the paper"
#     The paper prints ``B_0 = \text{diag}(2^2, 1^2, 0.1^2, 1^2, 1^2, 1^2)``. With that prior, both
#     samplers give a log marginal likelihood of ``-3578.13``, and not the ``-3577.57`` in Table 2.
#     The difference is far larger than the numerical standard errors. With the second and third
#     variances swapped, so that the small variance is on the time trend, both samplers agree with
#     Table 2. We therefore believe that the printed ``B_0`` has a typo, and use the swapped one.
#     The last section has the result for the printed prior.

make_prior(sd) = (
    β = MvNormal([10.0, 0, 0, 0, -3, 0], Diagonal(sd .^ 2)),
    Dinv = Wishart(24, Matrix(Diagonal([0.25, 16.0])) / 24),
    σ² = InverseGamma(6 / 2, 400 / 2),
)
prior = make_prior([2.0, 0.1, 1, 1, 1, 1])
nothing #hide

# ## Multiple blocks
#
# With the random effects integrated out, ``y_i \sim N(X_i\beta, \Omega_i)`` where
# ``\Omega_i = \sigma^2 I + W_i D W_i'``, and the full conditional of ``\beta`` is normal.

Ω(g, Dinv, σ²) = Symmetric(σ² * I + g.W * inv(Dinv) * g.W')

function β_posterior(Dinv, σ², data, prior)
    precision = invcov(prior.β)
    shift = precision * mean(prior.β)
    for g in data
        ΩinvX = Ω(g, Dinv, σ²) \ g.X
        precision += size(g.Y, 2) * g.X' * ΩinvX
        shift += ΩinvX' * vec(sum(g.Y; dims = 2))
    end
    B = inv(Symmetric(precision))
    return MvNormal(B * shift, B)
end
β_conditional(state, data, prior) = β_posterior(state.Dinv, state.σ², data, prior)
nothing #hide

# The random effects are independent and normal given everything else. They are stored as one
# matrix for each group, and the object returned by their full conditional only needs a `rand`.

struct RandomEffects{T}
    groups::Vector{T}    # the means, with one column per patient, and the covariance matrix V
end
Base.rand(rng::AbstractRNG, d::RandomEffects) =
    [g.means + cholesky(g.V).L * randn(rng, size(g.means)) for g in d.groups]

function b_conditional(state, data, prior)
    return RandomEffects(map(data) do g
        V = inv(Symmetric(state.Dinv + g.W'g.W / state.σ²))
        (; means = V * g.W' * (g.Y .- g.X * state.β) / state.σ², V)
    end)
end

function Dinv_conditional(state, data, prior)
    ρ₀, S₀ = params(prior.Dinv)
    n = sum(size(b, 2) for b in state.b)
    return Wishart(ρ₀ + n, Matrix(Symmetric(inv(inv(S₀) + sum(b * b' for b in state.b)))))
end

function σ²_conditional(state, data, prior)
    a, b = params(prior.σ²)
    ssr = sum(sum(abs2, g.Y .- g.X * state.β - g.W * bᵢ) for (g, bᵢ) in zip(data, state.b))
    return InverseGamma(a + sum(length(g.Y) for g in data) / 2, b + ssr / 2)
end
nothing #hide

# The posterior ordinate is decomposed as in the paper,
#
# ```math
# \pi(D^{-1*}, \sigma^{2*}, \beta^* \mid y) = \pi(D^{-1*} \mid y)\, \pi(\sigma^{2*} \mid y, D^*)\,
#   \pi(\beta^* \mid y, D^*, \sigma^{2*}),
# ```
#
# so the blocks are given in that order. The full conditional of ``\beta`` has the random effects
# integrated out. This is allowed since the latent variables are updated right after the last
# block, which makes the two updates a joint draw of ``(\beta, b)``.

normal_loglik(β, Dinv, σ², data) = sum(sum(logpdf(MvNormal(g.X * β, Ω(g, Dinv, σ²)), g.Y)) for g in data)

multiple = MCMCModel(
    blocks = (Dinv = Dinv_conditional, σ² = σ²_conditional, β = β_conditional),
    latents = (b = b_conditional,),
    loglik = (θ, data) -> normal_loglik(θ.β, θ.Dinv, θ.σ², data),
    logprior = (θ, prior) -> logpdf(prior.Dinv, θ.Dinv) + logpdf(prior.σ², θ.σ²) + logpdf(prior.β, θ.β),
)
init = (Dinv = mean(prior.Dinv), σ² = 4.0, β = mean(prior.β))
nothing #hide

# ## Single block
#
# The density of the data with ``\beta`` integrated out as well follows from the basic marginal
# likelihood identity,
#
# ```math
# f(y \mid D, \sigma^2) = \frac{\phi(\hat\beta \mid \beta_0, B_0) \prod_i \phi(y_i \mid X_i \hat\beta, \Omega_i)}
#   {\phi(\hat\beta \mid \hat\beta, B_n)},
# ```
#
# where ``\hat\beta`` and ``B_n`` are the mean and covariance matrix of the full conditional of
# ``\beta``. The four parameters in ``\psi = (D^{-1}_{11}, D^{-1}_{12}, D^{-1}_{22}, \sigma^2)`` are
# sampled in one block. The prior density is zero outside the support, where ``D^{-1}`` is not
# positive definite or ``\sigma^2`` is negative.

unpack(ψ) = ([ψ[1] ψ[2]; ψ[2] ψ[3]], ψ[4])
insupport(ψ) = ((Dinv, σ²) = unpack(ψ); isposdef(Dinv) && σ² > 0)

function collapsed_loglik(ψ, data, prior)
    insupport(ψ) || return -Inf
    Dinv, σ² = unpack(ψ)
    posterior = β_posterior(Dinv, σ², data, prior)
    β̂ = mean(posterior)
    return normal_loglik(β̂, Dinv, σ², data) + logpdf(prior.β, β̂) - logpdf(posterior, β̂)
end

function collapsed_logprior(ψ, prior)
    insupport(ψ) || return -Inf
    Dinv, σ² = unpack(ψ)
    return logpdf(prior.Dinv, Dinv) + logpdf(prior.σ², σ²)
end
nothing #hide

# The proposal is tailored: a multivariate ``t`` centered at the posterior mode, with the inverse
# of the negative Hessian there as scale matrix. The paper does not give its degrees of freedom
# for this example. We use 15, as in the paper's Section 3.3. The likelihood depends on the prior,
# since ``\beta`` is integrated out, so the model is built for a given prior.

function single_block(data, prior)
    logposterior(ψ) = collapsed_loglik(ψ, data, prior) + collapsed_logprior(ψ, prior)
    mode = Optim.minimizer(optimize(ψ -> -logposterior(ψ), [0.25, 0.0, 16.0, 4.0], NelderMead()))
    V = inv(Symmetric(-ForwardDiff.hessian(logposterior, mode)))
    proposal = MvTDist(15, mode, Matrix(V))
    model = MCMCModel(
        blocks = (ψ = MetropolisHastings((state, data, prior) -> proposal),),
        loglik = (θ, data) -> collapsed_loglik(θ.ψ, data, prior),
        logprior = (θ, prior) -> collapsed_logprior(θ.ψ, prior),
    )
    return model, (ψ = mode,)
end
single, single_init = single_block(data, prior)
nothing #hide

# ## Marginal likelihoods
#
# The numbers to the right are from Table 2 in the paper, with numerical standard errors in
# parentheses. As in the paper, the numerical standard errors use 40 lags.

table2 = [
    5_000 => ((-3577.551, 0.028), (-3577.578, 0.009)),
    10_000 => ((-3577.565, 0.020), (-3577.566, 0.006)),
    20_000 => ((-3577.575, 0.014), (-3577.574, 0.006)),
]
show_estimate(m, nse) = string(round(m; digits = 3), " (", round(nse; digits = 3), ")")

rng = Xoshiro(2001)
results = map(table2) do (ndraws, paper)
    estimates = (chibjeliazkov(rng, multiple, data, prior, init; ndraws, lags = 40),
        chibjeliazkov(rng, single, data, prior, single_init; ndraws, lags = 40))
    for (scheme, e, p) in zip(("multiple", "single  "), estimates, paper)
        println(scheme, "  M = J = ", rpad(ndraws, 6), "  ", show_estimate(e.logmarglik, e.nse),
            "   paper: ", show_estimate(p...))
    end
    estimates
end
nothing #hide

# ## Inefficiency factors
#
# The scheme with the smaller numerical standard error is also the one that is more efficient for
# simulating the parameters, as in Figure 2 of the paper. The inefficiency factors for
# ``D_{11}``, ``D_{12}``, ``D_{22}`` and ``\sigma^2`` are

parameters(Dinv, σ²) = (D = inv(Dinv); [D[1, 1], D[1, 2], D[2, 2], σ²])
factors(draws) = [round(inefficiency(x); digits = 1) for x in eachrow(stack(draws))]

multiple_draws = mcmc(rng, multiple, data, prior, init; ndraws = 10_000, burnin = 1_000)
single_draws = mcmc(rng, single, data, prior, single_init; ndraws = 10_000, burnin = 1_000)
(multiple = factors([parameters(θ.Dinv, θ.σ²) for θ in multiple_draws]),
    single = factors([parameters(unpack(θ.ψ)...) for θ in single_draws]))

# ## The prior as printed
#
# With ``B_0`` as printed in the paper, the estimate is more than half a unit lower than in Table 2.

printed = make_prior([2.0, 1, 0.1, 1, 1, 1])
chibjeliazkov(rng, single_block(data, printed)[1], data, printed, single_init; ndraws = 5_000, lags = 40)
