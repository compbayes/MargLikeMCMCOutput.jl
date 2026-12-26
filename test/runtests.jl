using MargLikeMCMCOutput
using Distributions, LinearAlgebra, Random, Statistics, Test
using Distributions: gamma

# The examples define functions with the same names, so each has a module of its own
module Logit
    include(joinpath(@__DIR__, "..", "examples", "logit.jl"))
end
module Epilepsy
    include(joinpath(@__DIR__, "..", "examples", "epilepsy.jl"))
end

@testset "MargLikeMCMCOutput" begin

    @testset "one block" begin
        # yᵢ ~ N(μ, 1) with μ ~ N(0, 1/κ)
        rng = Xoshiro(1)
        y, κ = randn(rng, 20) .+ 1, 0.5
        exact = logpdf(MvNormal(zeros(20), I + fill(1 / κ, 20, 20)), y)
        loglik(θ, y) = sum(logpdf.(Normal(θ.μ, 1), y))
        logprior(θ, κ) = logpdf(Normal(0, 1 / sqrt(κ)), θ.μ)
        posterior(state, y, κ) = Normal(sum(y) / (length(y) + κ), 1 / sqrt(length(y) + κ))
        estimate(update; kwargs...) = chibjeliazkov(rng, MCMCModel(; blocks = (μ = update,), loglik, logprior),
            y, κ, (μ = 0.0,); kwargs...)

        # The ordinate is exact for a Gibbs step, and for the posterior as proposal
        for update in (posterior, MetropolisHastings(posterior))
            e = estimate(update; ndraws = 100, burnin = 10)
            @test e.logmarglik ≈ exact
            @test e.nse < 1e-10
        end
        # Random walk, independence, and an asymmetric proposal that depends on the current value
        for proposal in ((s, y, κ) -> Normal(s.μ, 0.5), (s, y, κ) -> Normal(mean(y), 0.4),
                (s, y, κ) -> Normal(0.5 * s.μ + 0.5, 0.3 + 0.1 * abs(s.μ)))
            e = estimate(MetropolisHastings(proposal))
            @test 0 < e.nse < 0.05
            @test abs(e.logmarglik - exact) < 4 * e.nse
        end

        # Sampling with a poor proposal and estimating with another
        randomwalk = (s, y, κ) -> Normal(s.μ, 0.1)
        independence = (s, y, κ) -> Normal(mean(y), 0.4)
        separate = estimate(MetropolisHastings(randomwalk; ordinate = independence))
        @test abs(separate.logmarglik - exact) < 4 * separate.nse
        @test separate.nse < estimate(MetropolisHastings(randomwalk)).nse

        # Existing draws, here independent draws from the posterior. The proposal is not used.
        draws = [(μ = rand(rng, posterior(nothing, y, κ)),) for _ in 1:10_000]
        unused(s, y, κ) = error("the sampling proposal should not be used")
        model(update) = MCMCModel(; blocks = (μ = update,), loglik, logprior)
        for ordinate in (randomwalk, independence), θstar in (posteriormean, posteriormode, (μ = 1.0,))
            e = chibjeliazkov(rng, model(MetropolisHastings(unused; ordinate)), y, κ, draws; θstar)
            @test 0 < e.nse < 0.05
            @test abs(e.logmarglik - exact) < 4 * e.nse
        end
        @test chibjeliazkov(rng, model(posterior), y, κ, draws).logmarglik ≈ exact
        @test chibjeliazkov(model(MetropolisHastings(independence)), y, κ, draws) isa ChibJeliazkovEstimate
    end

    @testset "proposals outside the support" begin
        # yᵢ ~ Expon(rate λ) with λ ~ Gamma(a, rate b), and a normal proposal
        rng = Xoshiro(2)
        y, a, b = rand(rng, Exponential(2), 5), 2.0, 1.0
        exact = a * log(b) - log(gamma(a)) + log(gamma(a + 5)) - (a + 5) * log(b + sum(y))
        model = MCMCModel(
            blocks = (λ = MetropolisHastings((s, y, prior) -> Normal(s.λ, 0.5)),),
            loglik = (θ, y) -> θ.λ > 0 ? length(y) * log(θ.λ) - θ.λ * sum(y) : -Inf,
            logprior = (θ, prior) -> logpdf(Gamma(a, 1 / b), θ.λ),
        )
        e = chibjeliazkov(rng, model, y, nothing, (λ = 1.0,); ndraws = 50_000)
        @test abs(e.logmarglik - exact) < 4 * e.nse
    end

    @testset "three blocks: conjugate regression" begin
        # y ~ N(x₁β₁ + x₂β₂, σ²I) with βⱼ|σ² ~ N(0, σ²/κ) and σ² ~ IG(a, b)
        rng = Xoshiro(3)
        n = 30
        x₁, x₂ = randn(rng, n), randn(rng, n)
        data = (; x₁, x₂, y = x₁ - 0.5x₂ + randn(rng, n))
        prior = (κ = 2.0, a = 3.0, b = 2.0)
        β_conditional(x, residual, σ², κ) = Normal(dot(x, residual) / (dot(x, x) + κ), sqrt(σ² / (dot(x, x) + κ)))
        residuals(θ, data) = data.y - data.x₁ * θ.β₁ - data.x₂ * θ.β₂
        gibbs = (
            β₁ = (s, data, prior) -> β_conditional(data.x₁, data.y - data.x₂ * s.β₂, s.σ², prior.κ),
            β₂ = (s, data, prior) -> β_conditional(data.x₂, data.y - data.x₁ * s.β₁, s.σ², prior.κ),
            σ² = (s, data, prior) -> InverseGamma(prior.a + (n + 2) / 2,
                prior.b + (sum(abs2, residuals(s, data)) + prior.κ * (s.β₁^2 + s.β₂^2)) / 2),
        )
        mh = (
            β₁ = MetropolisHastings((s, data, prior) -> Normal(s.β₁, 0.3)),
            β₂ = MetropolisHastings((s, data, prior) -> Normal(s.β₂, 0.3)),
            σ² = MetropolisHastings((s, data, prior) -> LogNormal(log(s.σ²), 0.4)),
        )
        loglik(θ, data) = logpdf(MvNormal(zeros(n), θ.σ² * I), residuals(θ, data))
        logprior(θ, prior) = sum(logpdf.(Normal(0, sqrt(θ.σ² / prior.κ)), (θ.β₁, θ.β₂))) +
            logpdf(InverseGamma(prior.a, prior.b), θ.σ²)
        X = [x₁ x₂]
        exact = logpdf(MvTDist(2prior.a, zeros(n), Matrix(prior.b / prior.a * (I + X * X' / prior.κ))), data.y)
        init = (β₁ = 0.0, β₂ = 0.0, σ² = 1.0)

        # Every combination of Gibbs and Metropolis-Hastings steps
        for steps in Iterators.product((gibbs, mh), (gibbs, mh), (gibbs, mh))
            blocks = (β₁ = steps[1].β₁, β₂ = steps[2].β₂, σ² = steps[3].σ²)
            e = chibjeliazkov(rng, MCMCModel(; blocks, loglik, logprior), data, prior, init)
            @test 0 < e.nse < 0.1
            @test abs(e.logmarglik - exact) < 4 * e.nse
            @test sum(e.logordinates) ≈ e.loglik + e.logprior - e.logmarglik
        end

        # Separate proposals for sampling and estimation in every block
        separate = map(mh, (β₁ = 0.5, β₂ = 0.5, σ² = 0.8)) do step, scale
            center(s) = step === mh.β₁ ? s.β₁ : s.β₂
            ordinate = step === mh.σ² ? (s, data, prior) -> LogNormal(log(s.σ²), scale) :
                (s, data, prior) -> Normal(center(s), scale)
            MetropolisHastings(step.proposal; ordinate)
        end
        model = MCMCModel(; blocks = separate, loglik, logprior)
        e = chibjeliazkov(rng, model, data, prior, init)
        @test abs(e.logmarglik - exact) < 4 * e.nse
        # Existing draws are not enough with several blocks
        @test_throws ArgumentError chibjeliazkov(rng, model, data, prior, [init, init])

        # The identity holds at any point, given as a function of the draws or directly
        model = MCMCModel(; blocks = mh, loglik, logprior)
        θstar = (β₁ = 0.8, β₂ = -0.3, σ² = 1.2)
        for point in (posteriormode, θstar)
            e = chibjeliazkov(rng, model, data, prior, init; θstar = point)
            @test abs(e.logmarglik - exact) < 4 * e.nse
        end
        @test chibjeliazkov(rng, model, data, prior, init; θstar, ndraws = 100).θstar == θstar

        # The NSE is the standard deviation over repeated simulations
        estimates = [chibjeliazkov(Xoshiro(s), model, data, prior, init; θstar, ndraws = 2000, burnin = 200)
                     for s in 1:200]
        @test mean(e.nse for e in estimates) ≈ std(e.logmarglik for e in estimates) rtol = 0.2
    end

    @testset "latent data" begin
        # yᵢ ~ N(zᵢ, 1), zᵢ ~ N(μ, ω), μ ~ N(0, 4) and ω ~ IG(3, 3), with ω integrated numerically
        rng = Xoshiro(4)
        n = 15
        y = 1 .+ 1.5 * randn(rng, n)
        logm(ω) = logpdf(MvNormal(zeros(n), Symmetric((1 + ω) * I + fill(4.0, n, n))), y)
        grid = 0.005:0.01:200
        exact = log(sum(exp(logm(ω) + logpdf(InverseGamma(3, 3), ω)) for ω in grid) * 0.01)

        logkernel(s, y, prior) = s.ω > 0 ? sum(logpdf.(Normal(s.μ, sqrt(s.ω)), s.z)) +
            logpdf(Normal(0, 2), s.μ) + logpdf(InverseGamma(3, 3), s.ω) : -Inf
        z_conditional(s, y, prior) = MvNormal((y * s.ω .+ s.μ) / (1 + s.ω), s.ω / (1 + s.ω) * I)
        z_step = MetropolisHastings((s, y, prior) -> MvNormal(s.z, 0.1 * I);
            logkernel = (s, y, prior) -> logkernel(s, y, prior) + sum(logpdf.(Normal.(s.z, 1), y)))
        μ_step = MetropolisHastings((s, y, prior) -> Normal(s.μ, 0.8); logkernel)
        ω_step = MetropolisHastings((s, y, prior) -> Normal(s.ω, 1.0); logkernel)
        loglik(θ, y) = sum(logpdf.(Normal(θ.μ, sqrt(1 + θ.ω)), y))
        logprior(θ, prior) = logpdf(Normal(0, 2), θ.μ) + logpdf(InverseGamma(3, 3), θ.ω)

        for z in (z_conditional, z_step)
            model = MCMCModel(; blocks = (μ = μ_step, ω = ω_step), latents = (; z), loglik, logprior)
            e = chibjeliazkov(rng, model, y, nothing, (μ = 0.0, ω = 1.0, z = copy(y)); ndraws = 50_000)
            @test 0 < e.nse < 0.1
            @test abs(e.logmarglik - exact) < 4 * e.nse
        end
        # A separate proposal for estimation, tailored to the full conditional given the latent data
        μ_tailored(s, y, prior) = Normal(sum(s.z) / (n + s.ω / 4), 1.2 * sqrt(s.ω / (n + s.ω / 4)))
        separate = MetropolisHastings(μ_step.proposal; ordinate = μ_tailored, logkernel)
        model = MCMCModel(; blocks = (μ = separate, ω = ω_step), latents = (z = z_conditional,), loglik, logprior)
        e = chibjeliazkov(rng, model, y, nothing, (μ = 0.0, ω = 1.0); ndraws = 50_000)
        @test abs(e.logmarglik - exact) < 4 * e.nse
        # Existing draws are not enough with latent data
        latent = MCMCModel(; blocks = (μ = μ_step,), latents = (z = z_conditional,), loglik, logprior)
        @test_throws ArgumentError chibjeliazkov(rng, latent, y, nothing, [(μ = 0.0,)])
        # The default kernel is wrong with latent data
        @test_throws ArgumentError MCMCModel(; blocks = (μ = MetropolisHastings(μ_step.proposal), ω = ω_step),
            latents = (z = z_conditional,), loglik, logprior)
    end

    @testset "pairednse: estimates from common random numbers" begin
        # yᵢ ~ N(μ, 1) with μ ~ N(0, 1/κ), and a proposal tailored to the data of each run
        y, κ = randn(Xoshiro(5), 20) .+ 1, 0.5
        training = y[1:19]
        logm(y) = logpdf(MvNormal(zeros(length(y)), I + fill(1 / κ, length(y), length(y))), y)
        tailored(state, y, κ) = sum(y) / (length(y) + κ) + 1 / sqrt(length(y) + κ) * TDist(5)
        model = MCMCModel(
            blocks = (μ = MetropolisHastings(tailored),),
            loglik = (θ, y) -> sum(logpdf.(Normal(θ.μ, 1), y)),
            logprior = (θ, κ) -> logpdf(Normal(0, 1 / sqrt(κ)), θ.μ),
        )
        θstar = (μ = mean(y),)
        estimate(seed, y; ndraws = 500, kwargs...) =
            chibjeliazkov(Xoshiro(seed), model, y, κ, θstar; ndraws, burnin = 100, θstar, kwargs...)

        full, train = estimate(1, y), estimate(1, training)
        @test pairednse([1], [full]) ≈ full.nse
        @test isnothing(full.lags)

        # The paired NSE matches the spread of the differences, and is well below the NSE that the same
        # estimates would have from independent runs
        pairs = [[estimate(s, y), estimate(s, training)] for s in 1:300]
        differences = [f.logmarglik - t.logmarglik for (f, t) in pairs]
        paired = sqrt(mean(pairednse([1, -1], p)^2 for p in pairs))
        independent = sqrt(mean(f.nse^2 + t.nse^2 for (f, t) in pairs))
        @test paired ≈ std(differences) rtol = 0.2
        @test paired < 0.5 * independent
        @test abs(mean(differences) - (logm(y) - logm(training))) < 4 * std(differences) / sqrt(300)

        @test_throws ArgumentError pairednse([1], [full, train])
        @test_throws ArgumentError pairednse([1, -1], [full, estimate(1, training; ndraws = 400)])
        @test_throws ArgumentError pairednse([1, -1], [full, estimate(1, training; lags = 20)])
        @test pairednse([1], [estimate(1, y; lags = 20)]) ≈ estimate(1, y; lags = 20).nse
    end

    @testset "spectral density at frequency zero" begin
        rng = Xoshiro(7)
        iid = randn(rng, 100_000)
        @test inefficiency(iid) ≈ 1 atol = 0.05
        @test inefficiency(iid; lags = 10) ≈ 1 atol = 0.05
        # AR(1) with φ = 0.9: the inefficiency factor is (1 + φ)/(1 − φ) = 19
        ar1 = zeros(100_000)
        for t in 2:length(ar1)
            ar1[t] = 0.9 * ar1[t-1] + randn(rng)
        end
        @test inefficiency(ar1) ≈ 19 rtol = 0.15
        @test MargLikeMCMCOutput.arspectrum0(fill(2.0, 10)) == 0
    end

    @testset "logit regression of Chib and Jeliazkov (2001), Table 1" begin
        for ((_, paper), estimates) in zip(Logit.table1, Logit.results), (e, (logmarglik, nse)) in zip(estimates, paper)
            @test abs(e.logmarglik - logmarglik) < 4 * hypot(e.nse, nse)
        end
        @test all(randomwalk.nse > 5 * tailored.nse for (tailored, randomwalk) in Logit.results)
    end

    @testset "Poisson random effects model of Chib and Jeliazkov (2001), Section 3.3" begin
        estimate = Epilepsy.estimate
        @test 0 < estimate.nse < 0.15
        @test abs(estimate.logmarglik - (-915.23)) < 4 * hypot(estimate.nse, 0.1)
    end
end
