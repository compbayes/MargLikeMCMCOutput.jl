# Numerical standard errors and inefficiency factors for autocorrelated draws.

"""
    inefficiency(x; lags = nothing)

The inefficiency factor `1 + 2∑ₗ ρ(l)` of the draws `x` of a scalar, where `ρ(l)` is the
autocorrelation at lag `l`. It is the variance of the mean of `x` relative to that of the mean of
as many independent draws. See [`chibjeliazkov`](@ref) for `lags`.
"""
inefficiency(x; lags = nothing) = spectrum0(x, lags) / longrunvariance(x, 0)

# The standard error of the mean of the autocorrelated series x.
meannse(x, lags) = sqrt(spectrum0(x, lags) / length(x))

# 2πS(0), the spectral density of x at frequency zero: from an autoregression for
# `lags = nothing`, or by Newey-West with `lags` lags.
spectrum0(x, ::Nothing) = arspectrum0(x)
spectrum0(x, lags::Integer) = longrunvariance(x, lags)

# Autocovariance of x at lag s.
function autocovariance(x, s)
    e = x .- mean(x)
    return dot(e[1+s:end], e[1:end-s]) / length(x)
end

# Newey-West estimate of 2πS(0), with Bartlett weights and `lags` lags (paper, Section 2.4).
longrunvariance(x, lags) = autocovariance(x, 0) +
    2 * sum((1 - s / (lags + 1)) * autocovariance(x, s) for s in 1:lags; init = 0.0)

# 2πS(0) from an autoregression fitted by Yule-Walker with the order chosen by AIC up to
# ⌊10 log₁₀ n⌋, as `spectrum0.ar` in the R package coda (and as in MargLikeGibbsOutput):
# σ²/(1 − ∑ᵢ φᵢ)², where σ² is the innovation variance. The Levinson-Durbin recursion gives the
# fits of all orders from the autocovariances.
function arspectrum0(x)
    n = length(x)
    maxorder = min(n - 1, floor(Int, 10 * log10(n)))
    γ = [autocovariance(x, s) for s in 0:maxorder]
    γ[1] > 0 || return 0.0
    φ = zeros(0)
    v = γ[1]
    best = (aic = n * log(v), φ = φ, v = v)
    for k in 1:maxorder
        κ = (γ[k+1] - sum(φ[i] * γ[k+1-i] for i in 1:k-1; init = 0.0)) / v
        φ = [φ .- κ .* reverse(φ); κ]
        v *= 1 - κ^2
        v > 0 || break
        aic = n * log(v) + 2k
        aic < best.aic && (best = (; aic, φ, v))
    end
    order = length(best.φ)
    σ² = best.v * n / (n - (order + 1))
    return σ² / (1 - sum(best.φ; init = 0.0))^2
end
