# Method

This page summarizes the estimator in Chib and Jeliazkov (2001) and how the package computes it.

## The marginal likelihood identity

Let ``f(y \mid \theta)`` be the likelihood and ``\pi(\theta)`` the prior density. The marginal
likelihood ``m(y)`` is the normalizing constant of the posterior density, so for any point
``\theta^*``

```math
\ln m(y) = \ln f(y \mid \theta^*) + \ln \pi(\theta^*) - \ln \pi(\theta^* \mid y).
```

The likelihood and the prior can be evaluated at ``\theta^*``, which leaves the posterior ordinate
``\pi(\theta^* \mid y)`` to be estimated.

## One block

Suppose that ``\theta`` is sampled in one block by the Metropolis-Hastings algorithm with proposal
density ``q(\theta, \theta' \mid y)`` and acceptance probability

```math
\alpha(\theta, \theta' \mid y) = \min\left\{1,
\frac{f(y \mid \theta')\, \pi(\theta')}{f(y \mid \theta)\, \pi(\theta)}
\frac{q(\theta', \theta \mid y)}{q(\theta, \theta' \mid y)}\right\}.
```

The algorithm is reversible, so for any ``\theta``

```math
\pi(\theta \mid y)\, \alpha(\theta, \theta^* \mid y)\, q(\theta, \theta^* \mid y) =
\pi(\theta^* \mid y)\, \alpha(\theta^*, \theta \mid y)\, q(\theta^*, \theta \mid y).
```

Integrating both sides over ``\theta`` gives the posterior ordinate as a ratio of two expectations,

```math
\pi(\theta^* \mid y) = \frac{E_1\{\alpha(\theta, \theta^* \mid y)\, q(\theta, \theta^* \mid y)\}}
{E_2\{\alpha(\theta^*, \theta \mid y)\}},
```

where ``E_1`` is over the posterior and ``E_2`` over the proposal ``q(\theta^*, \theta \mid y)``.
The first is estimated by an average over the posterior draws, and the second by an average over
draws from the proposal at ``\theta^*``. Everything needed is already part of the sampler.

The equality above holds for any proposal density ``q``, as long as it is the same one everywhere,
including in ``\alpha``. It does not have to be the one that generated the posterior draws. The
`ordinate` keyword of [`MetropolisHastings`](@ref) gives a separate proposal for the estimate, in
one or more blocks.

## Several blocks and latent data

With the blocks ``\theta_1, \dots, \theta_B`` and latent data ``z``, the posterior ordinate factors as

```math
\pi(\theta^* \mid y) = \prod_{r=1}^B \pi(\theta_r^* \mid y, \theta_{<r}^*).
```

The same argument, applied to the Metropolis-Hastings step for block ``r``, gives

```math
\pi(\theta_r^* \mid y, \theta_{<r}^*) =
\frac{E_1\{\alpha(\theta_r, \theta_r^* \mid y, \theta_{<r}^*, \theta_{>r}, z)\,
           q(\theta_r, \theta_r^* \mid y, \theta_{<r}^*, \theta_{>r}, z)\}}
     {E_2\{\alpha(\theta_r^*, \theta_r \mid y, \theta_{<r}^*, \theta_{>r}, z)\}}.
```

- ``E_1`` is over ``\pi(\theta_r, \theta_{>r}, z \mid y, \theta_{<r}^*)``. The draws come from a
  *reduced run*: the same sampler, but with the blocks before ``r`` held fixed at ``\theta^*``.
- ``E_2`` is over ``\pi(\theta_{>r}, z \mid y, \theta_{\leq r}^*)\, q(\theta_r^*, \theta_r \mid y,
  \theta_{<r}^*, \theta_{>r}, z)``. The draws come from the next reduced run, where block ``r`` is
  fixed too, with an extra draw of ``\theta_r`` from the proposal in each iteration.

If block ``r`` has a Gibbs step, the factor is instead estimated as in Chib (1995), by the average of
the full conditional density at ``\theta_r^*`` over the draws for ``E_1``. This is a special case:
with the full conditional as proposal, every acceptance probability is one.

[`chibjeliazkov`](@ref) therefore makes the following runs, each with `ndraws` draws after `burnin`:

1. A run of the full sampler to choose ``\theta^*``. It is skipped if ``\theta^*`` is given.
2. Run ``r = 1, \dots, B``, with the blocks before ``r`` fixed. It gives the numerator for block
   ``r`` and the denominator for block ``r-1``.
3. Run ``B+1``, with all blocks fixed, which gives the denominator for block ``B``. It is only
   needed if that block has a Metropolis-Hastings step.

!!! note
    The paper uses the draws from the first run both to choose ``\theta^*`` and for the first
    numerator, which requires storing the draws of the latent data. The package makes a separate run
    instead, and stores only the parameter blocks.

## Order of the updates

Each iteration updates the parameter blocks in the order ``\theta_1, \dots, \theta_B``, and then
the latent data. The full conditional of the last block may therefore have the latent data
integrated out, since the two updates are then a joint draw of ``(\theta_B, z)``. The
[Longitudinal model](@ref) is an example.

## Numerical standard error

Let ``h_r^{(g)}`` be the term for draw ``g`` in the numerator for block ``r`` and ``k_r^{(g)}`` the one
in the denominator, with averages ``\hat h_r`` and ``\hat k_r``. The estimated log posterior ordinate
is ``\sum_r (\ln \hat h_r - \ln \hat k_r)``. By the delta method, its error is that of the mean of

```math
u^{(g)} = \sum_{r=1}^B \left(\frac{h_r^{(g)}}{\hat h_r} - \frac{k_r^{(g)}}{\hat k_r}\right),
```

where the second term is left out for blocks with a Gibbs step. The ``u^{(g)}`` are stored as
`errorterms` in the [`ChibJeliazkovEstimate`](@ref). They are autocorrelated, so the numerical standard
error is ``\sqrt{2\pi S_u(0)/G}``, where ``G`` is the number of draws and ``S_u(0)`` the spectral
density of the ``u^{(g)}`` at frequency zero. This is ``\sqrt{a'\, \text{var}(\hat h)\, a}`` in
Section 2.4 of the paper, computed from one series instead of a covariance matrix.

By default, ``2\pi S_u(0)`` comes from an autoregression fitted by Yule-Walker, with the order chosen
by AIC up to ``\lfloor 10 \log_{10} G \rfloor``, as `spectrum0.ar` in the R package coda. An integer
`lags` gives the Newey-West estimator of the paper instead,

```math
2\pi \hat S_u(0) = \gamma_0 + 2 \sum_{s=1}^m \left(1 - \frac{s}{m+1}\right) \gamma_s,
```

where ``\gamma_s`` is the autocovariance at lag ``s`` and ``m`` is `lags`. The paper uses
``m = 40``, and so do the examples. It understates the standard error if the draws are autocorrelated
far beyond lag ``m``.

The standard error measures the variation of the estimate over repeated simulations with
``\theta^*`` fixed.

### Estimates from common random numbers

A difference of log marginal likelihoods for heavily overlapping data, such as
``\ln \hat m(y) - \ln \hat m(y_{1:t})``, can be much more accurate if both runs start from the same
random number state. Their errors are then positively correlated and partly cancel, but their standard
errors no longer add in quadrature. [`pairednse`](@ref) gives the numerical standard error of any
linear combination ``\sum_k c_k \ln \hat m_k`` of such estimates. The combination is formed draw by
draw, ``\sum_k c_k u_k^{(g)}``, and its standard error is that of the mean of this one series.

How much there is to gain depends on the proposal, since the two chains have to accept nearly the same
moves. The table has the standard deviation of ``\ln \hat m(y) - \ln \hat m(y_{\text{train}})`` over 150
repetitions with 2000 draws, for the data in [Logit regression](@ref) with the last observations left
out. All estimates are evaluated at the posterior mode for the full data.

| Proposal | Random numbers | 1 left out | 10 left out | 50 left out |
|:--|:--|--:|--:|--:|
| Random walk | common | 0.36 | 0.36 | 0.45 |
| Tailored to the full data in both runs | common | 0.0074 | 0.028 | 0.34 |
| Tailored to the training data in both runs | common | 0.0076 | 0.024 | 0.11 |
| Tailored to the data of each run | common | 0.0015 | 0.0031 | 0.0097 |
| Tailored to the data of each run | independent | 0.026 | 0.026 | 0.024 |

A proposal that is tailored to the data of each run is by far the best. A proposal tailored to the full
data is too narrow for the training data, which have a wider posterior. For the random walk, the two
chains drift apart as soon as one of them accepts a move that the other rejects.

## When the sampler does not mix

The estimator assumes that the sampler explores the whole posterior. If the posterior has several
modes and the sampler visits only some of them, the marginal likelihood is underestimated, and the
numerical standard error gives no warning.

## References

- Chib, S. (1995). Marginal Likelihood from the Gibbs Output. *Journal of the American Statistical
  Association*, 90(432), 1313-1321.
- Chib, S. and Jeliazkov, I. (2001). Marginal Likelihood From the Metropolis-Hastings Output.
  *Journal of the American Statistical Association*, 96(453), 270-281.
