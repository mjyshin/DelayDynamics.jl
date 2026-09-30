# HeteroscedasticGPs

Gaussian processes with input-dependent (heteroscedastic) noise. For multi-output GPs,
also models noise and signal correlation across outputs, via residual/dual PCA or via a
copula over the noise ([`ResidualCopulaGP`](@ref)). See
[Correlated Heteroscedastic Noise for Multi-Output GPs](@ref) for the PCA derivation.

```@autodocs
Modules = [DelayDynamics.HeteroscedasticGPs]
```
