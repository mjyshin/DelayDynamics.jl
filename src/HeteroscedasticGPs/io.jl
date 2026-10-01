## GP I/O — top-level router ##
#
# `save_gp` methods live next to each concrete type (single/io.jl for SO,
# multi/io.jl for MO); this file holds only the single `load_gp` dispatcher,
# which reads the `kind` tag written by whichever `save_gp` produced the file
# and routes to the matching reconstruction path.

"""
    load_gp(path::AbstractString) -> GaussianProcess

Inverse of `save_gp`. Reconstructs any GP type from a JLD2 file.
"""
function load_gp(path::AbstractString)
    return JLD2.jldopen(path, "r") do f
        format = f["format"]
        format == _GP_FORMAT_VERSION || throw(
            ArgumentError(
            "Unsupported GP serialization format $format (expected $_GP_FORMAT_VERSION)"
        )
        )
        kind = f["kind"]
        T = f["T"]
        P = f["P"]

        if kind === :homoscedastic
            θ = f["θ"]
            X = f["X"]
            y = f["y"]
            lml = f["lml"]
            k = f["kernel"]
            ρ = build_post(k, θ, ColVecs(X), y, 0)
            return SOHomoscedasticGP{T, P}(ρ, θ, T(lml), k, X, y)

        elseif kind === :improved_mlhgp
            θ_t = f["θ_signal"]
            X_t = f["X_signal"]
            y_t = f["y_signal"]
            lml_t = f["lml_signal"]
            k_t = f["kernel_signal"]
            θ_n = f["θ_noise"]
            X_n = f["X_noise"]
            y_n = f["y_noise"]
            lml_n = f["lml_noise"]
            k_n = f["kernel_noise"]
            v = f["v"]
            ρ_t = build_het_post(k_t, θ_t, ColVecs(X_t), y_t, 0)
            signal = SOHomoscedasticGP{T, P}(ρ_t, θ_t, T(lml_t), k_t, X_t, y_t)
            ρ_n = build_post(k_n, θ_n, ColVecs(X_n), y_n, 0)
            noise = SOHomoscedasticGP{T, P}(ρ_n, θ_n, T(lml_n), k_n, X_n, y_n)
            return SOImprovedMLHGP(signal, noise, v)

        elseif kind === :mlhgp
            θ_t = f["θ_signal"]
            X_t = f["X_signal"]
            y_t = f["y_signal"]
            lml_t = f["lml_signal"]
            k_t = f["kernel_signal"]
            θ_n = f["θ_noise"]
            X_n = f["X_noise"]
            y_n = f["y_noise"]
            lml_n = f["lml_noise"]
            k_n = f["kernel_noise"]
            ρ_t = build_het_post(k_t, θ_t, ColVecs(X_t), y_t, 0)
            signal = SOHomoscedasticGP{T, P}(ρ_t, θ_t, T(lml_t), k_t, X_t, y_t)
            ρ_n = build_post(k_n, θ_n, ColVecs(X_n), y_n, 0)
            noise = SOHomoscedasticGP{T, P}(ρ_n, θ_n, T(lml_n), k_n, X_n, y_n)
            return SOMLHGP(signal, noise)

        elseif kind === :indep_homoscedastic || kind === :indep_improved_mlhgp ||
               kind === :indep_mlhgp
            return _load_independent_mo(kind, T, P, f["D"], f)

        elseif kind === :residual_pca_improved_mlhgp
            return _load_residual_pca_mo(T, P, f)

        elseif kind === :residual_pca_mlhgp
            return _load_residual_pca_mlhgp_mo(T, P, f)

        elseif kind === :dual_pca_improved_mlhgp
            return _load_dual_pca_imlhgp_mo(T, P, f)

        elseif kind === :dual_pca_mlhgp
            return _load_dual_pca_mlhgp_mo(T, P, f)

        elseif kind === :residual_pca_homoscedastic
            return _load_residual_pca_hom_mo(T, P, f)

        elseif kind === :dual_pca_homoscedastic
            return _load_dual_pca_hom_mo(T, P, f)

        elseif kind === :residual_copula
            return _load_residual_copula_mo(T, P, f)

        elseif kind === :residual_pca
            return _load_residual_pca_gp(T, P, f)

        else
            throw(ArgumentError("Unknown GP kind: $kind"))
        end
    end
end
