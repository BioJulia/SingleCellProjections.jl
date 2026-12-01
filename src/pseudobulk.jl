"""
    SCP.pseudobulk(data, obs_covariate1, obs_covariates...; lambda=0, kwargs...) -> Job

Aggregate single-cell data into pseudobulk by grouping observations according to the
specified covariates. Returns a `DataMatrix` where each column is a pseudobulk sample.

Each value is the regularized mean `(s + lambda*m)/(n + lambda)`, where `s` is the sum over the
`n` observations in the group and `m` is the mean over all observations. `lambda=0` gives plain
means. Groups without observations get `m`. With `new_var_covariates`, each variable is split by
these covariates, and `m` is the mean over the observations with the same values for them.

Since `m` is computed from `data`, centering `data` beforehand only shifts each variable of the
result by a constant. To regress out observation-level covariates (e.g. `"fraction_mt"`), use
[`normalize_matrix`](@ref) before `pseudobulk`.

(TODO: Add example.)

See also [`population_matrix`](@ref).
"""
function pseudobulk(data, obs_covariate1, obs_covariates...; kwargs...)
	check_kwargs(kwargs, :new_var_covariates, :delim, :var_id_colname, :obs_id_colname, :lambda)
	create_job(Preprocess(Impl.pseudobulk), data, obs_covariate1, obs_covariates...; kwargs...)
end


"""
    SCP.population_matrix(obs, obs_covariate1, obs_covariates...; new_var_covariates, kwargs...) -> Job

Create a matrix where each entry is the fraction of cells belonging to each combination of
`new_var_covariates` within each group defined by the observation covariates. The observation
covariates define the columns (samples/groups) and `new_var_covariates` define the rows
(e.g. cell type proportions per sample).

(TODO: Add an example.)

See also [`pseudobulk`](@ref).
"""
function population_matrix(obs, obs_covariate1, obs_covariates...; new_var_covariates, kwargs...)
	check_kwargs(kwargs, :delim, :var_id_colname, :obs_id_colname)
	create_job(Preprocess(Impl.population_matrix), obs, obs_covariate1, obs_covariates...; new_var_covariates, kwargs...)
end
