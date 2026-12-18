# The groups of the observations in `range`, in order of first appearance.
pseudobulk_block_groups(ind::AbstractVector{<:Integer}, range) = unique(view(ind, range))

# The position of each observation's group in `pseudobulk_block_groups`. Depends only on how the
# observations in `range` are partitioned, so it is the same in other datasets with the same sample.
function pseudobulk_block_codes(ind::AbstractVector{<:Integer}, range)
	block_ind = view(ind, range)
	something.(indexin(block_ind, unique(block_ind)))
end

# Sums over the observations with each code, as a dense matrix with one column per code.
function pseudobulk_block_sums(matrix, codes::AbstractVector{<:Integer})
	matrix isa ROArray && (matrix = parent(matrix))
	N = size(matrix,2)
	@assert length(codes) == N
	convert(Matrix{Float64}, matrix*sparse(1:N, codes, 1.0, N, maximum(codes; init=0)))
end

# Adds the columns of each block's sums to the columns of its groups.
function pseudobulk_assemble(sums::AbstractVector, groups::AbstractVector, n_combinations::Integer)
	S = zeros(size(first(sums),1), n_combinations)
	for (Sb, g) in zip(sums, groups)
		for (j, k) in enumerate(g)
			@views S[:, k] .+= Sb[:, j]
		end
	end
	S
end

# Sums over the observations in each combination. Each block of an hblock (one per sample) is
# summed and cached on its own, so only one block at a time needs to be in memory. Other matrices
# are summed whole.
function pseudobulk_sums(::Preprocessing, X, ind, n_combinations)
	blocks, ranges = is_hblock(X) ? (X.args[1], _get_kwarg(X, :ranges)) : ([X], [Colon()])
	sums = map(blocks, ranges) do x, r
		codes = prefetched(create_job(pseudobulk_block_codes, ind, r; __version=v"1.0.0"))
		cached(create_job(pseudobulk_block_sums, x, codes; __version=v"1.0.0"))
	end
	groups = [create_job(pseudobulk_block_groups, ind, r; __version=v"1.0.0") for r in ranges]
	cached(create_job(pseudobulk_assemble, sums, groups, n_combinations; __version=v"1.0.0"))
end
pseudobulk_sums_job(X, ind, n_combinations) =
	create_job(Preprocess{false}(pseudobulk_sums), X, ind, n_combinations)

# `(s + lambda*m)/(n + lambda)` for the sum `s` over the `n` observations in each combination, where
# `m` is the mean over the observations of the same new var combination. Empty combinations get `m`.
# The columns of `sums` are ordered with the new var combinations varying fastest.
function pseudobulk_regularize(sums::AbstractMatrix, ind::AbstractVector{<:Integer},
                               n_new_var_combinations::Integer, n_obs_combinations::Integer;
                               lambda::Float64)
	sums isa ROArray && (sums = parent(sums))
	P = size(sums,1)
	S = reshape(sums, P, n_new_var_combinations, n_obs_combinations)
	n = reshape(StatsBase.counts(ind, size(sums,2)), 1, n_new_var_combinations, n_obs_combinations)
	m = sum(S; dims=3) ./ max.(sum(n; dims=3), 1) # 0 for new var combinations without observations
	Y = ifelse.(n .== 0, m, (S .+ lambda.*m) ./ (n .+ lambda))
	reshape(Y, :, n_obs_combinations)
end



function pseudobulk_linear_indices(cov_ind, n_categories)
	@assert length(cov_ind) == length(n_categories)

	# `:` means each observation has its own category
	cov_ind = [ind === Colon() ? (1:n) : ind for (ind,n) in zip(cov_ind, n_categories)]

	# Assuming we typically put sample_name as the first covariate, this leads to better cache locality when we use the sparse matrix created below.
	cov_ind = reverse(cov_ind)
	n_categories = reverse(n_categories)

	cartesian_ind = CartesianIndex.(cov_ind...)
	linear_ind = LinearIndices((n_categories...,))[cartesian_ind]
end


# TODO: This one should probably be a projectable
pseudobulk_linear_indices_job(cov_data, cov_descs) =
	create_job(pseudobulk_linear_indices, cov_data, cov_descs; __version=v"1.0.0")



# # TODO: handle projections
# # TODO: Throw an error if we get an unreasonably large table (e.g. larger than original)
# function repeat_categories(categories, outer, inner)
# 	repeat(categories; outer, inner)
# end
# repeat_categories_job(categories, outer, inner) =
# 	create_job(repeat_categories, categories, outer, inner; __version=v"1.0.0")



function pseudobulk_table_impl(::Preprocessing, categories, basenames, n_categories; extra_inner=1)
	n_cov = length(categories)
	@assert n_cov >= 1
	@assert length(basenames) == n_cov
	@assert length(n_categories) == n_cov

	# categories gives the actual values (strings), these need to be repeated
	# basenames gives column names

	outer = vcat(1, n_categories)
	outer = cumprod!(outer, outer)
	pop!(outer)

	inner = reverse!(vcat(n_categories, 1))
	cumprod!(inner, inner)
	pop!(inner)
	reverse!(inner)

	pb_cols = (name=>repeat_job(c; outer=outer[i], inner=extra_inner*inner[i]) for (i,(name,c)) in enumerate(zip(basenames, categories)))
	SCP.create_table(pb_cols...)
end

function pseudobulk_table(action::Action, categories, basenames; do_project::Bool, kwargs...)
	if do_project
		categories = action.(categories)
	end
	n_categories = fetched.(length_job.(categories))
	create_job(Preprocess(pseudobulk_table_impl), categories, basenames, n_categories; kwargs...)
end
pseudobulk_table_job(categories, basenames; kwargs...) =
	create_job(Projectable(pseudobulk_table), categories, basenames; kwargs...)



# TODO: Can we simplify this code?
function _pseudobulk_combine(a, b)
	b === nothing && return a
	vcat(a, b)
end

function pseudobulk_dm(::Mat, data, obs_cov_categories, obs_cov_ind, ::Any;
                       new_var_cov_categories = nothing,
                       new_var_cov_ind = nothing,
                       lambda,
                       kwargs...)
	cov_categories = _pseudobulk_combine(obs_cov_categories, new_var_cov_categories)
	cov_ind = _pseudobulk_combine(obs_cov_ind, new_var_cov_ind)

	n_categories = length_job.(cov_categories)

	linear_ind_job = pseudobulk_linear_indices_job(cov_ind, n_categories)

	n_combinations = prefetched(prod_job(n_categories))
	n_obs_combinations = prefetched(prod_job(length_job.(obs_cov_categories)))
	n_new_var_combinations = new_var_cov_categories === nothing ? 1 :
	                         prefetched(prod_job(length_job.(new_var_cov_categories)))

	# Independent of `lambda`, so it is reused when only `lambda` changes.
	sums = pseudobulk_sums_job(SCP.get_matrix(data), linear_ind_job, n_combinations)
	create_job(pseudobulk_regularize, sums, linear_ind_job, n_new_var_combinations, n_obs_combinations;
	           lambda, __version=v"1.0.0")
end
function pseudobulk_dm(::Var, data, args...;
                       new_var_cov_categories = nothing,
                       new_var_cov_basenames = nothing,
                       delim,
                       var_id_colname = nothing,
                       kwargs...)
	var = SCP.get_var(data)
	# Standard case, we just keep the same variables
	new_var_cov_categories === nothing && return var

	# Table for the new covariates, already repeated to match number of variables
	extra_inner = fetched(SCP.table_nrow(var))
	pb_table_job = pseudobulk_table_job(new_var_cov_categories, new_var_cov_basenames; do_project=false, extra_inner)

	# Repeat the existing var table
	n_new_var_combinations = prefetched(prod_job(length_job.(new_var_cov_categories)))
	var = repeat_columns_job(var; outer=n_new_var_combinations)


	id_table = SCP.table_hcat(SCP.id_column(var), pb_table_job)
	id_values = combine_column_values_job(id_table; delim)
	var_id_colname = @something var_id_colname fetched(join_job(SCP.get_colnames(id_table), delim))

	SCP.table_hcat(SCP.create_table(var_id_colname=>id_values),
	                var,
	                pb_table_job)
end
function pseudobulk_dm(::Obs, data, obs_cov_categories, ::Any, obs_cov_basenames; delim, obs_id_colname=nothing, kwargs...)
	pb_table_job = pseudobulk_table_job(obs_cov_categories, obs_cov_basenames; do_project=true)

	if length(obs_cov_categories)>1
		# Add ID column if we need it. Otherwise reuse the name of the single covariate.
		id_values = combine_column_values_job(pb_table_job; delim)
		obs_id_colname = @something obs_id_colname fetched(join_job(SCP.get_colnames(pb_table_job), delim))
		pb_table_job = SCP.table_hcat(SCP.create_table(obs_id_colname=>id_values), pb_table_job)
	end

	pb_table_job
end

# TODO: Get rid of this, it is needed to get some fetching to preprocess atm
function build_pseudobulk(::Preprocessing, data, args...; kwargs...)
	create_job(DataMatrixFunction(pseudobulk_dm), data, args...; kwargs...)
end


# TODO: Consider using this to allow TwoGroup covariates too
# function setup_pseudobulk_covariates(covariates...)
# 	# Enforce all covariates to be categorical or twogroup.
# 	cov_annots = []
# 	cov_descs = []
# 	for cov in covariates
# 		if cov isa Pair
# 			let (_,desc)=cov
# 				desc isa Union{SCPCore.CategoricalCovariateDesc,SCPCore.TwoGroupCovariateDesc} || error("Pseudobulk covariates must be categorical or twogroup, got $(typeof(desc)).")
# 				# desc isa SCPCore.CategoricalCovariateDesc || error("Pseudobulk covariates must be categorical, got $(typeof(desc)).")
# 			end
# 		else
# 			cov = cov=>categorical_covariate() # default to categorical for pseudbulk
# 		end
# 		push!(cov_annots, cov.first)
# 		push!(cov_descs, cov.second)
# 	end
# 	cov_annots, cov_descs
# end

function setup_pseudobulk_covariates(covariates...)
	# Ensures all covariates are categorical.
	cov_annots = []
	for cov in covariates
		if cov isa Pair
			let (_,desc)=cov
				desc isa SCPCore.CategoricalCovariateDesc || error("Pseudobulk covariates must be categorical, got $(typeof(desc)).")
			end
			cov = cov.first
		end
		push!(cov_annots, cov)
	end
	cov_annots
end


function pseudobulk(::Preprocessing, data, obs_covariate1, obs_covariates...; new_var_covariates=nothing, delim=nothing, lambda=0, kwargs...)
	isfinite(lambda) && lambda >= 0 || throw(ArgumentError("lambda must be finite and non-negative, got $lambda."))
	lambda = Float64(lambda) # canonical: 30 and 30.0 give the same job

	obs = SCP.get_obs(data)

	# obs_cov_annots, obs_cov_descs = setup_pseudobulk_covariates(obs_covariate1, obs_covariates...) # Something like this for TwoGroup support
	obs_cov_annots = setup_pseudobulk_covariates(obs_covariate1, obs_covariates...)
	obs_cov_data = _extract_data_job.(Ref(obs), obs_cov_annots)
	obs_cov_basenames = fetched.(_extract_name.(obs_cov_annots))


	# obs_cov_categories = categories_job.(obs_cov_data, obs_cov_descs) # Something like this for TwoGroup support
	obs_cov_categories = categories_job.(obs_cov_data)
	obs_cov_ind = indexin_job.(obs_cov_data, obs_cov_categories)


	pb_kwargs = Pair{Symbol,Any}[]
	if new_var_covariates !== nothing
		if !(new_var_covariates isa Union{AbstractVector,Tuple})
			new_var_covariates = (new_var_covariates,) # wrap in a tuple to harmonize representation
		end

		new_var_cov_annots = setup_pseudobulk_covariates(new_var_covariates...)
		new_var_cov_data = _extract_data_job.(Ref(obs), new_var_cov_annots)
		new_var_cov_basenames = fetched.(_extract_name.(new_var_cov_annots))

		new_var_cov_categories = categories_job.(new_var_cov_data)
		new_var_cov_ind = indexin_job.(new_var_cov_data, new_var_cov_categories)

		push!(pb_kwargs, :new_var_cov_categories=>new_var_cov_categories)
		push!(pb_kwargs, :new_var_cov_ind=>new_var_cov_ind)
		push!(pb_kwargs, :new_var_cov_basenames=>new_var_cov_basenames)
	end

	delim = @something delim '_'
	create_job(Preprocess(build_pseudobulk), data, obs_cov_categories, obs_cov_ind, obs_cov_basenames; delim, lambda, kwargs..., pb_kwargs...)
end





# --- Population matrix test ---
# TODO: Share code with pseudobulk above?


function population_matrix_mat(ind::AbstractVector{<:Integer}, n_combinations::Integer, n_obs_combinations::Integer)
	N = length(ind)
	@assert all(in(1:n_combinations), ind)

	# Each column in the matrix should sum to one. So we first create a matrix of counts of each group (defined by var×obs covariates).
	# Then we normalize the columns.

	category_counts = StatsBase.counts(ind, n_combinations)
	A = reshape(category_counts, :, n_obs_combinations)
	A ./ max.(1, sum(A; dims=1))
end



function population_matrix_dm(::Mat, obs_cov_categories, obs_cov_ind, ::Any;
                              new_var_cov_categories,
                              new_var_cov_ind,
                              kwargs...)
	cov_categories = _pseudobulk_combine(obs_cov_categories, new_var_cov_categories)
	cov_ind = _pseudobulk_combine(obs_cov_ind, new_var_cov_ind)

	n_categories = length_job.(cov_categories)

	linear_ind_job = pseudobulk_linear_indices_job(cov_ind, n_categories)

	n_combinations = prefetched(prod_job(n_categories))
	n_obs_combinations = prefetched(prod_job(length_job.(obs_cov_categories)))

	mat = create_job(population_matrix_mat, linear_ind_job, n_combinations, n_obs_combinations; __version=v"1.0.0")
	cached(mat)
end
function population_matrix_dm(::Var, args...;
                              new_var_cov_categories,
                              new_var_cov_basenames,
                              delim,
                              var_id_colname = nothing,
                              kwargs...)
	# Table for the new covariates, already repeated to match number of variables
	pb_table_job = pseudobulk_table_job(new_var_cov_categories, new_var_cov_basenames; do_project=false)

	if length(new_var_cov_categories)>1
		# Add ID column if we need it. Otherwise reuse the name of the single covariate.
		id_values = combine_column_values_job(pb_table_job; delim)
		var_id_colname = @something var_id_colname fetched(join_job(SCP.get_colnames(pb_table_job), delim))
		pb_table_job = SCP.table_hcat(SCP.create_table(var_id_colname=>id_values), pb_table_job)
	end
	pb_table_job
end
function population_matrix_dm(::Obs, obs_cov_categories, ::Any, obs_cov_basenames; delim, obs_id_colname=nothing, kwargs...)
	pb_table_job = pseudobulk_table_job(obs_cov_categories, obs_cov_basenames; do_project=true)

	if length(obs_cov_categories)>1
		# Add ID column if we need it. Otherwise reuse the name of the single covariate.
		id_values = combine_column_values_job(pb_table_job; delim)
		obs_id_colname = @something obs_id_colname fetched(join_job(SCP.get_colnames(pb_table_job), delim))
		pb_table_job = SCP.table_hcat(SCP.create_table(obs_id_colname=>id_values), pb_table_job)
	end
	pb_table_job
end

# TODO: Get rid of this, it is needed to get some fetching to preprocess atm
function build_population_matrix(::Preprocessing, args...; kwargs...)
	create_job(DataMatrixFunction(population_matrix_dm), args...; kwargs...)
end


function population_matrix(::Preprocessing, obs, obs_covariate1, obs_covariates...; new_var_covariates, delim=nothing, kwargs...)
	# obs_cov_annots, obs_cov_descs = setup_pseudobulk_covariates(obs_covariate1, obs_covariates...) # Something like this for TwoGroup support
	obs_cov_annots = setup_pseudobulk_covariates(obs_covariate1, obs_covariates...)
	obs_cov_data = _extract_data_job.(Ref(obs), obs_cov_annots)
	obs_cov_basenames = fetched.(_extract_name.(obs_cov_annots))


	# obs_cov_categories = categories_job.(obs_cov_data, obs_cov_descs) # Something like this for TwoGroup support
	obs_cov_categories = categories_job.(obs_cov_data)
	obs_cov_ind = indexin_job.(obs_cov_data, obs_cov_categories)


	if !(new_var_covariates isa Union{AbstractVector,Tuple})
		new_var_covariates = (new_var_covariates,) # wrap in a tuple to harmonize representation
	end

	new_var_cov_annots = setup_pseudobulk_covariates(new_var_covariates...)
	new_var_cov_data = _extract_data_job.(Ref(obs), new_var_cov_annots)
	new_var_cov_basenames = fetched.(_extract_name.(new_var_cov_annots))

	new_var_cov_categories = categories_job.(new_var_cov_data)
	new_var_cov_ind = indexin_job.(new_var_cov_data, new_var_cov_categories)

	delim = @something delim '_'
	create_job(Preprocess(build_population_matrix), obs_cov_categories, obs_cov_ind, obs_cov_basenames; delim, new_var_cov_categories, new_var_cov_ind, new_var_cov_basenames, kwargs...)
end


