using Test
using SingleCellProjections
import SingleCellProjections as SCP
using SingleCellProjections: SCPCore
import SingleCellProjections.Impl as Impl
using .SCPCore: unblockify
using ReproducibleJobs: fetch!, forward!, SpecRef
using DataFrames
using Statistics
using StableRNGs


# The cells with the same values as `row` in the covariates `covs`.
matching_cells(obs, row, covs) = mapreduce(c->obs[!,c] .== row[c], .&, covs)

# For each row of `pb_obs`: `(s + lambda*m)/(n + lambda)`, where `s` is the sum over the `n` cells among
# `cells` matching the row in `covs`, and `m` is the mean over `cells` (0 if there are none).
function pseudobulk_ground_truth(X, obs, pb_obs, covs; lambda, cells=trues(size(X,2)))
	m = any(cells) ? vec(mean(X[:,cells]; dims=2)) : zeros(size(X,1))
	reduce(hcat, map(eachrow(pb_obs)) do row
		mask = cells .& matching_cells(obs, row, covs)
		n = count(mask)
		n == 0 ? m : (vec(sum(X[:,mask]; dims=2)) .+ lambda.*m) ./ (n + lambda)
	end)
end

# As above, with the variables split by `new_var_covs`: each row of `pb.var` is one variable, using the
# cells with the same values in `new_var_covs`.
function pseudobulk_ground_truth(X, var, obs, pb, covs, new_var_covs; lambda)
	var_ind = indexin(pb.var[!,names(var,1)...], var[!,1])
	reduce(vcat, map(eachrow(pb.var), var_ind) do row, i
		cells = matching_cells(obs, row, new_var_covs)
		pseudobulk_ground_truth(X[i:i,:], obs, pb.obs, covs; lambda, cells)
	end)
end

# The specs in the graph of `x` for which `pred` is true.
function find_specs(pred, x, found=Set{SpecRef}())
	if x isa SpecRef
		pred(x) && push!(found, x)
		foreach(a->find_specs(pred, a, found), x.args)
		foreach(a->find_specs(pred, a, found), values(x.kwargs))
	elseif x isa Pair
		find_specs(pred, last(x), found)
	elseif x isa Union{AbstractVector,Tuple}
		foreach(a->find_specs(pred, a, found), x)
	end
	found
end

# The fraction of the cells in each obs category (`obs_cov`) that belong to each var category (`var_cov`).
function population_matrix_ground_truth(obs, pm_var, pm_obs, var_cov, obs_cov)
	[count((obs[!,var_cov] .== v) .& (obs[!,obs_cov] .== o)) / count(obs[!,obs_cov] .== o)
	 for v in pm_var[!,var_cov], o in pm_obs[!,obs_cov]]
end


function run_pseudobulk_tests()
	@testset "Pseudobulk" begin
		n = 20
		counts = SCP.load_counts(h5_path; sample_names="a")
		counts = SCP.filter_obs(1:n, counts)
		counts = SCP.add_obs_column(counts, "group", counts_obs_group[1:n])
		counts = SCP.add_obs_column(counts, "cell", string.("cell_", 1:n)) # one category per observation

		c = fetch!(counts)
		X = convert(Matrix{Float64}, unblockify(materialize(c)))
		obs = c.obs

		@testset "pseudobulk $covs" for covs in (("group",), ("cell",), ("cell","group"), ("group","cell"))
			pb = fetch!(SCP.pseudobulk(counts, covs...))
			@test parent(pb.matrix) isa Matrix{Float64}
			@test pb.matrix ≈ pseudobulk_ground_truth(X, obs, pb.obs, covs; lambda=0)
		end

		# Some combinations of the new variable covariates have no cells
		@testset "pseudobulk two new_var_covariates" begin
			new_var_covs = ("group", "cell")
			pb = fetch!(SCP.pseudobulk(counts, "group"; new_var_covariates=new_var_covs, lambda=2.5))
			@test pb.matrix ≈ pseudobulk_ground_truth(X, c.var, obs, pb, ("group",), new_var_covs; lambda=2.5)
		end

		# Counts are summed per sample, normalized data (a sum of matrices) as a whole
		two_samples = SCP.load_counts([h5_path, h5_subset_path]; sample_names=["a","b"])
		two_obs = fetch!(SCP.get_obs(two_samples))
		two_samples = SCP.add_obs_column(two_samples, "group", rand(StableRNG(905), ("A","B","C"), nrow(two_obs)))
		@testset "pseudobulk two samples $name" for (name,data) in (("counts",two_samples),
		                                                             ("normalized",SCP.normalize_matrix(two_samples)))
			d = fetch!(data)
			X2 = convert(Matrix{Float64}, unblockify(materialize(d)))
			pb = fetch!(SCP.pseudobulk(data, "sample_name"; new_var_covariates="group", lambda=2.5))
			@test pb.matrix ≈ pseudobulk_ground_truth(X2, d.var, d.obs, pb, ("sample_name",), ("group",); lambda=2.5)
		end

		# A sample's sums don't depend on the other samples, or on which side the covariates are on
		@testset "pseudobulk per-sample sums" begin
			sample_sums(data, args...; kwargs...) =
				find_specs(s->s.f === Impl.pseudobulk_block_sums,
				           forward!(SCP.get_matrix(SCP.pseudobulk(data, args...; kwargs...))))
			other_samples = SCP.load_counts([h5_path, mtx_path]; sample_names=["a","c"])
			two = sample_sums(two_samples, "sample_name")
			other = sample_sums(other_samples, "sample_name")
			@test length(two) == 2 && length(intersect(two, other)) == 1
			@test sample_sums(two_samples, "sample_name"; new_var_covariates="group") ==
			      sample_sums(two_samples, "group"; new_var_covariates="sample_name")
		end

		@testset "pseudobulk example" begin
			ex_obs = DataFrame("cell"=>string.('c',1:6),
			                   "donor"=>["d1","d1","d1","d2","d2","d2"],
			                   "celltype"=>["T","B","T","T","B","B"])
			ex = SCPCore.DataMatrix([1.5 -0.5 2 0.25 -1 3], DataFrame("id"=>["G1"]), ex_obs)

			@test fetch!(SCP.pseudobulk(ex, "donor"; lambda=2)).matrix ≈ [0.95 0.8]

			# Without c4, d2 has no T cells and gets the mean of the T cells.
			ex_no_c4 = SCPCore.DataMatrix(ex.matrix[:,Not(4)], ex.var, ex.obs[Not(4),:])
			pb = fetch!(SCP.pseudobulk(ex_no_c4, "donor"; new_var_covariates="celltype"))
			@test pb.var.celltype == ["T", "B"]
			@test pb.matrix ≈ [1.75 1.75; -0.5 1]
		end

		@testset "pseudobulk lambda=$lambda" for lambda in (-1, NaN)
			@test_throws "lambda must be finite and non-negative" fetch!(SCP.pseudobulk(counts, "group"; lambda))
		end

		@testset "pseudobulk sums don't depend on lambda" begin
			mat(lambda) = forward!(SCP.get_matrix(SCP.pseudobulk(counts, "group"; lambda)))
			@test mat(0).args[1] === mat(30).args[1]
		end

		@testset "population_matrix obs:$obs_cov var:$var_cov" for (obs_cov,var_cov) in (("group","cell"), ("cell","group"))
			pm = fetch!(SCP.population_matrix(SCP.get_obs(counts), obs_cov; new_var_covariates=var_cov))
			@test pm.matrix ≈ population_matrix_ground_truth(obs, pm.var, pm.obs, var_cov, obs_cov)
		end
	end
end
