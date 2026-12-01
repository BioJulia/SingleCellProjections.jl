using Test
using SingleCellProjections
using SingleCellProjections: Impl
using ReproducibleJobs: ReproducibleJobs, TimestampedFilePath, prefetched, fetch!, forward!
using CSV
using DataFrames

function run_tables_tests()
	@testset "Tables" begin
		n = 10
		n_p = 4

		col_args = ("id"=>string.("id_",1:n),
		            "x"=>(1:n).^2,
		            "y"=>string.('A':'A'+n-1))

		col_args_p = ("id"=>string.("id_",1:n_p),
		                 "x"=>(1:n_p).^3,
		                 "y"=>string.('a':'a'+n_p-1))


		basic_table = SCP.create_table(col_args...)
		df = DataFrame(col_args...)

		csv_filename = tempname()*".csv"
		CSV.write(csv_filename, df)
		csv_table = SCP.load_csv(csv_filename)


		basic_table_p = SCP.create_table(col_args_p...)
		df_p = DataFrame(col_args_p...)

		csv_filename_p = tempname()*".csv"
		CSV.write(csv_filename_p, df_p)
		csv_table_p = SCP.load_csv(csv_filename_p)


		# For hcat
		col_args_hc = ("x2"=>(1:n).^2,
		               "y2"=>string.('A':'A'+n-1))

		basic_table_hc = SCP.create_table(col_args_hc...)
		df_hc = DataFrame(col_args_hc...)

		csv_filename_hc = tempname()*".csv"
		CSV.write(csv_filename_hc, df_hc)
		csv_table_hc = SCP.load_csv(csv_filename_hc)



		# For leftjoin
		col_args_right = ("id"=>string.("id_",n:-3:1),
		                  "z"=>n .- (n:-3:1),
		                  "z2"=> (n:-3:1) .+ 0.5)
		basic_table_right = SCP.create_table(col_args_right...)
		df_right = DataFrame(col_args_right...)

		csv_filename_right = tempname()*".csv"
		CSV.write(csv_filename_right, df_right)
		csv_table_right = SCP.load_csv(csv_filename_right)

		# For leftjoin with the same IDs in the same order
		col_args_same = ("id"=>string.("id_",1:n),
		                 "w"=>n:-1:1)
		basic_table_same = SCP.create_table(col_args_same...)
		df_same = DataFrame(col_args_same...)

		csv_filename_same = tempname()*".csv"
		CSV.write(csv_filename_same, df_same)
		csv_table_same = SCP.load_csv(csv_filename_same)



		@testset "$name" for (name,table) in (("DataFrame",df), ("create_table",basic_table), ("CSV",csv_table))
			if table !== df
				@test isequal(fetch!(table), df)
			end

			@test fetch!(SCP.get_colnames(table)) == ["id", "x", "y"]
			@test fetch!(SCP.get_id_colname(table)) == "id"
			@test fetch!(SCP.id_column(table)) == select(df, "id"; copycols=false)
			@test fetch!(SCP.table_nrow(table)) == n
			@test fetch!(SCP.table_ncol(table)) == 3

			let cols = ["y", "id"]
				@test isequal(fetch!(SCP.get_columns(table, cols...)), select(df, cols))
			end
			let cols = ["y", "not_a_column_name", "id"]
				@test_throws ReproducibleJobs.ProcessingException fetch!(SCP.get_columns(table, cols...))
			end

			@test isequal(fetch!(SCP.column_data(table, "id")), df.id)
			@test isequal(fetch!(SCP.column_data(table, "x")), df.x)
			@test isequal(fetch!(SCP.column_data(table, "y")), df.y)
			@test_throws ReproducibleJobs.ProcessingException fetch!(SCP.column_data(table, "not_a_column_name"))

			@test fetch!(Impl.combine_column_values_job(table; delim='_')) == string.(df.id, '_', df.x, '_', df.y)
			@test fetch!(Impl.combine_column_values_job(table; delim=" x ")) == string.(df.id, " x ", df.x, " x ", df.y)

			annot = SCP.annotation(table, "y")

			if name != "DataFrame" # TODO: Enable this test for DataFrames to when I make it work
				let annot_fwd = forward!(annot)
					@test annot_fwd.f === Impl.create_table
					@test first.(annot_fwd.args) == ["id", "y"]
				end
			end



			@test fetch!(SCP.get_id_colname(annot)) == "id"
			@test fetch!(SCP.get_value_colname(annot)) == "y"
			@test_throws ReproducibleJobs.ProcessingException fetch!(SCP.get_value_colname(table))

			@test fetch!(SCP.id_column(annot)) == select(df, "id")
			@test fetch!(SCP.value_column(annot)) == select(df, "y")
			@test_throws ReproducibleJobs.ProcessingException fetch!(SCP.value_column(table))

			@test fetch!(SCP.id_column_data(annot)) == df[!,"id"]
			@test fetch!(SCP.value_column_data(annot)) == df[!,"y"]
			@test_throws ReproducibleJobs.ProcessingException fetch!(SCP.value_column_data(table))


			let u_data = sqrt.(1:n)
				df2 = insertcols(df, "u"=>u_data)
				table2 = SCP.add_column(table, "u", u_data)
				@test isequal(fetch!(table2), df2)
				@test fetch!(SCP.table_ncol(table2)) == 4
			end

			let ind = collect(n:-2:1)
				table2 = Impl.table_getindex_job(table, ind)
				@test isequal(fetch!(table2), df[ind,:])
			end

			@testset "table_hcat with $name_hc" for (name_hc,table_hc) in (("DataFrame",df_hc), ("create_table",basic_table_hc), ("CSV",csv_table_hc))
				table2 = SCP.table_hcat(table, table_hc)
				@test isequal(fetch!(table2), hcat(df, df_hc))
			end

			@testset "Leftjoin with $name" for (name,table_right) in (("DataFrame",df_right), ("create_table",basic_table_right), ("CSV",csv_table_right))
				table2 = SCP.table_leftjoin(table, table_right)
				@test isequal(fetch!(table2), leftjoin(df, df_right; on=:id, order=:left))
				@test fetch!(SCP.table_ncol(table2)) == 5
			end

			@testset "Leftjoin with $name, same IDs" for (name,table_same) in (("DataFrame",df_same), ("create_table",basic_table_same), ("CSV",csv_table_same))
				table2 = SCP.table_leftjoin(table, table_same)
				@test isequal(fetch!(table2), leftjoin(df, df_same; on=:id, order=:left))
			end
		end


		# TODO: This is slightly inconvenient, since we need to replace filenames at the TimestampedFilePath level. Can we get around that somehow?
		@testset "ReplaceFilename" begin
			csv_table_p = SCP.project(csv_table, TimestampedFilePath(csv_filename)=>TimestampedFilePath(csv_filename_right))
			@test isequal(forward!(csv_table_p), forward!(csv_table_right))
		end


		@testset "transform_annotation $name" for (name,table,table_p) in (("DataFrame",df,df_p), ("create_table",basic_table,basic_table_p), ("CSV",csv_table,csv_table_p))
			annot_x = SCP.annotation(table, "x")  # id + x (numeric)
			x_vals = Float64.(df.x)

			@testset "simple transform" begin
				ta = SCP.transform_annotation(sqrt, annot_x)
				@test isequal(fetch!(ta), DataFrame("id"=>df.id, "x"=>sqrt.(x_vals)))
			end

			@testset "new_name" begin
				ta = SCP.transform_annotation(sqrt, annot_x; new_name="sqrtx")
				@test isequal(fetch!(ta), DataFrame("id"=>df.id, "sqrtx"=>sqrt.(x_vals)))
			end

			@testset "prefetched scalar inside Base.Fix2" begin
				max_job = Impl.apply_job(maximum, SCP.value_column_data(annot_x))
				ta = SCP.transform_annotation(Base.Fix2(/, prefetched(max_job)), annot_x)
				expected = DataFrame("id"=>df.id, "x"=>x_vals ./ maximum(x_vals))
				@test isequal(fetch!(ta), expected)

				# Projectables without any replacements
				ta_p = SCP.project(ta)
				@test isequal(forward!(ta), forward!(ta_p))

				v = SCP.value_column_data(ta)
				v_p = SCP.project(v)
				@test isequal(forward!(v), forward!(v_p))
				@test isequal(fetch!(ta_p), expected)


				# TODO: Implement replacements for Tables and enable this
				# projections
				# ta_p = SCP.project(ta, table=>table_p) # Hmm. This doesn't work. Because `table` isn't kept as a unit during projection.
				# expected_p = DataFrame("id"=>df_p.id, "x"=>df_p.x ./ maximum(df_p.x))
				# @test isequal(fetch!(ta_p), expected_p)
			end
		end


		# TODO: Projections
		# Important! Use specs that resolve at different levels
		# * create_table spec with Projectables as column data - i.e. projection is done at the column level
		# * create_table spec after projection                 - i.e. projection is done before the column level
		# * DataFrame                                          - i.e. we hit the fallback

	end
end
