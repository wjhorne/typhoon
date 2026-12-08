using Test
using Typhoon

const SUITE_ARG = isempty(ARGS) ? "all" : lowercase(ARGS[1])

function run_directory_tests(suite_name::String, directory::String)
    isdir(directory) || return
    files = sort(filter(f -> startswith(f, "test_") && endswith(f, ".jl"), readdir(directory)))
    @testset "typhoon $(suite_name)" begin
        for filename in files
            include(joinpath(directory, filename))
        end
    end
end

if SUITE_ARG in ("all", "unit")
    run_directory_tests("unit", joinpath(@__DIR__, "unit"))
end

if SUITE_ARG in ("all", "credibility")
    run_directory_tests("credibility", joinpath(@__DIR__, "credibility"))
end
