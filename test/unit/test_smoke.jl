using Test
using KernelAbstractions
using Typhoon

@kernel function scale_and_shift_kernel!(output, @Const(input), scale::Float64, shift::Float64)
    idx = @index(Global)
    @inbounds output[idx] = scale * input[idx] + shift
end

function verify_backend_execution(backend)
    host_input = Float64[1.0, 2.0, 3.0, 4.0, 5.0]
    device_input = to_device(backend, host_input)
    device_output = zeros_device(backend, Float64, length(host_input))

    kernel = scale_and_shift_kernel!(backend)
    kernel(device_output, device_input, 2.5, -1.0; ndrange = length(host_input))
    synchronize_backend(backend)

    host_output = to_host(device_output)
    expected = 2.5 .* host_input .- 1.0
    @test host_output == expected
end

@testset "Backend Smoke Tests" begin
    @testset "CPU backend" begin
        verify_backend_execution(CPU())
    end

    active_backend = default_backend()
    if !(active_backend isa CPU)
        @testset "Active GPU backend ($(typeof(active_backend)))" begin
            verify_backend_execution(active_backend)
        end
    end
end
