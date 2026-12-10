F ?= test/unit/test_smoke.jl
NP ?= 2
CASE ?= examples/supersonic_sphere_unbounded.toml

.PHONY: image build-kokkos bootstrap check-env shell test test-unit test-cred test-one test-mpi run run-mpi clean-depot

image:
	./scripts/typhoon image

build-kokkos:
	./scripts/typhoon build-kokkos

bootstrap:
	./scripts/typhoon bootstrap

check-env:
	./scripts/typhoon check-env

shell:
	./scripts/typhoon shell

test:
	./scripts/typhoon test

test-unit:
	./scripts/typhoon test-unit

test-cred:
	./scripts/typhoon test-cred

test-one:
	./scripts/typhoon test-one "$(F)"

test-mpi:
	./scripts/typhoon test-mpi "$(NP)" "$(F)"

run:
	./scripts/typhoon run "$(CASE)"

run-mpi:
	./scripts/typhoon run-mpi "$(NP)" "$(CASE)"

clean-depot:
	./scripts/typhoon clean-depot
