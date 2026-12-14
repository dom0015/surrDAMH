# Tests

`./run_tests.sh [unit|validation|mpi|pinned|all]` (see the header of that script). A bare
`python -m pytest tests` runs everything except the `mpi` and `pinned` tests.

## Pinned tests

Tests marked `pinned` compare md5 hashes of output files with constants stored in the test
file. The hashes depend on the exact numeric environment (library versions, BLAS), so these
tests are outside the default selection and run only with `./run_tests.sh pinned` or
`pytest -m pinned`. A failure in another environment says nothing about the code until the
pins have been re-recorded there.

Reference environment of the stored hashes (Python 3.12.3, /dolfinx-env, x86_64 Linux):

| package | version |
|---|---|
| numpy | 2.2.6 (BLAS/LAPACK: scipy-openblas 0.3.29, OpenBLAS 0.3.29, 64-bit ints, DYNAMIC_ARCH) |
| scipy | 1.16.3 |
| torch | 2.11.0+cu130 |
| scikit-learn | 1.8.0 |
| mpi4py | 4.1.1 |

Pinned tests (13 cases):

| file | test | cases |
|---|---|---|
| `unit/test_error_model.py` | `test_flag_off_is_byte_identical_to_the_code_before_s1` | 2 |
| `unit/test_polyak.py` | `test_flag_off_is_byte_identical_to_the_code_before_s3_with_the_network` | 2 |
| `unit/test_safety_kernel.py` | `test_fields_at_zero_are_byte_identical_to_the_code_before_s2` | 2 |
| `unit/test_prior_bound.py` | `test_runs_inside_the_box_are_byte_identical_to_the_code_before_s0` | 2 |
| `unit/test_subchain_adaptation.py` | `test_mh_stage_outputs_are_byte_identical_to_the_code_before_s6` | 2 |
| `unit/test_tempered_hamiltonian.py` | `test_untempered_hamiltonian_runs_are_byte_identical_to_before_c3` | 2 |
| `unit/test_mixture.py` | `test_fixed_block_runs_are_byte_identical_to_before_c2` | 1 |

Tests that compare two runs inside one process (for example `unit/test_continue_sampling.py`,
`unit/test_seed_offset_exact_step_scale.py`) are environment-independent and not pinned.

### Re-pinning in a new environment

The constants are meant to describe the code *before* the respective change, so re-record them
from that earlier commit, not from the current code:

1. Check out the commit before the change named in the test (the "before S0/S1/S2/S3/S6/C2/C3"
   in the test name) together with the current test file, and run the pinned test there. Its
   hash constants are then wrong and the failure message shows the observed values: a dict
   `{file: md5}` of the changed files (`test_error_model`, `test_polyak`, `test_safety_kernel`),
   the observed md5 per file (`test_prior_bound`), or the full dict diff (`test_subchain_adaptation`,
   `test_mixture`, `test_tempered_hamiltonian`; use `pytest -vv` for the complete diff).
2. Copy the observed values into the constant (`REFERENCE_MD5`, `PRE_S6_MH_MD5`,
   `_FIXED_BLOCK_REFERENCE`, `_OFF_REFERENCE`) in the test file.
3. Check out the current code and run `./run_tests.sh pinned`; any remaining failure is a real
   change of the output bytes.
4. Update the version table above.
