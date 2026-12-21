# Writing a surrogate

A surrogate approximates the forward model so that DAMH can pre-screen proposals cheaply.
It can also provide gradients for the `Hamiltonian` proposal. Pass an updater as
`problem.run_sampling(conf, stages, surrogate_updater=...)`. Two classes make up the
contract (in `surrDAMH/surrogates/parent.py`):

- **`Updater`** owns the training data and the trainable state. It runs on the collector
  rank (in-process for `run_sampling_local`) and is passive: the library decides when to
  call `add_data`, `train` and `get_evaluator`, governed by
  `Configuration.min_snapshots_initial` and `min_snapshots_to_update`.
- **`Evaluator`** is what the samplers call. It is produced by `Updater.get_evaluator()` and
  must be picklable, because it is sent from the collector to every sampler rank
  (`Configuration.evaluator_transfer` chooses MPI or a file).

## `Evaluator`

| Method | Contract |
|---|---|
| `__call__(X)` | `X: (n, no_parameters)` -> `(n, no_observations)`, always 2-D, also for `n == 1`. For one point call `evaluator(x.reshape(1, -1))[0]`. |
| `jacobian(x)` | `x: (no_parameters,)` -> `(J, y)` with `J: (no_observations, no_parameters)`, `y: (no_observations,)`. One point only. Raises `NotImplementedError` if the evaluator cannot differentiate. |
| `vjp(x, v)` | `(J(x).T @ v, y)`. Derived from `jacobian` by default; override if a reverse-mode path is cheaper. |
| `supports_gradients()` | Whether the evaluator provides derivatives. Default: true if `jacobian` or `vjp` is overridden. |
| `no_parameters`, `no_observations` | Attributes set by `Evaluator.__init__`; call `super().__init__(no_parameters, no_observations)`. |

## `Updater`

| Method | Contract |
|---|---|
| `add_data(parameters, observations, multiplicity=None)` | Shapes `(n, no_parameters)`, `(n, no_observations)`, `(n, 1)`. |
| `train()` | Called periodically by the collector, also when no new data arrived. Updaters that refit inside `get_evaluator()` leave it empty. |
| `needs_retraining(new_snapshots)` | Asked before every retraining. Default: `new_snapshots > 0` (a fit on identical data gives the identical model). `NeuralNetworkUpdater` returns `True` once it holds a snapshot, so with `min_snapshots_to_update=0` (default) it trains continuously. |
| `get_evaluator()` | Returns a picklable `Evaluator`. |
| `supports_gradients()` | Whether its evaluators provide derivatives (default `False`). |
| `save_state`, `load_state`, `supports_state_persistence()` | Checkpointing, see "Saving and reusing". |

### Snapshot multiplicity and `weighting`

Every snapshot has a multiplicity: `1 + rejections` for a chain state that was left, `0` for
a rejected proposal. Every shipped updater has an option `weighting`:

- `"uniform"` (default): every row counts once, rows with multiplicity 0 included.
- `"multiplicity"`: rows with multiplicity 0 are dropped; the others are weighted by
  their multiplicity if the updater supports weights (`PolynomialSklearnUpdater`,
  `NeuralNetworkUpdater`) and count once otherwise (`RBFInterpolationUpdater`, `KDTreeUpdater`).

### Custom `Updater`

Subclass `surrDAMH.surrogates.Updater`, call `super().__init__(no_parameters,
no_observations, weighting=...)`, store the rows in `add_data` (use
`mask = self._rows_to_use(multiplicity, n)` to apply `weighting`), set
`self.no_snapshots`, and return a picklable `Evaluator` from `get_evaluator()`.

## Shipped surrogates

All are in `surrDAMH.surrogates`. Every constructor also takes `weighting`
(`"uniform"` | `"multiplicity"`).

| Updater | Constructor (defaults) | Notes |
|---|---|---|
| `PolynomialSklearnUpdater` | `(no_parameters, no_observations, max_degree=5, alpha=1e-6)` | Standardize, polynomial features, ridge regression with penalty `alpha`. The degree grows with the number of snapshots, up to `max_degree`, and only while the polynomial has fewer terms than snapshots. No gradients. |
| `RBFInterpolationUpdater` | `(no_parameters, no_observations, kernel="thin_plate_spline", smoothing=0.0, epsilon=None, degree=None, max_neighbors=50, neighbors=None, dedup_tolerance=0.0, verbose=False)` | `scipy.interpolate.RBFInterpolator`, refitted each time (`kernel`, `smoothing`, `epsilon`, `degree`, `neighbors` are passed to it). Duplicate locations are merged. Above `max_neighbors` snapshots a local fit over the nearest ones is used (`None` = always global). No gradients. |
| `KDTreeUpdater` | `(no_parameters, no_observations, no_nearest_neighbors)` | Inverse-distance-weighted average of the `no_nearest_neighbors` nearest snapshots (`1` = nearest neighbour). Required argument, no default. No gradients. |
| `NeuralNetworkUpdater` | see below | Torch multilayer perceptron. The only surrogate with gradients. |

`NeuralNetworkUpdater` needs PyTorch; the other updaters work without it. Gradients are
required by the `Hamiltonian` proposal, so it works only with this surrogate
(`supports_gradients()` is `True` for it and `False` for the others).

```python
updater = surrDAMH.surrogates.NeuralNetworkUpdater(
    no_parameters=problem.no_parameters, no_observations=problem.no_observations,
    hidden_layer_sizes=(64, 64))
```

Every retraining continues from the current weights, on minibatches mixing new and old
snapshots (replay).

Arguments (defaults in brackets):

- Model: `hidden_layer_sizes` (`(100,)`); `activation` (`"silu"`; also `"relu"`, `"tanh"`,
  `"gelu"`, `"elu"`, `"leaky_relu"`, `"identity"`); `seed` (`None`, not reproducible);
  `input_clip` (`None`; `b > 0` clips each input coordinate to `[-b, b]`, the box must contain
  the region the chain visits).
- Training: `solver` (`"adamw"`; also `"adam"`, `"lbfgs"` = full batch, ignores `batch_size`);
  `learning_rate` (`1e-3`); `iterations_batch` (`100`, optimizer steps per retraining);
  `loss_target` (`1e-5`, stop a retraining early below this loss); `batch_size` (`None` =
  chosen from the data size); `weight_decay` (`1e-4`); `gradient_clip_norm` (`None`);
  `shuffle_batches` (`True`).
- Data: `replay_ratio` (`1.0`, old snapshots mixed into a retraining relative to the new ones,
  `0` = new data only); `replay_max_old_samples` (`None`, upper bound on them);
  `train_on_added_data` (`False`, also retrain whenever snapshots arrive).
- `output_normalization` (`"likelihood"`): targets centred on the observed data and scaled by
  the noise sd, both taken from the likelihood (a `RuntimeWarning` and no normalization if it
  cannot supply them); `"manual"` uses `output_mean`, `output_scale` (arrays of shape
  `(no_observations,)`); `"identity"` applies none (the two must then be `None`).
- Runtime: `device` (`"cpu"`; `"cuda"` or `"gpu"`, `"cuda:N"`, or `"auto"` = GPU if available,
  else CPU; a requested GPU that is missing raises an error; evaluators sent to the samplers
  always run on the CPU); `verbose` (`False`).

Full-batch L-BFGS training is one possible configuration:
`NeuralNetworkUpdater(..., solver="lbfgs", batch_size=None, replay_ratio=0.0)`.

## Saving and reusing a surrogate

A continued run saves the updater state to `<output_dir>/sampling_output/`
(`surrogate_checkpoint.pt`, `surrogate_training_data.npz`) if the updater supports state
persistence (`PolynomialSklearnUpdater`, `NeuralNetworkUpdater`; not the RBF and kd-tree ones).

- `surrDAMH.SurrogateRestart(state_dir, mode="state")`: pass it as
  `run_sampling(..., surrogate_restart=...)` together with a configured updater.
  `mode="state"` restores weights, optimizer and snapshots, so a DAMH first stage is
  possible; `"data"` restores only the snapshots and retrains; `"none"` does nothing.
  Missing files are not an error: the run starts cold.
- `surrDAMH.surrogates.reuse.SurrogateReused(experiment_folder)`: builds an updater from the
  saved checkpoint with its stored hyperparameters (override any by keyword argument).

## Examples

`toy_examples/own_solver.py` (polynomial), `neural_network_random_walk.py` and
`neural_network_hamiltonian.py` (network).
