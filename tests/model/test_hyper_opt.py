import optuna

from funnelup.model.hyper_opt import sample_hyperparameters

POWERS_32_1024 = {32, 64, 128, 256, 512, 1024}
POWERS_32_2048 = POWERS_32_1024 | {2048}
POWERS_32_256 = {32, 64, 128, 256}


def test_sample_hyperparameters_constraints():
    sampled = []

    def objective(trial):
        sampled.append(sample_hyperparameters(trial))
        return 0.0

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(objective, n_trials=20)

    for pars in sampled:
        hidden = pars["hidden_units"]
        assert 1 <= len(hidden) <= 4
        assert hidden[0] in POWERS_32_1024
        # decreasing by a factor 2 at every layer
        assert all(b == a // 2 for a, b in zip(hidden, hidden[1:]))
        assert pars["batch_size_input"] in POWERS_32_2048
        assert pars["batch_size_stochastic_parameters"] in POWERS_32_256
        assert 1e-4 <= pars["learning_rate"] <= 1e-2
        assert pars["learning_rate_end"] == pars["learning_rate"] / 100.0
        assert pars["use_lbfgs"] in {False, True}


def quadratic_objective(trial):
    x = trial.suggest_float("x", -1.0, 1.0)
    return (x - 0.25) ** 2


def run_three_trials(storage_folder):
    from funnelup.model.hyper_opt import run_study

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_study(
        quadratic_objective,
        study_name="shared",
        storage_folder=storage_folder,
        n_trials=3,
        sampler=optuna.samplers.TPESampler(constant_liar=True),
    )


def test_run_study_shared_by_processes(tmp_path):
    """Three processes running the same study at the same time add their
    trials to one sqlite study; best_params.json has the best of all."""
    import json
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=run_three_trials, args=(str(tmp_path),))
        for _ in range(3)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    assert all(process.exitcode == 0 for process in processes)

    study = optuna.load_study(
        study_name="shared", storage=f"sqlite:///{tmp_path}/shared.db"
    )
    assert len(study.trials) == 9
    with open(tmp_path / "best_params.json") as f:
        best = json.load(f)
    assert best["best_value"] == min(trial.value for trial in study.trials)


def test_run_study_uses_given_sampler(tmp_path):
    """Two studies with the same seeded sampler draw the same trials."""
    from funnelup.model.hyper_opt import run_study

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    params = []
    for folder in ["first", "second"]:
        study = run_study(
            quadratic_objective,
            study_name="seeded",
            storage_folder=str(tmp_path / folder),
            n_trials=4,
            sampler=optuna.samplers.RandomSampler(seed=0),
        )
        params.append([trial.params["x"] for trial in study.trials])
    assert params[0] == params[1]


def test_run_study_starts_from_queued_params(tmp_path):
    """The first trial of a new study uses the queued hyperparameters."""
    from funnelup.model.hyper_opt import run_study

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = run_study(
        quadratic_objective,
        study_name="warm",
        storage_folder=str(tmp_path),
        n_trials=1,
        queued_params={"x": 0.25},
    )
    assert len(study.trials) == 1
    assert study.trials[0].params == {"x": 0.25}
    assert study.best_value == 0.0


def test_run_study_queues_only_in_new_study(tmp_path):
    """A resumed study does not run the queued hyperparameters again."""
    from funnelup.model.hyper_opt import run_study

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for _ in range(2):
        study = run_study(
            quadratic_objective,
            study_name="resumed",
            storage_folder=str(tmp_path),
            n_trials=1,
            sampler=optuna.samplers.RandomSampler(seed=0),
            queued_params={"x": 0.25},
        )
    xs = [trial.params["x"] for trial in study.trials]
    assert len(xs) == 2
    assert xs[0] == 0.25
    assert xs[1] != 0.25
