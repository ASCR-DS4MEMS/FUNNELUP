import optuna

from gonue.model.hyper_opt import sample_hyperparameters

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
