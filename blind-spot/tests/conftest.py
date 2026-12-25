import pytest

MINI = '''
id = "{id}"
title = "mini"
question = "mini?"
seed = {seed}
domains = ["dose_response"]
T = 60
checkpoints = [30, 60]
campaigns = 40
null_campaigns = 1500
worlds_per_kind = 11
misfit_band = [0.025, 0.1]
detectors = ["scan"]
policies = [{{name="balanced",base="balanced"}},{{name="eig_model",base="eig_model"}},{{name="yoked",base="replay",yoke_to="eig_model"}}]
[[hypotheses]]
id = "a"
statement = "a"
assumptions = ["x"]
falsified_if = "x"
confounders = ["x"]
[[hypotheses]]
id = "b"
statement = "b"
assumptions = ["x"]
falsified_if = "x"
confounders = ["x"]
[[predictions]]
id = "P"
hypothesis = "a"
metric = "detect"
a = "eig_model"
b = "balanced"
direction = "less"
sesoi = 0.0
primary = true
'''


@pytest.fixture
def lab(tmp_path):
    (tmp_path / "mini.toml").write_text(MINI.format(id="mini", seed=5))
    return tmp_path
