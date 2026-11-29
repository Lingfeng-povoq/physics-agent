"""The fit adapter preserves native stage boundaries and failed attempts."""

import json

import pytest

from physics_agent.tools.pdf_fitting import NativeFit


def native_check(argv, *, cwd, env, log):
    assert env["TEST_PROFILE"] == "present"
    assert cwd == log.parent
    log.write_text("native test output\n")
    fit = cwd / "example"
    program = argv[0]
    outputs = {"vp-setupfit": ["md5", "tables/datacuts_theory_fitting_covmat_table.csv"],
               "n3fit": [f"nnfit/replica_{argv[-1]}/example.{extension}"
                         for extension in ("json", "exportgrid")],
               "evolven3fit": ["nnfit/example.info", "nnfit/replica_1/example.dat",
                                "nnfit/replica_2/example.dat"],
               "postfit": ["postfit/veto_count.json", "postfit/example/example.info",
                           "postfit/example/example_0000.dat"],
               "check-fit": ["../checks/result.json"]}
    for filename in outputs[program]:
        target = fit / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("test")
    return 0


def make_fit(tmp_path, launcher=native_check):
    card = tmp_path / "upstream.yaml"
    card.write_text("theory: {theoryid: 7}\n")
    return NativeFit.create(tmp_path / "run", card, "example",
                            launcher=launcher, env={"TEST_PROFILE": "present"})


def test_fit_stages_continue_across_invocations(tmp_path):
    run = make_fit(tmp_path)
    with pytest.raises(RuntimeError, match="prepare must complete"):
        run.train(1)
    run.prepare()
    resumed = NativeFit(run.root, env=run.env, launcher=native_check)
    resumed.train(1)
    with pytest.raises(RuntimeError, match="train-2 must complete"):
        resumed.evolve([1, 2])
    resumed.train(2)
    with pytest.raises(RuntimeError, match="different replica selection"):
        resumed.evolve([1])
    resumed.evolve([1, 2])
    args = dict(minimum=1, chi2_nsigma=4, arclength_nsigma=4, integrability=.5)
    record = resumed.postfit(**args)
    outputs = json.loads(record.read_text())["outputs"]
    assert "example/postfit/example/example_0000.dat" in outputs
    with pytest.raises(FileExistsError):
        resumed.postfit(**args)
    assert resumed.analyse(["check-fit"], ["checks/result.json"],
                           attempt=2).name == "analyse-2.json"


def test_fit_records_failed_attempt_and_guards_runcard(tmp_path):
    def fail(argv, *, cwd, env, log):
        log.write_text("native first error")
        return 12

    run = make_fit(tmp_path, fail)
    with pytest.raises(RuntimeError, match="exited with status 12"):
        run.prepare()
    failed = json.loads((run.root / "prepare.json").read_text())
    assert failed["status"] == "failed" and failed["exit_status"] == 12
    with pytest.raises(FileExistsError):
        run.prepare()
    assert (run.root / "prepare.log").read_text() == "native first error"
    run.card.write_text("theory: {theoryid: 8}\n")
    with pytest.raises(RuntimeError, match="frozen runcard changed"):
        run.prepare()


def test_fit_explicit_operator_and_offline_preparation(tmp_path):
    commands = []

    def capture(argv, **kwargs):
        commands.append(argv)
        return native_check(argv, **kwargs)

    run = make_fit(tmp_path, launcher=capture)
    run.prepare(download_eko=False)
    run.train(1)
    run.train(2)
    with pytest.raises(ValueError, match="require an explicit EKO"):
        run.evolve([1, 2], polarized=True)
    operator = tmp_path / "verified-operator.tar"
    operator.touch()
    run.evolve([1, 2], operator=operator)
    assert "--no-eko-download" in commands[0]
    assert commands[-1][-2:] == ["--load", str(operator)]
