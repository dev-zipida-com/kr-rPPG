"""checkpoints/evaluated_checkpoints.csv lists the 20 fixed external-trained checkpoints behind Table 8 (PURE,
UBFC-rPPG, MMPD and UBFC-Phys x five models), and each one is the checkpoint its evaluation config loads."""

import importlib.util
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("prepare_external_checkpoints",
                                              REPO / "benchmark" / "prepare_external_checkpoints.py")
checkpoints = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checkpoints)
MANIFEST = REPO / "checkpoints" / "evaluated_checkpoints.csv"


def test_manifest_lists_four_external_datasets_by_five_models():
    rows = checkpoints.manifest_rows(MANIFEST)
    assert len(rows) == 20
    assert {row["training_dataset"] for row in rows} == {"pure", "ubfc_rppg", "mmpd", "ubfc_phys"}


def test_every_external_checkpoint_is_the_one_its_config_loads():
    for row in checkpoints.manifest_rows(MANIFEST):
        config = checkpoints.config_path(row["training_dataset"], row["model"])
        path = yaml.safe_load(config.read_text())["INFERENCE"]["MODEL_PATH"]
        alias = path.replace("${RPPG_TOOLBOX_WEIGHTS}/", "upstream/").replace("${KR_RPPG_CHECKPOINTS}/", "")
        assert alias == row["alias"], config.name


def test_weights_trained_in_this_work_are_marked_not_public():
    rows = checkpoints.manifest_rows(MANIFEST)
    availability = {(r["training_dataset"], r["availability"]) for r in rows}
    assert availability == {("pure", "upstream_published"), ("ubfc_rppg", "upstream_published"),
                            ("mmpd", "not_public"), ("ubfc_phys", "not_public")}
    ubfc_phys = {r["model"]: r["epoch_zero_based"] for r in rows if r["training_dataset"] == "ubfc_phys"}
    assert ubfc_phys == {"physnet": "7", "physformer": "5", "deepphys": "18", "tscan": "21", "efficientphys": "8"}
