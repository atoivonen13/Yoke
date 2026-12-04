"""Tests for the kilonova light-curve set and normalization-cache names."""

import pytest

from yoke.datasets.kilonova_dataset import (
    BAND_KEY_SETS,
    KN_DATA_DIR,
    default_kn_glob,
    default_norm_stats_path,
)


def test_default_kn_glob_keeps_the_10000_sets() -> None:
    """Without a population tag the globs are the ones every study used."""
    lsst = BAND_KEY_SETS["lsst"]
    assert default_kn_glob(lsst) == (
        f"{KN_DATA_DIR}/rubin_lsst_ztf_10000_dataset_same_seed/lc_*.npz"
    )
    assert default_kn_glob(BAND_KEY_SETS["ps1"], "dense") == (
        f"{KN_DATA_DIR}/rubin_ztf_dense_10000_dataset_same_seed/lc_*.npz"
    )


def test_default_kn_glob_population_tag() -> None:
    """A population tag replaces the size in every kind's directory name."""
    lsst = BAND_KEY_SETS["lsst"]
    for kind, infix in (("realistic", ""), ("dense", "_dense"),
                        ("uniform", "_uniform")):
        assert default_kn_glob(lsst, kind, "500Mpc_25000") == (
            f"{KN_DATA_DIR}/rubin_lsst_ztf{infix}_500Mpc_25000_dataset_same_seed/"
            "lc_*.npz"
        )


def test_default_kn_glob_rejects_unknown_kind() -> None:
    """An unknown set kind raises."""
    with pytest.raises(ValueError):
        default_kn_glob(BAND_KEY_SETS["lsst"], "sparse")


def test_default_norm_stats_path_names() -> None:
    """Old names are unchanged; another population gets its own name."""
    assert (default_norm_stats_path(BAND_KEY_SETS["ps1"])
            == "kilonova_9band_norm_stats_trainonly.npz")
    assert (default_norm_stats_path(BAND_KEY_SETS["lsst"])
            == "kilonova_9band_lsst_norm_stats_trainonly.npz")
    assert (default_norm_stats_path(BAND_KEY_SETS["lsst"], "500Mpc_25000")
            == "kilonova_9band_lsst_500Mpc_25000_norm_stats_trainonly.npz")
