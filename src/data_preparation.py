"""Provides functions prepare_data_x.

These functions should take in a dataframe of measurements and return a
PreparedData object.

"""

from functools import partial
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.prepared_data import PreparedData
from src.util import (
    CoordDict,
    StanInput,
    check_is_df,
    make_columns_lower_case,
    one_encode,
    standardise_series,
    stanify_dict,
)

N_CV_FOLDS = 10
DIMS = {
    "b": ["covariate"],
    "y": ["observation"],
    "yrep": ["observation"],
    "llik": ["observation"],
}


def prepare_data(
    measurements_raw: pd.DataFrame, name: str, kcol: str, ycol: str
) -> PreparedData:
    """Prepare data with protein as a variable.

    :param measurements_raw: output of reading csv of measurements
    :param name: a name for the output
    :param kcol: final categorical column, probably "method" or "protein"
    :param ycol: measured value being modelled, probably "fe_z" or "sp_z"
    """
    measurements = (
        measurements_raw.pipe(make_columns_lower_case)
        .assign(
            fe=lambda df: np.log2(df["n5"] / df["n3"]),
            sp=lambda df: (df["p5"] - df["p3"]) / (df["n5"] + df["n3"]),
        )
        .copy()
    )
    for col in ["medium", "clone", kcol]:
        measurements[col + "_stan"] = one_encode(measurements[col])
    return PreparedData(
        name=name,
        coords=CoordDict(
            {
                "medium": pd.factorize(measurements["medium"])[1].tolist(),
                "clone": pd.factorize(measurements["clone"])[1].tolist(),
                kcol: pd.factorize(measurements[kcol])[1].tolist(),
                "observation": measurements.index.tolist(),
            }
        ),
        dims={
            "yhat": [kcol, "medium"],
            "a_s_z": [kcol, "medium"],
            "sigma": [kcol, "medium"],
            "mu_s": [kcol],
            "tau_s": [kcol],
            "y": ["observation"],
            "yrep": ["observation"],
            "llik": ["observation"],
        },
        measurements=measurements,
        number_of_cv_folds=N_CV_FOLDS,
        stan_input_function=partial(get_stan_input, kcol=kcol, ycol=ycol),
    )


def get_stan_input(
    measurements: pd.DataFrame,
    kcol: str,
    ycol: str,
    likelihood: bool,
    train_ix: List[int],
    test_ix: List[int],
) -> StanInput:
    """Turn a processed dataframe into a Stan input."""
    return stanify_dict(
        {
            "N": len(measurements),
            "N_medium": measurements["medium"].nunique(),
            "K": measurements[kcol].nunique(),
            "N_train": len(train_ix),
            "N_test": len(test_ix),
            "medium": measurements["medium_stan"],
            "kk": measurements[f"{kcol}_stan"],
            "y": measurements[ycol],
            "likelihood": int(likelihood),
            "ix_train": [i + 1 for i in train_ix],
            "ix_test": [i + 1 for i in test_ix],
        }
    )


def get_stan_inputs(
    prepared_data: PreparedData,
) -> Tuple[StanInput, StanInput, List[StanInput]]:
    """Get Stan input dictionaries for all modes from a PreparedData object."""
    ix_all = list(range(len(prepared_data.measurements)))
    stan_input_prior, stan_input_posterior = (
        prepared_data.stan_input_function(
            measurements=prepared_data.measurements,
            train_ix=ix_all,
            test_ix=ix_all,
            likelihood=likelihood,
        )
        for likelihood in (False, True)
    )
    stan_inputs_cv = []
    kf = KFold(prepared_data.number_of_cv_folds, shuffle=True)
    for train, test in kf.split(prepared_data.measurements):
        stan_inputs_cv.append(
            prepared_data.stan_input_function(
                measurements=prepared_data.measurements,
                likelihood=True,
                train_ix=list(train),
                test_ix=list(test),
            )
        )
    return stan_input_prior, stan_input_posterior, stan_inputs_cv
