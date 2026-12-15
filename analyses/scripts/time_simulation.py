import os
import timeit

import numpy as np
import yaml
from unseen_awg.simulate_trajectory import simulate_trajectory

n_runs = 10

with open("configs/paths.yaml") as file:
    paths = yaml.safe_load(file)["paths"]

path_wg = os.path.join(paths["dir_wgs"], "wg_reforecasts_5b71d249_a7ab3ca6_1e69bda9")
# Circulation dataset chunked along longitudes. simulate_trajectory always opens it,
# but only reads it for probability models with a day of year sigma.
path_ds_rechunk = os.path.join(
    paths["dir_preprocessed_datasets"],
    "preprocessed_circulation_reforecasts/rechunk_combined_5b71d249.zarr",
)
probability_model = "no_restrictions"
with open(
    os.path.join(paths["dir_code_core"], "configs/probability_models.yaml")
) as file:
    probability_model_spec = yaml.safe_load(file)["probability_models"][
        probability_model
    ]
sigma = 2.0
seed = 0
n_days = 8100
blocksize = 30
path_out = os.path.join(paths["dir_simulations"], "traj_test.nc")

n_repeats = 10

times = np.array(
    timeit.repeat(
        lambda: simulate_trajectory(
            path_wg=path_wg,
            probability_model_spec=probability_model_spec,
            sigma=sigma,
            seed=seed,
            n_days=n_days,
            blocksize=blocksize,
            path_trajectory=path_out,
            path_ds_rechunk=path_ds_rechunk,
            ds_type="reforecasts",
        ),
        number=1,
        repeat=n_repeats,
    )
)


print(f"Mean:   {times.mean():.2f} s")
print(f"Std:    {times.std():.2f} s")
print(f"Min:    {times.min():.2f} s")
print(f"Median: {np.median(times):.2f} s")
