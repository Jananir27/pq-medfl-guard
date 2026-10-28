import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def set_random_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_clients(clients, participation_rate, minimum, seed):
    if not 0 < participation_rate <= 1:
        raise ValueError("PARTICIPATION_RATE must be in (0, 1]")
    count = max(minimum, int(round(len(clients) * participation_rate)))
    count = min(count, len(clients))
    return random.Random(seed).sample(clients, count)


def save_history(history, filename, configuration=None):
    output = Path("results")
    output.mkdir(exist_ok=True)
    pd.DataFrame(history).to_csv(output / filename, index=False)
    if configuration is not None:
        with (output / f"{Path(filename).stem}_config.json").open("w") as file:
            json.dump(configuration, file, indent=2)

