import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig
from torch.distributed.elastic.multiprocessing.errors import record

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from fastwam.runtime import run_training
from fastwam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
@record
def main(cfg: DictConfig):
    run_training(cfg)


if __name__ == "__main__":
    main()
