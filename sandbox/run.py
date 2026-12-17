import hydra
import time

from gace.helm.config import Config
from gace.helm.cli import main as orchestrate


@hydra.main(config_path=None, config_name=None, version_base=None)
def main(cfg: Config) -> None:
    orchestrate(cfg)

if __name__ == "__main__":
    main()

