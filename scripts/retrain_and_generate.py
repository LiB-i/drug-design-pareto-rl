"""Pretrain the selected generators and immediately generate with the new weights."""

from _launch_generation import main


if __name__ == "__main__":
    main(retrain=True)
