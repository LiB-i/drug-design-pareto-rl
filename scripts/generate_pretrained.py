"""Generate molecules using the published generators and frozen predictors."""

from _launch_generation import main


if __name__ == "__main__":
    main(retrain=False)
