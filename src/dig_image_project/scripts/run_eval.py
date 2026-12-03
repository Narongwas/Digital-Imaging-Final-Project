"""Score the heads saved by train (and zero-shot) on the test split, without retraining."""

from dig_image_project.scripts import config_from_args


def main(argv: list[str] | None = None) -> None:
    cfg = config_from_args(__doc__, argv)
    # Imported after the config loads, so a config error shows without waiting for torch.
    from dig_image_project.evaluation.evaluate import evaluate

    evaluate(cfg)


if __name__ == "__main__":
    main()
