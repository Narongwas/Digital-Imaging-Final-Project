"""Split the data, extract CLIP features, fit the heads listed in the config and evaluate them."""

from dig_image_project.scripts import config_from_args


def main(argv: list[str] | None = None) -> None:
    cfg = config_from_args(__doc__, argv)
    # Imported after the config loads, so a config error shows without waiting for torch.
    from dig_image_project.training.train import run

    run(cfg)


if __name__ == "__main__":
    main()
