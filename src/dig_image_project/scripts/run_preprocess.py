"""Write image-processed copies of data_dir (clahe, sharpen, denoise, segment), each with a
config.yaml that trains and evaluates on it with its own output and feature cache."""

import argparse

from dig_image_project.scripts import config_from_args


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "methods", nargs="+", choices=("clahe", "sharpen", "denoise", "segment")
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="settings file whose data_dir is processed (default: config.yaml)",
    )
    args = parser.parse_args(argv)
    cfg = config_from_args(__doc__, ["--config", args.config])
    # Imported after the config loads, so a config error shows without waiting for torch.
    from dig_image_project.data.preprocess import preprocess

    for method in args.methods:
        print(f"{method}: uv run train --config {preprocess(cfg, method)}")


if __name__ == "__main__":
    main()
