"""Sample num_images OSV-5M images from every country, split them and download them into data_dir."""

from dig_image_project.scripts import config_from_args


def main(argv: list[str] | None = None) -> None:
    cfg = config_from_args(__doc__, argv)
    # Imported after the config loads, so a config error shows without waiting for pandas.
    from dig_image_project.data.osv5m import prepare

    prepare(cfg)


if __name__ == "__main__":
    main()
